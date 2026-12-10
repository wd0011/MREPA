"""Representation alignment metrics for MREPA analysis.

The linear CKA implementation follows Kornblith et al., "Similarity of
Neural Network Representations Revisited" (2019). CKNNA follows the
mutual-nearest-neighbor relaxation used by Huh et al. (2024) and REPA.
"""

from __future__ import annotations

import math
import hashlib
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Sequence

import torch
import torch.nn.functional as F


DEFAULT_CKNNA_SEEDS = (0,)
CKNNA_PROTOCOL = "repa_huh_unbiased_v2_o2"
UNCERTAINTY_PROTOCOL = "molecule_cluster_delete_d_jackknife_v1"
PERMUTATION_PROTOCOL = "molecule_cluster_size_matched_permutation_v1"


@dataclass(frozen=True)
class AlignmentResult:
    metric: str
    value: float
    n_samples: int
    seed: int | None = None


def _as_float_matrix(x: torch.Tensor, name: str) -> torch.Tensor:
    if not isinstance(x, torch.Tensor):
        raise TypeError(f"{name} must be a torch.Tensor")
    if x.ndim != 2:
        raise ValueError(f"{name} must be 2D, got shape {tuple(x.shape)}")
    if x.shape[0] < 2:
        raise ValueError(f"{name} must contain at least two rows")
    if not torch.is_floating_point(x):
        x = x.float()
    return x.detach().float()


def center_rows(x: torch.Tensor) -> torch.Tensor:
    x = _as_float_matrix(x, "x")
    return x - x.mean(dim=0, keepdim=True)


def linear_cka(x: torch.Tensor, y: torch.Tensor, eps: float = 1e-12) -> float:
    """Compute linear CKA over paired rows.

    Args:
        x: First representation matrix of shape ``[n_samples, dim_x]``.
        y: Second representation matrix of shape ``[n_samples, dim_y]``.
        eps: Numerical floor for the denominator.

    Returns:
        Scalar linear CKA value.
    """
    x = _as_float_matrix(x, "x")
    y = _as_float_matrix(y, "y")
    if x.shape[0] != y.shape[0]:
        raise ValueError(f"x and y must have the same rows, got {x.shape[0]} and {y.shape[0]}")

    x = center_rows(x)
    y = center_rows(y)
    cross = torch.linalg.matrix_norm(x.T @ y, ord="fro").pow(2)
    self_x = torch.linalg.matrix_norm(x.T @ x, ord="fro")
    self_y = torch.linalg.matrix_norm(y.T @ y, ord="fro")
    denom = (self_x * self_y).clamp_min(eps)
    return (cross / denom).item()


def deterministic_sample_indices(n_rows: int, max_samples: int | None, seed: int) -> torch.Tensor:
    if n_rows <= 0:
        raise ValueError("n_rows must be positive")
    if max_samples is None or max_samples <= 0 or n_rows <= max_samples:
        return torch.arange(n_rows)
    generator = torch.Generator(device="cpu")
    generator.manual_seed(int(seed))
    return torch.randperm(n_rows, generator=generator)[:max_samples].sort().values


def _hsic_unbiased(k: torch.Tensor, l: torch.Tensor) -> torch.Tensor:
    """Unbiased HSIC from the public Huh et al. alignment implementation."""
    k_tilde = k.clone().fill_diagonal_(0)
    l_tilde = l.clone().fill_diagonal_(0)
    return _hsic_unbiased_zero_diagonal(k_tilde, l_tilde)


def _hsic_unbiased_zero_diagonal(k_tilde: torch.Tensor, l_tilde: torch.Tensor) -> torch.Tensor:
    """Unbiased HSIC for kernels already masked to a zero diagonal."""
    m = k_tilde.shape[0]
    if m < 4:
        raise ValueError("unbiased HSIC requires at least four samples")
    k_column_sum = k_tilde.sum(dim=0)
    l_row_sum = l_tilde.sum(dim=1)
    value = (
        (k_tilde * l_tilde.T).sum()
        + k_tilde.sum() * l_tilde.sum() / ((m - 1) * (m - 2))
        - 2 * torch.dot(k_column_sum, l_row_sum) / (m - 2)
    )
    return value / (m * (m - 3))


def _knn_mask(gram: torch.Tensor, k: int) -> torch.Tensor:
    """Build one reusable row-wise kNN mask without retaining a Gram clone."""
    gram.fill_diagonal_(-torch.inf)
    try:
        indices = torch.topk(gram, k=k, dim=1).indices
    finally:
        # Every downstream masked kernel excludes the diagonal, so zero is the
        # canonical stored value after neighbor selection.
        gram.fill_diagonal_(0)
    return torch.zeros(gram.shape, dtype=torch.bool, device=gram.device).scatter_(
        1, indices, True
    )


def _masked_huh_similarity(
    left: torch.Tensor,
    right: torch.Tensor,
    mask: torch.Tensor,
) -> torch.Tensor:
    masked_left = left * mask
    if left.data_ptr() == right.data_ptr():
        masked_right = masked_left
    else:
        masked_right = right * mask
    return _hsic_unbiased_zero_diagonal(masked_left, masked_right)


def _cknna_score(gram_x, gram_y, mask_x, mask_y, eps, align_yy=None):
    align_xy = _masked_huh_similarity(gram_x, gram_y, mask_x & mask_y)
    align_xx = _masked_huh_similarity(gram_x, gram_x, mask_x)
    if align_yy is None:
        align_yy = _masked_huh_similarity(gram_y, gram_y, mask_y)
    denom_product = align_xx * align_yy
    if not torch.isfinite(denom_product) or denom_product <= 0:
        raise ValueError("CKNNA self-alignment denominator is non-positive or non-finite")
    value = align_xy / (torch.sqrt(denom_product) + eps)
    if not torch.isfinite(value):
        raise ValueError("CKNNA result is non-finite")
    return value.item()


@dataclass(frozen=True)
class CKNNAReference:
    gram: torch.Tensor
    mask: torch.Tensor
    self_alignment: torch.Tensor
    k: int


def prepare_cknna_reference(gram: torch.Tensor, k: int = 10) -> CKNNAReference:
    """Own a copy of the target kernel; never mutate the caller's cached kernel."""
    _validate_cknna_gram(gram, k)
    owned = gram.detach().clone()
    mask = _knn_mask(owned, k)
    return CKNNAReference(owned, mask, _masked_huh_similarity(owned, owned, mask), k)


def _validate_cknna_gram(gram, k):
    if (gram.ndim != 2 or gram.shape[0] != gram.shape[1]
            or gram.shape[0] < 4 or not 2 <= k < gram.shape[0]
            or not torch.is_floating_point(gram) or not torch.isfinite(gram).all()):
        raise ValueError("CKNNA requires a finite square kernel and 2 <= k < N, N >= 4")


def cknna_from_grams(gram_x, gram_y=None, *, k=10, eps=1e-6, reference=None):
    """Score a fused cosine kernel with exactly the existing masked-HSIC protocol."""
    _validate_cknna_gram(gram_x, k)
    if reference is None:
        if gram_y is None:
            raise ValueError("A target Gram or prepared reference is required")
        reference = prepare_cknna_reference(gram_y, k)
    elif gram_y is not None:
        raise ValueError("Supply only one target representation")
    if (reference.k != k or reference.gram.shape != gram_x.shape
            or reference.gram.device != gram_x.device or reference.gram.dtype != gram_x.dtype):
        raise ValueError("Target reference kernel protocol/shape/device/dtype mismatch")
    owned = gram_x.detach().clone()
    mask = _knn_mask(owned, k)
    return _cknna_score(owned, reference.gram, mask, reference.mask, eps,
                        reference.self_alignment)


def cknna(
    x: torch.Tensor,
    y: torch.Tensor,
    k: int = 10,
    max_samples: int = 10_000,
    seed: int = 0,
    eps: float = 1e-6,
) -> float:
    """Compute the public REPA/Huh-compatible unbiased CKNNA protocol.

    REPA Appendix C.1 fixes ``k=10`` and 10,000 validation samples, while
    referring the definition to Huh et al. The released REPA repository does
    not contain its evaluation script. This function follows the public Huh
    implementation and README usage: row L2 normalization, mutual kNN masks,
    and unbiased HSIC.
    """
    x = _as_float_matrix(x, "x")
    y = _as_float_matrix(y, "y")
    if x.shape[0] != y.shape[0]:
        raise ValueError(f"x and y must have the same rows, got {x.shape[0]} and {y.shape[0]}")

    indices = deterministic_sample_indices(x.shape[0], max_samples, seed).to(x.device)
    x = x[indices]
    y = y[indices]
    n = x.shape[0]
    if k < 2:
        raise ValueError("CKNNA requires k >= 2")
    if k >= n:
        raise ValueError(f"CKNNA requires k < n_samples, got k={k}, n_samples={n}")

    x = F.normalize(x, dim=-1)
    y = F.normalize(y, dim=-1)
    gram_x = x @ x.T
    gram_y = y @ y.T
    mask_x = _knn_mask(gram_x, k)
    mask_y = _knn_mask(gram_y, k)
    return _cknna_score(gram_x, gram_y, mask_x, mask_y, eps)


def cknna_many(
    x: torch.Tensor,
    y: torch.Tensor,
    seeds: Sequence[int] = DEFAULT_CKNNA_SEEDS,
    k: int = 10,
    max_samples: int = 10_000,
) -> tuple[float, float]:
    result = cknna_many_with_metadata(
        x, y, seeds=seeds, k=k, max_samples=max_samples
    )
    return result["mean"], result["std"]


def cknna_many_with_metadata(
    x: torch.Tensor,
    y: torch.Tensor,
    seeds: Sequence[int] = DEFAULT_CKNNA_SEEDS,
    k: int = 10,
    max_samples: int = 10_000,
) -> dict:
    requested_seeds = [int(seed) for seed in seeds]
    if not requested_seeds:
        raise ValueError("CKNNA seeds must not be empty")
    subsampling_active = int(x.shape[0]) > int(max_samples)
    effective_seeds = []
    for seed in requested_seeds:
        if seed not in effective_seeds:
            effective_seeds.append(seed)
        if not subsampling_active:
            break
    values = [
        cknna(x, y, k=k, max_samples=max_samples, seed=seed)
        for seed in effective_seeds
    ]
    tensor = torch.tensor(values, dtype=torch.float64)
    return {
        "mean": tensor.mean().item(),
        "std": tensor.std(unbiased=False).item() if tensor.numel() > 1 else 0.0,
        "values": values,
        "requested_seeds": requested_seeds,
        "effective_seeds": effective_seeds,
        "effective_compute_count": len(effective_seeds),
        "subsampling_active": subsampling_active,
        "n_samples": min(int(x.shape[0]), int(max_samples)),
    }


def resolve_compute_device(requested: str) -> torch.device:
    value = str(requested).strip().lower()
    if value == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if value == "cpu":
        return torch.device("cpu")
    if value == "cuda" or value.startswith("cuda:"):
        if not torch.cuda.is_available():
            raise ValueError(f"CUDA was requested but is unavailable: {requested}")
        device = torch.device(value)
        if device.index is not None and device.index >= torch.cuda.device_count():
            raise ValueError(f"CUDA device index is unavailable: {requested}")
        return device
    raise ValueError(f"unsupported metrics device: {requested!r}")


@contextmanager
def cpu_thread_scope(num_threads: int | None):
    if num_threads is None:
        yield torch.get_num_threads()
        return
    requested = int(num_threads)
    if requested <= 0:
        raise ValueError("metrics thread count must be positive")
    previous = torch.get_num_threads()
    torch.set_num_threads(requested)
    try:
        yield requested
    finally:
        torch.set_num_threads(previous)


def cluster_delete_d_indices(
    mol_id: torch.Tensor,
    *,
    replicates: int,
    seed: int,
    retain_fraction: float,
) -> tuple[list[torch.Tensor], dict[str, int | str]]:
    """Draw delete-d molecule cohorts without duplicating any molecule.

    Every selected molecule contributes all of its rows exactly once.  This is
    essential for nearest-neighbour statistics such as CKNNA: an ordinary
    cluster bootstrap creates exact representation duplicates, which then act
    as artificial nearest neighbours.
    """
    if not torch.is_tensor(mol_id) or mol_id.ndim != 1 or mol_id.numel() == 0:
        raise ValueError("mol_id must be a non-empty one-dimensional tensor")
    if int(replicates) <= 0:
        raise ValueError("delete-d replicates must be positive")
    retain_fraction = float(retain_fraction)
    if not 0.0 < retain_fraction < 1.0:
        raise ValueError("retain_fraction must be strictly between zero and one")

    identifiers, inverse = torch.unique(
        mol_id.detach().cpu().long(), sorted=True, return_inverse=True
    )
    total_clusters = int(identifiers.numel())
    if total_clusters < 2:
        raise ValueError("delete-d resampling requires at least two molecule clusters")
    retained_clusters = min(
        total_clusters - 1,
        max(1, int(math.floor(total_clusters * retain_fraction))),
    )
    deleted_clusters = total_clusters - retained_clusters
    member_indices = [
        torch.nonzero(inverse == index, as_tuple=False).view(-1)
        for index in range(total_clusters)
    ]

    generator = torch.Generator(device="cpu")
    generator.manual_seed(int(seed))
    outputs = []
    selected_identifier_plans = []
    for _replicate in range(int(replicates)):
        selected = torch.randperm(total_clusters, generator=generator)[
            :retained_clusters
        ].sort().values
        outputs.append(torch.cat([member_indices[int(index)] for index in selected]))
        selected_identifier_plans.append(identifiers[selected].contiguous())
    digest = hashlib.sha256()
    digest.update(identifiers.contiguous().numpy().tobytes())
    for selected_ids in selected_identifier_plans:
        digest.update(int(selected_ids.numel()).to_bytes(8, "little", signed=False))
        digest.update(selected_ids.numpy().tobytes())
    return outputs, {
        "total_clusters": total_clusters,
        "retained_clusters": retained_clusters,
        "deleted_clusters": deleted_clusters,
        "resampling_plan_sha256": digest.hexdigest(),
    }


def cluster_delete_d_alignment(
    x: torch.Tensor,
    y: torch.Tensor,
    mol_id: torch.Tensor,
    *,
    metrics: Sequence[str],
    replicates: int,
    seed: int,
    retain_fraction: float,
    k: int,
    max_samples: int,
) -> dict:
    """Evaluate alignment on matched delete-d molecule cohorts.

    The returned replicate values describe fixed-checkpoint cohort
    sensitivity.  Confidence intervals for paired MREPA-minus-baseline deltas
    are intentionally computed later, after matching replicate identities.
    """
    x = _as_float_matrix(x, "x")
    y = _as_float_matrix(y, "y")
    if x.shape[0] != y.shape[0]:
        raise ValueError("x and y must have the same rows")
    if not torch.is_tensor(mol_id) or mol_id.ndim != 1 or mol_id.shape[0] != x.shape[0]:
        raise ValueError("mol_id must contain one identifier per x/y row")
    if int(max_samples) > 0 and x.shape[0] > int(max_samples):
        raise ValueError(
            "cluster delete-d requires a molecule-clustered input cohort no larger "
            "than max_samples"
        )
    requested = tuple(dict.fromkeys(str(metric) for metric in metrics))
    unknown = set(requested).difference({"cka", "cknna"})
    if unknown:
        raise ValueError(f"unsupported delete-d metrics: {sorted(unknown)}")
    indices_by_replicate, metadata = cluster_delete_d_indices(
        mol_id,
        replicates=replicates,
        seed=seed,
        retain_fraction=retain_fraction,
    )
    values = {metric: [] for metric in requested}
    for replicate, indices in enumerate(indices_by_replicate):
        device_indices = indices.to(x.device)
        sampled_x = x[device_indices]
        sampled_y = y[device_indices]
        if "cka" in values:
            values["cka"].append(linear_cka(sampled_x, sampled_y))
        if "cknna" in values:
            if sampled_x.shape[0] <= int(k):
                raise ValueError(
                    "each delete-d cohort must contain more rows than the CKNNA k"
                )
            values["cknna"].append(
                cknna(
                    sampled_x,
                    sampled_y,
                    k=k,
                    max_samples=int(sampled_x.shape[0]),
                    seed=int(seed) + replicate,
                )
            )
    results = {}
    for metric, metric_values in values.items():
        tensor = torch.tensor(metric_values, dtype=torch.float64)
        results[metric] = {
            "values": metric_values,
            "mean": tensor.mean().item(),
            "std": tensor.std(unbiased=False).item() if tensor.numel() > 1 else 0.0,
            "replicates": int(replicates),
            "seed": int(seed),
            "subsample_fraction": float(retain_fraction),
            "resampling_protocol": UNCERTAINTY_PROTOCOL,
            **metadata,
        }
    return results


def cluster_size_matched_permutation_indices(
    mol_id: torch.Tensor,
    *,
    seed: int,
) -> tuple[torch.Tensor, torch.Tensor, dict[str, int]]:
    """Derange whole molecule blocks within equal-row-count strata."""
    if not torch.is_tensor(mol_id) or mol_id.ndim != 1 or mol_id.numel() == 0:
        raise ValueError("mol_id must be a non-empty one-dimensional tensor")
    identifiers, inverse = torch.unique(
        mol_id.detach().cpu().long(), sorted=True, return_inverse=True
    )
    blocks = [
        torch.nonzero(inverse == index, as_tuple=False).view(-1)
        for index in range(int(identifiers.numel()))
    ]
    by_size: dict[int, list[int]] = {}
    for block_index, rows in enumerate(blocks):
        by_size.setdefault(int(rows.numel()), []).append(block_index)
    eligible_groups = {
        size: indices for size, indices in by_size.items() if len(indices) >= 2
    }
    if not eligible_groups:
        raise ValueError(
            "size-matched molecule permutation requires at least one stratum "
            "with two molecule clusters"
        )

    generator = torch.Generator(device="cpu")
    generator.manual_seed(int(seed))
    source_by_destination: dict[int, int] = {}
    for size in sorted(eligible_groups):
        group = eligible_groups[size]
        random_order = torch.randperm(len(group), generator=generator).tolist()
        for position, destination_local in enumerate(random_order):
            source_local = random_order[(position + 1) % len(random_order)]
            source_by_destination[group[destination_local]] = group[source_local]

    destination_parts = []
    source_parts = []
    for destination in sorted(source_by_destination):
        source = source_by_destination[destination]
        destination_rows = blocks[destination]
        source_rows = blocks[source]
        if destination_rows.numel() != source_rows.numel():
            raise AssertionError("size-matched permutation changed block size")
        destination_parts.append(destination_rows)
        source_parts.append(source_rows)
    destination = torch.cat(destination_parts)
    source = torch.cat(source_parts)
    order = torch.argsort(destination, stable=True)
    destination = destination[order]
    source = source[order]

    eligible_clusters = len(source_by_destination)
    eligible_rows = int(destination.numel())
    return destination, source, {
        "total_clusters": int(identifiers.numel()),
        "eligible_clusters": int(eligible_clusters),
        "excluded_singleton_strata_clusters": int(
            identifiers.numel() - eligible_clusters
        ),
        "eligible_rows": eligible_rows,
        "excluded_rows": int(mol_id.numel()) - eligible_rows,
        "size_strata": len(by_size),
        "eligible_size_strata": len(eligible_groups),
    }


def cluster_permutation_alignment(
    x: torch.Tensor,
    y: torch.Tensor,
    mol_id: torch.Tensor,
    *,
    replicates: int,
    seed: int,
    k: int,
    max_samples: int,
) -> dict:
    """Compare observed CKNNA with molecule-block broken-pairing nulls."""
    x = _as_float_matrix(x, "x")
    y = _as_float_matrix(y, "y")
    if x.shape[0] != y.shape[0]:
        raise ValueError("x and y must have the same rows")
    if not torch.is_tensor(mol_id) or mol_id.ndim != 1 or mol_id.shape[0] != x.shape[0]:
        raise ValueError("mol_id must contain one identifier per x/y row")
    if int(replicates) <= 0:
        raise ValueError("permutation replicates must be positive")

    cohort, _first_permutation, metadata = cluster_size_matched_permutation_indices(
        mol_id, seed=int(seed)
    )
    if cohort.numel() <= int(k):
        raise ValueError("permutation cohort must contain more rows than CKNNA k")
    observed_x = x[cohort.to(x.device)]
    observed_y = y[cohort.to(y.device)]
    observed = cknna(
        observed_x,
        observed_y,
        k=int(k),
        max_samples=int(max_samples),
        seed=int(seed),
    )
    null_values = []
    plan_digest = hashlib.sha256()
    plan_digest.update(cohort.numpy().tobytes())
    for replicate in range(int(replicates)):
        replicate_cohort, source_rows, _ = cluster_size_matched_permutation_indices(
            mol_id, seed=int(seed) + replicate
        )
        if not torch.equal(replicate_cohort, cohort):
            raise AssertionError("permutation replicates changed the eligible cohort")
        plan_digest.update(source_rows.numpy().tobytes())
        null_values.append(
            cknna(
                observed_x,
                y[source_rows.to(y.device)],
                k=int(k),
                max_samples=int(max_samples),
                seed=int(seed),
            )
        )
    null_tensor = torch.tensor(null_values, dtype=torch.float64)
    null_mean = null_tensor.mean().item()
    null_std = (
        null_tensor.std(unbiased=False).item() if null_tensor.numel() > 1 else 0.0
    )
    exceedances = int((null_tensor >= float(observed)).sum())
    return {
        "permutation_protocol": PERMUTATION_PROTOCOL,
        "permutation_plan_sha256": plan_digest.hexdigest(),
        "observed": float(observed),
        "null_values": null_values,
        "null_mean": null_mean,
        "null_std": null_std,
        "null_q025": torch.quantile(null_tensor, 0.025).item(),
        "null_q975": torch.quantile(null_tensor, 0.975).item(),
        "observed_minus_null_mean": float(observed) - null_mean,
        "standardized_separation": (
            (float(observed) - null_mean) / null_std if null_std > 0 else None
        ),
        "empirical_upper_tail_p": (1 + exceedances) / (int(replicates) + 1),
        "replicates": int(replicates),
        "seed": int(seed),
        **metadata,
    }
