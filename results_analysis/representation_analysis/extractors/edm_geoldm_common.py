"""Real EDM/GeoLDM extraction utilities for denoising representation analysis."""

from __future__ import annotations

import argparse
import json
import math
import os
import pickle
import re
import sys
from collections import defaultdict
from functools import wraps
from pathlib import Path
from types import SimpleNamespace

import torch

from results_analysis.representation_analysis.shared.labels import (
    distance_bins_from_positions,
    infer_bond_orders_from_geometry,
)
from results_analysis.representation_analysis.shared.schema import (
    add_layer_level,
    ensure_level_block,
    make_empty_extraction,
    validate_extraction,
)
from results_analysis.representation_analysis.shared.io import save_extraction, save_sharded_extraction
from results_analysis.representation_analysis.shared.protocol import (
    FORMAL_PROTOCOL,
    sha256_file,
    validate_scalar_target_metadata,
)
from results_analysis.representation_analysis.shared.sampling import (
    SamplingSpec,
    load_or_create_sampling_manifest,
    selected_row_lookup,
)


# Post-loader units: qm9/dataset.py converts orbital energies and the gap to eV;
# the remaining fields retain the units documented by the QM9 data interface.
QM9_SCALAR_TARGET_METADATA = {
    "mu": {"data_key": "mu", "unit": "Debye", "num_columns": 1},
    "alpha": {"data_key": "alpha", "unit": "a0^3", "num_columns": 1},
    "homo": {"data_key": "homo", "unit": "eV", "num_columns": 1},
    "lumo": {"data_key": "lumo", "unit": "eV", "num_columns": 1},
    "gap": {"data_key": "gap", "unit": "eV", "num_columns": 1},
    "Cv": {"data_key": "Cv", "unit": "cal/(mol*K)", "num_columns": 1},
}

QM9_DATASET_NAMES = frozenset(
    {
        "qm9",
        "qm9_first_half",
        "qm9_second_half",
        "qm9_repa",
        "qm9_repa_debug",
        "qm9_repa_first_half",
        "qm9_repa_second_half",
    }
)


def _restore_extractor_process_state(function):
    """Restore caller-owned cwd/path state after the package-local extractor."""

    @wraps(function)
    def wrapped(*args, **kwargs):
        previous_cwd = Path.cwd()
        cli_args = kwargs.get("cli_args")
        package_root_value = getattr(cli_args, "package_root", None)
        package_root = (
            str(Path(package_root_value).resolve())
            if package_root_value is not None
            else None
        )
        previous_count = sys.path.count(package_root) if package_root is not None else 0
        try:
            return function(*args, **kwargs)
        finally:
            os.chdir(previous_cwd)
            if package_root is not None:
                while sys.path.count(package_root) > previous_count:
                    sys.path.pop(sys.path.index(package_root))

    return wrapped


def add_common_extraction_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--checkpoint", type=Path, required=False)
    parser.add_argument("--args-pickle", type=Path, default=None)
    parser.add_argument("--package-root", type=Path, default=None)
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--out-dir", type=Path, default=None)
    parser.add_argument("--variant", default="baseline")
    parser.add_argument("--split", default="test", choices=["train", "valid", "test"])
    parser.add_argument("--timesteps", type=float, nargs="+", default=[0.5])
    parser.add_argument("--noise-seeds", type=int, nargs="+", default=[0])
    parser.add_argument("--data-seed", type=int, default=0)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--max-batches", type=int, default=None)
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument("--sampling-manifest", type=Path, default=None)
    parser.add_argument(
        "--sampling-strategy",
        choices=["row_uniform", "molecule_first"],
        default="row_uniform",
    )
    parser.add_argument("--sampling-seed", type=int, default=0)
    parser.add_argument("--min-heavy-atoms", type=int, default=2)
    parser.add_argument("--max-node-rows", type=int, default=None)
    parser.add_argument("--max-edge-rows", type=int, default=None)
    parser.add_argument("--max-graph-rows", type=int, default=None)
    parser.add_argument("--data-dir", type=str, default=None)
    parser.add_argument("--dataset", type=str, default=None)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--analysis-source-sha256", default=None)
    parser.add_argument("--experiment-id", default=None)
    parser.add_argument("--partial-manifest-dir", type=Path, default=None)
    load_group = parser.add_mutually_exclusive_group()
    load_group.add_argument("--strict-load", dest="strict_load", action="store_true")
    load_group.add_argument("--non-strict-load", dest="strict_load", action="store_false")
    parser.set_defaults(strict_load=True)


def resolve_args_pickle(checkpoint: Path | None, args_pickle: Path | None) -> Path:
    if args_pickle is not None:
        return args_pickle
    if checkpoint is None:
        raise ValueError("--args-pickle is required when --checkpoint is not set")
    candidates = [
        checkpoint.parent / "args.pickle",
        checkpoint.parent / "args.pkl",
        checkpoint.parent / "args_ema.pickle",
    ]
    for candidate in candidates:
        if candidate.exists():
            return candidate
    raise FileNotFoundError(
        "Could not infer args pickle. Pass --args-pickle explicitly. Tried: "
        + ", ".join(str(path) for path in candidates)
    )


def load_training_args(path: Path) -> SimpleNamespace:
    with path.open("rb") as handle:
        loaded = pickle.load(handle)
    if isinstance(loaded, dict):
        return SimpleNamespace(**loaded)
    return loaded


def apply_runtime_overrides(args, cli_args, force_repa_dataset: bool = True):
    if cli_args.data_dir is not None:
        args.datadir = cli_args.data_dir
    if cli_args.dataset is not None:
        args.dataset = cli_args.dataset
    elif force_repa_dataset and getattr(args, "dataset", "qm9") == "qm9":
        args.dataset = "qm9_repa"
    if cli_args.batch_size is not None:
        args.batch_size = cli_args.batch_size
    args.num_workers = cli_args.num_workers
    args.no_wandb = True
    args.online = False
    args.dp = False
    args.ddp = False
    args.no_cuda = str(cli_args.device).startswith("cpu")
    args.cuda = not args.no_cuda and torch.cuda.is_available()
    if not hasattr(args, "filter_n_atoms"):
        args.filter_n_atoms = None
    if not hasattr(args, "conditioning"):
        args.conditioning = []
    if not hasattr(args, "include_charges"):
        args.include_charges = True
    if not hasattr(args, "remove_h"):
        args.remove_h = False
    if not hasattr(args, "debug_dataloader"):
        args.debug_dataloader = False
    if not hasattr(args, "break_train_epoch"):
        args.break_train_epoch = False
    if not hasattr(args, "normalize_factors"):
        args.normalize_factors = [1, 4, 1]
    if not hasattr(args, "aggregation_method"):
        args.aggregation_method = "sum"
    if not hasattr(args, "normalization_factor"):
        args.normalization_factor = 1
    if not hasattr(args, "cls_z_dim"):
        args.cls_z_dim = 0
    if not hasattr(args, "context_node_nf"):
        args.context_node_nf = 0
    return args


def load_checkpoint_state(
    model: torch.nn.Module,
    checkpoint: Path | None,
    device: torch.device,
    strict: bool,
) -> dict:
    if checkpoint is None:
        return {
            "checkpoint_status": "pending",
            "checkpoint_sha256": None,
            "checkpoint_missing_keys": [],
            "checkpoint_unexpected_keys": [],
        }
    state = torch.load(checkpoint, map_location=device)
    if isinstance(state, dict):
        for key in ("state_dict", "model_state_dict", "model", "net"):
            if key in state and isinstance(state[key], dict):
                state = state[key]
                break
    if not isinstance(state, dict):
        raise TypeError(f"Unsupported checkpoint object type: {type(state).__name__}")
    cleaned = {}
    for key, value in state.items():
        if key.startswith("module."):
            key = key[len("module.") :]
        cleaned[key] = value
    missing, unexpected = model.load_state_dict(cleaned, strict=strict)
    if missing:
        print(f"[extract] missing checkpoint keys: {len(missing)}")
    if unexpected:
        print(f"[extract] unexpected checkpoint keys: {len(unexpected)}")
    return {
        "checkpoint_status": "loaded_strict" if strict else "loaded_non_strict",
        "checkpoint_sha256": sha256_file(checkpoint),
        "checkpoint_missing_keys": list(missing),
        "checkpoint_unexpected_keys": list(unexpected),
    }


def move_batch_value(value, device: torch.device, dtype: torch.dtype | None = None):
    if torch.is_tensor(value):
        if dtype is not None and value.is_floating_point():
            return value.to(device=device, dtype=dtype, non_blocking=True)
        return value.to(device=device, non_blocking=True)
    return value


def atom_type_ids_from_one_hot(
    one_hot: torch.Tensor,
    device: torch.device | None = None,
) -> torch.Tensor:
    """Decode EDM one-hot atom features, which are stored as bool tensors."""
    return one_hot.to(device=device, dtype=torch.long, non_blocking=True).argmax(dim=-1)


def build_context(args, data, property_norms, device: torch.device, dtype: torch.dtype):
    if len(getattr(args, "conditioning", [])) == 0:
        return None
    from qm9 import utils as qm9utils
    from equivariant_diffusion.utils import assert_correctly_masked

    node_mask = data["atom_mask"].to(device=device, dtype=dtype, non_blocking=True).unsqueeze(2)
    context = qm9utils.prepare_context(args.conditioning, data, property_norms).to(
        device=device, dtype=dtype, non_blocking=True
    )
    assert_correctly_masked(context, node_mask)
    return context


def clean_input_tensors(args, data, device: torch.device, dtype: torch.dtype):
    from equivariant_diffusion.utils import (
        assert_mean_zero_with_mask,
        assert_correctly_masked,
        remove_mean_with_mask,
    )

    x = data["positions"].to(device=device, dtype=dtype, non_blocking=True)
    node_mask = data["atom_mask"].to(device=device, dtype=dtype, non_blocking=True).unsqueeze(2)
    edge_mask = data["edge_mask"].to(device=device, dtype=dtype, non_blocking=True)
    one_hot = data["one_hot"].to(device=device, dtype=dtype, non_blocking=True)
    charges = (
        data["charges"] if getattr(args, "include_charges", True) else torch.zeros(0)
    ).to(device=device, dtype=dtype, non_blocking=True)
    x = remove_mean_with_mask(x, node_mask)
    assert_correctly_masked(x, node_mask)
    assert_correctly_masked(one_hot, node_mask)
    if charges.numel() > 0:
        assert_correctly_masked(charges, node_mask)
    assert_mean_zero_with_mask(x, node_mask)
    return x, {"categorical": one_hot, "integer": charges}, node_mask, edge_mask


def latent_or_observed_xh(model, x, h, node_mask, edge_mask, context):
    if hasattr(model, "vae"):
        with torch.no_grad():
            z_x_mu, _z_x_sigma, z_h_mu, _z_h_sigma = model.vae.encode(
                x, h, node_mask, edge_mask, context
            )
        z_xh = torch.cat([z_x_mu, z_h_mu], dim=2).detach()
        z_h = {
            "categorical": torch.zeros(0, device=z_xh.device, dtype=z_xh.dtype),
            "integer": z_xh[:, :, model.n_dims :],
        }
        return z_xh[:, :, : model.n_dims], z_h
    x_norm, h_norm, _ = model.normalize(x, h, node_mask)
    return x_norm, h_norm


def make_noisy_state(model, x, h, node_mask, timestep: float, noise_seed: int, batch_index: int):
    device = x.device
    generator_state = torch.random.get_rng_state()
    if device.type == "cuda":
        cuda_state = torch.cuda.get_rng_state(device)
    else:
        cuda_state = None
    torch.manual_seed(int(noise_seed) + batch_index * 100003)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(int(noise_seed) + batch_index * 100003)
    try:
        t = torch.full((x.size(0), 1), float(timestep), device=device, dtype=x.dtype)
        gamma_t = model.inflate_batch_array(model.gamma(t), x)
        alpha_t = model.alpha(gamma_t, x)
        sigma_t = model.sigma(gamma_t, x)
        eps = model.sample_combined_position_feature_noise(
            n_samples=x.size(0), n_nodes=x.size(1), node_mask=node_mask
        )
        xh = torch.cat([x, h["categorical"], h["integer"]], dim=2)
        z_t = alpha_t * xh + sigma_t * eps
    finally:
        torch.random.set_rng_state(generator_state)
        if cuda_state is not None:
            torch.cuda.set_rng_state(cuda_state, device)
    return t, z_t


def _validate_scalar_target_tensor(
    name: str,
    value,
    *,
    batch_size: int,
    num_columns: int,
) -> torch.Tensor:
    if not torch.is_tensor(value):
        raise ValueError(f"scalar target {name!r} data field must be a tensor")
    if value.ndim == 0 or int(value.shape[0]) != int(batch_size):
        raise ValueError(
            f"scalar target {name!r} batch dimension mismatch: "
            f"expected {batch_size}, got {tuple(value.shape)}"
        )
    actual_columns = math.prod(value.shape[1:]) if value.ndim > 1 else 1
    if actual_columns != num_columns:
        raise ValueError(
            f"scalar target {name!r} dimension mismatch: metadata declares "
            f"{num_columns} column, data has shape {tuple(value.shape)}"
        )
    return value.reshape(batch_size)


def scalar_target_metadata_for_dataset(
    dataset_name: str,
    data,
    *,
    batch_size: int,
) -> dict[str, dict[str, object]]:
    """Resolve the explicit post-loader QM9 scalar-name/unit contract."""
    if dataset_name not in QM9_DATASET_NAMES:
        raise ValueError(
            f"no authoritative scalar target metadata is registered for dataset {dataset_name!r}"
        )
    metadata = validate_scalar_target_metadata(QM9_SCALAR_TARGET_METADATA)
    for name, spec in metadata.items():
        data_key = str(spec["data_key"])
        if data_key not in data:
            raise ValueError(
                f"dataset {dataset_name!r} is missing declared scalar target field {data_key!r}"
            )
        _validate_scalar_target_tensor(
            name,
            data[data_key],
            batch_size=batch_size,
            num_columns=int(spec["num_columns"]),
        )
    return metadata


def graph_property_labels(
    data,
    device: torch.device,
    *,
    scalar_target_metadata=None,
    batch_size: int | None = None,
) -> dict[str, torch.Tensor]:
    if scalar_target_metadata is None:
        positional = [
            str(key)
            for key in data
            if re.fullmatch(r"target_\d+", str(key), flags=re.IGNORECASE)
        ]
        if positional:
            raise ValueError(
                f"positional scalar target fields are forbidden without metadata: {positional}"
            )
        known_data_keys = {
            str(spec["data_key"]).lower()
            for spec in QM9_SCALAR_TARGET_METADATA.values()
        }
        present = [
            str(key) for key in data if str(key).lower() in known_data_keys
        ]
        if present:
            raise ValueError(
                "scalar target metadata is required for present property fields: "
                f"{present}"
            )
        return {}
    metadata = validate_scalar_target_metadata(scalar_target_metadata)
    if batch_size is None:
        raise ValueError("batch_size is required when extracting scalar target labels")
    labels = {}
    for name, spec in metadata.items():
        data_key = str(spec["data_key"])
        if data_key not in data:
            raise ValueError(f"missing declared scalar target data field {data_key!r}")
        value = _validate_scalar_target_tensor(
            name,
            data[data_key],
            batch_size=batch_size,
            num_columns=int(spec["num_columns"]),
        )
        labels[name] = value.detach().to(device=device).float()
    return labels


def resolve_repa_masks(data) -> tuple[torch.Tensor, torch.Tensor]:
    node_mask = data.get("repa_node_mask", data.get("heavy_atom_mask"))
    edge_mask = data.get("repa_edge_mask", data.get("heavy_atom_edge_mask"))
    missing = []
    if not torch.is_tensor(node_mask):
        missing.append("repa_node_mask|heavy_atom_mask")
    if not torch.is_tensor(edge_mask):
        missing.append("repa_edge_mask|heavy_atom_edge_mask")
    if missing:
        raise ValueError(f"Representation extraction is missing mask fields: {missing}")
    return node_mask.bool(), edge_mask.bool()


def dataset_sampling_inputs(dataloader) -> tuple[torch.Tensor, torch.Tensor]:
    """Return stable underlying split IDs and heavy-atom counts used by a loader."""
    dataset = dataloader.dataset
    if not hasattr(dataset, "data") or "heavy_atom_mask" not in dataset.data:
        raise ValueError("bounded QM9 extraction requires dataset.data['heavy_atom_mask']")
    total = len(dataset.data["heavy_atom_mask"])
    if "dataset_index" not in dataset.data:
        dataset.data["dataset_index"] = torch.arange(total, dtype=torch.long)
    if getattr(dataset, "perm", None) is None:
        included = torch.arange(int(dataset.num_pts), dtype=torch.long)
    else:
        included = dataset.perm[: int(dataset.num_pts)].detach().cpu().long()
    molecule_ids = dataset.data["dataset_index"][included].detach().cpu().long()
    heavy_counts = (
        dataset.data["heavy_atom_mask"][included].detach().cpu().bool().sum(dim=1).long()
    )
    return molecule_ids, heavy_counts


def build_extraction_sampling_manifest(dataloader, cli_args, dataset_name: str) -> dict | None:
    caps = {
        "node": cli_args.max_node_rows,
        "edge": cli_args.max_edge_rows,
        "graph": cli_args.max_graph_rows,
    }
    requested = cli_args.sampling_manifest is not None or any(value is not None for value in caps.values())
    if not requested:
        return None
    if cli_args.sampling_manifest is None:
        raise ValueError("bounded row caps require --sampling-manifest")
    molecule_ids, heavy_counts = dataset_sampling_inputs(dataloader)
    return load_or_create_sampling_manifest(
        cli_args.sampling_manifest,
        molecule_ids=molecule_ids,
        heavy_atom_counts=heavy_counts,
        spec=SamplingSpec(
            dataset=dataset_name,
            split=cli_args.split,
            strategy=cli_args.sampling_strategy,
            seed=int(cli_args.sampling_seed),
            min_heavy_atoms=int(cli_args.min_heavy_atoms),
            caps=caps,
        ),
    )


def batch_labels(
    data,
    repa_node_mask: torch.Tensor,
    repa_edge_mask: torch.Tensor,
    device: torch.device,
    bond_orders: torch.Tensor | None = None,
    scalar_target_metadata=None,
) -> dict:
    labels: dict[str, dict[str, torch.Tensor]] = {"node": {}, "edge": {}, "graph": {}}
    if "one_hot" in data:
        atom_type = atom_type_ids_from_one_hot(data["one_hot"], device=device)[repa_node_mask]
    else:
        atom_type = data["charges"].to(device=device).squeeze(-1).long()[repa_node_mask]
    labels["node"]["atom_type"] = atom_type.long()

    if bond_orders is not None:
        bond_orders = bond_orders.to(device=device, dtype=torch.long)
        heavy_pair_mask = repa_node_mask.unsqueeze(1) & repa_node_mask.unsqueeze(2)
        heavy_bonded = (bond_orders > 0) & heavy_pair_mask
        heavy_degree = heavy_bonded.long().sum(dim=2)[repa_node_mask]
        labels["node"]["degree"] = heavy_degree.long()
        labels["node"]["atom_type_degree"] = atom_type.long() * 16 + heavy_degree.long()

    positions = data["positions"].to(device=device).float()
    edge_bins = []
    for mol_idx in range(positions.shape[0]):
        flat_mask = repa_edge_mask[mol_idx].flatten().to(device=device)
        edge_bins.append(distance_bins_from_positions(positions[mol_idx])[flat_mask])
    if edge_bins:
        labels["edge"]["distance_bin"] = torch.cat(edge_bins).to(device=device)
    if bond_orders is not None:
        selected_orders = bond_orders[repa_edge_mask]
        labels["edge"]["bonded"] = (selected_orders > 0).long()
        labels["edge"]["bond_type"] = selected_orders.long()

    labels["graph"].update(
        graph_property_labels(
            data,
            device,
            scalar_target_metadata=scalar_target_metadata,
            batch_size=int(repa_node_mask.shape[0]),
        )
    )
    labels["graph"]["heavy_atom_count"] = repa_node_mask.sum(dim=1).long()
    return labels


def _batch_row_keys(
    molecule_ids: torch.Tensor,
    repa_node_mask: torch.Tensor,
    repa_edge_mask: torch.Tensor,
) -> dict[str, torch.Tensor]:
    """Build stable graph/node/ordered-edge identities in flattened tensor order."""
    molecule_ids = molecule_ids.detach().cpu().long().view(-1)
    node_mask = repa_node_mask.detach().cpu().bool()
    edge_mask = repa_edge_mask.detach().cpu().bool()
    if molecule_ids.numel() != node_mask.shape[0] or edge_mask.shape[0] != node_mask.shape[0]:
        raise ValueError("dataset_index and REPA masks must have the same batch dimension")

    graph_rows = []
    node_rows = []
    edge_rows = []
    for local_idx, molecule_id in enumerate(molecule_ids.tolist()):
        heavy_positions = torch.nonzero(node_mask[local_idx], as_tuple=False).view(-1).tolist()
        heavy_ordinal = {position: ordinal for ordinal, position in enumerate(heavy_positions)}
        graph_rows.append((molecule_id, -1, -1))
        node_rows.extend((molecule_id, ordinal, -1) for ordinal in range(len(heavy_positions)))
        for source, target in torch.nonzero(edge_mask[local_idx], as_tuple=False).tolist():
            if source not in heavy_ordinal or target not in heavy_ordinal:
                raise ValueError("REPA edge mask contains a non-heavy-atom endpoint")
            edge_rows.append((molecule_id, heavy_ordinal[source], heavy_ordinal[target]))

    def tensor(rows):
        return torch.tensor(rows, dtype=torch.long).reshape(-1, 3)

    return {"node": tensor(node_rows), "edge": tensor(edge_rows), "graph": tensor(graph_rows)}


def _row_key_sort_indices(row_key: torch.Tensor) -> torch.Tensor:
    order = torch.argsort(row_key[:, 2], stable=True)
    order = order[torch.argsort(row_key[order, 1], stable=True)]
    return order[torch.argsort(row_key[order, 0], stable=True)]


class ExtractionAccumulator:
    def __init__(self, meta: dict, sampling_manifest: dict | None = None):
        self.meta = dict(meta)
        self.sampling_manifest = sampling_manifest
        if sampling_manifest is not None:
            self.meta.update(
                {
                    "sampling_manifest_id": sampling_manifest["manifest_id"],
                    "sampling_protocol": sampling_manifest["config"]["protocol"],
                    "sampling_strategy": sampling_manifest["config"]["strategy"],
                    "sampling_seed": int(sampling_manifest["config"]["seed"]),
                    "min_heavy_atoms": int(sampling_manifest["config"]["min_heavy_atoms"]),
                    "sampling_caps": dict(sampling_manifest["config"]["caps"]),
                    "eligible_molecule_count": int(sampling_manifest["eligible_molecule_count"]),
                    "excluded_molecule_count": int(sampling_manifest["excluded_molecule_count"]),
                }
            )
            self.selected_rows = {
                level: selected_row_lookup(sampling_manifest, level)
                for level in ("node", "edge", "graph")
            }
        else:
            self.selected_rows = None
        self.states = defaultdict(lambda: defaultdict(list))
        self.targets = defaultdict(list)
        self.mol_ids = defaultdict(list)
        self.row_keys = defaultdict(list)
        self.labels = defaultdict(lambda: defaultdict(list))
        self.mol_offset = 0

    def add_batch(self, analysis_states: dict, data: dict, masks: dict, labels: dict) -> None:
        repa_node_mask = masks["node"].detach().cpu().bool()
        repa_edge_mask = masks["edge"].detach().cpu().bool()
        batch_size = int(repa_node_mask.shape[0])

        node_target = data["atomic_reprs"].detach().cpu().float()
        edge_target = data["edge_reprs"].detach().cpu().float()
        graph_target = data["cls_repr"].detach().cpu().float()
        graph_target = graph_target.reshape(batch_size, -1)

        if self.sampling_manifest is not None:
            if "dataset_index" not in data:
                raise ValueError("bounded extraction requires stable dataset_index values")
            row_keys = _batch_row_keys(data["dataset_index"], repa_node_mask, repa_edge_mask)
            selected_indices = {
                level: torch.tensor(
                    [
                        index
                        for index, key in enumerate(map(tuple, row_keys[level].tolist()))
                        if key in self.selected_rows[level]
                    ],
                    dtype=torch.long,
                )
                for level in ("node", "edge", "graph")
            }
        else:
            node_mol_ids = []
            edge_mol_ids = []
            for local_idx in range(batch_size):
                global_idx = self.mol_offset + local_idx
                node_mol_ids.append(
                    torch.full((int(repa_node_mask[local_idx].sum()),), global_idx, dtype=torch.long)
                )
                edge_mol_ids.append(
                    torch.full((int(repa_edge_mask[local_idx].sum()),), global_idx, dtype=torch.long)
                )
            graph_mol_ids = torch.arange(
                self.mol_offset, self.mol_offset + batch_size, dtype=torch.long
            )
            row_keys = None
            selected_indices = {
                "node": torch.arange(node_target.shape[0]),
                "edge": torch.arange(edge_target.shape[0]),
                "graph": torch.arange(graph_target.shape[0]),
            }

        targets = {"node": node_target, "edge": edge_target, "graph": graph_target}
        if row_keys is None:
            mol_ids = {
                "node": torch.cat(node_mol_ids) if node_mol_ids else torch.empty(0, dtype=torch.long),
                "edge": torch.cat(edge_mol_ids) if edge_mol_ids else torch.empty(0, dtype=torch.long),
                "graph": graph_mol_ids,
            }
        else:
            mol_ids = {level: row_keys[level][:, 0] for level in row_keys}

        for level in ("node", "edge", "graph"):
            expected_rows = row_keys[level].shape[0] if row_keys is not None else targets[level].shape[0]
            if targets[level].shape[0] != expected_rows:
                raise ValueError(
                    f"{level} target/row-key mismatch: {targets[level].shape[0]} vs "
                    f"{expected_rows}"
                )
            indices = selected_indices[level]
            self.targets[level].append(targets[level][indices])
            self.mol_ids[level].append(mol_ids[level][indices])
            if row_keys is not None:
                self.row_keys[level].append(row_keys[level][indices])
        for level, level_labels in labels.items():
            for name, value in level_labels.items():
                indices = selected_indices[level].to(value.device)
                self.labels[level][name].append(value.detach()[indices].cpu())
        for layer_id, state in analysis_states.items():
            if "node_raw" in state:
                indices = selected_indices["node"].to(state["node_raw"].device)
                self.states[int(layer_id)]["node"].append(
                    state["node_raw"].detach()[indices].cpu().float()
                )
            if "edge_raw" in state:
                indices = selected_indices["edge"].to(state["edge_raw"].device)
                self.states[int(layer_id)]["edge"].append(
                    state["edge_raw"].detach()[indices].cpu().float()
                )
            if "graph_raw" in state:
                indices = selected_indices["graph"].to(state["graph_raw"].device)
                self.states[int(layer_id)]["graph"].append(
                    state["graph_raw"].detach()[indices].cpu().float()
                )
        self.mol_offset += batch_size

    def finalize(self) -> dict:
        if self.sampling_manifest is not None:
            for level in ("node", "edge", "graph"):
                actual = sum(part.shape[0] for part in self.targets.get(level, []))
                expected = int(self.sampling_manifest["levels"][level]["selected_count"])
                if actual != expected:
                    raise ValueError(
                        f"{level} selected row count mismatch: expected {expected}, got {actual}"
                    )
        extraction = make_empty_extraction(self.meta)
        target = {level: torch.cat(parts, dim=0) for level, parts in self.targets.items()}
        mol_id = {level: torch.cat(parts, dim=0) for level, parts in self.mol_ids.items()}
        row_key = {
            level: torch.cat(parts, dim=0) for level, parts in self.row_keys.items()
        }
        labels = {
            level: {name: torch.cat(parts, dim=0) for name, parts in by_name.items()}
            for level, by_name in self.labels.items()
        }
        if row_key:
            for level, keys in row_key.items():
                order = _row_key_sort_indices(keys)
                row_key[level] = keys[order]
                target[level] = target[level][order]
                mol_id[level] = mol_id[level][order]
                labels[level] = {
                    name: value[order] for name, value in labels.get(level, {}).items()
                }
        for layer_id, by_level in sorted(self.states.items()):
            for level, x_parts in by_level.items():
                x = torch.cat(x_parts, dim=0)
                if level in row_key:
                    x = x[_row_key_sort_indices(torch.cat(self.row_keys[level], dim=0))]
                block = ensure_level_block(
                    x,
                    target[level],
                    mol_id[level],
                    labels.get(level, {}),
                    row_key=row_key.get(level),
                )
                add_layer_level(extraction, layer_id, level, block)
        validate_extraction(extraction)
        return extraction


def iter_reproducible_batches(dataloader, seed: int):
    """Iterate a loader with a deterministic sampler/worker seed, then restore RNG state."""
    generator_state = torch.random.get_rng_state()
    torch.manual_seed(int(seed))
    try:
        yield from dataloader
    finally:
        torch.random.set_rng_state(generator_state)


def output_path_for(cli_args, backbone: str, split: str, timestep: float, noise_seed: int) -> Path:
    if cli_args.out is not None:
        if len(cli_args.timesteps) != 1 or len(cli_args.noise_seeds) != 1:
            raise ValueError("--out can only be used with one timestep and one noise seed; use --out-dir otherwise")
        return cli_args.out
    if cli_args.out_dir is None:
        raise ValueError("pass --out or --out-dir")
    timestep_tag = str(timestep).replace(".", "p")
    return (
        cli_args.out_dir
        / backbone
        / cli_args.variant
        / f"{split}_t{timestep_tag}_seed{noise_seed}.pt"
    )


def validate_experiment_id(experiment_id: str | None) -> str:
    if not experiment_id:
        raise ValueError("--experiment-id is required for formal and checkpoint-pending runs")
    if re.fullmatch(r"[A-Za-z0-9._-]+", experiment_id) is None:
        raise ValueError("--experiment-id may contain only letters, digits, '.', '_' and '-'")
    return experiment_id


def canonical_conditioning(values) -> list[str]:
    if values is None:
        return []
    if isinstance(values, str):
        values = [values]
    return sorted({str(value).strip().lower() for value in values})


def formal_target_fields_from_batch(data: dict) -> dict:
    """Describe target representations using tensors already loaded by the dataset."""
    required = ("atomic_reprs", "edge_reprs", "cls_repr")
    missing = [key for key in required if key not in data]
    if missing:
        raise ValueError(f"Representation extraction requires target fields: {missing}")
    return {
        "target_encoder": "unimolv2_1.1B",
        "target_feature_dims": {
            "node": int(data["atomic_reprs"].shape[-1]),
            "edge": int(data["edge_reprs"].shape[-1]),
            "graph": int(data["cls_repr"].shape[-1]),
        },
    }


def _write_json_atomic(payload: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    temporary.replace(path)


def _partial_manifest_path(cli_args, backbone: str) -> Path:
    if cli_args.partial_manifest_dir is None:
        raise ValueError("--partial-manifest-dir is required when --checkpoint is absent")
    experiment_id = validate_experiment_id(cli_args.experiment_id)
    return (
        cli_args.partial_manifest_dir.resolve()
        / backbone
        / cli_args.variant
        / experiment_id
        / f"{cli_args.split}.json"
    )


def preflight_edm_style(
    *,
    backbone: str,
    cli_args,
    model_builder: str,
    edge_scope: str,
) -> Path:
    """Validate the real extraction path without emitting representation features."""
    manifest_path = _partial_manifest_path(cli_args, backbone)
    experiment_id = validate_experiment_id(cli_args.experiment_id)
    if cli_args.args_pickle is not None:
        cli_args.args_pickle = cli_args.args_pickle.resolve()
    if cli_args.package_root is None:
        raise ValueError("--package-root is required for checkpoint-pending preflight")
    package_root = cli_args.package_root.resolve()
    stages: list[dict] = []
    manifest = {
        "artifact_kind": "partial",
        "run_status": "preflight_running",
        "experiment_id": experiment_id,
        "backbone": backbone,
        "variant": cli_args.variant,
        "checkpoint": None,
        "checkpoint_status": "pending",
        "split": cli_args.split,
        "timesteps": [float(value) for value in cli_args.timesteps],
        "noise_seeds": [int(value) for value in cli_args.noise_seeds],
        "edge_scope": edge_scope,
        "data_seed": int(cli_args.data_seed),
        "expected_formal_output": str(cli_args.out_dir.resolve()) if cli_args.out_dir is not None else None,
        "stages": stages,
    }
    previous_cwd = Path.cwd()
    inserted_path = False
    try:
        sys.path.insert(0, str(package_root))
        inserted_path = True
        os.chdir(package_root)

        from configs.datasets_config import get_dataset_info
        from qm9 import dataset
        from qm9.utils import compute_mean_mad

        if model_builder == "edm":
            from qm9.models import get_model
        elif model_builder == "geoldm":
            from qm9.models import get_latent_diffusion, get_model
        else:
            raise ValueError(model_builder)

        args_pickle = resolve_args_pickle(None, cli_args.args_pickle)
        train_args = apply_runtime_overrides(load_training_args(args_pickle), cli_args)
        stages.append({"name": "training_args", "status": "passed", "path": str(args_pickle)})

        device = torch.device(
            cli_args.device
            if torch.cuda.is_available() or str(cli_args.device).startswith("cpu")
            else "cpu"
        )
        dtype = torch.float32
        dataset_info = get_dataset_info(train_args.dataset, train_args.remove_h)
        torch.manual_seed(int(cli_args.data_seed))
        dataloaders, _charge_scale = dataset.retrieve_dataloaders(train_args)
        if cli_args.split not in dataloaders:
            raise KeyError(f"split {cli_args.split!r} not in dataloaders: {sorted(dataloaders)}")
        data_dummy = next(iter(dataloaders["train"]))
        stages.append({"name": "dataloader", "status": "passed", "split": cli_args.split})

        required = ("atomic_reprs", "edge_reprs", "cls_repr")
        missing = [key for key in required if key not in data_dummy]
        if missing:
            raise ValueError(f"Representation extraction requires qm9_repa-style data. Missing keys: {missing}")
        resolve_repa_masks(data_dummy)
        target_fields = formal_target_fields_from_batch(data_dummy)
        target_fields["scalar_target_metadata"] = scalar_target_metadata_for_dataset(
            train_args.dataset,
            data_dummy,
            batch_size=int(data_dummy["cls_repr"].shape[0]),
        )
        manifest.update(target_fields)
        stages.append({"name": "batch_schema", "status": "passed", "required_keys": list(required)})

        if len(getattr(train_args, "conditioning", [])) > 0:
            property_norms = compute_mean_mad(dataloaders, train_args.conditioning, train_args.dataset)
            from qm9.utils import prepare_context

            context_dummy = prepare_context(train_args.conditioning, data_dummy, property_norms)
            train_args.context_node_nf = context_dummy.size(2)
        else:
            property_norms = None
            train_args.context_node_nf = 0

        if model_builder == "geoldm" and getattr(train_args, "train_diffusion", False):
            model, _nodes_dist, _prop_dist = get_latent_diffusion(
                train_args, device, dataset_info, dataloaders["train"], True
            )
        else:
            model, _nodes_dist, _prop_dist = get_model(
                train_args, device, dataset_info, dataloaders["train"]
            )
        model = model.to(device)
        model.eval()
        stages.append({"name": "model_construction", "status": "passed"})

        data = next(iter(dataloaders[cli_args.split]))
        x, h, node_mask, edge_mask = clean_input_tensors(train_args, data, device, dtype)
        context = build_context(train_args, data, property_norms, device, dtype)
        x_denoise, h_denoise = latent_or_observed_xh(
            model, x, h, node_mask, edge_mask, context
        )
        raw_node_mask, raw_edge_mask = resolve_repa_masks(data)
        repa_node_mask = raw_node_mask.to(device=device)
        repa_edge_mask = raw_edge_mask.to(device=device)
        t, z_t = make_noisy_state(
            model,
            x_denoise,
            h_denoise,
            node_mask,
            float(cli_args.timesteps[0]),
            int(cli_args.noise_seeds[0]),
            0,
        )
        with torch.no_grad():
            outputs = model.dynamics._forward(
                t,
                z_t,
                node_mask,
                edge_mask,
                context,
                pretrain_node_mask=repa_node_mask,
                pretrain_pair_mask=repa_edge_mask,
                return_analysis=True,
            )
        if not isinstance(outputs, tuple) or not isinstance(outputs[-1], dict):
            raise TypeError("minimal return_analysis forward did not return an analysis-state dict")
        stages.append(
            {
                "name": "minimal_forward",
                "status": "passed",
                "analysis_layers": sorted(int(layer_id) for layer_id in outputs[-1]),
            }
        )
        manifest.update(
            {
                "run_status": "pending_checkpoint",
                "dataset": train_args.dataset,
                "conditioning": canonical_conditioning(getattr(train_args, "conditioning", [])),
                "device": str(device),
            }
        )
    except Exception as exc:
        manifest.update(
            {
                "run_status": "preflight_failed",
                "error_type": type(exc).__name__,
                "error": str(exc),
            }
        )
        _write_json_atomic(manifest, manifest_path)
        raise
    finally:
        os.chdir(previous_cwd)
        if inserted_path and sys.path and sys.path[0] == str(package_root):
            sys.path.pop(0)

    _write_json_atomic(manifest, manifest_path)
    print(f"Wrote checkpoint-pending preflight manifest: {manifest_path}")
    return manifest_path


@_restore_extractor_process_state
def extract_edm_style(
    *,
    backbone: str,
    cli_args,
    model_builder: str,
    edge_scope: str,
) -> list[Path]:
    validate_experiment_id(cli_args.experiment_id)
    if cli_args.analysis_source_sha256 is None:
        raise ValueError("formal extraction requires --analysis-source-sha256")
    if cli_args.checkpoint is None:
        raise ValueError("formal extraction requires --checkpoint; use checkpoint-pending preflight otherwise")
    if cli_args.checkpoint is not None:
        cli_args.checkpoint = cli_args.checkpoint.resolve()
    if cli_args.args_pickle is not None:
        cli_args.args_pickle = cli_args.args_pickle.resolve()
    if cli_args.out is not None:
        cli_args.out = cli_args.out.resolve()
    if cli_args.out_dir is not None:
        cli_args.out_dir = cli_args.out_dir.resolve()
    if cli_args.out is None and cli_args.out_dir is None:
        raise ValueError("pass --out for single-file output or --out-dir for sharded output")
    if cli_args.package_root is None:
        raise ValueError("--package-root is required for full extraction")
    package_root = cli_args.package_root.resolve()
    sys.path.insert(0, str(package_root))
    os.chdir(package_root)

    from configs.datasets_config import get_dataset_info
    from qm9 import bond_analyze, dataset
    from qm9.utils import compute_mean_mad

    if model_builder == "edm":
        from qm9.models import get_model
    elif model_builder == "geoldm":
        from qm9.models import get_latent_diffusion, get_model
    else:
        raise ValueError(model_builder)

    args_pickle = resolve_args_pickle(cli_args.checkpoint, cli_args.args_pickle)
    train_args = apply_runtime_overrides(load_training_args(args_pickle), cli_args)
    device = torch.device(cli_args.device if torch.cuda.is_available() or str(cli_args.device).startswith("cpu") else "cpu")
    dtype = torch.float32

    dataset_info = get_dataset_info(train_args.dataset, train_args.remove_h)
    torch.manual_seed(int(cli_args.data_seed))
    dataloaders, _charge_scale = dataset.retrieve_dataloaders(train_args)
    if cli_args.split not in dataloaders:
        raise KeyError(f"split {cli_args.split!r} not in dataloaders: {sorted(dataloaders)}")
    data_dummy = next(iter(dataloaders["train"]))
    if len(getattr(train_args, "conditioning", [])) > 0:
        property_norms = compute_mean_mad(dataloaders, train_args.conditioning, train_args.dataset)
        from qm9.utils import prepare_context

        context_dummy = prepare_context(train_args.conditioning, data_dummy, property_norms)
        train_args.context_node_nf = context_dummy.size(2)
    else:
        property_norms = None
        train_args.context_node_nf = 0

    if model_builder == "geoldm" and getattr(train_args, "train_diffusion", False):
        has_precomputed = all(key in data_dummy for key in ["atomic_reprs", "edge_reprs", "cls_repr"])
        model, _nodes_dist, _prop_dist = get_latent_diffusion(
            train_args, device, dataset_info, dataloaders["train"], has_precomputed
        )
    else:
        model, _nodes_dist, _prop_dist = get_model(train_args, device, dataset_info, dataloaders["train"])
    model = model.to(device)
    checkpoint_info = load_checkpoint_state(
        model,
        cli_args.checkpoint,
        device,
        strict=cli_args.strict_load,
    )
    model.eval()

    required = ("atomic_reprs", "edge_reprs", "cls_repr")
    missing = [key for key in required if key not in data_dummy]
    if missing:
        raise ValueError(f"Representation extraction requires qm9_repa-style data. Missing keys: {missing}")
    resolve_repa_masks(data_dummy)
    target_fields = formal_target_fields_from_batch(data_dummy)
    target_fields["scalar_target_metadata"] = scalar_target_metadata_for_dataset(
        train_args.dataset,
        data_dummy,
        batch_size=int(data_dummy["cls_repr"].shape[0]),
    )
    sampling_manifest = build_extraction_sampling_manifest(
        dataloaders[cli_args.split], cli_args, train_args.dataset
    )

    written = []
    checkpoint_name = str(cli_args.checkpoint)
    for timestep in cli_args.timesteps:
        for noise_seed in cli_args.noise_seeds:
            accumulator = ExtractionAccumulator(
                {
                    "formal_protocol": FORMAL_PROTOCOL,
                    "experiment_id": cli_args.experiment_id,
                    "artifact_kind": "formal",
                    "run_status": "complete",
                    "backbone": backbone,
                    "variant": cli_args.variant,
                    "checkpoint": checkpoint_name,
                    **checkpoint_info,
                    "dataset": train_args.dataset,
                    "conditioning": canonical_conditioning(getattr(train_args, "conditioning", [])),
                    "split": cli_args.split,
                    "timestep": float(timestep),
                    "noise_seed": int(noise_seed),
                    "edge_scope": edge_scope,
                    **target_fields,
                    "analysis_source_sha256": cli_args.analysis_source_sha256,
                    "data_seed": int(cli_args.data_seed),
                },
                sampling_manifest=sampling_manifest,
            )
            sample_count = 0
            batches = iter_reproducible_batches(dataloaders[cli_args.split], cli_args.data_seed)
            try:
                with torch.no_grad():
                    for batch_index, data in enumerate(batches):
                        if cli_args.max_batches is not None and batch_index >= cli_args.max_batches:
                            break
                        x, h, node_mask, edge_mask = clean_input_tensors(train_args, data, device, dtype)
                        context = build_context(train_args, data, property_norms, device, dtype)
                        x_denoise, h_denoise = latent_or_observed_xh(
                            model, x, h, node_mask, edge_mask, context
                        )
                        raw_repa_node_mask, raw_repa_edge_mask = resolve_repa_masks(data)
                        repa_node_mask = raw_repa_node_mask.to(device=device, non_blocking=True)
                        repa_edge_mask = raw_repa_edge_mask.to(device=device, non_blocking=True)
                        atom_type_ids = atom_type_ids_from_one_hot(data["one_hot"])
                        bond_orders = infer_bond_orders_from_geometry(
                            data["positions"],
                            atom_type_ids,
                            dataset_info["atom_decoder"],
                            raw_repa_node_mask,
                            lambda atom1, atom2, distance: bond_analyze.get_bond_order(
                                atom1, atom2, distance, check_exists=True
                            ),
                        )
                        labels = batch_labels(
                            data,
                            repa_node_mask,
                            repa_edge_mask,
                            device,
                            bond_orders=bond_orders,
                            scalar_target_metadata=target_fields[
                                "scalar_target_metadata"
                            ],
                        )
                        t, z_t = make_noisy_state(
                            model, x_denoise, h_denoise, node_mask, timestep, noise_seed, batch_index
                        )
                        outputs = model.dynamics._forward(
                            t,
                            z_t,
                            node_mask,
                            edge_mask,
                            context,
                            pretrain_node_mask=repa_node_mask,
                            pretrain_pair_mask=repa_edge_mask,
                            return_analysis=True,
                        )
                        if not isinstance(outputs, tuple):
                            raise TypeError("dynamics._forward(return_analysis=True) must return a tuple")
                        analysis_states = outputs[-1]
                        accumulator.add_batch(
                            analysis_states,
                            {
                                "atomic_reprs": data["atomic_reprs"],
                                "edge_reprs": data["edge_reprs"],
                                "cls_repr": data["cls_repr"],
                                **(
                                    {"dataset_index": data["dataset_index"]}
                                    if "dataset_index" in data
                                    else {}
                                ),
                            },
                            {"node": repa_node_mask, "edge": repa_edge_mask},
                            labels,
                        )
                        sample_count += int(x.shape[0])
                        if cli_args.max_samples is not None and sample_count >= cli_args.max_samples:
                            break
            finally:
                batches.close()
            extraction = accumulator.finalize()
            if cli_args.out is not None:
                out_path = output_path_for(cli_args, backbone, cli_args.split, timestep, noise_seed)
                save_extraction(extraction, out_path)
                written.append(out_path)
                print(f"Wrote {backbone} extraction: {out_path}")
            else:
                shard_paths = save_sharded_extraction(extraction, cli_args.out_dir)
                written.extend(shard_paths)
                split_dir = shard_paths[0].parent if shard_paths else cli_args.out_dir
                print(f"Wrote {backbone} sharded extraction under {split_dir}")
    return written
