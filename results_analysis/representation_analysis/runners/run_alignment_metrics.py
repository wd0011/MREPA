"""Compute test-set CKA/CKNNA metrics from extracted representation files."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from results_analysis.representation_analysis.shared.io import iter_feature_blocks, write_csv
from results_analysis.representation_analysis.shared.coverage import (
    validate_coverage,
    write_expected_coverage,
)
from results_analysis.representation_analysis.shared.metrics import (
    CKNNA_PROTOCOL,
    DEFAULT_CKNNA_SEEDS,
    PERMUTATION_PROTOCOL,
    UNCERTAINTY_PROTOCOL,
    cluster_delete_d_alignment,
    cluster_permutation_alignment,
    cknna_many_with_metadata,
    cpu_thread_scope,
    linear_cka,
    resolve_compute_device,
)
from results_analysis.representation_analysis.shared.layer_protocol import (
    validate_complete_layer_grid,
)


def validate_alignment_feature_layers(
    records, *, expected_num_layers: int
) -> tuple[int, ...]:
    """Validate complete layers independently for every alignment feature cell."""
    rows = []
    for record in records:
        meta = record["meta"]
        rows.append(
            {
                "experiment_id": meta.get("experiment_id", "legacy"),
                "backbone": meta["backbone"],
                "variant": meta["variant"],
                "split": meta["split"],
                "timestep": meta["timestep"],
                "noise_seed": meta["noise_seed"],
                "sampling_strategy": meta.get("sampling_strategy", "legacy"),
                "level": record["level"],
                "layer_id": record["layer_id"],
            }
        )
    return validate_complete_layer_grid(
        rows,
        expected_num_layers=expected_num_layers,
        group_fields=(
            "experiment_id",
            "backbone",
            "variant",
            "split",
            "timestep",
            "noise_seed",
            "sampling_strategy",
            "level",
        ),
        source="alignment feature",
    )


def feature_logical_key(record: dict) -> tuple:
    meta = record["meta"]
    return (
        meta.get("experiment_id", "legacy"),
        meta.get("checkpoint", "unknown"),
        meta["backbone"],
        meta["variant"],
        meta["split"],
        meta["timestep"],
        meta["noise_seed"],
        meta.get("sampling_strategy", "legacy"),
        meta.get("sampling_manifest_id", "legacy"),
        int(record["layer_id"]),
        record["level"],
    )


def _base_row_for_feature(record: dict, levels: set[str]) -> dict | None:
    meta = record["meta"]
    level = record["level"]
    if level not in levels:
        return None
    block = record["block"]
    mol_id = block.get("mol_id")
    if torch.is_tensor(mol_id) and mol_id.numel() > 0:
        _unique_molecules, rows_per_molecule = torch.unique(mol_id.long(), return_counts=True)
        n_unique_molecules = int(rows_per_molecule.numel())
        rows_per_molecule_min = int(rows_per_molecule.min())
        rows_per_molecule_median = float(rows_per_molecule.float().median())
        rows_per_molecule_max = int(rows_per_molecule.max())
    else:
        n_unique_molecules = None
        rows_per_molecule_min = None
        rows_per_molecule_median = None
        rows_per_molecule_max = None
    sampling_caps = meta.get("sampling_caps", {})
    return {
        "source": record["source"],
        "formal_protocol": meta.get("formal_protocol", "legacy"),
        "experiment_id": meta.get("experiment_id", "legacy"),
        "artifact_kind": meta.get("artifact_kind", "legacy"),
        "run_status": meta.get("run_status", "complete"),
        "backbone": meta["backbone"],
        "variant": meta["variant"],
        "checkpoint": meta.get("checkpoint", "unknown"),
        "checkpoint_sha256": meta.get("checkpoint_sha256", "legacy"),
        "checkpoint_status": meta.get("checkpoint_status", "legacy_unknown"),
        "checkpoint_missing_keys": json.dumps(meta.get("checkpoint_missing_keys", []), separators=(",", ":")),
        "checkpoint_unexpected_keys": json.dumps(
            meta.get("checkpoint_unexpected_keys", []), separators=(",", ":")
        ),
        "dataset": meta.get("dataset", "unknown"),
        "conditioning": json.dumps(meta.get("conditioning", []), separators=(",", ":")),
        "target_encoder": meta.get("target_encoder", "unknown"),
        "target_feature_dims": json.dumps(
            meta.get("target_feature_dims", {}), sort_keys=True, separators=(",", ":")
        ),
        "scalar_target_metadata": json.dumps(
            meta.get("scalar_target_metadata", {}),
            sort_keys=True,
            separators=(",", ":"),
        ),
        "analysis_source_sha256": meta.get("analysis_source_sha256", "legacy"),
        "data_seed": int(meta.get("data_seed", 0)),
        "split": meta["split"],
        "timestep": meta["timestep"],
        "noise_seed": meta["noise_seed"],
        "layer_id": record["layer_id"],
        "level": level,
        "edge_scope": meta["edge_scope"],
        "n_samples": int(block["x"].shape[0]),
        "n_unique_molecules": n_unique_molecules,
        "rows_per_molecule_min": rows_per_molecule_min,
        "rows_per_molecule_median": rows_per_molecule_median,
        "rows_per_molecule_max": rows_per_molecule_max,
        "sampling_manifest_id": meta.get("sampling_manifest_id", "legacy"),
        "sampling_protocol": meta.get("sampling_protocol", "legacy"),
        "sampling_strategy": meta.get("sampling_strategy", "legacy"),
        "sampling_seed": meta.get("sampling_seed"),
        "min_heavy_atoms": meta.get("min_heavy_atoms"),
        "eligible_molecule_count": meta.get("eligible_molecule_count"),
        "excluded_molecule_count": meta.get("excluded_molecule_count"),
        "requested_level_cap": sampling_caps.get(level),
        "stratum": "all",
    }


def row_for_feature(
    record: dict,
    levels: set[str],
    metrics: set[str],
    *,
    cknna_k: int = 10,
    cknna_max_samples: int = 10_000,
    cknna_seeds=DEFAULT_CKNNA_SEEDS,
    compute_device: torch.device | None = None,
    metrics_threads: int | None = None,
) -> dict | None:
    row = _base_row_for_feature(record, levels)
    if row is None:
        return None
    level = record["level"]
    block = record["block"]
    device = compute_device or torch.device("cpu")
    x = block["x"].to(device=device, dtype=torch.float32)
    target = block["target"].to(device=device, dtype=torch.float32)
    row["metrics_device"] = str(device)
    row["metrics_threads"] = int(metrics_threads or torch.get_num_threads())
    row["metrics_dtype"] = "float32"
    if "cka" in metrics:
        row["cka"] = linear_cka(x, target)
    if "cknna" in metrics:
        result = cknna_many_with_metadata(
            x,
            target,
            seeds=cknna_seeds,
            k=cknna_k,
            max_samples=cknna_max_samples,
        )
        row["cknna_protocol"] = CKNNA_PROTOCOL
        row["cknna_k"] = int(cknna_k)
        row["cknna_max_samples"] = int(cknna_max_samples)
        row["cknna_seeds"] = json.dumps(list(cknna_seeds), separators=(",", ":"))
        row["cknna_effective_seeds"] = json.dumps(
            result["effective_seeds"], separators=(",", ":")
        )
        row["cknna_effective_compute_count"] = result["effective_compute_count"]
        row["cknna_subsampling_active"] = result["subsampling_active"]
        row["cknna_n_samples"] = result["n_samples"]
        row["cknna_mean"] = result["mean"]
        row["cknna_std"] = result["std"]
    row["metric_status"] = "complete"
    row["skip_reason"] = ""
    return row


def expected_rows_for_feature(
    record: dict,
    levels: set[str],
    metrics: set[str],
    *,
    stratify_labels: set[str],
    min_stratum_samples: int,
    cknna_k: int,
) -> list[dict]:
    base = _base_row_for_feature(record, levels)
    if base is None:
        return []
    key_fields = {
        name: base[name]
        for name in (
            "experiment_id",
            "backbone",
            "variant",
            "timestep",
            "noise_seed",
            "sampling_strategy",
            "sampling_manifest_id",
            "layer_id",
            "level",
            "stratum",
        )
    }
    required = []
    if "cka" in metrics:
        required.append("cka")
    if "cknna" in metrics:
        required.extend(["cknna_mean", "cknna_std"])
    expectations = [
        {**key_fields, "expected_status": "complete", "required_fields": required}
    ]
    block = record["block"]
    for label_name in sorted(stratify_labels):
        values = block.get("labels", {}).get(label_name)
        if not torch.is_tensor(values) or values.ndim == 0 or values.shape[0] != block["x"].shape[0]:
            continue
        for value in torch.unique(values.view(-1), sorted=True).tolist():
            n_rows = int((values.view(-1) == value).sum())
            minimum = max(
                int(min_stratum_samples), int(cknna_k) + 1 if "cknna" in metrics else 2
            )
            status = "complete" if n_rows >= minimum else "skipped"
            expectation = {
                **key_fields,
                "stratum": f"{label_name}={value}",
                "expected_status": status,
                "required_fields": required if status == "complete" else ["skip_reason"],
            }
            if status == "complete":
                expectation["allowed_statuses"] = ["complete", "skipped"]
            expectations.append(expectation)
    return expectations


def stratified_rows_for_feature(
    record: dict,
    levels: set[str],
    metrics: set[str],
    *,
    stratify_labels: set[str],
    min_stratum_samples: int,
    cknna_k: int,
    cknna_max_samples: int,
    cknna_seeds,
    compute_device: torch.device | None = None,
    metrics_threads: int | None = None,
) -> list[dict]:
    aggregate = row_for_feature(
        record,
        levels,
        metrics,
        cknna_k=cknna_k,
        cknna_max_samples=cknna_max_samples,
        cknna_seeds=cknna_seeds,
        compute_device=compute_device,
        metrics_threads=metrics_threads,
    )
    if aggregate is None:
        return []
    rows = [aggregate]
    block = record["block"]
    for label_name in sorted(stratify_labels):
        values = block.get("labels", {}).get(label_name)
        if not torch.is_tensor(values) or values.ndim == 0 or values.shape[0] != block["x"].shape[0]:
            continue
        for value in torch.unique(values.view(-1), sorted=True).tolist():
            mask = values.view(-1) == value
            n_rows = int(mask.sum())
            stratum = f"{label_name}={value}"
            minimum = max(int(min_stratum_samples), int(cknna_k) + 1 if "cknna" in metrics else 2)
            if n_rows < minimum:
                skipped = {
                    key: aggregate[key]
                    for key in aggregate
                    if key
                    not in {
                        "cka",
                        "cknna_mean",
                        "cknna_std",
                        "cknna_n_samples",
                    }
                }
                selected_molecules = block.get("mol_id")
                skipped.update(
                    {
                        "stratum": stratum,
                        "stratum_label": label_name,
                        "stratum_value": value,
                        "n_samples": n_rows,
                        "n_unique_molecules": (
                            int(torch.unique(selected_molecules[mask]).numel())
                            if torch.is_tensor(selected_molecules)
                            else None
                        ),
                        "metric_status": "skipped",
                        "skip_reason": "insufficient_stratum_samples",
                    }
                )
                rows.append(skipped)
                continue

            selected_block = {
                key: value_tensor[mask] if torch.is_tensor(value_tensor) and value_tensor.shape[0] == mask.shape[0] else value_tensor
                for key, value_tensor in block.items()
                if key != "labels"
            }
            selected_block["labels"] = {
                name: label_value[mask]
                if torch.is_tensor(label_value) and label_value.shape[0] == mask.shape[0]
                else label_value
                for name, label_value in block.get("labels", {}).items()
            }
            selected_record = {**record, "block": selected_block}
            try:
                row = row_for_feature(
                    selected_record,
                    levels,
                    metrics,
                    cknna_k=cknna_k,
                    cknna_max_samples=cknna_max_samples,
                    cknna_seeds=cknna_seeds,
                    compute_device=compute_device,
                    metrics_threads=metrics_threads,
                )
            except ValueError as exc:
                row = {
                    **aggregate,
                    "n_samples": n_rows,
                    "metric_status": "skipped",
                    "skip_reason": f"degenerate_stratum:{type(exc).__name__}",
                }
                for key in ("cka", "cknna_mean", "cknna_std", "cknna_n_samples"):
                    row.pop(key, None)
            row.update(
                {
                    "stratum": stratum,
                    "stratum_label": label_name,
                    "stratum_value": value,
                }
            )
            rows.append(row)
    return rows


def uncertainty_row_for_feature(
    record: dict,
    levels: set[str],
    metrics: set[str],
    *,
    cknna_k: int,
    cknna_max_samples: int,
    cknna_seeds,
    resampling_replicates: int,
    resampling_seed: int,
    subsample_fraction: float,
    compute_device: torch.device,
    metrics_threads: int,
) -> dict | None:
    row = row_for_feature(
        record,
        levels,
        metrics,
        cknna_k=cknna_k,
        cknna_max_samples=cknna_max_samples,
        cknna_seeds=cknna_seeds,
        compute_device=compute_device,
        metrics_threads=metrics_threads,
    )
    if row is None:
        return None
    block = record["block"]
    resampling_metrics = tuple(
        name for name in ("cka", "cknna") if name in metrics
    )
    results = cluster_delete_d_alignment(
        block["x"].to(device=compute_device, dtype=torch.float32),
        block["target"].to(device=compute_device, dtype=torch.float32),
        block["mol_id"],
        metrics=resampling_metrics,
        replicates=resampling_replicates,
        seed=resampling_seed,
        retain_fraction=subsample_fraction,
        k=cknna_k,
        max_samples=cknna_max_samples,
    )
    first_result = next(iter(results.values()))
    row["resampling_protocol"] = UNCERTAINTY_PROTOCOL
    row["resampling_replicates"] = int(resampling_replicates)
    row["resampling_seed"] = int(resampling_seed)
    row["subsample_fraction"] = float(subsample_fraction)
    row["total_clusters"] = first_result["total_clusters"]
    row["retained_clusters"] = first_result["retained_clusters"]
    row["deleted_clusters"] = first_result["deleted_clusters"]
    row["resampling_plan_sha256"] = first_result["resampling_plan_sha256"]
    for metric, result in results.items():
        row[f"{metric}_resample_values"] = json.dumps(
            result["values"], separators=(",", ":")
        )
        row[f"{metric}_resample_mean"] = result["mean"]
        row[f"{metric}_resample_std"] = result["std"]
    return row


def permutation_row_for_feature(
    record: dict,
    levels: set[str],
    *,
    cknna_k: int,
    cknna_max_samples: int,
    resampling_replicates: int,
    resampling_seed: int,
    compute_device: torch.device,
    metrics_threads: int,
) -> dict | None:
    """Build one size-matched molecule-block CKNNA null row."""
    row = _base_row_for_feature(record, levels)
    if row is None:
        return None
    block = record["block"]
    result = cluster_permutation_alignment(
        block["x"].to(device=compute_device, dtype=torch.float32),
        block["target"].to(device=compute_device, dtype=torch.float32),
        block["mol_id"],
        replicates=resampling_replicates,
        seed=resampling_seed,
        k=cknna_k,
        max_samples=cknna_max_samples,
    )
    row.update(
        {
            "metrics_device": str(compute_device),
            "metrics_threads": int(metrics_threads),
            "metrics_dtype": "float32",
            "cknna_protocol": CKNNA_PROTOCOL,
            "cknna_k": int(cknna_k),
            "cknna_max_samples": int(cknna_max_samples),
            "permutation_protocol": PERMUTATION_PROTOCOL,
            "permutation_replicates": int(resampling_replicates),
            "permutation_seed": int(resampling_seed),
            "permutation_plan_sha256": result["permutation_plan_sha256"],
            "permutation_eligible_rows": result["eligible_rows"],
            "permutation_excluded_rows": result["excluded_rows"],
            "permutation_eligible_clusters": result["eligible_clusters"],
            "permutation_excluded_clusters": result[
                "excluded_singleton_strata_clusters"
            ],
            "permutation_size_strata": result["size_strata"],
            "permutation_eligible_size_strata": result["eligible_size_strata"],
            "cknna_observed": result["observed"],
            "cknna_null_values": json.dumps(
                result["null_values"], separators=(",", ":")
            ),
            "cknna_null_mean": result["null_mean"],
            "cknna_null_std": result["null_std"],
            "cknna_null_q025": result["null_q025"],
            "cknna_null_q975": result["null_q975"],
            "cknna_observed_minus_null_mean": result["observed_minus_null_mean"],
            "cknna_standardized_separation": result["standardized_separation"],
            "cknna_empirical_upper_tail_p": result["empirical_upper_tail_p"],
            "metric_status": "complete",
            "skip_reason": "",
        }
    )
    return row


def _record_selected(record: dict, levels: set[str], layers: set[int] | None) -> bool:
    return record["level"] in levels and (
        layers is None or int(record["layer_id"]) in layers
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--split", default="test")
    parser.add_argument("--levels", nargs="+", default=["node", "edge", "graph"])
    parser.add_argument("--metrics", nargs="+", default=["cka", "cknna"], choices=["cka", "cknna"])
    parser.add_argument("--artifact-kind", default="formal", choices=["formal", "smoke", "legacy"])
    parser.add_argument("--cknna-k", type=int, default=10)
    parser.add_argument("--cknna-max-samples", type=int, default=10_000)
    parser.add_argument("--cknna-seeds", type=int, nargs="+", default=list(DEFAULT_CKNNA_SEEDS))
    parser.add_argument(
        "--stratify-labels",
        nargs="*",
        default=["atom_type", "degree", "bonded", "bond_type", "distance_bin", "heavy_atom_count"],
    )
    parser.add_argument("--min-stratum-samples", type=int, default=100)
    parser.add_argument(
        "--scope",
        choices=["aggregate", "stratified", "uncertainty", "permutation"],
        default="aggregate",
    )
    parser.add_argument("--layers", type=int, nargs="*", default=None)
    parser.add_argument("--expected-num-analysis-layers", type=int, default=None)
    parser.add_argument("--resampling-replicates", type=int, default=200)
    parser.add_argument("--resampling-seed", type=int, default=0)
    parser.add_argument("--subsample-fraction", type=float, default=0.8)
    parser.add_argument("--metrics-device", default="cpu")
    parser.add_argument("--metrics-threads", type=int, default=None)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--coverage-out", type=Path, default=None)
    args = parser.parse_args(argv)
    if args.cknna_k < 2:
        raise ValueError("--cknna-k must be at least 2")
    if args.cknna_max_samples <= 0:
        raise ValueError("--cknna-max-samples must be positive")
    if args.resampling_replicates <= 0:
        raise ValueError("--resampling-replicates must be positive")
    if not 0.0 < args.subsample_fraction < 1.0:
        raise ValueError("--subsample-fraction must be strictly between zero and one")
    if args.scope in {"uncertainty", "permutation"} and not args.layers:
        raise ValueError(f"--scope {args.scope} requires an explicit --layers filter")
    if args.scope == "permutation" and set(args.metrics) != {"cknna"}:
        raise ValueError("--scope permutation requires --metrics cknna")

    levels = set(args.levels)
    metrics = set(args.metrics)
    layers = set(args.layers) if args.layers is not None else None
    compute_device = resolve_compute_device(args.metrics_device)
    coverage_path = args.coverage_out or args.out.with_name(
        args.out.stem + ".coverage.json"
    )
    expectation_rows = []
    layer_records = []
    seen = {}
    read_stats: dict[str, int] = {}
    for record in iter_feature_blocks(
        args.input,
        split=args.split,
        artifact_kind=args.artifact_kind,
        stats=read_stats,
    ):
        if not _record_selected(record, levels, layers):
            continue
        layer_records.append(
            {
                "meta": dict(record["meta"]),
                "layer_id": int(record["layer_id"]),
                "level": record["level"],
            }
        )
        logical_key = feature_logical_key(record)
        if logical_key in seen:
            raise ValueError(
                f"duplicate logical feature block: {seen[logical_key]} and {record['source']}"
            )
        seen[logical_key] = record["source"]
        expected = expected_rows_for_feature(
                record,
                levels,
                metrics,
                stratify_labels=set(args.stratify_labels),
                min_stratum_samples=args.min_stratum_samples,
                cknna_k=args.cknna_k,
            )
        if args.scope == "aggregate":
            expected = expected[:1]
        elif args.scope == "stratified":
            expected = expected[1:]
        elif args.scope == "uncertainty":
            expected = expected[:1]
            resampling_required = []
            for metric in sorted(metrics):
                resampling_required.append(f"{metric}_resample_values")
            expected[0]["required_fields"] = sorted(
                set(expected[0]["required_fields"] + resampling_required)
            )
        elif args.scope == "permutation":
            expected = expected[:1]
            expected[0]["required_fields"] = [
                "cknna_observed",
                "cknna_null_values",
                "cknna_null_mean",
                "cknna_empirical_upper_tail_p",
                "permutation_protocol",
                "permutation_plan_sha256",
            ]
        expectation_rows.extend(expected)
    if args.expected_num_analysis_layers is not None:
        if args.scope == "uncertainty":
            expected_uncertainty_layers = {args.expected_num_analysis_layers}
            if layers != expected_uncertainty_layers:
                raise ValueError(
                    "uncertainty layers must contain only the final analysis layer: "
                    f"expected={sorted(expected_uncertainty_layers)}, "
                    f"actual={sorted(layers or set())}"
                )
        elif args.scope != "permutation":
            validate_alignment_feature_layers(
                layer_records,
                expected_num_layers=args.expected_num_analysis_layers,
            )
    coverage_manifest = write_expected_coverage(
        expectation_rows, "alignment", coverage_path
    )

    rows = []
    with cpu_thread_scope(args.metrics_threads) as effective_threads:
        for record in iter_feature_blocks(
            args.input,
            split=args.split,
            artifact_kind=args.artifact_kind,
        ):
            if not _record_selected(record, levels, layers):
                continue
            if args.scope == "aggregate":
                result = row_for_feature(
                    record,
                    levels,
                    metrics,
                    cknna_k=args.cknna_k,
                    cknna_max_samples=args.cknna_max_samples,
                    cknna_seeds=tuple(args.cknna_seeds),
                    compute_device=compute_device,
                    metrics_threads=effective_threads,
                )
                feature_rows = [] if result is None else [result]
            elif args.scope == "stratified":
                feature_rows = stratified_rows_for_feature(
                    record,
                    levels,
                    metrics,
                    stratify_labels=set(args.stratify_labels),
                    min_stratum_samples=args.min_stratum_samples,
                    cknna_k=args.cknna_k,
                    cknna_max_samples=args.cknna_max_samples,
                    cknna_seeds=tuple(args.cknna_seeds),
                    compute_device=compute_device,
                    metrics_threads=effective_threads,
                )[1:]
            elif args.scope == "uncertainty":
                result = uncertainty_row_for_feature(
                    record,
                    levels,
                    metrics,
                    cknna_k=args.cknna_k,
                    cknna_max_samples=args.cknna_max_samples,
                    cknna_seeds=tuple(args.cknna_seeds),
                    resampling_replicates=args.resampling_replicates,
                    resampling_seed=args.resampling_seed,
                    subsample_fraction=args.subsample_fraction,
                    compute_device=compute_device,
                    metrics_threads=effective_threads,
                )
                feature_rows = [] if result is None else [result]
            elif args.scope == "permutation":
                result = permutation_row_for_feature(
                    record,
                    levels,
                    cknna_k=args.cknna_k,
                    cknna_max_samples=args.cknna_max_samples,
                    resampling_replicates=args.resampling_replicates,
                    resampling_seed=args.resampling_seed,
                    compute_device=compute_device,
                    metrics_threads=effective_threads,
                )
                feature_rows = [] if result is None else [result]
            for row in feature_rows:
                row["coverage_manifest_id"] = coverage_manifest["manifest_id"]
            rows.extend(feature_rows)
    validate_coverage(rows, coverage_manifest, "alignment")
    write_csv(rows, args.out)
    print(f"Artifact read summary: {read_stats}")
    print(f"Wrote {len(rows)} rows to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
