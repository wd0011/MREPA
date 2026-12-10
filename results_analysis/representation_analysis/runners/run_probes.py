"""Train frozen-feature linear probes from extracted representation files."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import time
import uuid
from collections.abc import Mapping
from pathlib import Path

import torch

from results_analysis.representation_analysis.shared.io import (
    iter_feature_blocks,
    load_sharded_feature,
    write_csv,
)
from results_analysis.representation_analysis.shared.coverage import (
    validate_coverage,
    write_expected_coverage,
)
from results_analysis.representation_analysis.shared.probes import (
    PROBE_PROTOCOL,
    ProbeConfig,
    compact_classification_labels,
    fit_prepared_probe,
    prepare_probe_features,
)
from results_analysis.representation_analysis.shared.labels import balanced_binary_indices
from results_analysis.representation_analysis.shared.metrics import resolve_compute_device
from results_analysis.representation_analysis.shared.layer_protocol import (
    validate_complete_layer_grid,
)
from results_analysis.representation_analysis.shared.protocol import (
    validate_scalar_target_metadata,
)


DEFAULT_LABELS = {
    "node": ["atom_type_degree", "atom_type", "degree"],
    "edge": ["distance_bin", "bonded", "bond_type"],
    "graph": ["mu", "alpha", "homo", "lumo", "gap", "cv", "Cv"],
}

GROUP_IDENTITY_FIELDS = (
    "formal_protocol",
    "experiment_id",
    "artifact_kind",
    "run_status",
    "backbone",
    "variant",
    "checkpoint",
    "checkpoint_sha256",
    "checkpoint_status",
    "checkpoint_missing_keys",
    "checkpoint_unexpected_keys",
    "dataset",
    "conditioning",
    "target_encoder",
    "target_feature_dims",
    "scalar_target_metadata",
    "analysis_source_sha256",
    "data_seed",
    "timestep",
    "noise_seed",
    "edge_scope",
    "sampling_protocol",
    "sampling_strategy",
    "sampling_seed",
    "min_heavy_atoms",
)


def resolve_probe_device(requested: str) -> torch.device:
    """Resolve CUDA within the probe worker's visible-device namespace."""
    device = resolve_compute_device(requested)
    if device.type == "cuda" and device.index is None:
        return torch.device("cuda", torch.cuda.current_device())
    return device


def validate_probe_entry_layers(
    entries, *, expected_num_layers: int
) -> tuple[int, ...]:
    """Validate complete layers independently for every formal probe cell."""
    rows = []
    for entry in entries:
        meta = entry["meta"]
        rows.append(
            {
                "experiment_id": meta.get("experiment_id", "legacy"),
                "backbone": meta["backbone"],
                "variant": meta["variant"],
                "timestep": meta["timestep"],
                "noise_seed": meta["noise_seed"],
                "sampling_strategy": meta.get("sampling_strategy", "legacy"),
                "level": entry["level"],
                "layer_id": entry["layer_id"],
            }
        )
    return validate_complete_layer_grid(
        rows,
        expected_num_layers=expected_num_layers,
        group_fields=(
            "experiment_id",
            "backbone",
            "variant",
            "timestep",
            "noise_seed",
            "sampling_strategy",
            "level",
        ),
        source="probe feature",
    )

PROBE_TRAINING_PROTOCOL_FIELDS = (
    "requested_epochs",
    "requested_batch_size",
    "evaluation_batch_size",
    "requested_base_lr",
    "requested_regression_lr",
    "warmup_epochs",
    "patience",
    "weight_decay",
    "min_lr",
    "scheduler",
    "classification_optimizer",
    "regression_optimizer",
    "normalize_regression_targets",
    "target_unit",
    "target_unit_source",
    "requested_device",
    "requested_data_mode",
    "resolved_data_mode",
    "gpu_memory_fraction",
    "requested_cpu_threads",
    "effective_cpu_threads",
    "allow_conditioned_labels",
    "balanced_sensitivity",
)


def canonical_property_name(name: str) -> str:
    return str(name).strip().lower()


def normalize_conditioning(values) -> tuple[str, ...]:
    if values is None:
        return ()
    if isinstance(values, str):
        values = [values]
    return tuple(sorted({canonical_property_name(value) for value in values}))


def is_conditioned_label(level: str, label_name: str, conditioning) -> bool:
    return level == "graph" and canonical_property_name(label_name) in normalize_conditioning(conditioning)


def _canonical_scalar_target_metadata(metadata) -> dict[str, dict[str, object]]:
    if metadata is None or metadata == {} or metadata == "{}":
        return {}
    if isinstance(metadata, str):
        try:
            metadata = json.loads(metadata)
        except json.JSONDecodeError as exc:
            raise ValueError("scalar target metadata must be valid JSON") from exc
    if not isinstance(metadata, Mapping):
        raise ValueError("scalar target metadata must be a mapping")
    return validate_scalar_target_metadata(metadata)


def _identity_from_record(record: dict) -> tuple[tuple, dict]:
    meta = record["meta"]
    scalar_target_metadata = _canonical_scalar_target_metadata(
        meta.get("scalar_target_metadata")
    )
    identity = {
        "formal_protocol": meta.get("formal_protocol", "legacy"),
        "experiment_id": meta.get("experiment_id", "legacy"),
        "artifact_kind": meta.get("artifact_kind", "legacy"),
        "run_status": meta.get("run_status", "complete"),
        "backbone": meta["backbone"],
        "variant": meta["variant"],
        "checkpoint": meta.get("checkpoint", "unknown"),
        "checkpoint_sha256": meta.get("checkpoint_sha256", "legacy"),
        "checkpoint_status": meta.get("checkpoint_status", "legacy_unknown"),
        "checkpoint_missing_keys": tuple(meta.get("checkpoint_missing_keys", [])),
        "checkpoint_unexpected_keys": tuple(meta.get("checkpoint_unexpected_keys", [])),
        "dataset": meta.get("dataset", "unknown"),
        "conditioning": normalize_conditioning(meta.get("conditioning", [])),
        "target_encoder": meta.get("target_encoder", "unknown"),
        "target_feature_dims": tuple(
            sorted(meta.get("target_feature_dims", {}).items())
        ),
        "scalar_target_metadata": json.dumps(
            scalar_target_metadata, separators=(",", ":"), sort_keys=True
        ),
        "analysis_source_sha256": meta.get("analysis_source_sha256", "legacy"),
        "data_seed": int(meta.get("data_seed", 0)),
        "timestep": float(meta["timestep"]),
        "noise_seed": int(meta["noise_seed"]),
        "edge_scope": meta.get("edge_scope", "unknown"),
        "sampling_protocol": meta.get("sampling_protocol", "legacy"),
        "sampling_strategy": meta.get("sampling_strategy", "legacy"),
        "sampling_seed": meta.get("sampling_seed"),
        "min_heavy_atoms": meta.get("min_heavy_atoms"),
    }
    key = tuple(identity[field] for field in GROUP_IDENTITY_FIELDS) + (
        int(record["layer_id"]),
        record["level"],
    )
    return key, identity


def collect_blocks(
    input_root: Path,
    artifact_kind: str = "formal",
    stats: dict[str, int] | None = None,
) -> dict:
    grouped = {}
    identity_by_anchor = {}
    for record in iter_feature_blocks(input_root, artifact_kind=artifact_kind, stats=stats):
        meta = record["meta"]
        key, identity = _identity_from_record(record)
        anchor = (
            identity["experiment_id"],
            identity["backbone"],
            identity["variant"],
            identity["timestep"],
            identity["noise_seed"],
            int(record["layer_id"]),
            record["level"],
        )
        previous_identity = identity_by_anchor.setdefault(anchor, identity)
        if previous_identity != identity:
            differing = [
                field
                for field in GROUP_IDENTITY_FIELDS
                if previous_identity[field] != identity[field]
            ]
            raise ValueError(
                f"inconsistent experiment identity for experiment_id={identity['experiment_id']!r}; "
                f"differing fields: {differing}"
            )
        entry = grouped.setdefault(
            key,
            {
                "meta": identity,
                "layer_id": int(record["layer_id"]),
                "level": record["level"],
                "splits": {},
                "sources": {},
                "sampling_by_split": {},
            },
        )
        split = meta["split"]
        if split in entry["splits"]:
            raise ValueError(
                "duplicate experiment split for "
                f"experiment_id={identity['experiment_id']!r}, split={split!r}, "
                f"level={record['level']!r}, layer_id={record['layer_id']}: "
                f"{entry['sources'][split]} and {record['source']}"
            )
        entry["splits"][split] = record["block"]
        entry["sources"][split] = record["source"]
        entry["sampling_by_split"][split] = {
            "manifest_id": meta.get("sampling_manifest_id", "legacy"),
            "sampling_caps": meta.get("sampling_caps", {}),
            "eligible_molecule_count": meta.get("eligible_molecule_count"),
            "excluded_molecule_count": meta.get("excluded_molecule_count"),
        }
    return grouped


def iter_probe_entries(
    input_root: Path,
    artifact_kind: str = "formal",
    stats: dict[str, int] | None = None,
    layers: set[int] | None = None,
    levels: set[str] | None = None,
):
    """Yield one layer/level with its three splits, instead of retaining all layers."""
    train_paths = [
        path
        for path in sorted(input_root.rglob("layer*.pt"))
        if len(path.parents) >= 4
        and path.parents[1].name == "features"
        and path.parents[2].name == "train"
    ]
    if not train_paths:
        for entry in collect_blocks(
            input_root, artifact_kind=artifact_kind, stats=stats
        ).values():
            if layers is not None and int(entry["layer_id"]) not in layers:
                continue
            if levels is not None and str(entry["level"]) not in levels:
                continue
            yield entry
        return

    target_cache: dict[Path, dict] = {}
    for train_path in train_paths:
        match = re.fullmatch(r"layer(\d+)_([A-Za-z0-9_]+)", train_path.stem)
        if match is None:
            raise ValueError(f"invalid feature shard filename: {train_path}")
        path_layer = int(match.group(1))
        path_level = match.group(2)
        if layers is not None and path_layer not in layers:
            continue
        if levels is not None and path_level not in levels:
            continue
        split_dir = train_path.parents[2]
        experiment_dir = train_path.parents[3]
        relative = train_path.relative_to(split_dir)
        paths = {
            split: experiment_dir / split / relative
            for split in ("train", "valid", "test")
        }
        if not all(path.is_file() for path in paths.values()):
            continue
        records = {
            split: load_sharded_feature(path, target_cache=target_cache)
            for split, path in paths.items()
        }
        for split, record in records.items():
            actual = (int(record["layer_id"]), str(record["level"]))
            expected = (path_layer, path_level)
            if actual != expected:
                raise ValueError(
                    "feature shard path identity mismatch: "
                    f"split={split}, path={paths[split]}, "
                    f"path_identity={expected}, metadata_identity={actual}"
                )
        if any(record["meta"].get("artifact_kind", "legacy") != artifact_kind for record in records.values()):
            continue
        identities = {split: _identity_from_record(record) for split, record in records.items()}
        keys = {key for key, _identity in identities.values()}
        if len(keys) != 1:
            raise ValueError(f"inconsistent experiment identity across split paths: {paths}")
        first = records["train"]
        entry = {
            "meta": identities["train"][1],
            "layer_id": int(first["layer_id"]),
            "level": first["level"],
            "splits": {split: record["block"] for split, record in records.items()},
            "sources": {split: record["source"] for split, record in records.items()},
            "sampling_by_split": {
                split: {
                    "manifest_id": record["meta"].get("sampling_manifest_id", "legacy"),
                    "sampling_caps": record["meta"].get("sampling_caps", {}),
                    "eligible_molecule_count": record["meta"].get("eligible_molecule_count"),
                    "excluded_molecule_count": record["meta"].get("excluded_molecule_count"),
                }
                for split, record in records.items()
            },
        }
        if stats is not None:
            stats["accepted"] = stats.get("accepted", 0) + 3
        yield entry


def available_labels(blocks_by_split: dict, level: str, requested: list[str] | None) -> list[str]:
    candidates = requested or DEFAULT_LABELS.get(level, [])
    required_splits = [blocks_by_split.get(name) for name in ("train", "valid", "test")]
    if any(block is None for block in required_splits):
        return []
    return [
        name
        for name in candidates
        if all(isinstance(block.get("labels", {}).get(name), torch.Tensor) for block in required_splits)
    ]


def first_available_label(blocks_by_split: dict, level: str, requested: list[str] | None) -> str | None:
    labels = available_labels(blocks_by_split, level, requested)
    return labels[0] if labels else None


def infer_task(level: str, label_name: str, y: torch.Tensor) -> tuple[str, int | None]:
    if level == "graph" and torch.is_floating_point(y):
        return "regression", None
    if torch.is_floating_point(y) and label_name not in {"bonded", "distance_bin"}:
        return "regression", None
    num_classes = int(y.long().max().item()) + 1
    return "classification", num_classes


def _csv_identity(entry: dict) -> dict:
    meta = entry["meta"]
    row = {
        **{field: meta[field] for field in GROUP_IDENTITY_FIELDS if field != "conditioning"},
        "conditioning": json.dumps(list(meta["conditioning"]), separators=(",", ":")),
        "layer_id": entry["layer_id"],
        "level": entry["level"],
        "sampling_manifest_id": json.dumps(
            {
                split: entry.get("sampling_by_split", {}).get(split, {}).get(
                    "manifest_id", "legacy"
                )
                for split in ("train", "valid", "test")
            },
            separators=(",", ":"),
            sort_keys=True,
        ),
    }
    for split in ("train", "valid", "test"):
        sampling = entry.get("sampling_by_split", {}).get(split, {})
        row[f"{split}_sampling_caps"] = json.dumps(
            sampling.get("sampling_caps", {}), separators=(",", ":"), sort_keys=True
        )
        row[f"{split}_eligible_molecules"] = sampling.get("eligible_molecule_count")
        row[f"{split}_excluded_molecules"] = sampling.get("excluded_molecule_count")
    for field in ("checkpoint_missing_keys", "checkpoint_unexpected_keys"):
        row[field] = json.dumps(list(meta[field]), separators=(",", ":"))
    row["target_feature_dims"] = json.dumps(
        dict(meta["target_feature_dims"]), separators=(",", ":"), sort_keys=True
    )
    return row


def expected_probe_rows(
    entry: dict,
    *,
    requested_labels: list[str] | None,
    probe_seeds: list[int],
    balanced_sensitivity: bool,
    allow_conditioned_labels: bool,
    layers: set[int] | None = None,
) -> list[dict]:
    if layers is not None and int(entry["layer_id"]) not in layers:
        return []
    splits = entry["splits"]
    if not {"train", "valid", "test"}.issubset(splits):
        raise ValueError(
            f"probe entry is missing an official split: layer={entry['layer_id']}, "
            f"level={entry['level']}"
        )
    level = entry["level"]
    labels = available_labels(splits, level, requested_labels)
    expectations = []
    for label_name in labels:
        if label_name == "bond_type" and any(
            "bonded" not in splits[split].get("labels", {})
            for split in ("train", "valid", "test")
        ):
            raise ValueError("bond_type probe requires bonded masks in all three splits")
        sample_views = ["natural"]
        if label_name == "bonded" and balanced_sensitivity:
            sample_views.append("balanced_train")
        task, _num_classes = infer_task(
            level, label_name, splits["train"]["labels"][label_name]
        )
        for sample_view in sample_views:
            for probe_seed in probe_seeds:
                conditioned = is_conditioned_label(
                    level, label_name, entry["meta"]["conditioning"]
                )
                skipped = conditioned and not allow_conditioned_labels
                requested_metadata = [
                    "probe_protocol",
                    *PROBE_TRAINING_PROTOCOL_FIELDS,
                    "resolved_device",
                ]
                required = (
                    requested_metadata + ["skip_reason"]
                    if skipped
                    else requested_metadata
                    + [
                        "epochs_run",
                        "best_epoch",
                        "selected_validation_metric",
                        "selected_validation_value",
                        "optimizer",
                        "effective_batch_size",
                        "effective_base_lr",
                        "target_normalization",
                    ]
                )
                if not skipped:
                    if task == "classification":
                        required.extend(["test_accuracy", "test_macro_f1"])
                        if label_name == "bonded":
                            required.extend(["test_balanced_accuracy", "test_auprc"])
                    else:
                        required.extend(["test_mae", "test_rmse"])
                identity = _csv_identity(entry)
                expectations.append(
                    {
                        **{
                            field: identity[field]
                            for field in (
                                "experiment_id",
                                "backbone",
                                "variant",
                                "timestep",
                                "noise_seed",
                                "sampling_strategy",
                                "sampling_manifest_id",
                                "layer_id",
                                "level",
                            )
                        },
                        "label": label_name,
                        "probe_seed": int(probe_seed),
                        "sample_view": sample_view,
                        "expected_status": (
                            "skipped_conditioned_label" if skipped else "complete"
                        ),
                        "required_fields": required,
                    }
                )
    return expectations


def _parse_target_units(values: list[str]) -> dict[str, str]:
    result = {}
    for value in values:
        if "=" not in value:
            raise ValueError("--target-units entries must use LABEL=UNIT")
        label, unit = value.split("=", 1)
        label = canonical_property_name(label)
        unit = unit.strip()
        if not label or not unit:
            raise ValueError("--target-units entries require non-empty label and unit")
        if label in result:
            raise ValueError(f"duplicate target unit for label {label!r}")
        result[label] = unit
    return result


def resolve_probe_target_unit(
    *,
    label_name: str,
    task: str,
    scalar_target_metadata,
    explicit_target_units: Mapping[str, str],
) -> tuple[str, str]:
    """Resolve a scalar unit from formal provenance or an explicit CLI declaration."""
    if task != "regression":
        return "dimensionless", "classification_label"

    canonical_label = canonical_property_name(label_name)
    if re.fullmatch(r"target_\d+", canonical_label):
        raise ValueError(
            f"positional scalar target name {label_name!r} is not authoritative"
        )
    metadata = _canonical_scalar_target_metadata(scalar_target_metadata)
    matching_names = [
        name
        for name in metadata
        if canonical_property_name(name) == canonical_label
    ]
    metadata_unit = None
    if matching_names:
        metadata_unit = str(metadata[matching_names[0]]["unit"])

    explicit_by_name = {
        canonical_property_name(name): unit
        for name, unit in explicit_target_units.items()
    }
    explicit_unit = explicit_by_name.get(canonical_label)
    if explicit_unit is not None:
        if not isinstance(explicit_unit, str) or not explicit_unit.strip():
            raise ValueError(
                f"regression target {label_name!r} requires a non-empty authoritative unit"
            )
        explicit_unit = explicit_unit.strip()
        if (
            explicit_unit.lower().startswith("dataset_native")
            or explicit_unit.lower() == "unknown"
        ):
            raise ValueError(
                f"regression target {label_name!r} requires an authoritative unit, "
                f"got {explicit_unit!r}"
            )
    if metadata_unit is not None and explicit_unit is not None:
        if explicit_unit != metadata_unit:
            raise ValueError(
                f"target unit conflict for {label_name!r}: formal metadata declares "
                f"{metadata_unit!r}, --target-units declares {explicit_unit!r}"
            )
        return metadata_unit, "explicit_cli_verified_against_formal_metadata"
    if metadata_unit is not None:
        return metadata_unit, "formal_extraction_metadata"
    if explicit_unit is not None:
        return explicit_unit, "explicit_cli"
    raise ValueError(
        f"regression target {label_name!r} has no authoritative target unit; "
        "provide formal scalar_target_metadata or --target-units LABEL=UNIT"
    )


PROGRESS_IDENTITY_FIELDS = (
    *GROUP_IDENTITY_FIELDS,
    "layer_id",
    "level",
    "label",
    "probe_seed",
    "sample_view",
    "sampling_manifest_id",
    "probe_protocol",
    *PROBE_TRAINING_PROTOCOL_FIELDS,
    "resolved_device",
)


def _progress_path(progress_dir: Path, row: dict) -> Path:
    identity = {field: row[field] for field in PROGRESS_IDENTITY_FIELDS}
    digest = hashlib.sha256(
        json.dumps(identity, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    return progress_dir / f"probe_{digest}.json"


def _write_progress_row(path: Path, row: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(
        f"{path.name}.{os.getpid()}.{uuid.uuid4().hex}.tmp"
    )
    try:
        temporary.write_text(
            json.dumps(row, sort_keys=True, separators=(",", ":")) + "\n",
            encoding="utf-8",
        )
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def _load_progress_row(path: Path, expected: dict) -> dict:
    try:
        row = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"invalid probe progress row: {path}") from exc
    for field in PROGRESS_IDENTITY_FIELDS:
        if row.get(field) != expected.get(field):
            raise ValueError(
                f"probe progress identity mismatch for {field}: {path}"
            )
    if row.get("status") not in {"complete", "skipped_conditioned_label"}:
        raise ValueError(f"probe progress row is incomplete: {path}")
    return row


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--coverage-out", type=Path, default=None)
    parser.add_argument(
        "--labels",
        nargs="*",
        default=None,
        help="Label names to evaluate; defaults to every supported label available in all splits.",
    )
    parser.add_argument("--epochs", type=int, default=90)
    parser.add_argument("--batch-size", type=int, default=8192)
    parser.add_argument("--eval-batch-size", type=int, default=8192)
    parser.add_argument("--base-lr", type=float, default=0.1)
    parser.add_argument("--regression-lr", type=float, default=1e-3)
    parser.add_argument("--warmup-epochs", type=int, default=10)
    parser.add_argument("--patience", type=int, default=20)
    parser.add_argument("--weight-decay", type=float, default=0.0)
    parser.add_argument("--min-lr", type=float, default=0.0)
    parser.add_argument("--scheduler", choices=["warmup_cosine"], default="warmup_cosine")
    parser.add_argument("--classification-optimizer", choices=["sgd"], default="sgd")
    parser.add_argument("--regression-optimizer", choices=["adamw"], default="adamw")
    parser.add_argument("--device", default="cpu")
    parser.add_argument(
        "--data-mode",
        choices=["auto", "cuda_resident", "pinned"],
        default="auto",
    )
    parser.add_argument("--gpu-memory-fraction", type=float, default=0.7)
    parser.add_argument("--cpu-threads", type=int, default=1)
    parser.add_argument("--progress-dir", type=Path, default=None)
    parser.add_argument("--log-every-epochs", type=int, default=10)
    parser.add_argument("--layers", type=int, nargs="+", default=None)
    parser.add_argument(
        "--levels",
        choices=["node", "edge", "graph"],
        nargs="+",
        default=None,
    )
    parser.add_argument("--expected-num-analysis-layers", type=int, default=None)
    parser.add_argument("--target-units", nargs="*", default=[])
    normalization = parser.add_mutually_exclusive_group()
    normalization.add_argument(
        "--normalize-regression-targets",
        dest="normalize_regression_targets",
        action="store_true",
    )
    normalization.add_argument(
        "--no-normalize-regression-targets",
        dest="normalize_regression_targets",
        action="store_false",
    )
    parser.set_defaults(normalize_regression_targets=True)
    parser.add_argument("--probe-seeds", type=int, nargs="+", default=[0])
    parser.add_argument("--artifact-kind", default="formal", choices=["formal", "smoke", "legacy"])
    parser.add_argument(
        "--balanced-sensitivity",
        action="store_true",
        help="For bonded labels, also fit a training-balanced sensitivity probe while retaining natural valid/test sets.",
    )
    parser.add_argument(
        "--allow-conditioned-labels",
        action="store_true",
        help="Diagnostic override; resulting rows are explicitly marked as conditioned-label probes.",
    )
    args = parser.parse_args(argv)
    if args.epochs <= 0:
        raise ValueError("--epochs must be positive")
    if args.batch_size < 2 or args.eval_batch_size <= 0:
        raise ValueError("probe train batch size must be >=2 and eval batch size positive")
    if args.warmup_epochs < 0 or args.patience <= 0:
        raise ValueError("probe warmup must be non-negative and patience positive")
    if args.log_every_epochs <= 0:
        raise ValueError("--log-every-epochs must be positive")
    if not 0.0 < args.gpu_memory_fraction <= 1.0:
        raise ValueError("--gpu-memory-fraction must be in (0, 1]")
    if args.cpu_threads <= 0:
        raise ValueError("--cpu-threads must be positive")
    if (
        args.base_lr <= 0
        or args.regression_lr <= 0
        or args.weight_decay < 0
        or args.min_lr < 0
    ):
        raise ValueError(
            "probe learning rates must be positive and weight decay/min LR non-negative"
        )
    torch.set_num_threads(args.cpu_threads)
    effective_cpu_threads = int(torch.get_num_threads())
    device = resolve_probe_device(args.device)
    print(
        "[probe-device] "
        f"CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES', 'inherited')} "
        f"requested_device={args.device} resolved_device={device}",
        flush=True,
    )
    layers = set(args.layers) if args.layers is not None else None
    levels = set(args.levels) if args.levels is not None else None
    target_units = _parse_target_units(args.target_units)

    coverage_path = args.coverage_out or args.out.with_name(
        args.out.stem + ".coverage.json"
    )
    expectation_rows = []
    layer_entries = []
    read_stats: dict[str, int] = {}
    for entry in iter_probe_entries(
        args.input,
        artifact_kind=args.artifact_kind,
        stats=read_stats,
        layers=layers,
        levels=levels,
    ):
        if layers is None or int(entry["layer_id"]) in layers:
            layer_entries.append(
                {
                    "meta": dict(entry["meta"]),
                    "layer_id": int(entry["layer_id"]),
                    "level": entry["level"],
                }
            )
        expectation_rows.extend(
            expected_probe_rows(
                entry,
                requested_labels=args.labels,
                probe_seeds=list(args.probe_seeds),
                balanced_sensitivity=args.balanced_sensitivity,
                allow_conditioned_labels=args.allow_conditioned_labels,
                layers=layers,
            )
        )
    if args.expected_num_analysis_layers is not None:
        if layers is not None:
            raise ValueError(
                "formal all-layer probes do not accept an explicit --layers filter"
            )
        validate_probe_entry_layers(
            layer_entries,
            expected_num_layers=args.expected_num_analysis_layers,
        )
    coverage_manifest = write_expected_coverage(
        expectation_rows, "probe", coverage_path
    )

    rows = []
    probe_index = 0
    total_probes = len(expectation_rows)
    worker_gpu = os.environ.get("CUDA_VISIBLE_DEVICES", "inherited")
    run_started_at = time.perf_counter()
    for entry in iter_probe_entries(
        args.input,
        artifact_kind=args.artifact_kind,
        layers=layers,
        levels=levels,
    ):
        if layers is not None and int(entry["layer_id"]) not in layers:
            continue
        splits = entry["splits"]
        level = entry["level"]
        if not {"train", "valid", "test"}.issubset(splits):
            continue
        label_names = available_labels(splits, level, args.labels)
        if not label_names:
            continue
        train, valid, test = splits["train"], splits["valid"], splits["test"]
        extra_tensors = [
            value
            for split_block in (train, valid, test)
            for value in split_block.get("labels", {}).values()
            if torch.is_tensor(value)
        ]
        prepared_features = prepare_probe_features(
            train["x"],
            valid["x"],
            test["x"],
            device=device,
            requested_mode=args.data_mode,
            gpu_memory_fraction=args.gpu_memory_fraction,
            extra_tensors=extra_tensors,
        )
        data_resolution = prepared_features.resolution
        print(
            f"[probe-entry] gpu={worker_gpu} layer={entry['layer_id']} level={level} "
            f"requested_mode={data_resolution.requested_mode} "
            f"resolved_mode={data_resolution.resolved_mode} "
            f"estimated_bytes={data_resolution.estimated_bytes} "
            f"budget_bytes={data_resolution.budget_bytes} "
            f"prepare={prepared_features.preparation_seconds:.3f}s",
            flush=True,
        )
        for label_name in label_names:
            sample_views = ["natural"]
            if label_name == "bonded" and args.balanced_sensitivity:
                sample_views.append("balanced_train")
            for sample_view in sample_views:
                for probe_seed in args.probe_seeds:
                    probe_index += 1
                    train_y = train["labels"][label_name]
                    valid_y = valid["labels"][label_name]
                    test_y = test["labels"][label_name]
                    train_rows = None
                    valid_rows = None
                    test_rows = None
                    if label_name == "bond_type":
                        bonded = [
                            split_block["labels"].get("bonded")
                            for split_block in (train, valid, test)
                        ]
                        if any(value is None for value in bonded):
                            continue
                        train_mask, valid_mask, test_mask = [
                            value.view(-1).bool() for value in bonded
                        ]
                        train_rows, valid_rows, test_rows = [
                            mask.nonzero(as_tuple=False).view(-1)
                            for mask in (train_mask, valid_mask, test_mask)
                        ]
                        train_y = train_y[train_mask]
                        valid_y = valid_y[valid_mask]
                        test_y = test_y[test_mask]
                    task, num_classes = infer_task(level, label_name, train_y)
                    target_unit, target_unit_source = resolve_probe_target_unit(
                        label_name=label_name,
                        task=task,
                        scalar_target_metadata=entry["meta"].get(
                            "scalar_target_metadata", {}
                        ),
                        explicit_target_units=target_units,
                    )
                    if task == "regression":
                        scalar_labels = []
                        for split_name, values in (
                            ("train", train_y),
                            ("valid", valid_y),
                            ("test", test_y),
                        ):
                            columns = (
                                math.prod(values.shape[1:])
                                if values.ndim > 1
                                else 1
                            )
                            if values.ndim == 0 or columns != 1:
                                raise ValueError(
                                    f"regression target {label_name!r} dimension mismatch "
                                    f"in {split_name}: expected one scalar column, got "
                                    f"{tuple(values.shape)}"
                                )
                            scalar_labels.append(values.reshape(-1))
                        train_y, valid_y, test_y = scalar_labels
                    primary_metric = (
                        "auprc"
                        if label_name == "bonded"
                        else ("accuracy" if task == "classification" else "mae")
                    )
                    row = {
                        **_csv_identity(entry),
                        "label": label_name,
                        "task": task,
                        "probe_seed": int(probe_seed),
                        "sample_view": sample_view,
                        "primary_metric": primary_metric,
                        "selection_metric": primary_metric,
                        "metric_direction": "higher" if task == "classification" else "lower",
                        "conditioned_label_probe": bool(
                            is_conditioned_label(
                                level, label_name, entry["meta"]["conditioning"]
                            )
                        ),
                        "n_train": int(train_y.numel()),
                        "n_valid": int(valid_y.numel()),
                        "n_test": int(test_y.numel()),
                        "probe_protocol": PROBE_PROTOCOL,
                        "requested_epochs": int(args.epochs),
                        "requested_batch_size": int(args.batch_size),
                        "evaluation_batch_size": int(args.eval_batch_size),
                        "requested_device": args.device,
                        "resolved_device": str(device),
                        "requested_data_mode": data_resolution.requested_mode,
                        "resolved_data_mode": data_resolution.resolved_mode,
                        "gpu_memory_fraction": args.gpu_memory_fraction,
                        "requested_cpu_threads": args.cpu_threads,
                        "effective_cpu_threads": effective_cpu_threads,
                        "estimated_storage_bytes": data_resolution.estimated_bytes,
                        "cuda_free_bytes": data_resolution.cuda_free_bytes,
                        "cuda_total_bytes": data_resolution.cuda_total_bytes,
                        "memory_budget_bytes": data_resolution.budget_bytes,
                        "preparation_seconds": prepared_features.preparation_seconds,
                        "classification_optimizer": args.classification_optimizer,
                        "regression_optimizer": args.regression_optimizer,
                        "scheduler": args.scheduler,
                        "requested_base_lr": args.base_lr,
                        "requested_regression_lr": args.regression_lr,
                        "base_lr": args.base_lr,
                        "regression_lr": args.regression_lr,
                        "warmup_epochs": args.warmup_epochs,
                        "patience": args.patience,
                        "weight_decay": args.weight_decay,
                        "min_lr": args.min_lr,
                        "normalize_regression_targets": args.normalize_regression_targets,
                        "target_unit": target_unit,
                        "target_unit_source": target_unit_source,
                        "allow_conditioned_labels": bool(
                            args.allow_conditioned_labels
                        ),
                        "balanced_sensitivity": bool(args.balanced_sensitivity),
                    }
                    progress_path = (
                        None
                        if args.progress_dir is None
                        else _progress_path(args.progress_dir, row)
                    )
                    if progress_path is not None and progress_path.is_file():
                        resumed = _load_progress_row(progress_path, row)
                        rows.append(resumed)
                        print(
                            f"[probe {probe_index:03d}/{total_probes:03d}] "
                            f"gpu={worker_gpu} layer={entry['layer_id']} level={level} "
                            f"label={label_name} view={sample_view} seed={int(probe_seed)} "
                            "status=resumed",
                            flush=True,
                        )
                        continue
                    if row["conditioned_label_probe"] and not args.allow_conditioned_labels:
                        row.update(
                            {
                                "status": "skipped_conditioned_label",
                                "skip_reason": "label_is_model_condition",
                                "epochs_run": 0,
                            }
                        )
                        row["coverage_manifest_id"] = coverage_manifest["manifest_id"]
                        rows.append(row)
                        if progress_path is not None:
                            _write_progress_row(progress_path, row)
                        continue

                    if task == "classification":
                        train_y, valid_y, test_y, num_classes = compact_classification_labels(
                            train_y, valid_y, test_y
                        )
                    if label_name == "bonded" and sample_view == "balanced_train":
                        balance_seed = int(probe_seed) * 100
                        train_rows = balanced_binary_indices(
                            train_y, seed=balance_seed
                        )
                        train_y = train_y.view(-1)[train_rows]

                    batch_size = args.batch_size
                    config = ProbeConfig(
                        task=task,
                        num_classes=num_classes,
                        seed=int(probe_seed),
                        epochs=args.epochs,
                        batch_size=batch_size,
                        eval_batch_size=args.eval_batch_size,
                        base_lr=args.base_lr,
                        regression_lr=args.regression_lr,
                        warmup_epochs=args.warmup_epochs,
                        weight_decay=args.weight_decay,
                        patience=args.patience,
                        selection_metric=primary_metric,
                        scheduler=args.scheduler,
                        classification_optimizer=args.classification_optimizer,
                        regression_optimizer=args.regression_optimizer,
                        min_lr=args.min_lr,
                        normalize_regression_targets=args.normalize_regression_targets,
                        target_unit=row["target_unit"],
                    )
                    fit_started_at = time.perf_counter()
                    print(
                        f"[probe {probe_index:03d}/{total_probes:03d}] "
                        f"gpu={worker_gpu} layer={entry['layer_id']} level={level} "
                        f"label={label_name} view={sample_view} seed={int(probe_seed)} "
                        "status=start",
                        flush=True,
                    )

                    def report_epoch(event):
                        epoch = int(event["epoch"])
                        should_log = (
                            epoch == 1
                            or epoch % args.log_every_epochs == 0
                            or epoch == int(event["epochs_requested"])
                            or bool(event["early_stopped"])
                        )
                        if not should_log:
                            return
                        elapsed = float(event["elapsed_seconds"])
                        remaining_epochs = max(
                            0, int(event["epochs_requested"]) - epoch
                        )
                        eta = elapsed / max(1, epoch) * remaining_epochs
                        print(
                            f"[probe {probe_index:03d}/{total_probes:03d}] "
                            f"gpu={worker_gpu} layer={entry['layer_id']} level={level} "
                            f"label={label_name} view={sample_view} seed={int(probe_seed)} "
                            f"epoch={epoch}/{int(event['epochs_requested'])} "
                            f"elapsed={elapsed:.1f}s eta={eta:.1f}s "
                            f"train={float(event['train_seconds']):.3f}s "
                            f"valid={float(event['validation_seconds']):.3f}s "
                            f"{event['validation_metric']}={float(event['validation_value']):.6g}",
                            flush=True,
                        )

                    result = fit_prepared_probe(
                        prepared_features,
                        train_y,
                        valid_y,
                        test_y,
                        config=config,
                        train_rows=train_rows,
                        valid_rows=valid_rows,
                        test_rows=test_rows,
                        progress_callback=report_epoch,
                    )
                    row.update(
                        {
                            "status": "complete",
                            "skip_reason": "",
                            "n_train": int(train_y.numel()),
                            "n_valid": int(valid_y.numel()),
                            "n_test": int(test_y.numel()),
                        }
                    )
                    row.update(
                        {
                            key: value
                            for key, value in result.items()
                            if key not in {"valid", "test"}
                        }
                    )
                    row.update(
                        {f"valid_{name}": value for name, value in result["valid"].items()}
                    )
                    row.update(
                        {f"test_{name}": value for name, value in result["test"].items()}
                    )
                    row["coverage_manifest_id"] = coverage_manifest["manifest_id"]
                    rows.append(row)
                    if progress_path is not None:
                        _write_progress_row(progress_path, row)
                    print(
                        f"[probe {probe_index:03d}/{total_probes:03d}] "
                        f"gpu={worker_gpu} layer={entry['layer_id']} level={level} "
                        f"label={label_name} view={sample_view} seed={int(probe_seed)} "
                        f"status=done elapsed={time.perf_counter() - fit_started_at:.1f}s",
                        flush=True,
                    )
    validate_coverage(rows, coverage_manifest, "probe")
    write_csv(rows, args.out)
    print(f"Artifact read summary: {read_stats}")
    print(f"Wrote {len(rows)} rows to {args.out}")
    print(
        f"Probe run completed in {time.perf_counter() - run_started_at:.1f}s",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
