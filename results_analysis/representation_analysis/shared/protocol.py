"""Strict protocol contracts for formal representation-analysis artifacts."""

from __future__ import annotations

import hashlib
import re
from collections.abc import Mapping
from pathlib import Path


FORMAL_PROTOCOL = "formal"
SAMPLING_PROTOCOL = "qm9_common_cohort_v2"
FORMAL_REQUIRED_META = frozenset(
    {
        "formal_protocol",
        "artifact_kind",
        "experiment_id",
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
        "data_seed",
        "split",
        "timestep",
        "noise_seed",
        "edge_scope",
        "target_encoder",
        "target_feature_dims",
        "analysis_source_sha256",
        "sampling_manifest_id",
        "sampling_protocol",
        "sampling_strategy",
        "sampling_seed",
        "min_heavy_atoms",
        "sampling_caps",
        "eligible_molecule_count",
        "excluded_molecule_count",
    }
)


def _is_sha256(value: object) -> bool:
    return isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value) is not None


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        while chunk := handle.read(8 * 1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def analysis_source_sha256(
    source_root: Path,
    *,
    additional_roots: tuple[Path, ...] = (),
) -> str:
    """Hash analysis code plus any backbone roots that produce raw states."""
    roots = (Path(source_root).resolve(),) + tuple(
        Path(root).resolve() for root in additional_roots
    )
    digest = hashlib.sha256()
    digest.update(b"representation_analysis_source_v2\0")
    for root_index, root in enumerate(roots):
        files = sorted(root.rglob("*.py"))
        if not files:
            raise ValueError(f"analysis source root contains no Python files: {root}")
        for path in files:
            relative = (
                f"root-{root_index}/{path.relative_to(root).as_posix()}"
            ).encode("utf-8")
            content = path.read_bytes()
            digest.update(len(relative).to_bytes(8, "big"))
            digest.update(relative)
            digest.update(len(content).to_bytes(8, "big"))
            digest.update(content)
    return digest.hexdigest()


def validate_scalar_target_metadata(metadata: Mapping) -> dict[str, dict[str, object]]:
    """Validate explicit scalar-label provenance without positional inference."""
    if not isinstance(metadata, Mapping) or not metadata:
        raise ValueError("scalar target metadata must be a non-empty mapping")

    normalized: dict[str, dict[str, object]] = {}
    canonical_names: dict[str, str] = {}
    data_keys: dict[str, str] = {}
    for raw_name, raw_spec in metadata.items():
        if not isinstance(raw_name, str) or not raw_name.strip():
            raise ValueError("scalar target metadata requires a non-empty target name")
        name = raw_name.strip()
        if name != raw_name:
            raise ValueError(f"scalar target name must not contain surrounding whitespace: {raw_name!r}")
        if re.fullmatch(r"target_\d+", name, flags=re.IGNORECASE):
            raise ValueError(
                f"positional scalar target name {name!r} is forbidden; use the dataset target name"
            )
        canonical = name.lower()
        if canonical in canonical_names:
            raise ValueError(
                "ambiguous scalar target names after case normalization: "
                f"{canonical_names[canonical]!r} and {name!r}"
            )
        canonical_names[canonical] = name

        if not isinstance(raw_spec, Mapping):
            raise ValueError(f"scalar target metadata for {name!r} must be a mapping")
        data_key = raw_spec.get("data_key")
        unit = raw_spec.get("unit")
        num_columns = raw_spec.get("num_columns")
        if not isinstance(data_key, str) or not data_key.strip():
            raise ValueError(f"scalar target {name!r} requires a non-empty data_key")
        if data_key != data_key.strip():
            raise ValueError(f"scalar target {name!r} data_key contains surrounding whitespace")
        if data_key in data_keys:
            raise ValueError(
                f"ambiguous scalar target data_key {data_key!r} is used by "
                f"{data_keys[data_key]!r} and {name!r}"
            )
        data_keys[data_key] = name
        if not isinstance(unit, str) or not unit.strip():
            raise ValueError(f"scalar target {name!r} requires a non-empty unit")
        unit = unit.strip()
        if unit.lower().startswith("dataset_native") or unit.lower() == "unknown":
            raise ValueError(
                f"scalar target {name!r} requires an authoritative unit, got {unit!r}"
            )
        if (
            not isinstance(num_columns, int)
            or isinstance(num_columns, bool)
            or num_columns != 1
        ):
            raise ValueError(
                f"scalar target {name!r} must declare num_columns=1, got {num_columns!r}"
            )
        normalized[name] = {
            "data_key": data_key,
            "unit": unit,
            "num_columns": num_columns,
        }
    return normalized


def validate_formal_meta(meta: Mapping) -> None:
    """Reject any artifact that does not satisfy the current formal contract."""
    missing = FORMAL_REQUIRED_META.difference(meta)
    if missing:
        raise ValueError(f"formal artifact missing meta fields: {sorted(missing)}")
    if meta["formal_protocol"] != FORMAL_PROTOCOL:
        raise ValueError(
            f"formal_protocol must be {FORMAL_PROTOCOL!r}, got {meta['formal_protocol']!r}"
        )
    if meta["run_status"] != "complete":
        raise ValueError("formal run_status must be 'complete'")
    if meta["artifact_kind"] != "formal":
        raise ValueError("formal artifact_kind must be 'formal'")
    for name in (
        "experiment_id",
        "backbone",
        "variant",
        "checkpoint",
        "dataset",
        "target_encoder",
    ):
        if not isinstance(meta[name], str) or not meta[name].strip():
            raise ValueError(f"formal {name} must be a non-empty string")
    if re.fullmatch(r"[A-Za-z0-9._-]+", meta["experiment_id"]) is None:
        raise ValueError("formal experiment_id contains unsupported characters")
    for name in (
        "checkpoint_sha256",
        "analysis_source_sha256",
    ):
        if not _is_sha256(meta[name]):
            raise ValueError(f"formal {name} must be a lowercase SHA256 hex digest")
    if meta["checkpoint_status"] not in {"loaded_strict", "loaded_non_strict"}:
        raise ValueError("formal checkpoint_status must record strict/non-strict loading")
    if not isinstance(meta["checkpoint_missing_keys"], list):
        raise ValueError("formal checkpoint_missing_keys must be a list")
    if not isinstance(meta["checkpoint_unexpected_keys"], list):
        raise ValueError("formal checkpoint_unexpected_keys must be a list")
    if not all(isinstance(value, str) for value in meta["checkpoint_missing_keys"]):
        raise ValueError("formal checkpoint_missing_keys must contain strings")
    if not all(isinstance(value, str) for value in meta["checkpoint_unexpected_keys"]):
        raise ValueError("formal checkpoint_unexpected_keys must contain strings")
    if meta["checkpoint_status"] == "loaded_strict" and (
        meta["checkpoint_missing_keys"] or meta["checkpoint_unexpected_keys"]
    ):
        raise ValueError("strict formal checkpoint load cannot have missing/unexpected keys")
    if not isinstance(meta["conditioning"], list):
        raise ValueError("formal conditioning must be a list")
    canonical_conditioning = sorted(
        {str(value).strip().lower() for value in meta["conditioning"]}
    )
    if meta["conditioning"] != canonical_conditioning or any(
        not value for value in canonical_conditioning
    ):
        raise ValueError("formal conditioning must be unique, sorted, lowercase strings")
    if (
        not isinstance(meta["data_seed"], int)
        or isinstance(meta["data_seed"], bool)
        or not isinstance(meta["sampling_seed"], int)
        or isinstance(meta["sampling_seed"], bool)
    ):
        raise ValueError("formal data_seed and sampling_seed must be integers")
    if not isinstance(meta["noise_seed"], int) or isinstance(meta["noise_seed"], bool):
        raise ValueError("formal noise_seed must be an integer")
    if (
        not isinstance(meta["timestep"], (int, float))
        or isinstance(meta["timestep"], bool)
        or not 0.0 <= float(meta["timestep"]) <= 1.0
    ):
        raise ValueError("formal timestep must be numeric and in [0, 1]")
    dims = meta["target_feature_dims"]
    if not isinstance(dims, Mapping) or set(dims) != {"node", "edge", "graph"}:
        raise ValueError("formal target_feature_dims must contain node, edge, and graph")
    if any(not isinstance(value, int) or value <= 0 for value in dims.values()):
        raise ValueError("formal target feature dimensions must be positive integers")
    if "scalar_target_metadata" in meta:
        validate_scalar_target_metadata(meta["scalar_target_metadata"])
    if meta["sampling_strategy"] not in {"row_uniform", "molecule_first"}:
        raise ValueError(f"invalid formal sampling_strategy: {meta['sampling_strategy']!r}")
    if not _is_sha256(meta["sampling_manifest_id"]):
        raise ValueError("formal sampling_manifest_id must be a lowercase SHA256")
    if meta["sampling_protocol"] != SAMPLING_PROTOCOL:
        raise ValueError(
            f"formal sampling_protocol must be {SAMPLING_PROTOCOL!r}"
        )
    if (
        not isinstance(meta["min_heavy_atoms"], int)
        or isinstance(meta["min_heavy_atoms"], bool)
        or meta["min_heavy_atoms"] <= 0
    ):
        raise ValueError("formal min_heavy_atoms must be a positive integer")
    caps = meta["sampling_caps"]
    if not isinstance(caps, Mapping) or set(caps) != {"node", "edge", "graph"}:
        raise ValueError("formal sampling_caps must contain node, edge, and graph")
    if any(
        value is not None
        and (
            not isinstance(value, int)
            or isinstance(value, bool)
            or value <= 0
        )
        for value in caps.values()
    ):
        raise ValueError("formal sampling caps must be positive integers or null")
    for name in ("eligible_molecule_count", "excluded_molecule_count"):
        if not isinstance(meta[name], int) or meta[name] < 0:
            raise ValueError(f"formal {name} must be a non-negative integer")
    if meta["eligible_molecule_count"] <= 0:
        raise ValueError("formal eligible_molecule_count must be positive")
