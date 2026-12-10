"""I/O helpers for representation analysis artifacts."""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Iterable, Mapping

import torch

from .schema import validate_extraction
from .protocol import FORMAL_REQUIRED_META, validate_formal_meta


def _payloads_equal(left, right) -> bool:
    if torch.is_tensor(left) or torch.is_tensor(right):
        return (
            torch.is_tensor(left)
            and torch.is_tensor(right)
            and left.shape == right.shape
            and left.dtype == right.dtype
            and torch.equal(left.cpu(), right.cpu())
        )
    if isinstance(left, Mapping) or isinstance(right, Mapping):
        return (
            isinstance(left, Mapping)
            and isinstance(right, Mapping)
            and left.keys() == right.keys()
            and all(_payloads_equal(left[key], right[key]) for key in left)
        )
    if isinstance(left, (list, tuple)) or isinstance(right, (list, tuple)):
        return (
            isinstance(left, (list, tuple))
            and isinstance(right, (list, tuple))
            and len(left) == len(right)
            and all(_payloads_equal(a, b) for a, b in zip(left, right))
        )
    return left == right


def save_extraction(extraction: Mapping, path: str | Path) -> None:
    validate_extraction(extraction)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(dict(extraction), path)


def load_extraction(path: str | Path) -> dict:
    extraction = torch.load(Path(path), map_location="cpu")
    validate_extraction(extraction)
    return extraction


def timestep_tag(timestep: float | str) -> str:
    return str(timestep).replace(".", "p")


def shard_split_dir(root: str | Path, meta: Mapping) -> Path:
    base = Path(root) / meta["backbone"] / meta["variant"]
    experiment_id = meta.get("experiment_id")
    if experiment_id and experiment_id != "legacy":
        base = base / str(experiment_id)
    return base / meta["split"]


def save_sharded_extraction(extraction: Mapping, root: str | Path) -> list[Path]:
    """Save extraction as targets/labels once plus feature shards.

    Layout:
      root/backbone/variant/experiment_id/split/targets_labels.pt
      root/backbone/variant/experiment_id/split/features/t{timestep}_seed{seed}/layerXXX_{level}.pt
    """
    validate_extraction(extraction)
    meta = dict(extraction["meta"])
    split_dir = shard_split_dir(root, meta)
    feature_dir = split_dir / "features" / f"t{timestep_tag(meta['timestep'])}_seed{meta['noise_seed']}"
    feature_dir.mkdir(parents=True, exist_ok=True)

    target_blocks = {}
    for layer_id, layer in sorted(extraction["layers"].items()):
        for level, block in layer.items():
            target_block = {
                "target": block["target"].detach().cpu(),
                "mol_id": block["mol_id"].detach().cpu(),
                "labels": {
                    name: value.detach().cpu() if torch.is_tensor(value) else value
                    for name, value in block.get("labels", {}).items()
                },
            }
            if "row_key" in block:
                target_block["row_key"] = block["row_key"].detach().cpu().long()
            if level in target_blocks and not _payloads_equal(target_blocks[level], target_block):
                raise ValueError(
                    f"Shared targets differ at layer {layer_id}, level {level!r}; "
                    "all layers of one level must use identical target rows, molecule IDs, and labels."
                )
            target_blocks.setdefault(level, target_block)

    target_path = split_dir / "targets_labels.pt"
    target_payload = {
        "meta": {
            key: meta[key]
            for key in (
                "experiment_id",
                "artifact_kind",
                "run_status",
                "backbone",
                "variant",
                "checkpoint",
                "checkpoint_status",
                "checkpoint_missing_keys",
                "checkpoint_unexpected_keys",
                "dataset",
                "conditioning",
                "split",
                "edge_scope",
                "target_encoder",
                "scalar_target_metadata",
                "data_seed",
                *sorted(FORMAL_REQUIRED_META.difference({"timestep", "noise_seed"})),
            )
            if key in meta
        },
        "levels": target_blocks,
    }
    if target_path.exists():
        existing_target_payload = torch.load(target_path, map_location="cpu")
        if not _payloads_equal(existing_target_payload, target_payload):
            raise ValueError(
                f"Refusing to overwrite mismatched shared targets file: {target_path}. "
                "Use a different output variant/directory or keep one stable row order per split."
            )
    else:
        torch.save(target_payload, target_path)

    written = [target_path]
    for layer_id, layer in sorted(extraction["layers"].items()):
        for level, block in sorted(layer.items()):
            shard_path = feature_dir / f"layer{int(layer_id):03d}_{level}.pt"
            torch.save(
                {
                    "meta": meta,
                    "layer_id": int(layer_id),
                    "level": level,
                    "x": block["x"].detach().cpu(),
                },
                shard_path,
            )
            written.append(shard_path)
    return written


def load_sharded_feature(
    feature_path: str | Path,
    target_cache: dict[Path, dict] | None = None,
) -> dict:
    feature_path = Path(feature_path)
    feature = torch.load(feature_path, map_location="cpu")
    meta = dict(feature["meta"])
    if meta.get("artifact_kind") == "formal":
        validate_formal_meta(meta)
    target_path = feature_path.parents[2] / "targets_labels.pt"
    if target_cache is not None and target_path in target_cache:
        targets = target_cache[target_path]
    else:
        targets = torch.load(target_path, map_location="cpu")
        if target_cache is not None:
            target_cache[target_path] = targets
    level = feature["level"]
    block_base = targets["levels"][level]
    return {
        "source": str(feature_path),
        "meta": meta,
        "layer_id": int(feature["layer_id"]),
        "level": level,
        "block": {
            "x": feature["x"],
            "target": block_base["target"],
            "mol_id": block_base["mol_id"],
            "labels": block_base.get("labels", {}),
            **({"row_key": block_base["row_key"]} if "row_key" in block_base else {}),
        },
    }


def _matches_artifact_kind(meta: Mapping, artifact_kind: str | None) -> bool:
    if artifact_kind is None:
        return True
    return meta.get("artifact_kind", "legacy") == artifact_kind


def _looks_like_smoke_path(path: Path) -> bool:
    return "_smoke" in path.stem.lower() or any(part.lower() == "smoke" for part in path.parts)


def iter_feature_blocks(
    root: str | Path,
    split: str | None = None,
    artifact_kind: str | None = None,
    stats: dict[str, int] | None = None,
):
    """Yield feature blocks matching ``artifact_kind`` when specified.

    Missing kinds are treated as ``legacy``; ``formal`` excludes smoke and legacy blocks.
    """
    def count(name: str) -> None:
        if stats is not None:
            stats[name] = stats.get(name, 0) + 1

    root = Path(root)
    for path in sorted(root.rglob("layer*.pt")):
        if len(path.parents) < 3 or path.parents[1].name != "features":
            continue
        if artifact_kind == "formal" and _looks_like_smoke_path(path):
            count("skipped_smoke_path")
            continue
        record = load_sharded_feature(path)
        if split is not None and record["meta"].get("split") != split:
            count("skipped_split")
            continue
        if not _matches_artifact_kind(record["meta"], artifact_kind):
            count("skipped_artifact_kind")
            continue
        count("accepted")
        yield record
    for path in sorted(root.rglob("*.pt")):
        if "/features/" in path.as_posix() or path.name == "targets_labels.pt":
            continue
        if artifact_kind == "formal" and _looks_like_smoke_path(path):
            count("skipped_smoke_path")
            continue
        try:
            extraction = load_extraction(path)
        except Exception:
            continue
        if split is not None and extraction["meta"].get("split") != split:
            count("skipped_split")
            continue
        if not _matches_artifact_kind(extraction["meta"], artifact_kind):
            count("skipped_artifact_kind")
            continue
        for layer_id, layer in extraction["layers"].items():
            for level, block in layer.items():
                count("accepted")
                yield {
                    "source": str(path),
                    "meta": extraction["meta"],
                    "layer_id": int(layer_id),
                    "level": level,
                    "block": block,
                }


def write_csv(rows: Iterable[Mapping], path: str | Path) -> None:
    rows = list(rows)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    if not rows:
        temporary.write_text("", encoding="utf-8")
        temporary.replace(path)
        return
    fieldnames = []
    for row in rows:
        for key in row.keys():
            if key not in fieldnames:
                fieldnames.append(key)
    with temporary.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)
