"""Schema validation for extracted representation-analysis tensors."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, MutableMapping

import torch

from .protocol import validate_formal_meta


LEVELS = ("node", "edge", "graph")
BACKBONES = ("edm", "geoldm")
SPLITS = ("train", "valid", "test")
EDGE_SCOPES = ("heavy_offdiag_ordered",)
ARTIFACT_KINDS = ("smoke", "formal", "partial", "legacy")


@dataclass(frozen=True)
class RepresentationKey:
    backbone: str
    variant: str
    split: str
    timestep: float
    noise_seed: int
    layer_id: int
    level: str


def make_empty_extraction(meta: Mapping) -> dict:
    required = {"backbone", "variant", "checkpoint", "split", "timestep", "noise_seed", "edge_scope", "target_encoder"}
    missing = required.difference(meta)
    if missing:
        raise ValueError(f"missing meta fields: {sorted(missing)}")
    return {"meta": dict(meta), "layers": {}}


def ensure_level_block(
    x: torch.Tensor,
    target: torch.Tensor,
    mol_id: torch.Tensor,
    labels: Mapping | None = None,
    row_key: torch.Tensor | None = None,
) -> dict:
    if x.ndim != 2:
        raise ValueError(f"x must be 2D, got {tuple(x.shape)}")
    if target.ndim != 2:
        raise ValueError(f"target must be 2D, got {tuple(target.shape)}")
    if x.shape[0] != target.shape[0]:
        raise ValueError(f"x/target row mismatch: {x.shape[0]} vs {target.shape[0]}")
    if mol_id.ndim != 1 or mol_id.shape[0] != x.shape[0]:
        raise ValueError(f"mol_id must be [n_rows], got {tuple(mol_id.shape)} for {x.shape[0]} rows")
    if row_key is not None and (row_key.ndim != 2 or row_key.shape != (x.shape[0], 3)):
        raise ValueError(
            f"row_key must be [n_rows, 3], got {tuple(row_key.shape)} for {x.shape[0]} rows"
        )
    if row_key is not None and not torch.equal(row_key[:, 0].long().cpu(), mol_id.long().cpu()):
        raise ValueError("row_key molecule IDs must match mol_id")
    for name, value in (labels or {}).items():
        if torch.is_tensor(value) and (value.ndim == 0 or value.shape[0] != x.shape[0]):
            raise ValueError(
                f"label {name!r} row mismatch: expected {x.shape[0]}, got {tuple(value.shape)}"
            )
    block = {
        "x": x.detach().cpu(),
        "target": target.detach().cpu(),
        "mol_id": mol_id.detach().cpu(),
        "labels": dict(labels or {}),
    }
    if row_key is not None:
        block["row_key"] = row_key.detach().cpu().long()
    return block


def add_layer_level(extraction: MutableMapping, layer_id: int, level: str, block: Mapping) -> None:
    if level not in LEVELS:
        raise ValueError(f"unknown level {level!r}")
    layers = extraction.setdefault("layers", {})
    layer = layers.setdefault(int(layer_id), {})
    layer[level] = dict(block)


def validate_extraction(extraction: Mapping) -> None:
    if "meta" not in extraction or "layers" not in extraction:
        raise ValueError("extraction must contain 'meta' and 'layers'")
    meta = extraction["meta"]
    if meta.get("backbone") not in BACKBONES:
        raise ValueError(f"invalid backbone: {meta.get('backbone')!r}")
    if meta.get("split") not in SPLITS:
        raise ValueError(f"invalid split: {meta.get('split')!r}")
    if meta.get("edge_scope") not in EDGE_SCOPES:
        raise ValueError(f"invalid edge_scope: {meta.get('edge_scope')!r}")
    artifact_kind = meta.get("artifact_kind")
    if artifact_kind is not None and artifact_kind not in ARTIFACT_KINDS:
        raise ValueError(f"invalid artifact_kind: {artifact_kind!r}")
    if artifact_kind == "formal":
        validate_formal_meta(meta)
        if not extraction["layers"]:
            raise ValueError("formal extraction must contain at least one layer")
    for layer_id, layer in extraction["layers"].items():
        if not isinstance(layer_id, int):
            raise ValueError(f"layer id must be int, got {layer_id!r}")
        for level, block in layer.items():
            if level not in LEVELS:
                raise ValueError(f"unknown level {level!r}")
            ensure_level_block(
                block["x"],
                block["target"],
                block["mol_id"],
                block.get("labels", {}),
                row_key=block.get("row_key"),
            )
            if artifact_kind == "formal":
                row_key = block.get("row_key")
                if row_key is None:
                    raise ValueError(f"formal {level} block must contain row_key")
                canonical = row_key.detach().cpu().long()
                if torch.unique(canonical, dim=0).shape[0] != canonical.shape[0]:
                    raise ValueError(f"formal {level} block contains duplicate row_key values")
                order = torch.argsort(canonical[:, 2], stable=True)
                order = order[torch.argsort(canonical[order, 1], stable=True)]
                order = order[torch.argsort(canonical[order, 0], stable=True)]
                if not torch.equal(canonical, canonical[order]):
                    raise ValueError(f"formal {level} row_key values must be lexicographically sorted")
                if torch.any(canonical[:, 0] < 0):
                    raise ValueError(f"formal {level} row_key molecule IDs must be non-negative")
                if level == "node" and (
                    torch.any(canonical[:, 1] < 0) or torch.any(canonical[:, 2] != -1)
                ):
                    raise ValueError("formal node row_key must be [molecule, atom, -1]")
                if level == "edge" and (
                    torch.any(canonical[:, 1:] < 0)
                    or torch.any(canonical[:, 1] == canonical[:, 2])
                ):
                    raise ValueError("formal edge row_key must be an ordered off-diagonal pair")
                if level == "graph" and torch.any(canonical[:, 1:] != -1):
                    raise ValueError("formal graph row_key must be [molecule, -1, -1]")
                if not torch.is_floating_point(block["x"]) or not torch.is_floating_point(
                    block["target"]
                ):
                    raise ValueError(f"formal {level} x/target tensors must be floating point")
                if not torch.isfinite(block["x"]).all() or not torch.isfinite(
                    block["target"]
                ).all():
                    raise ValueError(f"formal {level} x/target tensors must be finite")
                expected_dim = int(meta["target_feature_dims"][level])
                actual_dim = int(block["target"].shape[-1])
                if actual_dim != expected_dim:
                    raise ValueError(
                        f"formal {level} target dimension mismatch: "
                        f"metadata={expected_dim}, block={actual_dim}"
                    )
