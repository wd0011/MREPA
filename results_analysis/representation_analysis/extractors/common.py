"""Common assembly helpers for backbone-specific representation extractors."""

from __future__ import annotations

from pathlib import Path
from typing import Mapping

import torch

from results_analysis.representation_analysis.shared.io import save_extraction
from results_analysis.representation_analysis.shared.schema import add_layer_level, ensure_level_block, make_empty_extraction


def repeated_mol_ids_from_mask(mask: torch.Tensor) -> torch.Tensor:
    if mask.ndim == 1:
        return torch.zeros(int(mask.sum().item()), dtype=torch.long)
    if mask.ndim == 2:
        parts = []
        for mol_idx, row in enumerate(mask.bool()):
            parts.append(torch.full((int(row.sum().item()),), mol_idx, dtype=torch.long))
        return torch.cat(parts) if parts else torch.empty(0, dtype=torch.long)
    if mask.ndim == 3:
        parts = []
        for mol_idx, row in enumerate(mask.bool()):
            parts.append(torch.full((int(row.sum().item()),), mol_idx, dtype=torch.long))
        return torch.cat(parts) if parts else torch.empty(0, dtype=torch.long)
    raise ValueError(f"unsupported mask shape {tuple(mask.shape)}")


def _mol_ids_for_target(target: torch.Tensor, n_graphs: int | None = None) -> torch.Tensor:
    if n_graphs is None or n_graphs <= 0 or target.shape[0] == n_graphs:
        return torch.arange(target.shape[0], dtype=torch.long)
    return torch.zeros(target.shape[0], dtype=torch.long)


def assemble_extraction(
    meta: Mapping,
    analysis_states: Mapping[int, Mapping[str, torch.Tensor]],
    targets: Mapping[str, torch.Tensor],
    masks: Mapping[str, torch.Tensor],
    labels: Mapping[str, Mapping[str, torch.Tensor]] | None = None,
    output_path: str | Path | None = None,
) -> dict:
    """Assemble standard extraction dict from raw per-layer states."""
    extraction = make_empty_extraction(meta)
    labels = labels or {}
    n_graphs = int(targets["cls_repr"].shape[0]) if "cls_repr" in targets else None
    node_mol_id = repeated_mol_ids_from_mask(masks["node"]) if "node" in masks else _mol_ids_for_target(targets["atomic_reprs"])
    edge_mol_id = repeated_mol_ids_from_mask(masks["edge"]) if "edge" in masks else _mol_ids_for_target(targets["edge_reprs"])
    graph_mol_id = torch.arange(n_graphs or targets["cls_repr"].shape[0], dtype=torch.long)

    for layer_id, state in analysis_states.items():
        if "node_raw" in state and "atomic_reprs" in targets:
            add_layer_level(
                extraction,
                int(layer_id),
                "node",
                ensure_level_block(state["node_raw"], targets["atomic_reprs"], node_mol_id, labels.get("node", {})),
            )
        edge_target = targets.get("edge_reprs", targets.get("pair_reprs"))
        if "edge_raw" in state and edge_target is not None:
            add_layer_level(
                extraction,
                int(layer_id),
                "edge",
                ensure_level_block(state["edge_raw"], edge_target, edge_mol_id, labels.get("edge", {})),
            )
        if "graph_raw" in state and "cls_repr" in targets:
            add_layer_level(
                extraction,
                int(layer_id),
                "graph",
                ensure_level_block(state["graph_raw"], targets["cls_repr"], graph_mol_id, labels.get("graph", {})),
            )
    if output_path is not None:
        save_extraction(extraction, output_path)
    return extraction


def write_smoke_extraction(backbone: str, edge_scope: str, output_path: str | Path, split: str = "test") -> None:
    generator = torch.Generator(device="cpu").manual_seed(0)
    analysis_states = {
        1: {
            "node_raw": torch.randn(6, 8, generator=generator),
            "edge_raw": torch.randn(6, 8, generator=generator),
            "graph_raw": torch.randn(3, 8, generator=generator),
        }
    }
    targets = {
        "atomic_reprs": torch.randn(6, 10, generator=generator),
        "edge_reprs": torch.randn(6, 5, generator=generator),
        "cls_repr": torch.randn(3, 10, generator=generator),
    }
    masks = {
        "node": torch.tensor([[True, True, False], [True, False, True], [True, True, False]]),
        "edge": torch.tensor(
            [
                [[False, True, True], [True, False, False], [False, False, False]],
                [[False, True, False], [False, False, True], [True, False, False]],
                [[False, False, False], [False, False, False], [False, False, False]],
            ]
        ),
    }
    labels = {
        "node": {"atom_type_degree": torch.tensor([0, 1, 0, 2, 1, 2])},
        "edge": {"distance_bin": torch.tensor([1, 1, 2, 2, 3, 3]), "bonded": torch.tensor([1, 1, 0, 0, 0, 0])},
        "graph": {"mu": torch.tensor([0.1, 0.2, 0.3])},
    }
    meta = {
        "experiment_id": "smoke",
        "artifact_kind": "smoke",
        "run_status": "complete",
        "backbone": backbone,
        "variant": "baseline",
        "checkpoint": "smoke",
        "checkpoint_status": "synthetic",
        "dataset": "synthetic",
        "conditioning": [],
        "data_seed": 0,
        "split": split,
        "timestep": 0.5,
        "noise_seed": 0,
        "edge_scope": edge_scope,
        "target_encoder": "unimolv2_1.1B",
    }
    assemble_extraction(meta, analysis_states, targets, masks, labels, output_path)
