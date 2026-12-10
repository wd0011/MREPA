"""Probe-label helpers for node, edge, and graph-level representation analysis."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Sequence

import torch


DISTANCE_BINS = torch.tensor([0.0, 1.0, 1.2, 1.4, 1.6, 2.0, 3.0, float("inf")])


@dataclass(frozen=True)
class LabelBundle:
    values: torch.Tensor
    available: bool
    name: str


def encode_joint_labels(*labels: torch.Tensor) -> torch.Tensor:
    """Encode multiple integer label columns into compact joint class ids."""
    if not labels:
        raise ValueError("at least one label tensor is required")
    stacked = torch.stack([label.long().view(-1) for label in labels], dim=1)
    unique, inverse = torch.unique(stacked, dim=0, return_inverse=True)
    return inverse.long()


def distance_bins_from_positions(positions: torch.Tensor, pair_indices: torch.Tensor | None = None) -> torch.Tensor:
    """Return distance-bin ids for all ordered pairs or selected pair indices."""
    if positions.ndim != 2 or positions.shape[1] != 3:
        raise ValueError("positions must have shape [n_atoms, 3]")
    distances = torch.cdist(positions.float(), positions.float()).reshape(-1)
    if pair_indices is not None:
        distances = distances[pair_indices.long()]
    bins = DISTANCE_BINS.to(device=distances.device, dtype=distances.dtype)
    return torch.bucketize(distances, bins[1:-1], right=True).long()


def infer_bond_orders_from_geometry(
    positions: torch.Tensor,
    atom_type_ids: torch.Tensor,
    atom_decoder: Sequence[str],
    heavy_atom_mask: torch.Tensor,
    bond_order_fn: Callable[[str, str, float], int],
) -> torch.Tensor:
    """Infer ordered heavy-atom bond orders from clean QM9 geometry."""
    if positions.ndim != 3 or positions.shape[-1] != 3:
        raise ValueError("positions must have shape [batch, n_atoms, 3]")
    if atom_type_ids.shape != positions.shape[:2]:
        raise ValueError("atom_type_ids must match positions[:2]")
    if heavy_atom_mask.shape != positions.shape[:2]:
        raise ValueError("heavy_atom_mask must match positions[:2]")

    positions = positions.detach().cpu().float()
    atom_type_ids = atom_type_ids.detach().cpu().long()
    heavy_atom_mask = heavy_atom_mask.detach().cpu().bool()
    bond_orders = torch.zeros(positions.shape[:2] + (positions.shape[1],), dtype=torch.long)
    for batch_idx in range(positions.shape[0]):
        atom_indices = torch.where(heavy_atom_mask[batch_idx])[0].tolist()
        for offset, atom_i in enumerate(atom_indices):
            type_i = atom_decoder[int(atom_type_ids[batch_idx, atom_i])]
            for atom_j in atom_indices[offset + 1 :]:
                type_j = atom_decoder[int(atom_type_ids[batch_idx, atom_j])]
                distance = torch.linalg.vector_norm(
                    positions[batch_idx, atom_i] - positions[batch_idx, atom_j]
                ).item()
                order = int(bond_order_fn(type_i, type_j, distance))
                bond_orders[batch_idx, atom_i, atom_j] = order
                bond_orders[batch_idx, atom_j, atom_i] = order
    return bond_orders


def heavy_atom_degrees_from_adjacency(adjacency: torch.Tensor, heavy_atom_mask: torch.Tensor) -> torch.Tensor:
    if adjacency.ndim != 2 or adjacency.shape[0] != adjacency.shape[1]:
        raise ValueError("adjacency must be square")
    heavy = heavy_atom_mask.bool()
    sub = adjacency.bool()[heavy][:, heavy]
    return sub.sum(dim=1).long()


def ordered_offdiag_mask(n_atoms: int, device: torch.device | None = None) -> torch.Tensor:
    mask = torch.ones((n_atoms, n_atoms), dtype=torch.bool, device=device)
    mask.fill_diagonal_(False)
    return mask.reshape(-1)


def balanced_binary_indices(labels: torch.Tensor, seed: int = 0) -> torch.Tensor:
    """Return equal-count row indices for binary labels 0/1."""
    labels = labels.long().view(-1)
    zero = torch.where(labels == 0)[0]
    one = torch.where(labels == 1)[0]
    n = min(zero.numel(), one.numel())
    if n == 0:
        raise ValueError("both binary classes must be present")
    generator = torch.Generator(device="cpu")
    generator.manual_seed(seed)
    zero = zero[torch.randperm(zero.numel(), generator=generator)[:n]]
    one = one[torch.randperm(one.numel(), generator=generator)[:n]]
    return torch.cat([zero, one]).sort().values
