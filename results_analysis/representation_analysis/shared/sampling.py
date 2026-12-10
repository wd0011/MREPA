"""Stable, feature-independent row sampling for molecular representation analysis."""

from __future__ import annotations

import hashlib
import json
import os
import uuid
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Mapping

import torch

from results_analysis.representation_analysis.shared.protocol import SAMPLING_PROTOCOL


LEVELS = ("node", "edge", "graph")
STRATEGIES = ("row_uniform", "molecule_first")
_HASH_MASK = (1 << 63) - 1


@dataclass(frozen=True)
class SamplingSpec:
    dataset: str
    split: str
    strategy: str
    seed: int
    min_heavy_atoms: int
    caps: Mapping[str, int | None]

    def normalized(self) -> dict:
        if self.strategy not in STRATEGIES:
            raise ValueError(f"unknown sampling strategy: {self.strategy!r}")
        if self.min_heavy_atoms < 1:
            raise ValueError("min_heavy_atoms must be positive")
        unknown = set(self.caps).difference(LEVELS)
        if unknown:
            raise ValueError(f"unknown sampling levels: {sorted(unknown)}")
        caps = {}
        for level in LEVELS:
            value = self.caps.get(level)
            if value is not None and int(value) <= 0:
                raise ValueError(f"{level} cap must be positive or None")
            caps[level] = None if value is None else int(value)
        return {
            **{key: value for key, value in asdict(self).items() if key != "caps"},
            "seed": int(self.seed),
            "min_heavy_atoms": int(self.min_heavy_atoms),
            "caps": caps,
            "protocol": SAMPLING_PROTOCOL,
        }


def _canonical_hash(payload: Mapping) -> str:
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _dataset_fingerprint(molecule_ids: torch.Tensor, heavy_atom_counts: torch.Tensor) -> str:
    digest = hashlib.sha256()
    for tensor in (molecule_ids, heavy_atom_counts):
        value = tensor.detach().cpu().long().contiguous()
        digest.update(str(tuple(value.shape)).encode("ascii"))
        digest.update(value.numpy().tobytes())
    return digest.hexdigest()


def _stable_score(
    molecule_ids: torch.Tensor,
    entity_ids: torch.Tensor,
    secondary_entity_ids: torch.Tensor,
    seed: int,
) -> torch.Tensor:
    # Integer overflow is intentional. The SplitMix64-style finalizer provides
    # avalanche mixing, so adjacent entity ordinals from one molecule do not
    # receive adjacent scores and enter a row-uniform sample as a block.
    seed_term = (int(seed) * 1_442_695_040_888_963_407) & _HASH_MASK
    score = (
        molecule_ids.long() * 2_862_933_555_777_941_757
        + entity_ids.long() * 3_037_000_493
        + secondary_entity_ids.long() * 2_176_453_141
        + seed_term
    )
    score = torch.bitwise_and(score, _HASH_MASK)
    score = torch.bitwise_xor(score, torch.bitwise_right_shift(score, 30))
    score = torch.bitwise_and(score * -4_658_895_280_553_007_687, _HASH_MASK)
    score = torch.bitwise_xor(score, torch.bitwise_right_shift(score, 27))
    score = torch.bitwise_and(score * -7_723_592_293_110_705_685, _HASH_MASK)
    score = torch.bitwise_xor(score, torch.bitwise_right_shift(score, 31))
    return torch.bitwise_and(score, _HASH_MASK)


def _candidate_rows(molecule_ids: torch.Tensor, counts: torch.Tensor, level: str) -> torch.Tensor:
    molecule_ids = molecule_ids.detach().cpu().long().view(-1)
    counts = counts.detach().cpu().long().view(-1)
    repeated_molecules = torch.repeat_interleave(molecule_ids, counts)
    if repeated_molecules.numel() == 0:
        return torch.empty((0, 3), dtype=torch.long)
    starts = torch.cumsum(counts, dim=0) - counts
    local_ordinal = torch.arange(repeated_molecules.numel(), dtype=torch.long) - torch.repeat_interleave(
        starts, counts
    )
    if level == "graph":
        first = torch.full_like(repeated_molecules, -1)
        second = torch.full_like(repeated_molecules, -1)
    elif level == "node":
        first = local_ordinal
        second = torch.full_like(first, -1)
    elif level == "edge":
        heavy_counts = ((1.0 + torch.sqrt(1.0 + 4.0 * counts.double())) / 2.0).round().long()
        heavy_count_by_row = torch.repeat_interleave(heavy_counts, counts)
        first = torch.div(local_ordinal, heavy_count_by_row - 1, rounding_mode="floor")
        remainder = torch.remainder(local_ordinal, heavy_count_by_row - 1)
        second = remainder + (remainder >= first).long()
    else:
        raise ValueError(f"unknown level: {level!r}")
    return torch.stack([repeated_molecules, first, second], dim=1)


def _lexicographic_rows(rows: torch.Tensor) -> torch.Tensor:
    if rows.numel() == 0:
        return rows.reshape(0, 3)
    order = torch.argsort(rows[:, 2], stable=True)
    order = order[torch.argsort(rows[order, 1], stable=True)]
    order = order[torch.argsort(rows[order, 0], stable=True)]
    return rows[order]


def _select_rows(rows: torch.Tensor, counts_by_molecule: torch.Tensor, cap: int | None, strategy: str, seed: int) -> torch.Tensor:
    if cap is None or rows.shape[0] <= cap:
        return _lexicographic_rows(rows)
    molecule_ids = rows[:, 0]
    entity_ids = rows[:, 1]
    secondary_entity_ids = rows[:, 2]
    entity_score = _stable_score(molecule_ids, entity_ids, secondary_entity_ids, seed)
    if strategy == "row_uniform":
        order = torch.topk(entity_score, k=int(cap), largest=False, sorted=False).indices
    elif strategy == "molecule_first":
        counts = torch.repeat_interleave(counts_by_molecule.detach().cpu().long(), counts_by_molecule)
        molecule_score = _stable_score(
            molecule_ids,
            torch.zeros_like(entity_ids),
            torch.zeros_like(entity_ids),
            seed,
        )
        offsets = torch.remainder(molecule_score, counts)
        starts = torch.cumsum(counts_by_molecule, dim=0) - counts_by_molecule
        local_ordinal = torch.arange(rows.shape[0], dtype=torch.long) - torch.repeat_interleave(
            starts, counts_by_molecule
        )
        round_id = torch.remainder(local_ordinal + offsets, counts)
        # Stable chained sorts implement (round_id, molecule_score, entity_score).
        order = torch.argsort(entity_score, stable=True)
        order = order[torch.argsort(molecule_score[order], stable=True)]
        order = order[torch.argsort(round_id[order], stable=True)]
    else:
        raise ValueError(f"unknown sampling strategy: {strategy!r}")
    return _lexicographic_rows(rows[order[: int(cap)]])


def build_sampling_manifest(
    *,
    molecule_ids: torch.Tensor,
    heavy_atom_counts: torch.Tensor,
    spec: SamplingSpec,
) -> dict:
    config = spec.normalized()
    molecule_ids = molecule_ids.detach().cpu().long().view(-1)
    heavy_atom_counts = heavy_atom_counts.detach().cpu().long().view(-1)
    if molecule_ids.shape != heavy_atom_counts.shape:
        raise ValueError("molecule_ids and heavy_atom_counts must have the same shape")
    if torch.unique(molecule_ids).numel() != molecule_ids.numel():
        raise ValueError("molecule_ids must be unique within one split")
    if bool((heavy_atom_counts < 0).any()):
        raise ValueError("heavy_atom_counts must be non-negative")

    fingerprint = _dataset_fingerprint(molecule_ids, heavy_atom_counts)
    eligible = heavy_atom_counts >= int(config["min_heavy_atoms"])
    eligible_ids = molecule_ids[eligible]
    node_counts = heavy_atom_counts[eligible]
    edge_counts = node_counts * (node_counts - 1)
    graph_counts = torch.ones_like(node_counts)
    counts = {"node": node_counts, "edge": edge_counts, "graph": graph_counts}

    levels = {}
    for level in LEVELS:
        candidates = _candidate_rows(eligible_ids, counts[level], level)
        selected = _select_rows(
            candidates,
            counts[level],
            config["caps"][level],
            "row_uniform" if level == "graph" else config["strategy"],
            int(config["seed"]),
        )
        levels[level] = {
            "row_ids": selected,
            "candidate_count": int(candidates.shape[0]),
            "selected_count": int(selected.shape[0]),
            "unique_molecule_count": int(torch.unique(selected[:, 0]).numel()),
        }

    identity = {"config": config, "dataset_fingerprint": fingerprint}
    return {
        "manifest_id": _canonical_hash(identity),
        "dataset_fingerprint": fingerprint,
        "config": config,
        "eligible_molecule_count": int(eligible.sum()),
        "excluded_molecule_count": int((~eligible).sum()),
        "levels": levels,
    }


def load_or_create_sampling_manifest(
    path: str | Path,
    *,
    molecule_ids: torch.Tensor,
    heavy_atom_counts: torch.Tensor,
    spec: SamplingSpec,
) -> dict:
    path = Path(path)
    expected = build_sampling_manifest(
        molecule_ids=molecule_ids,
        heavy_atom_counts=heavy_atom_counts,
        spec=spec,
    )
    if path.exists():
        existing = torch.load(path, map_location="cpu")
        if existing.get("dataset_fingerprint") != expected["dataset_fingerprint"]:
            raise ValueError(f"sampling manifest dataset fingerprint mismatch: {path}")
        if existing.get("manifest_id") != expected["manifest_id"]:
            raise ValueError(f"sampling manifest configuration mismatch: {path}")
        for level in LEVELS:
            if not torch.equal(
                existing["levels"][level]["row_ids"],
                expected["levels"][level]["row_ids"],
            ):
                raise ValueError(f"sampling manifest row mismatch for {level}: {path}")
        return existing

    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(
        f"{path.name}.{os.getpid()}.{uuid.uuid4().hex}.tmp"
    )
    try:
        torch.save(expected, temporary)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)
    return expected


def selected_row_lookup(manifest: Mapping, level: str) -> set[tuple[int, int, int]]:
    if level not in LEVELS:
        raise ValueError(f"unknown level: {level!r}")
    return {tuple(map(int, row)) for row in manifest["levels"][level]["row_ids"].tolist()}
