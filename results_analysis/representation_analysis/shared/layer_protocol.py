"""Layer-grid contracts for formal representation analysis."""

from __future__ import annotations

from collections import defaultdict
from typing import Mapping, Sequence


def expected_one_based_layers(expected_num_layers: int) -> tuple[int, ...]:
    """Return the exact one-based layer IDs required by the protocol."""
    if isinstance(expected_num_layers, bool) or expected_num_layers <= 0:
        raise ValueError("expected_num_layers must be positive")
    return tuple(range(1, int(expected_num_layers) + 1))


def validate_complete_layer_grid(
    rows: Sequence[Mapping],
    *,
    expected_num_layers: int,
    group_fields: Sequence[str],
    source: str,
) -> tuple[int, ...]:
    """Require every selected panel group to contain exactly all expected layers."""
    expected = expected_one_based_layers(expected_num_layers)
    grouped: dict[tuple[str, ...], set[int]] = defaultdict(set)
    for row in rows:
        try:
            key = tuple(str(row[field]) for field in group_fields)
            raw_layer_id = row["layer_id"]
        except KeyError as exc:
            raise ValueError(
                f"{source} row is missing required layer-grid field: {exc.args[0]}"
            ) from exc
        if isinstance(raw_layer_id, bool):
            raise ValueError(f"{source} has invalid boolean layer_id")
        try:
            layer_id = int(raw_layer_id)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"{source} has invalid layer_id: {raw_layer_id!r}") from exc
        grouped[key].add(layer_id)

    if not grouped:
        raise ValueError(f"{source} contains no rows for layer validation")
    for key, actual_set in sorted(grouped.items()):
        actual = tuple(sorted(actual_set))
        if actual != expected:
            raise ValueError(
                f"{source} layer grid mismatch for {key}: "
                f"expected={list(expected)}, actual={list(actual)}"
            )
    return expected
