"""Validate trusted training arguments against the registered analysis contract."""

from __future__ import annotations

import argparse
import pickle
import sys
from pathlib import Path
from typing import Iterable, Sequence


VARIANT_CONTRACTS = {
    "baseline": {
        "model": "egnn_dynamics",
        "alignment_layer": None,
        "align_types": (),
    },
    "all_layer_node_edge_cls": {
        "model": "egnn_repa_dynamics",
        "alignment_layer": -1,
        "align_types": ("cls", "edge", "node"),
    },
    "all_layer_node_edge": {
        "model": "egnn_repa_dynamics",
        "alignment_layer": -1,
        "align_types": ("edge", "node"),
    },
    "all_layer_edge_cls": {
        "model": "egnn_repa_dynamics",
        "alignment_layer": -1,
        "align_types": ("cls", "edge"),
    },
    "all_layer_node_cls": {
        "model": "egnn_repa_dynamics",
        "alignment_layer": -1,
        "align_types": ("cls", "node"),
    },
    "all_layer_node_only": {
        "model": "egnn_repa_dynamics",
        "alignment_layer": -1,
        "align_types": ('node',),
    },
    "all_layer_edge_only": {
        "model": "egnn_repa_dynamics",
        "alignment_layer": -1,
        "align_types": ('edge',),
    },
    "all_layer_graph_only": {
        "model": "egnn_repa_dynamics",
        "alignment_layer": -1,
        "align_types": ('cls',),
    },
    "all_layer_node_edge_cls_uniform": {
        "model": "egnn_repa_dynamics",
        "alignment_layer": -1,
        "align_types": ('cls', 'edge', 'node'),
    },
    "single_layer_node_edge_cls": {
        "model": "egnn_repa_dynamics",
        "alignment_layer": 9,
        "align_types": ("cls", "edge", "node"),
    },
}


def canonical_conditioning(values: object) -> tuple[str, ...]:
    if values is None:
        return ()
    if isinstance(values, str):
        values = values.split()
    try:
        normalized = {
            str(value).strip().lower()
            for value in values  # type: ignore[union-attr]
            if str(value).strip()
        }
    except TypeError as exc:
        raise ValueError("conditioning must be a string or iterable") from exc
    return tuple(sorted(normalized))


def _payload_field(payload: object, field: str) -> object:
    if isinstance(payload, dict):
        if field not in payload:
            raise ValueError(f"training arguments are missing the {field} field")
        return payload[field]
    if not hasattr(payload, field):
        raise ValueError(f"training arguments are missing the {field} field")
    return getattr(payload, field)


def _payload_has_field(payload: object, field: str) -> bool:
    if isinstance(payload, dict):
        return field in payload
    return hasattr(payload, field)


def canonical_dataset_cohort(dataset: object) -> str:
    name = str(dataset).strip().lower()
    if name in {"qm9", "qm9_repa"}:
        return "full"
    if name in {"qm9_first_half", "qm9_repa_first_half"}:
        return "first_half"
    if name in {"qm9_second_half", "qm9_repa_second_half"}:
        return "second_half"
    raise ValueError(f"unsupported training dataset for QM9 cohort validation: {dataset!r}")


def canonical_align_types(
    values: object, *, legacy_none_as_full: bool = False
) -> tuple[str, ...]:
    # GeoLDM checkpoints created before explicit per-component switches used
    # None as the full node+edge+cls default (see egnn/egnn_repa.py).
    if values is None:
        if legacy_none_as_full:
            return ("cls", "edge", "node")
        raise ValueError(
            "repa_align_types=None requires explicit legacy opt-in"
        )
    if isinstance(values, str):
        values = values.split()
    try:
        normalized = {
            "cls" if str(value).strip().lower() == "graph" else str(value).strip().lower()
            for value in values  # type: ignore[union-attr]
            if str(value).strip()
        }
    except TypeError as exc:
        raise ValueError("repa_align_types must be a string or iterable") from exc
    return tuple(sorted(normalized))


def validate_variant(
    payload: object,
    expected_variant: str,
    *,
    legacy_none_align_types_as_full: bool = False,
    legacy_missing_align_types_as_node_edge: bool = False,
) -> None:
    if expected_variant not in VARIANT_CONTRACTS:
        raise ValueError(f"unsupported expected variant: {expected_variant!r}")
    contract = VARIANT_CONTRACTS[expected_variant]
    actual_model = str(_payload_field(payload, "model")).strip()
    if actual_model != contract["model"]:
        raise ValueError(
            "training variant mismatch: "
            f"expected model={contract['model']!r}, got {actual_model!r}"
        )
    if expected_variant == "baseline":
        return
    if expected_variant == "all_layer_node_edge_cls_uniform":
        if _payload_field(payload, "repa_layer_weighting") != "uniform":
            raise ValueError("Uniform-depth variant requires repa_layer_weighting=uniform")
    actual_layer = int(_payload_field(payload, "alignment_layer"))
    if _payload_has_field(payload, "repa_align_types"):
        raw_align_types = _payload_field(payload, "repa_align_types")
        if raw_align_types is None and legacy_none_align_types_as_full:
            cls_z_dim = int(_payload_field(payload, "cls_z_dim"))
            if cls_z_dim <= 0:
                raise ValueError(
                    "legacy repa_align_types=None requires cls_z_dim > 0 "
                    "for full cls alignment"
                )
        actual_types = canonical_align_types(
            raw_align_types,
            legacy_none_as_full=legacy_none_align_types_as_full,
        )
    else:
        if expected_variant == "all_layer_node_edge_cls":
            cls_z_dim = int(_payload_field(payload, "cls_z_dim"))
            if cls_z_dim <= 0:
                raise ValueError(
                    "training arguments are missing the repa_align_types field and "
                    "do not enable legacy cls alignment"
                )
            actual_types = ("cls", "edge", "node")
        elif (
            expected_variant == "all_layer_node_edge"
            and legacy_missing_align_types_as_node_edge
        ):
            if (
                _payload_has_field(payload, "cls_z_dim")
                and int(_payload_field(payload, "cls_z_dim")) != 0
            ):
                raise ValueError(
                    "legacy missing repa_align_types as node+edge requires "
                    "cls_z_dim to be missing or 0"
                )
            actual_types = ("edge", "node")
        else:
            raise ValueError("training arguments are missing the repa_align_types field")
    if actual_layer != contract["alignment_layer"] or actual_types != contract["align_types"]:
        raise ValueError(
            "training variant mismatch: "
            f"expected alignment_layer={contract['alignment_layer']!r}, "
            f"repa_align_types={contract['align_types']!r}; got "
            f"alignment_layer={actual_layer!r}, repa_align_types={actual_types!r}"
        )


def validate_paths(
    paths: Iterable[Path],
    expected: object,
    *,
    expected_dataset_cohort: str | None = None,
    expected_variant: str | None = None,
    legacy_none_align_types_as_full: bool = False,
    legacy_missing_align_types_as_node_edge: bool = False,
) -> dict[str, tuple[str, ...]]:
    expected_values = canonical_conditioning(expected)
    validated: dict[str, tuple[str, ...]] = {}
    for configured_path in paths:
        path = Path(configured_path).resolve()
        if not path.is_file():
            raise FileNotFoundError(path)
        with path.open("rb") as handle:
            payload = pickle.load(handle)
        actual_values = canonical_conditioning(_payload_field(payload, "conditioning"))
        if actual_values != expected_values:
            raise ValueError(
                "training conditioning mismatch for "
                f"{path}: expected {expected_values}, got {actual_values}"
            )
        if expected_dataset_cohort is not None:
            actual_cohort = canonical_dataset_cohort(_payload_field(payload, "dataset"))
            if actual_cohort != expected_dataset_cohort:
                raise ValueError(
                    "training dataset cohort mismatch for "
                    f"{path}: expected {expected_dataset_cohort!r}, got {actual_cohort!r}"
                )
        if expected_variant is not None:
            try:
                validate_variant(
                    payload,
                    expected_variant,
                    legacy_none_align_types_as_full=legacy_none_align_types_as_full,
                    legacy_missing_align_types_as_node_edge=(
                        legacy_missing_align_types_as_node_edge
                    ),
                )
            except ValueError as exc:
                raise ValueError(f"{exc} for {path}") from exc
        validated[str(path)] = actual_values
    if not validated:
        raise ValueError("at least one --args-pickle path is required")
    return validated


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--expected-conditioning",
        required=True,
        help="whitespace-separated canonical conditioning names; empty for unconditional",
    )
    parser.add_argument("--args-pickle", type=Path, nargs="+", required=True)
    parser.add_argument(
        "--expected-dataset-cohort",
        choices=["full", "first_half", "second_half"],
        default=None,
    )
    parser.add_argument(
        "--expected-variant",
        choices=sorted(VARIANT_CONTRACTS),
        default=None,
    )
    parser.add_argument(
        "--legacy-none-align-types-as-full",
        action="store_true",
        help=(
            "interpret repa_align_types=None using the legacy GeoLDM "
            "node+edge+cls default"
        ),
    )
    parser.add_argument(
        "--legacy-missing-align-types-as-node-edge",
        action="store_true",
        help=(
            "interpret a missing GeoLDM repa_align_types field as the legacy "
            "node+edge behavior only when cls_z_dim is missing or 0"
        ),
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        validated = validate_paths(
            args.args_pickle,
            args.expected_conditioning,
            expected_dataset_cohort=args.expected_dataset_cohort,
            expected_variant=args.expected_variant,
            legacy_none_align_types_as_full=args.legacy_none_align_types_as_full,
            legacy_missing_align_types_as_node_edge=(
                args.legacy_missing_align_types_as_node_edge
            ),
        )
    except (OSError, pickle.PickleError, TypeError, ValueError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    expected = canonical_conditioning(args.expected_conditioning)
    print(
        "Validated training conditioning "
        f"{expected} for {len(validated)} args.pickle file(s)."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
