"""Exact result-coverage manifests for strict formal analysis phases."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterable, Mapping
from pathlib import Path


COVERAGE_PROTOCOL = "formal_coverage"
ALIGNMENT_KEY_FIELDS = (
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
PROBE_KEY_FIELDS = (
    "experiment_id",
    "backbone",
    "variant",
    "timestep",
    "noise_seed",
    "sampling_strategy",
    "sampling_manifest_id",
    "layer_id",
    "level",
    "label",
    "probe_seed",
    "sample_view",
)
REFERENCE_PROBE_KEY_FIELDS = (
    "encoder_id",
    "sampling_manifest_id",
    "level",
    "label",
    "probe_seed",
    "sample_view",
)
KEY_FIELDS = {
    "alignment": ALIGNMENT_KEY_FIELDS,
    "probe": PROBE_KEY_FIELDS,
    "reference_probe": REFERENCE_PROBE_KEY_FIELDS,
}
STATUS_FIELD = {
    "alignment": "metric_status",
    "probe": "status",
    "reference_probe": "status",
}


def _canonical_value(field: str, value: object) -> str:
    if value is None:
        return ""
    if field == "timestep":
        if isinstance(value, bool):
            raise ValueError(
                f"coverage key field {field!r} must be numeric and in [0, 1]: {value!r}"
            )
        try:
            value = float(value)
        except (TypeError, ValueError) as exc:
            raise ValueError(
                f"coverage key field {field!r} must be numeric and in [0, 1]: {value!r}"
            ) from exc
        if not 0.0 <= value <= 1.0:
            raise ValueError(
                f"coverage key field {field!r} must be numeric and in [0, 1]: {value!r}"
            )
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, float):
        return format(value, ".17g")
    return str(value)


def _fields_for_phase(phase: str) -> tuple[str, ...]:
    try:
        return KEY_FIELDS[phase]
    except KeyError as exc:
        raise ValueError(f"unsupported coverage phase: {phase!r}") from exc


def coverage_key(row: Mapping, phase: str) -> tuple[str, ...]:
    fields = _fields_for_phase(phase)
    missing = [field for field in fields if field not in row]
    if missing:
        raise ValueError(f"{phase} coverage row missing key fields: {missing}")
    values = tuple(_canonical_value(field, row[field]) for field in fields)
    blank = [field for field, value in zip(fields, values) if not value]
    if blank:
        raise ValueError(f"{phase} coverage row has blank key fields: {blank}")
    return values


def _manifest_payload(rows: Iterable[Mapping], phase: str) -> dict:
    fields = _fields_for_phase(phase)
    normalized = []
    seen: set[tuple[str, ...]] = set()
    for input_row in rows:
        row = dict(input_row)
        key = coverage_key(row, phase)
        if key in seen:
            raise ValueError(f"duplicate expected coverage key for {phase}: {key}")
        seen.add(key)
        if "expected_status" not in row:
            raise ValueError(f"expected coverage row is missing expected_status: {key}")
        allowed = row.get("allowed_statuses", [row["expected_status"]])
        if not isinstance(allowed, (list, tuple)) or not allowed:
            raise ValueError(f"allowed_statuses must be a non-empty list: {key}")
        if row["expected_status"] not in allowed:
            raise ValueError(f"expected_status must be present in allowed_statuses: {key}")
        required = row.get("required_fields", [])
        if not isinstance(required, (list, tuple)):
            raise ValueError(f"required_fields must be a list: {key}")
        row["allowed_statuses"] = sorted({str(value) for value in allowed})
        row["required_fields"] = sorted({str(value) for value in required})
        normalized.append(row)
    normalized.sort(key=lambda row: coverage_key(row, phase))
    if not normalized:
        raise ValueError(f"expected coverage for {phase} cannot be empty")
    return {
        "coverage_protocol": COVERAGE_PROTOCOL,
        "phase": phase,
        "key_fields": list(fields),
        "rows": normalized,
    }


def _manifest_id(payload: Mapping) -> str:
    canonical = {
        key: value for key, value in payload.items() if key != "manifest_id"
    }
    encoded = json.dumps(
        canonical, sort_keys=True, separators=(",", ":"), ensure_ascii=True
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def write_expected_coverage(rows: Iterable[Mapping], phase: str, path: Path) -> dict:
    payload = _manifest_payload(rows, phase)
    payload["manifest_id"] = _manifest_id(payload)
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_name(output.name + ".tmp")
    temporary.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    temporary.replace(output)
    return payload


def load_coverage(path: Path) -> dict:
    source = Path(path)
    try:
        payload = json.loads(source.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"invalid coverage manifest: {source}") from exc
    if not isinstance(payload, dict):
        raise ValueError(f"coverage manifest must be a JSON object: {source}")
    phase = payload.get("phase")
    if payload.get("coverage_protocol") != COVERAGE_PROTOCOL:
        raise ValueError(f"unsupported coverage protocol: {source}")
    if payload.get("key_fields") != list(_fields_for_phase(phase)):
        raise ValueError(f"coverage key-field contract mismatch: {source}")
    if not isinstance(payload.get("rows"), list):
        raise ValueError(f"coverage rows must be a list: {source}")
    expected_id = _manifest_id(payload)
    if payload.get("manifest_id") != expected_id:
        raise ValueError(f"coverage manifest SHA identity mismatch: {source}")
    _manifest_payload(payload["rows"], phase)
    return payload


def _is_blank(value: object) -> bool:
    return value is None or (isinstance(value, str) and not value.strip())


def validate_coverage(actual_rows: Iterable[Mapping], manifest: Mapping, phase: str) -> None:
    if manifest.get("coverage_protocol") != COVERAGE_PROTOCOL:
        raise ValueError("coverage manifest uses an unsupported protocol")
    if manifest.get("phase") != phase:
        raise ValueError(
            f"coverage phase mismatch: expected {phase!r}, got {manifest.get('phase')!r}"
        )
    if manifest.get("manifest_id") != _manifest_id(manifest):
        raise ValueError("coverage manifest identity does not match its contents")

    expected_by_key = {}
    for expected in manifest.get("rows", []):
        key = coverage_key(expected, phase)
        if key in expected_by_key:
            raise ValueError(f"duplicate expected coverage key for {phase}: {key}")
        expected_by_key[key] = expected

    actual_by_key = {}
    for actual in actual_rows:
        key = coverage_key(actual, phase)
        if key in actual_by_key:
            raise ValueError(f"duplicate actual coverage key for {phase}: {key}")
        actual_by_key[key] = actual
        if actual.get("coverage_manifest_id") != manifest.get("manifest_id"):
            raise ValueError(f"coverage manifest ID mismatch for key {key}")

    missing = sorted(set(expected_by_key).difference(actual_by_key))
    if missing:
        raise ValueError(f"missing coverage keys for {phase}: {missing[:3]}")
    extra = sorted(set(actual_by_key).difference(expected_by_key))
    if extra:
        raise ValueError(f"unexpected coverage keys for {phase}: {extra[:3]}")

    status_field = STATUS_FIELD[phase]
    for key, expected in expected_by_key.items():
        actual = actual_by_key[key]
        allowed = set(expected.get("allowed_statuses", [expected["expected_status"]]))
        status = actual.get(status_field)
        if status not in allowed:
            raise ValueError(
                f"status mismatch for {phase} key {key}: "
                f"expected one of {sorted(allowed)}, got {status!r}"
            )
        for field in expected.get("required_fields", []):
            if status != expected.get("expected_status"):
                break
            if field not in actual or _is_blank(actual[field]):
                raise ValueError(f"required field {field!r} is blank for {phase} key {key}")
        if status != expected.get("expected_status") and str(status).startswith("skipped"):
            if _is_blank(actual.get("skip_reason")):
                raise ValueError(f"skip_reason is blank for {phase} key {key}")
