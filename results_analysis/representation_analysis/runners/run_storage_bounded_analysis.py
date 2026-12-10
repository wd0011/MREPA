"""Run storage-bounded EDM/GeoLDM representation analysis condition by condition."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import shutil
import subprocess
import sys
import threading
import time
import uuid
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from contextlib import contextmanager, nullcontext
from dataclasses import asdict, dataclass
from functools import lru_cache
from pathlib import Path
from typing import Callable, Iterable, Mapping, Sequence

from results_analysis.representation_analysis.shared.io import write_csv
from results_analysis.representation_analysis.shared.coverage import (
    coverage_key,
    load_coverage,
    validate_coverage,
    write_expected_coverage,
)
from results_analysis.representation_analysis.shared.protocol import (
    SAMPLING_PROTOCOL,
    analysis_source_sha256 as compute_analysis_source_sha256,
)
from results_analysis.representation_analysis.shared.layer_protocol import (
    validate_complete_layer_grid,
)


TEMP_SENTINEL = ".mrepa_storage_bounded_temp"
RUN_MANIFEST_PROTOCOL = "formal"
ALIGNMENT_CAP = 10_000
PROBE_CAPS = {
    "train": {"node": 200_000, "edge": 200_000},
    "valid": {"node": 20_000, "edge": 20_000},
    "test": {"node": 20_000, "edge": 20_000},
}
PROBE_LEVELS = ("node", "edge", "graph")
FORMAL_NOISE_SEEDS = (0, 1, 2)


def probe_entry_schedule(
    *,
    expected_num_layers: int,
    layer_ids: Sequence[int] | None = None,
    levels: Sequence[str] = PROBE_LEVELS,
) -> list[tuple[int, str]]:
    """Return the deterministic all-layer probe entry schedule."""
    if expected_num_layers <= 0:
        raise ValueError("expected_num_layers must be positive")
    normalized_levels = tuple(str(level) for level in levels)
    if not normalized_levels or any(level not in PROBE_LEVELS for level in normalized_levels):
        raise ValueError(f"probe levels must be selected from {PROBE_LEVELS}")
    if len(set(normalized_levels)) != len(normalized_levels):
        raise ValueError("probe levels must not contain duplicates")
    normalized_layers = (
        tuple(range(1, int(expected_num_layers) + 1))
        if layer_ids is None
        else tuple(int(layer_id) for layer_id in layer_ids)
    )
    if not normalized_layers:
        raise ValueError("probe layer_ids must not be empty")
    if len(set(normalized_layers)) != len(normalized_layers):
        raise ValueError("probe layer_ids must not contain duplicates")
    if any(layer_id <= 0 or layer_id > int(expected_num_layers) for layer_id in normalized_layers):
        raise ValueError(
            f"probe layer_ids must be between 1 and {expected_num_layers}"
        )
    return [
        (layer_id, level)
        for layer_id in normalized_layers
        for level in normalized_levels
    ]


@dataclass(frozen=True)
class RunConfig:
    backbone: str
    variant: str
    experiment_id: str
    checkpoint: Path
    args_pickle: Path
    package_root: Path
    data_dir: Path
    analysis_source_sha256: str
    dataset: str
    data_seed: int
    sampling_seed: int
    batch_size: int
    num_workers: int
    device: str
    manifest_root: Path
    temp_root: Path
    result_root: Path
    cknna_seeds: tuple[int, ...]
    probe_seeds: tuple[int, ...]
    keep_features: bool
    non_strict_load: bool
    metrics_device: str
    metrics_threads: int | None
    stratify_labels: tuple[str, ...]
    min_stratum_samples: int
    uncertainty_layers: tuple[int, ...]
    uncertainty_replicates: int
    uncertainty_seed: int
    uncertainty_subsample_fraction: float
    probe_epochs: int
    probe_batch_size: int
    probe_eval_batch_size: int
    probe_base_lr: float
    probe_regression_lr: float
    probe_warmup_epochs: int
    probe_patience: int
    probe_weight_decay: float
    probe_min_lr: float
    probe_scheduler: str
    probe_device: str
    probe_data_mode: str
    probe_gpu_memory_fraction: float
    probe_cpu_threads: int
    probe_layers: tuple[int, ...] | None
    probe_labels: tuple[str, ...]
    probe_target_units: tuple[str, ...]
    probe_normalize_regression_targets: bool
    probe_balanced_sensitivity: bool
    probe_levels: tuple[str, ...] = PROBE_LEVELS
    cknna_k: int = 10
    cknna_max_samples: int = 10_000
    alignment_metrics: tuple[str, ...] = ("cka", "cknna")
    expected_num_analysis_layers: int = 9
    analysis_profile: str = "formal"
    permutation_layers: tuple[int, ...] = (9,)
    permutation_replicates: int = 100
    permutation_seed: int = 0
    permutation_max_samples: int = 2_000


@dataclass(frozen=True)
class ResourceConfig:
    analysis_workers: int
    probe_workers: int
    analysis_workers_per_gpu: int
    probe_workers_per_gpu: int
    gpu_ids: tuple[str, ...]
    min_available_memory_bytes: int
    probe_log_every_epochs: int


@dataclass(frozen=True)
class ProbeConditionWork:
    sampling_view: str
    timestep: float
    noise_seed: int
    condition_dir: Path
    cache_root: Path
    shard: Path
    coverage_path: Path
    run_manifest_path: Path
    run_fingerprint: str


@dataclass(frozen=True)
class ProbeEntryResult:
    work: ProbeConditionWork
    layer_id: int
    level: str
    csv_path: Path
    coverage_path: Path


def validate_formal_probe_layer_config(config: RunConfig) -> None:
    """Reject legacy probe selections before any formal extraction is scheduled."""
    if config.probe_layers is not None:
        raise ValueError(
            "formal all-layer analysis does not accept --probe-layers; "
            "leave the option unset"
        )
    if tuple(config.probe_seeds) != (0, 1, 2):
        raise ValueError(
            "formal probe analysis requires exactly probe seeds 0, 1, and 2"
        )


def validate_formal_noise_seeds(noise_seeds: Sequence[int]) -> None:
    """Require the exact registered noise-realization protocol."""
    if tuple(int(seed) for seed in noise_seeds) != FORMAL_NOISE_SEEDS:
        raise ValueError("formal analysis requires exactly noise seeds 0, 1, and 2")


def _host_available_memory_bytes(path: Path) -> int | None:
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except OSError:
        return None
    for line in lines:
        if line.startswith("MemAvailable:"):
            fields = line.split()
            if len(fields) < 2:
                return None
            try:
                value = int(fields[1]) * 1024
            except ValueError:
                return None
            return value if value >= 0 else None
    return None


def _cgroup_memory_headroom_bytes(
    limit_path: Path,
    usage_path: Path,
    *,
    unlimited_threshold: int | None = None,
) -> int | None:
    try:
        raw_limit = limit_path.read_text(encoding="utf-8").strip()
        raw_usage = usage_path.read_text(encoding="utf-8").strip()
    except OSError:
        return None
    if raw_limit == "max":
        return None
    try:
        limit = int(raw_limit)
        usage = int(raw_usage)
    except ValueError:
        return None
    if limit < 0 or usage < 0:
        return None
    if unlimited_threshold is not None and limit >= unlimited_threshold:
        return None
    return max(limit - usage, 0)


def available_memory_bytes(
    path: Path = Path("/proc/meminfo"),
    *,
    cgroup_v2_root: Path = Path("/sys/fs/cgroup"),
    cgroup_v1_root: Path = Path("/sys/fs/cgroup/memory"),
) -> int | None:
    """Return the smallest valid host or container memory headroom."""
    candidates = [
        _host_available_memory_bytes(path),
        _cgroup_memory_headroom_bytes(
            cgroup_v2_root / "memory.max",
            cgroup_v2_root / "memory.current",
        ),
        _cgroup_memory_headroom_bytes(
            cgroup_v1_root / "memory.limit_in_bytes",
            cgroup_v1_root / "memory.usage_in_bytes",
            unlimited_threshold=2 ** 60,
        ),
    ]
    valid = [value for value in candidates if value is not None]
    return min(valid) if valid else None


def gpu_for_index(gpu_ids: Sequence[str], index: int) -> str:
    if not gpu_ids:
        raise ValueError("at least one worker GPU ID is required")
    return str(gpu_ids[int(index) % len(gpu_ids)])


def child_environment(
    gpu_id: str,
    base: Mapping[str, str] | None = None,
) -> dict[str, str]:
    environment = dict(os.environ if base is None else base)
    environment["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
    environment["PYTHONUNBUFFERED"] = "1"
    return environment


@contextmanager
def combined_semaphore(*semaphores):
    """Acquire nested resource gates in order and release them in reverse order."""
    acquired = []
    try:
        for semaphore in semaphores:
            semaphore.acquire()
            acquired.append(semaphore)
        yield
    finally:
        for semaphore in reversed(acquired):
            semaphore.release()


def _wait_for_available_memory(
    minimum_bytes: int,
    *,
    memory_reader: Callable[[], int | None],
    sleep_fn: Callable[[float], None],
) -> None:
    if minimum_bytes <= 0:
        return
    last_log = 0.0
    while True:
        available = memory_reader()
        if available is None or available >= minimum_bytes:
            return
        now = time.monotonic()
        if now - last_log >= 60.0 or last_log == 0.0:
            print(
                "[scheduler] memory throttle: "
                f"available={available / (1024 ** 3):.1f} GiB "
                f"reserve={minimum_bytes / (1024 ** 3):.1f} GiB",
                flush=True,
            )
            last_log = now
        sleep_fn(5.0)


def run_conditions_parallel(
    items: Sequence,
    worker: Callable[[object, str], object],
    *,
    max_workers: int,
    max_workers_per_gpu: int,
    gpu_ids: Sequence[str],
    min_available_memory_bytes: int,
    memory_reader: Callable[[], int | None] = available_memory_bytes,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> list:
    if max_workers <= 0:
        raise ValueError("max_workers must be positive")
    if max_workers_per_gpu <= 0:
        raise ValueError("max_workers_per_gpu must be positive")
    if not gpu_ids:
        raise ValueError("gpu_ids must not be empty")
    gpu_ids = tuple(str(gpu_id) for gpu_id in gpu_ids)
    results = [None] * len(items)
    next_index = 0
    next_gpu_index = 0
    first_error = None
    active_by_gpu = {gpu_id: 0 for gpu_id in gpu_ids}
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        pending = {}

        def next_available_gpu() -> str | None:
            nonlocal next_gpu_index
            for offset in range(len(gpu_ids)):
                candidate_index = (next_gpu_index + offset) % len(gpu_ids)
                candidate = gpu_ids[candidate_index]
                if active_by_gpu[candidate] < max_workers_per_gpu:
                    next_gpu_index = (candidate_index + 1) % len(gpu_ids)
                    return candidate
            return None

        def submit(index: int, gpu_id: str) -> None:
            _wait_for_available_memory(
                min_available_memory_bytes,
                memory_reader=memory_reader,
                sleep_fn=sleep_fn,
            )
            future = executor.submit(
                worker,
                items[index],
                gpu_id,
            )
            active_by_gpu[gpu_id] += 1
            pending[future] = (index, gpu_id)

        def fill_available_slots() -> None:
            nonlocal next_index
            while next_index < len(items) and len(pending) < max_workers:
                gpu_id = next_available_gpu()
                if gpu_id is None:
                    return
                submit(next_index, gpu_id)
                next_index += 1

        fill_available_slots()
        while pending:
            completed, _not_done = wait(tuple(pending), return_when=FIRST_COMPLETED)
            ready = set(completed)
            while ready:
                for future in ready:
                    index, gpu_id = pending.pop(future)
                    active_by_gpu[gpu_id] -= 1
                    try:
                        results[index] = future.result()
                    except Exception as exc:
                        if first_error is None:
                            first_error = exc
                ready = {future for future in pending if future.done()}
            if first_error is None:
                fill_available_slots()
        if first_error is not None:
            raise first_error
    return results


def _tag(value: float) -> str:
    return str(float(value)).replace(".", "p")


def _extractor_module(backbone: str) -> str:
    if backbone not in {"edm", "geoldm"}:
        raise ValueError(f"unsupported backbone: {backbone!r}")
    return f"results_analysis.representation_analysis.extractors.{backbone}_extract"


def _sampling_manifest_path(
    config: RunConfig,
    *,
    split: str,
    phase: str,
    sampling_view: str,
) -> Path:
    if phase in {"alignment", "stratified", "uncertainty", "permutation"}:
        cap_tag = f"n{ALIGNMENT_CAP}"
        phase_tag = "alignment"
    elif phase == "probe":
        caps = PROBE_CAPS[split]
        cap_tag = f"node{caps['node']}_edge{caps['edge']}_graphfull"
        phase_tag = "probe"
    else:
        raise ValueError(f"unsupported phase: {phase!r}")
    filename = (
        f"{phase_tag}_{sampling_view}_seed{config.sampling_seed}_{cap_tag}_h2_"
        f"{SAMPLING_PROTOCOL}.pt"
    )
    return config.manifest_root / config.dataset / split / filename


def build_extractor_command(
    config: RunConfig,
    *,
    split: str,
    timestep: float,
    noise_seed: int,
    phase: str,
    sampling_view: str,
    cache_root: Path,
) -> list[str]:
    command = [
        sys.executable,
        "-m",
        _extractor_module(config.backbone),
        "--checkpoint",
        str(config.checkpoint),
        "--args-pickle",
        str(config.args_pickle),
        "--package-root",
        str(config.package_root),
        "--data-dir",
        str(config.data_dir),
        "--analysis-source-sha256",
        config.analysis_source_sha256,
        "--dataset",
        config.dataset,
        "--variant",
        config.variant,
        "--experiment-id",
        config.experiment_id,
        "--split",
        split,
        "--timesteps",
        str(float(timestep)),
        "--noise-seeds",
        str(int(noise_seed)),
        "--data-seed",
        str(int(config.data_seed)),
        "--batch-size",
        str(int(config.batch_size)),
        "--num-workers",
        str(int(config.num_workers)),
        "--device",
        config.device,
        "--out-dir",
        str(cache_root),
        "--sampling-manifest",
        str(
            _sampling_manifest_path(
                config,
                split=split,
                phase=phase,
                sampling_view=sampling_view,
            )
        ),
        "--sampling-strategy",
        sampling_view,
        "--sampling-seed",
        str(int(config.sampling_seed)),
        "--min-heavy-atoms",
        "2",
    ]
    if phase in {"alignment", "stratified", "uncertainty", "permutation"}:
        for flag in ("--max-node-rows", "--max-edge-rows", "--max-graph-rows"):
            command.extend([flag, str(ALIGNMENT_CAP)])
    elif phase == "probe":
        caps = PROBE_CAPS[split]
        command.extend(["--max-node-rows", str(caps["node"])])
        command.extend(["--max-edge-rows", str(caps["edge"])])
    else:
        raise ValueError(f"unsupported phase: {phase!r}")
    if config.non_strict_load:
        command.append("--non-strict-load")
    return command


def execute_commands(
    commands: Iterable[Sequence[str]],
    *,
    executor: Callable[[Sequence[str]], object] | None = None,
    environment: Mapping[str, str] | None = None,
) -> None:
    if executor is None:
        executor = lambda command: subprocess.run(
            list(command), check=True, env=environment
        )
    for command in commands:
        executor(command)


def directory_size(path: Path) -> int:
    return sum(file.stat().st_size for file in path.rglob("*") if file.is_file())


def safe_remove_condition(condition_dir: Path, temp_root: Path) -> None:
    condition = condition_dir.resolve()
    root = temp_root.resolve()
    if condition == root or root not in condition.parents:
        raise ValueError(f"refusing cleanup outside a scoped temporary root: {condition}")
    sentinel = condition / TEMP_SENTINEL
    if not sentinel.is_file():
        raise ValueError(f"refusing cleanup without sentinel: {sentinel}")
    shutil.rmtree(condition)


def prepare_failed_condition_for_rerun(
    condition_dir: Path,
    shard: Path,
    coverage_path: Path,
    run_manifest_path: Path,
    result_root: Path,
) -> Path:
    """Move a failed condition and all partial outputs into a unique quarantine."""
    root = Path(result_root).resolve()
    quarantine = root / "quarantine" / uuid.uuid4().hex
    quarantine.mkdir(parents=True, exist_ok=False)
    sources = (
        (Path(condition_dir), quarantine / "condition"),
        (Path(shard), quarantine / "shard.csv"),
        (Path(coverage_path), quarantine / "coverage.json"),
        (Path(run_manifest_path), quarantine / "run_manifest.json"),
    )
    for source, target in sources:
        if source.exists():
            shutil.move(str(source), str(target))
    return quarantine


def _read_csv_rows(path: Path) -> list[dict[str, str]]:
    if not path.is_file() or path.stat().st_size == 0:
        raise ValueError(f"result CSV is missing or empty: {path}")
    with path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        raise ValueError(f"result CSV has no data rows: {path}")
    return rows


def validate_result_csv(
    path: Path,
    config: RunConfig,
    *,
    timestep: float,
    noise_seed: int,
    sampling_view: str | None = None,
    coverage_path: Path | None = None,
    phase: str | None = None,
) -> list[dict[str, str]]:
    rows = _read_csv_rows(path)
    for row in rows:
        if row.get("experiment_id") != config.experiment_id:
            raise ValueError(f"result experiment mismatch in {path}")
        if row.get("backbone") != config.backbone or row.get("variant") != config.variant:
            raise ValueError(f"result model identity mismatch in {path}")
        if float(row["timestep"]) != float(timestep) or int(row["noise_seed"]) != int(noise_seed):
            raise ValueError(f"result denoising condition mismatch in {path}")
        if row.get("sampling_manifest_id", "legacy") == "legacy":
            raise ValueError(f"result is missing a bounded sampling manifest ID: {path}")
        if sampling_view is not None and row.get("sampling_strategy") != sampling_view:
            raise ValueError(
                f"result sampling view mismatch in {path}: "
                f"expected {sampling_view!r}, got {row.get('sampling_strategy')!r}"
            )
    resolved_phase = phase
    if resolved_phase in {"alignment", "stratified"}:
        group_fields = [
            "experiment_id",
            "backbone",
            "variant",
            "timestep",
            "noise_seed",
            "sampling_strategy",
            "level",
        ]
        if resolved_phase == "stratified":
            group_fields.append("stratum")
        validate_complete_layer_grid(
            rows,
            expected_num_layers=config.expected_num_analysis_layers,
            group_fields=tuple(group_fields),
            source=f"{resolved_phase} result shard {path}",
        )
    elif resolved_phase == "probe":
        group_fields = (
            "experiment_id",
            "backbone",
            "variant",
            "timestep",
            "noise_seed",
            "sampling_strategy",
            "level",
            "label",
            "probe_seed",
            "sample_view",
        )
        if config.probe_layers is None:
            validate_complete_layer_grid(
                rows,
                expected_num_layers=config.expected_num_analysis_layers,
                group_fields=group_fields,
                source=f"probe result shard {path}",
            )
        else:
            expected_layers = set(config.probe_layers)
            grouped: dict[tuple[str, ...], set[int]] = {}
            for row in rows:
                key = tuple(str(row[field]) for field in group_fields)
                grouped.setdefault(key, set()).add(int(row["layer_id"]))
            for key, actual_layers in grouped.items():
                if actual_layers != expected_layers:
                    raise ValueError(
                        f"probe result shard {path} layer grid mismatch for {key}: "
                        f"expected={sorted(expected_layers)}, actual={sorted(actual_layers)}"
                    )
    elif resolved_phase == "uncertainty":
        actual_layers = {int(row["layer_id"]) for row in rows}
        expected_layers = set(config.uncertainty_layers)
        if actual_layers != expected_layers:
            raise ValueError(
                f"uncertainty result layer mismatch in {path}: "
                f"expected={sorted(expected_layers)}, actual={sorted(actual_layers)}"
            )
    elif resolved_phase == "permutation":
        actual_layers = {int(row["layer_id"]) for row in rows}
        expected_layers = set(config.permutation_layers)
        if actual_layers != expected_layers:
            raise ValueError(
                f"permutation result layer mismatch in {path}: "
                f"expected={sorted(expected_layers)}, actual={sorted(actual_layers)}"
            )
    if coverage_path is not None:
        if phase is None:
            raise ValueError("phase is required when validating exact coverage")
        coverage_manifest = load_coverage(coverage_path)
        coverage_phase = "probe" if phase == "probe" else "alignment"
        validate_coverage(rows, coverage_manifest, coverage_phase)
    return rows


def merge_csv_shards(shard_root: Path, output: Path, *, phase: str | None = None) -> None:
    if phase is None:
        rows = []
        seen = set()
        for shard in sorted(shard_root.rglob("*.csv")):
            for row in _read_csv_rows(shard):
                identity = tuple(sorted(row.items()))
                if identity not in seen:
                    seen.add(identity)
                    rows.append(row)
        rows.sort(key=lambda row: tuple(sorted(row.items())))
        write_csv(rows, output)
        return
    if phase not in {"alignment", "stratified", "uncertainty", "permutation", "probe"}:
        raise ValueError("unsupported merge phase")
    coverage_phase = "probe" if phase == "probe" else "alignment"
    rows = []
    seen_keys = set()
    result_root = Path(shard_root).resolve().parent
    for shard in sorted(shard_root.rglob("*.csv")):
        if phase is not None and phase not in shard.relative_to(shard_root).parts:
            continue
        relative = shard.resolve().relative_to(Path(shard_root).resolve())
        run_manifest_path = result_root / "runs" / relative.with_suffix(".json")
        run_manifest = _validate_resume_manifest(
            run_manifest_path,
            expected_fingerprint=None,
        )
        _validate_recorded_sha256(
            shard,
            run_manifest.get("result_sha256"),
            artifact="result",
            manifest_path=run_manifest_path,
        )
        expected_coverage_path = result_root / "coverage" / relative.with_suffix(
            ".json"
        )
        coverage_path = Path(run_manifest.get("coverage_path", ""))
        if coverage_path.resolve() != expected_coverage_path.resolve():
            raise ValueError(
                f"coverage path mismatch in run manifest: {run_manifest_path}"
            )
        if not coverage_path.is_file():
            raise ValueError(f"run manifest coverage file is missing: {run_manifest_path}")
        _validate_recorded_sha256(
            coverage_path,
            run_manifest.get("coverage_sha256"),
            artifact="coverage",
            manifest_path=run_manifest_path,
        )
        shard_rows = _read_csv_rows(shard)
        coverage_manifest = load_coverage(coverage_path)
        validate_coverage(shard_rows, coverage_manifest, coverage_phase)
        for row in shard_rows:
            identity = coverage_key(row, coverage_phase)
            if identity in seen_keys:
                raise ValueError(f"duplicate merged coverage key for {phase}: {identity}")
            seen_keys.add(identity)
            rows.append(row)
    if not rows:
        raise ValueError(f"no verified {phase} result shards found under {shard_root}")
    rows.sort(key=lambda row: tuple(row.get(key, "") for key in (
        "experiment_id", "backbone", "variant", "timestep", "noise_seed",
        "sampling_strategy", "layer_id", "level", "label", "probe_seed",
    )))
    write_csv(rows, output)


def merge_probe_entry_outputs(
    entry_outputs: Sequence[ProbeEntryResult],
    *,
    config: RunConfig,
    output_csv: Path,
    output_coverage: Path,
) -> list[dict[str, object]]:
    """Merge entries only after binding their contents to scheduled identity."""
    if not entry_outputs:
        raise ValueError("probe entry outputs must not be empty")
    rows: list[dict[str, object]] = []
    expected_rows: list[dict[str, object]] = []
    seen_keys: set[tuple[str, ...]] = set()
    condition_sampling_manifest_ids: set[str] = set()
    for result in entry_outputs:
        scheduled_identity = {
            "experiment_id": config.experiment_id,
            "backbone": config.backbone,
            "variant": config.variant,
            "timestep": float(result.work.timestep),
            "noise_seed": int(result.work.noise_seed),
            "sampling_strategy": result.work.sampling_view,
            "layer_id": int(result.layer_id),
            "level": str(result.level),
        }
        entry_rows = _read_csv_rows(Path(result.csv_path))
        entry_manifest = load_coverage(Path(result.coverage_path))
        validate_coverage(entry_rows, entry_manifest, "probe")
        entry_sampling_manifest_ids: set[str] = set()
        for source_name, identity_rows in (
            ("CSV", entry_rows),
            ("coverage", entry_manifest["rows"]),
        ):
            for row in identity_rows:
                for field, scheduled in scheduled_identity.items():
                    actual = row.get(field)
                    try:
                        if field == "timestep":
                            matches = float(actual) == float(scheduled)
                        elif field in {"noise_seed", "layer_id", "probe_seed"}:
                            matches = int(actual) == int(scheduled)
                        else:
                            matches = str(actual) == str(scheduled)
                    except (TypeError, ValueError):
                        matches = False
                    if not matches:
                        raise ValueError(
                            "scheduled probe entry identity mismatch: "
                            f"source={source_name}, field={field}, "
                            f"scheduled={scheduled!r}, actual={actual!r}, "
                            f"path={result.csv_path}"
                        )
                try:
                    probe_seed = int(row.get("probe_seed"))
                except (TypeError, ValueError) as exc:
                    raise ValueError(
                        "scheduled probe entry identity mismatch: invalid probe_seed "
                        f"in {source_name} for {result.csv_path}"
                    ) from exc
                if probe_seed not in set(config.probe_seeds):
                    raise ValueError(
                        "scheduled probe entry identity mismatch: "
                        f"probe_seed={probe_seed} is outside {list(config.probe_seeds)}"
                    )
                sampling_manifest_id = str(
                    row.get("sampling_manifest_id", "")
                ).strip()
                if not sampling_manifest_id:
                    raise ValueError(
                        "scheduled probe entry identity mismatch: "
                        f"blank sampling_manifest_id in {source_name} for "
                        f"{result.csv_path}"
                    )
                entry_sampling_manifest_ids.add(sampling_manifest_id)
        if len(entry_sampling_manifest_ids) != 1:
            raise ValueError(
                "probe entry contains mixed sampling_manifest_id values: "
                f"{sorted(entry_sampling_manifest_ids)}"
            )
        condition_sampling_manifest_ids.update(entry_sampling_manifest_ids)
        for row in entry_rows:
            key = coverage_key(row, "probe")
            if key in seen_keys:
                raise ValueError(f"duplicate probe entry coverage key: {key}")
            seen_keys.add(key)
            rows.append(dict(row))
        expected_rows.extend(dict(row) for row in entry_manifest["rows"])
    if len(condition_sampling_manifest_ids) != 1:
        raise ValueError(
            "probe condition contains mixed sampling_manifest_id values: "
            f"{sorted(condition_sampling_manifest_ids)}"
        )

    merged_manifest = write_expected_coverage(
        expected_rows,
        "probe",
        Path(output_coverage),
    )
    for row in rows:
        row["coverage_manifest_id"] = merged_manifest["manifest_id"]
    rows.sort(
        key=lambda row: tuple(
            str(row.get(field, ""))
            for field in (
                "experiment_id",
                "timestep",
                "noise_seed",
                "layer_id",
                "level",
                "label",
                "probe_seed",
                "sample_view",
            )
        )
    )
    validate_coverage(rows, merged_manifest, "probe")
    write_csv(rows, Path(output_csv))
    return rows


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(8 * 1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def _file_state(path: Path) -> tuple[int, int, int, int]:
    stat = path.stat()
    return (
        int(stat.st_size),
        int(stat.st_mtime_ns),
        int(stat.st_ctime_ns),
        int(stat.st_ino),
    )


@lru_cache(maxsize=16)
def _sha256_immutable_input_at_state(
    resolved_path: str,
    size: int,
    mtime_ns: int,
    ctime_ns: int,
    inode: int,
) -> str:
    del size, mtime_ns, ctime_ns, inode
    return _sha256_file(Path(resolved_path))


def _input_sha256(path: Path) -> str:
    """Cache large immutable inputs by path plus filesystem state, never path alone."""
    resolved = Path(path).resolve()
    for _attempt in range(2):
        before = _file_state(resolved)
        digest = _sha256_immutable_input_at_state(str(resolved), *before)
        if _file_state(resolved) == before:
            return digest
    raise ValueError(f"input file changed while hashing: {resolved}")


def _validate_recorded_sha256(
    path: Path,
    expected: object,
    *,
    artifact: str,
    manifest_path: Path,
) -> None:
    if (
        not isinstance(expected, str)
        or len(expected) != 64
        or expected != expected.lower()
        or any(character not in "0123456789abcdef" for character in expected)
    ):
        raise ValueError(
            f"run manifest has invalid {artifact} SHA256: {manifest_path}"
        )
    if _sha256_file(path) != expected:
        raise ValueError(
            f"{artifact} SHA256 mismatch in run manifest: {manifest_path}"
        )


def _write_json_atomic(payload: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    temporary.replace(path)


def _run_fingerprint(
    config: RunConfig,
    *,
    phase: str,
    sampling_view: str,
    timestep: float,
    noise_seed: int,
) -> str:
    payload = {
        "protocol": RUN_MANIFEST_PROTOCOL,
        "phase": phase,
        "sampling_view": sampling_view,
        "timestep": float(timestep),
        "noise_seed": int(noise_seed),
        "backbone": config.backbone,
        "variant": config.variant,
        "experiment_id": config.experiment_id,
        "checkpoint": str(config.checkpoint),
        "checkpoint_sha256": _input_sha256(config.checkpoint),
        "args_pickle": str(config.args_pickle),
        "args_pickle_sha256": _input_sha256(config.args_pickle),
        "package_root": str(config.package_root),
        "data_dir": str(config.data_dir),
        "analysis_source_sha256": config.analysis_source_sha256,
        "dataset": config.dataset,
        "data_seed": int(config.data_seed),
        "sampling_seed": int(config.sampling_seed),
        "batch_size": int(config.batch_size),
        "num_workers": int(config.num_workers),
        "device": config.device,
        "keep_features": bool(config.keep_features),
        "non_strict_load": bool(config.non_strict_load),
        "expected_num_analysis_layers": int(config.expected_num_analysis_layers),
        "analysis_profile": config.analysis_profile,
    }
    metric_payload = {
        "alignment_metrics": list(config.alignment_metrics),
        "cknna_seeds": list(config.cknna_seeds),
        "cknna_k": int(config.cknna_k),
        "cknna_max_samples": int(config.cknna_max_samples),
        "metrics_device": config.metrics_device,
        "metrics_threads": config.metrics_threads,
    }
    if phase in {"alignment", "stratified", "uncertainty", "permutation"}:
        payload.update(metric_payload)
    if phase == "stratified":
        payload.update(
            {
                "stratify_labels": list(config.stratify_labels),
                "min_stratum_samples": int(config.min_stratum_samples),
            }
        )
    elif phase == "uncertainty":
        payload.update(
            {
                "uncertainty_layers": list(config.uncertainty_layers),
                "resampling_protocol": "molecule_cluster_delete_d_jackknife_v1",
                "uncertainty_replicates": int(config.uncertainty_replicates),
                "uncertainty_seed": int(config.uncertainty_seed),
                "uncertainty_subsample_fraction": float(
                    config.uncertainty_subsample_fraction
                ),
            }
        )
    elif phase == "permutation":
        payload.update(
            {
                "permutation_protocol": "molecule_cluster_size_matched_permutation_v1",
                "permutation_layers": list(config.permutation_layers),
                "permutation_replicates": int(config.permutation_replicates),
                "permutation_seed": int(config.permutation_seed),
                "permutation_max_samples": int(config.permutation_max_samples),
            }
        )
    elif phase == "probe":
        payload.update(
            {
                "probe_seeds": list(config.probe_seeds),
                "probe_epochs": int(config.probe_epochs),
                "probe_batch_size": int(config.probe_batch_size),
                "probe_eval_batch_size": int(config.probe_eval_batch_size),
                "probe_base_lr": float(config.probe_base_lr),
                "probe_regression_lr": float(config.probe_regression_lr),
                "probe_warmup_epochs": int(config.probe_warmup_epochs),
                "probe_patience": int(config.probe_patience),
                "probe_weight_decay": float(config.probe_weight_decay),
                "probe_min_lr": float(config.probe_min_lr),
                "probe_scheduler": config.probe_scheduler,
                "probe_device": config.probe_device,
                "probe_data_mode": config.probe_data_mode,
                "probe_gpu_memory_fraction": float(config.probe_gpu_memory_fraction),
                "probe_cpu_threads": int(config.probe_cpu_threads),
                "probe_layers": (
                    None
                    if config.probe_layers is None
                    else list(config.probe_layers)
                ),
                "probe_labels": list(config.probe_labels),
                "probe_levels": list(config.probe_levels),
                "probe_target_units": list(config.probe_target_units),
                "probe_normalize_regression_targets": bool(
                    config.probe_normalize_regression_targets
                ),
                "probe_balanced_sensitivity": bool(
                    config.probe_balanced_sensitivity
                ),
            }
        )
    elif phase not in {"alignment", "stratified", "uncertainty", "permutation"}:
        raise ValueError(f"unsupported fingerprint phase: {phase!r}")
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _validate_resume_manifest(path: Path, expected_fingerprint: str | None) -> dict:
    if not path.is_file():
        raise ValueError(f"result shard exists without resume manifest: {path}")
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError) as exc:
        raise ValueError(f"invalid resume manifest: {path}") from exc
    if payload.get("protocol") != RUN_MANIFEST_PROTOCOL:
        raise ValueError(f"resume manifest is not formal: {path}")
    if expected_fingerprint is not None and payload.get("run_fingerprint") != expected_fingerprint:
        raise ValueError(f"resume fingerprint mismatch: {path}")
    if payload.get("status") not in {
        "result_verified",
        "complete_cache_deleted",
        "complete_cache_retained",
    }:
        raise ValueError(
            f"result shard has non-resumable manifest status {payload.get('status')!r}: {path}"
        )
    return payload


def _condition_paths(
    config: RunConfig,
    *,
    phase: str,
    sampling_view: str,
    timestep: float,
    noise_seed: int,
) -> tuple[Path, Path, Path, Path]:
    condition_name = f"t{_tag(timestep)}_seed{int(noise_seed)}"
    relative = (
        Path(config.backbone)
        / config.variant
        / config.experiment_id
        / phase
        / sampling_view
        / f"sampling_seed{config.sampling_seed}"
        / condition_name
    )
    condition_dir = config.temp_root / relative
    shard = config.result_root / "shards" / relative.with_suffix(".csv")
    coverage_path = config.result_root / "coverage" / relative.with_suffix(".json")
    run_manifest = config.result_root / "runs" / relative.with_suffix(".json")
    return condition_dir, shard, coverage_path, run_manifest


def build_probe_entry_command(
    config: RunConfig,
    work: ProbeConditionWork,
    *,
    layer_id: int,
    level: str,
    probe_log_every_epochs: int,
) -> tuple[list[str], Path, Path]:
    """Build one subprocess command that owns one CUDA-resident probe entry."""
    if int(layer_id) <= 0:
        raise ValueError("probe entry layer_id must be positive")
    if level not in PROBE_LEVELS:
        raise ValueError(f"unsupported probe entry level: {level!r}")
    entry_root = work.condition_dir / "probe_entries"
    entry_name = f"layer{int(layer_id):03d}_{level}"
    output_csv = entry_root / f"{entry_name}.csv"
    output_coverage = entry_root / f"{entry_name}.coverage.json"
    command = [
        sys.executable,
        "-m",
        "results_analysis.representation_analysis.runners.run_probes",
        "--input",
        str(work.cache_root),
        "--artifact-kind",
        "formal",
        "--probe-seeds",
        *[str(seed) for seed in config.probe_seeds],
        "--layers",
        str(int(layer_id)),
        "--levels",
        level,
        "--epochs",
        str(config.probe_epochs),
        "--batch-size",
        str(config.probe_batch_size),
        "--eval-batch-size",
        str(config.probe_eval_batch_size),
        "--base-lr",
        str(config.probe_base_lr),
        "--regression-lr",
        str(config.probe_regression_lr),
        "--warmup-epochs",
        str(config.probe_warmup_epochs),
        "--patience",
        str(config.probe_patience),
        "--weight-decay",
        str(config.probe_weight_decay),
        "--min-lr",
        str(config.probe_min_lr),
        "--scheduler",
        config.probe_scheduler,
        "--device",
        config.probe_device,
        "--data-mode",
        config.probe_data_mode,
        "--gpu-memory-fraction",
        str(config.probe_gpu_memory_fraction),
        "--cpu-threads",
        str(config.probe_cpu_threads),
        "--out",
        str(output_csv),
        "--coverage-out",
        str(output_coverage),
    ]
    if config.probe_labels:
        command.extend(["--labels", *config.probe_labels])
    if config.probe_target_units:
        command.extend(["--target-units", *config.probe_target_units])
    command.append(
        "--normalize-regression-targets"
        if config.probe_normalize_regression_targets
        else "--no-normalize-regression-targets"
    )
    if config.probe_balanced_sensitivity:
        command.append("--balanced-sensitivity")
    command.extend(
        [
            "--progress-dir",
            str(work.condition_dir / "probe_progress" / entry_name),
            "--log-every-epochs",
            str(int(probe_log_every_epochs)),
        ]
    )
    return command, output_csv, output_coverage


def run_probe_entry_pool(
    config: RunConfig,
    works: Sequence[ProbeConditionWork],
    resources: ResourceConfig,
) -> list[ProbeEntryResult]:
    """Run every pending condition entry through one global bounded pool."""
    jobs = [
        (work, layer_id, level)
        for work in works
        for layer_id, level in probe_entry_schedule(
            expected_num_layers=config.expected_num_analysis_layers,
            layer_ids=config.probe_layers,
            levels=config.probe_levels,
        )
    ]

    def run_entry(job, gpu_id):
        work, layer_id, level = job
        command, csv_path, coverage_path = build_probe_entry_command(
            config,
            work,
            layer_id=layer_id,
            level=level,
            probe_log_every_epochs=resources.probe_log_every_epochs,
        )
        print(
            f"[probe-entry:start] timestep={work.timestep} "
            f"noise_seed={work.noise_seed} layer={layer_id} level={level} "
            f"gpu={gpu_id}",
            flush=True,
        )
        execute_commands([command], environment=child_environment(gpu_id))
        print(
            f"[probe-entry:done] timestep={work.timestep} "
            f"noise_seed={work.noise_seed} layer={layer_id} level={level} "
            f"gpu={gpu_id}",
            flush=True,
        )
        return ProbeEntryResult(
            work=work,
            layer_id=int(layer_id),
            level=str(level),
            csv_path=csv_path,
            coverage_path=coverage_path,
        )

    return run_conditions_parallel(
        jobs,
        run_entry,
        max_workers=resources.probe_workers,
        max_workers_per_gpu=resources.probe_workers_per_gpu,
        gpu_ids=resources.gpu_ids,
        min_available_memory_bytes=resources.min_available_memory_bytes,
    )


def _update_probe_condition_status(
    work: ProbeConditionWork,
    status: str,
    **updates,
) -> dict:
    try:
        manifest = json.loads(work.run_manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(
            f"invalid probe condition run manifest: {work.run_manifest_path}"
        ) from exc
    if manifest.get("protocol") != RUN_MANIFEST_PROTOCOL:
        raise ValueError(
            f"probe condition manifest protocol mismatch: {work.run_manifest_path}"
        )
    if manifest.get("run_fingerprint") != work.run_fingerprint:
        raise ValueError(
            f"probe condition resume fingerprint mismatch: {work.run_manifest_path}"
        )
    manifest.update({"status": status, **updates})
    _write_json_atomic(manifest, work.run_manifest_path)
    return manifest


def finalize_probe_condition(
    config: RunConfig,
    work: ProbeConditionWork,
    entry_results: Sequence[ProbeEntryResult],
) -> None:
    """Create and verify one formal condition shard from its entry results."""
    expected_entries = set(
        probe_entry_schedule(
            expected_num_layers=config.expected_num_analysis_layers,
            layer_ids=config.probe_layers,
            levels=config.probe_levels,
        )
    )
    actual_entries: set[tuple[int, str]] = set()
    for result in entry_results:
        if result.work != work:
            raise ValueError("probe entry result belongs to a different condition")
        key = (int(result.layer_id), str(result.level))
        if key in actual_entries:
            raise ValueError(f"duplicate probe entry result: {key}")
        actual_entries.add(key)
    if actual_entries != expected_entries:
        missing = sorted(expected_entries.difference(actual_entries))
        extra = sorted(actual_entries.difference(expected_entries))
        raise ValueError(
            "probe condition entry coverage mismatch: "
            f"missing={missing[:3]}, extra={extra[:3]}"
        )

    finalize_root = work.condition_dir / "probe_finalize"
    finalize_root.mkdir(parents=True, exist_ok=True)
    staged_shard = finalize_root / "condition.csv"
    staged_coverage = finalize_root / "condition.coverage.json"
    rows = merge_probe_entry_outputs(
        entry_results,
        config=config,
        output_csv=staged_shard,
        output_coverage=staged_coverage,
    )
    validate_result_csv(
        staged_shard,
        config,
        timestep=work.timestep,
        noise_seed=work.noise_seed,
        sampling_view=work.sampling_view,
        coverage_path=staged_coverage,
        phase="probe",
    )
    coverage_manifest = load_coverage(staged_coverage)
    work.shard.parent.mkdir(parents=True, exist_ok=True)
    work.coverage_path.parent.mkdir(parents=True, exist_ok=True)
    staged_coverage.replace(work.coverage_path)
    staged_shard.replace(work.shard)
    _update_probe_condition_status(
        work,
        "result_verified",
        result_rows=len(rows),
        result_sha256=_sha256_file(work.shard),
        coverage_path=str(work.coverage_path.resolve()),
        coverage_sha256=_sha256_file(work.coverage_path),
        coverage_manifest_id=coverage_manifest["manifest_id"],
    )

    if not config.keep_features:
        safe_remove_condition(work.condition_dir, config.temp_root)
        final_status = "complete_cache_deleted"
        cache_deleted = True
    else:
        final_status = "complete_cache_retained"
        cache_deleted = False
    _update_probe_condition_status(
        work,
        final_status,
        cache_deleted=cache_deleted,
    )
    print(
        f"[condition:done] phase=probe view={work.sampling_view} "
        f"timestep={work.timestep} noise_seed={work.noise_seed}",
        flush=True,
    )


def run_probe_phase(
    config: RunConfig,
    resources: ResourceConfig,
    *,
    timesteps: Sequence[float],
    noise_seeds: Sequence[int],
) -> None:
    """Extract all conditions, then run one global entry-level probe pool."""
    conditions = [
        (float(timestep), int(noise_seed))
        for timestep in timesteps
        for noise_seed in noise_seeds
    ]

    def extract_condition(condition, gpu_id):
        timestep, noise_seed = condition
        return _run_condition(
            config,
            phase="probe",
            sampling_view="row_uniform",
            timestep=timestep,
            noise_seed=noise_seed,
            command_env=child_environment(gpu_id),
            probe_log_every_epochs=resources.probe_log_every_epochs,
            stop_after_extraction=True,
        )

    extracted = run_conditions_parallel(
        conditions,
        extract_condition,
        max_workers=resources.analysis_workers,
        max_workers_per_gpu=resources.analysis_workers_per_gpu,
        gpu_ids=resources.gpu_ids,
        min_available_memory_bytes=resources.min_available_memory_bytes,
    )
    works = [work for work in extracted if work is not None]
    if not works:
        return
    for work in works:
        _update_probe_condition_status(work, "probing")
    try:
        entry_results = run_probe_entry_pool(config, works, resources)
    except Exception as exc:
        for work in works:
            _update_probe_condition_status(
                work,
                "failed_cache_retained",
                failed_stage="result",
                error_type=type(exc).__name__,
                error=str(exc),
            )
        raise

    results_by_work = {work: [] for work in works}
    for result in entry_results:
        if result.work not in results_by_work:
            raise ValueError("probe entry pool returned an unknown condition")
        results_by_work[result.work].append(result)
    for work in works:
        try:
            finalize_probe_condition(config, work, results_by_work[work])
        except Exception as exc:
            _update_probe_condition_status(
                work,
                "failed_cache_retained",
                failed_stage="result",
                error_type=type(exc).__name__,
                error=str(exc),
            )
            raise


def _run_condition(
    config: RunConfig,
    *,
    phase: str,
    sampling_view: str,
    timestep: float,
    noise_seed: int,
    command_env: Mapping[str, str] | None = None,
    extraction_gate=None,
    probe_log_every_epochs: int = 10,
    stop_after_extraction: bool = False,
) -> ProbeConditionWork | None:
    if stop_after_extraction and phase != "probe":
        raise ValueError("stop_after_extraction is only valid for probe conditions")
    started_at = time.perf_counter()
    assigned_gpu = (
        command_env.get("CUDA_VISIBLE_DEVICES", "inherited")
        if command_env is not None
        else "inherited"
    )
    print(
        f"[condition:start] phase={phase} view={sampling_view} "
        f"timestep={float(timestep)} noise_seed={int(noise_seed)} gpu={assigned_gpu}",
        flush=True,
    )
    condition_dir, shard, coverage_path, run_manifest_path = _condition_paths(
        config,
        phase=phase,
        sampling_view=sampling_view,
        timestep=timestep,
        noise_seed=noise_seed,
    )
    run_fingerprint = _run_fingerprint(
        config,
        phase=phase,
        sampling_view=sampling_view,
        timestep=timestep,
        noise_seed=noise_seed,
    )
    resume_from_cache = False
    existing = None
    if run_manifest_path.exists():
        try:
            existing = json.loads(run_manifest_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise ValueError(f"invalid existing run manifest: {run_manifest_path}") from exc
        if existing.get("protocol") != RUN_MANIFEST_PROTOCOL:
            raise ValueError(
                f"run manifest is not the current formal protocol: {run_manifest_path}"
            )
        if existing.get("run_fingerprint") != run_fingerprint:
            raise ValueError(f"resume fingerprint mismatch: {run_manifest_path}")
        status = existing.get("status")
        if status in {
            "result_verified",
            "complete_cache_deleted",
            "complete_cache_retained",
        }:
            if not shard.exists():
                raise ValueError(
                    f"run manifest exists without result shard: {run_manifest_path}"
                )
        elif (
            status in {"extracted_and_validated", "probing"}
            or (
                status == "failed_cache_retained"
                and existing.get("failed_stage") == "result"
            )
        ) and (condition_dir / TEMP_SENTINEL).is_file() and (condition_dir / "cache").is_dir():
            resume_from_cache = True
        else:
            prepare_failed_condition_for_rerun(
                condition_dir,
                shard,
                coverage_path,
                run_manifest_path,
                config.result_root,
            )
    elif condition_dir.exists() or shard.exists() or coverage_path.exists():
        raise ValueError("orphaned condition artifacts exist without a run manifest")
    if shard.exists() and not resume_from_cache:
        resumed_manifest = _validate_resume_manifest(
            run_manifest_path, run_fingerprint
        )
        _validate_recorded_sha256(
            shard,
            resumed_manifest.get("result_sha256"),
            artifact="result",
            manifest_path=run_manifest_path,
        )
        recorded_coverage_path = Path(resumed_manifest.get("coverage_path", ""))
        if recorded_coverage_path.resolve() != coverage_path.resolve():
            raise ValueError(
                f"coverage path mismatch in run manifest: {run_manifest_path}"
            )
        if not coverage_path.is_file():
            raise ValueError(
                f"run manifest coverage file is missing: {run_manifest_path}"
            )
        _validate_recorded_sha256(
            coverage_path,
            resumed_manifest.get("coverage_sha256"),
            artifact="coverage",
            manifest_path=run_manifest_path,
        )
        validate_result_csv(
            shard,
            config,
            timestep=timestep,
            noise_seed=noise_seed,
            sampling_view=sampling_view,
            coverage_path=coverage_path,
            phase=phase,
        )
        if condition_dir.exists() and not config.keep_features:
            safe_remove_condition(condition_dir, config.temp_root)
        print(
            f"[condition:resume] phase={phase} view={sampling_view} "
            f"timestep={float(timestep)} noise_seed={int(noise_seed)} status=complete",
            flush=True,
        )
        return

    cache_root = condition_dir / "cache"
    if resume_from_cache:
        run_manifest = dict(existing)
        print(
            f"[condition:resume] phase={phase} view={sampling_view} "
            f"timestep={float(timestep)} noise_seed={int(noise_seed)} "
            f"status={run_manifest.get('status')}",
            flush=True,
        )
    else:
        condition_dir.mkdir(parents=True, exist_ok=True)
        (condition_dir / TEMP_SENTINEL).write_text(
            RUN_MANIFEST_PROTOCOL + "\n", encoding="utf-8"
        )
        run_manifest = {
            "protocol": RUN_MANIFEST_PROTOCOL,
            "status": "extracting",
            "phase": phase,
            "sampling_view": sampling_view,
            "timestep": float(timestep),
            "noise_seed": int(noise_seed),
            "run_fingerprint": run_fingerprint,
            "coverage_path": str(coverage_path.resolve()),
            "config": {key: str(value) if isinstance(value, Path) else value for key, value in asdict(config).items()},
            "checkpoint_sha256": _input_sha256(config.checkpoint),
            "args_pickle_sha256": _input_sha256(config.args_pickle),
            "analysis_source_sha256": config.analysis_source_sha256,
        }
        _write_json_atomic(run_manifest, run_manifest_path)

    if phase in {"alignment", "stratified", "uncertainty", "permutation"}:
        extraction_commands = [
            build_extractor_command(
                config,
                split="test",
                timestep=timestep,
                noise_seed=noise_seed,
                phase=phase,
                sampling_view=sampling_view,
                cache_root=cache_root,
            )
        ]
        alignment_levels = ["node", "edge", "graph"] if sampling_view == "row_uniform" else ["node", "edge"]
        result_command = [
            sys.executable,
            "-m",
            "results_analysis.representation_analysis.runners.run_alignment_metrics",
            "--input",
            str(cache_root),
            "--artifact-kind",
            "formal",
            "--split",
            "test",
            "--levels",
            *alignment_levels,
            "--metrics",
            *(
                ["cknna"]
                if phase == "permutation"
                else list(config.alignment_metrics)
            ),
            "--expected-num-analysis-layers",
            str(config.expected_num_analysis_layers),
            "--scope",
            {
                "alignment": "aggregate",
                "stratified": "stratified",
                "uncertainty": "uncertainty",
                "permutation": "permutation",
            }[phase],
            "--metrics-device",
            config.metrics_device,
            "--stratify-labels",
            *config.stratify_labels,
            "--min-stratum-samples",
            str(config.min_stratum_samples),
            "--cknna-k",
            str(config.cknna_k),
            "--cknna-max-samples",
            str(
                config.permutation_max_samples
                if phase == "permutation"
                else config.cknna_max_samples
            ),
            "--cknna-seeds",
            *[str(seed) for seed in config.cknna_seeds],
            "--out",
            str(shard),
            "--coverage-out",
            str(coverage_path),
        ]
        if config.metrics_threads is not None:
            result_command.extend(["--metrics-threads", str(config.metrics_threads)])
        if phase == "uncertainty":
            result_command.extend(
                [
                    "--layers",
                    *[str(layer) for layer in config.uncertainty_layers],
                    "--resampling-replicates",
                    str(config.uncertainty_replicates),
                    "--resampling-seed",
                    str(config.uncertainty_seed),
                    "--subsample-fraction",
                    str(config.uncertainty_subsample_fraction),
                ]
            )
        elif phase == "permutation":
            result_command.extend(
                [
                    "--layers",
                    *[str(layer) for layer in config.permutation_layers],
                    "--resampling-replicates",
                    str(config.permutation_replicates),
                    "--resampling-seed",
                    str(config.permutation_seed),
                ]
            )
    elif phase == "probe":
        extraction_commands = [
            build_extractor_command(
                config,
                split=split,
                timestep=timestep,
                noise_seed=noise_seed,
                phase=phase,
                sampling_view=sampling_view,
                cache_root=cache_root,
            )
            for split in ("train", "valid", "test")
        ]
        result_command = [
            sys.executable,
            "-m",
            "results_analysis.representation_analysis.runners.run_probes",
            "--input",
            str(cache_root),
            "--artifact-kind",
            "formal",
            "--probe-seeds",
            *[str(seed) for seed in config.probe_seeds],
            "--epochs",
            str(config.probe_epochs),
            "--batch-size",
            str(config.probe_batch_size),
            "--eval-batch-size",
            str(config.probe_eval_batch_size),
            "--base-lr",
            str(config.probe_base_lr),
            "--regression-lr",
            str(config.probe_regression_lr),
            "--warmup-epochs",
            str(config.probe_warmup_epochs),
            "--patience",
            str(config.probe_patience),
            "--weight-decay",
            str(config.probe_weight_decay),
            "--min-lr",
            str(config.probe_min_lr),
            "--scheduler",
            config.probe_scheduler,
            "--device",
            config.probe_device,
            "--data-mode",
            config.probe_data_mode,
            "--gpu-memory-fraction",
            str(config.probe_gpu_memory_fraction),
            "--cpu-threads",
            str(config.probe_cpu_threads),
            "--out",
            str(shard),
            "--coverage-out",
            str(coverage_path),
        ]
        if config.probe_layers is None:
            result_command.extend(
                [
                    "--expected-num-analysis-layers",
                    str(config.expected_num_analysis_layers),
                ]
            )
        if config.probe_layers is not None:
            result_command.extend(
                ["--layers", *[str(layer) for layer in config.probe_layers]]
            )
        if config.probe_labels:
            result_command.extend(["--labels", *config.probe_labels])
        result_command.extend(["--levels", *config.probe_levels])
        if config.probe_target_units:
            result_command.extend(["--target-units", *config.probe_target_units])
        result_command.append(
            "--normalize-regression-targets"
            if config.probe_normalize_regression_targets
            else "--no-normalize-regression-targets"
        )
        if config.probe_balanced_sensitivity:
            result_command.append("--balanced-sensitivity")
        result_command.extend(
            [
                "--progress-dir",
                str(condition_dir / "probe_progress"),
                "--log-every-epochs",
                str(int(probe_log_every_epochs)),
            ]
        )
    else:
        raise ValueError(f"unsupported phase: {phase!r}")

    active_stage = "result" if resume_from_cache else "extraction"
    try:
        if not resume_from_cache:
            with (extraction_gate if extraction_gate is not None else nullcontext()):
                execute_commands(extraction_commands, environment=command_env)
            run_manifest.update(
                {
                    "status": "extracted_and_validated",
                    "temporary_bytes": directory_size(condition_dir),
                }
            )
            _write_json_atomic(run_manifest, run_manifest_path)
        if stop_after_extraction:
            run_manifest["status"] = "extracted_and_validated"
            run_manifest.pop("failed_stage", None)
            run_manifest.pop("error_type", None)
            run_manifest.pop("error", None)
            _write_json_atomic(run_manifest, run_manifest_path)
            print(
                f"[condition:ready] phase=probe view={sampling_view} "
                f"timestep={float(timestep)} noise_seed={int(noise_seed)} "
                f"gpu={assigned_gpu}",
                flush=True,
            )
            return ProbeConditionWork(
                sampling_view=sampling_view,
                timestep=float(timestep),
                noise_seed=int(noise_seed),
                condition_dir=condition_dir,
                cache_root=cache_root,
                shard=shard,
                coverage_path=coverage_path,
                run_manifest_path=run_manifest_path,
                run_fingerprint=run_fingerprint,
            )
        active_stage = "result"
        if phase == "probe":
            run_manifest["status"] = "probing"
            _write_json_atomic(run_manifest, run_manifest_path)
        execute_commands([result_command], environment=command_env)
        rows = validate_result_csv(
            shard,
            config,
            timestep=timestep,
            noise_seed=noise_seed,
            sampling_view=sampling_view,
            coverage_path=coverage_path,
            phase=phase,
        )
        run_manifest.update(
            {
                "status": "result_verified",
                "result_rows": len(rows),
                "result_sha256": _sha256_file(shard),
                "coverage_path": str(coverage_path.resolve()),
                "coverage_sha256": _sha256_file(coverage_path),
                "coverage_manifest_id": load_coverage(coverage_path)["manifest_id"],
            }
        )
        _write_json_atomic(run_manifest, run_manifest_path)
    except Exception as exc:
        run_manifest.update(
            {
                "status": "failed_cache_retained",
                "failed_stage": active_stage,
                "error_type": type(exc).__name__,
                "error": str(exc),
            }
        )
        _write_json_atomic(run_manifest, run_manifest_path)
        raise

    if not config.keep_features:
        safe_remove_condition(condition_dir, config.temp_root)
        run_manifest["status"] = "complete_cache_deleted"
        run_manifest["cache_deleted"] = True
    else:
        run_manifest["status"] = "complete_cache_retained"
        run_manifest["cache_deleted"] = False
    _write_json_atomic(run_manifest, run_manifest_path)
    print(
        f"[condition:done] phase={phase} view={sampling_view} "
        f"timestep={float(timestep)} noise_seed={int(noise_seed)} gpu={assigned_gpu} "
        f"elapsed={time.perf_counter() - started_at:.1f}s",
        flush=True,
    )


def _parse_args(argv: list[str] | None = None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backbone", required=True, choices=["edm", "geoldm"])
    parser.add_argument("--variant", required=True)
    parser.add_argument("--experiment-id", required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--args-pickle", type=Path, required=True)
    parser.add_argument("--package-root", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--dataset", default="qm9_repa")
    parser.add_argument("--timesteps", type=float, nargs="+", default=[0.1, 0.5, 0.9])
    parser.add_argument("--noise-seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--data-seed", type=int, default=0)
    parser.add_argument("--sampling-seed", type=int, default=0)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--analysis-workers", type=int, default=4)
    parser.add_argument("--probe-workers", type=int, default=8)
    parser.add_argument("--analysis-workers-per-gpu", type=int, default=2)
    parser.add_argument("--probe-workers-per-gpu", type=int, default=4)
    parser.add_argument("--worker-gpu-ids", nargs="+", default=["0", "1"])
    parser.add_argument("--min-available-memory-gb", type=float, default=128.0)
    parser.add_argument("--probe-log-every-epochs", type=int, default=10)
    parser.add_argument("--manifest-root", type=Path, required=True)
    parser.add_argument("--temp-root", type=Path, required=True)
    parser.add_argument("--result-root", type=Path, required=True)
    parser.add_argument(
        "--phases",
        nargs="+",
        choices=["alignment", "stratified", "uncertainty", "permutation", "probe"],
        default=["alignment", "uncertainty", "probe"],
    )
    parser.add_argument("--alignment-views", nargs="+", choices=["row_uniform", "molecule_first"], default=["row_uniform", "molecule_first"])
    parser.add_argument(
        "--alignment-metrics",
        nargs="+",
        choices=["cka", "cknna"],
        default=["cka", "cknna"],
    )
    parser.add_argument("--cknna-k", type=int, default=10)
    parser.add_argument("--cknna-max-samples", type=int, default=10_000)
    parser.add_argument("--cknna-seeds", type=int, nargs="+", default=[0])
    parser.add_argument("--probe-seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--metrics-device", default="cpu")
    parser.add_argument("--metrics-threads", type=int, default=None)
    parser.add_argument(
        "--stratify-labels",
        nargs="+",
        default=["atom_type", "degree", "bonded", "bond_type", "distance_bin", "heavy_atom_count"],
    )
    parser.add_argument("--min-stratum-samples", type=int, default=100)
    parser.add_argument("--expected-num-analysis-layers", type=int, default=9)
    parser.add_argument("--uncertainty-layers", type=int, nargs="+", default=[9])
    parser.add_argument("--uncertainty-timesteps", type=float, nargs="+", default=[0.5])
    parser.add_argument(
        "--uncertainty-views",
        nargs="+",
        choices=["row_uniform", "molecule_first"],
        default=["row_uniform"],
    )
    parser.add_argument("--uncertainty-replicates", type=int, default=200)
    parser.add_argument("--uncertainty-seed", type=int, default=0)
    parser.add_argument("--uncertainty-subsample-fraction", type=float, default=0.8)
    parser.add_argument("--analysis-profile", choices=["formal", "sensitivity"], default="formal")
    parser.add_argument("--permutation-layers", type=int, nargs="+", default=[9])
    parser.add_argument("--permutation-timesteps", type=float, nargs="+", default=[0.1])
    parser.add_argument(
        "--permutation-views",
        nargs="+",
        choices=["row_uniform", "molecule_first"],
        default=["row_uniform"],
    )
    parser.add_argument("--permutation-noise-seeds", type=int, nargs="+", default=[0])
    parser.add_argument("--permutation-replicates", type=int, default=100)
    parser.add_argument("--permutation-seed", type=int, default=0)
    parser.add_argument("--permutation-max-samples", type=int, default=2_000)
    parser.add_argument("--probe-epochs", type=int, default=90)
    parser.add_argument("--probe-batch-size", type=int, default=8192)
    parser.add_argument("--probe-eval-batch-size", type=int, default=8192)
    parser.add_argument("--probe-base-lr", type=float, default=0.1)
    parser.add_argument("--probe-regression-lr", type=float, default=1e-3)
    parser.add_argument("--probe-warmup-epochs", type=int, default=10)
    parser.add_argument("--probe-patience", type=int, default=20)
    parser.add_argument("--probe-weight-decay", type=float, default=0.0)
    parser.add_argument("--probe-min-lr", type=float, default=0.0)
    parser.add_argument("--probe-scheduler", choices=["warmup_cosine"], default="warmup_cosine")
    parser.add_argument("--probe-device", default="cpu")
    parser.add_argument(
        "--probe-data-mode",
        choices=["auto", "cuda_resident", "pinned"],
        default="auto",
    )
    parser.add_argument("--probe-gpu-memory-fraction", type=float, default=0.7)
    parser.add_argument("--probe-cpu-threads", type=int, default=1)
    parser.add_argument("--probe-layers", type=int, nargs="+", default=None)
    parser.add_argument("--probe-levels", nargs="+", choices=PROBE_LEVELS,
                        default=list(PROBE_LEVELS))
    parser.add_argument(
        "--probe-labels",
        nargs="+",
        default=[
            "atom_type_degree", "atom_type", "degree", "distance_bin", "bonded",
            "bond_type", "mu", "alpha", "homo", "lumo", "gap", "Cv",
        ],
    )
    parser.add_argument("--probe-target-units", nargs="*", default=[])
    probe_normalization = parser.add_mutually_exclusive_group()
    probe_normalization.add_argument(
        "--probe-normalize-regression-targets",
        dest="probe_normalize_regression_targets",
        action="store_true",
    )
    probe_normalization.add_argument(
        "--probe-no-normalize-regression-targets",
        dest="probe_normalize_regression_targets",
        action="store_false",
    )
    parser.set_defaults(probe_normalize_regression_targets=True)
    probe_balance = parser.add_mutually_exclusive_group()
    probe_balance.add_argument(
        "--probe-balanced-sensitivity",
        dest="probe_balanced_sensitivity",
        action="store_true",
    )
    probe_balance.add_argument(
        "--probe-no-balanced-sensitivity",
        dest="probe_balanced_sensitivity",
        action="store_false",
    )
    parser.set_defaults(probe_balanced_sensitivity=True)
    parser.add_argument("--keep-features", action="store_true")
    parser.add_argument("--non-strict-load", action="store_true")
    return parser.parse_args(argv)


def metric_condition_schedule(
    *,
    phases,
    timesteps,
    noise_seeds,
    alignment_views,
    uncertainty_timesteps,
    uncertainty_views,
    permutation_timesteps=(),
    permutation_views=("row_uniform",),
    permutation_noise_seeds=(0,),
):
    requested_phases = tuple(phases)
    uncertainty_points = {float(value) for value in uncertainty_timesteps}
    permutation_points = {float(value) for value in permutation_timesteps}
    permutation_seed_set = {int(value) for value in permutation_noise_seeds}
    for phase in ("alignment", "stratified", "uncertainty", "permutation"):
        if phase not in requested_phases:
            continue
        if phase == "uncertainty":
            phase_views = tuple(uncertainty_views)
        elif phase == "permutation":
            phase_views = tuple(permutation_views)
        else:
            phase_views = tuple(alignment_views)
        for timestep in timesteps:
            if phase == "uncertainty" and float(timestep) not in uncertainty_points:
                continue
            if phase == "permutation" and float(timestep) not in permutation_points:
                continue
            for noise_seed in noise_seeds:
                if phase == "permutation" and int(noise_seed) not in permutation_seed_set:
                    continue
                for view in phase_views:
                    yield phase, view, float(timestep), int(noise_seed)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    data_dir = args.data_dir.resolve()
    source_root = Path(__file__).resolve().parents[1]
    source_sha256 = compute_analysis_source_sha256(
        source_root,
        additional_roots=(args.package_root.resolve(),),
    )
    config = RunConfig(
        backbone=args.backbone,
        variant=args.variant,
        experiment_id=args.experiment_id,
        checkpoint=args.checkpoint.resolve(),
        args_pickle=args.args_pickle.resolve(),
        package_root=args.package_root.resolve(),
        data_dir=data_dir,
        analysis_source_sha256=source_sha256,
        dataset=args.dataset,
        data_seed=args.data_seed,
        sampling_seed=args.sampling_seed,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        device=args.device,
        manifest_root=args.manifest_root.resolve(),
        temp_root=args.temp_root.resolve(),
        result_root=args.result_root.resolve(),
        cknna_seeds=tuple(args.cknna_seeds),
        probe_seeds=tuple(args.probe_seeds),
        keep_features=args.keep_features,
        non_strict_load=args.non_strict_load,
        metrics_device=args.metrics_device,
        metrics_threads=args.metrics_threads,
        stratify_labels=tuple(args.stratify_labels),
        min_stratum_samples=args.min_stratum_samples,
        uncertainty_layers=tuple(args.uncertainty_layers),
        uncertainty_replicates=args.uncertainty_replicates,
        uncertainty_seed=args.uncertainty_seed,
        uncertainty_subsample_fraction=args.uncertainty_subsample_fraction,
        probe_epochs=args.probe_epochs,
        probe_batch_size=args.probe_batch_size,
        probe_eval_batch_size=args.probe_eval_batch_size,
        probe_base_lr=args.probe_base_lr,
        probe_regression_lr=args.probe_regression_lr,
        probe_warmup_epochs=args.probe_warmup_epochs,
        probe_patience=args.probe_patience,
        probe_weight_decay=args.probe_weight_decay,
        probe_min_lr=args.probe_min_lr,
        probe_scheduler=args.probe_scheduler,
        probe_device=args.probe_device,
        probe_data_mode=args.probe_data_mode,
        probe_gpu_memory_fraction=args.probe_gpu_memory_fraction,
        probe_cpu_threads=args.probe_cpu_threads,
        probe_layers=(
            None if args.probe_layers is None else tuple(args.probe_layers)
        ),
        probe_labels=tuple(args.probe_labels),
        probe_levels=tuple(args.probe_levels),
        probe_target_units=tuple(args.probe_target_units),
        probe_normalize_regression_targets=args.probe_normalize_regression_targets,
        probe_balanced_sensitivity=args.probe_balanced_sensitivity,
        cknna_k=args.cknna_k,
        cknna_max_samples=args.cknna_max_samples,
        alignment_metrics=tuple(args.alignment_metrics),
        expected_num_analysis_layers=args.expected_num_analysis_layers,
        analysis_profile=args.analysis_profile,
        permutation_layers=tuple(args.permutation_layers),
        permutation_replicates=args.permutation_replicates,
        permutation_seed=args.permutation_seed,
        permutation_max_samples=args.permutation_max_samples,
    )
    validate_formal_probe_layer_config(config)
    if config.analysis_profile == "formal":
        validate_formal_noise_seeds(args.noise_seeds)
        if "permutation" in args.phases:
            raise ValueError("permutation requires --analysis-profile sensitivity")
    else:
        if tuple(args.phases) != ("permutation",):
            raise ValueError("sensitivity profile currently supports only permutation")
        if tuple(args.noise_seeds) != (0,) or tuple(args.permutation_noise_seeds) != (0,):
            raise ValueError("permutation sensitivity requires only noise seed 0")
    resources = ResourceConfig(
        analysis_workers=args.analysis_workers,
        probe_workers=args.probe_workers,
        analysis_workers_per_gpu=args.analysis_workers_per_gpu,
        probe_workers_per_gpu=args.probe_workers_per_gpu,
        gpu_ids=tuple(str(value) for value in args.worker_gpu_ids),
        min_available_memory_bytes=int(args.min_available_memory_gb * (1024 ** 3)),
        probe_log_every_epochs=args.probe_log_every_epochs,
    )
    if config.cknna_k < 2:
        raise ValueError("--cknna-k must be at least 2")
    if config.expected_num_analysis_layers <= 0:
        raise ValueError("--expected-num-analysis-layers must be positive")
    if config.cknna_max_samples <= 0:
        raise ValueError("--cknna-max-samples must be positive")
    if config.metrics_threads is not None and config.metrics_threads <= 0:
        raise ValueError("--metrics-threads must be positive")
    if config.min_stratum_samples <= 0:
        raise ValueError("--min-stratum-samples must be positive")
    if not config.uncertainty_layers:
        raise ValueError("--uncertainty-layers must not be empty")
    if "uncertainty" in args.phases:
        configured_timesteps = {float(value) for value in args.timesteps}
        missing_uncertainty = sorted(
            {float(value) for value in args.uncertainty_timesteps}.difference(
                configured_timesteps
            )
        )
        if missing_uncertainty:
            raise ValueError(
                "--uncertainty-timesteps must be selected by --timesteps: "
                f"{missing_uncertainty}"
            )
    if config.uncertainty_replicates <= 0:
        raise ValueError("--uncertainty-replicates must be positive")
    if not 0.0 < config.uncertainty_subsample_fraction < 1.0:
        raise ValueError(
            "--uncertainty-subsample-fraction must be strictly between zero and one"
        )
    if "permutation" in args.phases:
        if set(config.permutation_layers) != {config.expected_num_analysis_layers}:
            raise ValueError("permutation must use only the final analysis layer")
        configured_timesteps = {float(value) for value in args.timesteps}
        if not set(map(float, args.permutation_timesteps)).issubset(configured_timesteps):
            raise ValueError("--permutation-timesteps must be selected by --timesteps")
        if config.permutation_replicates <= 0:
            raise ValueError("--permutation-replicates must be positive")
        if config.permutation_max_samples <= config.cknna_k:
            raise ValueError("--permutation-max-samples must exceed CKNNA k")
    if config.probe_epochs <= 0:
        raise ValueError("--probe-epochs must be positive")
    if config.probe_batch_size < 2 or config.probe_eval_batch_size <= 0:
        raise ValueError("probe batch sizes are invalid")
    if config.probe_base_lr <= 0 or config.probe_regression_lr <= 0:
        raise ValueError("probe learning rates must be positive")
    if config.probe_warmup_epochs < 0 or config.probe_patience <= 0:
        raise ValueError("probe warmup/patience settings are invalid")
    if config.probe_weight_decay < 0 or config.probe_min_lr < 0:
        raise ValueError("probe weight decay/min LR must be non-negative")
    if not 0.0 < config.probe_gpu_memory_fraction <= 1.0:
        raise ValueError("--probe-gpu-memory-fraction must be in (0, 1]")
    if config.probe_cpu_threads <= 0:
        raise ValueError("--probe-cpu-threads must be positive")
    if resources.analysis_workers <= 0 or resources.probe_workers <= 0:
        raise ValueError("analysis/probe worker counts must be positive")
    if (
        resources.analysis_workers_per_gpu <= 0
        or resources.probe_workers_per_gpu <= 0
    ):
        raise ValueError("analysis/probe per-GPU worker counts must be positive")
    if not resources.gpu_ids or any(not value.isdigit() for value in resources.gpu_ids):
        raise ValueError("worker GPU IDs must be non-negative integers")
    if resources.min_available_memory_bytes < 0:
        raise ValueError("minimum available memory must be non-negative")
    if resources.probe_log_every_epochs <= 0:
        raise ValueError("probe log interval must be positive")
    for required in (config.checkpoint, config.args_pickle, config.package_root, config.data_dir):
        if not required.exists():
            raise FileNotFoundError(required)
    metric_conditions = list(
        metric_condition_schedule(
            phases=args.phases,
            timesteps=args.timesteps,
            noise_seeds=args.noise_seeds,
            alignment_views=args.alignment_views,
            uncertainty_timesteps=args.uncertainty_timesteps,
            uncertainty_views=args.uncertainty_views,
            permutation_timesteps=args.permutation_timesteps,
            permutation_views=args.permutation_views,
            permutation_noise_seeds=args.permutation_noise_seeds,
        )
    )

    def run_metric_condition(condition, gpu_id):
        metric_phase, view, timestep, noise_seed = condition
        return _run_condition(
            config,
            phase=metric_phase,
            sampling_view=view,
            timestep=timestep,
            noise_seed=noise_seed,
            command_env=child_environment(gpu_id),
            probe_log_every_epochs=resources.probe_log_every_epochs,
        )

    run_conditions_parallel(
        metric_conditions,
        run_metric_condition,
        max_workers=resources.analysis_workers,
        max_workers_per_gpu=resources.analysis_workers_per_gpu,
        gpu_ids=resources.gpu_ids,
        min_available_memory_bytes=resources.min_available_memory_bytes,
    )

    if "probe" in args.phases:
        run_probe_phase(
            config,
            resources,
            timesteps=args.timesteps,
            noise_seeds=args.noise_seeds,
        )

    for metric_phase in ("alignment", "stratified", "uncertainty", "permutation"):
        if metric_phase in args.phases:
            merge_csv_shards(
                config.result_root / "shards",
                config.result_root / f"{metric_phase}_summary.csv",
                phase=metric_phase,
            )
    if "probe" in args.phases:
        merge_csv_shards(
            config.result_root / "shards",
            config.result_root / "probe_summary.csv",
            phase="probe",
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
