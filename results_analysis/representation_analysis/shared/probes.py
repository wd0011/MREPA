"""MAE-style linear probes over frozen molecular representations."""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from typing import Callable, Iterator, Literal

import torch
from torch import nn
from torch.utils.data import BatchSampler, DataLoader, RandomSampler, SequentialSampler, TensorDataset

from .labels import balanced_binary_indices


Task = Literal["classification", "regression"]
ProbeDataMode = Literal["auto", "cuda_resident", "pinned"]
PROBE_PROTOCOL = "molecular_frozen_linear_probe_v2"
PROBE_TEMPORARY_RESERVE_BYTES = 256 * 1024 * 1024


@dataclass(frozen=True)
class ProbeConfig:
    task: Task
    num_classes: int | None = None
    seed: int = 0
    epochs: int = 90
    batch_size: int = 8192
    eval_batch_size: int = 8192
    base_lr: float = 0.1
    regression_lr: float = 1e-3
    warmup_epochs: int = 10
    weight_decay: float = 0.0
    patience: int = 20
    selection_metric: str | None = None
    scheduler: str = "warmup_cosine"
    classification_optimizer: str = "sgd"
    regression_optimizer: str = "adamw"
    momentum: float = 0.9
    min_lr: float = 0.0
    normalize_regression_targets: bool = True
    target_unit: str = ""


@dataclass(frozen=True)
class ProbeDataResolution:
    requested_mode: ProbeDataMode
    resolved_mode: Literal["cuda_resident", "pinned"]
    estimated_bytes: int
    cuda_free_bytes: int | None
    cuda_total_bytes: int | None
    budget_bytes: int | None


@dataclass(frozen=True)
class PreparedProbeFeatures:
    train_x: torch.Tensor
    valid_x: torch.Tensor
    test_x: torch.Tensor
    resolution: ProbeDataResolution
    preparation_seconds: float
    device: torch.device


def estimate_probe_storage_bytes(
    features,
    *,
    labels=(),
) -> int:
    """Return exact tensor storage bytes for probe features and labels."""
    tensors = [*features, *labels]
    if any(not torch.is_tensor(tensor) for tensor in tensors):
        raise TypeError("probe storage estimation requires tensors")
    return sum(int(tensor.numel()) * int(tensor.element_size()) for tensor in tensors)


def resolve_probe_data_mode(
    requested_mode: str,
    device: torch.device,
    *,
    estimated_bytes: int,
    gpu_memory_fraction: float,
    cuda_memory_reader: Callable[[torch.device], tuple[int, int]] | None = None,
) -> ProbeDataResolution:
    """Resolve probe feature residency without allocating feature storage."""
    requested = str(requested_mode).strip().lower()
    if requested not in {"auto", "cuda_resident", "pinned"}:
        raise ValueError(f"unsupported probe data mode: {requested_mode!r}")
    fraction = float(gpu_memory_fraction)
    if not 0.0 < fraction <= 1.0:
        raise ValueError(
            f"probe GPU memory fraction must be in (0, 1], got {gpu_memory_fraction}"
        )
    estimated = int(estimated_bytes)
    if estimated < 0:
        raise ValueError("estimated probe storage bytes must be non-negative")
    if device.type != "cuda":
        if requested == "cuda_resident":
            raise ValueError("cuda_resident probe data mode requires a CUDA device")
        return ProbeDataResolution(
            requested_mode=requested,
            resolved_mode="pinned",
            estimated_bytes=estimated,
            cuda_free_bytes=None,
            cuda_total_bytes=None,
            budget_bytes=None,
        )

    reader = cuda_memory_reader or torch.cuda.mem_get_info
    free_bytes, total_bytes = reader(device)
    free_bytes = int(free_bytes)
    total_bytes = int(total_bytes)
    budget_bytes = math.floor(free_bytes * fraction)
    if requested == "cuda_resident" and estimated > budget_bytes:
        raise ValueError(
            "cuda_resident probe storage exceeds its memory budget: "
            f"estimated_bytes={estimated}, budget_bytes={budget_bytes}, "
            f"cuda_free_bytes={free_bytes}, gpu_memory_fraction={fraction}"
        )
    resolved = (
        "cuda_resident"
        if requested == "cuda_resident"
        or (requested == "auto" and estimated <= budget_bytes)
        else "pinned"
    )
    return ProbeDataResolution(
        requested_mode=requested,
        resolved_mode=resolved,
        estimated_bytes=estimated,
        cuda_free_bytes=free_bytes,
        cuda_total_bytes=total_bytes,
        budget_bytes=budget_bytes,
    )


def prepare_probe_features(
    train_x: torch.Tensor,
    valid_x: torch.Tensor,
    test_x: torch.Tensor,
    *,
    device: torch.device,
    requested_mode: str,
    gpu_memory_fraction: float,
    extra_tensors=(),
    cuda_memory_reader: Callable[[torch.device], tuple[int, int]] | None = None,
) -> PreparedProbeFeatures:
    """Prepare one reusable layer/level feature entry for probe fitting."""
    features = (train_x, valid_x, test_x)
    estimated_bytes = estimate_probe_storage_bytes(
        features, labels=extra_tensors
    ) + PROBE_TEMPORARY_RESERVE_BYTES
    resolution = resolve_probe_data_mode(
        requested_mode,
        device,
        estimated_bytes=estimated_bytes,
        gpu_memory_fraction=gpu_memory_fraction,
        cuda_memory_reader=cuda_memory_reader,
    )
    started_at = time.perf_counter()
    try:
        if resolution.resolved_mode == "cuda_resident":
            prepared = tuple(
                tensor.detach().to(device=device, dtype=torch.float32).contiguous()
                for tensor in features
            )
        else:
            host_features = tuple(
                tensor.detach().to(device="cpu", dtype=torch.float32).contiguous()
                for tensor in features
            )
            if device.type == "cuda":
                host_features = tuple(
                    tensor if tensor.is_pinned() else tensor.pin_memory()
                    for tensor in host_features
                )
            prepared = host_features
    except RuntimeError as exc:
        raise RuntimeError(
            "failed to prepare probe feature storage: "
            f"requested_mode={resolution.requested_mode}, "
            f"resolved_mode={resolution.resolved_mode}, "
            f"estimated_bytes={resolution.estimated_bytes}, "
            f"cuda_free_bytes={resolution.cuda_free_bytes}, "
            f"budget_bytes={resolution.budget_bytes}"
        ) from exc
    return PreparedProbeFeatures(
        train_x=prepared[0],
        valid_x=prepared[1],
        test_x=prepared[2],
        resolution=resolution,
        preparation_seconds=time.perf_counter() - started_at,
        device=device,
    )


class LinearProbe(nn.Module):
    """BatchNorm-without-affine plus a linear head, following MAE linprobe."""

    def __init__(self, in_dim: int, out_dim: int):
        super().__init__()
        self.head = nn.Sequential(
            nn.BatchNorm1d(in_dim, affine=False, eps=1e-6),
            nn.Linear(in_dim, out_dim),
        )
        nn.init.trunc_normal_(self.head[1].weight, std=0.01)
        nn.init.zeros_(self.head[1].bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(x)


def compact_classification_labels(
    train_y: torch.Tensor,
    valid_y: torch.Tensor,
    test_y: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, int]:
    """Map sparse integer labels through a training-derived compact vocabulary."""
    train_y = train_y.long().view(-1)
    valid_y = valid_y.long().view(-1)
    test_y = test_y.long().view(-1)
    classes = torch.unique(train_y, sorted=True)
    if classes.numel() == 0:
        raise ValueError("training labels must not be empty")

    def encode(values: torch.Tensor, split: str) -> torch.Tensor:
        indices = torch.searchsorted(classes, values)
        in_bounds = indices < classes.numel()
        matches = torch.zeros_like(in_bounds)
        matches[in_bounds] = classes[indices[in_bounds]] == values[in_bounds]
        if not bool(matches.all()):
            unknown = torch.unique(values[~matches]).tolist()
            raise ValueError(f"{split} labels {unknown} are not present in training labels")
        return indices.long()

    return (
        encode(train_y, "training"),
        encode(valid_y, "validation"),
        encode(test_y, "test"),
        int(classes.numel()),
    )


def balance_binary_probe_split(
    x: torch.Tensor,
    y: torch.Tensor,
    seed: int = 0,
) -> tuple[torch.Tensor, torch.Tensor]:
    if x.shape[0] != y.numel():
        raise ValueError(f"feature/label row mismatch: {x.shape[0]} vs {y.numel()}")
    indices = balanced_binary_indices(y, seed=seed)
    return x[indices], y.view(-1)[indices]


class _NoSingletonBatchSampler(BatchSampler):
    """Merge a final singleton into the preceding batch for BatchNorm safety."""

    def __iter__(self):
        pending = None
        for batch in super().__iter__():
            if pending is None:
                pending = batch
            elif len(batch) == 1:
                pending.extend(batch)
                yield pending
                pending = None
            else:
                yield pending
                pending = batch
        if pending is not None:
            yield pending

    def __len__(self) -> int:
        count = super().__len__()
        if len(self.sampler) % self.batch_size == 1 and count > 1:
            return count - 1
        return count


def _loader(
    x: torch.Tensor,
    y: torch.Tensor,
    batch_size: int,
    shuffle: bool,
    seed: int,
) -> tuple[DataLoader, int]:
    if x.shape[0] < 2:
        raise ValueError("training a BatchNorm probe requires at least two rows")
    if batch_size < 2:
        raise ValueError("probe batch_size must be at least 2")
    dataset = TensorDataset(x.float(), y)
    generator = torch.Generator(device="cpu")
    generator.manual_seed(seed)
    sampler = (
        RandomSampler(dataset, generator=generator)
        if shuffle
        else SequentialSampler(dataset)
    )
    base_batch_size = min(batch_size, len(dataset))
    batch_sampler = _NoSingletonBatchSampler(
        sampler,
        batch_size=base_batch_size,
        drop_last=False,
    )
    largest_batch_size = base_batch_size + (
        1 if len(dataset) > base_batch_size and len(dataset) % base_batch_size == 1 else 0
    )
    return DataLoader(dataset, batch_sampler=batch_sampler), largest_batch_size


def iter_probe_index_batches(
    n_rows: int,
    *,
    batch_size: int,
    shuffle: bool,
    generator: torch.Generator,
) -> Iterator[torch.Tensor]:
    """Yield the same row-index batches as the legacy probe DataLoader."""
    if n_rows < 2:
        raise ValueError("training a BatchNorm probe requires at least two rows")
    if batch_size < 2:
        raise ValueError("probe batch_size must be at least 2")
    if shuffle:
        indices = torch.randperm(n_rows, generator=generator)
        # RandomSampler consumes one additional zero-length randperm slice when
        # num_samples equals the dataset size. Preserve that generator advance
        # so every later epoch retains the existing formal probe batch order.
        torch.randperm(n_rows, generator=generator)[:0]
    else:
        indices = torch.arange(n_rows)
    effective_batch_size = min(int(batch_size), int(n_rows))
    pending = None
    for start in range(0, int(n_rows), effective_batch_size):
        batch = indices[start : start + effective_batch_size]
        if pending is None:
            pending = batch
        elif batch.numel() == 1:
            yield torch.cat([pending, batch])
            pending = None
        else:
            yield pending
            pending = batch
    if pending is not None:
        yield pending


def _macro_f1(pred: torch.Tensor, target: torch.Tensor, num_classes: int) -> float:
    if pred.numel() == 0 or target.numel() == 0:
        raise ValueError("pred and target must not be empty")
    observed_classes = torch.unique(torch.cat([pred.long().view(-1), target.long().view(-1)]))
    if int(observed_classes.min()) < 0 or int(observed_classes.max()) >= num_classes:
        raise ValueError("classification label is outside the configured class range")
    scores = []
    for cls in observed_classes.tolist():
        tp = ((pred == cls) & (target == cls)).sum().float()
        fp = ((pred == cls) & (target != cls)).sum().float()
        fn = ((pred != cls) & (target == cls)).sum().float()
        denom = (2 * tp + fp + fn).clamp_min(1.0)
        scores.append((2 * tp / denom).item())
    return float(sum(scores) / len(scores))


def _binary_metrics(scores: torch.Tensor, pred: torch.Tensor, target: torch.Tensor) -> dict:
    target = target.long().view(-1)
    pred = pred.long().view(-1)
    scores = scores.float().view(-1)
    positive = target == 1
    negative = target == 0
    if not bool(positive.any()) or not bool(negative.any()):
        raise ValueError("binary evaluation requires both positive and negative examples")

    true_positive_rate = ((pred == 1) & positive).sum().float() / positive.sum()
    true_negative_rate = ((pred == 0) & negative).sum().float() / negative.sum()
    balanced_accuracy = 0.5 * (true_positive_rate + true_negative_rate)

    order = torch.argsort(scores, descending=True)
    sorted_positive = positive[order].float()
    cumulative_positive = sorted_positive.cumsum(0)
    ranks = torch.arange(1, target.numel() + 1, dtype=torch.float32, device=target.device)
    auprc = (cumulative_positive / ranks)[sorted_positive.bool()].mean()

    # Mann--Whitney formulation of AUROC with average ranks for ties.
    ascending = torch.argsort(scores)
    sorted_scores = scores[ascending]
    ranks_ascending = torch.arange(1, target.numel() + 1, dtype=torch.float32, device=target.device)
    start = 0
    while start < sorted_scores.numel():
        end = start + 1
        while end < sorted_scores.numel() and sorted_scores[end] == sorted_scores[start]:
            end += 1
        ranks_ascending[start:end] = ranks_ascending[start:end].mean()
        start = end
    ranks_by_row = torch.empty_like(ranks_ascending)
    ranks_by_row[ascending] = ranks_ascending
    n_positive = positive.sum().float()
    n_negative = negative.sum().float()
    auroc = (ranks_by_row[positive].sum() - n_positive * (n_positive + 1) / 2) / (
        n_positive * n_negative
    )
    return {
        "balanced_accuracy": balanced_accuracy.item(),
        "auroc": auroc.item(),
        "auprc": auprc.item(),
        "positive_prevalence": positive.float().mean().item(),
    }


@torch.no_grad()
def evaluate_probe(
    model: nn.Module,
    x: torch.Tensor,
    y: torch.Tensor,
    task: Task,
    num_classes: int | None = None,
    *,
    device: torch.device,
    batch_size: int,
    target_mean: float | None = None,
    target_scale: float | None = None,
) -> dict:
    if x.ndim != 2 or x.shape[0] != y.numel():
        raise ValueError("evaluation features and labels must have aligned rows")
    if int(batch_size) <= 0:
        raise ValueError("evaluation batch_size must be positive")
    model.eval()
    outputs = []
    for start in range(0, int(x.shape[0]), int(batch_size)):
        stop = min(start + int(batch_size), int(x.shape[0]))
        batch = x[start:stop].to(device=device, dtype=torch.float32)
        outputs.append(model(batch).detach().cpu())
    logits = torch.cat(outputs, dim=0)
    if task == "classification":
        if num_classes is None:
            raise ValueError("num_classes is required for classification")
        pred = logits.argmax(dim=-1)
        target = y.detach().cpu().long().view(-1)
        acc = (pred == target).float().mean().item()
        metrics = {"accuracy": acc, "macro_f1": _macro_f1(pred, target, num_classes)}
        if num_classes == 2:
            metrics.update(_binary_metrics(logits.softmax(dim=-1)[:, 1], pred, target))
        return metrics
    pred = logits.squeeze(-1)
    if target_mean is not None and target_scale is not None:
        pred = pred * float(target_scale) + float(target_mean)
    target = y.detach().cpu().float().view_as(pred)
    err = pred - target
    return {"mae": err.abs().mean().item(), "rmse": torch.sqrt((err * err).mean()).item()}


def _lr_for_epoch(config: ProbeConfig, epoch: int, effective_batch_size: int) -> float:
    base = (
        config.regression_lr
        if config.task == "regression"
        else config.base_lr * effective_batch_size / 256.0
    )
    if epoch < config.warmup_epochs:
        return base * float(epoch + 1) / float(max(1, config.warmup_epochs))
    if config.scheduler != "warmup_cosine":
        raise ValueError(f"unsupported probe scheduler: {config.scheduler!r}")
    remaining = max(1, config.epochs - config.warmup_epochs - 1)
    progress = min(1.0, max(0.0, (epoch - config.warmup_epochs) / remaining))
    return config.min_lr + 0.5 * (base - config.min_lr) * (
        1.0 + math.cos(math.pi * progress)
    )


def _make_optimizer(
    model: nn.Module,
    config: ProbeConfig,
    effective_lr: float,
) -> torch.optim.Optimizer:
    if config.task == "regression":
        if config.regression_optimizer != "adamw":
            raise ValueError(
                f"unsupported regression optimizer: {config.regression_optimizer!r}"
            )
        return torch.optim.AdamW(
            model.parameters(), lr=effective_lr, weight_decay=config.weight_decay
        )
    if config.classification_optimizer != "sgd":
        raise ValueError(
            f"unsupported classification optimizer: {config.classification_optimizer!r}"
        )
    return torch.optim.SGD(
        model.parameters(),
        lr=effective_lr,
        momentum=config.momentum,
        weight_decay=config.weight_decay,
    )


def validation_score(metrics: dict, *, task: Task, metric: str | None = None) -> float:
    metric = metric or ("accuracy" if task == "classification" else "mae")
    if metric not in metrics:
        raise ValueError(f"validation metric {metric!r} is unavailable: {sorted(metrics)}")
    value = float(metrics[metric])
    return -value if metric in {"mae", "rmse"} else value


def _prepared_feature_view(
    features: torch.Tensor,
    rows: torch.Tensor | None,
    *,
    split: str,
) -> torch.Tensor:
    if rows is None:
        return features
    rows = rows.detach().cpu().long().view(-1)
    if rows.numel() == 0:
        raise ValueError(f"{split} probe row selection must not be empty")
    if int(rows.min()) < 0 or int(rows.max()) >= int(features.shape[0]):
        raise ValueError(f"{split} probe row selection is out of bounds")
    return features.index_select(0, rows.to(features.device))


def _probe_training_batch(
    features: torch.Tensor,
    labels: torch.Tensor,
    positions: torch.Tensor,
    *,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    feature_positions = positions.to(features.device)
    label_positions = positions.to(labels.device)
    batch_x = features.index_select(0, feature_positions)
    batch_y = labels.index_select(0, label_positions)
    if batch_x.device != device:
        if device.type == "cuda" and not batch_x.is_pinned():
            batch_x = batch_x.pin_memory()
        batch_x = batch_x.to(device=device, dtype=torch.float32, non_blocking=True)
    if batch_y.device != device:
        if device.type == "cuda" and not batch_y.is_pinned():
            batch_y = batch_y.pin_memory()
        batch_y = batch_y.to(device=device, non_blocking=True)
    return batch_x, batch_y


def _synchronize_probe_device(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def fit_prepared_probe(
    prepared_features: PreparedProbeFeatures,
    train_y: torch.Tensor,
    valid_y: torch.Tensor,
    test_y: torch.Tensor,
    *,
    config: ProbeConfig,
    train_rows: torch.Tensor | None = None,
    valid_rows: torch.Tensor | None = None,
    test_rows: torch.Tensor | None = None,
    progress_callback: Callable[[dict], None] | None = None,
) -> dict:
    """Fit a probe from one reusable prepared feature entry."""
    device = prepared_features.device
    train_x = _prepared_feature_view(
        prepared_features.train_x, train_rows, split="train"
    )
    valid_x = _prepared_feature_view(
        prepared_features.valid_x, valid_rows, split="valid"
    )
    test_x = _prepared_feature_view(
        prepared_features.test_x, test_rows, split="test"
    )
    task = config.task
    num_classes = config.num_classes
    if train_x.ndim != 2:
        raise ValueError("train_x must be 2D")
    if task == "classification" and num_classes is None:
        raise ValueError("num_classes is required for classification")
    if config.epochs <= 0:
        raise ValueError("probe epochs must be positive")
    if config.batch_size < 2:
        raise ValueError("probe batch_size must be at least 2")
    if config.eval_batch_size <= 0:
        raise ValueError("probe eval_batch_size must be positive")
    if config.warmup_epochs < 0 or config.patience <= 0:
        raise ValueError("probe warmup must be non-negative and patience positive")
    target_unit = config.target_unit or (
        "dimensionless" if task == "classification" else ""
    )
    if not target_unit:
        raise ValueError("probe target_unit must be non-empty")
    for name, split_x, split_y in (
        ("train", train_x, train_y),
        ("valid", valid_x, valid_y),
        ("test", test_x, test_y),
    ):
        if split_x.ndim != 2 or split_x.shape[0] != split_y.numel():
            raise ValueError(f"{name} probe features and labels must have aligned rows")
        if split_x.shape[1] != train_x.shape[1]:
            raise ValueError(f"{name} probe feature dimension mismatch")

    torch.manual_seed(config.seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(config.seed)
    out_dim = int(num_classes) if task == "classification" else 1
    model = LinearProbe(train_x.shape[1], out_dim).to(device)
    target_mean = None
    target_scale = None
    if task == "regression" and config.normalize_regression_targets:
        target_mean = float(train_y.float().mean())
        target_scale = float(train_y.float().std(unbiased=False))
        if not math.isfinite(target_scale) or target_scale <= 1e-12:
            target_scale = 1.0
        loader_y = (train_y.float() - target_mean) / target_scale
        target_normalization = "train_zscore"
    elif task == "regression":
        loader_y = train_y.float()
        target_normalization = "none"
    else:
        loader_y = train_y.long()
        target_normalization = "none"
    if train_x.device.type == "cuda":
        loader_y = loader_y.to(device)
    else:
        loader_y = loader_y.detach().cpu().contiguous()
    criterion = nn.CrossEntropyLoss() if task == "classification" else nn.MSELoss()
    effective_batch_size = min(config.batch_size, int(train_x.shape[0])) + (
        1
        if train_x.shape[0] > config.batch_size
        and train_x.shape[0] % config.batch_size == 1
        else 0
    )
    effective_initial_lr = (
        config.regression_lr
        if task == "regression"
        else config.base_lr * effective_batch_size / 256.0
    )
    optimizer = _make_optimizer(model, config, effective_initial_lr)
    selection_metric = config.selection_metric or (
        "accuracy" if task == "classification" else "mae"
    )
    generator = torch.Generator(device="cpu")
    generator.manual_seed(config.seed)

    best_state = None
    best_valid = None
    best_valid_value = None
    best_epoch = None
    stale_epochs = 0
    training_seconds = 0.0
    validation_seconds = 0.0
    _synchronize_probe_device(device)
    fit_started_at = time.perf_counter()
    for epoch in range(config.epochs):
        _synchronize_probe_device(device)
        epoch_started_at = time.perf_counter()
        train_started_at = epoch_started_at
        epoch_loss_sum = 0.0
        epoch_loss_rows = 0
        model.train()
        lr = _lr_for_epoch(config, epoch, effective_batch_size)
        for group in optimizer.param_groups:
            group["lr"] = lr
        for positions in iter_probe_index_batches(
            int(train_x.shape[0]),
            batch_size=config.batch_size,
            shuffle=True,
            generator=generator,
        ):
            bx, by = _probe_training_batch(
                train_x, loader_y, positions, device=device
            )
            optimizer.zero_grad(set_to_none=True)
            output = model(bx)
            if task == "classification":
                loss = criterion(output, by.long())
            else:
                loss = criterion(output.squeeze(-1), by.float().view(-1))
            if not torch.isfinite(loss):
                raise ValueError("Non-finite probe training loss")
            epoch_loss_sum += float(loss.detach()) * len(by)
            epoch_loss_rows += len(by)
            loss.backward()
            optimizer.step()

        _synchronize_probe_device(device)
        epoch_train_seconds = time.perf_counter() - train_started_at
        validation_started_at = time.perf_counter()
        valid_metrics = evaluate_probe(
            model,
            valid_x,
            valid_y,
            task,
            num_classes,
            device=device,
            batch_size=config.eval_batch_size,
            target_mean=target_mean,
            target_scale=target_scale,
        )
        _synchronize_probe_device(device)
        epoch_validation_seconds = time.perf_counter() - validation_started_at
        if any(not math.isfinite(v) for v in valid_metrics.values()):
            raise ValueError("Non-finite probe validation metric")
        epoch_seconds = time.perf_counter() - epoch_started_at
        training_seconds += epoch_train_seconds
        validation_seconds += epoch_validation_seconds
        valid_score = validation_score(
            valid_metrics,
            task=task,
            metric=selection_metric,
        )
        if best_valid is None or valid_score > best_valid:
            best_valid = valid_score
            best_valid_value = float(valid_metrics[selection_metric])
            best_epoch = epoch + 1
            best_state = {
                key: value.detach().cpu().clone()
                for key, value in model.state_dict().items()
            }
            stale_epochs = 0
        else:
            stale_epochs += 1
        early_stopped = stale_epochs >= config.patience
        if progress_callback is not None:
            progress_callback(
                {
                    "event": "epoch_end",
                    "epoch": epoch + 1,
                    "epochs_requested": config.epochs,
                    "elapsed_seconds": time.perf_counter() - fit_started_at,
                    "train_seconds": epoch_train_seconds,
                    "training_loss": epoch_loss_sum / epoch_loss_rows,
                    "validation_seconds": epoch_validation_seconds,
                    "epoch_seconds": epoch_seconds,
                    "validation_metric": selection_metric,
                    "validation_value": float(valid_metrics[selection_metric]),
                    "best_epoch": best_epoch,
                    "best_validation_value": best_valid_value,
                    "early_stopped": early_stopped,
                }
            )
        if early_stopped:
            break

    if best_state is not None:
        model.load_state_dict(best_state)
    _synchronize_probe_device(device)
    final_evaluation_started_at = time.perf_counter()
    valid_metrics = evaluate_probe(
        model,
        valid_x,
        valid_y,
        task,
        num_classes,
        device=device,
        batch_size=config.eval_batch_size,
        target_mean=target_mean,
        target_scale=target_scale,
    )
    test_metrics = evaluate_probe(
        model,
        test_x,
        test_y,
        task,
        num_classes,
        device=device,
        batch_size=config.eval_batch_size,
        target_mean=target_mean,
        target_scale=target_scale,
    )
    _synchronize_probe_device(device)
    final_evaluation_seconds = time.perf_counter() - final_evaluation_started_at
    fit_seconds = time.perf_counter() - fit_started_at
    return {
        "probe_protocol": PROBE_PROTOCOL,
        "task": task,
        "epochs_run": epoch + 1,
        "epochs_requested": config.epochs,
        "best_epoch": best_epoch,
        "valid": valid_metrics,
        "test": test_metrics,
        "num_classes": num_classes,
        "requested_batch_size": config.batch_size,
        "effective_batch_size": effective_batch_size,
        "evaluation_batch_size": config.eval_batch_size,
        "seed": config.seed,
        "selected_validation_metric": selection_metric,
        "selected_validation_value": best_valid_value,
        "optimizer": (
            config.classification_optimizer
            if task == "classification"
            else config.regression_optimizer
        ),
        "base_lr": config.base_lr if task == "classification" else config.regression_lr,
        "effective_base_lr": effective_initial_lr,
        "scheduler": config.scheduler,
        "warmup_epochs": config.warmup_epochs,
        "patience": config.patience,
        "weight_decay": config.weight_decay,
        "momentum": config.momentum if task == "classification" else None,
        "min_lr": config.min_lr,
        "device": str(device),
        "target_normalization": target_normalization,
        "target_mean": target_mean,
        "target_scale": target_scale,
        "target_unit": target_unit,
        "early_stopped": epoch + 1 < config.epochs,
        "training_seconds": training_seconds,
        "validation_seconds": validation_seconds,
        "final_evaluation_seconds": final_evaluation_seconds,
        "fit_seconds": fit_seconds,
    }


def fit_probe(
    train_x: torch.Tensor,
    train_y: torch.Tensor,
    valid_x: torch.Tensor,
    valid_y: torch.Tensor,
    test_x: torch.Tensor,
    test_y: torch.Tensor,
    *,
    config: ProbeConfig,
    device: torch.device,
    progress_callback: Callable[[dict], None] | None = None,
) -> dict:
    """Fit a frozen-feature linear probe and report validation/test metrics."""
    if train_x.ndim != 2:
        raise ValueError("train_x must be 2D")
    task = config.task
    num_classes = config.num_classes
    if task == "classification" and num_classes is None:
        raise ValueError("num_classes is required for classification")
    if config.epochs <= 0:
        raise ValueError("probe epochs must be positive")
    if config.batch_size < 2:
        raise ValueError("probe batch_size must be at least 2")
    if config.eval_batch_size <= 0:
        raise ValueError("probe eval_batch_size must be positive")
    if config.warmup_epochs < 0 or config.patience <= 0:
        raise ValueError("probe warmup must be non-negative and patience positive")
    target_unit = config.target_unit or (
        "dimensionless" if task == "classification" else ""
    )
    if not target_unit:
        raise ValueError("probe target_unit must be non-empty")
    for name, split_x, split_y in (
        ("train", train_x, train_y),
        ("valid", valid_x, valid_y),
        ("test", test_x, test_y),
    ):
        if split_x.ndim != 2 or split_x.shape[0] != split_y.numel():
            raise ValueError(f"{name} probe features and labels must have aligned rows")
        if split_x.shape[1] != train_x.shape[1]:
            raise ValueError(f"{name} probe feature dimension mismatch")

    torch.manual_seed(config.seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(config.seed)
    out_dim = int(num_classes) if task == "classification" else 1
    model = LinearProbe(train_x.shape[1], out_dim).to(device)
    target_mean = None
    target_scale = None
    if task == "regression" and config.normalize_regression_targets:
        target_mean = float(train_y.float().mean())
        target_scale = float(train_y.float().std(unbiased=False))
        if not math.isfinite(target_scale) or target_scale <= 1e-12:
            target_scale = 1.0
        loader_y = (train_y.float() - target_mean) / target_scale
        target_normalization = "train_zscore"
    elif task == "regression":
        loader_y = train_y.float()
        target_normalization = "none"
    else:
        loader_y = train_y.long()
        target_normalization = "none"
    criterion = nn.CrossEntropyLoss() if task == "classification" else nn.MSELoss()
    loader, effective_batch_size = _loader(
        train_x,
        loader_y,
        config.batch_size,
        True,
        config.seed,
    )
    effective_initial_lr = (
        config.regression_lr
        if task == "regression"
        else config.base_lr * effective_batch_size / 256.0
    )
    optimizer = _make_optimizer(model, config, effective_initial_lr)
    selection_metric = config.selection_metric or (
        "accuracy" if task == "classification" else "mae"
    )

    best_state = None
    best_valid = None
    best_valid_value = None
    best_epoch = None
    stale_epochs = 0
    fit_started_at = time.perf_counter()
    for epoch in range(config.epochs):
        model.train()
        lr = _lr_for_epoch(config, epoch, effective_batch_size)
        for group in optimizer.param_groups:
            group["lr"] = lr
        for bx, by in loader:
            bx = bx.to(device=device, dtype=torch.float32)
            by = by.to(device=device)
            optimizer.zero_grad(set_to_none=True)
            output = model(bx)
            if task == "classification":
                loss = criterion(output, by.long())
            else:
                loss = criterion(output.squeeze(-1), by.float().view(-1))
            loss.backward()
            optimizer.step()

        valid_metrics = evaluate_probe(
            model,
            valid_x,
            valid_y,
            task,
            num_classes,
            device=device,
            batch_size=config.eval_batch_size,
            target_mean=target_mean,
            target_scale=target_scale,
        )
        valid_score = validation_score(
            valid_metrics,
            task=task,
            metric=selection_metric,
        )
        if best_valid is None or valid_score > best_valid:
            best_valid = valid_score
            best_valid_value = float(valid_metrics[selection_metric])
            best_epoch = epoch + 1
            best_state = {
                key: value.detach().cpu().clone()
                for key, value in model.state_dict().items()
            }
            stale_epochs = 0
        else:
            stale_epochs += 1
        early_stopped = stale_epochs >= config.patience
        if progress_callback is not None:
            progress_callback(
                {
                    "event": "epoch_end",
                    "epoch": epoch + 1,
                    "epochs_requested": config.epochs,
                    "elapsed_seconds": time.perf_counter() - fit_started_at,
                    "validation_metric": selection_metric,
                    "validation_value": float(valid_metrics[selection_metric]),
                    "best_epoch": best_epoch,
                    "best_validation_value": best_valid_value,
                    "early_stopped": early_stopped,
                }
            )
        if early_stopped:
            break

    if best_state is not None:
        model.load_state_dict(best_state)
    valid_metrics = evaluate_probe(
        model,
        valid_x,
        valid_y,
        task,
        num_classes,
        device=device,
        batch_size=config.eval_batch_size,
        target_mean=target_mean,
        target_scale=target_scale,
    )
    test_metrics = evaluate_probe(
        model,
        test_x,
        test_y,
        task,
        num_classes,
        device=device,
        batch_size=config.eval_batch_size,
        target_mean=target_mean,
        target_scale=target_scale,
    )
    return {
        "probe_protocol": PROBE_PROTOCOL,
        "task": task,
        "epochs_run": epoch + 1,
        "epochs_requested": config.epochs,
        "best_epoch": best_epoch,
        "valid": valid_metrics,
        "test": test_metrics,
        "num_classes": num_classes,
        "requested_batch_size": config.batch_size,
        "effective_batch_size": effective_batch_size,
        "evaluation_batch_size": config.eval_batch_size,
        "seed": config.seed,
        "selected_validation_metric": selection_metric,
        "selected_validation_value": best_valid_value,
        "optimizer": (
            config.classification_optimizer
            if task == "classification"
            else config.regression_optimizer
        ),
        "base_lr": config.base_lr if task == "classification" else config.regression_lr,
        "effective_base_lr": effective_initial_lr,
        "scheduler": config.scheduler,
        "warmup_epochs": config.warmup_epochs,
        "patience": config.patience,
        "weight_decay": config.weight_decay,
        "momentum": config.momentum if task == "classification" else None,
        "min_lr": config.min_lr,
        "device": str(device),
        "target_normalization": target_normalization,
        "target_mean": target_mean,
        "target_scale": target_scale,
        "target_unit": target_unit,
        "early_stopped": epoch + 1 < config.epochs,
    }
