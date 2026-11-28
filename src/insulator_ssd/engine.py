from __future__ import annotations

from collections import defaultdict
from typing import Any, Iterable

import torch
from torch import Tensor, nn
from torch.utils.data import DataLoader
from torchmetrics.detection import MeanAveragePrecision
from tqdm import tqdm


def move_targets(targets: list[dict[str, Tensor]], device: torch.device) -> list[dict[str, Tensor]]:
    return [{key: value.to(device) for key, value in target.items()} for target in targets]


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    scaler: Any,
    device: torch.device,
    epoch: int,
    config: dict[str, Any],
    writer: Any | None = None,
    max_batches: int | None = None,
) -> dict[str, float]:
    model.train()
    total_loss = total_loc = total_cls = 0.0
    batches = 0
    amp = bool(config["train"].get("amp", True)) and device.type == "cuda"
    loc_weight = float(config["train"].get("loc_weight", 2.0))
    cls_weight = float(config["train"].get("cls_weight", 1.0))

    progress = tqdm(loader, desc=f"train {epoch:03d}", leave=False)
    for batch_index, (images, targets, _) in enumerate(progress):
        if max_batches is not None and batch_index >= max_batches:
            break
        images = [image.to(device, non_blocking=True) for image in images]
        targets = move_targets(targets, device)
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device.type, enabled=amp):
            losses = model(images, targets)
            loss = loc_weight * losses["bbox_regression"] + cls_weight * losses["classification"]
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), float(config["train"].get("grad_clip_norm", 10.0)))
        scaler.step(optimizer)
        scaler.update()

        total_loss += float(loss.detach())
        total_loc += float(losses["bbox_regression"].detach())
        total_cls += float(losses["classification"].detach())
        batches += 1
        progress.set_postfix(loss=f"{float(loss.detach()):.4f}")

    metrics = {
        "loss": total_loss / max(1, batches),
        "loc_loss": total_loc / max(1, batches),
        "cls_loss": total_cls / max(1, batches),
    }
    if writer is not None:
        for key, value in metrics.items():
            writer.add_scalar(f"train/{key}", value, epoch)
    return metrics


@torch.inference_mode()
def predict_loader(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    max_batches: int | None = None,
) -> tuple[list[dict[str, Tensor]], list[dict[str, Tensor]], list[dict[str, str]]]:
    model.eval()
    predictions: list[dict[str, Tensor]] = []
    ground_truth: list[dict[str, Tensor]] = []
    metadata: list[dict[str, str]] = []
    for batch_index, (images, targets, metas) in enumerate(tqdm(loader, desc="predict", leave=False)):
        if max_batches is not None and batch_index >= max_batches:
            break
        images = [image.to(device, non_blocking=True) for image in images]
        outputs = model(images)
        predictions.extend({key: value.cpu() for key, value in output.items()} for output in outputs)
        ground_truth.extend({key: value.cpu() for key, value in target.items()} for target in targets)
        metadata.extend(metas)
    return predictions, ground_truth, metadata


def compute_map(
    predictions: list[dict[str, Tensor]],
    targets: list[dict[str, Tensor]],
) -> dict[str, float]:
    metric = MeanAveragePrecision(
        box_format="xyxy",
        iou_type="bbox",
        class_metrics=False,
        extended_summary=False,
        max_detection_thresholds=[10, 100, 300],
    )
    metric.update(predictions, targets)
    values = metric.compute()
    result: dict[str, float] = {}
    for key, value in values.items():
        if isinstance(value, Tensor) and value.numel() == 1:
            result[key] = float(value.item())
    return result


def evaluate_loader(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    max_batches: int | None = None,
) -> dict[str, float]:
    predictions, targets, _ = predict_loader(model, loader, device, max_batches=max_batches)
    return compute_map(predictions, targets)


def summarize_by_source(
    predictions: list[dict[str, Tensor]],
    targets: list[dict[str, Tensor]],
    metadata: list[dict[str, str]],
) -> dict[str, dict[str, float]]:
    grouped_predictions: dict[str, list[dict[str, Tensor]]] = defaultdict(list)
    grouped_targets: dict[str, list[dict[str, Tensor]]] = defaultdict(list)
    for prediction, target, meta in zip(predictions, targets, metadata):
        source = meta["source"]
        grouped_predictions[source].append(prediction)
        grouped_targets[source].append(target)
    return {
        source: compute_map(grouped_predictions[source], grouped_targets[source])
        for source in sorted(grouped_predictions)
    }


@torch.inference_mode()
def benchmark_latency(
    model: nn.Module,
    device: torch.device,
    image_size: int = 300,
    warmup: int = 20,
    runs: int = 100,
) -> dict[str, float]:
    if device.type != "cuda":
        return {"fps": float("nan"), "latency_ms": float("nan")}
    model.eval()
    sample = [torch.rand(3, image_size, image_size, device=device)]
    for _ in range(warmup):
        model(sample)
    torch.cuda.synchronize()
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(runs):
        model(sample)
    end.record()
    torch.cuda.synchronize()
    latency_ms = start.elapsed_time(end) / runs
    return {"fps": 1000.0 / latency_ms, "latency_ms": latency_ms}


def count_parameters(model: nn.Module) -> dict[str, int]:
    total = sum(parameter.numel() for parameter in model.parameters())
    trainable = sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)
    return {"total": total, "trainable": trainable}
