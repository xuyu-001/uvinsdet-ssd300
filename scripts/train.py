from __future__ import annotations

import argparse
import csv
import json
import math
import random
import sys
import time
from pathlib import Path
from typing import Any

import torch
from torch.optim import AdamW, SGD
from torch.optim.lr_scheduler import LambdaLR
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from insulator_ssd.data import (  # noqa: E402
    CPLIDDataset,
    YOLODataset,
    cutmix_detection_batch,
    detection_collate,
    mixup_detection_batch,
)
from insulator_ssd.engine import (  # noqa: E402
    benchmark_latency,
    count_parameters,
    evaluate_loader,
    train_one_epoch,
)
from insulator_ssd.models import build_model  # noqa: E402
from insulator_ssd.utils import (  # noqa: E402
    apply_overrides,
    load_config,
    resolve_device,
    seed_everything,
    write_json,
)


def make_loader(dataset: Any, config: dict[str, Any], training: bool) -> DataLoader:
    section = config["train"] if training else config["eval"]
    workers = int(section.get("num_workers", 0))
    return DataLoader(
        dataset,
        batch_size=int(section["batch_size"]),
        shuffle=training,
        num_workers=workers,
        collate_fn=detection_collate,
        pin_memory=torch.cuda.is_available(),
        persistent_workers=workers > 0,
        drop_last=training and len(dataset) > int(section["batch_size"]),
    )


def build_optimizer(model: torch.nn.Module, config: dict[str, Any]) -> torch.optim.Optimizer:
    backbone_params = []
    head_params = []
    for name, parameter in model.named_parameters():
        if not parameter.requires_grad:
            continue
        if name.startswith("backbone.backbone.") or name.startswith("backbone."):
            backbone_params.append(parameter)
        else:
            head_params.append(parameter)
    groups = [
        {"params": backbone_params, "lr": float(config["train"]["backbone_lr"])},
        {"params": head_params, "lr": float(config["train"]["head_lr"])},
    ]
    optimizer_name = str(config["train"].get("optimizer", "adamw")).lower()
    weight_decay = float(config["train"].get("weight_decay", 0.0001))
    if optimizer_name == "sgd":
        return SGD(groups, momentum=0.9, weight_decay=weight_decay, nesterov=True)
    if optimizer_name == "adamw":
        return AdamW(groups, weight_decay=weight_decay)
    raise ValueError(f"Unsupported optimizer: {optimizer_name}")


def build_scheduler(optimizer: torch.optim.Optimizer, config: dict[str, Any]) -> LambdaLR:
    epochs = max(1, int(config["train"]["epochs"]))
    warmup = max(0, int(config["train"].get("warmup_epochs", 0)))

    def schedule(epoch: int) -> float:
        if warmup and epoch < warmup:
            return (epoch + 1) / warmup
        progress = (epoch - warmup) / max(1, epochs - warmup)
        return 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress)))

    return LambdaLR(optimizer, schedule)


def save_checkpoint(
    path: Path,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: LambdaLR,
    epoch: int,
    best_map: float,
    config: dict[str, Any],
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "epoch": epoch,
            "best_map": best_map,
            "config": config,
            "class_names": config["model"]["class_names"],
            "torch_version": torch.__version__,
        },
        path,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Train and evaluate an improved SSD on UVInsDet")
    parser.add_argument("--config", type=Path, default=ROOT / "configs/uvinsdet_ssd300_final.yaml")
    parser.add_argument("--seed", type=int)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--resume", type=Path)
    parser.add_argument(
        "--init-checkpoint",
        type=Path,
        help="Load model weights only and restart the optimizer/scheduler",
    )
    parser.add_argument("--smoke", action="store_true", help="One epoch, a few batches, no pretrained weights")
    parser.add_argument("--max-train-batches", type=int)
    parser.add_argument("--max-eval-batches", type=int)
    parser.add_argument("--skip-test", action="store_true", help="Skip the final test evaluation during tuning")
    parser.add_argument("--set", dest="overrides", action="append", default=[])
    args = parser.parse_args()

    config = load_config(args.config)
    config = apply_overrides(config, args.overrides)
    if args.seed is not None:
        config["seed"] = args.seed
    if args.smoke:
        config["train"]["epochs"] = 1
        config["train"]["batch_size"] = 2
        config["train"]["num_workers"] = 0
        config["eval"]["batch_size"] = 2
        config["eval"]["num_workers"] = 0
        config["model"]["pretrained_backbone"] = False
        config["model"]["pretrained_detection"] = False
        args.max_train_batches = args.max_train_batches or 2
        args.max_eval_batches = args.max_eval_batches or 1

    seed = int(config["seed"])
    seed_everything(seed, bool(config["train"].get("deterministic", False)))
    device = resolve_device(args.device)
    variant_name = "coco"
    run_name = f"{config['experiment_name']}_{variant_name}_seed{seed}"
    run_dir = ROOT / config["output_dir"] / run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    write_json(run_dir / "config.json", config)

    augmentation = config.get("augmentation", {})
    dataset_format = config["dataset"].get("format", "cplid_voc")

    def create_dataset(split: str, augment: bool):
        common = {
            "manifest": ROOT / config["dataset"]["manifest"],
            "dataset_root": ROOT / config["dataset"]["root"],
            "split": split,
            "seed": seed,
            "augment": augment,
            "horizontal_flip": float(augmentation.get("horizontal_flip", 0.5)),
            "color_jitter": float(augmentation.get("color_jitter", 0.2)),
            "gaussian_blur": float(augmentation.get("gaussian_blur", 0.1)),
            "random_iou_crop": float(augmentation.get("random_iou_crop", 0.0)),
            "crop_min_scale": float(augmentation.get("crop_min_scale", 0.65)),
            "crop_min_visible_fraction": float(augmentation.get("crop_min_visible_fraction", 0.65)),
        }
        if dataset_format == "yolo":
            return YOLODataset(
                num_classes=int(config["dataset"].get("num_classes", config["model"]["num_classes"])),
                **common,
            )
        return CPLIDDataset(
            class_mode=config["dataset"].get("class_mode", "multi"),
            **common,
        )

    train_split = str(config["dataset"].get("train_split", "train"))
    train_dataset = create_dataset(train_split, True)
    val_dataset = create_dataset("val", False)
    test_dataset = create_dataset("test", False)
    train_loader = make_loader(train_dataset, config, training=True)
    val_loader = make_loader(val_dataset, config, training=False)
    test_loader = make_loader(test_dataset, config, training=False)

    model = build_model(config["model"]).to(device)
    if args.resume and args.init_checkpoint:
        raise ValueError("--resume and --init-checkpoint are mutually exclusive")
    if args.init_checkpoint:
        initial_checkpoint = torch.load(args.init_checkpoint, map_location=device, weights_only=False)
        model.load_state_dict(initial_checkpoint["model"])
    optimizer = build_optimizer(model, config)
    scheduler = build_scheduler(optimizer, config)
    scaler = torch.amp.GradScaler(device.type, enabled=bool(config["train"].get("amp", True)) and device.type == "cuda")
    writer = SummaryWriter(run_dir / "tensorboard")
    start_epoch = 0
    best_map = -1.0

    if args.resume:
        checkpoint = torch.load(args.resume, map_location=device, weights_only=False)
        model.load_state_dict(checkpoint["model"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        scheduler.load_state_dict(checkpoint["scheduler"])
        start_epoch = int(checkpoint["epoch"]) + 1
        best_map = float(checkpoint.get("best_map", -1.0))

    history_path = run_dir / "history.csv"
    if not history_path.exists():
        with history_path.open("w", encoding="utf-8", newline="") as handle:
            writer_csv = csv.writer(handle)
            writer_csv.writerow(
                ["epoch", "train_loss", "train_loc", "train_cls", "val_map", "val_map_50", "lr_head", "seconds"]
            )

    patience = int(config["train"].get("early_stopping_patience", 15))
    stale_epochs = 0
    start_time = time.perf_counter()
    mix_rng = random.Random(seed + 7_919)
    mixup_probability = float(augmentation.get("mixup_probability", 0.0))
    cutmix_probability = float(augmentation.get("cutmix_probability", 0.0))
    mixup_alpha = float(augmentation.get("mixup_alpha", 0.2))
    cutmix_alpha = float(augmentation.get("cutmix_alpha", 0.2))
    for epoch in range(start_epoch, int(config["train"]["epochs"])):
        train_dataset.set_epoch(epoch)
        epoch_start = time.perf_counter()

        def mix_collate(batch: list[Any]):
            images, targets, metas = detection_collate(batch)
            draw = mix_rng.random()
            if draw < mixup_probability:
                images, targets = mixup_detection_batch(
                    images,
                    targets,
                    alpha=mixup_alpha,
                    rng=mix_rng,
                )
            elif draw < mixup_probability + cutmix_probability:
                images, targets = cutmix_detection_batch(
                    images,
                    targets,
                    alpha=cutmix_alpha,
                    rng=mix_rng,
                )
            return images, targets, metas

        train_loader.collate_fn = mix_collate
        train_metrics = train_one_epoch(
            model,
            train_loader,
            optimizer,
            scaler,
            device,
            epoch,
            config,
            writer,
            max_batches=args.max_train_batches,
        )
        val_metrics = evaluate_loader(model, val_loader, device, max_batches=args.max_eval_batches)
        scheduler.step()
        val_map = float(val_metrics.get("map", float("nan")))
        val_map_50 = float(val_metrics.get("map_50", float("nan")))
        elapsed = time.perf_counter() - epoch_start
        lr_head = optimizer.param_groups[-1]["lr"]

        writer.add_scalar("val/map", val_map, epoch)
        writer.add_scalar("val/map_50", val_map_50, epoch)
        writer.add_scalar("lr/head", lr_head, epoch)
        with history_path.open("a", encoding="utf-8", newline="") as handle:
            csv.writer(handle).writerow(
                [
                    epoch,
                    train_metrics["loss"],
                    train_metrics["loc_loss"],
                    train_metrics["cls_loss"],
                    val_map,
                    val_map_50,
                    lr_head,
                    elapsed,
                ]
            )
        save_checkpoint(run_dir / "last.pth", model, optimizer, scheduler, epoch, best_map, config)
        if math.isfinite(val_map) and val_map > best_map:
            best_map = val_map
            stale_epochs = 0
            save_checkpoint(run_dir / "best.pth", model, optimizer, scheduler, epoch, best_map, config)
        else:
            stale_epochs += 1
        print(
            f"epoch={epoch:03d} loss={train_metrics['loss']:.4f} "
            f"val_mAP={val_map:.4f} val_mAP50={val_map_50:.4f} lr={lr_head:.2e}"
        )
        if stale_epochs >= patience:
            print(f"Early stopping after {patience} stale epochs")
            break
        if args.smoke:
            break

    checkpoint_name = str(config["eval"].get("checkpoint", "best"))
    if checkpoint_name not in {"best", "last"}:
        raise ValueError("eval.checkpoint must be 'best' or 'last'")
    selected_checkpoint = torch.load(
        run_dir / f"{checkpoint_name}.pth",
        map_location=device,
        weights_only=False,
    )
    model.load_state_dict(selected_checkpoint["model"])
    test_metrics = (
        None
        if args.skip_test
        else evaluate_loader(model, test_loader, device, max_batches=args.max_eval_batches)
    )
    latency = benchmark_latency(model, device, image_size=int(config["dataset"].get("image_size", 300)))
    summary = {
        "run_name": run_name,
        "seed": seed,
        "variant": config["experiment_name"].split("__")[-1],
        "best_val_map": best_map,
        "test": test_metrics,
        "latency": latency,
        "parameters": count_parameters(model),
        "elapsed_seconds": time.perf_counter() - start_time,
        "device": str(device),
        "checkpoint": str(run_dir / f"{checkpoint_name}.pth"),
    }
    write_json(run_dir / "metrics.json", summary)
    writer.close()
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
