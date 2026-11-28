from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from insulator_ssd.data import CPLIDDataset, YOLODataset, detection_collate  # noqa: E402
from insulator_ssd.engine import (  # noqa: E402
    benchmark_latency,
    compute_map,
    count_parameters,
    predict_loader,
    summarize_by_source,
)
from insulator_ssd.models import build_model  # noqa: E402
from insulator_ssd.utils import load_checkpoint, resolve_device, write_json  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate a trained CPLID SSD checkpoint")
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--split", default="test", choices=["train", "val", "test"])
    parser.add_argument("--device", default="auto")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--nms-threshold", type=float)
    parser.add_argument("--score-threshold", type=float)
    parser.add_argument("--detections-per-image", type=int)
    args = parser.parse_args()

    device = resolve_device(args.device)
    checkpoint = load_checkpoint(args.checkpoint, map_location=device)
    config = checkpoint["config"]
    common = {
        "manifest": ROOT / config["dataset"]["manifest"],
        "dataset_root": ROOT / config["dataset"]["root"],
        "split": args.split,
        "augment": False,
        "seed": int(config["seed"]),
    }
    if config["dataset"].get("format", "cplid_voc") == "yolo":
        dataset = YOLODataset(
            num_classes=int(config["dataset"].get("num_classes", config["model"]["num_classes"])),
            **common,
        )
    else:
        dataset = CPLIDDataset(
            class_mode=config["dataset"].get("class_mode", "multi"),
            **common,
        )
    loader = DataLoader(
        dataset,
        batch_size=int(config["eval"]["batch_size"]),
        shuffle=False,
        num_workers=int(config["eval"]["num_workers"]),
        collate_fn=detection_collate,
        pin_memory=device.type == "cuda",
    )
    model = build_model(config["model"], pretrained_backbone_override=False).to(device)
    model.load_state_dict(checkpoint["model"])
    if args.nms_threshold is not None:
        model.nms_thresh = args.nms_threshold
    if args.score_threshold is not None:
        model.score_thresh = args.score_threshold
    if args.detections_per_image is not None:
        model.detections_per_img = args.detections_per_image
    predictions, targets, metadata = predict_loader(model, loader, device)
    result = {
        "checkpoint": str(args.checkpoint),
        "split": args.split,
        "postprocess": {
            "nms_threshold": float(model.nms_thresh),
            "score_threshold": float(model.score_thresh),
            "detections_per_image": int(model.detections_per_img),
        },
        "overall": compute_map(predictions, targets),
        "by_source": summarize_by_source(predictions, targets, metadata),
        "latency": benchmark_latency(model, device, image_size=int(config["dataset"].get("image_size", 300))),
        "parameters": count_parameters(model),
    }
    output = args.output or args.checkpoint.parent / f"metrics_{args.split}.json"
    write_json(output, result)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
