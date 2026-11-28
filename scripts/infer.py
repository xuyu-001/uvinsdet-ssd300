from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch
from PIL import Image, ImageDraw, ImageFont
from torchvision.transforms import functional as TF

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from insulator_ssd.models import build_model  # noqa: E402
from insulator_ssd.utils import load_checkpoint, resolve_device, write_json  # noqa: E402

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
DEFAULT_CHECKPOINT = ROOT / "weights" / "ssd300-seed42.pth"


def collect_images(path: Path) -> list[Path]:
    if path.is_file():
        return [path]
    if not path.is_dir():
        raise FileNotFoundError(f"Input image path does not exist: {path}")
    return sorted(
        item
        for item in path.rglob("*")
        if item.is_file() and item.suffix.lower() in IMAGE_SUFFIXES
    )


def relative_output_path(image_path: Path, input_path: Path, output_path: Path) -> Path:
    if input_path.is_file():
        return output_path if output_path.suffix else output_path / f"{image_path.stem}_pred.jpg"
    return output_path / image_path.relative_to(input_path).with_name(
        f"{image_path.stem}_pred.jpg"
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run improved SSD inference on one image or an image folder"
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=DEFAULT_CHECKPOINT,
    )
    parser.add_argument("--input", type=Path, default=ROOT / "images")
    parser.add_argument("--output", type=Path, default=ROOT / "outputs" / "detections")
    parser.add_argument("--threshold", type=float, default=0.4)
    parser.add_argument("--nms-threshold", type=float, default=0.55)
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()

    image_paths = collect_images(args.input)
    if not image_paths:
        raise ValueError(f"No supported images found under {args.input}")

    device = resolve_device(args.device)
    checkpoint = load_checkpoint(args.checkpoint, map_location=device)
    config = checkpoint["config"]
    class_names = checkpoint["class_names"]
    model = build_model(config["model"], pretrained_backbone_override=False).to(device)
    model.load_state_dict(checkpoint["model"])
    model.nms_thresh = args.nms_threshold
    model.eval()

    font = ImageFont.load_default()
    manifest = []
    for image_path in image_paths:
        with Image.open(image_path) as source:
            image = source.convert("RGB")
        tensor = TF.pil_to_tensor(image).float().div_(255.0).to(device)
        with torch.inference_mode():
            prediction = model([tensor])[0]

        draw = ImageDraw.Draw(image)
        detections = []
        for box, score, label in zip(
            prediction["boxes"],
            prediction["scores"],
            prediction["labels"],
        ):
            confidence = float(score)
            if confidence < args.threshold:
                continue
            class_index = int(label)
            class_name = (
                class_names[class_index]
                if 0 <= class_index < len(class_names)
                else str(class_index)
            )
            x1, y1, x2, y2 = [float(value) for value in box]
            draw.rectangle((x1, y1, x2, y2), outline=(230, 57, 70), width=4)
            text = f"{class_name} {confidence:.3f}"
            text_box = draw.textbbox((x1, y1), text, font=font)
            draw.rectangle(text_box, fill=(230, 57, 70))
            draw.text((x1, y1), text, fill=(255, 255, 255), font=font)
            detections.append(
                {
                    "label": class_name,
                    "score": confidence,
                    "box_xyxy": [x1, y1, x2, y2],
                }
            )

        output_path = relative_output_path(image_path, args.input, args.output)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        image.save(output_path, quality=95)
        json_path = output_path.with_suffix(".json")
        write_json(
            json_path,
            {
                "source": str(image_path),
                "output_image": str(output_path),
                "checkpoint": str(args.checkpoint),
                "threshold": args.threshold,
                "nms_threshold": args.nms_threshold,
                "device": str(device),
                "detections": detections,
            },
        )
        manifest.append(
            {
                "source": str(image_path),
                "image": str(output_path),
                "json": str(json_path),
                "detections": len(detections),
            }
        )
        print(f"{image_path} -> {output_path} ({len(detections)} detections)")

    if args.output.suffix:
        summary_path = args.output.with_suffix(f"{args.output.suffix}.summary.json")
    else:
        summary_path = args.output / "summary.json"
    write_json(
        summary_path,
        {
            "checkpoint": str(args.checkpoint),
            "input": str(args.input),
            "output": str(args.output),
            "device": str(device),
            "threshold": args.threshold,
            "nms_threshold": args.nms_threshold,
            "count": len(manifest),
            "results": manifest,
        },
    )
    print(f"summary -> {summary_path}")


if __name__ == "__main__":
    main()
