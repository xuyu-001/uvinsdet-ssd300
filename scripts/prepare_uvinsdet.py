from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
import statistics
import sys
from dataclasses import dataclass
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from insulator_ssd.utils import write_json  # noqa: E402


@dataclass
class Record:
    image: Path
    label: Path
    material_label: Path
    official_split: str
    width: int
    height: int
    boxes: list[tuple[float, float, float, float]]
    material: str
    sha256: str


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(1 << 20):
            digest.update(chunk)
    return digest.hexdigest()


def parse_yolo_label(path: Path, width: int, height: int) -> tuple[list[tuple[float, float, float, float]], str]:
    boxes: list[tuple[float, float, float, float]] = []
    material = "negative"
    if not path.exists():
        raise FileNotFoundError(f"Missing label: {path}")
    for line in path.read_text(encoding="utf-8").splitlines():
        parts = line.split()
        if len(parts) != 5:
            continue
        class_id = int(parts[0])
        if class_id == 0:
            material = "glass"
        elif class_id == 1:
            material = "porcelain"
        cx, cy, normalized_width, normalized_height = (float(value) for value in parts[1:])
        x1 = max(0.0, (cx - normalized_width / 2) * width)
        y1 = max(0.0, (cy - normalized_height / 2) * height)
        x2 = min(float(width), (cx + normalized_width / 2) * width)
        y2 = min(float(height), (cy + normalized_height / 2) * height)
        if x2 > x1 and y2 > y1:
            boxes.append((x1, y1, x2, y2))
    return boxes, material


def collect_records(root: Path) -> list[Record]:
    records: list[Record] = []
    for official_split in ("train", "test"):
        image_dir = root / "data" / "images" / official_split
        label_dir = root / "data" / "labels" / official_split
        material_dir = root / "data" / "labels_2class" / official_split
        images = sorted(image_dir.glob("*.jpg"))
        for image_path in images:
            with Image.open(image_path) as image:
                width, height = image.size
            if (width, height) != (1280, 720):
                raise ValueError(f"Unexpected image size {width}x{height}: {image_path}")
            boxes, material = parse_yolo_label(material_dir / f"{image_path.stem}.txt", width, height)
            records.append(
                Record(
                    image=image_path,
                    label=label_dir / f"{image_path.stem}.txt",
                    material_label=material_dir / f"{image_path.stem}.txt",
                    official_split=official_split,
                    width=width,
                    height=height,
                    boxes=boxes,
                    material=material,
                    sha256=sha256_file(image_path),
                )
            )
    return records


def assign_split(records: list[Record], seed: int) -> dict[Path, str]:
    assignments: dict[Path, str] = {}
    rng = random.Random(seed)
    official_train = [record for record in records if record.official_split == "train"]
    official_test = [record for record in records if record.official_split == "test"]
    for record in official_test:
        assignments[record.image] = "test"

    strata: dict[str, list[Record]] = {}
    for record in official_train:
        strata.setdefault(record.material, []).append(record)
    for material in sorted(strata):
        subset = strata[material]
        groups: dict[str, list[Record]] = {}
        for record in subset:
            groups.setdefault(record.sha256, []).append(record)
        grouped = list(groups.values())
        rng.shuffle(grouped)
        target_val = max(1, round(len(subset) * 0.20)) if len(subset) > 1 else 0
        val_count = 0
        for group in grouped:
            if val_count < target_val:
                split = "val"
                val_count += len(group)
            else:
                split = "train"
            for record in group:
                assignments[record.image] = split
    return assignments


def quantile(values: list[float], fraction: float) -> float:
    ordered = sorted(values)
    index = min(len(ordered) - 1, max(0, round(fraction * (len(ordered) - 1))))
    return ordered[index]


def calibrate_anchors(records: list[Record], assignments: dict[Path, str]) -> dict[str, object]:
    sizes: list[float] = []
    ratios: list[float] = []
    for record in records:
        if assignments[record.image] != "train":
            continue
        for x1, y1, x2, y2 in record.boxes:
            width = (x2 - x1) / record.width
            height = (y2 - y1) / record.height
            sizes.append((width * height) ** 0.5)
            ratios.append(width / height)
    scales = [quantile(sizes, q) for q in (0.05, 0.15, 0.30, 0.45, 0.60, 0.75, 0.95)]
    median_ratio = quantile(ratios, 0.50)
    ratios_by_level = [
        [round(quantile(ratios, 0.25), 2), round(median_ratio, 2), round(quantile(ratios, 0.75), 2)]
        for _ in range(4)
    ] + [[round(median_ratio, 2)], [round(median_ratio, 2)]]
    return {
        "source": "UVInsDet official train split only",
        "scales": [round(value, 4) for value in scales],
        "aspect_ratios": ratios_by_level,
        "observed": {
            "box_count": len(sizes),
            "normalized_size_quantiles": {
                str(q): round(quantile(sizes, q), 6) for q in (0.05, 0.25, 0.50, 0.75, 0.95)
            },
            "aspect_ratio_quantiles": {
                str(q): round(quantile(ratios, q), 6) for q in (0.05, 0.25, 0.50, 0.75, 0.95)
            },
        },
    }


def build_stats(records: list[Record], assignments: dict[Path, str]) -> dict[str, object]:
    by_split: dict[str, dict[str, int]] = {}
    by_material: dict[str, int] = {}
    by_split_material: dict[str, dict[str, int]] = {}
    areas: list[float] = []
    ratios: list[float] = []
    for record in records:
        split = assignments[record.image]
        split_row = by_split.setdefault(split, {"images": 0, "boxes": 0, "negatives": 0})
        split_row["images"] += 1
        split_row["negatives"] += not record.boxes
        split_material = by_split_material.setdefault(split, {})
        split_material[record.material] = split_material.get(record.material, 0) + 1
        by_material[record.material] = by_material.get(record.material, 0) + 1
        split_row["boxes"] += len(record.boxes)
        for x1, y1, x2, y2 in record.boxes:
            width = (x2 - x1) / record.width
            height = (y2 - y1) / record.height
            areas.append(width * height)
            ratios.append(width / height)
    duplicate_groups: dict[str, list[Record]] = {}
    for record in records:
        duplicate_groups.setdefault(record.sha256, []).append(record)
    duplicate_groups = {key: value for key, value in duplicate_groups.items() if len(value) > 1}
    return {
        "images": len(records),
        "boxes": sum(len(record.boxes) for record in records),
        "by_split": by_split,
        "image_material": by_material,
        "by_split_material": by_split_material,
        "normalized_box_area": {
            "min": min(areas),
            "median": statistics.median(areas),
            "mean": statistics.fmean(areas),
            "p90": quantile(areas, 0.90),
            "max": max(areas),
        },
        "aspect_ratio_width_over_height": {
            "min": min(ratios),
            "median": statistics.median(ratios),
            "mean": statistics.fmean(ratios),
            "p90": quantile(ratios, 0.90),
            "max": max(ratios),
        },
        "small_instance_ratio": sum(area <= (32 / 300) ** 2 for area in areas) / len(areas),
        "duplicate_image_count": len(records) - len({record.sha256 for record in records}),
        "duplicate_groups": [
            {
                "sha256": key,
                "images": [record.image.relative_to(record.image.parents[3]).as_posix() for record in group],
                "splits": sorted({assignments[record.image] for record in group}),
            }
            for key, group in duplicate_groups.items()
        ],
        "cross_split_duplicate_groups": sum(
            len({assignments[record.image] for record in group}) > 1 for group in duplicate_groups.values()
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare UVInsDet manifest and fixed SSD splits")
    parser.add_argument("--root", type=Path, default=ROOT / "data/raw/uvinsdet")
    parser.add_argument("--output", type=Path, default=ROOT / "data/processed/uvinsdet")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    records = collect_records(args.root)
    if len(records) != 591:
        raise ValueError(f"Expected 591 images, found {len(records)}")
    if sum(len(record.boxes) for record in records) != 1415:
        raise ValueError("Expected 1415 insulator boxes")
    assignments = assign_split(records, args.seed)
    args.output.mkdir(parents=True, exist_ok=True)
    relative_root = args.root
    with (args.output / "manifest.csv").open("w", encoding="utf-8", newline="") as handle:
        fields = [
            "image",
            "label",
            "split",
            "source",
            "official_split",
            "material",
            "width",
            "height",
            "n_boxes",
            "sha256",
        ]
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for record in records:
            writer.writerow(
                {
                    "image": record.image.relative_to(relative_root).as_posix(),
                    "label": record.label.relative_to(relative_root).as_posix(),
                    "split": assignments[record.image],
                    "source": "uvinsdet",
                    "official_split": record.official_split,
                    "material": record.material,
                    "width": record.width,
                    "height": record.height,
                    "n_boxes": len(record.boxes),
                    "sha256": record.sha256,
                }
            )
    stats = build_stats(records, assignments)
    anchors = calibrate_anchors(records, assignments)
    write_json(args.output / "stats.json", stats)
    write_json(args.output / "anchor_calibration.json", anchors)
    write_json(
        args.output / "split_report.json",
        {
            "seed": args.seed,
            "policy": "official test held out; official train split into 80/20 train/val by material and SHA256 group",
            "stats": stats,
        },
    )
    print(json.dumps(stats, ensure_ascii=False, indent=2))
    print(f"manifest: {args.output / 'manifest.csv'}")


if __name__ == "__main__":
    main()
