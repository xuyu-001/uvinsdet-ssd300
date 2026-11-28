from __future__ import annotations

import csv
import random
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import torch
from PIL import Image, ImageOps
from torch.utils.data import Dataset
from torchvision.transforms import ColorJitter, GaussianBlur
from torchvision.transforms import functional as TF


def row_matches_split(row: dict[str, str], split: str) -> bool:
    """Match named splits, '+' combinations, or official_* split aliases."""
    if split.startswith("official_"):
        return row.get("official_split", "") == split.removeprefix("official_")
    selected = {part.strip() for part in split.split("+") if part.strip()}
    return row["split"] in selected


@dataclass(frozen=True)
class Sample:
    image: torch.Tensor
    target: dict[str, torch.Tensor]
    meta: dict[str, str]


def random_iou_crop(
    image: Image.Image,
    boxes: torch.Tensor,
    labels: torch.Tensor,
    rng: random.Random,
    probability: float,
    min_scale: float,
    min_visible_fraction: float,
) -> tuple[Image.Image, torch.Tensor, torch.Tensor]:
    if probability <= 0 or rng.random() >= probability:
        return image, boxes, labels
    width, height = image.size
    if boxes.numel() == 0:
        scale = rng.uniform(min_scale, 1.0)
        crop_width = max(1, int(width * scale))
        crop_height = max(1, int(height * scale))
        x0 = rng.randint(0, width - crop_width)
        y0 = rng.randint(0, height - crop_height)
        return image.crop((x0, y0, x0 + crop_width, y0 + crop_height)), boxes, labels

    original_areas = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
    for _ in range(10):
        scale = rng.uniform(min_scale, 1.0)
        aspect = rng.uniform(0.8, 1.25)
        crop_width = min(width, max(1, int(width * scale * aspect)))
        crop_height = min(height, max(1, int(height * scale / aspect)))
        x0 = rng.randint(0, width - crop_width)
        y0 = rng.randint(0, height - crop_height)
        x1, y1 = x0 + crop_width, y0 + crop_height

        intersection_x1 = torch.clamp(boxes[:, 0], min=x0)
        intersection_y1 = torch.clamp(boxes[:, 1], min=y0)
        intersection_x2 = torch.clamp(boxes[:, 2], max=x1)
        intersection_y2 = torch.clamp(boxes[:, 3], max=y1)
        intersection_areas = (intersection_x2 - intersection_x1).clamp(min=0) * (
            intersection_y2 - intersection_y1
        ).clamp(min=0)
        visible_fractions = intersection_areas / original_areas.clamp(min=1e-6)
        keep = visible_fractions >= 0.25
        if not bool(keep.any()):
            continue
        total_visible = float(intersection_areas[keep].sum() / original_areas.sum())
        if total_visible < min_visible_fraction:
            continue

        cropped_boxes = boxes[keep].clone()
        cropped_boxes[:, [0, 2]] -= x0
        cropped_boxes[:, [1, 3]] -= y0
        cropped_boxes[:, 0].clamp_(min=0, max=crop_width)
        cropped_boxes[:, 1].clamp_(min=0, max=crop_height)
        cropped_boxes[:, 2].clamp_(min=0, max=crop_width)
        cropped_boxes[:, 3].clamp_(min=0, max=crop_height)
        valid = (cropped_boxes[:, 2] > cropped_boxes[:, 0]) & (
            cropped_boxes[:, 3] > cropped_boxes[:, 1]
        )
        return (
            image.crop((x0, y0, x1, y1)),
            cropped_boxes[valid],
            labels[keep][valid],
        )
    return image, boxes, labels


def read_voc_objects(xml_path: Path) -> tuple[list[str], list[list[float]], tuple[int, int]]:
    root = ET.parse(xml_path).getroot()
    names: list[str] = []
    boxes: list[list[float]] = []
    for obj in root.findall("object"):
        name_node = obj.find("name")
        box_node = obj.find("bndbox")
        if name_node is None or box_node is None:
            continue
        values = {}
        for key in ("xmin", "ymin", "xmax", "ymax"):
            node = box_node.find(key)
            if node is None or node.text is None:
                values = {}
                break
            values[key] = float(node.text)
        if len(values) != 4:
            continue
        names.append(name_node.text.strip().lower() if name_node.text else "")
        boxes.append([values["xmin"], values["ymin"], values["xmax"], values["ymax"]])
    size = root.find("size")
    if size is None:
        width = height = 0
    else:
        width = int(size.findtext("width", "0"))
        height = int(size.findtext("height", "0"))
    return names, boxes, (width, height)


class CPLIDDataset(Dataset):
    def __init__(
        self,
        manifest: str | Path,
        dataset_root: str | Path,
        split: str,
        class_mode: str = "multi",
        augment: bool = False,
        horizontal_flip: float = 0.5,
        color_jitter: float = 0.2,
        gaussian_blur: float = 0.1,
        random_iou_crop: float = 0.0,
        crop_min_scale: float = 0.65,
        crop_min_visible_fraction: float = 0.65,
        seed: int = 42,
    ) -> None:
        if class_mode not in {"multi", "insulator"}:
            raise ValueError("class_mode must be 'multi' or 'insulator'")
        self.dataset_root = Path(dataset_root)
        self.class_mode = class_mode
        self.augment = augment
        self.horizontal_flip = horizontal_flip
        self.random_iou_crop = random_iou_crop
        self.crop_min_scale = crop_min_scale
        self.crop_min_visible_fraction = crop_min_visible_fraction
        self.seed = seed
        self.epoch = 0
        self.photometric: list[Callable[..., Any]] = []
        if color_jitter > 0:
            self.photometric.append(
                ColorJitter(
                    brightness=color_jitter,
                    contrast=color_jitter,
                    saturation=color_jitter * 0.5,
                    hue=min(0.05, color_jitter * 0.1),
                )
            )
        if gaussian_blur > 0:
            self.photometric.append(GaussianBlur(kernel_size=3, sigma=(0.1, 1.2)))

        with Path(manifest).open("r", encoding="utf-8", newline="") as handle:
            rows = list(csv.DictReader(handle))
        self.rows = [row for row in rows if row_matches_split(row, split)]
        if not self.rows:
            raise ValueError(f"No rows for split={split!r} in {manifest}")

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch

    def __len__(self) -> int:
        return len(self.rows)

    def _load_labels(self, row: dict[str, str]) -> tuple[torch.Tensor, torch.Tensor]:
        names: list[str] = []
        boxes: list[list[float]] = []
        for column in ("label_insulator", "label_defect"):
            relative = row.get(column, "").strip()
            if not relative:
                continue
            names_part, boxes_part, _ = read_voc_objects(self.dataset_root / relative)
            names.extend(names_part)
            boxes.extend(boxes_part)

        label_map = {"insulator": 1, "defect": 2}
        kept_names: list[str] = []
        kept_boxes: list[list[float]] = []
        for name, box in zip(names, boxes):
            if name not in label_map:
                continue
            if self.class_mode == "insulator" and name != "insulator":
                continue
            kept_names.append(name)
            kept_boxes.append(box)

        if kept_boxes:
            box_tensor = torch.tensor(kept_boxes, dtype=torch.float32)
            label_tensor = torch.tensor([label_map[name] for name in kept_names], dtype=torch.int64)
        else:
            box_tensor = torch.zeros((0, 4), dtype=torch.float32)
            label_tensor = torch.zeros((0,), dtype=torch.int64)
        return box_tensor, label_tensor

    def __getitem__(self, index: int) -> Sample:
        row = self.rows[index]
        image_path = self.dataset_root / row["image"]
        with Image.open(image_path) as source:
            image = source.convert("RGB")
        boxes, labels = self._load_labels(row)

        if self.augment:
            rng = random.Random(self.seed + self.epoch * 100_003 + index)
            image, boxes, labels = random_iou_crop(
                image,
                boxes,
                labels,
                rng,
                self.random_iou_crop,
                self.crop_min_scale,
                self.crop_min_visible_fraction,
            )
            if rng.random() < self.horizontal_flip:
                width = image.width
                image = ImageOps.mirror(image)
                if boxes.numel():
                    x1 = boxes[:, 0].clone()
                    boxes[:, 0] = width - boxes[:, 2]
                    boxes[:, 2] = width - x1
            for transform in self.photometric:
                image = transform(image)

        image_tensor = TF.pil_to_tensor(image).float().div_(255.0)
        target = {"boxes": boxes, "labels": labels}
        meta = {
            "image": row["image"],
            "source": row["source"],
            "split": row["split"],
        }
        return Sample(image_tensor, target, meta)


class YOLODataset(Dataset):
    def __init__(
        self,
        manifest: str | Path,
        dataset_root: str | Path,
        split: str,
        num_classes: int = 2,
        augment: bool = False,
        horizontal_flip: float = 0.5,
        color_jitter: float = 0.2,
        gaussian_blur: float = 0.1,
        random_iou_crop: float = 0.0,
        crop_min_scale: float = 0.65,
        crop_min_visible_fraction: float = 0.65,
        seed: int = 42,
    ) -> None:
        self.dataset_root = Path(dataset_root)
        self.num_classes = num_classes
        self.augment = augment
        self.horizontal_flip = horizontal_flip
        self.random_iou_crop = random_iou_crop
        self.crop_min_scale = crop_min_scale
        self.crop_min_visible_fraction = crop_min_visible_fraction
        self.seed = seed
        self.epoch = 0
        self.photometric: list[Callable[..., Any]] = []
        if color_jitter > 0:
            self.photometric.append(
                ColorJitter(
                    brightness=color_jitter,
                    contrast=color_jitter,
                    saturation=color_jitter * 0.5,
                    hue=min(0.05, color_jitter * 0.1),
                )
            )
        if gaussian_blur > 0:
            self.photometric.append(GaussianBlur(kernel_size=3, sigma=(0.1, 1.2)))

        with Path(manifest).open("r", encoding="utf-8", newline="") as handle:
            rows = list(csv.DictReader(handle))
        self.rows = [row for row in rows if row_matches_split(row, split)]
        if not self.rows:
            raise ValueError(f"No rows for split={split!r} in {manifest}")

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch

    def __len__(self) -> int:
        return len(self.rows)

    def _load_labels(self, row: dict[str, str]) -> tuple[torch.Tensor, torch.Tensor]:
        label_path = self.dataset_root / row["label"]
        if not label_path.exists():
            raise FileNotFoundError(f"Missing YOLO label: {label_path}")
        boxes: list[list[float]] = []
        labels: list[int] = []
        width = float(row["width"])
        height = float(row["height"])
        for line in label_path.read_text(encoding="utf-8").splitlines():
            parts = line.split()
            if len(parts) != 5:
                continue
            class_id = int(parts[0])
            if class_id < 0 or class_id >= self.num_classes:
                continue
            cx, cy, box_width, box_height = (float(value) for value in parts[1:])
            x1 = max(0.0, min(width, (cx - box_width / 2) * width))
            y1 = max(0.0, min(height, (cy - box_height / 2) * height))
            x2 = max(0.0, min(width, (cx + box_width / 2) * width))
            y2 = max(0.0, min(height, (cy + box_height / 2) * height))
            if x2 <= x1 or y2 <= y1:
                continue
            boxes.append([x1, y1, x2, y2])
            labels.append(class_id + 1)
        if boxes:
            return (
                torch.tensor(boxes, dtype=torch.float32),
                torch.tensor(labels, dtype=torch.int64),
            )
        return (
            torch.zeros((0, 4), dtype=torch.float32),
            torch.zeros((0,), dtype=torch.int64),
        )

    def __getitem__(self, index: int) -> Sample:
        row = self.rows[index]
        image_path = self.dataset_root / row["image"]
        with Image.open(image_path) as source:
            image = source.convert("RGB")
        boxes, labels = self._load_labels(row)

        if self.augment:
            rng = random.Random(self.seed + self.epoch * 100_003 + index)
            image, boxes, labels = random_iou_crop(
                image,
                boxes,
                labels,
                rng,
                self.random_iou_crop,
                self.crop_min_scale,
                self.crop_min_visible_fraction,
            )
            if rng.random() < self.horizontal_flip:
                width = image.width
                image = ImageOps.mirror(image)
                if boxes.numel():
                    x1 = boxes[:, 0].clone()
                    boxes[:, 0] = width - boxes[:, 2]
                    boxes[:, 2] = width - x1
            for transform in self.photometric:
                image = transform(image)

        image_tensor = TF.pil_to_tensor(image).float().div_(255.0)
        target = {"boxes": boxes, "labels": labels}
        meta = {
            "image": row["image"],
            "source": row.get("source", "uvinsdet"),
            "split": row["split"],
        }
        return Sample(image_tensor, target, meta)


def detection_collate(batch: list[Sample]) -> tuple[list[torch.Tensor], list[dict[str, torch.Tensor]], list[dict[str, str]]]:
    images = [item.image for item in batch]
    targets = [item.target for item in batch]
    metas = [item.meta for item in batch]
    return images, targets, metas


def mixup_detection_batch(
    images: list[torch.Tensor],
    targets: list[dict[str, torch.Tensor]],
    alpha: float,
    rng: random.Random,
) -> tuple[list[torch.Tensor], list[dict[str, torch.Tensor]]]:
    if len(images) < 2 or alpha <= 0:
        return images, targets
    lam = rng.betavariate(alpha, alpha)
    order = list(range(len(images)))
    rng.shuffle(order)
    mixed_images = []
    mixed_targets = []
    for image, target, other_index in zip(images, targets, order):
        other = images[other_index]
        other_target = targets[other_index]
        mixed_images.append(lam * image + (1.0 - lam) * other)
        mixed_targets.append(
            {
                "boxes": torch.cat((target["boxes"], other_target["boxes"]), dim=0),
                "labels": torch.cat((target["labels"], other_target["labels"]), dim=0),
            }
        )
    return mixed_images, mixed_targets


def cutmix_detection_batch(
    images: list[torch.Tensor],
    targets: list[dict[str, torch.Tensor]],
    alpha: float,
    rng: random.Random,
) -> tuple[list[torch.Tensor], list[dict[str, torch.Tensor]]]:
    if len(images) < 2 or alpha <= 0:
        return images, targets
    lam = rng.betavariate(alpha, alpha)
    height, width = images[0].shape[-2:]
    cut_ratio = (1.0 - lam) ** 0.5
    cut_width = max(1, int(width * cut_ratio))
    cut_height = max(1, int(height * cut_ratio))
    x0 = rng.randint(0, width - cut_width)
    y0 = rng.randint(0, height - cut_height)
    x1, y1 = x0 + cut_width, y0 + cut_height
    order = list(range(len(images)))
    rng.shuffle(order)
    mixed_images = []
    mixed_targets = []
    for image, target, other_index in zip(images, targets, order):
        other = images[other_index]
        other_target = targets[other_index]
        mixed_image = image.clone()
        mixed_image[:, y0:y1, x0:x1] = other[:, y0:y1, x0:x1]

        source_centers = (target["boxes"][:, :2] + target["boxes"][:, 2:]) / 2
        source_keep = ~(
            (source_centers[:, 0] >= x0)
            & (source_centers[:, 0] < x1)
            & (source_centers[:, 1] >= y0)
            & (source_centers[:, 1] < y1)
        )

        pasted_boxes = other_target["boxes"].clone()
        pasted_boxes[:, 0].clamp_(min=x0, max=x1)
        pasted_boxes[:, 1].clamp_(min=y0, max=y1)
        pasted_boxes[:, 2].clamp_(min=x0, max=x1)
        pasted_boxes[:, 3].clamp_(min=y0, max=y1)
        pasted_keep = (pasted_boxes[:, 2] > pasted_boxes[:, 0]) & (
            pasted_boxes[:, 3] > pasted_boxes[:, 1]
        )
        mixed_images.append(mixed_image)
        mixed_targets.append(
            {
                "boxes": torch.cat(
                    (target["boxes"][source_keep], pasted_boxes[pasted_keep]),
                    dim=0,
                ),
                "labels": torch.cat(
                    (target["labels"][source_keep], other_target["labels"][pasted_keep]),
                    dim=0,
                ),
            }
        )
    return mixed_images, mixed_targets


def filter_dataset_by_source(dataset: Dataset, source: str) -> "SubsetWithRows":
    indices = [i for i, row in enumerate(dataset.rows) if row["source"] == source]  # type: ignore[attr-defined]
    return SubsetWithRows(dataset, indices)


class SubsetWithRows(Dataset):
    def __init__(self, dataset: Dataset, indices: list[int]) -> None:
        self.dataset = dataset
        self.indices = indices

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, index: int) -> Sample:
        return self.dataset[self.indices[index]]  # type: ignore[index]
