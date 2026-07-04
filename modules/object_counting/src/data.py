"""Dataset conversion and loading utilities for object-counting training."""

from __future__ import annotations

from collections import Counter
from pathlib import Path
from typing import Any, Dict, Iterable, Optional, Sequence
import json
import logging
import math

import numpy as np
import torch
from PIL import Image, ImageOps
from torch.utils.data import Dataset

from modules.object_counting.src.model import DEFAULT_CLASS_NAMES
from modules.object_counting.src.utils import normalize_object_type, parse_input_size


logger = logging.getLogger(__name__)


MODULE_ROOT = Path(__file__).resolve().parents[1]
PROJECT_ROOT = Path(__file__).resolve().parents[3]


def convert_vrsbench_split(
    dataset_root: str | Path,
    split: str,
    output_path: str | Path,
    *,
    class_names: Sequence[str] = DEFAULT_CLASS_NAMES,
    max_images: Optional[int] = None,
    include_empty: bool = True,
) -> Dict[str, Any]:
    """
    Convert one VRSBench annotation split to an image-level detection manifest.

    Each JSONL record contains one image and all valid object boxes for that
    image. Bounding boxes are normalized ``xyxy`` coordinates clipped to
    ``[0, 1]``.
    """
    root = Path(dataset_root).expanduser()
    if not root.is_absolute():
        root = (PROJECT_ROOT / root).resolve()
    annotations_dir = root / f"Annotations_{split}"
    images_dir = root / f"Images_{split}"
    if not annotations_dir.is_dir():
        raise FileNotFoundError(f"VRSBench annotations not found: {annotations_dir}")
    if not images_dir.is_dir():
        raise FileNotFoundError(f"VRSBench images not found: {images_dir}")

    output = Path(output_path).expanduser()
    output.parent.mkdir(parents=True, exist_ok=True)

    normalized_class_names = [normalize_object_type(name) for name in class_names]
    annotation_files = sorted(annotations_dir.glob("*.json"))
    if not annotation_files:
        annotation_files = sorted(annotations_dir.rglob("*.json"))
    if max_images is not None:
        annotation_files = annotation_files[: int(max_images)]

    stats: Counter[str] = Counter()
    class_counter: Counter[str] = Counter()
    records: list[Dict[str, Any]] = []

    for annotation_path in annotation_files:
        stats["images_seen"] += 1
        data = json.loads(annotation_path.read_text(encoding="utf-8"))
        image_name = str(data.get("image") or f"{annotation_path.stem}.png")
        image_path = resolve_vrsbench_image_path(root, images_dir, image_name)
        if not image_path.is_file():
            stats["missing_images"] += 1
            continue

        boxes: list[list[float]] = []
        labels: list[int] = []
        object_classes: list[str] = []
        for obj in data.get("objects", []):
            if obj.get("flag"):
                stats["skipped_flag"] += 1
                continue
            obj_cls = normalize_object_type(str(obj.get("obj_cls", "")))
            if obj_cls not in normalized_class_names:
                stats["skipped_unknown_class"] += 1
                continue
            bbox = object_to_hbb(obj)
            if bbox is None:
                stats["skipped_invalid_box"] += 1
                continue
            boxes.append(bbox)
            labels.append(normalized_class_names.index(obj_cls))
            object_classes.append(obj_cls)
            class_counter[obj_cls] += 1

        if boxes or include_empty:
            stats["images_written"] += 1
            stats["objects_written"] += len(boxes)
            records.append({
                "sample_id": f"vrsbench/{split}/{annotation_path.stem}",
                "dataset": "VRSBench",
                "split": split,
                "image": image_path.relative_to(root).as_posix(),
                "width": None,
                "height": None,
                "boxes": boxes,
                "labels": labels,
                "object_classes": object_classes,
                "scores": [1.0 for _ in boxes],
                "is_soft": False,
                "source": "vrsbench_hard_labels",
            })

    with output.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")

    result = {
        "dataset_root": str(root),
        "split": split,
        "manifest": str(output),
        "records": len(records),
        "stats": dict(stats),
        "class_counts": dict(class_counter),
    }
    logger.info("Converted VRSBench %s manifest: %s", split, result)
    return result


def resolve_vrsbench_image_path(
    root: Path,
    images_dir: Path,
    image_name: str,
) -> Path:
    """Resolve VRSBench image paths across flat and one-level nested layouts."""
    image_leaf = Path(image_name).name
    candidates = [
        images_dir / image_leaf,
        images_dir / images_dir.name / image_leaf,
        root / image_name,
    ]
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    return candidates[0]


def object_to_hbb(obj: Dict[str, Any]) -> Optional[list[float]]:
    """Convert one VRSBench object annotation to clipped normalized HBB."""
    raw_corner = obj.get("obj_corner")
    if isinstance(raw_corner, Sequence) and not isinstance(raw_corner, (str, bytes)):
        if len(raw_corner) == 8:
            xs = [float(raw_corner[index]) for index in range(0, 8, 2)]
            ys = [float(raw_corner[index]) for index in range(1, 8, 2)]
            return clip_box([min(xs), min(ys), max(xs), max(ys)])

    raw_coord = obj.get("obj_coord")
    if isinstance(raw_coord, Sequence) and not isinstance(raw_coord, (str, bytes)):
        if len(raw_coord) == 4:
            return clip_box([float(value) for value in raw_coord])
    return None


def clip_box(values: Sequence[float], *, min_size: float = 1e-5) -> Optional[list[float]]:
    """Clip one normalized xyxy box and reject degenerate boxes."""
    if len(values) != 4 or not all(math.isfinite(float(value)) for value in values):
        return None
    x1, y1, x2, y2 = [float(value) for value in values]
    left = min(1.0, max(0.0, min(x1, x2)))
    top = min(1.0, max(0.0, min(y1, y2)))
    right = min(1.0, max(0.0, max(x1, x2)))
    bottom = min(1.0, max(0.0, max(y1, y2)))
    if right - left < min_size or bottom - top < min_size:
        return None
    return [left, top, right, bottom]


def load_manifest(path: str | Path) -> list[Dict[str, Any]]:
    """Load a JSONL detection manifest."""
    manifest = Path(path).expanduser()
    if not manifest.is_file():
        raise FileNotFoundError(f"Detection manifest not found: {manifest}")
    records: list[Dict[str, Any]] = []
    with manifest.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            text = line.strip()
            if not text:
                continue
            try:
                record = json.loads(text)
            except json.JSONDecodeError as error:
                raise ValueError(
                    f"Invalid JSON in manifest {manifest}:{line_number}: {error}"
                ) from error
            records.append(validate_manifest_record(record, manifest, line_number))
    return records


def validate_manifest_record(
    record: Dict[str, Any],
    manifest: Optional[Path] = None,
    line_number: Optional[int] = None,
) -> Dict[str, Any]:
    """Validate and normalize one detection manifest record."""
    location = (
        f"{manifest}:{line_number}" if manifest is not None and line_number else "record"
    )
    if "image" not in record:
        raise ValueError(f"{location} missing required field 'image'")
    boxes = record.get("boxes", [])
    labels = record.get("labels", [])
    scores = record.get("scores", [1.0 for _ in boxes])
    if len(boxes) != len(labels) or len(scores) != len(labels):
        raise ValueError(f"{location} boxes, labels, and scores lengths differ")

    normalized_boxes: list[list[float]] = []
    normalized_labels: list[int] = []
    normalized_scores: list[float] = []
    for box, label, score in zip(boxes, labels, scores):
        clipped = clip_box(box)
        if clipped is None:
            continue
        normalized_boxes.append(clipped)
        normalized_labels.append(int(label))
        normalized_scores.append(min(1.0, max(0.0, float(score))))

    normalized = dict(record)
    normalized["boxes"] = normalized_boxes
    normalized["labels"] = normalized_labels
    normalized["scores"] = normalized_scores
    normalized["is_soft"] = bool(record.get("is_soft", False))
    return normalized


def merge_manifests(
    hard_manifest: str | Path,
    teacher_manifest: Optional[str | Path],
) -> list[Dict[str, Any]]:
    """Load hard labels and optional teacher pseudo labels into one record list."""
    records = load_manifest(hard_manifest)
    if teacher_manifest:
        teacher_records = load_manifest(teacher_manifest)
        for record in teacher_records:
            record["is_soft"] = True
            record.setdefault("source", "teacher_pseudo_labels")
        records.extend(teacher_records)
    return records


class DetectionManifestDataset(Dataset):
    """Torch dataset for image-level detection manifests."""

    def __init__(
        self,
        records: Sequence[Dict[str, Any]],
        *,
        dataset_root: str | Path,
        input_size: int | Sequence[int],
        class_names: Sequence[str] = DEFAULT_CLASS_NAMES,
        max_samples: Optional[int] = None,
    ) -> None:
        self.dataset_root = Path(dataset_root).expanduser()
        if not self.dataset_root.is_absolute():
            self.dataset_root = (PROJECT_ROOT / self.dataset_root).resolve()
        self.input_size = parse_input_size(input_size)
        self.class_names = tuple(class_names)
        selected = list(records)
        if max_samples is not None:
            selected = selected[: int(max_samples)]
        self.records = selected

    def __len__(self) -> int:
        """Return the number of image records."""
        return len(self.records)

    def __getitem__(self, index: int) -> Dict[str, Any]:
        """Load and return one image plus its detection targets."""
        record = self.records[index]
        image_path = self.resolve_image_path(record["image"])
        image, original_size = self.load_image(image_path)
        boxes = torch.tensor(record.get("boxes", []), dtype=torch.float32)
        if boxes.numel() == 0:
            boxes = torch.zeros((0, 4), dtype=torch.float32)
        else:
            boxes = boxes.reshape(-1, 4)
        labels = torch.tensor(record.get("labels", []), dtype=torch.long)
        scores = torch.tensor(record.get("scores", []), dtype=torch.float32)
        if scores.numel() == 0:
            scores = torch.zeros((0,), dtype=torch.float32)
        return {
            "image": image.contiguous(),
            "target": {
                "boxes": boxes.contiguous(),
                "labels": labels.reshape(-1).contiguous(),
                "scores": scores.reshape(-1).contiguous(),
                "is_soft": bool(record.get("is_soft", False)),
                "image": str(image_path),
                "sample_id": record.get("sample_id", str(index)),
                "original_size": original_size,
            },
        }

    def resolve_image_path(self, image_value: str) -> Path:
        """Resolve one manifest image path."""
        image_path = Path(str(image_value)).expanduser()
        if image_path.is_absolute():
            return image_path
        return (self.dataset_root / image_path).resolve()

    def load_image(self, image_path: Path) -> tuple[torch.Tensor, tuple[int, int]]:
        """Read one image as a resized float tensor."""
        if not image_path.is_file():
            raise FileNotFoundError(f"Image not found: {image_path}")
        with Image.open(image_path) as source:
            image = ImageOps.exif_transpose(source).convert("RGB")
            original_size = image.size
            resized = image.resize(
                (self.input_size[1], self.input_size[0]),
                Image.Resampling.BILINEAR,
            )
            array = np.asarray(resized, dtype=np.float32).copy()
        tensor = torch.from_numpy(array).permute(2, 0, 1).contiguous().div_(255.0)
        return tensor.contiguous(), original_size


def detection_collate_fn(batch: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    """Collate variable-length detection targets."""
    images = torch.stack([item["image"].contiguous() for item in batch], dim=0)
    targets = []
    for item in batch:
        target = dict(item["target"])
        target["boxes"] = target["boxes"].reshape(-1, 4).contiguous()
        target["labels"] = target["labels"].reshape(-1).contiguous()
        target["scores"] = target["scores"].reshape(-1).contiguous()
        targets.append(target)
    return {"images": images, "targets": targets}


def default_manifest_path(output_dir: str | Path, split: str) -> Path:
    """Return the default manifest path for a split."""
    return Path(output_dir) / "manifests" / f"vrsbench_{split}_detection.jsonl"
