"""NWPU-RESISC45 discovery, manifests, and dataset loading."""

from __future__ import annotations

from collections import Counter
from pathlib import Path
from typing import Any, Mapping, Sequence
import json
import random

import numpy as np
import torch
from PIL import Image, ImageOps
from torch.utils.data import Dataset


IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".tif", ".tiff"}
IMAGENET_MEAN = torch.tensor((0.485, 0.456, 0.406)).view(3, 1, 1)
IMAGENET_STD = torch.tensor((0.229, 0.224, 0.225)).view(3, 1, 1)


def discover_nwpu(data_root: str | Path) -> tuple[list[str], dict[str, list[Path]]]:
    root = Path(data_root).expanduser().resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"NWPU-RESISC45 directory not found: {root}")
    by_class: dict[str, list[Path]] = {}
    for directory in sorted(path for path in root.iterdir() if path.is_dir()):
        images = sorted(
            path for path in directory.iterdir()
            if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES
        )
        if images:
            by_class[directory.name] = images
    if len(by_class) < 2:
        raise ValueError("NWPU dataset must contain at least two class directories")
    counts = {len(images) for images in by_class.values()}
    if len(counts) != 1:
        raise ValueError("NWPU class directories must be balanced before splitting")
    return sorted(by_class), by_class


def build_nwpu_manifests(
    data_root: str | Path,
    output_dir: str | Path,
    *,
    train_ratio: float = 0.7,
    val_ratio: float = 0.1,
    seed: int = 42,
) -> dict[str, Path]:
    if not 0 < train_ratio < 1 or not 0 < val_ratio < 1:
        raise ValueError("train_ratio and val_ratio must be in (0, 1)")
    if train_ratio + val_ratio >= 1:
        raise ValueError("train_ratio + val_ratio must be less than 1")
    root = Path(data_root).expanduser().resolve()
    classes, by_class = discover_nwpu(root)
    records: dict[str, list[dict[str, Any]]] = {"train": [], "val": [], "test": []}
    for class_index, class_name in enumerate(classes):
        images = list(by_class[class_name])
        random.Random(f"{seed}:{class_name}").shuffle(images)
        train_count, val_count, _ = compute_split_counts(
            len(images),
            train_ratio=train_ratio,
            val_ratio=val_ratio,
        )
        train_end = train_count
        val_end = train_end + val_count
        partitions = {
            "train": images[:train_end],
            "val": images[train_end:val_end],
            "test": images[val_end:],
        }
        if any(not partition for partition in partitions.values()):
            raise ValueError(f"Class '{class_name}' is too small for the requested split")
        for split, paths in partitions.items():
            for image_path in paths:
                relative = image_path.relative_to(root).as_posix()
                records[split].append({
                    "id": f"nwpu:{relative}",
                    "image": relative,
                    "label": class_name,
                    "class_index": class_index,
                    "split": split,
                })
    target = Path(output_dir).expanduser().resolve()
    target.mkdir(parents=True, exist_ok=True)
    outputs: dict[str, Path] = {}
    for split, rows in records.items():
        rows.sort(key=lambda row: row["id"])
        path = target / f"{split}.jsonl"
        _write_jsonl(path, rows)
        outputs[split] = path
    label_map = target / "label_map.json"
    label_map.write_text(
        json.dumps({"label_map_id": "nwpu-resisc45-v1", "classes": classes}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    outputs["label_map"] = label_map
    return outputs


def compute_split_counts(
    total: int,
    *,
    train_ratio: float,
    val_ratio: float,
) -> tuple[int, int, int]:
    """Convert ratios to stable per-class counts without binary-float truncation."""
    train = int(round(total * train_ratio))
    val = int(round(total * val_ratio))
    test = total - train - val
    if min(train, val, test) <= 0:
        raise ValueError("Each per-class split must contain at least one image")
    return train, val, test


def load_manifest(path: str | Path) -> list[dict[str, Any]]:
    rows = []
    with Path(path).open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if line.strip():
                row = json.loads(line)
                if not isinstance(row, dict):
                    raise ValueError(f"Manifest line {line_number} must be an object")
                rows.append(row)
    if not rows:
        raise ValueError(f"Manifest is empty: {path}")
    return rows


def _write_jsonl(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(json.dumps(dict(row), ensure_ascii=False, sort_keys=True) + "\n")


def image_to_tensor(image: Image.Image, size: tuple[int, int]) -> torch.Tensor:
    resized = ImageOps.fit(image.convert("RGB"), (size[1], size[0]), method=Image.Resampling.BILINEAR)
    array = np.asarray(resized, dtype=np.float32).transpose(2, 0, 1) / 255.0
    return (torch.from_numpy(array) - IMAGENET_MEAN) / IMAGENET_STD


class NWPUSceneDataset(Dataset):
    def __init__(
        self,
        records: Sequence[Mapping[str, Any]],
        data_root: str | Path,
        *,
        input_size: tuple[int, int] = (256, 256),
        augment: bool = False,
    ) -> None:
        self.records = [dict(row) for row in records]
        self.data_root = Path(data_root).expanduser().resolve()
        self.input_size = input_size
        self.augment = augment

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        row = self.records[index]
        path = self.data_root / row["image"]
        with Image.open(path) as source:
            image = ImageOps.exif_transpose(source).convert("RGB")
        if self.augment:
            if torch.rand(()) < 0.5:
                image = ImageOps.mirror(image)
            if torch.rand(()) < 0.5:
                image = ImageOps.flip(image)
        return image_to_tensor(image, self.input_size), torch.tensor(int(row["class_index"]), dtype=torch.long)


def summarize_labels(rows: Sequence[Mapping[str, Any]]) -> dict[str, int]:
    return dict(sorted(Counter(str(row["label"]) for row in rows).items()))
