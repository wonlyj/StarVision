"""VRSBench conversion, feature caching, and training datasets."""

from __future__ import annotations

from collections import Counter
from pathlib import Path
from typing import Any, Dict, Iterable, Mapping, Optional, Sequence
import hashlib
import json
import logging

import torch
from torch.utils.data import Dataset

from modules.visual_grounding.src.model import encode_text_tokens
from modules.visual_grounding.src.utils import (
    normalize_bbox,
    oriented_corners_to_horizontal,
)


VALID_SPLITS = {"train", "val"}
logger = logging.getLogger(__name__)


def convert_vrsbench_split(
    dataset_root: str | Path,
    split: str,
    output_path: str | Path,
    *,
    max_images: Optional[int] = None,
) -> Dict[str, int]:
    """Convert per-image VRSBench annotations into a JSONL grounding manifest."""
    if split not in VALID_SPLITS:
        raise ValueError(f"split must be one of {sorted(VALID_SPLITS)}")
    root = Path(dataset_root).expanduser().resolve()
    annotation_dir = root / f"Annotations_{split}"
    image_dir = root / f"Images_{split}"
    if not annotation_dir.is_dir():
        raise FileNotFoundError(
            f"VRSBench annotation directory not found: {annotation_dir}"
        )
    if not image_dir.is_dir():
        raise FileNotFoundError(
            f"VRSBench image directory not found: {image_dir}"
        )

    annotation_paths = sorted(annotation_dir.glob("*.json"))
    if max_images is not None:
        if max_images <= 0:
            raise ValueError("max_images must be positive")
        annotation_paths = annotation_paths[:max_images]

    output = Path(output_path).expanduser().resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(output.suffix + ".tmp")
    stats = Counter(
        images=0,
        samples=0,
        skipped_flag=0,
        skipped_invalid=0,
        missing_images=0,
    )

    with temporary.open("w", encoding="utf-8", newline="\n") as handle:
        for annotation_path in annotation_paths:
            annotation = json.loads(
                annotation_path.read_text(encoding="utf-8-sig")
            )
            image_name = str(
                annotation.get("image") or f"{annotation_path.stem}.png"
            )
            image_path = image_dir / image_name
            if not image_path.is_file():
                stats["missing_images"] += 1
                continue
            stats["images"] += 1

            for object_annotation in annotation.get("objects", []):
                if object_annotation.get("flag", False):
                    stats["skipped_flag"] += 1
                    continue
                expression = str(
                    object_annotation.get("referring_sentence", "")
                ).strip()
                try:
                    bbox = _object_bbox(object_annotation)
                except (TypeError, ValueError):
                    stats["skipped_invalid"] += 1
                    continue
                if not expression:
                    stats["skipped_invalid"] += 1
                    continue

                record = {
                    "sample_id": (
                        f"{split}:{annotation_path.stem}:"
                        f"{object_annotation.get('obj_id', stats['samples'])}"
                    ),
                    "image": image_path.relative_to(root).as_posix(),
                    "referring_expression": expression,
                    "bbox": bbox,
                    "is_unique_target": bool(
                        object_annotation.get("is_unique", False)
                    ),
                    "object_class": str(
                        object_annotation.get("obj_cls", "")
                    ),
                }
                handle.write(
                    json.dumps(record, ensure_ascii=False) + "\n"
                )
                stats["samples"] += 1

    temporary.replace(output)
    return dict(stats)


def load_manifest(
    manifest_path: str | Path,
    *,
    max_samples: Optional[int] = None,
) -> list[Dict[str, Any]]:
    """Load and minimally validate one JSONL manifest."""
    path = Path(manifest_path).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(f"Grounding manifest not found: {path}")
    records = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            value = json.loads(line)
            if not isinstance(value, dict):
                raise ValueError(
                    f"Manifest line {line_number} must be an object"
                )
            for required in (
                "sample_id",
                "image",
                "referring_expression",
                "bbox",
                "is_unique_target",
            ):
                if required not in value:
                    raise ValueError(
                        f"Manifest line {line_number} misses '{required}'"
                    )
            value["bbox"] = normalize_bbox(value["bbox"])
            records.append(value)
            if max_samples is not None and len(records) >= max_samples:
                break
    if not records:
        raise ValueError(f"Grounding manifest is empty: {path}")
    return records


def feature_cache_path(
    cache_root: str | Path,
    relative_image_path: str,
) -> Path:
    """Return a collision-safe cache path for one dataset-relative image."""
    digest = hashlib.sha1(
        relative_image_path.replace("\\", "/").encode("utf-8")
    ).hexdigest()
    stem = Path(relative_image_path).stem[:48]
    return Path(cache_root).expanduser().resolve() / f"{stem}-{digest}.pt"


def cache_visual_features(
    records: Sequence[Mapping[str, Any]],
    *,
    dataset_root: str | Path,
    cache_root: str | Path,
    encoder: Any,
    overwrite: bool = False,
) -> Dict[str, int]:
    """Extract and cache frozen shared-encoder features once per image."""
    root = Path(dataset_root).expanduser().resolve()
    cache = Path(cache_root).expanduser().resolve()
    cache.mkdir(parents=True, exist_ok=True)
    images = list(dict.fromkeys(str(record["image"]) for record in records))
    stats = Counter(images=len(images), encoded=0, reused=0)

    for image_index, relative_image in enumerate(images, start=1):
        target = feature_cache_path(cache, relative_image)
        if target.is_file() and not overwrite:
            stats["reused"] += 1
            continue
        encoded = encoder.encode(str(root / relative_image))
        features = encoded.get("features")
        grid_size = encoded.get("grid_size")
        if not isinstance(features, torch.Tensor) or features.ndim != 2:
            raise ValueError(
                "Shared encoder must return [tokens, feature_dim] features"
            )
        if (
            not isinstance(grid_size, (tuple, list))
            or len(grid_size) != 2
            or int(grid_size[0]) * int(grid_size[1]) != features.shape[0]
        ):
            raise ValueError(
                "Shared encoder grid_size does not match visual tokens"
            )
        payload = {
            "features": features.detach().to(
                device="cpu",
                dtype=torch.float16,
            ),
            "grid_size": (int(grid_size[0]), int(grid_size[1])),
            "feature_dim": int(features.shape[-1]),
            "source_feature_dim": int(
                encoded.get("source_feature_dim", features.shape[-1])
            ),
        }
        temporary = target.with_suffix(".tmp")
        torch.save(payload, temporary)
        temporary.replace(target)
        stats["encoded"] += 1
        if image_index % 100 == 0 or image_index == len(images):
            logger.info(
                "Visual feature cache progress: %d/%d "
                "(encoded=%d, reused=%d)",
                image_index,
                len(images),
                stats["encoded"],
                stats["reused"],
            )
    return dict(stats)


class GroundingFeatureDataset(Dataset):
    """Grounding samples backed by cached frozen visual features."""

    def __init__(
        self,
        manifest_path: str | Path,
        *,
        cache_root: str | Path,
        text_vocabulary_size: int,
        max_text_tokens: int,
        max_samples: Optional[int] = None,
    ) -> None:
        self.records = load_manifest(
            manifest_path,
            max_samples=max_samples,
        )
        self.cache_root = Path(cache_root).expanduser().resolve()
        self.text_vocabulary_size = int(text_vocabulary_size)
        self.max_text_tokens = int(max_text_tokens)

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> Dict[str, Any]:
        record = self.records[index]
        cache_path = feature_cache_path(
            self.cache_root,
            record["image"],
        )
        if not cache_path.is_file():
            raise FileNotFoundError(
                f"Visual feature cache missing: {cache_path}. "
                "Run prepare_data.py or train.py without --skip-cache-build."
            )
        payload = torch.load(
            cache_path,
            map_location="cpu",
            weights_only=True,
        )
        features = payload.get("features")
        grid_size = payload.get("grid_size")
        if not isinstance(features, torch.Tensor) or features.ndim != 2:
            raise ValueError(f"Invalid feature cache: {cache_path}")
        return {
            "sample_id": record["sample_id"],
            "features": features.float(),
            "grid_size": (int(grid_size[0]), int(grid_size[1])),
            "text_token_ids": encode_text_tokens(
                record["referring_expression"],
                vocabulary_size=self.text_vocabulary_size,
                max_tokens=self.max_text_tokens,
            ).squeeze(0),
            "bbox": torch.tensor(record["bbox"], dtype=torch.float32),
            "is_unique_target": torch.tensor(
                float(record["is_unique_target"]),
                dtype=torch.float32,
            ),
        }


def grounding_collate_fn(
    samples: Sequence[Mapping[str, Any]],
) -> Dict[str, Any]:
    """Pad variable visual-token sequences into one training batch."""
    if not samples:
        raise ValueError("Cannot collate an empty batch")
    feature_dim = int(samples[0]["features"].shape[-1])
    max_tokens = max(int(sample["features"].shape[0]) for sample in samples)
    batch_size = len(samples)
    features = torch.zeros(
        batch_size,
        max_tokens,
        feature_dim,
        dtype=torch.float32,
    )
    visual_mask = torch.zeros(
        batch_size,
        max_tokens,
        dtype=torch.bool,
    )
    for index, sample in enumerate(samples):
        sample_features = sample["features"]
        if sample_features.shape[-1] != feature_dim:
            raise ValueError("Feature dimensions differ within one batch")
        token_count = sample_features.shape[0]
        features[index, :token_count] = sample_features
        visual_mask[index, :token_count] = True
    return {
        "sample_ids": [str(sample["sample_id"]) for sample in samples],
        "visual_features": features,
        "visual_mask": visual_mask,
        "grid_sizes": [sample["grid_size"] for sample in samples],
        "text_token_ids": torch.stack([
            sample["text_token_ids"] for sample in samples
        ]),
        "bbox": torch.stack([sample["bbox"] for sample in samples]),
        "is_unique_target": torch.stack([
            sample["is_unique_target"] for sample in samples
        ]),
    }


def _object_bbox(annotation: Mapping[str, Any]) -> list[float]:
    corners = annotation.get("obj_corner")
    if isinstance(corners, Sequence) and len(corners) == 8:
        return oriented_corners_to_horizontal(corners)
    coordinates = annotation.get("obj_coord")
    if isinstance(coordinates, Sequence) and len(coordinates) == 4:
        return normalize_bbox(coordinates)
    raise ValueError("Object annotation has no valid bbox")
