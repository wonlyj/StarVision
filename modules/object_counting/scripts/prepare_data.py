"""Prepare object-counting detection manifests and optional teacher labels."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Optional, Sequence
import argparse
import json
import sys

import yaml


PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from modules.object_counting.src.data import (
    convert_vrsbench_split,
    default_manifest_path,
    load_manifest,
)
from modules.object_counting.src.model import DEFAULT_CLASS_NAMES
from modules.object_counting.src.training import resolve_path
from modules.object_counting.src.utils import normalize_object_type


MODULE_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = MODULE_ROOT / "configs" / "default.yaml"


def build_parser() -> argparse.ArgumentParser:
    """Build the data preparation parser."""
    parser = argparse.ArgumentParser(
        description="Prepare VRSBench detection data for object counting"
    )
    parser.add_argument("--config", default=str(DEFAULT_CONFIG))
    parser.add_argument("--data-root")
    parser.add_argument("--output-dir")
    parser.add_argument("--split", choices=["train", "val", "all"], default="all")
    parser.add_argument("--max-images", type=int)
    parser.add_argument("--rebuild", action="store_true")
    parser.add_argument("--teacher-backend", choices=["none", "ultralytics_obb"], default="none")
    parser.add_argument("--teacher-checkpoint")
    parser.add_argument("--teacher-source-manifest")
    parser.add_argument("--teacher-output")
    parser.add_argument("--teacher-confidence", type=float, default=0.25)
    parser.add_argument("--dry-run", action="store_true")
    return parser


def _load_yaml(path_value: str) -> Dict[str, Any]:
    path = Path(path_value).expanduser()
    if not path.is_file():
        raise FileNotFoundError(f"Config not found: {path}")
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    if not isinstance(data, dict):
        raise ValueError("Config root must be an object")
    return data


def main(argv: Optional[Sequence[str]] = None) -> int:
    """Prepare manifests and optional teacher pseudo labels."""
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        config = _load_yaml(args.config)
        data_root = args.data_root or config.get("data", {}).get(
            "vrsbench_path",
            "datasets/VRSBench",
        )
        output_dir = args.output_dir or config.get("training", {}).get(
            "output_dir",
            "modules/object_counting/outputs",
        )
        class_names = tuple(config.get("class_names", DEFAULT_CLASS_NAMES))
        splits = ["train", "val"] if args.split == "all" else [args.split]
        plan = {
            "module": "object_counting",
            "action": "prepare_data",
            "data_root": data_root,
            "output_dir": output_dir,
            "splits": splits,
            "teacher_backend": args.teacher_backend,
            "teacher_checkpoint": args.teacher_checkpoint,
            "dry_run": bool(args.dry_run),
        }
        if args.dry_run:
            print(json.dumps(plan, ensure_ascii=False, indent=2))
            return 0

        output_root = resolve_path(output_dir)
        results = []
        for split in splits:
            manifest_path = default_manifest_path(output_root, split)
            if args.rebuild or not manifest_path.is_file():
                results.append(convert_vrsbench_split(
                    data_root,
                    split,
                    manifest_path,
                    class_names=class_names,
                    max_images=args.max_images,
                ))
            else:
                results.append({
                    "split": split,
                    "manifest": str(manifest_path),
                    "status": "exists",
                })

        teacher_result = None
        if args.teacher_backend != "none":
            if args.teacher_backend == "ultralytics_obb":
                source_manifest = args.teacher_source_manifest or str(
                    default_manifest_path(output_root, "train")
                )
                teacher_output = args.teacher_output or str(
                    output_root / "teacher_pseudo_labels" / "train_ultralytics_obb.jsonl"
                )
                teacher_result = generate_ultralytics_teacher_manifest(
                    data_root=data_root,
                    source_manifest=source_manifest,
                    output_manifest=teacher_output,
                    teacher_checkpoint=args.teacher_checkpoint,
                    class_names=class_names,
                    confidence_threshold=float(args.teacher_confidence),
                )
        print(json.dumps({
            "module": "object_counting",
            "manifests": results,
            "teacher": teacher_result,
        }, ensure_ascii=False, indent=2))
        return 0
    except (OSError, ValueError, RuntimeError, ImportError, yaml.YAMLError) as error:
        print(f"[object_counting prepare_data] {error}", file=sys.stderr)
        return 2


def generate_ultralytics_teacher_manifest(
    *,
    data_root: str | Path,
    source_manifest: str | Path,
    output_manifest: str | Path,
    teacher_checkpoint: Optional[str],
    class_names: Sequence[str],
    confidence_threshold: float,
) -> Dict[str, Any]:
    """
    Generate teacher pseudo labels with an optional Ultralytics OBB detector.

    The function imports Ultralytics only when explicitly requested so normal
    project tests and supervised training do not depend on that package.
    """
    if not teacher_checkpoint:
        raise ValueError("--teacher-checkpoint is required for ultralytics_obb")
    try:
        from ultralytics import YOLO
    except ImportError as error:
        raise ImportError(
            "Ultralytics is required only for --teacher-backend ultralytics_obb"
        ) from error

    dataset_root = resolve_path(data_root)
    records = load_manifest(source_manifest)
    output_path = resolve_path(output_manifest)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    class_lookup = [normalize_object_type(name) for name in class_names]
    teacher = YOLO(str(resolve_path(teacher_checkpoint)))

    written = 0
    boxes_written = 0
    with output_path.open("w", encoding="utf-8") as handle:
        for record in records:
            image_path = dataset_root / record["image"]
            result = teacher.predict(
                source=str(image_path),
                conf=confidence_threshold,
                verbose=False,
            )[0]
            image_height, image_width = result.orig_shape[:2]
            detections = _extract_ultralytics_boxes(
                result,
                image_width=image_width,
                image_height=image_height,
                teacher_names=getattr(teacher, "names", {}),
                class_lookup=class_lookup,
            )
            pseudo = {
                "sample_id": f"teacher/{record.get('sample_id', image_path.stem)}",
                "dataset": record.get("dataset", "VRSBench"),
                "split": record.get("split", "train"),
                "image": record["image"],
                "boxes": [item["box"] for item in detections],
                "labels": [item["label"] for item in detections],
                "scores": [item["score"] for item in detections],
                "object_classes": [class_names[item["label"]] for item in detections],
                "is_soft": True,
                "source": "ultralytics_obb_teacher",
            }
            handle.write(json.dumps(pseudo, ensure_ascii=False) + "\n")
            written += 1
            boxes_written += len(detections)
    return {
        "backend": "ultralytics_obb",
        "source_manifest": str(source_manifest),
        "output_manifest": str(output_path),
        "records": written,
        "boxes": boxes_written,
    }


def _extract_ultralytics_boxes(
    result: Any,
    *,
    image_width: int,
    image_height: int,
    teacher_names: Any,
    class_lookup: Sequence[str],
) -> list[Dict[str, Any]]:
    """Extract normalized HBB pseudo boxes from an Ultralytics result."""
    boxes_object = getattr(result, "obb", None)
    if boxes_object is None or len(boxes_object) == 0:
        boxes_object = getattr(result, "boxes", None)
    if boxes_object is None or len(boxes_object) == 0:
        return []

    xyxy = getattr(boxes_object, "xyxy", None)
    cls = getattr(boxes_object, "cls", None)
    conf = getattr(boxes_object, "conf", None)
    if xyxy is None or cls is None or conf is None:
        return []

    detections: list[Dict[str, Any]] = []
    for box_tensor, class_tensor, score_tensor in zip(xyxy.cpu(), cls.cpu(), conf.cpu()):
        teacher_label = int(class_tensor.item())
        teacher_name = _teacher_name(teacher_names, teacher_label)
        normalized_name = normalize_object_type(teacher_name)
        if normalized_name not in class_lookup:
            continue
        label = class_lookup.index(normalized_name)
        x1, y1, x2, y2 = [float(value) for value in box_tensor.tolist()]
        box = [
            max(0.0, min(1.0, x1 / max(1, image_width))),
            max(0.0, min(1.0, y1 / max(1, image_height))),
            max(0.0, min(1.0, x2 / max(1, image_width))),
            max(0.0, min(1.0, y2 / max(1, image_height))),
        ]
        if box[2] <= box[0] or box[3] <= box[1]:
            continue
        detections.append({
            "box": box,
            "label": label,
            "score": float(score_tensor.item()),
        })
    return detections


def _teacher_name(teacher_names: Any, label: int) -> str:
    """Resolve one teacher class id to a class name."""
    if isinstance(teacher_names, dict):
        return str(teacher_names.get(label, label))
    if isinstance(teacher_names, Sequence) and not isinstance(teacher_names, (str, bytes)):
        if 0 <= label < len(teacher_names):
            return str(teacher_names[label])
    return str(label)


if __name__ == "__main__":
    raise SystemExit(main())
