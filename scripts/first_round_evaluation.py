"""Run reproducible first-round real-weight module evaluations.

The script intentionally keeps weights, datasets, caches, and full prediction
files outside Git.  It writes only compact JSON and Markdown evidence under
``docs/first-round-evaluation`` by default.
"""

from __future__ import annotations

import argparse
import base64
import gc
import hashlib
import io
import json
import math
from pathlib import Path
import platform
import random
import statistics
import subprocess
import sys
import threading
import time
from typing import Any, Callable, Iterable, Mapping, Optional, Sequence

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


MODULE_NAMES = (
    "change_detection",
    "change_captioning",
    "image_captioning",
    "visual_qa",
    "visual_grounding",
    "object_counting",
)
DEFAULT_SAMPLE_LIMITS = {
    "change_detection": 200,
    "change_captioning": 30,
    "image_captioning": 30,
    "visual_qa": 48,
    "visual_grounding": 100,
    "object_counting": 200,
}


class EvaluationError(RuntimeError):
    """Raised for invalid evaluation data or an unusable real module."""


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="StarVision first-round real-weight evaluation"
    )
    parser.add_argument("--module", choices=("all", *MODULE_NAMES), default="all")
    parser.add_argument("--max-samples", type=int)
    parser.add_argument("--sample-examples", type=int, default=8)
    parser.add_argument("--seed", type=int, default=20260710)
    parser.add_argument(
        "--report-dir",
        default="docs/first-round-evaluation",
        help="Small, Git-trackable JSON and Markdown evidence directory.",
    )
    parser.add_argument(
        "--work-dir",
        default=".evaluation-artifacts/first-round",
        help="Ignored directory for temporary prediction files and manifests.",
    )
    parser.add_argument("--dry-run", action="store_true")
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    if args.max_samples is not None and args.max_samples <= 0:
        raise SystemExit("--max-samples must be positive")
    if args.sample_examples <= 0 or args.sample_examples > 10:
        raise SystemExit("--sample-examples must be in [1, 10]")

    names = list(MODULE_NAMES if args.module == "all" else [args.module])
    report_dir = resolve_project_path(args.report_dir)
    work_dir = resolve_project_path(args.work_dir)
    plans = [
        {
            "module": name,
            "sample_limit": args.max_samples or DEFAULT_SAMPLE_LIMITS[name],
            "seed": args.seed,
        }
        for name in names
    ]
    if args.dry_run:
        print(json.dumps({"plans": plans}, ensure_ascii=False, indent=2))
        return 0

    report_dir.mkdir(parents=True, exist_ok=True)
    work_dir.mkdir(parents=True, exist_ok=True)
    environment = collect_environment()
    write_json(report_dir / "environment.json", environment)

    reports = []
    for plan in plans:
        report = evaluate_module(
            plan["module"],
            sample_limit=plan["sample_limit"],
            sample_examples=args.sample_examples,
            seed=args.seed,
            work_dir=work_dir,
            environment=environment,
        )
        reports.append(report)
        write_json(report_dir / f"{plan['module']}.json", report)
        write_sample_markdown(
            report_dir / "samples" / f"{plan['module']}.md",
            report,
        )

    write_summary(report_dir / "summary.md", reports, environment)
    failures = [report["module"] for report in reports if report["status"] != "pass"]
    print(json.dumps({"reports": reports, "failures": failures}, ensure_ascii=False, indent=2))
    return 1 if failures else 0


def evaluate_module(
    module_name: str,
    *,
    sample_limit: int,
    sample_examples: int,
    seed: int,
    work_dir: Path,
    environment: Mapping[str, Any],
) -> dict[str, Any]:
    """Evaluate one module in isolation and always return a report object."""
    started = time.perf_counter()
    try:
        records = select_records(
            load_records(module_name),
            sample_limit,
            seed,
            stratify=module_name == "visual_qa",
        )
        if not records:
            raise EvaluationError("no usable evaluation records were found")
        config = module_config(module_name)
        module = build_module(module_name, config)
        report = run_module_records(
            module_name,
            module,
            records,
            work_dir=work_dir,
            sample_examples=sample_examples,
            environment=environment,
            config=config,
        )
        report["wall_time_s"] = round(time.perf_counter() - started, 3)
        return report
    except Exception as error:
        return {
            "module": module_name,
            "status": "blocked",
            "error_type": type(error).__name__,
            "error": str(error),
            "wall_time_s": round(time.perf_counter() - started, 3),
        }
    finally:
        release_runtime()


def module_config(module_name: str) -> dict[str, Any]:
    from configs.loader import build_module_configs, load_config

    config = build_module_configs(load_config())[module_name]
    # VRSBench public evaluation references are English. These overrides are
    # evaluation-only and do not change the production-facing default language.
    if module_name in {"change_captioning", "image_captioning", "visual_qa"}:
        config["language"] = "en"
    config["mock_mode"] = False
    return config


def build_module(module_name: str, config: Mapping[str, Any]) -> Any:
    classes: dict[str, Callable[[dict[str, Any]], Any]] = {
        "change_detection": _change_detection_class(),
        "change_captioning": _change_captioning_class(),
        "image_captioning": _image_captioning_class(),
        "visual_qa": _visual_qa_class(),
        "visual_grounding": _visual_grounding_class(),
        "object_counting": _object_counting_class(),
    }
    return classes[module_name](dict(config))


def _change_detection_class() -> Any:
    from modules.change_detection.src.module import ChangeDetectionModule

    return ChangeDetectionModule


def _change_captioning_class() -> Any:
    from modules.change_captioning.src.module import ChangeCaptioningModule

    return ChangeCaptioningModule


def _image_captioning_class() -> Any:
    from modules.image_captioning.src.module import ImageCaptioningModule

    return ImageCaptioningModule


def _visual_qa_class() -> Any:
    from modules.visual_qa.src.module import VisualQAModule

    return VisualQAModule


def _visual_grounding_class() -> Any:
    from modules.visual_grounding.src.module import VisualGroundingModule

    return VisualGroundingModule


def _object_counting_class() -> Any:
    from modules.object_counting.src.module import ObjectCountingModule

    return ObjectCountingModule


def load_records(module_name: str) -> list[dict[str, Any]]:
    loaders = {
        "change_detection": load_change_detection_records,
        "change_captioning": load_change_captioning_records,
        "image_captioning": load_image_captioning_records,
        "visual_qa": load_visual_qa_records,
        "visual_grounding": load_visual_grounding_records,
        "object_counting": load_object_counting_records,
    }
    return loaders[module_name]()


def load_change_detection_records() -> list[dict[str, Any]]:
    from modules.change_detection.src.dataset import scan_levir_folders

    root = PROJECT_ROOT / "datasets" / "LEVIR-MCI" / "LEVIR-MCI-dataset" / "images" / "val"
    records = scan_levir_folders(root)
    return [
        {
            "id": item["id"],
            "inputs": {
                "image_t1": item["image_t1"],
                "image_t2": item["image_t2"],
                "return_mask_image": True,
            },
            "target_mask": item["mask"],
            "dataset": "LEVIR-MCI",
            "split": "val",
        }
        for item in records
    ]


def load_change_captioning_records() -> list[dict[str, Any]]:
    root = PROJECT_ROOT / "datasets" / "Levir-CC-dataset"
    payload = json.loads((root / "LevirCCcaptions.json").read_text(encoding="utf-8"))
    records = []
    for item in payload.get("images", []):
        if item.get("split") != "test":
            continue
        filename = str(item.get("filename", ""))
        before = root / "images" / "test" / "A" / filename
        after = root / "images" / "test" / "B" / filename
        references = [str(row.get("raw", "")).strip() for row in item.get("sentences", [])]
        if before.is_file() and after.is_file() and references:
            records.append({
                "id": filename,
                "inputs": {"image_t1": str(before), "image_t2": str(after)},
                "references": references,
                "dataset": "Levir-CC",
                "split": "test",
            })
    return records


def load_image_captioning_records() -> list[dict[str, Any]]:
    root = PROJECT_ROOT / "datasets" / "VRSBench"
    rows = load_json(root / "VRSBench_EVAL_Cap.json")
    return [
        {
            "id": f"cap:{row['question_id']}",
            "inputs": {"image": str(resolve_vrs_image(root, str(row["image_id"])))},
            "references": [str(row["ground_truth"])],
            "dataset": "VRSBench",
            "split": "eval_caption",
        }
        for row in rows
        if resolve_vrs_image(root, str(row["image_id"])).is_file()
    ]


def load_visual_qa_records() -> list[dict[str, Any]]:
    root = PROJECT_ROOT / "datasets" / "VRSBench"
    rows = load_json(root / "VRSBench_EVAL_vqa.json")
    return [
        {
            "id": f"vqa:{row['question_id']}:{row['image_id']}",
            "inputs": {
                "image": str(resolve_vrs_image(root, str(row["image_id"]))),
                "question": str(row["question"]),
            },
            "answer": str(row["ground_truth"]),
            "question_type": str(row.get("type", "scene")),
            "dataset": "VRSBench",
            "split": "eval_vqa",
        }
        for row in rows
        if resolve_vrs_image(root, str(row["image_id"])).is_file()
    ]


def load_visual_grounding_records() -> list[dict[str, Any]]:
    root = PROJECT_ROOT / "datasets" / "VRSBench"
    from modules.object_counting.src.data import object_to_hbb

    records = []
    for path in sorted((root / "Annotations_val").glob("*.json")):
        item = load_json(path)
        image = resolve_vrs_image(root, str(item.get("image") or f"{path.stem}.png"))
        for obj in item.get("objects", []):
            bbox = object_to_hbb(obj)
            expression = str(obj.get("referring_sentence", "")).strip()
            if obj.get("flag") or bbox is None or not expression or not image.is_file():
                continue
            records.append({
                "id": f"grounding:{path.stem}:{obj.get('obj_id', len(records))}",
                "inputs": {"image": str(image), "referring_expression": expression},
                "bbox": bbox,
                "is_unique_target": bool(obj.get("is_unique", False)),
                "object_class": str(obj.get("obj_cls", "")),
                "dataset": "VRSBench",
                "split": "val",
            })
    return records


def load_object_counting_records() -> list[dict[str, Any]]:
    root = PROJECT_ROOT / "datasets" / "VRSBench"
    from modules.object_counting.src.data import object_to_hbb
    from modules.object_counting.src.utils import normalize_object_type

    records = []
    for path in sorted((root / "Annotations_val").glob("*.json")):
        item = load_json(path)
        image = resolve_vrs_image(root, str(item.get("image") or f"{path.stem}.png"))
        grouped: dict[str, list[list[float]]] = {}
        for obj in item.get("objects", []):
            bbox = object_to_hbb(obj)
            name = normalize_object_type(str(obj.get("obj_cls", "")))
            if obj.get("flag") or bbox is None or not name:
                continue
            grouped.setdefault(name, []).append(bbox)
        for name, boxes in grouped.items():
            if image.is_file():
                records.append({
                    "id": f"counting:{path.stem}:{name}",
                    "inputs": {"image": str(image), "object_type": name},
                    "boxes": boxes,
                    "object_type": name,
                    "dataset": "VRSBench",
                    "split": "val",
                })
    return records


def run_module_records(
    module_name: str,
    module: Any,
    records: Sequence[Mapping[str, Any]],
    *,
    work_dir: Path,
    sample_examples: int,
    environment: Mapping[str, Any],
    config: Mapping[str, Any],
) -> dict[str, Any]:
    import torch

    monitor = GpuMonitor()
    monitor.start()
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
    results = []
    failures = []
    timings = []
    try:
        for record in records:
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            started = time.perf_counter()
            result = module(dict(record["inputs"]))
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            elapsed_ms = (time.perf_counter() - started) * 1000.0
            timings.append(elapsed_ms)
            if result.get("status") != "success":
                failures.append({"id": record["id"], "error": result.get("error")})
                continue
            results.append({"record": dict(record), "result": result, "elapsed_ms": elapsed_ms})
    finally:
        monitor.stop()

    if not results:
        raise EvaluationError(f"all {len(records)} real inference calls failed: {failures[:2]}")
    metrics = aggregate_metrics(module_name, results, work_dir)
    examples = [sample_pair(module_name, item) for item in results[:sample_examples]]
    return {
        "module": module_name,
        "status": "pass" if not failures else "partial",
        "dataset": results[0]["record"]["dataset"],
        "split": results[0]["record"]["split"],
        "data": {
            "evaluated_samples": len(results),
            "requested_samples": len(records),
            "failed_samples": len(failures),
        },
        "weights": weight_metadata(config),
        "environment": {
            "python": environment["python"],
            "torch": environment["torch"],
            "cuda": environment["cuda"],
            "gpu": environment["gpu"],
        },
        "metrics": metrics,
        "performance": timing_summary(timings),
        "resources": gpu_resources(monitor.samples),
        "failures": failures[:20],
        "sample_pairs": examples,
    }


def aggregate_metrics(
    module_name: str,
    results: Sequence[Mapping[str, Any]],
    work_dir: Path,
) -> dict[str, Any]:
    if module_name == "change_detection":
        return segmentation_metrics(results)
    if module_name == "change_captioning":
        return caption_metrics(results, change=True)
    if module_name == "image_captioning":
        return caption_metrics(results, change=False)
    if module_name == "visual_qa":
        return vqa_metrics(results)
    if module_name == "visual_grounding":
        return grounding_metrics(results)
    if module_name == "object_counting":
        return counting_metrics(results)
    raise EvaluationError(f"unsupported module '{module_name}'")


def segmentation_metrics(results: Sequence[Mapping[str, Any]]) -> dict[str, float]:
    from PIL import Image

    confusion = np.zeros((3, 3), dtype=np.int64)
    for item in results:
        encoded = item["result"]["change_mask_data"].get("mask_base64")
        if not encoded:
            raise EvaluationError("change detection did not return mask_base64")
        predicted = np.asarray(Image.open(io.BytesIO(base64.b64decode(encoded))).convert("L"))
        target = np.asarray(Image.open(item["record"]["target_mask"]).convert("L"))
        if predicted.shape != target.shape:
            target = np.asarray(Image.fromarray(target).resize(predicted.shape[::-1], Image.Resampling.NEAREST))
        if int(target.max()) > 2:
            target = (target > 0).astype(np.uint8)
        predicted = np.clip(predicted, 0, 2).astype(np.int64)
        target = np.clip(target, 0, 2).astype(np.int64)
        confusion += np.bincount(3 * target.reshape(-1) + predicted.reshape(-1), minlength=9).reshape(3, 3)
    ious = []
    output: dict[str, float] = {}
    for index, label in enumerate(("background", "road", "building")):
        tp = float(confusion[index, index])
        denom = float(confusion[index, :].sum() + confusion[:, index].sum() - tp)
        value = tp / denom if denom else 1.0
        output[f"iou_{label}"] = round(value, 6)
        ious.append(value)
    tp = float(confusion[1:, 1:].sum())
    fp = float(confusion[:, 1:].sum() - tp)
    fn = float(confusion[1:, :].sum() - tp)
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    output.update({
        "miou": round(sum(ious) / len(ious), 6),
        "precision_change": round(precision, 6),
        "recall_change": round(recall, 6),
        "f1_change": round(2 * precision * recall / (precision + recall), 6) if precision + recall else 0.0,
    })
    return output


def caption_metrics(results: Sequence[Mapping[str, Any]], *, change: bool) -> dict[str, Any]:
    if change:
        from modules.change_captioning.scripts.evaluate import (
            best_bleu_4, best_cider_like, best_overlap_f1, best_rouge_l,
        )
        cider_name = "cider_d"
    else:
        from modules.image_captioning.scripts.evaluate import (
            best_bleu_4, best_cider_like, best_overlap_f1, best_rouge_l,
        )
        cider_name = "cider"
    pairs = [(item["result"]["caption"], item["record"]["references"]) for item in results]
    output: dict[str, Any] = {
        "bleu_4": round(mean(best_bleu_4(prediction, references) for prediction, references in pairs), 6),
        "meteor": round(mean(best_overlap_f1(prediction, references) for prediction, references in pairs), 6),
        "rouge_l": round(mean(best_rouge_l(prediction, references) for prediction, references in pairs), 6),
        cider_name: round(mean(best_cider_like(prediction, references) for prediction, references in pairs), 6),
    }
    if not change:
        output["chair"] = None
        output["chair_status"] = "not_computable: VRSBench caption references do not provide the object vocabulary required by CHAIR"
    return output


def vqa_metrics(results: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    from modules.visual_qa.src.utils import normalize_answer

    grouped: dict[str, list[bool]] = {}
    correct = 0
    for item in results:
        expected = normalize_answer(item["record"]["answer"])
        actual = normalize_answer(item["result"]["answer"])
        matched = actual == expected
        correct += int(matched)
        grouped.setdefault(item["record"]["question_type"], []).append(matched)
    return {
        "accuracy": round(correct / len(results), 6),
        "accuracy_by_type": {
            key: round(sum(values) / len(values), 6)
            for key, values in sorted(grouped.items())
        },
        "refusal_accuracy": None,
        "refusal_status": "not_computable: VRSBench_EVAL_vqa.json has no refusal labels",
    }


def grounding_metrics(results: Sequence[Mapping[str, Any]]) -> dict[str, float]:
    ious = []
    unique_matches = []
    for item in results:
        iou = box_iou(item["result"]["bbox"], item["record"]["bbox"])
        ious.append(iou)
        unique_matches.append(bool(item["result"].get("is_unique_target", False)) == bool(item["record"]["is_unique_target"]))
    return {
        "acc_at_0.5": round(sum(iou >= 0.5 for iou in ious) / len(ious), 6),
        "acc_at_0.7": round(sum(iou >= 0.7 for iou in ious) / len(ious), 6),
        "mean_iou": round(mean(ious), 6),
        "uniqueness_accuracy": round(sum(unique_matches) / len(unique_matches), 6),
    }


def counting_metrics(results: Sequence[Mapping[str, Any]]) -> dict[str, float]:
    errors = []
    exact = 0
    tp = fp = fn = 0
    for item in results:
        target_boxes = item["record"]["boxes"]
        prediction_boxes = [entry["bbox"] for entry in item["result"].get("detection_details", [])]
        predicted_count = int(item["result"]["count"])
        target_count = len(target_boxes)
        errors.append(predicted_count - target_count)
        exact += int(predicted_count == target_count)
        matched_tp, unmatched_predictions, unmatched_targets = match_boxes(prediction_boxes, target_boxes)
        tp += matched_tp
        fp += unmatched_predictions
        fn += unmatched_targets
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    return {
        "accuracy": round(exact / len(results), 6),
        "mae": round(mean(abs(value) for value in errors), 6),
        "rmse": round(math.sqrt(mean(value * value for value in errors)), 6),
        "precision": round(precision, 6),
        "recall": round(recall, 6),
        "f1": round(2 * precision * recall / (precision + recall), 6) if precision + recall else 0.0,
    }


def sample_pair(module_name: str, item: Mapping[str, Any]) -> dict[str, Any]:
    record = item["record"]
    result = item["result"]
    base = {"id": record["id"], "inference_time_ms": round(item["elapsed_ms"], 3)}
    if module_name == "change_detection":
        prediction = dict(result["change_mask_data"])
        prediction.pop("mask_base64", None)
        return {**base, "image_t1": relative_path(record["inputs"]["image_t1"]), "image_t2": relative_path(record["inputs"]["image_t2"]), "ground_truth_mask": relative_path(record["target_mask"]), "prediction": prediction, "prediction_mask_available": True}
    if module_name in {"change_captioning", "image_captioning"}:
        return {**base, "input": {key: relative_path(value) for key, value in record["inputs"].items()}, "ground_truth": record["references"], "prediction": result["caption"]}
    if module_name == "visual_qa":
        return {**base, "image": relative_path(record["inputs"]["image"]), "question": record["inputs"]["question"], "ground_truth": record["answer"], "prediction": result["answer"], "question_type": record["question_type"]}
    if module_name == "visual_grounding":
        return {**base, "image": relative_path(record["inputs"]["image"]), "referring_expression": record["inputs"]["referring_expression"], "ground_truth_bbox": record["bbox"], "prediction_bbox": result["bbox"], "iou": round(box_iou(result["bbox"], record["bbox"]), 6)}
    return {**base, "image": relative_path(record["inputs"]["image"]), "object_type": record["object_type"], "ground_truth_count": len(record["boxes"]), "prediction_count": result["count"], "ground_truth_boxes": record["boxes"], "prediction_boxes": [entry["bbox"] for entry in result.get("detection_details", [])]}


def select_records(
    records: Sequence[Mapping[str, Any]],
    limit: int,
    seed: int,
    *,
    stratify: bool,
) -> list[dict[str, Any]]:
    ordered = [dict(item) for item in records]
    if len(ordered) <= limit:
        return ordered
    rng = random.Random(seed)
    if not stratify:
        return [ordered[index] for index in sorted(rng.sample(range(len(ordered)), limit))]
    by_type: dict[str, list[dict[str, Any]]] = {}
    for item in ordered:
        by_type.setdefault(str(item.get("question_type", "other")), []).append(item)
    selected = []
    keys = sorted(by_type)
    if limit < len(keys):
        keys = sorted(rng.sample(keys, limit))
    for key in keys:
        candidates = by_type[key]
        take = min(8, len(candidates), max(1, limit // len(keys)))
        selected.extend(rng.sample(candidates, take))
        if len(selected) >= limit:
            return selected[:limit]
    remaining = [item for item in ordered if item not in selected]
    selected.extend(rng.sample(remaining, min(limit - len(selected), len(remaining))))
    return selected[:limit]


def collect_environment() -> dict[str, Any]:
    import torch
    import transformers

    return {
        "python": sys.version.split()[0],
        "executable": sys.executable,
        "platform": platform.platform(),
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "cuda": torch.version.cuda,
        "cuda_available": torch.cuda.is_available(),
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "gpu_memory_bytes": torch.cuda.get_device_properties(0).total_memory if torch.cuda.is_available() else 0,
    }


class GpuMonitor:
    def __init__(self) -> None:
        self.samples: list[dict[str, float]] = []
        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None

    def start(self) -> None:
        self._stop_event.clear()
        self.sample()
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
        self._thread = None
        self.sample()

    def _loop(self) -> None:
        while not self._stop_event.wait(0.5):
            self.sample()

    def sample(self) -> None:
        try:
            output = subprocess.check_output(
                ["nvidia-smi", "--query-gpu=utilization.gpu,memory.used,power.draw", "--format=csv,noheader,nounits"],
                text=True,
                stderr=subprocess.DEVNULL,
            ).splitlines()[0]
            utilization, memory, power = [float(value.strip()) for value in output.split(",")]
            self.samples.append({"utilization_percent": utilization, "memory_used_mib": memory, "power_draw_w": power})
        except (OSError, subprocess.SubprocessError, ValueError, IndexError):
            return


def gpu_resources(samples: Sequence[Mapping[str, float]]) -> dict[str, Any]:
    import torch

    result: dict[str, Any] = {
        "cuda_peak_allocated_mib": round(torch.cuda.max_memory_allocated() / 1024**2, 3) if torch.cuda.is_available() else 0.0,
        "cuda_peak_reserved_mib": round(torch.cuda.max_memory_reserved() / 1024**2, 3) if torch.cuda.is_available() else 0.0,
        "nvidia_smi_samples": len(samples),
    }
    if samples:
        for key in ("utilization_percent", "memory_used_mib", "power_draw_w"):
            result[f"nvidia_smi_max_{key}"] = max(item[key] for item in samples)
    return result


def weight_metadata(config: Mapping[str, Any]) -> dict[str, Any]:
    path_value = config.get("checkpoint") or config.get("adapter_path")
    if not path_value:
        return {"status": "missing_configuration"}
    path = Path(str(path_value))
    files = [path] if path.is_file() else sorted(path.glob("adapter_model.*"))
    return {
        "configured_path": relative_path(path),
        "files": [
            {"path": relative_path(file), "bytes": file.stat().st_size, "sha256": sha256(file)}
            for file in files if file.is_file()
        ],
    }


def timing_summary(values: Sequence[float]) -> dict[str, float]:
    if not values:
        return {}
    ordered = sorted(values)
    p95_index = max(0, math.ceil(len(ordered) * 0.95) - 1)
    total_s = sum(values) / 1000.0
    return {
        "samples": len(values),
        "total_inference_s": round(total_s, 3),
        "mean_inference_ms": round(mean(values), 3),
        "median_inference_ms": round(statistics.median(values), 3),
        "p95_inference_ms": round(ordered[p95_index], 3),
        "throughput_samples_per_s": round(len(values) / total_s, 6) if total_s else 0.0,
    }


def box_iou(left: Sequence[float], right: Sequence[float]) -> float:
    x1 = max(float(left[0]), float(right[0]))
    y1 = max(float(left[1]), float(right[1]))
    x2 = min(float(left[2]), float(right[2]))
    y2 = min(float(left[3]), float(right[3]))
    intersection = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    left_area = max(0.0, float(left[2]) - float(left[0])) * max(0.0, float(left[3]) - float(left[1]))
    right_area = max(0.0, float(right[2]) - float(right[0])) * max(0.0, float(right[3]) - float(right[1]))
    union = left_area + right_area - intersection
    return intersection / union if union else 0.0


def match_boxes(predicted: Sequence[Sequence[float]], target: Sequence[Sequence[float]]) -> tuple[int, int, int]:
    remaining = set(range(len(target)))
    matches = 0
    for prediction in predicted:
        candidate = max(remaining, key=lambda index: box_iou(prediction, target[index]), default=None)
        if candidate is not None and box_iou(prediction, target[candidate]) >= 0.5:
            remaining.remove(candidate)
            matches += 1
    return matches, len(predicted) - matches, len(target) - matches


def resolve_vrs_image(root: Path, image_name: str) -> Path:
    name = Path(image_name).name
    for folder in (root / "Images_val", root / "Images_train"):
        candidate = folder / name
        if candidate.is_file():
            return candidate
    return root / name


def load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8-sig"))


def resolve_project_path(value: str) -> Path:
    path = Path(value).expanduser()
    return (PROJECT_ROOT / path).resolve() if not path.is_absolute() else path.resolve()


def relative_path(value: str | Path) -> str:
    path = Path(value).resolve()
    try:
        return path.relative_to(PROJECT_ROOT).as_posix()
    except ValueError:
        return str(path)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def mean(values: Iterable[float]) -> float:
    values = list(values)
    return sum(values) / len(values) if values else 0.0


def write_json(path: Path, value: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def write_sample_markdown(path: Path, report: Mapping[str, Any]) -> None:
    lines = [f"# {report['module']} 真实推理样本对", ""]
    if report.get("status") == "blocked":
        lines.extend([f"阻断原因：`{report.get('error_type')}` - {report.get('error')}", ""])
    else:
        lines.append("以下样本均来自本次真实权重推理；图像路径相对项目根目录。")
        lines.append("")
        for index, sample in enumerate(report.get("sample_pairs", []), start=1):
            lines.extend([f"## 样本 {index}: `{sample['id']}`", "", "```json", json.dumps(sample, ensure_ascii=False, indent=2), "```", ""])
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")


def write_summary(path: Path, reports: Sequence[Mapping[str, Any]], environment: Mapping[str, Any]) -> None:
    lines = ["# 第一轮真实权重模块测评汇总", "", "## 环境", "", f"- Python: `{environment['python']}`", f"- PyTorch: `{environment['torch']}`", f"- CUDA: `{environment['cuda']}`", f"- GPU: `{environment['gpu']}`", "", "## 模块结果", "", "| 模块 | 状态 | 样本数 | 主要指标 |", "| --- | --- | ---: | --- |"]
    for report in reports:
        count = report.get("data", {}).get("evaluated_samples", 0)
        metrics = report.get("metrics", {})
        compact = "; ".join(f"{key}={value}" for key, value in list(metrics.items())[:4])
        lines.append(f"| `{report['module']}` | {report['status']} | {count} | {compact or report.get('error', '')} |")
    lines.append("")
    lines.append("详细指标、资源记录和真实推理样本对见同目录 JSON 与 `samples/`。")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def release_runtime() -> None:
    try:
        from shared.mllm_runtime import clear_shared_mllm_runtimes

        clear_shared_mllm_runtimes()
    except Exception:
        pass
    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except ImportError:
        pass


if __name__ == "__main__":
    raise SystemExit(main())
