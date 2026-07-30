"""Run reproducible change-detection candidate evaluations locally."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
import gc
import hashlib
import json
from pathlib import Path
import re
import time
from typing import Any

import numpy as np

from scripts.first_round_evaluation import (
    GpuMonitor,
    collect_environment,
    gpu_resources,
    timing_summary,
)


@dataclass(frozen=True)
class CandidateSpec:
    """A named checkpoint participating in a local comparison."""

    name: str
    checkpoint: Path


@dataclass(frozen=True)
class LocalEvaluationConfig:
    """Paths and fixed measurement settings for a local candidate comparison."""

    data_root: Path
    report_dir: Path
    work_dir: Path
    device: str = "cuda"
    input_size: tuple[int, int] = (256, 256)
    confidence_threshold: float = 0.5
    expected_samples: int = 1333
    repetitions: int = 2


@dataclass(frozen=True)
class CandidateRunContext:
    """All immutable inputs for one candidate repetition."""

    candidate: CandidateSpec
    manifest_path: Path
    output_dir: Path
    config: LocalEvaluationConfig
    environment: dict[str, Any]
    manifest: dict[str, Any]


@dataclass
class InferenceEvidence:
    """Measured outputs produced by one candidate inference pass."""

    predictions: list[np.ndarray]
    references: list[np.ndarray]
    prediction_rows: list[dict[str, Any]]
    timings_ms: list[float]
    wall_time_s: float
    resources: dict[str, Any]


def build_local_evaluation_plan(
    config: LocalEvaluationConfig,
    candidates: Sequence[CandidateSpec],
) -> dict[str, Any]:
    """Return the auditable plan emitted by the module CLI in dry-run mode."""
    validate_local_evaluation(config, candidates)
    return {
        "module": "change_detection",
        "sample_scope": "full_val",
        "expected_samples": config.expected_samples,
        "repetitions": config.repetitions,
        "data_root": str(config.data_root),
        "report_dir": str(config.report_dir),
        "work_dir": str(config.work_dir),
        "device": config.device,
        "input_size": list(config.input_size),
        "confidence_threshold": config.confidence_threshold,
        "candidates": [
            {"name": candidate.name, "checkpoint": str(candidate.checkpoint)}
            for candidate in candidates
        ],
    }


def validate_local_evaluation(
    config: LocalEvaluationConfig,
    candidates: Sequence[CandidateSpec],
) -> None:
    """Reject plans that could not produce a complete comparable report."""
    if len({candidate.name for candidate in candidates}) != len(candidates):
        raise ValueError("candidate names must be unique")
    if len(candidates) < 2:
        raise ValueError("at least two candidates are required")
    if not 0.0 <= config.confidence_threshold <= 1.0:
        raise ValueError("--confidence-threshold must be between 0 and 1")
    if config.expected_samples <= 0 or config.repetitions <= 0:
        raise ValueError("expected samples and repetitions must be positive")


def run_local_candidate_evaluation(
    config: LocalEvaluationConfig,
    candidates: Sequence[CandidateSpec],
) -> dict[str, Any]:
    """Evaluate all candidates in alternating order and write compact evidence."""
    validate_local_evaluation(config, candidates)
    val_root = (
        config.data_root
        / "LEVIR-MCI"
        / "LEVIR-MCI-dataset"
        / "images"
        / "val"
    )
    manifest = build_change_detection_manifest(
        val_root,
        config.work_dir / "manifests" / "val.jsonl",
        expected_samples=config.expected_samples,
    )
    _prime_manifest_files(Path(manifest["path"]))
    environment = collect_environment()
    runs: dict[str, list[dict[str, Any]]] = {
        candidate.name: [] for candidate in candidates
    }
    for repetition in range(config.repetitions):
        ordered = list(candidates)
        if repetition % 2:
            ordered.reverse()
        for candidate in ordered:
            report = evaluate_change_detection_candidate(
                CandidateRunContext(
                    candidate=candidate,
                    manifest_path=Path(manifest["path"]),
                    output_dir=(
                        config.work_dir
                        / "runs"
                        / f"repetition-{repetition + 1}"
                        / candidate.name
                    ),
                    config=config,
                    environment=environment,
                    manifest=manifest,
                )
            )
            report["repetition"] = repetition + 1
            runs[candidate.name].append(report)

    reports = [_aggregate_candidate_runs(runs[item.name]) for item in candidates]
    config.report_dir.mkdir(parents=True, exist_ok=True)
    _write_json(config.report_dir / "environment.json", environment)
    for report in reports:
        _write_json(config.report_dir / f"{report['candidate']}.json", report)
    _write_comparison(config.report_dir / "summary.md", reports, manifest)
    result = {
        "status": "pass",
        "module": "change_detection",
        "report_dir": str(config.report_dir),
        "manifest_sha256": manifest["sha256"],
        "reports": [
            {
                "candidate": report["candidate"],
                "metrics": report["metrics"],
                "performance": report["performance"],
                "resources": report["resources"],
            }
            for report in reports
        ],
    }
    return result


def parse_candidate(value: str) -> CandidateSpec:
    """Parse one ``NAME=CHECKPOINT`` command-line candidate."""
    name, separator, checkpoint = value.partition("=")
    if not separator or not name.strip() or not checkpoint.strip():
        raise ValueError("--candidate must use NAME=CHECKPOINT")
    normalized_name = name.strip()
    if not re.fullmatch(r"[a-z0-9_]+", normalized_name):
        raise ValueError("candidate name must match [a-z0-9_]+")
    return CandidateSpec(
        name=normalized_name,
        checkpoint=Path(checkpoint.strip()).expanduser().resolve(),
    )


def evaluate_change_detection_candidate(
    context: CandidateRunContext,
) -> dict[str, Any]:
    """Evaluate one binary TinyCD-Lite checkpoint over a local manifest."""
    import torch

    from modules.change_detection.scripts.export_change_agent_logits import (
        atomic_write_jsonl,
        file_sha256,
    )

    model, payload, metadata, records, device = _load_candidate_runtime(context)
    evidence = _run_candidate_inference(
        context,
        model=model,
        records=records,
        device=device,
    )
    atomic_write_jsonl(
        context.output_dir / "predictions.jsonl",
        evidence.prediction_rows,
    )
    report = _build_candidate_report(
        context,
        model=model,
        metadata=metadata,
        records=records,
        evidence=evidence,
        checkpoint_sha256=file_sha256(context.candidate.checkpoint),
    )
    del model, payload, evidence
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return report


def _load_candidate_runtime(
    context: CandidateRunContext,
) -> tuple[Any, dict[str, Any], dict[str, Any], list[dict[str, Any]], Any]:
    """Validate a checkpoint and construct its strict binary runtime."""
    import torch

    from modules.change_detection.scripts.train import (
        load_jsonl,
        resolve_device,
    )
    from modules.change_detection.src.model import TinyCDLite

    checkpoint = context.candidate.checkpoint.resolve()
    if not checkpoint.is_file():
        raise FileNotFoundError(f"checkpoint not found: {checkpoint}")
    payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
    if not isinstance(payload, dict) or "state_dict" not in payload:
        raise ValueError("checkpoint must contain state_dict and metadata")
    metadata = payload.get("meta") or {}
    if metadata.get("num_classes") != 2:
        raise ValueError("second-round checkpoint must declare meta.num_classes=2")
    device = resolve_device(context.config.device)
    model = TinyCDLite(num_classes=2)
    model.load_state_dict(payload["state_dict"], strict=True)
    model.eval().to(device)
    records = load_jsonl(context.manifest_path)
    return model, payload, metadata, records, device


def _run_candidate_inference(
    context: CandidateRunContext,
    *,
    model: Any,
    records: Sequence[dict[str, Any]],
    device: Any,
) -> InferenceEvidence:
    """Produce masks and timing/resource evidence for one candidate run."""
    import torch
    import torch.nn.functional as functional
    from PIL import Image

    from modules.change_detection.scripts.export_change_agent_logits import (
        file_sha256,
    )
    from modules.change_detection.src.utils import load_rgb_image

    context.output_dir.mkdir(parents=True, exist_ok=True)
    masks_dir = context.output_dir / "masks"
    masks_dir.mkdir(parents=True, exist_ok=True)
    first = records[0]
    warm_t1 = _image_tensor(
        first["image_t1"],
        context.config.input_size,
        device,
        load_rgb_image,
    )
    warm_t2 = _image_tensor(
        first["image_t2"],
        context.config.input_size,
        device,
        load_rgb_image,
    )
    with torch.inference_mode():
        model(warm_t1, warm_t2)
    if torch.cuda.is_available():
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
    resident_allocated_mib = (
        torch.cuda.memory_allocated() / 1024**2
        if torch.cuda.is_available()
        else 0.0
    )
    predictions: list[np.ndarray] = []
    references: list[np.ndarray] = []
    prediction_rows: list[dict[str, Any]] = []
    timings_ms: list[float] = []
    monitor = GpuMonitor()
    monitor.start()
    started = time.perf_counter()
    try:
        with torch.inference_mode():
            for record in records:
                if torch.cuda.is_available():
                    torch.cuda.synchronize()
                sample_started = time.perf_counter()
                image_t1 = _image_tensor(
                    record["image_t1"],
                    context.config.input_size,
                    device,
                    load_rgb_image,
                )
                image_t2 = _image_tensor(
                    record["image_t2"],
                    context.config.input_size,
                    device,
                    load_rgb_image,
                )
                logits = model(image_t1, image_t2)
                probability = functional.softmax(logits, dim=1)[:, 1]
                prediction = (
                    probability[0] >= context.config.confidence_threshold
                ).to(torch.uint8).cpu().numpy()
                if torch.cuda.is_available():
                    torch.cuda.synchronize()
                timings_ms.append(
                    (time.perf_counter() - sample_started) * 1000.0
                )

                reference = np.asarray(
                    Image.open(record["mask"]).convert("L"),
                    dtype=np.uint8,
                )
                reference = (reference > 0).astype(np.uint8)
                predictions.append(prediction)
                references.append(reference)
                safe_id = hashlib.sha256(
                    str(record["id"]).encode("utf-8")
                ).hexdigest()[:16]
                mask_path = masks_dir / f"{safe_id}.png"
                Image.fromarray(prediction, mode="L").save(mask_path)
                prediction_rows.append(
                    {
                        "id": record["id"],
                        "mask": str(mask_path.resolve()),
                        "mask_sha256": file_sha256(mask_path),
                    }
                )
    finally:
        monitor.stop()
    wall_time_s = time.perf_counter() - started
    return InferenceEvidence(
        predictions=predictions,
        references=references,
        prediction_rows=prediction_rows,
        timings_ms=timings_ms,
        wall_time_s=wall_time_s,
        resources={
            **gpu_resources(monitor.samples),
            "cuda_resident_after_warmup_mib": round(
                resident_allocated_mib,
                3,
            ),
            "cuda_peak_scope": "resident_model_plus_tensors_and_inference",
        },
    )


def _build_candidate_report(
    context: CandidateRunContext,
    *,
    model: Any,
    metadata: dict[str, Any],
    records: Sequence[dict[str, Any]],
    evidence: InferenceEvidence,
    checkpoint_sha256: str,
) -> dict[str, Any]:
    """Assemble one compact candidate report from measured evidence."""
    metrics = binary_segmentation_metrics(
        evidence.predictions,
        evidence.references,
    )
    return {
        "module": "change_detection",
        "status": "pass",
        "candidate": context.candidate.name,
        "evaluated_at_utc": datetime.now(timezone.utc).isoformat(),
        "checkpoint": {
            "path": str(context.candidate.checkpoint),
            "bytes": context.candidate.checkpoint.stat().st_size,
            "sha256": checkpoint_sha256,
            "parameters": sum(parameter.numel() for parameter in model.parameters()),
            "metadata": {
                "num_classes": metadata.get("num_classes"),
                "seed": metadata.get("seed"),
                "training_method": metadata.get("training_method"),
            },
        },
        "data": {
            "dataset": "LEVIR-MCI",
            "split": "val",
            "evaluated_samples": len(records),
            "expected_samples": context.manifest["expected_samples"],
            "coverage": len(records) / context.manifest["expected_samples"],
            "manifest_path": str(context.manifest_path),
            "manifest_sha256": context.manifest["sha256"],
        },
        "environment": {
            key: context.environment.get(key)
            for key in (
                "python",
                "executable",
                "torch",
                "cuda",
                "gpu",
                "gpu_memory_bytes",
            )
        },
        "metrics": {
            key: round(value, 6) if isinstance(value, float) else value
            for key, value in metrics.items()
        },
        "performance": {
            **timing_summary(evidence.timings_ms),
            "timings_ms": [
                round(value, 6) for value in evidence.timings_ms
            ],
            "wall_time_s": round(evidence.wall_time_s, 3),
            "measurement_scope": "image_load_preprocess_gpu_inference_sync",
        },
        "resources": evidence.resources,
        "artifacts": {
            "predictions_jsonl": str(
                (context.output_dir / "predictions.jsonl").resolve()
            ),
            "masks_dir": str((context.output_dir / "masks").resolve()),
        },
    }


def _image_tensor(
    image_path: str,
    input_size: tuple[int, int],
    device: Any,
    loader: Any,
) -> Any:
    import torch

    image = loader(image_path, "image", input_size)
    return torch.from_numpy(
        np.ascontiguousarray(image.transpose(2, 0, 1)[None, ...])
    ).to(device)


def _aggregate_candidate_runs(
    runs: Sequence[dict[str, Any]],
) -> dict[str, Any]:
    """Combine repeated runs while retaining their raw evidence."""
    if not runs:
        raise ValueError("candidate runs cannot be empty")
    first = runs[0]
    if any(run["metrics"] != first["metrics"] for run in runs[1:]):
        raise ValueError("candidate quality metrics changed across repetitions")
    pooled_timings = [
        value
        for run in runs
        for value in run["performance"]["timings_ms"]
    ]
    performance = {
        "repetitions": len(runs),
        **timing_summary(pooled_timings),
        "measurement_scope": first["performance"]["measurement_scope"],
    }
    resources = {
        "cuda_peak_allocated_mib": max(
            run["resources"]["cuda_peak_allocated_mib"] for run in runs
        ),
        "cuda_peak_reserved_mib": max(
            run["resources"]["cuda_peak_reserved_mib"] for run in runs
        ),
        "cuda_resident_after_warmup_mib": max(
            run["resources"]["cuda_resident_after_warmup_mib"] for run in runs
        ),
        "cuda_peak_scope": first["resources"]["cuda_peak_scope"],
        "nvidia_smi_max_memory_used_mib": max(
            run["resources"].get("nvidia_smi_max_memory_used_mib", 0.0)
            for run in runs
        ),
    }
    return {
        key: first[key]
        for key in (
            "module",
            "status",
            "candidate",
            "checkpoint",
            "data",
            "environment",
            "metrics",
        )
    } | {
        "performance": performance,
        "resources": resources,
        "runs": list(runs),
    }


def _prime_manifest_files(manifest_path: Path) -> None:
    """Warm local file metadata/content before timed candidate comparisons."""
    from modules.change_detection.scripts.train import load_jsonl

    for record in load_jsonl(manifest_path):
        for key in ("image_t1", "image_t2", "mask"):
            with Path(record[key]).open("rb") as stream:
                while stream.read(1024 * 1024):
                    pass


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )


def _write_comparison(
    path: Path,
    reports: Sequence[dict[str, Any]],
    manifest: dict[str, Any],
) -> None:
    lines = [
        "# 变化检测第二轮本机候选复测",
        "",
        "本报告使用同一台本机 GPU、同一份 LEVIR-MCI 完整 val manifest、"
        "同一二分类评测口径比较候选权重。",
        "",
        f"- 样本数：{manifest['samples']}",
        f"- manifest SHA256：`{manifest['sha256']}`",
        "",
        "| Candidate | MIoU | IoU change | F1 change | Mean ms | P95 ms | Peak allocated MiB |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for report in reports:
        metrics = report["metrics"]
        performance = report["performance"]
        resources = report["resources"]
        lines.append(
            f"| {report['candidate']} | {metrics['miou']:.6f} | "
            f"{metrics['iou_change']:.6f} | {metrics['f1_change']:.6f} | "
            f"{performance['mean_inference_ms']:.3f} | "
            f"{performance['p95_inference_ms']:.3f} | "
            f"{resources['cuda_peak_allocated_mib']:.3f} |"
        )
    lines.extend(
        [
            "",
            "该结果是队长本机 RTX 5060 的复测证据，不替代训练机原始日志，"
            "也不自动构成最终部署审批。",
            "",
        ]
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")


def build_change_detection_manifest(
    val_root: Path,
    output_path: Path,
    *,
    expected_samples: int,
) -> dict[str, Any]:
    """Write a local LEVIR-MCI val manifest with a content hash."""
    val_root = val_root.expanduser().resolve()
    groups = {
        name: {
            path.stem: path.resolve()
            for path in sorted((val_root / name).glob("*.png"))
        }
        for name in ("A", "B", "label")
    }
    sample_ids = set(groups["A"])
    if not sample_ids:
        raise ValueError(f"no validation images found under {val_root / 'A'}")
    for name in ("B", "label"):
        missing = sorted(sample_ids - set(groups[name]))
        unexpected = sorted(set(groups[name]) - sample_ids)
        if missing or unexpected:
            raise ValueError(
                f"LEVIR-MCI val {name} mismatch: "
                f"missing={missing[:5]}, unexpected={unexpected[:5]}"
            )

    ordered_ids = sorted(sample_ids)
    if len(ordered_ids) != expected_samples:
        raise ValueError(
            "LEVIR-MCI val sample count mismatch: "
            f"expected={expected_samples}, actual={len(ordered_ids)}"
        )
    lines = [
        json.dumps(
            {
                "id": sample_id,
                "image_t1": str(groups["A"][sample_id]),
                "image_t2": str(groups["B"][sample_id]),
                "mask": str(groups["label"][sample_id]),
            },
            ensure_ascii=False,
        )
        for sample_id in ordered_ids
    ]
    content = ("\n".join(lines) + "\n").encode("utf-8")
    output_path = output_path.expanduser().resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_bytes(content)
    return {
        "path": str(output_path),
        "samples": len(ordered_ids),
        "expected_samples": expected_samples,
        "coverage": len(ordered_ids) / expected_samples,
        "sample_ids": ordered_ids,
        "sha256": hashlib.sha256(content).hexdigest(),
    }


def binary_segmentation_metrics(
    predictions: Sequence[np.ndarray],
    references: Sequence[np.ndarray],
) -> dict[str, Any]:
    """Calculate binary background/change metrics over paired masks."""
    if len(predictions) != len(references):
        raise ValueError("prediction and reference counts must match")
    if not predictions:
        raise ValueError("at least one prediction/reference pair is required")

    true_positive = false_positive = false_negative = true_negative = 0
    valid_pixels = 0
    for prediction, reference in zip(predictions, references):
        if prediction.shape != reference.shape:
            raise ValueError("prediction and reference shapes must match")
        predicted_change = prediction.astype(bool)
        reference_change = reference.astype(bool)
        true_positive += int(
            np.count_nonzero(predicted_change & reference_change)
        )
        false_positive += int(
            np.count_nonzero(predicted_change & ~reference_change)
        )
        false_negative += int(
            np.count_nonzero(~predicted_change & reference_change)
        )
        true_negative += int(
            np.count_nonzero(~predicted_change & ~reference_change)
        )
        valid_pixels += int(reference.size)

    iou_background = _divide(
        true_negative,
        true_negative + false_positive + false_negative,
    )
    iou_change = _divide(
        true_positive,
        true_positive + false_positive + false_negative,
    )
    precision = _divide(true_positive, true_positive + false_positive)
    recall = _divide(true_positive, true_positive + false_negative)
    return {
        "miou": (iou_background + iou_change) / 2.0,
        "iou_background": iou_background,
        "iou_change": iou_change,
        "precision_change": precision,
        "recall_change": recall,
        "f1_change": _divide(2 * precision * recall, precision + recall),
        "valid_pixels": valid_pixels,
    }


def _divide(numerator: float, denominator: float) -> float:
    return numerator / denominator if denominator else 0.0
