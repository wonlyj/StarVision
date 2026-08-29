"""Produce EBD-only official-test artifacts from one approved model pair."""

from __future__ import annotations

import argparse
import base64
import hashlib
import io
import json
from pathlib import Path
from time import perf_counter
from typing import Any, Callable, Mapping, Sequence


PROJECT_ROOT = Path(__file__).resolve().parents[3]


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _atomic_json(path: Path, payload: Mapping[str, Any]) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def _identity(manifest_path: Path) -> dict[str, str]:
    from modules.disaster_assessment.src.data import (
        DAMAGE_LABEL_MAP_ID,
        HAZARD_TAXONOMY_ID,
    )

    return {
        "dataset_id": "disaster-assessment-event-split-v1",
        "split": "test",
        "split_sha256": _sha256(manifest_path),
        "taxonomy_id": HAZARD_TAXONOMY_ID,
        "label_map_id": DAMAGE_LABEL_MAP_ID,
    }


def build_reference_document(
    records: Sequence[Any], *, manifest_path: Path,
) -> dict[str, Any]:
    """Create strict evaluator references from the immutable R0 test manifest."""
    from modules.disaster_assessment.src.data import HAZARD_LABELS

    if not records or any(record.split != "test" for record in records):
        raise ValueError("official-test manifest must contain only test records")
    seen: set[str] = set()
    samples: list[dict[str, Any]] = []
    for record in records:
        if record.sample_id in seen:
            raise ValueError(f"official-test manifest has duplicate sample_id '{record.sample_id}'")
        if record.damage_mask is None:
            raise ValueError(f"official-test sample '{record.sample_id}' lacks damage supervision")
        seen.add(record.sample_id)
        samples.append(
            {
                "sample_id": record.sample_id,
                "event_id": record.event_id,
                "hazard_targets": [
                    int(label in record.hazard_labels) for label in HAZARD_LABELS
                ],
                "damage_mask": str(record.damage_mask),
                "primary_hazard": record.hazard_labels[0],
            }
        )
    identity = _identity(Path(manifest_path))
    return {
        "dataset_identity": identity,
        "taxonomy_id": identity["taxonomy_id"],
        "label_map_id": identity["label_map_id"],
        "samples": samples,
    }


def _hazard_probabilities(result: Mapping[str, Any]) -> list[float]:
    from modules.disaster_assessment.src.data import HAZARD_LABELS

    hazards = result.get("hazards")
    if not isinstance(hazards, list):
        raise ValueError("official-test module output lacks hazards")
    by_label: dict[str, float] = {}
    for item in hazards:
        if not isinstance(item, Mapping):
            raise ValueError("official-test hazard entry is invalid")
        label = str(item.get("label", ""))
        score = item.get("confidence")
        if label in by_label or not isinstance(score, (int, float)):
            raise ValueError("official-test hazard probabilities are invalid")
        probability = float(score)
        if not 0.0 <= probability <= 1.0:
            raise ValueError("official-test hazard probability is outside [0, 1]")
        by_label[label] = probability
    if set(by_label) != set(HAZARD_LABELS):
        raise ValueError("official-test hazards do not match frozen taxonomy")
    return [by_label[label] for label in HAZARD_LABELS]


def _save_damage_mask(encoded: Any, path: Path) -> None:
    from PIL import Image

    if not isinstance(encoded, str) or not encoded.strip():
        raise ValueError("official-test module output lacks damage mask")
    try:
        raw = base64.b64decode(encoded, validate=True)
        with Image.open(io.BytesIO(raw)) as image:
            mask = image.convert("L")
            path.parent.mkdir(parents=True, exist_ok=True)
            mask.save(path, format="PNG")
    except (ValueError, OSError) as error:
        raise ValueError("official-test damage mask is not a valid PNG") from error


def build_prediction_document(
    records: Sequence[Any],
    *,
    module: Callable[[dict[str, Any]], Mapping[str, Any]],
    output_dir: Path,
    dataset_identity: Mapping[str, Any],
) -> dict[str, Any]:
    """Run one EBD-only module on every test pair and persist predictions."""
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    samples: list[dict[str, Any]] = []
    expected_model_identity: dict[str, str] | None = None
    seen: set[str] = set()
    for record in records:
        if record.sample_id in seen:
            raise ValueError(f"official-test records contain duplicate sample_id '{record.sample_id}'")
        seen.add(record.sample_id)
        result = module(
            {
                "image_t1": str(record.image_t1),
                "image_t2": str(record.image_t2),
                "language": "en",
                "detailed": True,
            }
        )
        if result.get("status") != "success":
            raise RuntimeError(
                f"official-test inference failed for '{record.sample_id}': "
                f"{result.get('error', 'unknown error')}"
            )
        if (
            result.get("capabilities", {}).get("affected_area") != "unavailable"
            or "affected_mask_png_base64" in result
            or "affected_ratio" in result
        ):
            raise ValueError("official-test inference violates EBD-only affected-area contract")
        model_identity = result.get("model_identity")
        if not isinstance(model_identity, Mapping) or any(
            not str(model_identity.get(field, "")).strip()
            for field in ("base_model_id", "head_checkpoint_id", "lora_adapter_id")
        ):
            raise ValueError("official-test module output lacks model identity")
        current_identity = {
            field: str(model_identity[field])
            for field in ("base_model_id", "head_checkpoint_id", "lora_adapter_id")
        }
        if expected_model_identity is None:
            expected_model_identity = current_identity
        elif current_identity != expected_model_identity:
            raise ValueError("official-test model identity changed during batch inference")
        report = result.get("report")
        if not isinstance(report, str) or not report.strip():
            raise ValueError("official-test module output lacks report")
        mask_name = hashlib.sha256(record.sample_id.encode("utf-8")).hexdigest()[:16]
        relative_mask = Path("damage_masks") / f"{mask_name}.png"
        _save_damage_mask(result.get("damage_mask_png_base64"), output / relative_mask)
        samples.append(
            {
                "sample_id": record.sample_id,
                "event_id": record.event_id,
                "hazard_probabilities": _hazard_probabilities(result),
                "damage_mask": relative_mask.as_posix(),
                "report": report,
            }
        )
    if expected_model_identity is None:
        raise ValueError("official-test records are empty")
    return {
        "dataset_identity": dict(dataset_identity),
        "taxonomy_id": str(dataset_identity["taxonomy_id"]),
        "label_map_id": str(dataset_identity["label_map_id"]),
        "model_identity": expected_model_identity,
        "samples": samples,
    }


def build_resource_report(
    *,
    predictions: Mapping[str, Any],
    total_seconds: float,
    cuda_peak_allocated_bytes: int,
    cuda_peak_reserved_bytes: int,
    device: str,
    precision: str,
) -> dict[str, Any]:
    """Record measured batch resources without claiming a release outcome."""
    samples = predictions.get("samples")
    identity = predictions.get("model_identity")
    if not isinstance(samples, list) or not samples or not isinstance(identity, Mapping):
        raise ValueError("resource report requires a completed prediction document")
    return {
        "module": "disaster_assessment",
        "stage": "official-test-inference",
        "samples": len(samples),
        "device": str(device),
        "precision": str(precision),
        "total_inference_seconds": round(float(total_seconds), 6),
        "mean_inference_milliseconds": round(
            (float(total_seconds) * 1000.0) / len(samples), 3
        ),
        "peak_cuda_allocated_bytes": int(cuda_peak_allocated_bytes),
        "peak_cuda_reserved_bytes": int(cuda_peak_reserved_bytes),
        "base_model_instances": 1,
        "model_identity": dict(identity),
    }


def _production_module(args: argparse.Namespace) -> Any:
    from configs.loader import load_config, load_module_config
    from modules.disaster_assessment.src.module import DisasterAssessmentModule

    global_config = load_config(
        overrides={
            "system.device": args.device,
            "system.precision": args.precision,
            "orchestrator.mllm_model": str(Path(args.base_model).resolve()),
            "orchestrator.mllm_precision": "int4",
        }
    )
    config = load_module_config("disaster_assessment", global_config)
    config.update(
        {
            "mock_mode": False,
            "ebd_only": True,
            "checkpoint": str(Path(args.checkpoint).resolve()),
            "adapter_path": str(Path(args.adapter_file).resolve().parent),
            "adapter_name": "disaster_assessment",
            "device": args.device,
            "precision": args.precision,
        }
    )
    return DisasterAssessmentModule(config)


def _dry_run_payload(args: argparse.Namespace) -> dict[str, Any]:
    output = Path(args.output_dir).expanduser().resolve()
    return {
        "module": "disaster_assessment",
        "action": "produce_official_test_artifacts",
        "ebd_only": True,
        "test_manifest": str(Path(args.test_manifest).expanduser().resolve()),
        "data_root": str(Path(args.data_root).expanduser().resolve()),
        "base_model": str(Path(args.base_model).expanduser().resolve()),
        "checkpoint": str(Path(args.checkpoint).expanduser().resolve()),
        "adapter_file": str(Path(args.adapter_file).expanduser().resolve()),
        "output_dir": str(output),
        "outputs": {
            "references": str(output / "references.json"),
            "predictions": str(output / "predictions.json"),
            "resource_report": str(output / "resource-report.json"),
        },
        "dry_run": True,
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Produce disaster official-test artifacts")
    parser.add_argument("--test-manifest", required=True)
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--base-model", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--adapter-file", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--precision", choices=["fp32", "fp16", "bf16"], default="bf16")
    parser.add_argument("--dry-run", action="store_true")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.dry_run:
        print(json.dumps(_dry_run_payload(args), ensure_ascii=False, indent=2))
        return 0
    try:
        from modules.disaster_assessment.src.data import load_disaster_manifest
        import torch

        manifest = Path(args.test_manifest).expanduser().resolve()
        root = Path(args.data_root).expanduser().resolve()
        output = Path(args.output_dir).expanduser().resolve()
        if not Path(args.base_model).expanduser().is_dir():
            raise FileNotFoundError("official-test base model directory is missing")
        if not Path(args.checkpoint).expanduser().is_file():
            raise FileNotFoundError("official-test checkpoint is missing")
        if not Path(args.adapter_file).expanduser().is_file():
            raise FileNotFoundError("official-test LoRA adapter file is missing")
        try:
            output.relative_to(PROJECT_ROOT.resolve())
        except ValueError:
            pass
        else:
            raise ValueError("official-test output directory must be outside repository")
        records = load_disaster_manifest(manifest, root=root)
        references = build_reference_document(records, manifest_path=manifest)
        module = _production_module(args)
        cuda_available = bool(torch.cuda.is_available() and args.device.startswith("cuda"))
        if cuda_available:
            torch.cuda.reset_peak_memory_stats(args.device)
            torch.cuda.synchronize(args.device)
        started = perf_counter()
        predictions = build_prediction_document(
            records,
            module=module,
            output_dir=output,
            dataset_identity=references["dataset_identity"],
        )
        if cuda_available:
            torch.cuda.synchronize(args.device)
        elapsed = perf_counter() - started
        resources = build_resource_report(
            predictions=predictions,
            total_seconds=elapsed,
            cuda_peak_allocated_bytes=(
                int(torch.cuda.max_memory_allocated(args.device)) if cuda_available else 0
            ),
            cuda_peak_reserved_bytes=(
                int(torch.cuda.max_memory_reserved(args.device)) if cuda_available else 0
            ),
            device=args.device,
            precision=args.precision,
        )
        _atomic_json(output / "references.json", references)
        _atomic_json(output / "predictions.json", predictions)
        _atomic_json(output / "resource-report.json", resources)
        print(json.dumps(_dry_run_payload(args) | {"dry_run": False}, ensure_ascii=False, indent=2))
        return 0
    except (OSError, RuntimeError, TypeError, ValueError, ImportError) as error:
        print(f"[disaster_assessment official_test] {error}")
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
