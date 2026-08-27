"""Strict offline evaluation for disaster-assessment prediction bundles."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable, Mapping, Optional, Sequence
import argparse
import json
import sys


PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


DEFAULT_CONFIG = (
    PROJECT_ROOT / "modules" / "disaster_assessment" / "configs" / "eval.yaml"
)
IDENTITY_FIELDS = (
    "base_model_id",
    "head_checkpoint_id",
    "lora_adapter_id",
)


def build_parser() -> argparse.ArgumentParser:
    """Build the immutable-bundle evaluation parser."""
    parser = argparse.ArgumentParser(description="Evaluate disaster assessment")
    parser.add_argument("--references")
    parser.add_argument("--predictions")
    parser.add_argument("--config", default=str(DEFAULT_CONFIG))
    parser.add_argument("--output")
    parser.add_argument("--resource-report")
    parser.add_argument("--dataset", default="disaster-assessment-event-split-v1")
    parser.add_argument("--dry-run", action="store_true")
    return parser


def _resolved_optional(value: Optional[str]) -> Optional[str]:
    return str(Path(value).expanduser().resolve()) if value else None


def _dry_run_payload(args: argparse.Namespace) -> dict[str, Any]:
    return {
        "module": "disaster_assessment",
        "action": "evaluate",
        "dataset": args.dataset,
        "references": _resolved_optional(args.references),
        "predictions": _resolved_optional(args.predictions),
        "config": _resolved_optional(args.config),
        "output": _resolved_optional(args.output),
        "resource_report": _resolved_optional(args.resource_report),
        "metrics": [
            "macro_f1",
            "ece",
            "damage_macro_f1",
            "damage_miou",
            "fact_consistency",
            "forbidden_claim_rate",
        ],
        "required_identities": [
            "dataset_identity",
            "taxonomy_id",
            "label_map_id",
            "model_identity",
        ],
        "dry_run": True,
    }


def _load_object(path: str | Path, label: str) -> tuple[Path, dict[str, Any]]:
    resolved = Path(path).expanduser().resolve()
    if not resolved.is_file():
        raise FileNotFoundError(f"{label} file not found: {resolved}")
    value = json.loads(resolved.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"{label} must be one JSON object")
    return resolved, value


def _load_config(path: str | Path) -> dict[str, Any]:
    try:
        import yaml
    except ImportError as error:
        raise RuntimeError("evaluation configuration requires PyYAML") from error
    resolved = Path(path).expanduser().resolve()
    if not resolved.is_file():
        raise FileNotFoundError(f"evaluation config not found: {resolved}")
    value = yaml.safe_load(resolved.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError("evaluation config must be a YAML object")
    thresholds = value.get("release_thresholds")
    if not isinstance(thresholds, dict):
        raise ValueError("evaluation config is missing release_thresholds")
    return value


def _required_mapping(value: Any, name: str) -> dict[str, Any]:
    if not isinstance(value, dict) or not value:
        raise ValueError(f"{name} must be a non-empty object")
    return value


def _validate_identities(
    references: Mapping[str, Any],
    predictions: Mapping[str, Any],
    config: Mapping[str, Any],
) -> tuple[dict[str, Any], dict[str, str]]:
    dataset_identity = _required_mapping(
        references.get("dataset_identity"),
        "reference dataset identity",
    )
    predicted_dataset_identity = _required_mapping(
        predictions.get("dataset_identity"),
        "prediction dataset identity",
    )
    if dataset_identity != predicted_dataset_identity:
        raise ValueError("dataset identity mismatch between references and predictions")
    expected_dataset = str(config.get("dataset", "")).strip()
    actual_dataset = str(
        dataset_identity.get(
            "dataset_id",
            dataset_identity.get("dataset", ""),
        )
    ).strip()
    if not expected_dataset or actual_dataset != expected_dataset:
        raise ValueError("dataset identity does not match evaluation config")

    expected_taxonomy = str(config.get("taxonomy_id", "")).strip()
    expected_label_map = str(config.get("label_map_id", "")).strip()
    reference_taxonomy = str(
        references.get("taxonomy_id", dataset_identity.get("taxonomy_id", ""))
    ).strip()
    prediction_taxonomy = str(
        predictions.get("taxonomy_id", predicted_dataset_identity.get("taxonomy_id", ""))
    ).strip()
    reference_label_map = str(
        references.get("label_map_id", dataset_identity.get("label_map_id", ""))
    ).strip()
    prediction_label_map = str(
        predictions.get("label_map_id", predicted_dataset_identity.get("label_map_id", ""))
    ).strip()
    if not expected_taxonomy or {
        reference_taxonomy,
        prediction_taxonomy,
    } != {expected_taxonomy}:
        raise ValueError("taxonomy identity mismatch")
    if not expected_label_map or {
        reference_label_map,
        prediction_label_map,
    } != {expected_label_map}:
        raise ValueError("label-map identity mismatch")

    raw_model_identity = _required_mapping(
        predictions.get("model_identity"),
        "prediction model identity",
    )
    model_identity = {
        field: str(raw_model_identity.get(field, "")).strip()
        for field in IDENTITY_FIELDS
    }
    missing = [field for field, value in model_identity.items() if not value]
    if missing:
        raise ValueError(f"model identity is missing fields: {missing}")
    expected_model = config.get("model_identity")
    if expected_model is not None and dict(expected_model) != model_identity:
        raise ValueError("model identity does not match evaluation config")
    return dict(dataset_identity), model_identity


def _index_samples(document: Mapping[str, Any], label: str) -> dict[str, dict[str, Any]]:
    raw_samples = document.get("samples")
    if not isinstance(raw_samples, list) or not raw_samples:
        raise ValueError(f"{label}.samples must be a non-empty array")
    indexed: dict[str, dict[str, Any]] = {}
    for position, raw in enumerate(raw_samples):
        if not isinstance(raw, dict):
            raise ValueError(f"{label}.samples[{position}] must be an object")
        sample_id = str(raw.get("sample_id", "")).strip()
        event_id = str(raw.get("event_id", "")).strip()
        if not sample_id or not event_id:
            raise ValueError(
                f"{label}.samples[{position}] requires sample_id and event_id"
            )
        if sample_id in indexed:
            raise ValueError(f"duplicate {label} sample_id '{sample_id}'")
        indexed[sample_id] = raw
    return indexed


def _aligned_samples(
    references: Mapping[str, Any],
    predictions: Mapping[str, Any],
) -> tuple[dict[str, dict[str, Any]], dict[str, dict[str, Any]]]:
    reference_rows = _index_samples(references, "references")
    prediction_rows = _index_samples(predictions, "predictions")
    reference_ids = set(reference_rows)
    prediction_ids = set(prediction_rows)
    if reference_ids != prediction_ids:
        raise ValueError(
            "reference and prediction sample identities differ: "
            f"missing={sorted(reference_ids - prediction_ids)}, "
            f"extra={sorted(prediction_ids - reference_ids)}"
        )
    for sample_id in reference_ids:
        if str(reference_rows[sample_id]["event_id"]) != str(
            prediction_rows[sample_id]["event_id"]
        ):
            raise ValueError(f"event identity mismatch for sample '{sample_id}'")
    return reference_rows, prediction_rows


def _hazard_vector(value: Any, labels: Sequence[str], *, probability: bool) -> list[Any]:
    if isinstance(value, dict):
        if set(value) != set(labels):
            raise ValueError("hazard mapping does not match the frozen taxonomy")
        vector = [value[label] for label in labels]
    elif isinstance(value, list) and len(value) == len(labels):
        vector = list(value)
    else:
        raise ValueError("hazard vector does not match the frozen taxonomy")
    return [float(item) if probability else int(item) for item in vector]


def _load_mask(value: Any, *, source: Path, name: str) -> Any:
    import numpy as np

    if value is None:
        return None
    if isinstance(value, list):
        array = np.asarray(value)
    elif isinstance(value, str) and value.strip():
        from PIL import Image

        mask_path = Path(value).expanduser()
        if not mask_path.is_absolute():
            mask_path = source.parent / mask_path
        mask_path = mask_path.resolve()
        if not mask_path.is_file():
            raise FileNotFoundError(f"{name} not found: {mask_path}")
        with Image.open(mask_path) as image:
            array = np.asarray(image).copy()
    else:
        raise ValueError(f"{name} must be a 2D array or image path")
    if array.ndim == 3:
        array = array[..., 0]
    if array.ndim != 2:
        raise ValueError(f"{name} must resolve to a 2D mask")
    return array.astype(np.int64, copy=False)


def _mean_metric_dict(values: Sequence[Mapping[str, Any]]) -> dict[str, float]:
    keys = sorted(
        key
        for key in values[0]
        if key != "samples" and isinstance(values[0][key], (int, float))
    )
    return {
        key: float(sum(float(value[key]) for value in values) / len(values))
        for key in keys
    }


def _event_aggregate(
    event_ids: Mapping[str, str],
    evaluator: Callable[[list[str]], Mapping[str, Any]],
) -> dict[str, Any]:
    events: dict[str, list[str]] = {}
    for sample_id, event_id in event_ids.items():
        events.setdefault(event_id, []).append(sample_id)
    per_event = {
        event_id: dict(evaluator(sorted(sample_ids)))
        for event_id, sample_ids in sorted(events.items())
    }
    return {
        "events": len(per_event),
        "macro_average": _mean_metric_dict(list(per_event.values())),
        "per_event": per_event,
    }


def evaluate_documents(
    references_path: Path,
    references: Mapping[str, Any],
    predictions_path: Path,
    predictions: Mapping[str, Any],
    config: Mapping[str, Any],
    resources: Mapping[str, Any],
) -> dict[str, Any]:
    """Evaluate two identity-bound JSON bundles without silent intersections."""
    import numpy as np

    from modules.disaster_assessment.src.data import DAMAGE_LABELS, HAZARD_LABELS
    from modules.disaster_assessment.src.metrics import (
        binary_segmentation_metrics,
        expected_calibration_error,
        multiclass_segmentation_metrics,
        multilabel_classification_metrics,
        report_consistency_metrics,
    )

    dataset_identity, model_identity = _validate_identities(
        references,
        predictions,
        config,
    )
    affected_required = bool(
        config.get("supervision", {}).get("affected_enabled", True)
    )
    reference_rows, prediction_rows = _aligned_samples(references, predictions)
    sample_ids = sorted(reference_rows)
    event_ids = {
        sample_id: str(reference_rows[sample_id]["event_id"])
        for sample_id in sample_ids
    }
    hazard_truth = {
        sample_id: _hazard_vector(
            reference_rows[sample_id].get("hazard_targets"),
            HAZARD_LABELS,
            probability=False,
        )
        for sample_id in sample_ids
    }
    hazard_scores = {
        sample_id: _hazard_vector(
            prediction_rows[sample_id].get("hazard_probabilities"),
            HAZARD_LABELS,
            probability=True,
        )
        for sample_id in sample_ids
    }

    def classification_for(ids: list[str]) -> dict[str, Any]:
        return multilabel_classification_metrics(
            {sample_id: hazard_truth[sample_id] for sample_id in ids},
            {sample_id: hazard_scores[sample_id] for sample_id in ids},
            labels=HAZARD_LABELS,
        )

    classification_full = classification_for(sample_ids)
    classification_full["ece"] = expected_calibration_error(
        np.asarray([hazard_truth[sample_id] for sample_id in sample_ids]).ravel(),
        np.asarray([hazard_scores[sample_id] for sample_id in sample_ids]).ravel(),
    )
    classification = {
        "full_image": classification_full,
        "event_level": _event_aggregate(event_ids, classification_for),
    }

    affected_truth: dict[str, Any] = {}
    affected_predictions: dict[str, Any] = {}
    damage_truth: dict[str, Any] = {}
    damage_predictions: dict[str, Any] = {}
    warnings: list[str] = []
    for sample_id in sample_ids:
        reference = reference_rows[sample_id]
        prediction = prediction_rows[sample_id]
        affected_reference = _load_mask(
            reference.get("affected_mask"),
            source=references_path,
            name=f"references[{sample_id}].affected_mask",
        )
        damage_reference = _load_mask(
            reference.get("damage_mask"),
            source=references_path,
            name=f"references[{sample_id}].damage_mask",
        )
        if affected_reference is not None:
            affected_truth[sample_id] = affected_reference
            affected_predictions[sample_id] = _load_mask(
                prediction.get("affected_mask"),
                source=predictions_path,
                name=f"predictions[{sample_id}].affected_mask",
            )
            if affected_predictions[sample_id] is None:
                raise ValueError(f"affected prediction missing for '{sample_id}'")
        if damage_reference is not None:
            damage_truth[sample_id] = damage_reference
            damage_predictions[sample_id] = _load_mask(
                prediction.get("damage_mask"),
                source=predictions_path,
                name=f"predictions[{sample_id}].damage_mask",
            )
            if damage_predictions[sample_id] is None:
                raise ValueError(f"damage prediction missing for '{sample_id}'")

    if not affected_truth:
        if affected_required:
            warnings.append("required_affected_masks_absent")
        affected_area: dict[str, Any] = {"available": False, "samples": 0}
    else:
        def affected_for(ids: list[str]) -> dict[str, Any]:
            supervised = [sample_id for sample_id in ids if sample_id in affected_truth]
            if not supervised:
                return {"miou": 0.0, "dice": 0.0, "samples": 0}
            return binary_segmentation_metrics(
                {sample_id: affected_truth[sample_id] for sample_id in supervised},
                {
                    sample_id: affected_predictions[sample_id]
                    for sample_id in supervised
                },
            )

        affected_area = {
            "available": True,
            "full_image": affected_for(sample_ids),
            "event_level": _event_aggregate(
                {
                    sample_id: event_ids[sample_id]
                    for sample_id in affected_truth
                },
                affected_for,
            ),
        }

    if not damage_truth:
        warnings.append("required_damage_masks_absent")
        building_damage: dict[str, Any] = {"available": False, "samples": 0}
    else:
        def damage_for(ids: list[str]) -> dict[str, Any]:
            supervised = [sample_id for sample_id in ids if sample_id in damage_truth]
            if not supervised:
                return {"macro_f1": 0.0, "miou": 0.0, "samples": 0}
            return multiclass_segmentation_metrics(
                {sample_id: damage_truth[sample_id] for sample_id in supervised},
                {sample_id: damage_predictions[sample_id] for sample_id in supervised},
                labels=DAMAGE_LABELS,
            )

        building_damage = {
            "available": True,
            "full_image": damage_for(sample_ids),
            "event_level": _event_aggregate(
                {
                    sample_id: event_ids[sample_id]
                    for sample_id in damage_truth
                },
                damage_for,
            ),
        }

    report_references = {
        sample_id: {
            "primary_hazard": str(
                reference_rows[sample_id].get("primary_hazard", "")
            )
        }
        for sample_id in sample_ids
    }
    report_predictions = {
        sample_id: str(prediction_rows[sample_id].get("report", ""))
        for sample_id in sample_ids
    }
    if any(not value for value in report_predictions.values()):
        raise ValueError("every prediction sample requires a non-empty report")
    report = report_consistency_metrics(report_references, report_predictions)

    if not resources:
        warnings.append("resource_report_missing")
    thresholds = dict(config["release_thresholds"])
    observed = {
        "macro_f1": classification_full["macro_f1"],
        "damage_macro_f1": (
            building_damage.get("full_image", {}).get("macro_f1", 0.0)
        ),
        "fact_consistency": report["fact_consistency"],
        "forbidden_claim_rate": report["forbidden_claim_rate"],
    }
    if affected_required:
        observed["affected_miou"] = affected_area.get("full_image", {}).get(
            "miou", 0.0
        )
    checks: dict[str, bool] = {}
    for name, threshold in thresholds.items():
        if name not in observed:
            raise ValueError(f"unsupported release threshold '{name}'")
        checks[name] = (
            observed[name] <= float(threshold)
            if name == "forbidden_claim_rate"
            else observed[name] >= float(threshold)
        )
    release_decision = bool(
        all(checks.values())
        and (affected_truth if affected_required else True)
        and damage_truth
        and resources
    )
    return {
        "dataset_identity": dataset_identity,
        "model_identity": model_identity,
        "classification": classification,
        "affected_area": affected_area,
        "building_damage": building_damage,
        "report": report,
        "resources": dict(resources),
        "warnings": warnings,
        "release_decision": release_decision,
        "release_checks": {
            "thresholds": thresholds,
            "observed": observed,
            "checks": checks,
        },
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    """Describe or execute one immutable disaster evaluation bundle."""
    args = build_parser().parse_args(argv)
    if args.dry_run:
        print(json.dumps(_dry_run_payload(args), ensure_ascii=False, indent=2))
        return 0
    try:
        missing = [
            name
            for name in ("references", "predictions", "output")
            if not getattr(args, name)
        ]
        if missing:
            raise ValueError(
                "non-dry disaster evaluation requires: " + ", ".join(missing)
            )
        references_path, references = _load_object(args.references, "references")
        predictions_path, predictions = _load_object(args.predictions, "predictions")
        config = _load_config(args.config)
        resources: Mapping[str, Any] = {}
        if args.resource_report:
            _, resources = _load_object(args.resource_report, "resource report")
        result = evaluate_documents(
            references_path,
            references,
            predictions_path,
            predictions,
            config,
            resources,
        )
        output = Path(args.output).expanduser().resolve()
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(
            json.dumps(result, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return 0
    except (OSError, TypeError, ValueError, RuntimeError, json.JSONDecodeError) as error:
        print(f"[disaster_assessment evaluate] {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
