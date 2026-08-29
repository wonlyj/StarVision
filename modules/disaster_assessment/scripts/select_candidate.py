"""Deterministically select EBD-only candidates from development evidence."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path
from typing import Any, Mapping, Sequence


def _read_json(path: Path, label: str) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise ValueError(f"{label} is not valid JSON: {path}") from error
    if not isinstance(value, dict):
        raise ValueError(f"{label} must be a JSON object: {path}")
    return value


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _metrics(path: Path) -> tuple[dict[str, Any], dict[str, Any]]:
    output = Path(path).expanduser().resolve()
    metrics = _read_json(output / "dev-metrics.json", "dev metrics").get("metrics")
    summary = _read_json(output / "training_summary.json", "training summary")
    if not isinstance(metrics, Mapping):
        raise ValueError(f"dev metrics are missing: {output}")
    for field in ("validation_macro_score", "damage_macro_f1"):
        if not isinstance(metrics.get(field), (int, float)):
            raise ValueError(f"dev metric '{field}' is missing: {output}")
    return dict(metrics), summary


def _hidden_dim(candidate_id: str) -> int:
    matched = re.fullmatch(r"hidden-(\d+)", candidate_id)
    if not matched:
        raise ValueError(f"invalid capacity candidate id: {candidate_id}")
    return int(matched.group(1))


def _screen_candidate_id(output: Path) -> str:
    """Accept either a candidate directory or the runner's seed subdirectory."""
    return output.parent.name if re.fullmatch(r"seed-\d+", output.name) else output.name


def select_capacity(candidate_paths: Sequence[Path]) -> dict[str, Any]:
    """Pick capacity using frozen metric and parameter tie-breakers."""
    candidates: list[dict[str, Any]] = []
    for path in candidate_paths:
        output = Path(path).expanduser().resolve()
        metrics, summary = _metrics(output)
        candidate_id = _screen_candidate_id(output)
        budget = summary.get("parameter_budget")
        trainable = budget.get("trainable_parameters") if isinstance(budget, Mapping) else None
        if not isinstance(trainable, int):
            raise ValueError(f"trainable parameter count is missing: {output}")
        candidates.append({
            "candidate_id": candidate_id,
            "hidden_dim": _hidden_dim(candidate_id),
            "validation_macro_score": float(metrics["validation_macro_score"]),
            "damage_macro_f1": float(metrics["damage_macro_f1"]),
            "trainable_parameters": trainable,
            "metric_path": str(output / "dev-metrics.json"),
            "summary_path": str(output / "training_summary.json"),
        })
    if not candidates:
        raise ValueError("capacity selection needs at least one candidate")
    selected = min(
        candidates,
        key=lambda item: (
            -item["validation_macro_score"],
            -item["damage_macro_f1"],
            item["trainable_parameters"],
            item["candidate_id"],
        ),
    )
    return {"stage": "capacity", **selected, "candidate_count": len(candidates)}


def _learning_rate(candidate_id: str) -> float:
    matched = re.fullmatch(r"hidden-(\d+)-lr-([0-9.eE+-]+)", candidate_id)
    if not matched:
        raise ValueError(f"invalid learning-rate candidate id: {candidate_id}")
    return float(matched.group(2))


def select_learning_rate(candidate_paths: Sequence[Path]) -> dict[str, Any]:
    """Pick learning rate using dev metrics and a lower-rate final tie-break."""
    candidates: list[dict[str, Any]] = []
    for path in candidate_paths:
        output = Path(path).expanduser().resolve()
        metrics, _ = _metrics(output)
        candidate_id = _screen_candidate_id(output)
        matched = re.fullmatch(r"hidden-(\d+)-lr-[0-9.eE+-]+", candidate_id)
        if not matched:
            raise ValueError(f"invalid learning-rate candidate id: {candidate_id}")
        candidates.append({
            "candidate_id": candidate_id,
            "hidden_dim": int(matched.group(1)),
            "learning_rate": _learning_rate(candidate_id),
            "validation_macro_score": float(metrics["validation_macro_score"]),
            "damage_macro_f1": float(metrics["damage_macro_f1"]),
            "metric_path": str(output / "dev-metrics.json"),
        })
    if not candidates:
        raise ValueError("learning-rate selection needs at least one candidate")
    selected = min(
        candidates,
        key=lambda item: (
            -item["validation_macro_score"],
            -item["damage_macro_f1"],
            item["learning_rate"],
        ),
    )
    return {"stage": "learning-rate", **selected, "candidate_count": len(candidates)}


def select_final_head(candidate_paths: Sequence[Path]) -> dict[str, Any]:
    """Pick and hash the best final head before same-seed LoRA begins."""
    candidates: list[dict[str, Any]] = []
    for path in candidate_paths:
        output = Path(path).expanduser().resolve()
        metrics, _ = _metrics(output)
        matched = re.fullmatch(r"seed-(\d+)", output.name)
        if not matched:
            raise ValueError(f"invalid final seed directory: {output}")
        checkpoint = output / "disaster_heads.pth"
        if not checkpoint.is_file():
            raise ValueError(f"final checkpoint is missing: {checkpoint}")
        candidates.append({
            "model_seed": int(matched.group(1)),
            "checkpoint_path": str(checkpoint),
            "checkpoint_sha256": _sha256(checkpoint),
            "validation_macro_score": float(metrics["validation_macro_score"]),
            "damage_macro_f1": float(metrics["damage_macro_f1"]),
            "metric_path": str(output / "dev-metrics.json"),
        })
    if not candidates:
        raise ValueError("final-head selection needs at least one candidate")
    selected = min(
        candidates,
        key=lambda item: (
            -item["validation_macro_score"],
            -item["damage_macro_f1"],
            item["model_seed"],
        ),
    )
    return {"stage": "final-head", **selected, "candidate_count": len(candidates)}


def build_deployment(final_head: Mapping[str, Any], adapter_path: Path) -> dict[str, Any]:
    """Bind the selected head to the one same-seed LoRA artifact."""
    if final_head.get("stage") != "final-head":
        raise ValueError("deployment requires a final-head selection")
    seed = final_head.get("model_seed")
    if not isinstance(seed, int):
        raise ValueError("final-head selection lacks model_seed")
    checkpoint = Path(str(final_head.get("checkpoint_path", ""))).expanduser().resolve()
    adapter = Path(adapter_path).expanduser().resolve()
    if not checkpoint.is_file():
        raise ValueError("deployment checkpoint is missing")
    if not adapter.is_file() or adapter.parent.name != f"seed-{seed}":
        raise ValueError("deployment adapter does not match selected seed")
    return {
        "stage": "deployment",
        "model_seed": seed,
        "checkpoint_path": str(checkpoint),
        "checkpoint_sha256": _sha256(checkpoint),
        "lora_adapter_path": str(adapter),
        "lora_adapter_sha256": _sha256(adapter),
    }


def _write_output(path: Path, value: Mapping[str, Any]) -> None:
    output = Path(path).expanduser().resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Automatically select a disaster candidate")
    parser.add_argument("--stage", choices=["capacity", "learning-rate", "final-head", "deployment"])
    parser.add_argument("--candidate", action="append")
    parser.add_argument("--final-head")
    parser.add_argument("--adapter-file")
    parser.add_argument("--selection-file")
    parser.add_argument("--field")
    parser.add_argument("--output")
    args = parser.parse_args(argv)
    try:
        if args.selection_file:
            if not args.field:
                raise ValueError("--selection-file requires --field")
            selection = _read_json(Path(args.selection_file), "selection")
            if args.field not in selection:
                raise ValueError(f"selection lacks field: {args.field}")
            print(selection[args.field])
            return 0
        if not args.stage:
            raise ValueError("--stage is required when reading no selection file")
        if not args.output:
            raise ValueError("--output is required for selection")
        if args.stage == "deployment":
            if not args.final_head or not args.adapter_file:
                raise ValueError("deployment requires --final-head and --adapter-file")
            result = build_deployment(
                _read_json(Path(args.final_head), "final-head selection"),
                Path(args.adapter_file),
            )
        else:
            if not args.candidate:
                raise ValueError(f"{args.stage} requires --candidate")
            paths = [Path(path) for path in args.candidate]
            result = (
                select_capacity(paths)
                if args.stage == "capacity"
                else select_learning_rate(paths)
                if args.stage == "learning-rate"
                else select_final_head(paths)
            )
        _write_output(Path(args.output), result)
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return 0
    except (OSError, TypeError, ValueError) as error:
        print(f"[disaster_assessment select_candidate] {error}")
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
