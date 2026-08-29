"""Deterministic automatic selection for EBD-only training stages."""

import json
from pathlib import Path

from modules.disaster_assessment.scripts.select_candidate import (
    build_deployment,
    main,
    select_capacity,
    select_final_head,
    select_learning_rate,
)


def _candidate(
    root: Path,
    candidate_id: str,
    *,
    score: float,
    damage: float,
    trainable: int,
) -> Path:
    output = root / candidate_id
    output.mkdir(parents=True)
    (output / "dev-metrics.json").write_text(
        json.dumps({"metrics": {"validation_macro_score": score, "damage_macro_f1": damage}}),
        encoding="utf-8",
    )
    (output / "training_summary.json").write_text(
        json.dumps({"parameter_budget": {"trainable_parameters": trainable}}),
        encoding="utf-8",
    )
    return output


def _seeded_candidate(
    root: Path,
    candidate_id: str,
    *,
    score: float,
    damage: float,
    trainable: int = 100,
) -> Path:
    """Mirror the runner's runs/<stage>/<candidate>/seed-42 output layout."""
    return _candidate(
        root / candidate_id,
        "seed-42",
        score=score,
        damage=damage,
        trainable=trainable,
    )


def test_capacity_selection_uses_score_damage_parameter_and_id_ties(tmp_path: Path) -> None:
    paths = [
        _candidate(tmp_path, "hidden-192", score=0.7, damage=0.3, trainable=100),
        _candidate(tmp_path, "hidden-128", score=0.7, damage=0.3, trainable=100),
        _candidate(tmp_path, "hidden-256", score=0.7, damage=0.2, trainable=10),
    ]

    selected = select_capacity(paths)

    assert selected["candidate_id"] == "hidden-128"


def test_capacity_selection_reads_runner_candidate_id_from_seed_parent(tmp_path: Path) -> None:
    paths = [
        _seeded_candidate(tmp_path, "hidden-128", score=0.7, damage=0.3),
        _seeded_candidate(tmp_path, "hidden-192", score=0.6, damage=0.4),
    ]

    selected = select_capacity(paths)

    assert selected["candidate_id"] == "hidden-128"


def test_learning_rate_selection_prefers_lower_rate_after_metric_tie(tmp_path: Path) -> None:
    paths = [
        _candidate(tmp_path, "hidden-128-lr-0.0002", score=0.7, damage=0.3, trainable=100),
        _candidate(tmp_path, "hidden-128-lr-0.00005", score=0.7, damage=0.3, trainable=100),
    ]

    selected = select_learning_rate(paths)

    assert selected["learning_rate"] == 0.00005


def test_learning_rate_selection_reads_runner_candidate_id_from_seed_parent(
    tmp_path: Path,
) -> None:
    paths = [
        _seeded_candidate(tmp_path, "hidden-128-lr-0.0001", score=0.7, damage=0.3),
        _seeded_candidate(tmp_path, "hidden-128-lr-0.0002", score=0.6, damage=0.4),
    ]

    selected = select_learning_rate(paths)

    assert selected["candidate_id"] == "hidden-128-lr-0.0001"


def test_final_head_selection_prefers_lower_seed_after_metric_tie(tmp_path: Path) -> None:
    paths = [
        _candidate(tmp_path, "seed-42", score=0.7, damage=0.3, trainable=100),
        _candidate(tmp_path, "seed-17", score=0.7, damage=0.3, trainable=100),
    ]
    for path in paths:
        (path / "disaster_heads.pth").write_bytes(path.name.encode("utf-8"))

    selected = select_final_head(paths)

    assert selected["model_seed"] == 17
    assert len(selected["checkpoint_sha256"]) == 64


def test_deployment_binds_only_the_selected_seed_adapter(tmp_path: Path) -> None:
    head = tmp_path / "seed-17" / "disaster_heads.pth"
    adapter = tmp_path / "lora" / "seed-17" / "adapter_model.safetensors"
    head.parent.mkdir(parents=True)
    adapter.parent.mkdir(parents=True)
    head.write_bytes(b"head")
    adapter.write_bytes(b"adapter")

    deployment = build_deployment(
        {"stage": "final-head", "model_seed": 17, "checkpoint_path": str(head)},
        adapter,
    )

    assert deployment["stage"] == "deployment"
    assert deployment["model_seed"] == 17
    assert len(deployment["lora_adapter_sha256"]) == 64


def test_selection_field_query_does_not_require_output_path(
    tmp_path: Path, capsys: object
) -> None:
    selection = tmp_path / "selection.json"
    selection.write_text(json.dumps({"hidden_dim": 128}), encoding="utf-8")

    result = main(["--selection-file", str(selection), "--field", "hidden_dim"])

    assert result == 0
    assert capsys.readouterr().out.strip() == "128"
