from __future__ import annotations

import hashlib
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

from modules.change_detection.scripts.evaluate import main
from modules.change_detection.scripts.second_round_evaluation import (
    binary_segmentation_metrics,
    build_change_detection_manifest,
)


def test_binary_segmentation_metrics_average_only_background_and_change() -> None:
    references = [np.asarray([[0, 1], [1, 0]], dtype=np.uint8)]
    predictions = [np.asarray([[0, 1], [0, 0]], dtype=np.uint8)]

    metrics = binary_segmentation_metrics(predictions, references)

    assert metrics == {
        "miou": pytest.approx(7 / 12),
        "iou_background": pytest.approx(2 / 3),
        "iou_change": pytest.approx(1 / 2),
        "precision_change": pytest.approx(1.0),
        "recall_change": pytest.approx(1 / 2),
        "f1_change": pytest.approx(2 / 3),
        "valid_pixels": 4,
    }


def test_change_detection_manifest_uses_local_val_pairs_and_binds_hash(
    tmp_path: Path,
) -> None:
    val_root = tmp_path / "LEVIR-MCI-dataset" / "images" / "val"
    for directory in ("A", "B", "label"):
        (val_root / directory).mkdir(parents=True)
    for sample_id in ("val_000002", "val_000001"):
        for directory in ("A", "B", "label"):
            (val_root / directory / f"{sample_id}.png").write_bytes(b"fixture")
    output = tmp_path / "manifests" / "val.jsonl"

    result = build_change_detection_manifest(
        val_root,
        output,
        expected_samples=2,
    )

    assert result["samples"] == 2
    assert result["sample_ids"] == ["val_000001", "val_000002"]
    assert result["sha256"] == hashlib.sha256(output.read_bytes()).hexdigest()
    first_row = json.loads(output.read_text(encoding="utf-8").splitlines()[0])
    assert Path(first_row["image_t1"]).parent == val_root.resolve() / "A"


def test_change_detection_manifest_rejects_truncated_full_val(
    tmp_path: Path,
) -> None:
    val_root = tmp_path / "LEVIR-MCI-dataset" / "images" / "val"
    for directory in ("A", "B", "label"):
        (val_root / directory).mkdir(parents=True)
        (val_root / directory / "val_000001.png").write_bytes(b"fixture")

    with pytest.raises(ValueError, match="expected=1333, actual=1"):
        build_change_detection_manifest(
            val_root,
            tmp_path / "val.jsonl",
            expected_samples=1333,
        )


def test_change_detection_dry_run_declares_both_candidates(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    exit_code = main(
        [
            "--data-root",
            str(tmp_path / "datasets"),
            "--candidate",
            "supervised_seed42=baseline.pth",
            "--candidate",
            "distill_seed17=distill.pth",
            "--report-dir",
            str(tmp_path / "reports"),
            "--work-dir",
            str(tmp_path / "work"),
            "--dry-run",
        ]
    )

    plan = json.loads(capsys.readouterr().out)
    assert exit_code == 0
    assert plan["module"] == "change_detection"
    assert plan["sample_scope"] == "full_val"
    assert plan["expected_samples"] == 1333
    assert plan["repetitions"] == 2
    assert [item["name"] for item in plan["candidates"]] == [
        "supervised_seed42",
        "distill_seed17",
    ]


def test_direct_script_entrypoint_can_import_project_modules(
    tmp_path: Path,
) -> None:
    project_root = Path(__file__).parents[3]
    script = project_root / "scripts" / "evaluate.py"

    completed = subprocess.run(
        [
            sys.executable,
            str(script),
            "--module",
            "change_detection",
            "--data-root",
            str(tmp_path / "datasets"),
            "--candidate",
            "candidate=checkpoint.pth",
            "--candidate",
            "other=other-checkpoint.pth",
            "--dry-run",
        ],
        capture_output=True,
        check=False,
        text=True,
    )

    assert completed.returncode == 0, completed.stderr
    assert json.loads(completed.stdout)[0]["module"] == "change_detection"


def test_change_detection_dry_run_rejects_single_candidate(
    tmp_path: Path,
) -> None:
    exit_code = main(
        [
            "--data-root",
            str(tmp_path / "datasets"),
            "--candidate",
            "only=checkpoint.pth",
            "--dry-run",
        ]
    )

    assert exit_code == 2
