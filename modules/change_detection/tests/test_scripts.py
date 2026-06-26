import json
from pathlib import Path

import numpy as np

from modules.change_detection.scripts.evaluate import main as evaluate_main
from modules.change_detection.scripts.train import main as train_main


FIXTURES = Path(__file__).parent / "fixtures"
MASK_PGM = b"P2\n2 2\n255\n0 255\n0 255\n"


def test_train_dry_run_reports_change_detection_plan(capsys):
    code = train_main(["--dry-run"])

    assert code == 0
    plan = json.loads(capsys.readouterr().out)
    assert plan["action"] == "train"
    assert plan["module"] == "change_detection"
    assert plan["model"] == "tinycd"
    assert plan["dataset"] == "LEVIR-MCI"


def test_train_prepare_only_writes_levir_manifest(tmp_path, capsys):
    data_root = tmp_path / "levir_cd"
    (data_root / "A").mkdir(parents=True)
    (data_root / "B").mkdir()
    (data_root / "label").mkdir()
    before = data_root / "A" / "sample.ppm"
    after = data_root / "B" / "sample.ppm"
    mask = data_root / "label" / "sample.pgm"
    before.write_bytes((FIXTURES / "before.ppm").read_bytes())
    after.write_bytes((FIXTURES / "after.ppm").read_bytes())
    mask.write_bytes(MASK_PGM)
    (data_root / "annotations.json").write_text(
        json.dumps([
            {
                "id": "sample",
                "image_t1": "A/sample.ppm",
                "image_t2": "B/sample.ppm",
                "mask": "label/sample.pgm",
            }
        ]),
        encoding="utf-8",
    )
    output = tmp_path / "manifest.jsonl"

    code = train_main([
        "--prepare-only",
        "--data-root",
        str(data_root),
        "--prepared-output",
        str(output),
    ])

    assert code == 0
    summary = json.loads(capsys.readouterr().out)
    assert summary["prepared_samples"] == 1
    record = json.loads(output.read_text(encoding="utf-8").strip())
    assert record["id"] == "sample"
    assert record["images"] == [str(before.resolve()), str(after.resolve())]
    assert record["mask"] == str(mask.resolve())


def test_train_distill_requires_teacher_logits_manifest(tmp_path, capsys):
    manifest = tmp_path / "train.jsonl"
    manifest.write_text(
        json.dumps({
            "id": "sample",
            "image_t1": str(tmp_path / "before.ppm"),
            "image_t2": str(tmp_path / "after.ppm"),
            "mask": str(tmp_path / "mask.pgm"),
        }) + "\n",
        encoding="utf-8",
    )

    code = train_main([
        "--train-jsonl",
        str(manifest),
        "--distill",
    ])

    captured = capsys.readouterr()
    assert code == 2
    assert "--teacher-logits-jsonl is required when --distill is set" in captured.err


def test_train_distills_tinycd_from_cached_teacher_logits(tmp_path, capsys):
    before = tmp_path / "before.ppm"
    after = tmp_path / "after.ppm"
    mask = tmp_path / "mask.pgm"
    before.write_bytes((FIXTURES / "before.ppm").read_bytes())
    after.write_bytes((FIXTURES / "after.ppm").read_bytes())
    mask.write_bytes(MASK_PGM)

    train_jsonl = tmp_path / "train.jsonl"
    train_jsonl.write_text(
        json.dumps({
            "id": "sample",
            "image_t1": str(before),
            "image_t2": str(after),
            "images": [str(before), str(after)],
            "mask": str(mask),
        }) + "\n",
        encoding="utf-8",
    )

    logits_path = tmp_path / "sample_logits.npy"
    np.save(
        logits_path,
        np.array([
            [[4.0, 0.0], [4.0, 0.0]],
            [[0.0, 4.0], [0.0, 4.0]],
            [[0.0, 0.0], [0.0, 0.0]],
        ], dtype=np.float32),
    )
    teacher_jsonl = tmp_path / "teacher_logits.jsonl"
    teacher_jsonl.write_text(
        json.dumps({
            "id": "sample",
            "teacher_logits": str(logits_path),
        }) + "\n",
        encoding="utf-8",
    )
    output = tmp_path / "change_detector.pth"

    code = train_main([
        "--train-jsonl",
        str(train_jsonl),
        "--distill",
        "--teacher-logits-jsonl",
        str(teacher_jsonl),
        "--alpha",
        "0.3",
        "--temperature",
        "4.0",
        "--output",
        str(output),
        "--epochs",
        "1",
        "--batch-size",
        "1",
        "--max-steps",
        "1",
        "--input-size",
        "2,2",
        "--device",
        "cpu",
        "--precision",
        "fp32",
    ])

    assert code == 0
    result = json.loads(capsys.readouterr().out)
    assert result["training_method"] == "fp32 supervised + distillation"
    assert result["distillation"] == {
        "enabled": True,
        "teacher_logits_jsonl": str(teacher_jsonl.resolve()),
        "alpha": 0.3,
        "temperature": 4.0,
    }
    assert output.is_file()


def test_evaluate_dry_run_reports_change_detection_plan(capsys):
    code = evaluate_main(["--dry-run", "--dataset", "LEVIR-MCI"])

    assert code == 0
    plan = json.loads(capsys.readouterr().out)
    assert plan["action"] == "evaluate"
    assert plan["module"] == "change_detection"
    assert plan["dataset"] == "LEVIR-MCI"
    assert plan["metrics"] == ["miou"]


def test_evaluate_prediction_masks_against_references(tmp_path, capsys):
    prediction_mask = tmp_path / "prediction.pgm"
    reference_mask = tmp_path / "reference.pgm"
    prediction_mask.write_bytes(MASK_PGM)
    reference_mask.write_bytes(MASK_PGM)
    predictions = tmp_path / "predictions.jsonl"
    references = tmp_path / "references.jsonl"
    output = tmp_path / "metrics.json"
    predictions.write_text(
        json.dumps({"id": "sample", "mask": str(prediction_mask)}) + "\n",
        encoding="utf-8",
    )
    references.write_text(
        json.dumps({"id": "sample", "mask": str(reference_mask)}) + "\n",
        encoding="utf-8",
    )

    code = evaluate_main([
        "--predictions",
        str(predictions),
        "--references",
        str(references),
        "--output",
        str(output),
    ])

    assert code == 0
    result = json.loads(capsys.readouterr().out)
    assert result["evaluated_samples"] == 1
    assert result["metrics"]["miou"] == 1.0
    assert result["metrics"]["iou_change"] == 1.0
    assert json.loads(output.read_text(encoding="utf-8")) == result

