import json
from pathlib import Path

from modules.change_captioning.scripts.evaluate import main as evaluate_main
from modules.change_captioning.scripts.train import main as train_main


FIXTURES = Path(__file__).parent / "fixtures"


def test_train_dry_run_reports_change_captioning_plan(capsys):
    code = train_main(["--dry-run"])

    assert code == 0
    plan = json.loads(capsys.readouterr().out)
    assert plan["action"] == "train"
    assert plan["module"] == "change_captioning"
    assert plan["training_method"] == "8-bit QLoRA"
    assert plan["dataset"] == "LEVIR-MCI"


def test_train_prepare_only_writes_levir_conversations(tmp_path, capsys):
    data_root = tmp_path / "levir_mci"
    (data_root / "A").mkdir(parents=True)
    (data_root / "B").mkdir()
    before = data_root / "A" / "sample.ppm"
    after = data_root / "B" / "sample.ppm"
    before.write_bytes((FIXTURES / "before.ppm").read_bytes())
    after.write_bytes((FIXTURES / "after.ppm").read_bytes())
    (data_root / "annotations.json").write_text(
        json.dumps([
            {
                "id": "sample",
                "image_t1": "A/sample.ppm",
                "image_t2": "B/sample.ppm",
                "captions": ["新增建筑", "道路发生变化"],
            }
        ], ensure_ascii=False),
        encoding="utf-8",
    )
    output = tmp_path / "prepared.jsonl"

    code = train_main([
        "--prepare-only",
        "--data-root",
        str(data_root),
        "--prepared-output",
        str(output),
    ])

    assert code == 0
    summary = json.loads(capsys.readouterr().out)
    assert summary["prepared_samples"] == 2
    records = [
        json.loads(line)
        for line in output.read_text(encoding="utf-8").splitlines()
    ]
    assert [record["caption"] for record in records] == [
        "新增建筑",
        "道路发生变化",
    ]
    assert records[0]["messages"][0]["content"].count("<image>") == 2
    assert records[0]["images"] == [str(before.resolve()), str(after.resolve())]


def test_evaluate_dry_run_reports_change_captioning_plan(capsys):
    code = evaluate_main(["--dry-run", "--dataset", "LEVIR-MCI"])

    assert code == 0
    plan = json.loads(capsys.readouterr().out)
    assert plan["action"] == "evaluate"
    assert plan["module"] == "change_captioning"
    assert plan["dataset"] == "LEVIR-MCI"
    assert plan["metrics"] == ["bleu_4", "meteor", "rouge_l", "cider_d"]


def test_evaluate_predictions_against_reference_jsonl(tmp_path, capsys):
    predictions = tmp_path / "predictions.jsonl"
    references = tmp_path / "references.jsonl"
    output = tmp_path / "metrics.json"
    predictions.write_text(
        json.dumps({"id": "sample", "caption": "new building"}) + "\n",
        encoding="utf-8",
    )
    references.write_text(
        json.dumps({
            "id": "sample",
            "references": ["new building", "a new building appears"],
        }) + "\n",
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
    assert result["metrics"]["bleu_4"] == 1.0
    assert result["metrics"]["rouge_l"] == 1.0
    assert json.loads(output.read_text(encoding="utf-8")) == result
