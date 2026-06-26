import json
from pathlib import Path

from modules.visual_qa.scripts.evaluate import main as evaluate_main
from modules.visual_qa.scripts.train import main as train_main


FIXTURES = Path(__file__).parent / "fixtures"


def test_train_dry_run_reports_visual_qa_plan(capsys):
    code = train_main(["--dry-run"])

    assert code == 0
    plan = json.loads(capsys.readouterr().out)
    assert plan["action"] == "train"
    assert plan["module"] == "visual_qa"
    assert plan["training_method"] == "8-bit QLoRA"
    assert plan["dataset"] == "VRSBench"


def test_train_prepare_only_writes_vqa_conversations(tmp_path, capsys):
    data_root = tmp_path / "vrsbench"
    image_dir = data_root / "Images"
    image_dir.mkdir(parents=True)
    scene = image_dir / "scene.png"
    scene.write_bytes((FIXTURES / "scene.png").read_bytes())
    (data_root / "annotations.json").write_text(
        json.dumps([
            {
                "id": "sample",
                "image": "Images/scene.png",
                "question": "How many ships are visible?",
                "answer": "2",
                "question_type": "quantity",
            }
        ]),
        encoding="utf-8",
    )
    output = tmp_path / "prepared.jsonl"

    code = train_main([
        "--prepare-only",
        "--data-root",
        str(data_root),
        "--prepared-output",
        str(output),
        "--language",
        "en",
    ])

    assert code == 0
    summary = json.loads(capsys.readouterr().out)
    assert summary["prepared_samples"] == 1
    records = [
        json.loads(line)
        for line in output.read_text(encoding="utf-8").splitlines()
    ]
    assert records[0]["answer"] == "2"
    assert records[0]["question_type"] == "quantity"
    assert "<image>" not in records[0]["messages"][0]["content"]
    assert records[0]["images"] == [str(scene.resolve())]


def test_train_prepare_only_accepts_vrsbench_train_conversations(tmp_path, capsys):
    data_root = tmp_path / "vrsbench"
    image_dir = data_root / "Images_train"
    image_dir.mkdir(parents=True)
    scene = image_dir / "scene.png"
    scene.write_bytes((FIXTURES / "scene.png").read_bytes())
    (data_root / "VRSBench_train.json").write_text(
        json.dumps([
            {
                "id": "sample",
                "image": "scene.png",
                "conversations": [
                    {
                        "from": "human",
                        "value": "<image>\n[caption] describe this image",
                    },
                    {"from": "gpt", "value": "caption target"},
                    {
                        "from": "human",
                        "value": (
                            "<image>\n[vqa] How many ships are visible? "
                            "A short answer to the question is"
                        ),
                    },
                    {"from": "gpt", "value": "2"},
                ],
            }
        ]),
        encoding="utf-8",
    )
    output = tmp_path / "prepared_train.jsonl"

    code = train_main([
        "--prepare-only",
        "--data-root",
        str(data_root),
        "--annotation-file",
        "VRSBench_train.json",
        "--prepared-output",
        str(output),
        "--language",
        "en",
    ])

    assert code == 0
    summary = json.loads(capsys.readouterr().out)
    assert summary["prepared_samples"] == 1
    record = json.loads(output.read_text(encoding="utf-8").strip())
    assert record["answer"] == "2"
    assert record["question"] == "How many ships are visible?"
    assert record["question_type"] == "quantity"
    assert record["images"] == [str(scene.resolve())]


def test_train_prepare_only_accepts_vrsbench_eval_vqa_format(tmp_path, capsys):
    data_root = tmp_path / "vrsbench"
    image_dir = data_root / "Images_val"
    image_dir.mkdir(parents=True)
    scene = image_dir / "eval_scene.png"
    scene.write_bytes((FIXTURES / "scene.png").read_bytes())
    (data_root / "VRSBench_EVAL_vqa.json").write_text(
        json.dumps([
            {
                "image_id": "eval_scene.png",
                "question": "What color are the vehicles?",
                "ground_truth": "Yellow",
                "question_id": 7,
                "type": "object color",
            }
        ]),
        encoding="utf-8",
    )
    output = tmp_path / "prepared_eval.jsonl"

    code = train_main([
        "--prepare-only",
        "--data-root",
        str(data_root),
        "--annotation-file",
        "VRSBench_EVAL_vqa.json",
        "--prepared-output",
        str(output),
        "--language",
        "en",
    ])

    assert code == 0
    summary = json.loads(capsys.readouterr().out)
    assert summary["prepared_samples"] == 1
    record = json.loads(output.read_text(encoding="utf-8").strip())
    assert record["answer"] == "Yellow"
    assert record["question_type"] == "color"
    assert record["images"] == [str(scene.resolve())]


def test_evaluate_dry_run_reports_visual_qa_plan(capsys):
    code = evaluate_main(["--dry-run", "--dataset", "VRSBench"])

    assert code == 0
    plan = json.loads(capsys.readouterr().out)
    assert plan["action"] == "evaluate"
    assert plan["module"] == "visual_qa"
    assert plan["dataset"] == "VRSBench"
    assert plan["metrics"] == [
        "accuracy",
        "accuracy_by_type",
        "refusal_accuracy",
    ]


def test_evaluate_predictions_against_reference_jsonl(tmp_path, capsys):
    predictions = tmp_path / "predictions.jsonl"
    references = tmp_path / "references.jsonl"
    output = tmp_path / "metrics.json"
    predictions.write_text(
        json.dumps({"id": "sample", "answer": "2", "refusal": False}) + "\n",
        encoding="utf-8",
    )
    references.write_text(
        json.dumps({
            "id": "sample",
            "question": "How many ships are visible?",
            "answer": "2",
            "question_type": "quantity",
            "refusal": False,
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
    assert result["metrics"]["accuracy"] == 1.0
    assert result["metrics"]["accuracy_by_type"]["quantity"] == 1.0
    assert result["metrics"]["refusal_accuracy"] == 1.0
    assert json.loads(output.read_text(encoding="utf-8")) == result
