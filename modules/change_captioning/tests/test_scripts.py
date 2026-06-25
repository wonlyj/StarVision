import json

from modules.change_captioning.scripts.evaluate import main as evaluate_main
from modules.change_captioning.scripts.train import main as train_main


def test_train_dry_run_reports_change_captioning_plan(capsys):
    code = train_main(["--dry-run"])

    assert code == 0
    plan = json.loads(capsys.readouterr().out)
    assert plan["action"] == "train"
    assert plan["module"] == "change_captioning"
    assert plan["training_method"] == "8-bit QLoRA"
    assert plan["dataset"] == "LEVIR-MCI"


def test_evaluate_dry_run_reports_change_captioning_plan(capsys):
    code = evaluate_main(["--dry-run", "--dataset", "LEVIR-MCI"])

    assert code == 0
    plan = json.loads(capsys.readouterr().out)
    assert plan["action"] == "evaluate"
    assert plan["module"] == "change_captioning"
    assert plan["dataset"] == "LEVIR-MCI"
    assert plan["metrics"] == ["bleu_4", "meteor", "rouge_l", "cider_d"]

