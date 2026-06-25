import json

from modules.change_detection.scripts.evaluate import main as evaluate_main
from modules.change_detection.scripts.train import main as train_main


def test_train_dry_run_reports_change_detection_plan(capsys):
    code = train_main(["--dry-run"])

    assert code == 0
    plan = json.loads(capsys.readouterr().out)
    assert plan["action"] == "train"
    assert plan["module"] == "change_detection"
    assert plan["model"] == "tinycd"
    assert plan["dataset"] == "LEVIR-MCI"


def test_evaluate_dry_run_reports_change_detection_plan(capsys):
    code = evaluate_main(["--dry-run", "--dataset", "LEVIR-MCI"])

    assert code == 0
    plan = json.loads(capsys.readouterr().out)
    assert plan["action"] == "evaluate"
    assert plan["module"] == "change_detection"
    assert plan["dataset"] == "LEVIR-MCI"
    assert plan["metrics"] == ["miou"]

