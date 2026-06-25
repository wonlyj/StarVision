import json

from scripts.evaluate import main as evaluate_main
from scripts.accept_module import main as accept_main
from scripts.run import main as run_main, parse_images
from scripts.train_module import main as train_main


def test_parse_images_supports_named_and_unnamed_paths():
    assert parse_images(["scene.png"]) == {"image": "scene.png"}
    assert parse_images([
        "image_t1=before.png",
        "image_t2=after.png",
    ]) == {
        "image_t1": "before.png",
        "image_t2": "after.png",
    }


def test_run_list_tools_succeeds_before_modules_are_integrated(capsys):
    code = run_main(["--list-tools", "--no-mllm", "--json"])

    assert code == 0
    assert json.loads(capsys.readouterr().out) == {}


def test_training_dry_run_reports_dispatch_plan(capsys):
    code = train_main([
        "--module",
        "change_detection",
        "--dry-run",
        "--precision",
        "fp16",
    ])

    assert code == 0
    plan = json.loads(capsys.readouterr().out)
    assert plan["action"] == "train"
    assert plan["module"] == "change_detection"
    assert plan["arguments"] == ["--precision", "fp16"]


def test_evaluation_dry_run_supports_all_modules(capsys):
    code = evaluate_main([
        "--module",
        "all",
        "--dataset",
        "VRSBench",
        "--dry-run",
    ])

    assert code == 0
    plans = json.loads(capsys.readouterr().out)
    assert len(plans) == 6
    assert all(
        plan["arguments"][-2:] == ["--dataset", "VRSBench"]
        for plan in plans
    )


def test_unimplemented_module_script_fails_explicitly(capsys):
    code = train_main(["--module", "change_detection"])

    assert code == 2
    assert "not implemented" in capsys.readouterr().err


def test_acceptance_cli_reports_placeholder_module(capsys):
    code = accept_main([
        "--module",
        "change_detection",
        "--json",
        "--skip-script-dry-run",
    ])

    assert code == 1
    report = json.loads(capsys.readouterr().out)
    assert report["status"] == "fail"
    assert report["reports"][0]["module"] == "change_detection"


def test_acceptance_mock_requires_smoke(capsys):
    code = accept_main([
        "--module",
        "change_detection",
        "--mock",
    ])

    assert code == 2
    assert "--mock requires --smoke" in capsys.readouterr().err
