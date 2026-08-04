from modules.scene_classification.scripts.evaluate import main as evaluate_main
from modules.scene_classification.scripts.prepare_data import main as prepare_main
from modules.scene_classification.scripts.train import main as train_main


def test_scene_script_dry_runs(capsys) -> None:
    assert prepare_main(["--data-root", "NWPU", "--output-dir", "manifests", "--dry-run"]) == 0
    assert train_main(["--data-root", "NWPU", "--output-dir", "outputs", "--dry-run"]) == 0
    assert evaluate_main([
        "--data-root", "NWPU",
        "--manifest", "val.jsonl",
        "--encoder-checkpoint", "encoder.pth",
        "--checkpoint", "head.pth",
        "--dry-run",
    ]) == 0
    output = capsys.readouterr().out
    assert output.count('"module": "scene_classification"') == 3
    assert output.count('"dry_run": true') == 3
