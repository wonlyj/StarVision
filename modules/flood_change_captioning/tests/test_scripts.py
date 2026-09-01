import json
from pathlib import Path

import modules.flood_change_captioning.scripts.evaluate as flood_evaluate

from modules.flood_change_captioning.scripts.prepare_data import main
from modules.flood_change_captioning.scripts.derive_xbd_parts import main as derive_xbd_parts_main
from modules.flood_change_captioning.src.dataset import derive_xbd_scene_parts
from modules.flood_change_captioning.scripts.evaluate import main as evaluate_main
from modules.flood_change_captioning.scripts.package_training import main as package_main
from modules.flood_change_captioning.scripts.run_pipeline import main as pipeline_main
from modules.flood_change_captioning.scripts.prepare_features import main as prepare_features_main


def test_prepare_data_dry_run_is_successful_without_reading_dataset(capsys):
    assert main(["--dry-run"]) == 0
    assert "R0" in capsys.readouterr().out


def test_prepare_data_refuses_to_freeze_an_ebd_only_manifest(tmp_path: Path):
    records_path = tmp_path / "records.json"
    output_path = tmp_path / "manifest.jsonl"
    records_path.write_text(json.dumps([{
        "source_dataset": "EBD", "event_id": "PAKISTAN-FLOODING", "source_split": "raw",
        "sample_stem": "scene_a", "image_t1": "pre.png", "image_t2": "post.png",
        "change_caption": "Floodwater expanded across the road.",
    }]), encoding="utf-8")

    assert main(["--records", str(records_path), "--data-root", str(tmp_path), "--output", str(output_path)]) == 2
    assert not output_path.exists()


def test_prepare_data_audits_rscc_jsonl_and_writes_blocking_report(tmp_path: Path):
    images = tmp_path / "EBD" / "EBD" / "PAKISTAN-FLOODING" / "images"
    images.mkdir(parents=True)
    (images / "PAKISTAN-FLOODING_000001_pre_disaster.png").touch()
    (images / "PAKISTAN-FLOODING_000001_post_disaster.png").touch()
    rscc_path = tmp_path / "RSCC_qvq.jsonl"
    rscc_path.write_text(json.dumps({
        "pre_image": "/home/datasets/EBD/PAKISTAN-FLOODING/images/PAKISTAN-FLOODING_000001_pre_disaster.png",
        "post_image": "/home/datasets/EBD/PAKISTAN-FLOODING/images/PAKISTAN-FLOODING_000001_post_disaster.png",
        "change_caption": "Floodwater expanded across the road.",
    }) + "\n", encoding="utf-8")
    output_path = tmp_path / "r0" / "manifest.jsonl"

    assert main([
        "--rscc-jsonl", str(rscc_path), "--data-root", str(tmp_path), "--output", str(output_path),
    ]) == 2

    report = json.loads((output_path.parent / "preflight.json").read_text(encoding="utf-8"))
    assert "missing_required_source:xBD" in report["preflight"]["failures"]
    assert not output_path.exists()
    assert (output_path.parent / "accepted.jsonl").is_file()
    assert (output_path.parent / "quarantine.jsonl").is_file()
    assert (output_path.parent / "duplicate-clusters.json").is_file()


def test_prepare_data_audits_derived_xbd_parts(tmp_path: Path):
    derived = tmp_path / "derived" / "train" / "images-w512-h512" / "midwest-flooding"
    derived.mkdir(parents=True)
    pre = "midwest-flooding_00000001_pre_disaster_part1.png"
    post = "midwest-flooding_00000001_post_disaster_part1.png"
    (derived / pre).touch()
    (derived / post).touch()
    rscc_path = tmp_path / "RSCC_qvq.jsonl"
    rscc_path.write_text(json.dumps({
        "pre_image": f"/home/datasets/xbd/images-w512-h512/midwest-flooding/images/{pre}",
        "post_image": f"/home/datasets/xbd/images-w512-h512/midwest-flooding/images/{post}",
        "change_caption": "Floodwater expanded across the road.",
    }) + "\n", encoding="utf-8")
    output_path = tmp_path / "r0" / "manifest.jsonl"

    assert main([
        "--rscc-jsonl", str(rscc_path), "--data-root", str(tmp_path), "--derived-xbd-root", str(tmp_path / "derived"),
        "--output", str(output_path),
    ]) == 2

    report = json.loads((output_path.parent / "preflight.json").read_text(encoding="utf-8"))
    assert report["preflight"]["source_counts"]["xBD"]["train"] == 1


def test_evaluation_pipeline_and_package_dry_runs_are_non_mutating():
    assert evaluate_main(["--split", "dev", "--dry-run"]) == 0
    assert evaluate_main(["--split", "test", "--dry-run"]) == 0
    assert pipeline_main(["--dry-run"]) == 0
    assert package_main(["--dry-run"]) == 0
    assert prepare_features_main(["--dry-run"]) == 0


def test_test_evaluation_rejects_predictions_with_a_missing_frozen_sample(tmp_path: Path, capsys):
    manifest = tmp_path / "manifest.jsonl"
    manifest.write_text("\n".join(json.dumps({
        "sample_id": f"sample-{index}", "source_dataset": "EBD", "split": "test", "caption": "Water expanded.",
    }) for index in range(2)) + "\n", encoding="utf-8")
    predictions = tmp_path / "predictions.jsonl"
    predictions.write_text(json.dumps({"sample_id": "sample-0", "caption": "Water expanded."}) + "\n", encoding="utf-8")

    assert evaluate_main(["--split", "test", "--manifest", str(manifest), "--predictions", str(predictions), "--output", str(tmp_path / "out")]) == 2
    assert "sample set" in capsys.readouterr().out


def test_author_metrics_require_local_sentence_t5_model(tmp_path: Path, capsys):
    manifest = tmp_path / "manifest.jsonl"
    manifest.write_text(json.dumps({
        "sample_id": "sample-0", "source_dataset": "EBD", "split": "test", "caption": "Water expanded.",
    }) + "\n", encoding="utf-8")
    predictions = tmp_path / "predictions.jsonl"
    predictions.write_text(json.dumps({"sample_id": "sample-0", "caption": "Water expanded."}) + "\n", encoding="utf-8")

    assert evaluate_main([
        "--split", "test", "--manifest", str(manifest), "--predictions", str(predictions),
        "--output", str(tmp_path / "out"), "--author-metrics",
    ]) == 2
    assert "author-st5-model" in capsys.readouterr().out


def test_author_metrics_write_report_and_blind_audit_without_changing_prediction_contract(tmp_path: Path, monkeypatch):
    manifest = tmp_path / "manifest.jsonl"
    rows = [
        {"sample_id": "sample-0", "source_dataset": "EBD", "split": "test", "caption": "Water expanded."},
        {"sample_id": "sample-1", "source_dataset": "xBD", "split": "test", "caption": "Roads flooded."},
    ]
    manifest.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    predictions = tmp_path / "predictions.jsonl"
    predictions.write_text("".join(json.dumps({"sample_id": row["sample_id"], "caption": row["caption"]}) + "\n" for row in rows), encoding="utf-8")
    st5 = tmp_path / "sentence-t5"
    st5.mkdir()

    monkeypatch.setattr(flood_evaluate, "compute_author_metrics", lambda pairs, **_: {
        "overall": {"st5_scs_percent": 77.0}, "by_source": {}, "protocol": "rscc-release-q0-p3",
    }, raising=False)

    output = tmp_path / "out"
    assert evaluate_main([
        "--split", "test", "--manifest", str(manifest), "--predictions", str(predictions),
        "--output", str(output), "--author-metrics", "--author-st5-model", str(st5),
    ]) == 0

    metrics = json.loads((output / "metrics.json").read_text(encoding="utf-8"))
    audit = [json.loads(line) for line in (output / "author_audit.jsonl").read_text(encoding="utf-8").splitlines()]
    assert metrics["author_metrics"]["overall"]["st5_scs_percent"] == 77.0
    assert [row["sample_id"] for row in audit] == ["sample-0", "sample-1"]


def test_author_metrics_dependency_failure_is_a_clear_cli_error(tmp_path: Path, monkeypatch, capsys):
    manifest = tmp_path / "manifest.jsonl"
    manifest.write_text(json.dumps({
        "sample_id": "sample-0", "source_dataset": "EBD", "split": "test", "caption": "Water expanded.",
    }) + "\n", encoding="utf-8")
    predictions = tmp_path / "predictions.jsonl"
    predictions.write_text(json.dumps({"sample_id": "sample-0", "caption": "Water expanded."}) + "\n", encoding="utf-8")
    st5 = tmp_path / "sentence-t5"
    st5.mkdir()
    monkeypatch.setattr(flood_evaluate, "compute_author_metrics", lambda *args, **kwargs: (_ for _ in ()).throw(
        RuntimeError("author metrics require evaluate and sentence-transformers")
    ), raising=False)

    assert evaluate_main([
        "--split", "test", "--manifest", str(manifest), "--predictions", str(predictions),
        "--output", str(tmp_path / "out"), "--author-metrics", "--author-st5-model", str(st5),
    ]) == 2
    assert "author metrics require evaluate" in capsys.readouterr().out


def test_derive_xbd_parts_cli_writes_only_to_the_explicit_derived_root(tmp_path: Path):
    from PIL import Image

    images = tmp_path / "raw" / "images"
    images.mkdir(parents=True)
    Image.new("RGB", (1024, 1024), "red").save(images / "midwest-flooding_00000001_pre_disaster.png")
    Image.new("RGB", (1024, 1024), "blue").save(images / "midwest-flooding_00000001_post_disaster.png")
    output_root = tmp_path / "derived"
    reference_parts = tmp_path / "reference-parts"
    derive_xbd_scene_parts(
        images / "midwest-flooding_00000001_pre_disaster.png",
        images / "midwest-flooding_00000001_post_disaster.png",
        output_dir=reference_parts,
    )

    assert derive_xbd_parts_main([
        "--images-dir", str(images), "--source-split", "train", "--output-root", str(output_root),
        "--reference-images-dir", str(images), "--reference-parts-dir", str(reference_parts),
    ]) == 0

    assert (output_root / "train" / "images-w512-h512" / "midwest-flooding" /
            "midwest-flooding_00000001_pre_disaster_part1.png").is_file()
    assert not list(images.glob("*_part*.png"))


def test_derive_xbd_parts_cli_refuses_to_run_without_an_official_reference(tmp_path: Path):
    from PIL import Image

    images = tmp_path / "raw" / "images"
    images.mkdir(parents=True)
    Image.new("RGB", (1024, 1024), "red").save(images / "midwest-flooding_00000001_pre_disaster.png")
    Image.new("RGB", (1024, 1024), "blue").save(images / "midwest-flooding_00000001_post_disaster.png")

    assert derive_xbd_parts_main([
        "--images-dir", str(images), "--source-split", "train", "--output-root", str(tmp_path / "derived"),
    ]) == 2
