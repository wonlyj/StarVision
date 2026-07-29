"""Tests for the isolated object-counting stride diagnostic entry point."""

from __future__ import annotations

from pathlib import Path
import hashlib
import json

import pytest
import torch
from PIL import Image

from modules.object_counting.scripts import diagnose_stride_failure as diagnostic
from modules.object_counting.src.model import build_detector


@pytest.fixture(autouse=True)
def _isolate_project_root(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Keep test evidence external to a synthetic project root."""
    project_root = tmp_path / "project-root"
    project_root.mkdir()
    monkeypatch.setattr(diagnostic, "DIAGNOSTIC_FORBIDDEN_ROOT", project_root)
    original_git_value = diagnostic._git_value

    def clean_git_value(*arguments: str) -> str | None:
        if arguments == ("status", "--short"):
            return ""
        return original_git_value(*arguments)

    monkeypatch.setattr(diagnostic, "_git_value", clean_git_value)


def _write_fixture(tmp_path: Path) -> tuple[Path, Path, Path, Path]:
    data_root = tmp_path / "VRSBench"
    image_dir = data_root / "Images_train"
    image_dir.mkdir(parents=True)
    Image.new("RGB", (64, 64), color=(20, 80, 120)).save(
        image_dir / "sample.png"
    )
    manifest = tmp_path / "train.jsonl"
    manifest.write_text(
        json.dumps({
            "image": "Images_train/sample.png",
            "boxes": [[0.1, 0.1, 0.4, 0.4]],
            "labels": [0],
            "scores": [1.0],
            "sample_id": "fixture/sample",
            "is_soft": False,
        }) + "\n",
        encoding="utf-8",
    )
    config = tmp_path / "config.json"
    config.write_text(
        json.dumps({
            "device": "cpu",
            "precision": "fp32",
            "input_size": [64, 64],
            "model_width": 4,
            "model_architecture": "tiny_multiscale",
            "class_names": ["vehicle"],
            "training": {
                "seed": 73,
                "epochs": 120,
                "augmentation_seed": 42,
                "class_balanced_sampling": True,
                "augmentation": {},
                "loss": {
                    "box_weight": 1.0,
                    "objectness_weight": 1.0,
                    "class_weight": 1.0,
                    "no_object_weight": 0.2,
                    "hard_label_weight": 1.0,
                    "distill_weight": 0.1,
                    "count_loss_weight": 0.1,
                },
            },
        }),
        encoding="utf-8",
    )
    formal_root = tmp_path / "formal-run"
    formal_root.mkdir()
    return data_root, manifest, config, formal_root


def _base_args(
    tmp_path: Path,
    *,
    output_dir: Path | None = None,
) -> tuple[list[str], Path, Path]:
    data_root, manifest, config, formal_root = _write_fixture(tmp_path)
    diagnostic_root = output_dir or tmp_path / "diagnostic"
    return [
        "--train-manifest",
        str(manifest),
        "--data-root",
        str(data_root),
        "--config",
        str(config),
        "--formal-output-root",
        str(formal_root),
        "--output-dir",
        str(diagnostic_root),
        "--device",
        "cpu",
        "--epochs",
        "1",
        "--max-batches-per-epoch",
        "1",
        "--num-workers",
        "0",
    ], diagnostic_root, formal_root


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _lifecycle_args(
    tmp_path: Path,
) -> tuple[list[str], Path, Path]:
    args, diagnostic_root, _ = _base_args(tmp_path)
    manifest = Path(args[args.index("--train-manifest") + 1])
    source_train_manifest = tmp_path / "source_train.jsonl"
    source_train_manifest.write_bytes(manifest.read_bytes())
    source_val_manifest = tmp_path / "source_val.jsonl"
    source_val_manifest.write_bytes(manifest.read_bytes())
    config_path = Path(args[args.index("--config") + 1])
    resolved_config = diagnostic._load_config(config_path)
    resolved_config["training"]["dev_fraction"] = 0.0
    config_path.write_text(
        json.dumps(resolved_config),
        encoding="utf-8",
    )
    data_identity = {
        "source_train_manifest_sha256": _sha256(source_train_manifest),
        "source_val_manifest_sha256": _sha256(source_val_manifest),
        "fixed_train_manifest_sha256": _sha256(manifest),
        "fixed_dev_manifest_sha256": _sha256(source_val_manifest),
    }
    run_identity = {
        "recipe": "supervised",
        "seed": 73,
        "learning_rate": "0.001",
        "model_width": 4,
        "count_loss_weight": "0.1",
        "batch_size": 16,
        "augmentation_seed": 42,
        "epochs": 120,
        "data_artifact_sha256": data_identity,
    }
    run_identity_file = tmp_path / "run_identity.json"
    run_identity_file.write_text(
        json.dumps(run_identity),
        encoding="utf-8",
    )
    checkpoint = tmp_path / "checkpoint-copy.pth"
    model = build_detector(
        architecture="tiny_multiscale",
        class_names=["vehicle"],
        width=4,
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    scheduler = diagnostic._build_learning_rate_scheduler(
        optimizer,
        training_config=resolved_config["training"],
        total_epochs=120,
    )
    for _ in range(11):
        optimizer.step()
        scheduler.step()
    scaler = torch.amp.GradScaler("cuda", enabled=False)
    torch.save({
        "state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": scheduler.state_dict(),
        "scaler_state_dict": scaler.state_dict(),
        "class_names": ["vehicle"],
        "model_config": {
            "width": 4,
            "architecture": "tiny_multiscale",
        },
        "epoch": 11,
        "run_identity": run_identity,
        "training_config": resolved_config,
        "python_random_state": __import__("random").getstate(),
        "torch_random_state": torch.get_rng_state(),
    }, checkpoint)
    return [
        *args,
        "--probe",
        "lifecycle",
        "--source-train-manifest",
        str(source_train_manifest),
        "--source-val-manifest",
        str(source_val_manifest),
        "--checkpoint",
        str(checkpoint),
        "--run-identity-file",
        str(run_identity_file),
        "--expected-manifest-sha256",
        _sha256(manifest),
        "--expected-checkpoint-sha256",
        _sha256(checkpoint),
        "--expected-checkpoint-epoch",
        "11",
        "--diagnostic-only",
    ], diagnostic_root, checkpoint


def test_dry_run_reports_plan_without_creating_output(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    args, diagnostic_root, _ = _base_args(tmp_path)

    exit_code = diagnostic.main([*args, "--probe", "matrix", "--dry-run"])

    assert exit_code == 0
    assert not diagnostic_root.exists()
    plan = json.loads(capsys.readouterr().out)
    assert [item["name"] for item in plan["experiments"]] == [
        "single_process_no_pin",
        "workers_no_pin",
        "workers_with_pin",
    ]
    assert plan["diagnostic_only"] is True


def test_rejects_output_inside_formal_training_root(tmp_path: Path) -> None:
    args, _, formal_root = _base_args(tmp_path)
    output_index = args.index("--output-dir") + 1
    args[output_index] = str(formal_root / "diagnostic")

    exit_code = diagnostic.main([*args, "--probe", "image", "--diagnostic-only"])

    assert exit_code == 2
    assert not (formal_root / "diagnostic").exists()


def test_rejects_output_inside_project_root(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    args, _, _ = _base_args(tmp_path)
    monkeypatch.setattr(
        diagnostic,
        "DIAGNOSTIC_FORBIDDEN_ROOT",
        diagnostic.PROJECT_ROOT,
    )
    project_output = diagnostic.PROJECT_ROOT / ".tmp" / "forbidden-diagnostic"
    output_index = args.index("--output-dir") + 1
    args[output_index] = str(project_output)

    exit_code = diagnostic.main([*args, "--probe", "image", "--diagnostic-only"])

    assert exit_code == 2
    assert not project_output.exists()


def test_rejects_dirty_git_before_creating_output(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    args, diagnostic_root, _ = _base_args(tmp_path)
    monkeypatch.setattr(
        diagnostic,
        "_git_value",
        lambda *arguments: (
            " M modules/object_counting/src/training.py"
            if arguments == ("status", "--short")
            else "test-value"
        ),
    )

    exit_code = diagnostic.main([*args, "--probe", "image", "--diagnostic-only"])

    assert exit_code == 2
    assert not diagnostic_root.exists()


def test_exact_stride_failure_writes_traceback_and_sample_context(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    args, diagnostic_root, _ = _base_args(tmp_path)

    def fail_getitem(
        self: object,
        index: int,
    ) -> dict[str, object]:
        del self, index
        raise ValueError("mismatch in length of strides and shape")

    monkeypatch.setattr(
        diagnostic.DetectionManifestDataset,
        "__getitem__",
        fail_getitem,
    )

    exit_code = diagnostic.main([
        *args,
        "--probe",
        "image",
        "--diagnostic-only",
    ])

    assert exit_code == 2
    summary = json.loads(
        (diagnostic_root / "summary.json").read_text(encoding="utf-8")
    )
    assert summary["status"] == "failed"
    result = summary["experiments"][0]
    assert result["error_type"] == "DiagnosticSampleError"
    assert result["sample_id"] == "fixture/sample"
    traceback_text = (
        diagnostic_root
        / "experiments"
        / "image_direct"
        / "traceback.txt"
    ).read_text(encoding="utf-8")
    assert "mismatch in length of strides and shape" in traceback_text
    assert "fixture/sample" in traceback_text
    assert "fail_getitem" in traceback_text


def test_matrix_stops_after_first_failed_experiment(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    args, diagnostic_root, _ = _base_args(tmp_path)

    def fail_getitem(
        self: object,
        index: int,
    ) -> dict[str, object]:
        del self, index
        raise ValueError("mismatch in length of strides and shape")

    monkeypatch.setattr(
        diagnostic.DetectionManifestDataset,
        "__getitem__",
        fail_getitem,
    )

    exit_code = diagnostic.main([
        *args,
        "--probe",
        "matrix",
        "--diagnostic-only",
    ])

    assert exit_code == 2
    summary = json.loads(
        (diagnostic_root / "summary.json").read_text(encoding="utf-8")
    )
    assert [item["name"] for item in summary["experiments"]] == [
        "single_process_no_pin"
    ]
    assert not (
        diagnostic_root / "experiments" / "workers_no_pin"
    ).exists()


def test_model_probe_is_read_only_for_checkpoint(tmp_path: Path) -> None:
    args, diagnostic_root, _ = _base_args(tmp_path)
    manifest = Path(args[args.index("--train-manifest") + 1])
    config_path = Path(args[args.index("--config") + 1])
    resolved_config = diagnostic._load_config(config_path)
    run_identity = {
        "recipe": "supervised",
        "seed": 73,
        "learning_rate": "0.001",
        "model_width": 4,
        "count_loss_weight": "0.1",
        "batch_size": 16,
        "augmentation_seed": 42,
        "epochs": 120,
        "data_artifact_sha256": {
            "fixed_train_manifest_sha256": _sha256(manifest),
        },
    }
    run_identity_file = tmp_path / "run_identity.json"
    run_identity_file.write_text(
        json.dumps(run_identity),
        encoding="utf-8",
    )
    checkpoint = tmp_path / "checkpoint-copy.pth"
    model = build_detector(
        architecture="tiny_multiscale",
        class_names=["vehicle"],
        width=4,
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    scheduler = diagnostic._build_learning_rate_scheduler(
        optimizer,
        training_config=resolved_config["training"],
        total_epochs=120,
    )
    for _ in range(11):
        optimizer.step()
        scheduler.step()
    scaler = torch.amp.GradScaler("cuda", enabled=False)
    torch.save({
        "state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": scheduler.state_dict(),
        "scaler_state_dict": scaler.state_dict(),
        "class_names": ["vehicle"],
        "model_config": {
            "width": 4,
            "architecture": "tiny_multiscale",
        },
        "epoch": 11,
        "run_identity": run_identity,
        "training_config": resolved_config,
        "python_random_state": __import__("random").getstate(),
        "torch_random_state": torch.get_rng_state(),
    }, checkpoint)
    digest_before = _sha256(checkpoint)

    exit_code = diagnostic.main([
        *args,
        "--probe",
        "model",
        "--checkpoint",
        str(checkpoint),
        "--run-identity-file",
        str(run_identity_file),
        "--expected-manifest-sha256",
        _sha256(manifest),
        "--expected-checkpoint-sha256",
        digest_before,
        "--expected-checkpoint-epoch",
        "11",
        "--diagnostic-only",
    ])

    assert exit_code == 0
    assert _sha256(checkpoint) == digest_before
    summary = json.loads(
        (diagnostic_root / "summary.json").read_text(encoding="utf-8")
    )
    assert summary["status"] == "passed"
    assert summary["inputs"]["checkpoint_sha256"] == digest_before
    assert summary["experiments"][0]["optimizer_steps"] == 1
    assert summary["experiments"][0]["start_epoch"] == 11
    assert summary["experiments"][0]["restored_scheduler_state"] is True
    assert summary["experiments"][0]["restored_rng_state"] is True
    assert summary["experiments"][0]["learning_rates"][0]["epoch"] == 12
    expected_factor = 0.5 * (
        1.0 + __import__("math").cos(__import__("math").pi * 7.0 / 115.0)
    )
    assert summary["experiments"][0]["learning_rates"][0][
        "learning_rate"
    ] == pytest.approx(1e-3 * expected_factor)

    wrong_epoch_output = tmp_path / "wrong-epoch-diagnostic"
    wrong_epoch_args = list(args)
    wrong_epoch_args[wrong_epoch_args.index("--output-dir") + 1] = str(
        wrong_epoch_output
    )
    wrong_epoch_exit = diagnostic.main([
        *wrong_epoch_args,
        "--probe",
        "model",
        "--checkpoint",
        str(checkpoint),
        "--run-identity-file",
        str(run_identity_file),
        "--expected-manifest-sha256",
        _sha256(manifest),
        "--expected-checkpoint-sha256",
        digest_before,
        "--expected-checkpoint-epoch",
        "10",
        "--diagnostic-only",
    ])
    assert wrong_epoch_exit == 2
    assert not wrong_epoch_output.exists()


def test_model_failure_records_stage_and_batch_context(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    args, diagnostic_root, _ = _base_args(tmp_path)
    manifest = Path(args[args.index("--train-manifest") + 1])
    config_path = Path(args[args.index("--config") + 1])
    resolved_config = diagnostic._load_config(config_path)
    run_identity = {
        "recipe": "supervised",
        "seed": 73,
        "learning_rate": "0.001",
        "model_width": 4,
        "count_loss_weight": "0.1",
        "batch_size": 16,
        "augmentation_seed": 42,
        "epochs": 120,
        "data_artifact_sha256": {
            "fixed_train_manifest_sha256": _sha256(manifest),
        },
    }
    run_identity_file = tmp_path / "run_identity.json"
    run_identity_file.write_text(json.dumps(run_identity), encoding="utf-8")
    checkpoint = tmp_path / "checkpoint-copy.pth"
    model = build_detector(
        architecture="tiny_multiscale",
        class_names=["vehicle"],
        width=4,
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    scheduler = diagnostic._build_learning_rate_scheduler(
        optimizer,
        training_config=resolved_config["training"],
        total_epochs=120,
    )
    for _ in range(11):
        optimizer.step()
        scheduler.step()
    scaler = torch.amp.GradScaler("cuda", enabled=False)
    checkpoint_payload = {
        "state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": scheduler.state_dict(),
        "scaler_state_dict": scaler.state_dict(),
        "class_names": ["vehicle"],
        "model_config": {
            "width": 4,
            "architecture": "tiny_multiscale",
        },
        "epoch": 11,
        "run_identity": run_identity,
        "training_config": resolved_config,
        "python_random_state": __import__("random").getstate(),
        "torch_random_state": torch.get_rng_state(),
    }
    torch.save(checkpoint_payload, checkpoint)
    loaded_model, metadata = diagnostic.load_detector_checkpoint(str(checkpoint))

    def fail_forward(images: torch.Tensor) -> torch.Tensor:
        del images
        raise ValueError("mismatch in length of strides and shape")

    monkeypatch.setattr(loaded_model, "forward", fail_forward)
    monkeypatch.setattr(
        diagnostic,
        "load_detector_checkpoint",
        lambda _: (loaded_model, metadata),
    )

    exit_code = diagnostic.main([
        *args,
        "--probe",
        "model",
        "--checkpoint",
        str(checkpoint),
        "--run-identity-file",
        str(run_identity_file),
        "--expected-manifest-sha256",
        _sha256(manifest),
        "--expected-checkpoint-sha256",
        _sha256(checkpoint),
        "--expected-checkpoint-epoch",
        "11",
        "--diagnostic-only",
    ])

    assert exit_code == 2
    summary = json.loads(
        (diagnostic_root / "summary.json").read_text(encoding="utf-8")
    )
    result = summary["experiments"][0]
    assert result["failure_stage"] == "forward"
    assert result["current_batch"]["images"]["shape"] == [1, 3, 64, 64]
    assert result["current_batch"]["targets"][0]["sample_id"] == "fixture/sample"


def test_lifecycle_probe_records_validation_stride_failure(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    args, diagnostic_root, _ = _lifecycle_args(tmp_path)

    def fail_validation(**_: object) -> dict[str, object]:
        raise ValueError("mismatch in length of strides and shape")

    monkeypatch.setattr(
        diagnostic,
        "_lifecycle_evaluate_detector",
        fail_validation,
        raising=False,
    )

    exit_code = diagnostic.main(args)

    assert exit_code == 2
    summary = json.loads(
        (diagnostic_root / "summary.json").read_text(encoding="utf-8")
    )
    result = summary["experiments"][0]
    assert result["name"] == "formal_training_lifecycle"
    assert result["failure_stage"] == "validation"
    traceback_text = (
        diagnostic_root
        / "experiments"
        / "formal_training_lifecycle"
        / "traceback.txt"
    ).read_text(encoding="utf-8")
    assert "mismatch in length of strides and shape" in traceback_text
    lifecycle_root = (
        diagnostic_root
        / "experiments"
        / "formal_training_lifecycle"
        / "lifecycle_output"
    )
    assert not (lifecycle_root / "object_detector_last.pth").exists()


def test_lifecycle_dry_run_reports_locked_source_manifests(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    args, diagnostic_root, _ = _lifecycle_args(tmp_path)
    args.remove("--diagnostic-only")
    args.append("--dry-run")

    exit_code = diagnostic.main(args)

    assert exit_code == 0
    assert not diagnostic_root.exists()
    plan = json.loads(capsys.readouterr().out)
    assert [item["name"] for item in plan["experiments"]] == [
        "formal_training_lifecycle"
    ]
    assert plan["inputs"]["source_train_manifest_sha256"]
    assert plan["inputs"]["source_val_manifest_sha256"]


def test_lifecycle_probe_writes_valid_disposable_checkpoint(
    tmp_path: Path,
) -> None:
    args, diagnostic_root, checkpoint = _lifecycle_args(tmp_path)
    checkpoint_digest = _sha256(checkpoint)

    exit_code = diagnostic.main(args)

    assert exit_code == 0
    assert _sha256(checkpoint) == checkpoint_digest
    summary = json.loads(
        (diagnostic_root / "summary.json").read_text(encoding="utf-8")
    )
    result = summary["experiments"][0]
    assert result["status"] == "passed"
    assert result["completed_epochs"] == 1
    assert result["completed_epoch"] == 12
    assert result["history_records"] == 1
    assert result["source_data_identity_validated"] is True
    assert result["input_checkpoint_sha256_before"] == checkpoint_digest
    assert result["input_checkpoint_sha256_after"] == checkpoint_digest
    artifacts = result["checkpoint_artifacts"]
    assert artifacts
    assert all(item["load_back_validated"] is True for item in artifacts)
    last_checkpoint = (
        diagnostic_root
        / "experiments"
        / "formal_training_lifecycle"
        / "lifecycle_output"
        / "object_detector_last.pth"
    )
    payload = diagnostic._torch_load_cpu(last_checkpoint)
    assert payload["epoch"] == 12
    assert payload["run_identity"] == summary["run_identity"]
    events_path = (
        diagnostic_root
        / "experiments"
        / "formal_training_lifecycle"
        / "events.jsonl"
    )
    events = [
        json.loads(line)
        for line in events_path.read_text(encoding="utf-8").splitlines()
    ]
    completed_stages = {
        item.get("stage")
        for item in events
        if item["event"] == "lifecycle_stage_completed"
    }
    assert {
        "training",
        "scheduler",
        "validation",
        "history_write",
        "checkpoint_save",
        "checkpoint_load_back",
    } <= completed_stages


def test_lifecycle_rejects_source_manifest_identity_mismatch(
    tmp_path: Path,
) -> None:
    args, diagnostic_root, _ = _lifecycle_args(tmp_path)
    source_train_manifest = Path(
        args[args.index("--source-train-manifest") + 1]
    )
    source_train_manifest.write_text(
        source_train_manifest.read_text(encoding="utf-8") + "\n",
        encoding="utf-8",
    )

    exit_code = diagnostic.main(args)

    assert exit_code == 2
    assert not diagnostic_root.exists()


def test_model_probe_rejects_run_parameter_mismatch(tmp_path: Path) -> None:
    args, diagnostic_root, _ = _base_args(tmp_path)
    manifest = Path(args[args.index("--train-manifest") + 1])
    run_identity = {
        "recipe": "supervised",
        "seed": 73,
        "learning_rate": "0.001",
        "model_width": 4,
        "count_loss_weight": "0.1",
        "batch_size": 32,
        "augmentation_seed": 42,
        "epochs": 120,
        "data_artifact_sha256": {
            "fixed_train_manifest_sha256": _sha256(manifest),
        },
    }
    run_identity_file = tmp_path / "run_identity.json"
    run_identity_file.write_text(json.dumps(run_identity), encoding="utf-8")
    checkpoint = tmp_path / "checkpoint-copy.pth"
    model = build_detector(
        architecture="tiny_multiscale",
        class_names=["vehicle"],
        width=4,
    )
    torch.save({
        "state_dict": model.state_dict(),
        "class_names": ["vehicle"],
        "model_config": {
            "width": 4,
            "architecture": "tiny_multiscale",
        },
        "epoch": 11,
        "run_identity": run_identity,
    }, checkpoint)

    exit_code = diagnostic.main([
        *args,
        "--probe",
        "model",
        "--checkpoint",
        str(checkpoint),
        "--run-identity-file",
        str(run_identity_file),
        "--expected-manifest-sha256",
        _sha256(manifest),
        "--expected-checkpoint-sha256",
        _sha256(checkpoint),
        "--expected-checkpoint-epoch",
        "11",
        "--diagnostic-only",
    ])

    assert exit_code == 2
    assert not diagnostic_root.exists()


def test_model_probe_rejects_checkpoint_from_another_run(tmp_path: Path) -> None:
    args, diagnostic_root, _ = _base_args(tmp_path)
    manifest = Path(args[args.index("--train-manifest") + 1])
    expected_identity = {
        "recipe": "supervised",
        "seed": 73,
        "data_artifact_sha256": {
            "fixed_train_manifest_sha256": _sha256(manifest),
        },
    }
    run_identity_file = tmp_path / "run_identity.json"
    run_identity_file.write_text(
        json.dumps(expected_identity),
        encoding="utf-8",
    )
    checkpoint = tmp_path / "wrong-run-copy.pth"
    model = build_detector(
        architecture="tiny_multiscale",
        class_names=["vehicle"],
        width=4,
    )
    torch.save({
        "state_dict": model.state_dict(),
        "class_names": ["vehicle"],
        "model_config": {
            "width": 4,
            "architecture": "tiny_multiscale",
        },
        "run_identity": {**expected_identity, "seed": 17},
    }, checkpoint)

    exit_code = diagnostic.main([
        *args,
        "--probe",
        "model",
        "--checkpoint",
        str(checkpoint),
        "--run-identity-file",
        str(run_identity_file),
        "--expected-manifest-sha256",
        _sha256(manifest),
        "--expected-checkpoint-sha256",
        _sha256(checkpoint),
        "--expected-checkpoint-epoch",
        "11",
        "--diagnostic-only",
    ])

    assert exit_code == 2
    assert not diagnostic_root.exists()
