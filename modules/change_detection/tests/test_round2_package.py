import hashlib
import json
import subprocess
from pathlib import Path


ROOT = Path(__file__).resolve().parents[3]
PACKAGE = ROOT / "docs" / "training-execution" / "change_detection-round2"


def test_round2_package_declares_binary_student_and_real_teacher_logits():
    manifest = json.loads((PACKAGE / "immutable-manifest.json").read_text(encoding="utf-8"))

    assert manifest["module"] == "change_detection"
    assert manifest["execution_readiness"]["ready"] is True
    assert manifest["student_contract"]["num_classes"] == 2
    assert manifest["student_contract"]["class_names"] == ["background", "change"]
    assert manifest["teacher_contract"]["num_classes"] == 3
    assert manifest["teacher_contract"]["output_kind"] == "raw_logits"
    assert manifest["teacher_contract"]["binary_collapse"] == "temperature_logsumexp"
    assert manifest["teacher_contract"]["source_sha256"]["model/pretrained/mit_b1.pth"] == (
        "26f8b1a980ad08ddda46f82ba5008b2f6322f11939d59313285c4b477bfe60b1"
    )
    assert manifest["artifacts"]["commit_training_outputs_to_git"] is False
    assert manifest["dataset_contract"]["expected_source_samples"]["train"] == 6815
    assert manifest["dataset_contract"]["expected_prepared_samples"]["train"] == 6811
    exclusions = manifest["dataset_contract"]["approved_train_exclusions"]
    assert len(exclusions) == 4
    assert all(len(item["content_sha256"]) == 64 for item in exclusions)
    assert manifest["stages"] == [
        "preflight",
        "prepare",
        "baseline",
        "teacher-export",
        "teacher-audit",
        "distill-screen",
        "finalize",
        "replicate",
        "evaluate",
        "freeze",
    ]


def test_round2_wrapper_is_single_strict_entrypoint():
    wrapper = (PACKAGE / "run_round2.sh").read_text(encoding="utf-8")
    control = (PACKAGE / "control_utils.py").read_text(encoding="utf-8")
    entrypoint = wrapper + control

    assert "set -Eeuo pipefail" in wrapper
    assert "export_change_agent_logits" in wrapper
    assert "audit_teacher" in wrapper
    assert "--resume-from-checkpoint" in wrapper
    assert "teacher-approved.json" in wrapper
    assert "recipe-selection.json" in wrapper
    assert "TARGET_SEED" in wrapper
    assert "replicate requires --seed 17 or --seed 73" in wrapper
    assert "uname -s" in wrapper
    assert "WSL2" in wrapper
    assert "MINGW" in wrapper
    assert "MSYS" in wrapper
    assert "CYGWIN" in wrapper
    assert "/usr/lib/wsl/lib/nvidia-smi" in wrapper
    assert "round2 platform=" in wrapper
    assert "round2 python=" in entrypoint
    assert "round2 cuda=" in entrypoint
    assert "round2 output_root=" in entrypoint
    assert "run-git-head.txt" in wrapper
    assert "apply-approved-exclusions" in wrapper
    assert "split-exclusions.json" in wrapper
    assert "teacher_manifest_sha256" in control
    assert "teacher_audit_sha256" in control
    for replaced_by_python in (
        "sha256sum",
        'find "$OUTPUT_ROOT"',
        "sort -z",
        "xargs -0",
        "date -u",
    ):
        assert replaced_by_python not in wrapper
    for forbidden in ("pip install", "conda install", "git push", "curl ", "wget "):
        assert forbidden not in wrapper


def test_round2_minimum_revision_is_real_and_matches_wrapper():
    manifest = json.loads((PACKAGE / "immutable-manifest.json").read_text(encoding="utf-8"))
    revision = manifest["code_identity"]["minimum_ancestor_revision"]
    wrapper = (PACKAGE / "run_round2.sh").read_text(encoding="utf-8")

    assert revision in wrapper
    subprocess.run(
        ["git", "-C", str(ROOT), "merge-base", "--is-ancestor", revision, "HEAD"],
        check=True,
    )


def test_round2_package_is_forced_to_lf_by_git_attributes():
    attributes = (ROOT / ".gitattributes").read_text(encoding="utf-8")

    assert "docs/training-execution/change_detection-round2/** text eol=lf" in attributes


def test_round2_package_text_files_have_lf_line_endings():
    for path in PACKAGE.iterdir():
        if path.is_file():
            assert b"\r\n" not in path.read_bytes(), path.name


def test_round2_package_sha256s_match():
    entries = {}
    for line in (PACKAGE / "SHA256SUMS").read_text(encoding="utf-8").splitlines():
        digest, relative = line.split("  ", 1)
        entries[relative] = digest
    expected_files = {
        "README.md",
        "agent-prompt.md",
        "control_utils.py",
        "final-selection.template.json",
        "immutable-manifest.json",
        "machine-constraints.md",
        "run_round2.sh",
    }
    assert set(entries) == expected_files
    for relative, expected in entries.items():
        actual = hashlib.sha256((PACKAGE / relative).read_bytes()).hexdigest()
        assert actual == expected
