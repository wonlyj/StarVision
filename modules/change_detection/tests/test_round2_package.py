import hashlib
import json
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

    assert "set -Eeuo pipefail" in wrapper
    assert "export_change_agent_logits" in wrapper
    assert "audit_teacher" in wrapper
    assert "--resume-from-checkpoint" in wrapper
    assert "teacher-approved.json" in wrapper
    assert "recipe-selection.json" in wrapper
    assert "TARGET_SEED" in wrapper
    assert "replicate requires --seed 17 or --seed 73" in wrapper
    for forbidden in ("pip install", "conda install", "git push", "curl ", "wget "):
        assert forbidden not in wrapper


def test_round2_package_sha256s_match():
    entries = {}
    for line in (PACKAGE / "SHA256SUMS").read_text(encoding="utf-8").splitlines():
        digest, relative = line.split("  ", 1)
        entries[relative] = digest
    expected_files = {
        "README.md",
        "agent-prompt.md",
        "final-selection.template.json",
        "immutable-manifest.json",
        "machine-constraints.md",
        "run_round2.sh",
    }
    assert set(entries) == expected_files
    for relative, expected in entries.items():
        actual = hashlib.sha256((PACKAGE / relative).read_bytes()).hexdigest()
        assert actual == expected
