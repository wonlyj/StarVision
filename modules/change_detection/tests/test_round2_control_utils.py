import hashlib
import importlib.util
import json
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[3]
UTILS_PATH = (
    ROOT
    / "docs"
    / "training-execution"
    / "change_detection-round2"
    / "control_utils.py"
)


def load_utils():
    assert UTILS_PATH.is_file(), "round2 control_utils.py is required"
    spec = importlib.util.spec_from_file_location("change_detection_round2_control", UTILS_PATH)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_checksum_verifier_accepts_lf_and_crlf_checksum_files(tmp_path):
    utils = load_utils()
    payload = tmp_path / "payload.txt"
    payload.write_bytes(b"payload\n")
    line = f"{sha256(payload)}  payload.txt"
    lf = tmp_path / "LF_SUMS"
    crlf = tmp_path / "CRLF_SUMS"
    lf.write_bytes((line + "\n").encode("ascii"))
    crlf.write_bytes((line + "\r\n").encode("ascii"))

    assert utils.verify_checksum_file(lf) == ["payload.txt"]
    assert utils.verify_checksum_file(crlf) == ["payload.txt"]


def test_teacher_resources_verify_checkpoint_and_all_declared_sources(tmp_path):
    utils = load_utils()
    teacher_repo = tmp_path / "teacher"
    teacher_repo.mkdir()
    checkpoint = tmp_path / "teacher.pth"
    checkpoint.write_bytes(b"checkpoint")
    sources = {}
    for relative in ("predict.py", "model/encoder.py", "model/pretrained/init.pth"):
        path = teacher_repo / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(relative, encoding="utf-8")
        sources[relative] = sha256(path)
    manifest = tmp_path / "manifest.json"
    manifest.write_text(
        json.dumps(
            {
                "teacher_contract": {
                    "checkpoint_sha256": sha256(checkpoint),
                    "source_sha256": sources,
                }
            }
        ),
        encoding="utf-8",
    )

    identity = utils.verify_teacher_resources(manifest, teacher_repo, checkpoint)

    assert identity["checkpoint_sha256"] == sha256(checkpoint)
    assert identity["source_sha256"] == sources

    (teacher_repo / "predict.py").write_text("changed", encoding="utf-8")
    with pytest.raises(ValueError, match="teacher source SHA256 mismatch.*predict.py"):
        utils.verify_teacher_resources(manifest, teacher_repo, checkpoint)


def test_teacher_approval_binds_teacher_manifests_and_audit(tmp_path):
    utils = load_utils()
    immutable = tmp_path / "immutable.json"
    train = tmp_path / "train.jsonl"
    val = tmp_path / "val.jsonl"
    audit = tmp_path / "teacher-audit.json"
    for path, value in (
        (immutable, "{}\n"),
        (train, '{"id":"train"}\n'),
        (val, '{"id":"val"}\n'),
        (audit, "{}\n"),
    ):
        path.write_text(value, encoding="utf-8")
    approval = tmp_path / "teacher-approved.json"
    approval.write_text(
        json.dumps(
            {
                "decision": "approved",
                "manifest_sha256": sha256(immutable),
                "teacher_manifest_sha256": {
                    "train": sha256(train),
                    "val": sha256(val),
                },
                "teacher_audit_sha256": sha256(audit),
            }
        ),
        encoding="utf-8",
    )

    utils.verify_approval(
        approval,
        immutable,
        teacher_train_manifest=train,
        teacher_val_manifest=val,
        teacher_audit=audit,
    )

    audit.write_text('{"changed":true}\n', encoding="utf-8")
    with pytest.raises(ValueError, match="teacher audit SHA256 mismatch"):
        utils.verify_approval(
            approval,
            immutable,
            teacher_train_manifest=train,
            teacher_val_manifest=val,
            teacher_audit=audit,
        )


def test_freeze_output_is_sorted_and_excludes_its_own_evidence(tmp_path):
    utils = load_utils()
    output = tmp_path / "output"
    destination = output / "evidence" / "freeze" / "OUTPUT_SHA256SUMS"
    (output / "z").mkdir(parents=True)
    (output / "a.txt").write_text("a", encoding="utf-8")
    (output / "z" / "b.txt").write_text("b", encoding="utf-8")
    destination.parent.mkdir(parents=True)
    destination.write_text("old", encoding="utf-8")

    entries = utils.freeze_output(output, destination)

    assert [entry[1] for entry in entries] == ["a.txt", "z/b.txt"]
    assert destination.read_text(encoding="utf-8").splitlines() == [
        f"{sha256(output / 'a.txt')}  a.txt",
        f"{sha256(output / 'z' / 'b.txt')}  z/b.txt",
    ]


def test_git_head_binding_rejects_missing_or_changed_identity(tmp_path):
    utils = load_utils()
    identity = tmp_path / "run-git-head.txt"

    with pytest.raises(FileNotFoundError, match="run preflight"):
        utils.bind_git_head(identity, "a" * 40, create=False)

    assert utils.bind_git_head(identity, "a" * 40, create=True) == "a" * 40
    assert utils.bind_git_head(identity, "a" * 40, create=False) == "a" * 40

    with pytest.raises(ValueError, match="Git HEAD changed"):
        utils.bind_git_head(identity, "b" * 40, create=False)
