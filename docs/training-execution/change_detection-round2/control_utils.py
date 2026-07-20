"""Cross-platform control helpers for the change_detection round-two runner."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional, Sequence
import argparse
import hashlib
import json
import os
import sys


def file_sha256(path: Path) -> str:
    path = Path(path)
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify_checksum_file(checksum_file: Path) -> list[str]:
    checksum_file = Path(checksum_file).expanduser().resolve()
    verified: list[str] = []
    for line_number, line in enumerate(
        checksum_file.read_text(encoding="utf-8").splitlines(), 1
    ):
        if not line.strip():
            continue
        try:
            expected, relative_value = line.split("  ", 1)
        except ValueError as exc:
            raise ValueError(
                f"invalid checksum line {line_number}: expected '<sha256>  <path>'"
            ) from exc
        relative = Path(relative_value)
        if (
            len(expected) != 64
            or any(character not in "0123456789abcdefABCDEF" for character in expected)
            or relative.is_absolute()
            or ".." in relative.parts
        ):
            raise ValueError(f"invalid checksum line {line_number}: {line}")
        target = checksum_file.parent / relative
        if not target.is_file():
            raise FileNotFoundError(f"checksum target not found: {relative_value}")
        actual = file_sha256(target)
        if actual.lower() != expected.lower():
            raise ValueError(
                f"SHA256 mismatch for {relative_value}: expected {expected}, got {actual}"
            )
        verified.append(relative.as_posix())
    if not verified:
        raise ValueError(f"checksum file is empty: {checksum_file}")
    return verified


def verify_teacher_resources(
    manifest_path: Path,
    teacher_repo: Path,
    checkpoint: Path,
) -> dict[str, Any]:
    manifest_path = Path(manifest_path).expanduser().resolve()
    teacher_repo = Path(teacher_repo).expanduser().resolve()
    checkpoint = Path(checkpoint).expanduser().resolve()
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    contract = manifest["teacher_contract"]
    expected_checkpoint = str(contract["checkpoint_sha256"])
    if not checkpoint.is_file():
        raise FileNotFoundError(f"teacher checkpoint not found: {checkpoint}")
    actual_checkpoint = file_sha256(checkpoint)
    if actual_checkpoint != expected_checkpoint:
        raise ValueError(
            "teacher checkpoint SHA256 mismatch: "
            f"expected {expected_checkpoint}, got {actual_checkpoint}"
        )
    if not teacher_repo.is_dir():
        raise FileNotFoundError(f"teacher repo not found: {teacher_repo}")
    verified_sources: dict[str, str] = {}
    for relative, expected in contract["source_sha256"].items():
        source = teacher_repo / relative
        if not source.is_file():
            raise FileNotFoundError(f"teacher source not found: {relative}")
        actual = file_sha256(source)
        if actual != expected:
            raise ValueError(
                f"teacher source SHA256 mismatch for {relative}: "
                f"expected {expected}, got {actual}"
            )
        verified_sources[str(relative)] = actual
    return {
        "checkpoint_sha256": actual_checkpoint,
        "source_sha256": verified_sources,
    }


def verify_approval(
    approval_path: Path,
    manifest_path: Path,
    *,
    teacher_train_manifest: Optional[Path] = None,
    teacher_val_manifest: Optional[Path] = None,
    teacher_audit: Optional[Path] = None,
) -> None:
    approval_path = Path(approval_path).expanduser().resolve()
    manifest_path = Path(manifest_path).expanduser().resolve()
    payload = json.loads(approval_path.read_text(encoding="utf-8"))
    if payload.get("decision") != "approved":
        raise ValueError("approval decision must equal approved")
    expected_manifest = file_sha256(manifest_path)
    if payload.get("manifest_sha256") != expected_manifest:
        raise ValueError("approval manifest SHA256 mismatch")

    teacher_paths = (teacher_train_manifest, teacher_val_manifest, teacher_audit)
    if all(path is None for path in teacher_paths):
        return
    if any(path is None for path in teacher_paths):
        raise ValueError("teacher approval verification requires train, val and audit paths")

    manifest_hashes = payload.get("teacher_manifest_sha256")
    if not isinstance(manifest_hashes, dict):
        raise ValueError("teacher approval must bind teacher_manifest_sha256")
    assert teacher_train_manifest is not None
    assert teacher_val_manifest is not None
    assert teacher_audit is not None
    actual_train = file_sha256(Path(teacher_train_manifest))
    actual_val = file_sha256(Path(teacher_val_manifest))
    if manifest_hashes.get("train") != actual_train:
        raise ValueError("teacher train manifest SHA256 mismatch")
    if manifest_hashes.get("val") != actual_val:
        raise ValueError("teacher val manifest SHA256 mismatch")
    if payload.get("teacher_audit_sha256") != file_sha256(Path(teacher_audit)):
        raise ValueError("teacher audit SHA256 mismatch")


def freeze_output(output_root: Path, destination: Path) -> list[tuple[str, str]]:
    output_root = Path(output_root).expanduser().resolve()
    destination = Path(destination).expanduser().resolve()
    entries: list[tuple[str, str]] = []
    for path in sorted(output_root.rglob("*"), key=lambda item: item.as_posix()):
        if not path.is_file():
            continue
        relative = path.relative_to(output_root)
        if relative.parts[:2] == ("evidence", "freeze"):
            continue
        entries.append((file_sha256(path), relative.as_posix()))
    content = "".join(f"{digest}  {relative}\n" for digest, relative in entries)
    atomic_write_text(destination, content)
    return entries


def atomic_write_text(path: Path, value: str) -> None:
    path = Path(path).expanduser().resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp-{os.getpid()}")
    temporary.write_text(value, encoding="utf-8", newline="\n")
    os.replace(temporary, path)


def bind_git_head(path: Path, current_head: str, *, create: bool) -> str:
    path = Path(path).expanduser().resolve()
    current_head = current_head.strip()
    if len(current_head) != 40 or any(
        character not in "0123456789abcdefABCDEF" for character in current_head
    ):
        raise ValueError(f"invalid Git HEAD: {current_head}")
    if not path.is_file():
        if not create:
            raise FileNotFoundError(
                "missing run Git identity: run preflight with this OUTPUT_ROOT first"
            )
        atomic_write_text(path, f"{current_head}\n")
        return current_head
    recorded = path.read_text(encoding="utf-8").strip()
    if recorded != current_head:
        raise ValueError(
            f"Git HEAD changed for this OUTPUT_ROOT: expected {recorded}, got {current_head}"
        )
    return recorded


def utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def runtime_lines(output_root: Path) -> list[str]:
    try:
        import torch

        available = torch.cuda.is_available()
        if available:
            cuda_status = (
                f"available=True torch_cuda={torch.version.cuda} "
                f"device={torch.cuda.get_device_name(0)}"
            )
        else:
            cuda_status = f"available=False torch_cuda={torch.version.cuda}"
    except Exception as exc:  # preflight reports the dependency failure immediately after this
        cuda_status = f"unavailable error={type(exc).__name__}:{exc}"
    return [
        f"round2 python={Path(sys.executable).resolve()}",
        f"round2 cuda={cuda_status}",
        f"round2 output_root={Path(output_root).expanduser().resolve()}",
    ]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    verify = subparsers.add_parser("verify-checksums")
    verify.add_argument("checksum_file")

    digest = subparsers.add_parser("sha256")
    digest.add_argument("path")

    realpath = subparsers.add_parser("realpath")
    realpath.add_argument("path")

    runtime = subparsers.add_parser("runtime-info")
    runtime.add_argument("output_root")

    write_utc = subparsers.add_parser("write-utc")
    write_utc.add_argument("destination")

    write_text = subparsers.add_parser("write-text")
    write_text.add_argument("destination")
    write_text.add_argument("value")

    git_head = subparsers.add_parser("bind-git-head")
    git_head.add_argument("path")
    git_head.add_argument("current_head")
    git_head.add_argument("--create", action="store_true")

    teacher = subparsers.add_parser("verify-teacher")
    teacher.add_argument("manifest")
    teacher.add_argument("teacher_repo")
    teacher.add_argument("checkpoint")

    approval = subparsers.add_parser("verify-approval")
    approval.add_argument("approval")
    approval.add_argument("manifest")
    approval.add_argument("--teacher-train-manifest")
    approval.add_argument("--teacher-val-manifest")
    approval.add_argument("--teacher-audit")

    freeze = subparsers.add_parser("freeze")
    freeze.add_argument("output_root")
    freeze.add_argument("destination")
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        if args.command == "verify-checksums":
            for relative in verify_checksum_file(Path(args.checksum_file)):
                print(f"{relative}: OK")
        elif args.command == "sha256":
            print(file_sha256(Path(args.path)))
        elif args.command == "realpath":
            print(Path(args.path).expanduser().resolve())
        elif args.command == "runtime-info":
            print("\n".join(runtime_lines(Path(args.output_root))))
        elif args.command == "write-utc":
            atomic_write_text(Path(args.destination), f"{utc_now()}\n")
        elif args.command == "write-text":
            atomic_write_text(Path(args.destination), f"{args.value}\n")
        elif args.command == "bind-git-head":
            print(bind_git_head(Path(args.path), args.current_head, create=args.create))
        elif args.command == "verify-teacher":
            identity = verify_teacher_resources(
                Path(args.manifest), Path(args.teacher_repo), Path(args.checkpoint)
            )
            print(json.dumps(identity, ensure_ascii=False, sort_keys=True))
        elif args.command == "verify-approval":
            verify_approval(
                Path(args.approval),
                Path(args.manifest),
                teacher_train_manifest=(
                    Path(args.teacher_train_manifest)
                    if args.teacher_train_manifest
                    else None
                ),
                teacher_val_manifest=(
                    Path(args.teacher_val_manifest)
                    if args.teacher_val_manifest
                    else None
                ),
                teacher_audit=Path(args.teacher_audit) if args.teacher_audit else None,
            )
            print("approval: OK")
        elif args.command == "freeze":
            entries = freeze_output(Path(args.output_root), Path(args.destination))
            print(f"frozen files: {len(entries)}")
        return 0
    except Exception as exc:
        print(str(exc), file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
