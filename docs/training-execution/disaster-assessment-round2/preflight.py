"""Offline 4090 preflight for the immutable EBD-only Round 2 package."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


def _license_is_approved(path: Path) -> bool:
    """Return whether a concrete EBD approval document is present and valid."""
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return False
    return bool(
        isinstance(value, dict)
        and value.get("source_dataset") == "EBD"
        and value.get("approved") is True
        and all(str(value.get(name, "")).strip() for name in (
            "approval_id", "approved_by", "approved_at",
        ))
    )


def run_preflight(
    *,
    repository_root: Path,
    data_root: Path,
    base_model: Path,
    output_dir: Path,
    license_approval_file: Path,
    cuda_available: bool,
    bf16_supported: bool,
    incremental_parameters: int = 0,
) -> dict[str, Any]:
    """Validate immutable training prerequisites without writing any artifact."""
    repository = repository_root.resolve()
    output = output_dir.resolve()
    failures: list[str] = []
    if not data_root.is_dir():
        failures.append("data_root_missing")
    if not base_model.exists():
        failures.append("base_model_missing")
    if not license_approval_file.is_file() or not _license_is_approved(
        license_approval_file
    ):
        failures.append("ebd_license_approval_invalid")
    try:
        output.relative_to(repository)
    except ValueError:
        pass
    else:
        failures.append("output_inside_repository")
    if not cuda_available:
        failures.append("cuda_unavailable")
    if not bf16_supported:
        failures.append("bf16_unsupported")
    if int(incremental_parameters) < 0:
        failures.append("incremental_parameter_count_invalid")
    elif int(incremental_parameters) > 30_000_000:
        failures.append("incremental_parameter_budget_exceeded")
    return {
        "module": "disaster_assessment",
        "round": 2,
        "ebd_only": True,
        "ready": not failures,
        "failures": failures,
        "repository_root": str(repository),
        "data_root": str(data_root.resolve()),
        "base_model": str(base_model.resolve()),
        "output_dir": str(output),
        "incremental_parameters": int(incremental_parameters),
    }


def _runtime_capabilities() -> tuple[bool, bool]:
    """Probe PyTorch only in the actual host CLI path."""
    try:
        import torch
    except ImportError:
        return False, False
    cuda_available = bool(torch.cuda.is_available())
    bf16_supported = bool(
        cuda_available
        and hasattr(torch.cuda, "is_bf16_supported")
        and torch.cuda.is_bf16_supported()
    )
    return cuda_available, bf16_supported


def main(argv: list[str] | None = None) -> int:
    """Run a JSON-emitting, no-write preflight on the target host."""
    parser = argparse.ArgumentParser(description="Preflight EBD-only Round 2")
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--base-model", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--repository-root", required=True)
    parser.add_argument("--license-approval-file", required=True)
    parser.add_argument("--incremental-parameters", type=int, default=0)
    args = parser.parse_args(argv)
    cuda_available, bf16_supported = _runtime_capabilities()
    result = run_preflight(
        repository_root=Path(args.repository_root),
        data_root=Path(args.data_root),
        base_model=Path(args.base_model),
        output_dir=Path(args.output_dir),
        license_approval_file=Path(args.license_approval_file),
        cuda_available=cuda_available,
        bf16_supported=bf16_supported,
        incremental_parameters=int(args.incremental_parameters),
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0 if result["ready"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
