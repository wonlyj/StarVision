"""Validate immutable EBD-only Round 2 search and approval artifacts."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any, Mapping


def _sha256(path: Path) -> str:
    """Return the byte identity of one immutable control file."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _read_json(path: Path, label: str) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise ValueError(f"{label} is not valid JSON") from error
    if not isinstance(value, dict):
        raise ValueError(f"{label} must be a JSON object")
    return value


def _read_search_space(path: Path) -> dict[str, Any]:
    try:
        import yaml
    except ImportError as error:
        raise RuntimeError("Round 2 controls require PyYAML") from error
    try:
        value = yaml.safe_load(path.read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError) as error:
        raise ValueError("search space is not valid YAML") from error
    if not isinstance(value, dict):
        raise ValueError("search space must be a YAML object")
    return value


def _under_output(path: Path, output_root: Path) -> bool:
    try:
        path.resolve().relative_to(output_root.resolve())
    except ValueError:
        return False
    return True


def verify_checksums(checksum_path: Path) -> None:
    """Verify every controlled package byte listed in a SHA256SUMS file."""
    checksum_path = Path(checksum_path).resolve()
    package_root = checksum_path.parent
    try:
        lines = checksum_path.read_text(encoding="utf-8").splitlines()
    except OSError as error:
        raise ValueError("SHA256SUMS cannot be read") from error
    if not lines:
        raise ValueError("SHA256SUMS is empty")
    seen: set[str] = set()
    for line in lines:
        try:
            expected, relative = line.split("  ", 1)
        except ValueError as error:
            raise ValueError("SHA256SUMS has an invalid line") from error
        if (
            len(expected) != 64
            or any(char not in "0123456789abcdef" for char in expected.lower())
            or not relative
            or relative in seen
        ):
            raise ValueError("SHA256SUMS has an invalid entry")
        candidate = (package_root / relative).resolve()
        try:
            candidate.relative_to(package_root)
        except ValueError as error:
            raise ValueError("SHA256SUMS path escapes package") from error
        if not candidate.is_file():
            raise ValueError(f"controlled file is missing: {relative}")
        if _sha256(candidate) != expected.lower():
            raise ValueError(f"checksum mismatch: {relative}")
        seen.add(relative)


def _require_approval_basics(
    approval: Mapping[str, Any],
    *,
    expected_type: str,
    manifest_path: Path,
    output_root: Path,
) -> None:
    if approval.get("template_only") is not False:
        raise ValueError("selection is still a template")
    if approval.get("selection_type") != expected_type:
        raise ValueError("selection_type mismatch")
    if approval.get("immutable_manifest_sha256") != _sha256(manifest_path):
        raise ValueError("selection immutable manifest SHA256 mismatch")
    if approval.get("decision") != "approved":
        raise ValueError("selection decision is not approved")
    if not all(str(approval.get(name, "")).strip() for name in (
        "approved_by", "approved_at_utc",
    )):
        raise ValueError("selection lacks human identity/time")
    paths = approval.get("evidence_paths")
    if not isinstance(paths, list) or not paths:
        raise ValueError("selection lacks evidence_paths")
    for raw_path in paths:
        path = Path(str(raw_path)).expanduser()
        if not path.is_absolute():
            path = output_root / path
        if not path.exists() or not _under_output(path, output_root):
            raise ValueError("selection evidence is outside RUN_OUTPUT_DIR")


def validate_selection(
    *,
    approval_path: Path,
    expected_type: str,
    manifest_path: Path,
    search_space_path: Path,
    output_root: Path,
) -> dict[str, Any]:
    """Validate one human approval against the frozen search matrix."""
    approval = _read_json(Path(approval_path), "selection")
    _require_approval_basics(
        approval,
        expected_type=expected_type,
        manifest_path=Path(manifest_path),
        output_root=Path(output_root),
    )
    search_space = _read_search_space(Path(search_space_path))
    candidates = search_space.get("capacity_candidates")
    allowed_capacities = {
        (str(candidate.get("id")), candidate.get("hidden_dim"))
        for candidate in candidates
        if isinstance(candidate, dict)
    } if isinstance(candidates, list) else set()
    if expected_type == "capacity-selection":
        if not allowed_capacities:
            raise ValueError("search space has no capacity candidates")
        choice = (str(approval.get("candidate_id")), approval.get("hidden_dim"))
        if choice not in allowed_capacities:
            raise ValueError("selection is outside immutable capacity matrix")
    elif expected_type == "hyperparameter-selection":
        rates = search_space.get("learning_rates")
        if approval.get("learning_rate") not in rates:
            raise ValueError("selection is outside immutable learning-rate matrix")
        choice = (str(approval.get("candidate_id")), approval.get("hidden_dim"))
        if choice not in allowed_capacities:
            raise ValueError("selection is outside immutable capacity matrix")
        fixed = search_space.get("fixed", {})
        for name in ("batch_size", "gradient_accumulation", "precision"):
            if approval.get(name) != fixed.get(name):
                raise ValueError(f"selection changes fixed {name}")
        lora = search_space.get("lora", {})
        expected_targets = lora.get("target_modules")
        if (
            approval.get("lora_rank") != lora.get("rank")
            or approval.get("lora_alpha") != lora.get("alpha")
            or approval.get("lora_target_modules") != expected_targets
            or approval.get("model_seeds") != search_space.get("final_model_seeds")
        ):
            raise ValueError("selection changes frozen LoRA or seed recipe")
    elif expected_type == "checkpoint-selection":
        if not isinstance(approval.get("no_deployment_candidate"), bool):
            raise ValueError("selection no_deployment_candidate must be boolean")
        if approval.get("no_deployment_candidate"):
            return approval
        seeds = search_space.get("final_model_seeds")
        if approval.get("model_seed") not in seeds:
            raise ValueError("selection is outside immutable final-seed matrix")
        checkpoint = Path(str(approval.get("checkpoint_path", "")))
        if not checkpoint.is_absolute():
            checkpoint = output_root / checkpoint
        if not checkpoint.is_file() or not _under_output(checkpoint, output_root):
            raise ValueError("selected checkpoint is outside RUN_OUTPUT_DIR")
        checksum = str(approval.get("checkpoint_sha256", "")).lower()
        if len(checksum) != 64 or any(char not in "0123456789abcdef" for char in checksum):
            raise ValueError("selected checkpoint SHA256 is invalid")
        if _sha256(checkpoint) != checksum:
            raise ValueError("selected checkpoint SHA256 does not match checkpoint bytes")
        adapter = Path(str(approval.get("lora_adapter_path", "")))
        if not adapter.is_absolute():
            adapter = output_root / adapter
        if not adapter.is_file() or not _under_output(adapter, output_root):
            raise ValueError("selected LoRA adapter is outside RUN_OUTPUT_DIR")
        adapter_checksum = str(approval.get("lora_adapter_sha256", "")).lower()
        if (
            len(adapter_checksum) != 64
            or any(char not in "0123456789abcdef" for char in adapter_checksum)
        ):
            raise ValueError("selected LoRA adapter SHA256 is invalid")
        if _sha256(adapter) != adapter_checksum:
            raise ValueError("selected LoRA adapter SHA256 does not match adapter bytes")
    else:
        raise ValueError(f"unsupported selection type '{expected_type}'")
    return approval


def main(argv: list[str] | None = None) -> int:
    """Expose the approval validator for the Bash stage runner."""
    parser = argparse.ArgumentParser(description="Validate Round 2 selection")
    parser.add_argument("--approval")
    parser.add_argument("--selection-type")
    parser.add_argument("--manifest")
    parser.add_argument("--search-space")
    parser.add_argument("--output-root")
    parser.add_argument("--field")
    parser.add_argument("--verify-checksums")
    args = parser.parse_args(argv)
    try:
        if args.verify_checksums:
            if any((args.approval, args.selection_type, args.manifest, args.search_space, args.output_root, args.field)):
                raise ValueError("--verify-checksums cannot be combined with selection arguments")
            verify_checksums(Path(args.verify_checksums))
            print("Round 2 package checksums verified")
            return 0
        if not all((args.approval, args.selection_type, args.manifest, args.search_space, args.output_root)):
            raise ValueError("selection validation requires approval, type, manifest, search space, and output root")
        value = validate_selection(
            approval_path=Path(args.approval),
            expected_type=args.selection_type,
            manifest_path=Path(args.manifest),
            search_space_path=Path(args.search_space),
            output_root=Path(args.output_root),
        )
    except (OSError, RuntimeError, ValueError) as error:
        print(f"[disaster_assessment round2 controls] {error}")
        return 2
    if args.field:
        if args.field not in value:
            print(f"[disaster_assessment round2 controls] selection lacks {args.field}")
            return 2
        print(value[args.field])
    else:
        print(json.dumps(value, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
