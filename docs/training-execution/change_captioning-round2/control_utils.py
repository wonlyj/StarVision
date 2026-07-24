"""Cross-platform control helpers for the change_captioning round-two runner.

Replaces Linux-specific utilities (sha256sum, stat, df, flock, setsid, find -printf,
date -u, realpath -m, etc.) with Python implementations that work on Linux, WSL2,
and Windows (Git Bash / MSYS2).

Usage:
  python control_utils.py <subcommand> [args...]

Subcommands are grouped into verification, utility, execution, and freeze families.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform as _platform
import shutil
import signal
import subprocess
import sys
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

# ──────────────────────────────────────────────────────────────────────
# low-level helpers
# ──────────────────────────────────────────────────────────────────────


def file_sha256(path: Path) -> str:
    """Return the lowercase hex SHA256 digest of a file."""
    path = Path(path)
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def file_size(path: Path) -> int:
    """Return file size in bytes."""
    return Path(path).stat().st_size


def atomic_write_text(path: Path, value: str) -> None:
    """Atomically write *value* to *path* (via temp + rename)."""
    path = Path(path).expanduser().resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp-{os.getpid()}")
    tmp.write_text(value, encoding="utf-8", newline="\n")
    os.replace(tmp, path)


def utc_now() -> str:
    """Return current UTC time as ISO-8601 string (seconds precision)."""
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def resolve_path(raw: str) -> Path:
    """Resolve a path string (may not exist yet — uses normpath + abspath)."""
    # Path.resolve() requires the path to exist on some platforms;
    # os.path.normpath(os.path.abspath(...)) works for non-existing paths.
    return Path(os.path.normpath(os.path.abspath(os.path.expanduser(raw))))


def is_windows() -> bool:
    return _platform.system() == "Windows"


def is_wsl2() -> bool:
    """Best-effort WSL2 detection."""
    if _platform.system() != "Linux":
        return False
    try:
        release = Path("/proc/sys/kernel/osrelease").read_text()
        return "microsoft" in release.lower() or "WSL" in release
    except (OSError, FileNotFoundError):
        pass
    return bool(os.environ.get("WSL_INTEROP"))


def find_nvidia_smi() -> str:
    """Find the nvidia-smi executable, raising if not found."""
    path = shutil.which("nvidia-smi")
    if path:
        return path
    if is_wsl2():
        wsl_fallback = "/usr/lib/wsl/lib/nvidia-smi"
        if os.path.isfile(wsl_fallback) and os.access(wsl_fallback, os.X_OK):
            return wsl_fallback
    raise FileNotFoundError(
        "nvidia-smi not found in PATH"
        + (" or WSL2 fallback" if is_wsl2() else "")
    )


def disk_free_kib(path: Path) -> int:
    """Return available disk space in KiB for the filesystem containing *path*."""
    usage = shutil.disk_usage(Path(path))
    return usage.free // 1024


def inventory_files(directory: Path) -> List[Tuple[str, int]]:
    """Return sorted list of (relative_posix_path, bytes) for all files under *directory*."""
    root = Path(directory).resolve()
    entries: List[Tuple[str, int]] = []
    for p in sorted(root.rglob("*"), key=lambda x: x.as_posix()):
        if p.is_file():
            rel = p.relative_to(root).as_posix()
            entries.append((rel, p.stat().st_size))
    return entries


def count_files_matching(roots: List[Path], patterns: List[str]) -> int:
    """Count files under *roots* whose POSIX path contains any of *patterns*."""
    count = 0
    for root in roots:
        root = Path(root)
        if not root.is_dir():
            continue
        for p in root.rglob("*"):
            if not p.is_file():
                continue
            ppath = p.as_posix()
            if any(pat in ppath for pat in patterns):
                count += 1
    return count


def sum_bytes_matching(roots: List[Path], patterns: List[str]) -> int:
    """Sum bytes of files under *roots* whose POSIX path contains any of *patterns*."""
    total = 0
    for root in roots:
        root = Path(root)
        if not root.is_dir():
            continue
        for p in root.rglob("*"):
            if not p.is_file():
                continue
            ppath = p.as_posix()
            if any(pat in ppath for pat in patterns):
                total += p.stat().st_size
    return total


def image_tree_digest(roots: List[Path], patterns: List[str], data_root: Path) -> str:
    """Compute the image-tree digest as defined in the immutable manifest.

    Algorithm: sha256 of concatenated (lowercase sha256, two spaces, relative
    POSIX path, LF) for every matching file, with paths sorted ordinally.
    """
    entries: List[Tuple[str, str]] = []
    data_root = Path(data_root).resolve()
    for root in roots:
        root = Path(root)
        if not root.is_dir():
            continue
        for p in sorted(root.rglob("*"), key=lambda x: x.as_posix()):
            if not p.is_file():
                continue
            ppath = p.as_posix()
            if not any(pat in ppath for pat in patterns):
                continue
            digest = file_sha256(p)
            rel = p.resolve().relative_to(data_root).as_posix()
            entries.append((digest, rel))
    # Sort by relative path ordinally (as POSIX strings)
    entries.sort(key=lambda x: x[1])
    hasher = hashlib.sha256()
    for digest, rel in entries:
        hasher.update(f"{digest}  {rel}\n".encode("utf-8"))
    return hasher.hexdigest()


def try_parse_json(path: Path) -> Any:
    """Parse a JSON file, raising with a clear message on failure."""
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError) as exc:
        raise ValueError(f"invalid JSON in {path}: {exc}") from exc


# ──────────────────────────────────────────────────────────────────────
# verification helpers
# ──────────────────────────────────────────────────────────────────────


def verify_checksum_file(checksum_file: Path) -> List[str]:
    """Verify every entry in a SHA256SUMS file. Returns list of verified relative paths."""
    checksum_file = Path(checksum_file).expanduser().resolve()
    base = checksum_file.parent
    verified: List[str] = []
    for lineno, line in enumerate(
        checksum_file.read_text(encoding="utf-8").splitlines(), 1
    ):
        if not line.strip():
            continue
        try:
            expected, rel_val = line.split("  ", 1)
        except ValueError:
            raise ValueError(
                f"invalid checksum line {lineno}: expected '<sha256>  <path>'"
            )
        rel = Path(rel_val)
        if (
            len(expected) != 64
            or any(c not in "0123456789abcdefABCDEF" for c in expected)
            or rel.is_absolute()
            or ".." in rel.parts
        ):
            raise ValueError(f"invalid checksum line {lineno}: {line}")
        target = base / rel
        if not target.is_file():
            raise FileNotFoundError(f"checksum target not found: {rel_val}")
        actual = file_sha256(target)
        if actual.lower() != expected.lower():
            raise ValueError(
                f"SHA256 mismatch for {rel_val}: expected {expected}, got {actual}"
            )
        verified.append(rel.as_posix())
    if not verified:
        raise ValueError(f"checksum file is empty: {checksum_file}")
    return verified


def verify_baseline_adapter(manifest: dict, adapter_dir: Path) -> Dict[str, Any]:
    """Verify baseline adapter files match the manifest."""
    adapter_dir = Path(adapter_dir).resolve()
    ad = manifest["resources"]["baseline_adapter"]

    model_file = adapter_dir / "adapter_model.safetensors"
    if not model_file.is_file():
        raise FileNotFoundError(f"baseline adapter model missing: {model_file}")
    actual_model = file_sha256(model_file)
    actual_model_bytes = file_size(model_file)
    if actual_model != ad["adapter_model_sha256"]:
        raise ValueError(
            f"baseline adapter model SHA256 mismatch: "
            f"expected {ad['adapter_model_sha256']}, got {actual_model}"
        )
    if actual_model_bytes != ad["adapter_model_bytes"]:
        raise ValueError(
            f"baseline adapter model byte-size mismatch: "
            f"expected {ad['adapter_model_bytes']}, got {actual_model_bytes}"
        )

    config_file = adapter_dir / "adapter_config.json"
    if not config_file.is_file():
        raise FileNotFoundError(f"baseline adapter config missing: {config_file}")
    actual_config = file_sha256(config_file)
    actual_config_bytes = file_size(config_file)
    if actual_config != ad["adapter_config_sha256"]:
        raise ValueError(
            f"baseline adapter config SHA256 mismatch: "
            f"expected {ad['adapter_config_sha256']}, got {actual_config}"
        )
    if actual_config_bytes != ad["adapter_config_bytes"]:
        raise ValueError(
            f"baseline adapter config byte-size mismatch: "
            f"expected {ad['adapter_config_bytes']}, got {actual_config_bytes}"
        )
    return {
        "adapter_model_sha256": actual_model,
        "adapter_model_bytes": actual_model_bytes,
        "adapter_config_sha256": actual_config,
        "adapter_config_bytes": actual_config_bytes,
    }


def verify_base_model_inventory(manifest: dict, base_model_dir: Path) -> Dict[str, Any]:
    """Verify base-model runtime-critical files match the manifest.

    Also checks that no unexpected runtime files exist (distribution metadata
    files listed in non_blocking_files are allowed but ignored for identity).
    """
    base_model_dir = Path(base_model_dir).resolve()
    bm = manifest["resources"]["base_model"]
    locked = {entry["path"] for entry in bm["files"]}
    metadata_ok = set(bm.get("distribution_metadata_policy", {}).get("non_blocking_files", []))

    # Check for overlap between locked and metadata
    overlap = locked & metadata_ok
    if overlap:
        raise ValueError(
            "base-model runtime and metadata policies overlap: "
            + ", ".join(sorted(overlap))
        )

    # Verify each locked file
    results: List[Dict[str, Any]] = []
    for entry in bm["files"]:
        fpath = base_model_dir / entry["path"]
        if not fpath.is_file():
            raise FileNotFoundError(f"base-model file missing: {entry['path']}")
        actual_sha = file_sha256(fpath)
        actual_bytes = file_size(fpath)
        if actual_sha != entry["sha256"]:
            raise ValueError(
                f"base-model SHA256 mismatch for {entry['path']}: "
                f"expected {entry['sha256']}, got {actual_sha}"
            )
        if actual_bytes != entry["bytes"]:
            raise ValueError(
                f"base-model byte-size mismatch for {entry['path']}: "
                f"expected {entry['bytes']}, got {actual_bytes}"
            )
        results.append(
            {"path": entry["path"], "sha256": actual_sha, "bytes": actual_bytes}
        )

    # Check for unexpected files
    actual_files = {
        p.relative_to(base_model_dir).as_posix()
        for p in base_model_dir.rglob("*")
        if p.is_file()
    }
    unexpected = sorted(actual_files - locked - metadata_ok)
    if unexpected:
        raise ValueError(
            "unexpected base-model file not covered by identity policy: "
            + ", ".join(unexpected)
        )

    return {"verified_files": len(results), "unexpected_files": len(unexpected)}


def verify_dataset_annotation(manifest: dict, data_root: Path) -> Dict[str, Any]:
    """Verify the LEVIR-CC annotation file matches the manifest."""
    data_root = Path(data_root).resolve()
    ann = manifest["resources"]["dataset"]
    ann_file = data_root / ann["annotation_file"]
    if not ann_file.is_file():
        raise FileNotFoundError(f"annotation file missing: {ann_file}")
    actual_sha = file_sha256(ann_file)
    actual_bytes = file_size(ann_file)
    if actual_sha != ann["annotation_sha256"]:
        raise ValueError(
            f"annotation SHA256 mismatch: "
            f"expected {ann['annotation_sha256']}, got {actual_sha}"
        )
    if actual_bytes != ann["annotation_bytes"]:
        raise ValueError(
            f"annotation byte-size mismatch: "
            f"expected {ann['annotation_bytes']}, got {actual_bytes}"
        )
    return {"annotation_sha256": actual_sha, "annotation_bytes": actual_bytes}


def verify_image_tree(manifest: dict, data_root: Path) -> Dict[str, Any]:
    """Verify train/val A/B image tree against manifest (count, bytes, digest)."""
    data_root = Path(data_root).resolve()
    it = manifest["resources"]["dataset"]["image_tree"]
    image_roots = [
        data_root / "images" / "train",
        data_root / "images" / "val",
    ]
    patterns = ["/A/", "/B/"]

    actual_count = count_files_matching(image_roots, patterns)
    expected_count = it["files"]
    if actual_count != expected_count:
        raise ValueError(
            f"image file count mismatch: {actual_count} != {expected_count}"
        )

    actual_bytes = sum_bytes_matching(image_roots, patterns)
    expected_bytes = it["bytes"]
    if actual_bytes != expected_bytes:
        raise ValueError(
            f"image byte total mismatch: {actual_bytes} != {expected_bytes}"
        )

    actual_digest = image_tree_digest(image_roots, patterns, data_root)
    expected_digest = it["sha256"]
    if actual_digest != expected_digest:
        raise ValueError(
            f"image tree digest mismatch: {actual_digest} != {expected_digest}"
        )

    return {
        "image_count": actual_count,
        "image_bytes": actual_bytes,
        "image_digest": actual_digest,
    }


def verify_gpu() -> Dict[str, Any]:
    """Verify GPU is a single RTX 4090/4090D with sufficient memory."""
    nvidia_smi = find_nvidia_smi()
    result = subprocess.run(
        [nvidia_smi, "--query-gpu=name,memory.total", "--format=csv,noheader,nounits"],
        capture_output=True, text=True,
    )
    if result.returncode != 0:
        raise RuntimeError(f"nvidia-smi failed: {result.stderr.strip()}")
    lines = [l.strip() for l in result.stdout.strip().splitlines() if l.strip()]
    if len(lines) != 1:
        raise RuntimeError(f"exactly one visible GPU is required; found {len(lines)}")

    name, memory_total = lines[0].split(",", 1)
    name = name.strip()
    memory_total = int(memory_total.strip())

    if "RTX 4090" not in name:
        raise RuntimeError(f"RTX 4090 or 4090D required; found {name}")
    if memory_total < 23500:
        raise RuntimeError(f"GPU memory below 23500 MiB: {memory_total}")
    return {"gpu_name": name, "memory_total_mib": memory_total}


def verify_git_identity(manifest: dict, repo_root: Path) -> Dict[str, Any]:
    """Verify that locked Git objects in the manifest match the current HEAD."""
    repo_root = Path(repo_root).resolve()
    ci = manifest["code_identity"]
    locked = ci["locked_git_objects"]

    # Check branch
    result = subprocess.run(
        ["git", "-C", str(repo_root), "branch", "--show-current"],
        capture_output=True, text=True,
    )
    branch = result.stdout.strip()
    if branch != ci["required_branch_on_training_machine"]:
        raise ValueError(
            f"training checkout must be on {ci['required_branch_on_training_machine']}; "
            f"found {branch}"
        )

    # Check minimum ancestor
    minimum = ci["minimum_ancestor_revision"]
    result = subprocess.run(
        ["git", "-C", str(repo_root), "merge-base", "--is-ancestor", minimum, "HEAD"],
        capture_output=True,
    )
    if result.returncode != 0:
        raise ValueError(
            f"required minimum revision {minimum} is not an ancestor of HEAD"
        )

    # Check clean worktree
    result = subprocess.run(
        ["git", "-C", str(repo_root), "status", "--porcelain", "--untracked-files=normal"],
        capture_output=True, text=True,
    )
    if result.stdout.strip():
        raise ValueError("Git worktree is not clean")

    # Check locked objects
    mismatches = []
    for path, expected in locked.items():
        result = subprocess.run(
            ["git", "-C", str(repo_root), "rev-parse", f"HEAD:{path}"],
            capture_output=True, text=True,
        )
        actual = result.stdout.strip()
        if actual != expected:
            mismatches.append(f"{path}: {actual} != {expected}")
    if mismatches:
        raise ValueError("locked Git object mismatch:\n" + "\n".join(mismatches))

    return {"branch": branch, "locked_objects_verified": len(locked)}


def verify_approval(
    approval_path: Path,
    manifest_path: Path,
    expected_type: str,
    output_root: Path,
    prior_stage: str,
) -> Dict[str, Any]:
    """Verify a human approval (selection) file.

    Checks: template_only=false, selection_type, manifest SHA256, decision=approved,
    approved_by/approved_at_utc, timestamps > prior_stage completion, evidence_paths.
    """
    approval_path = Path(approval_path).expanduser().resolve()
    manifest_path = Path(manifest_path).expanduser().resolve()
    output_root = Path(output_root).resolve()
    completed_path = output_root / "evidence" / prior_stage / "completed_at_utc.txt"

    if not approval_path.is_file():
        raise FileNotFoundError(f"selection file is missing: {approval_path}")
    if not completed_path.is_file():
        raise FileNotFoundError(f"prior stage is incomplete: {prior_stage}")

    payload = try_parse_json(approval_path)
    digest = file_sha256(manifest_path)

    if payload.get("template_only") is not False:
        raise ValueError("selection is still a template")
    if payload.get("selection_type") != expected_type:
        raise ValueError(
            f"selection_type mismatch: expected {expected_type}, "
            f"got {payload.get('selection_type')}"
        )
    if payload.get("immutable_manifest_sha256") != digest:
        raise ValueError("selection manifest SHA256 mismatch")
    if payload.get("decision") != "approved":
        raise ValueError("selection decision is not approved")
    if not payload.get("approved_by") or not payload.get("approved_at_utc"):
        raise ValueError("selection lacks human identity/time")

    # Parse timestamps
    def parse_utc(value: str) -> datetime:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
        if parsed.utcoffset() is None:
            raise ValueError("timestamp lacks timezone")
        return parsed

    try:
        approved_at = parse_utc(payload["approved_at_utc"])
        completed_at = parse_utc(completed_path.read_text(encoding="utf-8").strip())
    except (TypeError, ValueError) as exc:
        raise ValueError(f"invalid selection/prior-stage timestamp: {exc}") from exc

    if approved_at <= completed_at:
        raise ValueError(
            "selection approval must be later than prior-stage completion"
        )
    if approval_path.stat().st_mtime <= completed_path.stat().st_mtime:
        raise ValueError(
            "selection file must be created after prior-stage completion"
        )

    evidence_paths = payload.get("evidence_paths")
    if not isinstance(evidence_paths, list) or not evidence_paths:
        raise ValueError("selection lacks evidence_paths")

    phase_by_type = {
        "capacity-selection": "capacity",
        "hyperparameter-selection": "learning-rate",
        "checkpoint-selection": "final",
    }
    allowed_roots = [
        (output_root / "evidence" / prior_stage).resolve(),
        (output_root / "runs" / phase_by_type[expected_type]).resolve(),
    ]
    for raw_path in evidence_paths:
        candidate = Path(raw_path)
        candidate = (
            candidate if candidate.is_absolute() else output_root / candidate
        )
        candidate = candidate.resolve()
        if not candidate.exists():
            raise FileNotFoundError(
                f"selection evidence path does not exist: {raw_path}"
            )
        if not any(
            candidate == root or root in candidate.parents for root in allowed_roots
        ):
            raise ValueError(
                f"selection evidence is outside the prior stage: {raw_path}"
            )

    return {"selection_type": expected_type, "decision": "approved"}


def validate_prepared_split(
    fit_path: Path, dev_path: Path, output_json: Path
) -> Dict[str, Any]:
    """Validate a prepared fit/dev JSONL split and write a leak-check report."""
    from collections import Counter, defaultdict

    def load(path: Path) -> List[dict]:
        return [
            json.loads(line)
            for line in Path(path).read_text(encoding="utf-8").splitlines()
            if line
        ]

    fit = load(fit_path)
    dev = load(dev_path)

    result: Dict[str, Any] = {}
    expected = {
        "fit": {"pairs": 6133, "captions": 30665, "changed": 3066, "no_change": 3067},
        "dev": {"pairs": 682, "captions": 3410, "changed": 341, "no_change": 341},
    }
    ids_by_split: Dict[str, set] = {}

    for name, rows in (("fit", fit), ("dev", dev)):
        ids = {str(row["id"]) for row in rows}
        ids_by_split[name] = ids
        captions = Counter(str(row["id"]) for row in rows)
        flags: Dict[str, set] = defaultdict(set)
        for row in rows:
            flags[str(row["id"])].add(row.get("changeflag"))
            if row.get("source_split") != "train":
                raise ValueError(f"{name} contains non-train source_split")
            if "/images/train/" not in row["image_t1"].replace("\\", "/"):
                raise ValueError(f"{name} image_t1 is outside train")
            if "/images/train/" not in row["image_t2"].replace("\\", "/"):
                raise ValueError(f"{name} image_t2 is outside train")
        if any(count != 5 for count in captions.values()):
            raise ValueError(
                f"{name} does not contain exactly five captions per pair"
            )
        if any(
            len(values) != 1 or next(iter(values)) not in (0, 1)
            for values in flags.values()
        ):
            raise ValueError(f"{name} has inconsistent changeflag values")
        changed = sum(next(iter(values)) == 1 for values in flags.values())
        actual = {
            "pairs": len(ids),
            "captions": len(rows),
            "changed": changed,
            "no_change": len(ids) - changed,
        }
        if actual != expected[name]:
            raise ValueError(
                f"{name} count mismatch: {actual} != {expected[name]}"
            )
        result[name] = actual

    if ids_by_split["fit"] & ids_by_split["dev"]:
        raise ValueError("fit/dev pair leakage detected")
    result["fit_dev_overlap"] = 0
    result["official_val_test_rows"] = 0
    result["sha256"] = {
        "fit": file_sha256(fit_path),
        "dev": file_sha256(dev_path),
    }

    output_json = Path(output_json)
    output_json.parent.mkdir(parents=True, exist_ok=True)
    output_json.write_text(
        json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return result


# ──────────────────────────────────────────────────────────────────────
# manifest helper
# ──────────────────────────────────────────────────────────────────────


def manifest_value(manifest_path: Path, expression: str) -> str:
    """Evaluate a dotted-path expression against the immutable manifest JSON.

    List indices are supported: e.g. 'search_matrix.capacity_candidates.0.id'.
    """
    payload = try_parse_json(manifest_path)
    value = payload
    for part in expression.split("."):
        try:
            value = value[int(part)]
        except (ValueError, TypeError):
            value = value[part]
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (dict, list)):
        return json.dumps(value, separators=(",", ":"), sort_keys=True)
    return str(value)


# ──────────────────────────────────────────────────────────────────────
# git head binding
# ──────────────────────────────────────────────────────────────────────


def bind_git_head(path: Path, current_head: str, *, create: bool) -> str:
    """Bind or verify the Git HEAD for an OUTPUT_ROOT."""
    path = Path(path).expanduser().resolve()
    current_head = current_head.strip()
    if len(current_head) != 40 or any(
        c not in "0123456789abcdefABCDEF" for c in current_head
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
            f"Git HEAD changed for this OUTPUT_ROOT: "
            f"expected {recorded}, got {current_head}"
        )
    return recorded


# ──────────────────────────────────────────────────────────────────────
# runtime info
# ──────────────────────────────────────────────────────────────────────


def runtime_lines(output_root: Path) -> List[str]:
    """Collect runtime environment lines for evidence."""
    try:
        import torch  # type: ignore
        available = torch.cuda.is_available()
        if available:
            cuda_status = (
                f"available=True torch_cuda={torch.version.cuda} "
                f"device={torch.cuda.get_device_name(0)}"
            )
        else:
            cuda_status = f"available=False torch_cuda={torch.version.cuda}"
    except Exception as exc:
        cuda_status = f"unavailable error={type(exc).__name__}:{exc}"
    return [
        f"round2 python={Path(sys.executable).resolve()}",
        f"round2 cuda={cuda_status}",
        f"round2 output_root={Path(output_root).expanduser().resolve()}",
    ]


# ──────────────────────────────────────────────────────────────────────
# file locking (cross-platform)
# ──────────────────────────────────────────────────────────────────────


def acquire_lock(lock_file: Path) -> None:
    """Acquire an exclusive lock via atomic file creation.

    Writes the current PID to the lock file. If the lock file already exists,
    checks whether the owning process is still alive and steals the lock if not.
    """
    lock_file = Path(lock_file).expanduser().resolve()
    lock_file.parent.mkdir(parents=True, exist_ok=True)

    if lock_file.exists():
        try:
            old_pid = int(lock_file.read_text(encoding="utf-8").strip())
            if old_pid != os.getpid():
                # Check if old process is still alive
                if _platform.system() == "Windows":
                    result = subprocess.run(
                        ["tasklist", "/FI", f"PID eq {old_pid}"],
                        capture_output=True, text=True,
                    )
                    alive = str(old_pid) in result.stdout
                else:
                    try:
                        os.kill(old_pid, 0)
                        alive = True
                    except OSError:
                        alive = False
                if not alive:
                    # Steal the lock
                    lock_file.unlink(missing_ok=True)
                else:
                    raise RuntimeError(
                        f"another round2 process (PID {old_pid}) already owns OUTPUT_ROOT"
                    )
        except (ValueError, FileNotFoundError):
            lock_file.unlink(missing_ok=True)

    try:
        atomic_write_text(lock_file, f"{os.getpid()}\n")
    except Exception:
        raise RuntimeError("cannot acquire lock; another process may own OUTPUT_ROOT")


def release_lock(lock_file: Path) -> None:
    """Release the lock file if owned by this process."""
    lock_file = Path(lock_file).expanduser().resolve()
    try:
        if lock_file.exists():
            pid = int(lock_file.read_text(encoding="utf-8").strip())
            if pid == os.getpid():
                lock_file.unlink(missing_ok=True)
    except (ValueError, FileNotFoundError):
        pass


# ──────────────────────────────────────────────────────────────────────
# GPU-monitored subprocess runner (replaces setsid + background monitor)
# ──────────────────────────────────────────────────────────────────────


def _gpu_monitor_thread(
    proc: subprocess.Popen,
    samples_csv: Path,
    memory_limit_mib: int,
    stop_event: threading.Event,
    limit_fired: list,  # mutable box for the exceeded value
) -> None:
    """Background thread: poll nvidia-smi every second, write CSV, fire limit."""
    nvidia_smi = find_nvidia_smi()
    # Write CSV header
    samples_csv.parent.mkdir(parents=True, exist_ok=True)
    with open(samples_csv, "w", newline="") as fh:
        fh.write("timestamp,utilization_gpu,memory_used,power_draw,temperature_gpu\n")
    while not stop_event.is_set():
        try:
            result = subprocess.run(
                [
                    nvidia_smi,
                    "--query-gpu=timestamp,utilization.gpu,memory.used,power.draw,temperature.gpu",
                    "--format=csv,noheader,nounits",
                ],
                capture_output=True,
                text=True,
                timeout=10,
            )
            if result.returncode == 0 and result.stdout.strip():
                line = result.stdout.strip().splitlines()[0]
                # Parse memory from the CSV
                parts = [p.strip() for p in line.split(",")]
                memory_used = int(parts[2]) if len(parts) >= 3 else 0
                with open(samples_csv, "a", newline="") as fh:
                    fh.write(f"{line}\n")
                if memory_used > memory_limit_mib:
                    limit_fired.append(memory_used)
                    # Also write marker file for shell compatibility
                    marker = Path(str(samples_csv) + ".memory-limit-exceeded")
                    marker.write_text(str(memory_used))
                    stop_event.set()
                    _kill_process_tree(proc)
                    return
        except Exception:
            # If nvidia-smi fails transiently, skip this sample
            pass
        time.sleep(1)


def _kill_process_tree(proc: subprocess.Popen) -> None:
    """Kill the process tree rooted at *proc*."""
    if proc.poll() is not None:
        return
    try:
        if is_windows():
            subprocess.run(
                ["taskkill", "/F", "/T", "/PID", str(proc.pid)],
                capture_output=True,
            )
        else:
            try:
                os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
            except ProcessLookupError:
                pass
    except Exception:
        # Last resort: terminate just the parent
        try:
            proc.terminate()
        except Exception:
            pass


def run_monitored(
    command: List[str],
    samples_csv: Path,
    log_file: Path,
    memory_limit_mib: int,
) -> int:
    """Run *command* with GPU monitoring.

    - Starts the command as a subprocess (new process group on Linux, new
      process group flags on Windows where available).
    - Runs a background thread that samples nvidia-smi every second.
    - Captures stdout+stderr, writing to both *log_file* and console.
    - If GPU memory exceeds *memory_limit_mib*, kills the process tree.
    - Returns the exit code of the command.

    On GPU memory limit exceeded, the command is killed and a marker file
    ``<samples_csv>.memory-limit-exceeded`` is written.
    """
    samples_csv = Path(samples_csv)
    log_file = Path(log_file)
    log_file.parent.mkdir(parents=True, exist_ok=True)

    # Start subprocess
    popen_kwargs: dict = {
        "stdout": subprocess.PIPE,
        "stderr": subprocess.STDOUT,
    }
    if is_windows():
        popen_kwargs["creationflags"] = subprocess.CREATE_NEW_PROCESS_GROUP  # type: ignore[attr-defined]
    else:
        popen_kwargs["preexec_fn"] = os.setsid

    proc = subprocess.Popen(command, **popen_kwargs)

    # Start GPU monitor
    stop_event = threading.Event()
    limit_fired: list = []
    monitor = threading.Thread(
        target=_gpu_monitor_thread,
        args=(proc, samples_csv, memory_limit_mib, stop_event, limit_fired),
        daemon=True,
    )
    monitor.start()

    # Read output, write to log and console
    with open(log_file, "wb") as log:
        assert proc.stdout is not None
        for chunk in iter(lambda: proc.stdout.read(4096), b""):
            log.write(chunk)
            log.flush()
            try:
                sys.stdout.buffer.write(chunk)
                sys.stdout.buffer.flush()
            except (BrokenPipeError, OSError):
                pass

    proc.wait()
    stop_event.set()
    monitor.join(timeout=5)

    if limit_fired:
        # Write marker file for shell compatibility (even though we already did
        # in the thread — ensure it exists)
        marker = Path(str(samples_csv) + ".memory-limit-exceeded")
        if not marker.exists():
            marker.write_text(str(limit_fired[0]))
        return 100  # distinct exit code for GPU memory limit

    return proc.returncode


# ──────────────────────────────────────────────────────────────────────
# freeze
# ──────────────────────────────────────────────────────────────────────


def sha256sum_file(path: Path) -> str:
    """Emulate ``sha256sum <path>`` output: '<sha256>  <basename>'."""
    path = Path(path)
    return f"{file_sha256(path)}  {path.name}"


def sha256_dir(directory: Path, excludes: Optional[List[str]] = None) -> List[Tuple[str, str]]:
    """Emulate ``find ... -print0 | sort -z | xargs -0 sha256sum``.

    Returns sorted list of (sha256, relative_posix_path) for all files under
    *directory*, optionally skipping paths whose basename or relative path
    matches an entry in *excludes*.
    """
    directory = Path(directory).expanduser().resolve()
    excludes = excludes or []
    entries: List[Tuple[str, str]] = []
    for dirpath, dirnames, filenames in os.walk(directory):
        dirnames.sort()
        for fn in sorted(filenames):
            full = Path(dirpath) / fn
            rel = full.relative_to(directory).as_posix()
            skip = False
            for exc in excludes:
                if rel == exc or fn == exc or full.as_posix().endswith("/" + exc):
                    skip = True
                    break
            if skip:
                continue
            h = file_sha256(full)
            entries.append((h, rel))
    entries.sort(key=lambda x: x[1])
    return entries


def freeze_output(output_root: Path, destination: Path) -> List[Tuple[str, str]]:
    """Compute SHA256 for every file under *output_root* (excluding the freeze
    evidence dir itself) and write a SHA256SUMS file at *destination*."""
    output_root = Path(output_root).expanduser().resolve()
    destination = Path(destination).expanduser().resolve()
    entries: List[Tuple[str, str]] = []
    for path in sorted(output_root.rglob("*"), key=lambda x: x.as_posix()):
        if not path.is_file():
            continue
        relative = path.relative_to(output_root)
        # Skip the freeze evidence directory
        if relative.parts[:2] == ("evidence", "freeze") or relative.parts[:1] == (
            "evidence-freeze",
        ):
            continue
        entries.append((file_sha256(path), relative.as_posix()))
    content = "".join(f"{digest}  {relative}\n" for digest, relative in entries)
    atomic_write_text(destination, content)
    return entries


# ──────────────────────────────────────────────────────────────────────
# CLI
# ──────────────────────────────────────────────────────────────────────


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    # ── verification ──
    vcs = sub.add_parser("verify-checksums", help="Verify SHA256SUMS file")
    vcs.add_argument("checksum_file")

    vba = sub.add_parser("verify-baseline-adapter",
                         help="Verify baseline adapter files against manifest")
    vba.add_argument("manifest")
    vba.add_argument("adapter_dir")

    vbm = sub.add_parser("verify-base-model-inventory",
                         help="Verify base model files against manifest")
    vbm.add_argument("manifest")
    vbm.add_argument("base_model_dir")

    vda = sub.add_parser("verify-dataset-annotation",
                         help="Verify dataset annotation file against manifest")
    vda.add_argument("manifest")
    vda.add_argument("data_root")

    vit = sub.add_parser("verify-image-tree",
                         help="Verify train/val image tree against manifest")
    vit.add_argument("manifest")
    vit.add_argument("data_root")

    vgp = sub.add_parser("verify-gpu", help="Verify GPU identity and memory")
    vgi = sub.add_parser("verify-git-identity",
                         help="Verify Git identity against manifest")
    vgi.add_argument("manifest")
    vgi.add_argument("repo_root")

    vap = sub.add_parser("verify-approval", help="Verify human approval file")
    vap.add_argument("approval_file")
    vap.add_argument("manifest")
    vap.add_argument("expected_type")
    vap.add_argument("output_root")
    vap.add_argument("prior_stage")

    vps = sub.add_parser("validate-prepared-split",
                         help="Validate fit/dev JSONL split")
    vps.add_argument("fit_jsonl")
    vps.add_argument("dev_jsonl")
    vps.add_argument("output_json")

    # ── utilities ──
    sub.add_parser("sha256", help="Print SHA256 of a file").add_argument("path")
    sub.add_parser("file-size", help="Print file size in bytes").add_argument("path")
    sub.add_parser("realpath", help="Resolve and print a path").add_argument("path")

    sri = sub.add_parser("runtime-info", help="Print runtime environment lines")
    sri.add_argument("output_root")

    swu = sub.add_parser("write-utc", help="Write UTC timestamp to a file")
    swu.add_argument("destination")

    swt = sub.add_parser("write-text", help="Write text to a file")
    swt.add_argument("destination")
    swt.add_argument("value")

    sbg = sub.add_parser("bind-git-head", help="Bind or verify Git HEAD")
    sbg.add_argument("path")
    sbg.add_argument("current_head")
    sbg.add_argument("--create", action="store_true")

    smv = sub.add_parser("manifest-value", help="Extract value from manifest")
    smv.add_argument("manifest")
    smv.add_argument("expression")

    ssf = sub.add_parser("sha256sum-file", help="Emulate sha256sum tool output")
    ssf.add_argument("path")

    ssd = sub.add_parser("sha256-dir", help="SHA256-sum all files under a directory")
    ssd.add_argument("directory")
    ssd.add_argument("--exclude", action="append", default=None,
                     help="Exclude paths matching this basename or relative path")

    sdk = sub.add_parser("disk-free-kib", help="Print available disk space in KiB")
    sdk.add_argument("path")

    sinv = sub.add_parser("inventory-files",
                          help="List all files under directory with rel-path and bytes")
    sinv.add_argument("directory")

    # ── execution ──
    srm = sub.add_parser("run-monitored",
                         help="Run command with GPU monitoring")
    srm.add_argument("--samples-csv", required=True, help="CSV path for GPU samples")
    srm.add_argument("--log", required=True, dest="log_file", help="Log file path")
    srm.add_argument("--memory-limit", required=True, type=int, dest="memory_limit",
                     help="GPU memory limit in MiB")
    srm.add_argument("command", nargs=argparse.REMAINDER,
                     help="Command to run (after --)")

    sal = sub.add_parser("acquire-lock", help="Acquire exclusive lock file")
    sal.add_argument("lock_file")

    srl = sub.add_parser("release-lock", help="Release lock file")
    srl.add_argument("lock_file")

    # ── freeze ──
    sfr = sub.add_parser("freeze", help="Freeze output directory SHA256")
    sfr.add_argument("output_root")
    sfr.add_argument("destination")

    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)

    # Normalize: strip a leading '--' from run-monitored command
    if args.command == "run-monitored" and args.command and args.command[0] == "--":
        args.command = args.command[1:]

    try:
        if args.command == "verify-checksums":
            for rel in verify_checksum_file(Path(args.checksum_file)):
                print(f"{rel}: OK")

        elif args.command == "verify-baseline-adapter":
            result = verify_baseline_adapter(
                try_parse_json(Path(args.manifest)), Path(args.adapter_dir)
            )
            print(json.dumps(result, indent=2, sort_keys=True))

        elif args.command == "verify-base-model-inventory":
            result = verify_base_model_inventory(
                try_parse_json(Path(args.manifest)), Path(args.base_model_dir)
            )
            print(json.dumps(result, indent=2, sort_keys=True))

        elif args.command == "verify-dataset-annotation":
            result = verify_dataset_annotation(
                try_parse_json(Path(args.manifest)), Path(args.data_root)
            )
            print(json.dumps(result, indent=2, sort_keys=True))

        elif args.command == "verify-image-tree":
            result = verify_image_tree(
                try_parse_json(Path(args.manifest)), Path(args.data_root)
            )
            print(json.dumps(result, indent=2, sort_keys=True))

        elif args.command == "verify-gpu":
            result = verify_gpu()
            print(json.dumps(result, indent=2, sort_keys=True))

        elif args.command == "verify-git-identity":
            result = verify_git_identity(
                try_parse_json(Path(args.manifest)), Path(args.repo_root)
            )
            print(json.dumps(result, indent=2, sort_keys=True))

        elif args.command == "verify-approval":
            verify_approval(
                Path(args.approval_file),
                Path(args.manifest),
                args.expected_type,
                Path(args.output_root),
                args.prior_stage,
            )
            print("approval: OK")

        elif args.command == "validate-prepared-split":
            result = validate_prepared_split(
                Path(args.fit_jsonl), Path(args.dev_jsonl), Path(args.output_json)
            )
            print(json.dumps(result, indent=2, sort_keys=True))

        elif args.command == "sha256":
            print(file_sha256(Path(args.path)))

        elif args.command == "sha256sum-file":
            print(sha256sum_file(Path(args.path)))

        elif args.command == "sha256-dir":
            for digest, rel in sha256_dir(Path(args.directory), args.exclude):
                print(f"{digest}  {rel}")

        elif args.command == "file-size":
            print(str(file_size(Path(args.path))))

        elif args.command == "realpath":
            print(str(resolve_path(args.path)))

        elif args.command == "runtime-info":
            print("\n".join(runtime_lines(Path(args.output_root))))

        elif args.command == "write-utc":
            atomic_write_text(Path(args.destination), f"{utc_now()}\n")

        elif args.command == "write-text":
            atomic_write_text(Path(args.destination), f"{args.value}\n")

        elif args.command == "bind-git-head":
            print(bind_git_head(
                Path(args.path), args.current_head, create=args.create
            ))

        elif args.command == "manifest-value":
            print(manifest_value(Path(args.manifest), args.expression))

        elif args.command == "disk-free-kib":
            print(str(disk_free_kib(Path(args.path))))

        elif args.command == "inventory-files":
            for rel, size in inventory_files(Path(args.directory)):
                print(f"{rel}\t{size}")

        elif args.command == "run-monitored":
            if not args.command:
                raise ValueError("no command provided to run-monitored")
            rc = run_monitored(
                command=args.command,
                samples_csv=Path(args.samples_csv),
                log_file=Path(args.log_file),
                memory_limit_mib=args.memory_limit,
            )
            return rc

        elif args.command == "acquire-lock":
            acquire_lock(Path(args.lock_file))
            print("lock acquired")

        elif args.command == "release-lock":
            release_lock(Path(args.lock_file))
            print("lock released")

        elif args.command == "freeze":
            entries = freeze_output(
                Path(args.output_root), Path(args.destination)
            )
            print(f"frozen files: {len(entries)}")

        return 0

    except Exception as exc:
        print(str(exc), file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
