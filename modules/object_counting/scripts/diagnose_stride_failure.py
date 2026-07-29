"""Isolated diagnostics for intermittent object-counting stride failures.

This entry point is intentionally separate from controlled training. It reads
manifests and an optional checkpoint copy, writes only to a new diagnostic
directory, and never saves model or optimizer state.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from importlib import metadata
from pathlib import Path
from typing import Any, Dict, Mapping, Optional, Sequence
import argparse
import faulthandler
import hashlib
import json
import logging
import math
import multiprocessing
import os
import platform
import random
import re
import subprocess
import sys
import traceback

import torch
import yaml
from torch.utils.data import DataLoader, WeightedRandomSampler


PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from modules.object_counting.src.data import (
    DetectionManifestDataset,
    attach_teacher_targets,
    build_class_balanced_sample_weights,
    detection_collate_fn,
    load_manifest,
)
from modules.object_counting.src.model import load_detector_checkpoint
from modules.object_counting.src.training import (
    DetectionLoss,
    _autocast_context,
    _input_dtype_for_model,
    _move_target_to_device,
)


LOGGER = logging.getLogger(__name__)
MODULE_ROOT = Path(__file__).resolve().parents[1]
DIAGNOSTIC_FORBIDDEN_ROOT = PROJECT_ROOT
DEFAULT_CONFIG = MODULE_ROOT / "configs" / "default.yaml"
SOURCE_IDENTITY_PATHS = (
    Path(__file__).resolve(),
    MODULE_ROOT / "src" / "data.py",
    MODULE_ROOT / "src" / "model.py",
    MODULE_ROOT / "src" / "training.py",
)
SAMPLE_CONTEXT_PATTERN = re.compile(
    r"sample_index=(?P<index>\d+)\s+"
    r"sample_id=(?P<sample_id>\S+)\s+"
    r"image=(?P<image>\S+)"
)


@dataclass(frozen=True)
class Experiment:
    """One isolated diagnostic experiment."""

    name: str
    kind: str
    num_workers: int
    pin_memory: bool
    include_model: bool = False


class DiagnosticSampleError(RuntimeError):
    """Attach stable manifest context to a sample-loading failure."""

    def __init__(
        self,
        message: str,
        *,
        sample_index: Optional[int] = None,
        sample_id: Optional[str] = None,
        image: Optional[str] = None,
    ) -> None:
        super().__init__(message)
        self.sample_index = sample_index
        self.sample_id = sample_id
        self.image = image


class DiagnosticStageError(RuntimeError):
    """Attach the failing model stage and current batch evidence."""

    def __init__(
        self,
        message: str,
        *,
        failure_stage: str,
        current_batch: Optional[Dict[str, Any]],
    ) -> None:
        super().__init__(message)
        self.failure_stage = failure_stage
        self.current_batch = current_batch


class DiagnosticDataset(torch.utils.data.Dataset):
    """Wrap the production dataset and preserve failing sample identity."""

    def __init__(self, dataset: DetectionManifestDataset) -> None:
        self.dataset = dataset
        self.records = dataset.records

    def __len__(self) -> int:
        """Return the wrapped dataset size."""
        return len(self.dataset)

    def set_epoch(self, epoch: int) -> None:
        """Forward deterministic epoch identity to the production dataset."""
        self.dataset.set_epoch(epoch)

    def __getitem__(self, index: int) -> Dict[str, Any]:
        """Load one sample and enrich any exception with manifest context."""
        record = self.records[index]
        sample_id = str(record.get("sample_id", index))
        image = str(record.get("image", ""))
        try:
            return self.dataset[index]
        except Exception as error:
            message = (
                f"sample_index={index} sample_id={sample_id} image={image}: "
                f"{type(error).__name__}: {error}"
            )
            raise DiagnosticSampleError(
                message,
                sample_index=index,
                sample_id=sample_id,
                image=image,
            ) from error


class EventWriter:
    """Append durable JSONL progress records during a probe."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def emit(self, event: str, **payload: Any) -> None:
        """Append and flush one structured event."""
        record = {"event": event, **payload}
        with self.path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
            handle.flush()


def build_parser() -> argparse.ArgumentParser:
    """Build the isolated diagnostic CLI parser."""
    parser = argparse.ArgumentParser(
        description=(
            "Diagnose intermittent object-counting stride failures without "
            "modifying controlled training outputs"
        )
    )
    parser.add_argument("--train-manifest", required=True)
    parser.add_argument("--teacher-manifest")
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--config", required=True)
    parser.add_argument("--checkpoint")
    parser.add_argument("--run-identity-file")
    parser.add_argument("--formal-output-root", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument(
        "--probe",
        choices=["image", "loader", "matrix", "model", "all"],
        default="all",
    )
    parser.add_argument("--device")
    parser.add_argument("--precision", choices=["fp32", "fp16", "bf16"])
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--num-workers", type=int, default=8)
    parser.add_argument(
        "--pin-memory",
        choices=["auto", "true", "false"],
        default="auto",
    )
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--max-batches-per-epoch", type=int)
    parser.add_argument("--max-records", type=int)
    parser.add_argument("--augmentation-seed", type=int)
    parser.add_argument(
        "--no-class-balanced-sampling",
        action="store_false",
        dest="class_balanced_sampling",
    )
    parser.set_defaults(class_balanced_sampling=True)
    parser.add_argument("--expected-checkpoint-sha256")
    parser.add_argument("--expected-checkpoint-epoch", type=int)
    parser.add_argument("--expected-manifest-sha256")
    parser.add_argument("--diagnostic-only", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    return parser


def _load_config(path: Path) -> Dict[str, Any]:
    """Load a full snapshot or overlay a round config on module defaults."""
    payload = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    if not isinstance(payload, dict):
        raise ValueError("diagnostic config root must be an object")
    if path.resolve() == DEFAULT_CONFIG.resolve():
        return payload
    base = yaml.safe_load(DEFAULT_CONFIG.read_text(encoding="utf-8")) or {}
    if not isinstance(base, dict):
        raise ValueError("default object-counting config root must be an object")
    return _deep_update(base, payload)


def _deep_update(
    base: Mapping[str, Any],
    override: Mapping[str, Any],
) -> Dict[str, Any]:
    """Recursively overlay a diagnostic config snapshot."""
    merged = dict(base)
    for key, value in override.items():
        if isinstance(value, Mapping) and isinstance(merged.get(key), Mapping):
            merged[key] = _deep_update(merged[key], value)
        else:
            merged[key] = value
    return merged


def _resolve_file(path_value: str, description: str) -> Path:
    """Resolve and require one diagnostic input file."""
    path = Path(path_value).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(f"{description} is missing: {path}")
    return path


def _resolve_directory(path_value: str, description: str) -> Path:
    """Resolve and require one diagnostic input directory."""
    path = Path(path_value).expanduser().resolve()
    if not path.is_dir():
        raise FileNotFoundError(f"{description} is missing: {path}")
    return path


def _load_json_object(path: Path, description: str) -> Dict[str, Any]:
    """Load one required non-empty JSON object."""
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict) or not payload:
        raise ValueError(f"{description} must contain a non-empty object")
    return payload


def _torch_load_cpu(path: Path) -> Any:
    """Load a trusted local checkpoint copy while keeping storages on CPU."""
    try:
        return torch.load(path, map_location="cpu", weights_only=True)
    except TypeError:
        return torch.load(path, map_location="cpu")


def _is_within(path: Path, parent: Path) -> bool:
    """Return whether path equals or is nested below parent."""
    return path == parent or parent in path.parents


def _resolve_pin_memory(value: str, device: str) -> bool:
    """Resolve an explicit or CUDA-derived pin-memory setting."""
    if value == "true":
        return True
    if value == "false":
        return False
    return str(device).startswith("cuda") and torch.cuda.is_available()


def _as_float(value: Any, description: str) -> float:
    """Parse one controlled numeric identity value."""
    try:
        return float(value)
    except (TypeError, ValueError) as error:
        raise ValueError(
            f"controlled run identity {description} must be numeric"
        ) from error


def _validate_controlled_identity(
    *,
    run_identity: Mapping[str, Any],
    config: Mapping[str, Any],
    batch_size: int,
    precision: str,
    augmentation_seed: int,
) -> None:
    """Bind diagnostic runtime values to the failed controlled run."""
    required = (
        "recipe",
        "seed",
        "learning_rate",
        "model_width",
        "count_loss_weight",
        "batch_size",
        "augmentation_seed",
        "epochs",
        "data_artifact_sha256",
    )
    missing = [key for key in required if key not in run_identity]
    if missing:
        raise ValueError(
            "controlled run identity lacks required fields: "
            + ", ".join(missing)
        )
    training = config.get("training", {})
    loss = training.get("loss", {}) if isinstance(training, Mapping) else {}
    expected_exact = {
        "seed": int(training.get("seed", 42)),
        "model_width": int(config.get("model_width", 24)),
        "batch_size": int(batch_size),
        "augmentation_seed": int(augmentation_seed),
        "epochs": int(training.get("epochs", 120)),
    }
    for key, expected in expected_exact.items():
        try:
            actual = int(run_identity[key])
        except (TypeError, ValueError) as error:
            raise ValueError(
                f"controlled run identity {key} must be an integer"
            ) from error
        if actual != expected:
            raise ValueError(
                f"diagnostic {key}={expected} does not match "
                f"controlled run identity {actual}"
            )
    identity_count_weight = _as_float(
        run_identity["count_loss_weight"],
        "count_loss_weight",
    )
    config_count_weight = float(loss.get("count_loss_weight", 0.2))
    if identity_count_weight != config_count_weight:
        raise ValueError(
            "diagnostic count_loss_weight does not match controlled run identity"
        )
    config_precision = str(config.get("precision", precision)).lower()
    if config_precision != precision.lower():
        raise ValueError(
            "diagnostic precision does not match the failed run config snapshot"
        )
    recipe = str(run_identity["recipe"])
    teacher_enabled = bool(config.get("teacher", {}).get("enabled", False))
    if (recipe == "distill") != teacher_enabled:
        raise ValueError(
            "diagnostic recipe does not match the failed run config snapshot"
        )


def _build_learning_rate_scheduler(
    optimizer: torch.optim.Optimizer,
    *,
    training_config: Mapping[str, Any],
    total_epochs: int,
) -> torch.optim.lr_scheduler.LambdaLR:
    """Mirror the formal warmup/cosine epoch scheduler exactly."""
    warmup_epochs = max(0, int(training_config.get("warmup_epochs", 5)))

    def learning_rate_factor(step: int) -> float:
        if warmup_epochs and step < warmup_epochs:
            return float(step + 1) / float(warmup_epochs)
        cosine_steps = max(1, int(total_epochs) - warmup_epochs)
        progress = min(
            1.0,
            max(0.0, (step - warmup_epochs) / cosine_steps),
        )
        return 0.5 * (1.0 + math.cos(math.pi * progress))

    return torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lr_lambda=learning_rate_factor,
    )


def _build_experiments(
    *,
    probe: str,
    num_workers: int,
    pin_memory: bool,
) -> list[Experiment]:
    """Return the exact single-variable experiment sequence."""
    requested = max(0, int(num_workers))
    if probe == "image":
        return [Experiment("image_direct", "image", 0, False)]
    if probe == "loader":
        return [Experiment("loader_requested", "loader", requested, pin_memory)]
    if probe == "matrix":
        return [
            Experiment("single_process_no_pin", "loader", 0, False),
            Experiment("workers_no_pin", "loader", requested, False),
            Experiment("workers_with_pin", "loader", requested, True),
        ]
    if probe == "model":
        return [
            Experiment(
                "model_training_step",
                "model",
                requested,
                pin_memory,
                include_model=True,
            )
        ]
    return [
        Experiment("image_direct", "image", 0, False),
        Experiment("single_process_no_pin", "loader", 0, False),
        Experiment("workers_no_pin", "loader", requested, False),
        Experiment("workers_with_pin", "loader", requested, True),
        Experiment(
            "model_training_step",
            "model",
            requested,
            pin_memory,
            include_model=True,
        ),
    ]


def _prepare_plan(args: argparse.Namespace) -> tuple[Dict[str, Any], Dict[str, Any]]:
    """Validate immutable inputs and build the diagnostic execution plan."""
    if sys.version_info < (3, 10):
        raise RuntimeError(
            "object_counting diagnostics require the StarVision Python 3.10+ "
            "environment; the LAE-DINO Python 3.8 environment is forbidden"
        )
    git_status = _git_value("status", "--short")
    if git_status is None:
        raise RuntimeError("diagnostics must run inside a valid Git worktree")
    if git_status:
        raise RuntimeError(
            "diagnostics require a clean Git worktree; local changes are forbidden"
        )
    train_manifest = _resolve_file(args.train_manifest, "train manifest")
    data_root = _resolve_directory(args.data_root, "dataset root")
    config_path = _resolve_file(args.config, "config snapshot")
    formal_output_root = _resolve_directory(
        args.formal_output_root,
        "formal output root",
    )
    output_dir = Path(args.output_dir).expanduser().resolve()
    if output_dir.exists():
        raise FileExistsError(
            "diagnostic output directory must not already exist: "
            f"{output_dir}"
        )
    if _is_within(output_dir, formal_output_root):
        raise ValueError(
            "diagnostic output directory must be outside the formal output root"
        )
    if _is_within(output_dir, data_root):
        raise ValueError(
            "diagnostic output directory must be outside the read-only dataset"
        )
    if _is_within(output_dir, DIAGNOSTIC_FORBIDDEN_ROOT):
        raise ValueError(
            "diagnostic output directory must be outside the StarVision project"
        )

    checkpoint = (
        _resolve_file(args.checkpoint, "checkpoint copy")
        if args.checkpoint
        else None
    )
    if args.probe in {"model", "all"} and checkpoint is None:
        raise ValueError(f"--probe {args.probe} requires --checkpoint")
    if args.probe in {"model", "all"}:
        if not args.expected_manifest_sha256:
            raise ValueError(
                f"--probe {args.probe} requires --expected-manifest-sha256"
            )
        if not args.expected_checkpoint_sha256:
            raise ValueError(
                f"--probe {args.probe} requires --expected-checkpoint-sha256"
            )
        if args.expected_checkpoint_epoch is None:
            raise ValueError(
                f"--probe {args.probe} requires --expected-checkpoint-epoch"
            )
    if checkpoint is not None and _is_within(checkpoint, formal_output_root):
        raise ValueError(
            "diagnostics require a checkpoint copy outside the formal output root"
        )
    teacher_manifest = (
        _resolve_file(args.teacher_manifest, "teacher manifest")
        if args.teacher_manifest
        else None
    )
    run_identity_file = (
        _resolve_file(args.run_identity_file, "run identity file")
        if args.run_identity_file
        else None
    )
    if checkpoint is not None and run_identity_file is None:
        raise ValueError("checkpoint diagnostics require --run-identity-file")
    run_identity = (
        _load_json_object(run_identity_file, "run identity file")
        if run_identity_file
        else None
    )
    config = _load_config(config_path)
    device = str(args.device or config.get("device", "cuda:0"))
    precision = str(args.precision or config.get("precision", "bf16"))
    pin_memory = _resolve_pin_memory(args.pin_memory, device)
    augmentation_seed = (
        int(args.augmentation_seed)
        if args.augmentation_seed is not None
        else int(config.get("training", {}).get("augmentation_seed", 42))
    )
    if args.batch_size <= 0:
        raise ValueError("--batch-size must be positive")
    if args.epochs <= 0:
        raise ValueError("--epochs must be positive")
    if args.max_batches_per_epoch is not None and args.max_batches_per_epoch <= 0:
        raise ValueError("--max-batches-per-epoch must be positive")
    if args.max_records is not None and args.max_records <= 0:
        raise ValueError("--max-records must be positive")
    if device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError(f"requested diagnostic device is unavailable: {device}")

    manifest_sha256 = _sha256(train_manifest)
    if (
        args.expected_manifest_sha256
        and args.expected_manifest_sha256 != manifest_sha256
    ):
        raise ValueError("train manifest SHA256 does not match the expected value")
    checkpoint_sha256 = _sha256(checkpoint) if checkpoint is not None else None
    if (
        checkpoint_sha256
        and args.expected_checkpoint_sha256
        and args.expected_checkpoint_sha256 != checkpoint_sha256
    ):
        raise ValueError("checkpoint SHA256 does not match the expected value")
    teacher_manifest_sha256 = (
        _sha256(teacher_manifest) if teacher_manifest else None
    )
    if run_identity is not None:
        data_identity = run_identity.get("data_artifact_sha256", {})
        if not isinstance(data_identity, dict):
            raise ValueError(
                "run identity data_artifact_sha256 must be an object"
            )
        expected_train_sha256 = data_identity.get(
            "fixed_train_manifest_sha256"
        )
        if (
            expected_train_sha256 is not None
            and expected_train_sha256 != manifest_sha256
        ):
            raise ValueError(
                "train manifest does not match the controlled run identity"
            )
        expected_teacher_sha256 = data_identity.get("teacher_manifest_sha256")
        if teacher_manifest_sha256 is not None and (
            expected_teacher_sha256 != teacher_manifest_sha256
        ):
            raise ValueError(
                "teacher manifest does not match the controlled run identity"
            )
        if (
            run_identity.get("recipe") == "distill"
            and args.probe in {"model", "all"}
            and teacher_manifest is None
        ):
            raise ValueError(
                "distillation model diagnostics require --teacher-manifest"
            )
        if args.probe in {"model", "all"}:
            _validate_controlled_identity(
                run_identity=run_identity,
                config=config,
                batch_size=int(args.batch_size),
                precision=precision,
                augmentation_seed=augmentation_seed,
            )
    checkpoint_payload = None
    if checkpoint is not None:
        checkpoint_payload = _torch_load_cpu(checkpoint)
        if not isinstance(checkpoint_payload, dict):
            raise ValueError("checkpoint copy must contain a dictionary")
        if checkpoint_payload.get("run_identity") != run_identity:
            raise ValueError(
                "checkpoint copy run identity does not match "
                "--run-identity-file"
            )
        if args.probe in {"model", "all"}:
            required_checkpoint_keys = (
                "state_dict",
                "optimizer_state_dict",
                "scheduler_state_dict",
                "scaler_state_dict",
                "epoch",
                "python_random_state",
                "torch_random_state",
                "training_config",
            )
            missing_checkpoint_keys = [
                key
                for key in required_checkpoint_keys
                if key not in checkpoint_payload
            ]
            if missing_checkpoint_keys:
                raise ValueError(
                    "checkpoint copy lacks required resume state: "
                    + ", ".join(missing_checkpoint_keys)
                )
            if checkpoint_payload["training_config"] != config:
                raise ValueError(
                    "checkpoint training config does not match --config"
                )
    start_epoch = (
        int(checkpoint_payload.get("epoch", 0))
        if checkpoint_payload is not None
        else 0
    )
    if start_epoch < 0:
        raise ValueError("checkpoint epoch must not be negative")
    if checkpoint_payload is not None and args.probe in {"model", "all"}:
        if start_epoch != int(args.expected_checkpoint_epoch):
            raise ValueError(
                "checkpoint epoch does not match --expected-checkpoint-epoch"
            )
        scheduler_state = checkpoint_payload["scheduler_state_dict"]
        scheduler_epoch = int(scheduler_state.get("last_epoch", -1))
        if scheduler_epoch != start_epoch:
            raise ValueError(
                "checkpoint scheduler epoch does not match checkpoint epoch"
            )

    experiments = _build_experiments(
        probe=args.probe,
        num_workers=args.num_workers,
        pin_memory=pin_memory,
    )
    inputs = {
        "train_manifest": str(train_manifest),
        "train_manifest_sha256": manifest_sha256,
        "teacher_manifest": str(teacher_manifest) if teacher_manifest else None,
        "teacher_manifest_sha256": teacher_manifest_sha256,
        "checkpoint": str(checkpoint) if checkpoint else None,
        "checkpoint_sha256": checkpoint_sha256,
        "config": str(config_path),
        "config_sha256": _sha256(config_path),
        "run_identity_file": (
            str(run_identity_file) if run_identity_file else None
        ),
        "run_identity_sha256": (
            _sha256(run_identity_file) if run_identity_file else None
        ),
        "data_root": str(data_root),
        "formal_output_root": str(formal_output_root),
        "output_dir": str(output_dir),
    }
    plan = {
        "schema_version": "1.0",
        "diagnostic_only": True,
        "probe": args.probe,
        "device": device,
        "precision": precision,
        "batch_size": int(args.batch_size),
        "start_epoch": start_epoch,
        "epochs": int(args.epochs),
        "max_batches_per_epoch": args.max_batches_per_epoch,
        "max_records": args.max_records,
        "augmentation_seed": augmentation_seed,
        "class_balanced_sampling": bool(args.class_balanced_sampling),
        "experiments": [asdict(item) for item in experiments],
        "inputs": inputs,
        "run_identity": run_identity,
    }
    runtime = {
        "config": config,
        "train_manifest": train_manifest,
        "teacher_manifest": teacher_manifest,
        "checkpoint": checkpoint,
        "output_dir": output_dir,
        "experiments": experiments,
    }
    return plan, runtime


def _sha256(path: Path) -> str:
    """Return the SHA256 digest of one file."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _git_value(*arguments: str) -> Optional[str]:
    """Read one Git identity value without mutating the worktree."""
    completed = subprocess.run(
        ["git", *arguments],
        cwd=PROJECT_ROOT,
        capture_output=True,
        check=False,
        text=True,
    )
    if completed.returncode != 0:
        return None
    return completed.stdout.strip()


def _command_snapshot(arguments: Sequence[str]) -> Dict[str, Any]:
    """Run one read-only environment command and capture its result."""
    completed = subprocess.run(
        list(arguments),
        cwd=PROJECT_ROOT,
        capture_output=True,
        check=False,
        text=True,
    )
    return {
        "arguments": list(arguments),
        "returncode": completed.returncode,
        "stdout": completed.stdout.strip(),
        "stderr": completed.stderr.strip(),
    }


def _distribution_version(name: str) -> Optional[str]:
    """Return an installed distribution version when available."""
    try:
        return metadata.version(name)
    except metadata.PackageNotFoundError:
        return None


def _environment_snapshot() -> Dict[str, Any]:
    """Capture runtime, package, GPU, Git, and source identities."""
    cuda: Dict[str, Any] = {
        "available": torch.cuda.is_available(),
        "runtime": torch.version.cuda,
        "cudnn": torch.backends.cudnn.version(),
    }
    if torch.cuda.is_available():
        cuda["devices"] = [
            {
                "index": index,
                "name": torch.cuda.get_device_name(index),
                "capability": list(torch.cuda.get_device_capability(index)),
                "total_memory_bytes": torch.cuda.get_device_properties(
                    index
                ).total_memory,
            }
            for index in range(torch.cuda.device_count())
        ]
    return {
        "python": {
            "executable": sys.executable,
            "version": sys.version,
            "implementation": platform.python_implementation(),
        },
        "platform": platform.platform(),
        "process_id": os.getpid(),
        "multiprocessing_start_method": (
            multiprocessing.get_context().get_start_method()
        ),
        "packages": {
            "torch": torch.__version__,
            "torchvision": _distribution_version("torchvision"),
            "numpy": _distribution_version("numpy"),
            "Pillow": _distribution_version("Pillow"),
            "PyYAML": _distribution_version("PyYAML"),
        },
        "torch_amp_grad_scaler_available": hasattr(torch.amp, "GradScaler"),
        "cuda": cuda,
        "torch_config": torch.__config__.show(),
        "pip_check": _command_snapshot(
            [sys.executable, "-m", "pip", "check"]
        ),
        "git": {
            "revision": _git_value("rev-parse", "HEAD"),
            "branch": _git_value("branch", "--show-current"),
            "status_short": _git_value("status", "--short"),
        },
        "source_sha256": {
            str(path.relative_to(PROJECT_ROOT)): _sha256(path)
            for path in SOURCE_IDENTITY_PATHS
        },
    }


def _load_diagnostic_records(
    *,
    train_manifest: Path,
    teacher_manifest: Optional[Path],
    config: Mapping[str, Any],
    max_records: Optional[int],
) -> tuple[list[Dict[str, Any]], Dict[str, Any]]:
    """Load the fixed training manifest and optional teacher targets."""
    records = load_manifest(train_manifest)
    teacher_audit: Dict[str, Any] = {}
    if teacher_manifest is not None:
        teacher_records = load_manifest(teacher_manifest)
        teacher_config = config.get("teacher", {})
        records, teacher_audit = attach_teacher_targets(
            records,
            teacher_records,
            confidence_threshold=float(
                teacher_config.get("confidence_threshold", 0.25)
            ),
            min_match_iou=float(teacher_config.get("min_match_iou", 0.3)),
        )
    if max_records is not None:
        records = records[: int(max_records)]
    if not records:
        raise ValueError("diagnostic manifest contains no records")
    return records, teacher_audit


def _make_dataset(
    *,
    records: Sequence[Dict[str, Any]],
    data_root: Path,
    config: Mapping[str, Any],
    augmentation_seed: int,
) -> DiagnosticDataset:
    """Build the production dataset wrapped with failure context."""
    training_config = config.get("training", {})
    dataset = DetectionManifestDataset(
        records,
        dataset_root=data_root,
        input_size=config.get("input_size", [640, 640]),
        class_names=config.get("class_names", []),
        augmentation=training_config.get("augmentation", {}),
        augmentation_seed=augmentation_seed,
    )
    return DiagnosticDataset(dataset)


def _make_loader(
    *,
    dataset: DiagnosticDataset,
    batch_size: int,
    num_workers: int,
    pin_memory: bool,
    augmentation_seed: int,
    class_balanced_sampling: bool,
    class_count: int,
) -> DataLoader:
    """Construct an explicit diagnostic equivalent of the training loader."""
    sampler = None
    if class_balanced_sampling and len(dataset.records) > 0:
        weights = build_class_balanced_sample_weights(
            dataset.records,
            num_classes=class_count,
        )
        generator = torch.Generator().manual_seed(augmentation_seed)
        sampler = WeightedRandomSampler(
            weights,
            num_samples=len(weights),
            replacement=True,
            generator=generator,
        )
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=sampler is None,
        sampler=sampler,
        num_workers=num_workers,
        collate_fn=detection_collate_fn,
        pin_memory=pin_memory,
        persistent_workers=False,
    )


def _set_loader_epoch(
    loader: DataLoader,
    *,
    epoch: int,
    augmentation_seed: int,
) -> None:
    """Mirror controlled training epoch seeding."""
    if hasattr(loader.dataset, "set_epoch"):
        loader.dataset.set_epoch(epoch)
    generator = getattr(loader.sampler, "generator", None)
    if isinstance(generator, torch.Generator):
        generator.manual_seed(augmentation_seed + epoch)


def _tensor_metadata(tensor: torch.Tensor) -> Dict[str, Any]:
    """Return shape and storage metadata needed for stride diagnosis."""
    return {
        "shape": list(tensor.shape),
        "stride": list(tensor.stride()),
        "dtype": str(tensor.dtype),
        "device": str(tensor.device),
        "contiguous": tensor.is_contiguous(),
        "pinned": tensor.is_pinned(),
        "storage_offset": tensor.storage_offset(),
    }


def _batch_metadata(batch: Mapping[str, Any]) -> Dict[str, Any]:
    """Capture batch and target tensor metadata."""
    targets = []
    for target in batch["targets"]:
        tensor_fields = {
            key: _tensor_metadata(value)
            for key, value in target.items()
            if isinstance(value, torch.Tensor)
        }
        targets.append({
            "sample_id": target.get("sample_id"),
            "image": target.get("image"),
            "tensors": tensor_fields,
        })
    return {
        "images": _tensor_metadata(batch["images"]),
        "targets": targets,
    }


def _run_image_probe(
    *,
    dataset: DiagnosticDataset,
    start_epoch: int,
    epochs: int,
    max_samples_per_epoch: Optional[int],
    events: EventWriter,
) -> Dict[str, Any]:
    """Exercise Pillow, NumPy, and direct dataset tensor conversion."""
    processed = 0
    last_sample: Optional[Dict[str, Any]] = None
    for epoch in range(start_epoch, start_epoch + epochs):
        dataset.set_epoch(epoch)
        limit = len(dataset)
        if max_samples_per_epoch is not None:
            limit = min(limit, max_samples_per_epoch)
        events.emit("epoch_started", epoch=epoch, samples=limit)
        for index in range(limit):
            sample = dataset[index]
            processed += 1
            last_sample = {
                "sample_id": sample["target"].get("sample_id"),
                "image": sample["target"].get("image"),
                "tensor": _tensor_metadata(sample["image"]),
            }
            if processed == 1 or processed % 250 == 0:
                events.emit(
                    "sample_loaded",
                    epoch=epoch,
                    index=index,
                    processed_samples=processed,
                    **last_sample,
                )
        events.emit("epoch_completed", epoch=epoch, processed_samples=processed)
    return {
        "start_epoch": start_epoch,
        "processed_samples": processed,
        "completed_epochs": epochs,
        "last_sample": last_sample,
    }


def _run_loader_probe(
    *,
    loader: DataLoader,
    device: torch.device,
    start_epoch: int,
    epochs: int,
    max_batches_per_epoch: Optional[int],
    augmentation_seed: int,
    events: EventWriter,
) -> Dict[str, Any]:
    """Exercise DataLoader worker, IPC, collation, pin, and transfer paths."""
    processed_batches = 0
    processed_samples = 0
    last_batch: Optional[Dict[str, Any]] = None
    for epoch in range(start_epoch, start_epoch + epochs):
        _set_loader_epoch(
            loader,
            epoch=epoch,
            augmentation_seed=augmentation_seed,
        )
        events.emit("epoch_started", epoch=epoch)
        iterator = iter(loader)
        try:
            for batch_index, batch in enumerate(iterator):
                last_batch = _batch_metadata(batch)
                batch["images"].to(device)
                processed_batches += 1
                processed_samples += len(batch["targets"])
                if processed_batches == 1 or processed_batches % 50 == 0:
                    events.emit(
                        "batch_loaded",
                        epoch=epoch,
                        batch_index=batch_index,
                        processed_batches=processed_batches,
                        processed_samples=processed_samples,
                        metadata=last_batch,
                    )
                if (
                    max_batches_per_epoch is not None
                    and batch_index + 1 >= max_batches_per_epoch
                ):
                    break
        finally:
            shutdown = getattr(iterator, "_shutdown_workers", None)
            if callable(shutdown):
                shutdown()
        events.emit(
            "epoch_completed",
            epoch=epoch,
            processed_batches=processed_batches,
            processed_samples=processed_samples,
        )
    return {
        "start_epoch": start_epoch,
        "processed_batches": processed_batches,
        "processed_samples": processed_samples,
        "completed_epochs": epochs,
        "last_batch": last_batch,
    }


def _run_model_probe(
    *,
    loader: DataLoader,
    checkpoint: Path,
    config: Mapping[str, Any],
    run_identity: Mapping[str, Any],
    device: torch.device,
    precision: str,
    start_epoch: int,
    epochs: int,
    max_batches_per_epoch: Optional[int],
    augmentation_seed: int,
    events: EventWriter,
) -> Dict[str, Any]:
    """Run in-memory model/loss/backward/optimizer steps without saving."""
    checkpoint_digest_before = _sha256(checkpoint)
    model, checkpoint_metadata = load_detector_checkpoint(str(checkpoint))
    model = model.to(device)
    model.train()
    class_names = list(getattr(model, "class_names", ()))
    configured_names = list(config.get("class_names", []))
    if class_names != configured_names:
        raise ValueError(
            "checkpoint class names do not match the diagnostic config"
        )
    loss_config = config.get("training", {}).get("loss", {})
    criterion = DetectionLoss(
        num_classes=len(class_names),
        box_weight=float(loss_config.get("box_weight", 5.0)),
        objectness_weight=float(loss_config.get("objectness_weight", 1.0)),
        class_weight=float(loss_config.get("class_weight", 1.0)),
        no_object_weight=float(loss_config.get("no_object_weight", 0.2)),
        hard_label_weight=float(loss_config.get("hard_label_weight", 1.0)),
        distill_weight=float(loss_config.get("distill_weight", 0.5)),
        count_loss_weight=float(loss_config.get("count_loss_weight", 0.2)),
    )
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=_as_float(run_identity["learning_rate"], "learning_rate"),
        weight_decay=float(config.get("training", {}).get("weight_decay", 1e-4)),
    )
    scheduler = _build_learning_rate_scheduler(
        optimizer,
        training_config=config.get("training", {}),
        total_epochs=int(run_identity["epochs"]),
    )
    optimizer_state = checkpoint_metadata.get("optimizer_state_dict")
    if not isinstance(optimizer_state, dict):
        raise ValueError("checkpoint copy lacks optimizer_state_dict")
    optimizer.load_state_dict(optimizer_state)
    scheduler_state = checkpoint_metadata.get("scheduler_state_dict")
    if not isinstance(scheduler_state, dict):
        raise ValueError("checkpoint copy lacks scheduler_state_dict")
    scheduler.load_state_dict(scheduler_state)
    scaler = torch.amp.GradScaler(
        "cuda",
        enabled=device.type == "cuda" and precision == "fp16",
        init_scale=float(
            config.get("training", {}).get("amp_init_scale", 128.0)
        ),
    )
    scaler_state = checkpoint_metadata.get("scaler_state_dict")
    if not isinstance(scaler_state, dict):
        raise ValueError("checkpoint copy lacks scaler_state_dict")
    scaler.load_state_dict(scaler_state)
    random.setstate(checkpoint_metadata["python_random_state"])
    torch.set_rng_state(checkpoint_metadata["torch_random_state"])
    if device.type == "cuda" and checkpoint_metadata.get("cuda_random_state_all"):
        torch.cuda.set_rng_state_all(
            checkpoint_metadata["cuda_random_state_all"]
        )

    optimizer_steps = 0
    processed_samples = 0
    last_loss: Optional[Dict[str, float]] = None
    learning_rates: list[Dict[str, Any]] = []
    max_grad_norm = float(
        config.get("training", {}).get("gradient_clip_norm", 5.0)
    )
    for epoch in range(start_epoch, start_epoch + epochs):
        epoch_optimizer_steps = optimizer_steps
        _set_loader_epoch(
            loader,
            epoch=epoch,
            augmentation_seed=augmentation_seed,
        )
        events.emit("epoch_started", epoch=epoch)
        iterator = iter(loader)
        failure_stage = "batch_load"
        current_batch: Optional[Dict[str, Any]] = None
        try:
            for batch_index, batch in enumerate(iterator):
                current_batch = _batch_metadata(batch)
                failure_stage = "device_transfer"
                images = batch["images"].to(device)
                input_dtype = _input_dtype_for_model(model)
                if input_dtype != torch.float32:
                    images = images.to(dtype=input_dtype)
                targets = [
                    _move_target_to_device(target, device)
                    for target in batch["targets"]
                ]
                optimizer.zero_grad(set_to_none=True)
                failure_stage = "forward"
                with _autocast_context(device, precision):
                    raw_output = model(images)
                    failure_stage = "loss"
                    losses = criterion(raw_output, targets)
                failure_stage = "backward"
                scaler.scale(losses["loss"]).backward()
                if max_grad_norm > 0.0:
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(
                        model.parameters(),
                        max_grad_norm,
                    )
                failure_stage = "optimizer"
                scale_before = scaler.get_scale() if scaler.is_enabled() else None
                scaler.step(optimizer)
                scaler.update()
                if not scaler.is_enabled() or scaler.get_scale() >= float(
                    scale_before
                ):
                    optimizer_steps += 1
                processed_samples += len(targets)
                last_loss = {
                    key: float(value.detach().item())
                    for key, value in losses.items()
                    if isinstance(value, torch.Tensor) and value.numel() == 1
                }
                events.emit(
                    "optimizer_step",
                    epoch=epoch,
                    batch_index=batch_index,
                    optimizer_steps=optimizer_steps,
                    processed_samples=processed_samples,
                    loss=last_loss,
                    batch=current_batch,
                )
                failure_stage = "batch_load"
                if (
                    max_batches_per_epoch is not None
                    and batch_index + 1 >= max_batches_per_epoch
                ):
                    break
        except Exception as error:
            events.emit(
                "model_stage_failed",
                epoch=epoch,
                failure_stage=failure_stage,
                current_batch=current_batch,
                error_type=type(error).__name__,
                error=str(error),
            )
            raise DiagnosticStageError(
                f"{failure_stage}: {type(error).__name__}: {error}",
                failure_stage=failure_stage,
                current_batch=current_batch,
            ) from error
        finally:
            shutdown = getattr(iterator, "_shutdown_workers", None)
            if callable(shutdown):
                shutdown()
        if optimizer_steps > epoch_optimizer_steps:
            scheduler.step()
        current_learning_rate = float(scheduler.get_last_lr()[0])
        learning_rates.append({
            "epoch": epoch + 1,
            "learning_rate": current_learning_rate,
        })
        events.emit(
            "epoch_completed",
            epoch=epoch,
            optimizer_steps=optimizer_steps,
            learning_rate=current_learning_rate,
        )

    checkpoint_digest_after = _sha256(checkpoint)
    if checkpoint_digest_after != checkpoint_digest_before:
        raise RuntimeError("diagnostic model probe modified the checkpoint copy")
    return {
        "start_epoch": start_epoch,
        "optimizer_steps": optimizer_steps,
        "processed_samples": processed_samples,
        "completed_epochs": epochs,
        "last_loss": last_loss,
        "learning_rates": learning_rates,
        "checkpoint_sha256_before": checkpoint_digest_before,
        "checkpoint_sha256_after": checkpoint_digest_after,
        "restored_optimizer_state": True,
        "restored_scheduler_state": True,
        "restored_rng_state": True,
    }


def _failure_context(error: BaseException) -> Dict[str, Any]:
    """Extract stable sample identity from direct or worker-wrapped errors."""
    context: Dict[str, Any] = {}
    for key in ("sample_index", "sample_id", "image"):
        value = getattr(error, key, None)
        if value is not None:
            context[key] = value
    if context:
        return context
    match = SAMPLE_CONTEXT_PATTERN.search(str(error))
    if match:
        context = {
            "sample_index": int(match.group("index")),
            "sample_id": match.group("sample_id"),
            "image": match.group("image"),
        }
    return context


def _run_experiment(
    *,
    experiment: Experiment,
    output_root: Path,
    records: Sequence[Dict[str, Any]],
    data_root: Path,
    config: Mapping[str, Any],
    run_identity: Mapping[str, Any],
    checkpoint: Optional[Path],
    device: torch.device,
    precision: str,
    batch_size: int,
    start_epoch: int,
    epochs: int,
    max_batches_per_epoch: Optional[int],
    augmentation_seed: int,
    class_balanced_sampling: bool,
) -> Dict[str, Any]:
    """Run one probe and persist complete success or failure evidence."""
    experiment_root = output_root / "experiments" / experiment.name
    experiment_root.mkdir(parents=True, exist_ok=False)
    events = EventWriter(experiment_root / "events.jsonl")
    result: Dict[str, Any] = {
        **asdict(experiment),
        "status": "running",
    }
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    events.emit("experiment_started", experiment=asdict(experiment))
    try:
        dataset = _make_dataset(
            records=records,
            data_root=data_root,
            config=config,
            augmentation_seed=augmentation_seed,
        )
        if experiment.kind == "image":
            max_samples = (
                max_batches_per_epoch * batch_size
                if max_batches_per_epoch is not None
                else None
            )
            details = _run_image_probe(
                dataset=dataset,
                start_epoch=start_epoch,
                epochs=epochs,
                max_samples_per_epoch=max_samples,
                events=events,
            )
        else:
            loader = _make_loader(
                dataset=dataset,
                batch_size=batch_size,
                num_workers=experiment.num_workers,
                pin_memory=experiment.pin_memory,
                augmentation_seed=augmentation_seed,
                class_balanced_sampling=class_balanced_sampling,
                class_count=len(config.get("class_names", [])),
            )
            if experiment.include_model:
                if checkpoint is None:
                    raise ValueError("model probe requires a checkpoint copy")
                details = _run_model_probe(
                    loader=loader,
                    checkpoint=checkpoint,
                    config=config,
                    run_identity=run_identity,
                    device=device,
                    precision=precision,
                    start_epoch=start_epoch,
                    epochs=epochs,
                    max_batches_per_epoch=max_batches_per_epoch,
                    augmentation_seed=augmentation_seed,
                    events=events,
                )
            else:
                details = _run_loader_probe(
                    loader=loader,
                    device=device,
                    start_epoch=start_epoch,
                    epochs=epochs,
                    max_batches_per_epoch=max_batches_per_epoch,
                    augmentation_seed=augmentation_seed,
                    events=events,
                )
        result.update(details)
        result["status"] = "passed"
        events.emit("experiment_passed", result=result)
    except Exception as error:
        traceback_text = traceback.format_exc()
        (experiment_root / "traceback.txt").write_text(
            traceback_text,
            encoding="utf-8",
        )
        result.update({
            "status": "failed",
            "error_type": type(error).__name__,
            "error": str(error),
            **_failure_context(error),
        })
        failure_stage = getattr(error, "failure_stage", None)
        if failure_stage is not None:
            result["failure_stage"] = failure_stage
        current_batch = getattr(error, "current_batch", None)
        if current_batch is not None:
            result["current_batch"] = current_batch
        events.emit("experiment_failed", result=result)
        LOGGER.error(
            "Diagnostic experiment %s failed:\n%s",
            experiment.name,
            traceback_text,
        )
    if device.type == "cuda":
        result["peak_cuda_memory_bytes"] = torch.cuda.max_memory_allocated(device)
    (experiment_root / "result.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return result


def _write_json(path: Path, payload: Mapping[str, Any]) -> None:
    """Write one human-readable JSON evidence file."""
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )


def main(argv: Optional[Sequence[str]] = None) -> int:
    """Run an isolated diagnostic plan and return zero only when all probes pass."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(levelname)s:%(name)s:%(message)s",
    )
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        plan, runtime = _prepare_plan(args)
    except (OSError, ValueError, RuntimeError, yaml.YAMLError) as error:
        LOGGER.error("Diagnostic preflight failed: %s", error)
        return 2

    plan["argv"] = list(argv) if argv is not None else sys.argv[1:]
    if args.dry_run:
        print(json.dumps(plan, ensure_ascii=False, indent=2))
        return 0
    if not args.diagnostic_only:
        LOGGER.error("Real diagnostics require explicit --diagnostic-only")
        return 2

    output_dir: Path = runtime["output_dir"]
    output_dir.mkdir(parents=True, exist_ok=False)
    _write_json(output_dir / "plan.json", plan)
    environment = _environment_snapshot()
    _write_json(output_dir / "environment.json", environment)
    faulthandler_path = output_dir / "faulthandler.log"
    fault_handle = faulthandler_path.open("w", encoding="utf-8")
    faulthandler.enable(file=fault_handle, all_threads=True)

    try:
        config: Dict[str, Any] = runtime["config"]
        records, teacher_audit = _load_diagnostic_records(
            train_manifest=runtime["train_manifest"],
            teacher_manifest=runtime["teacher_manifest"],
            config=config,
            max_records=args.max_records,
        )
        _write_json(
            output_dir / "data_snapshot.json",
            {
                "records": len(records),
                "teacher_audit": teacher_audit,
                "first_sample_id": records[0].get("sample_id"),
                "last_sample_id": records[-1].get("sample_id"),
            },
        )
        device = torch.device(plan["device"])
        run_identity = plan["run_identity"] or {}
        experiments = []
        for experiment in runtime["experiments"]:
            result = _run_experiment(
                experiment=experiment,
                output_root=output_dir,
                records=records,
                data_root=Path(plan["inputs"]["data_root"]),
                config=config,
                run_identity=run_identity,
                checkpoint=runtime["checkpoint"],
                device=device,
                precision=plan["precision"],
                batch_size=plan["batch_size"],
                start_epoch=plan["start_epoch"],
                epochs=plan["epochs"],
                max_batches_per_epoch=plan["max_batches_per_epoch"],
                augmentation_seed=plan["augmentation_seed"],
                class_balanced_sampling=plan["class_balanced_sampling"],
            )
            experiments.append(result)
            if result["status"] != "passed":
                break
        status = (
            "passed"
            if all(item["status"] == "passed" for item in experiments)
            else "failed"
        )
        summary = {
            "schema_version": "1.0",
            "diagnostic_only": True,
            "status": status,
            "inputs": plan["inputs"],
            "run_identity": plan["run_identity"],
            "environment": {
                "python": environment["python"],
                "packages": environment["packages"],
                "cuda": environment["cuda"],
                "git": environment["git"],
            },
            "experiments": experiments,
        }
    except Exception as error:
        traceback_text = traceback.format_exc()
        (output_dir / "preflight_traceback.txt").write_text(
            traceback_text,
            encoding="utf-8",
        )
        summary = {
            "schema_version": "1.0",
            "diagnostic_only": True,
            "status": "failed",
            "inputs": plan["inputs"],
            "run_identity": plan["run_identity"],
            "experiments": [],
            "error_type": type(error).__name__,
            "error": str(error),
        }
        LOGGER.error("Diagnostic execution failed:\n%s", traceback_text)
    finally:
        faulthandler.disable()
        fault_handle.close()

    _write_json(output_dir / "summary.json", summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0 if summary["status"] == "passed" else 2


if __name__ == "__main__":
    raise SystemExit(main())
