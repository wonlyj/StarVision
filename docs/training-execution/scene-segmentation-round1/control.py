"""Cross-platform controlled runner for scene classification and segmentation."""

from __future__ import annotations

from hashlib import sha256
from pathlib import Path
from typing import Any, Mapping, Sequence
import argparse
import json
import logging
import os
import subprocess
import sys
import time
import tomllib

import torch
import yaml


PACKAGE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = PACKAGE_DIR.parents[2]
MANIFEST_PATH = PACKAGE_DIR / "immutable-manifest.json"
MATRIX_PATH = PACKAGE_DIR / "experiment-matrix.yaml"
POLICY_PATH = PACKAGE_DIR / "policy.yaml"
DATASET_CONTRACT_PATH = PACKAGE_DIR / "dataset-contract.json"
TEXT_SUFFIXES = {".json", ".md", ".py", ".ps1", ".sh", ".toml", ".yaml", ".yml"}
LOGGER = logging.getLogger(__name__)


class ControlError(RuntimeError):
    """A hard controlled-execution failure."""


def _canonical_sha256(path: Path) -> str:
    data = path.read_bytes()
    if path.suffix.lower() in TEXT_SUFFIXES:
        data = data.replace(b"\r\n", b"\n")
    return sha256(data).hexdigest()


def _load_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ControlError(f"Expected an object in {path}")
    return value


def _load_machine(path: str | Path) -> dict[str, Any]:
    source = Path(path).expanduser().resolve()
    value = tomllib.loads(source.read_text(encoding="utf-8"))
    for section in ("paths", "runtime"):
        if not isinstance(value.get(section), dict):
            raise ControlError(f"Machine config is missing [{section}]")
    value["_config_path"] = str(source)
    return value


def _resolve(value: str, *, root: Path) -> Path:
    path = Path(value).expanduser()
    return (root / path).resolve() if not path.is_absolute() else path.resolve()


def _git(*args: str) -> str:
    result = subprocess.run(
        ["git", "-C", str(PROJECT_ROOT), *args],
        check=True, capture_output=True, text=True, encoding="utf-8",
    )
    return result.stdout.strip()


def _verify_package() -> None:
    for line in (PACKAGE_DIR / "SHA256SUMS").read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        expected, relative = line.split(maxsplit=1)
        path = PACKAGE_DIR / relative.strip().lstrip("*")
        if not path.is_file() or _canonical_sha256(path) != expected:
            raise ControlError(f"Controlled-package checksum mismatch: {relative}")


def model_tree_identity(path: Path) -> dict[str, Any]:
    """Return a deterministic identity for local model configuration and weights."""
    files = sorted(
        candidate for candidate in path.rglob("*")
        if candidate.is_file()
        and candidate.suffix.lower() in {".json", ".safetensors", ".bin"}
    )
    if not files:
        raise ControlError(f"Local model has no configuration or weight files: {path}")
    rows = [
        f"{candidate.relative_to(path).as_posix()}\t{_canonical_sha256(candidate)}\n"
        for candidate in files
    ]
    return {
        "files": len(files),
        "canonical_tree_sha256": sha256("".join(rows).encode("utf-8")).hexdigest(),
    }


def _verify_segformer_b0(path: Path, runtime: Mapping[str, Any]) -> dict[str, Any]:
    """Verify that Route B uses a locally pinned MiT-B0 model tree."""
    if str(runtime.get("segformer_model_identity", "")) != "nvidia/mit-b0":
        raise ControlError("runtime.segformer_model_identity must be 'nvidia/mit-b0'")
    config = _load_json(path / "config.json")
    expected = {
        "model_type": "segformer",
        "depths": [2, 2, 2, 2],
        "hidden_sizes": [32, 64, 160, 256],
        "num_encoder_blocks": 4,
    }
    for key, value in expected.items():
        if config.get(key) != value:
            raise ControlError(f"Local Route B model is not MiT-B0: config.{key}")
    identity = model_tree_identity(path)
    expected_tree = str(runtime.get("segformer_model_tree_sha256", "")).lower()
    if len(expected_tree) != 64 or identity["canonical_tree_sha256"] != expected_tree:
        raise ControlError(
            "runtime.segformer_model_tree_sha256 must match the audited local MiT-B0 tree"
        )
    return {**identity, "model_identity": "nvidia/mit-b0"}


def _verify_git_identity(manifest: Mapping[str, Any]) -> None:
    if _git("branch", "--show-current") != "main":
        raise ControlError("Training is allowed only from the main branch")
    minimum = str(manifest["code_identity"]["minimum_ancestor_revision"])
    result = subprocess.run(
        ["git", "-C", str(PROJECT_ROOT), "merge-base", "--is-ancestor", minimum, "HEAD"]
    )
    if result.returncode != 0:
        raise ControlError(f"Current main is not descended from {minimum}")
    dirty = _git("status", "--porcelain", "--untracked-files=no")
    if dirty:
        raise ControlError("Tracked worktree changes are forbidden on a training machine")
    for relative, expected in manifest["code_identity"]["locked_git_objects"].items():
        actual = _git("rev-parse", f"HEAD:{relative}")
        if actual != expected:
            raise ControlError(f"Critical Git object mismatch: {relative}")


def _output_root(machine: Mapping[str, Any]) -> Path:
    root = _resolve(str(machine["paths"]["project_root"]), root=PROJECT_ROOT)
    target = _resolve(str(machine["paths"]["output_root"]), root=root)
    if target == root or target == Path(target.anchor):
        raise ControlError(f"Unsafe output root: {target}")
    return target


def _stage_key(stage: str, task: str | None, candidate: str | None) -> str:
    return "_".join(value for value in (stage, task, candidate) if value)


def _write_stage(
    output_root: Path,
    stage: str,
    *,
    task: str | None,
    candidate: str | None,
    status: str,
    detail: Mapping[str, Any],
) -> Path:
    directory = output_root / "evidence" / _stage_key(stage, task, candidate)
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / "stage_result.json"
    if path.exists() and _load_json(path).get("status") == "complete":
        raise ControlError(f"Completed stage is immutable: {directory.name}")
    if any(directory.iterdir()):
        attempts = directory / "prior_attempts"
        attempts.mkdir(exist_ok=True)
        attempt = attempts / f"attempt_{len(list(attempts.iterdir())) + 1:03d}"
        attempt.mkdir()
        for existing in list(directory.iterdir()):
            if existing.name != "prior_attempts":
                existing.replace(attempt / existing.name)
    path.write_text(json.dumps({
        "stage": stage,
        "task": task,
        "candidate": candidate,
        "status": status,
        "time_unix": time.time(),
        **dict(detail),
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    return directory


def _require_stage(output_root: Path, stage_key: str) -> None:
    marker = output_root / "evidence" / stage_key / "stage_result.json"
    if not marker.is_file() or _load_json(marker).get("status") != "complete":
        raise ControlError(f"Required prior stage is incomplete: {stage_key}")


def _run_logged(command: Sequence[str], evidence: Path) -> None:
    evidence.mkdir(parents=True, exist_ok=True)
    (evidence / "command.json").write_text(
        json.dumps(list(command), ensure_ascii=False, indent=2), encoding="utf-8",
    )
    before = subprocess.run(
        ["nvidia-smi"], capture_output=True, text=True, encoding="utf-8", errors="replace"
    )
    (evidence / "nvidia_smi_before.txt").write_text(
        before.stdout + before.stderr, encoding="utf-8"
    )
    with (evidence / "stdout_stderr.log").open("w", encoding="utf-8") as log:
        result = subprocess.run(
            list(command), cwd=PROJECT_ROOT, stdout=log, stderr=subprocess.STDOUT,
        )
    after = subprocess.run(
        ["nvidia-smi"], capture_output=True, text=True, encoding="utf-8", errors="replace"
    )
    (evidence / "nvidia_smi_after.txt").write_text(
        after.stdout + after.stderr, encoding="utf-8"
    )
    if result.returncode != 0:
        raise ControlError(
            f"Command failed with exit code {result.returncode}; see {evidence / 'stdout_stderr.log'}"
        )


def preflight(machine: Mapping[str, Any]) -> None:
    """Verify immutable code, local resources, GPU capacity, and output identity."""
    manifest = _load_json(MANIFEST_PATH)
    _verify_package()
    _verify_git_identity(manifest)
    configured_root = _resolve(
        str(machine["paths"]["project_root"]), root=PROJECT_ROOT
    )
    if configured_root != PROJECT_ROOT:
        raise ControlError(
            f"machine project_root={configured_root} does not match {PROJECT_ROOT}"
        )
    required_paths = {
        "nwpu_root": _resolve(str(machine["paths"]["nwpu_root"]), root=PROJECT_ROOT),
        "potsdam_root": _resolve(str(machine["paths"]["potsdam_root"]), root=PROJECT_ROOT),
    }
    assigned_route = str(machine["runtime"].get("assigned_route", "")).lower()
    if assigned_route not in {"a", "b"}:
        raise ControlError("runtime.assigned_route must be 'a' or 'b'")
    model_key = "qwen_model" if assigned_route == "a" else "segformer_model"
    required_paths[model_key] = _resolve(
        str(machine["paths"][model_key]), root=PROJECT_ROOT
    )
    missing = [name for name, path in required_paths.items() if not path.is_dir()]
    if missing:
        raise ControlError(f"Missing machine resources: {missing}")
    model_identity = None
    if assigned_route == "b":
        model_identity = _verify_segformer_b0(required_paths[model_key], machine["runtime"])
    if not torch.cuda.is_available():
        raise ControlError("CUDA is required for the controlled 4090 run")
    device = torch.device(str(machine["runtime"].get("device", "cuda:0")))
    properties = torch.cuda.get_device_properties(device)
    memory_mib = int(properties.total_memory // (1024 * 1024))
    required_mib = int(machine["runtime"].get("minimum_gpu_memory_mib", 22000))
    if memory_mib < required_mib:
        raise ControlError(f"GPU memory {memory_mib} MiB is below {required_mib} MiB")
    output_root = _output_root(machine)
    output_root.mkdir(parents=True, exist_ok=True)
    existing = [path for path in output_root.iterdir() if path.name != "control_identity.json"]
    identity = {
        "package_sha256": _canonical_sha256(MANIFEST_PATH),
        "machine_config_sha256": _canonical_sha256(Path(machine["_config_path"])),
        "critical_git_objects": manifest["code_identity"]["locked_git_objects"],
        "model_identity": model_identity,
    }
    identity_path = output_root / "control_identity.json"
    if existing and not identity_path.is_file():
        raise ControlError("OUTPUT_ROOT is not empty and has no controlled identity")
    if identity_path.is_file() and _load_json(identity_path) != identity:
        raise ControlError("OUTPUT_ROOT belongs to a different code/config identity")
    identity_path.write_text(
        json.dumps(identity, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    evidence = _write_stage(
        output_root, "preflight", task=None, candidate=None,
        status="running", detail={},
    )
    environment = {
        "python": sys.version,
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "gpu": properties.name,
        "gpu_memory_mib": memory_mib,
        "platform": sys.platform,
        "strict": bool(machine["runtime"].get("strict", False)),
        "paths": {name: str(path) for name, path in required_paths.items()},
        "model_identity": model_identity,
        "policy_sha256": _canonical_sha256(POLICY_PATH),
        "dataset_contract_sha256": _canonical_sha256(DATASET_CONTRACT_PATH),
    }
    (evidence / "environment.json").write_text(
        json.dumps(environment, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (evidence / "stage_result.json").write_text(json.dumps({
        "stage": "preflight", "status": "complete", "environment": environment,
    }, ensure_ascii=False, indent=2), encoding="utf-8")


def prepare(machine: Mapping[str, Any]) -> None:
    """Audit both datasets and create immutable split manifests without mutation."""
    output_root = _output_root(machine)
    _require_stage(output_root, "preflight")
    contract = _load_json(DATASET_CONTRACT_PATH)
    policy = yaml.safe_load(POLICY_PATH.read_text(encoding="utf-8"))
    if not isinstance(policy, dict) or not policy.get("hard_fail"):
        raise ControlError("Controlled execution policy is invalid")
    evidence = _write_stage(
        output_root, "prepare", task=None, candidate=None,
        status="running", detail={},
    )
    paths = machine["paths"]
    nwpu = _resolve(str(paths["nwpu_root"]), root=PROJECT_ROOT)
    potsdam = _resolve(str(paths["potsdam_root"]), root=PROJECT_ROOT)
    potsdam_contract = contract["semantic_segmentation"]
    observed_potsdam = {
        "train_images": len(list((potsdam / "train" / "images_1024").glob("*.tif"))),
        "train_masks": len(list((potsdam / "train" / "masks_1024").glob("*.png"))),
        "test_images": len(list((potsdam / "test" / "images_1024").glob("*.tif"))),
        "test_masks": len(list((potsdam / "test" / "masks_1024").glob("*.png"))),
        "test_rgb_masks": len(list((potsdam / "test" / "masks_1024_RGB").glob("*.png"))),
    }
    for key, actual in observed_potsdam.items():
        if actual != int(potsdam_contract[key]):
            raise ControlError(f"Potsdam {key} contract mismatch: {actual}")
    scene_out = output_root / "data" / "scene"
    potsdam_out = output_root / "data" / "potsdam"
    _run_logged([
        sys.executable, "-m", "modules.scene_classification.scripts.prepare_data",
        "--data-root", str(nwpu), "--output-dir", str(scene_out),
        "--seed", "3407",
    ], evidence / "scene")
    _run_logged([
        sys.executable, "-m", "modules.semantic_segmentation.scripts.prepare_data",
        "--processed-root", str(potsdam), "--output-root", str(potsdam_out),
        "--pre-repaired", "--repair-tiles", "4_12,6_7",
        "--repair-contract", str(DATASET_CONTRACT_PATH),
        "--val-tiles", "3_12,6_7,7_10,7_9", "--seed", "42",
    ], evidence / "segmentation")
    scene_counts = {
        split: sum(1 for line in (scene_out / f"{split}.jsonl").open(encoding="utf-8") if line.strip())
        for split in ("train", "val", "test")
    }
    expected_scene = contract["scene_classification"]
    if sum(scene_counts.values()) != int(expected_scene["total_images"]):
        raise ControlError(f"NWPU manifest count contract mismatch: {scene_counts}")
    potsdam_identity = _load_json(potsdam_out / "manifests" / "dataset_identity.json")
    expected_repairs = contract["semantic_segmentation"]["repair_contract"]
    if potsdam_identity.get("verified_repair_contract") != expected_repairs:
        raise ControlError("Potsdam repaired-mask identity contract mismatch")
    (evidence / "stage_result.json").write_text(json.dumps({
        "stage": "prepare", "status": "complete",
        "scene_data": str(scene_out), "segmentation_data": str(potsdam_out),
        "scene_counts": scene_counts,
        "verified_repairs": expected_repairs,
        "potsdam_counts": observed_potsdam,
        "policy": policy,
    }, ensure_ascii=False, indent=2), encoding="utf-8")


def cache(machine: Mapping[str, Any], task: str) -> None:
    """Export identity-bound frozen Qwen visual features for one Route A task."""
    output_root = _output_root(machine)
    _require_stage(output_root, "prepare")
    if str(machine["runtime"].get("assigned_route", "")).lower() != "a":
        raise ControlError("The cache stage is available only on the assigned Route A machine")
    evidence = _write_stage(
        output_root, "cache", task=task, candidate="A0",
        status="running", detail={},
    )
    from modules.scene_classification.src.data import load_manifest as load_scene
    from modules.semantic_segmentation.src.data import load_manifest as load_seg
    from shared.qwen_eo_training import build_qwen_vision_encoder, export_qwen_feature_cache

    qwen = _resolve(str(machine["paths"]["qwen_model"]), root=PROJECT_ROOT)
    device = str(machine["runtime"].get("device", "cuda:0"))
    precision = str(machine["runtime"].get("precision", "bf16"))
    encoder = build_qwen_vision_encoder(
        qwen, device=device, precision=precision, output_dim=1024,
    )
    if task == "scene":
        manifest_root = output_root / "data" / "scene"
        records = load_scene(manifest_root / "train.jsonl") + load_scene(manifest_root / "val.jsonl")
        data_root = _resolve(str(machine["paths"]["nwpu_root"]), root=PROJECT_ROOT)
    else:
        manifest_root = output_root / "data" / "potsdam" / "manifests"
        records = load_seg(manifest_root / "train.jsonl") + load_seg(manifest_root / "val.jsonl")
        data_root = _resolve(str(machine["paths"]["potsdam_root"]), root=PROJECT_ROOT)
    identity = export_qwen_feature_cache(
        encoder, records, data_root, output_root / "cache" / task,
        model_identity=str(machine["runtime"].get("qwen_model_identity", "qwen2-vl-2b-local")),
        pool_scene_tokens=task == "scene",
    )
    (evidence / "stage_result.json").write_text(json.dumps({
        "stage": "cache", "task": task, "candidate": "A0",
        "status": "complete", "cache_identity": identity,
    }, ensure_ascii=False, indent=2), encoding="utf-8")


def _make_smoke_manifests(output_root: Path, task: str) -> dict[str, Path]:
    target = output_root / "data" / "smoke" / task
    target.mkdir(parents=True, exist_ok=True)
    if task == "scene":
        source = output_root / "data" / "scene"
        train = [json.loads(line) for line in (source / "train.jsonl").read_text(encoding="utf-8").splitlines()]
        val = [json.loads(line) for line in (source / "val.jsonl").read_text(encoding="utf-8").splitlines()]
        def one_per_class(rows: Sequence[Mapping[str, Any]]) -> list[Mapping[str, Any]]:
            chosen: dict[int, Mapping[str, Any]] = {}
            for row in rows:
                chosen.setdefault(int(row["class_index"]), row)
            return [chosen[index] for index in sorted(chosen)]
        subsets = {"train": one_per_class(train), "val": one_per_class(val)}
        label_map = source / "label_map.json"
    else:
        source = output_root / "data" / "potsdam" / "manifests"
        subsets = {}
        for split in ("train", "val"):
            rows = [json.loads(line) for line in (source / f"{split}.jsonl").read_text(encoding="utf-8").splitlines()]
            subsets[split] = rows[:8]
        label_map = Path()
    outputs: dict[str, Path] = {}
    for split, rows in subsets.items():
        path = target / f"{split}.jsonl"
        path.write_text("".join(json.dumps(row, sort_keys=True) + "\n" for row in rows), encoding="utf-8")
        outputs[split] = path
    if task == "scene":
        outputs["label_map"] = label_map
    return outputs


def _candidate(route: str, candidate: str | None) -> str:
    selected = candidate or ("A0" if route == "a" else "B0")
    allowed = {"a": {"A0"}, "b": {"B0", "B1"}}
    if selected not in allowed[route]:
        raise ControlError(f"Candidate {selected} is invalid for route {route.upper()}")
    return selected


def _prior_training_stage_key(
    stage: str, task: str, candidate: str, screen_seed: int,
) -> str | None:
    """Return the mandatory predecessor for an ordered candidate stage."""
    if stage == "smoke":
        return None
    if stage == "screen":
        return f"smoke_{task}_{candidate}-seed{screen_seed}"
    if stage == "train":
        return f"screen_{task}_{candidate}-seed{screen_seed}"
    raise ControlError(f"Unsupported training stage: {stage}")


def _training_command(
    machine: Mapping[str, Any], *, task: str, route: str, candidate: str,
    output_dir: Path, epochs: int, smoke: bool, seed: int,
    resume: str | None,
) -> list[str]:
    output_root = _output_root(machine)
    paths, runtime = machine["paths"], machine["runtime"]
    precision = str(runtime.get("precision", "bf16"))
    device = str(runtime.get("device", "cuda:0"))
    workers = str(runtime.get("num_workers", 8))
    backend = "qwen_tokens" if route == "a" else "shared_eo"
    manifests = _make_smoke_manifests(output_root, task) if smoke else None
    module = "scene_classification" if task == "scene" else "semantic_segmentation"
    module_config = PROJECT_ROOT / "modules" / module / "configs" / "default.yaml"
    command = [
        sys.executable, str(PROJECT_ROOT / "scripts" / "train_module.py"),
        "--module", module,
        "--config", str(PROJECT_ROOT / "configs" / "scene-segmentation.yaml"),
        "--module-config", str(module_config),
    ]
    if task == "scene":
        manifest_root = output_root / "data" / "scene"
        command += [
            "--data-root", str(_resolve(str(paths["nwpu_root"]), root=PROJECT_ROOT)),
            "--manifest-dir", str(manifest_root),
            "--train-manifest", str(manifests["train"] if manifests else manifest_root / "train.jsonl"),
            "--val-manifest", str(manifests["val"] if manifests else manifest_root / "val.jsonl"),
            "--label-map", str(manifests["label_map"] if manifests else manifest_root / "label_map.json"),
            "--split-seed", "3407", "--batch-size", "8" if smoke else "64",
        ]
    else:
        manifest_root = output_root / "data" / "potsdam" / "manifests"
        command += [
            "--processed-root", str(_resolve(str(paths["potsdam_root"]), root=PROJECT_ROOT)),
            "--prepared-root", str(output_root / "data" / "potsdam"),
            "--train-manifest", str(manifests["train"] if manifests else manifest_root / "train.jsonl"),
            "--val-manifest", str(manifests["val"] if manifests else manifest_root / "val.jsonl"),
            "--batch-size", "1" if smoke else "8",
        ]
    command += [
        "--output-dir", str(output_dir), "--backend", backend,
        "--epochs", str(epochs), "--num-workers", workers,
        "--device", device, "--precision", precision, "--seed", str(seed),
    ]
    if route == "a":
        command += [
            "--qwen-feature-cache", str(output_root / "cache" / task),
            "--qwen-model-path", str(_resolve(str(paths["qwen_model"]), root=PROJECT_ROOT)),
        ]
    else:
        command += [
            "--encoder-architecture", "segformer_b0",
            "--pretrained-encoder-path", str(_resolve(str(paths["segformer_model"]), root=PROJECT_ROOT)),
            "--encoder-train-mode", "frozen" if candidate == "B0" else "last_stage",
        ]
    if resume:
        command += ["--resume-from-checkpoint", str(Path(resume).expanduser().resolve())]
    return command


def train_stage(
    machine: Mapping[str, Any], *, stage: str, task: str, route: str,
    candidate: str | None, seed: int, resume: str | None,
) -> None:
    """Run a smoke, screen, or formal training stage with ordered gates."""
    output_root = _output_root(machine)
    _require_stage(output_root, "prepare")
    if str(machine["runtime"].get("assigned_route", "")).lower() != route:
        raise ControlError("Requested route does not match runtime.assigned_route")
    selected = _candidate(route, candidate)
    matrix = yaml.safe_load(MATRIX_PATH.read_text(encoding="utf-8"))
    screen_seed = int(matrix["seeds"]["screen"])
    if stage in {"smoke", "screen"} and seed != screen_seed:
        raise ControlError(f"{stage} must use the fixed screening seed {screen_seed}")
    if stage == "train" and seed not in {int(value) for value in matrix["seeds"]["formal"]}:
        raise ControlError(f"train seed {seed} is outside the controlled formal seed set")
    if route == "a":
        _require_stage(output_root, f"cache_{task}_A0")
    prior = _prior_training_stage_key(stage, task, selected, screen_seed)
    if prior:
        _require_stage(output_root, prior)
    epochs = 1 if stage in {"smoke", "screen"} else int(matrix["full_epochs"][task])
    run_dir = output_root / "runs" / stage / f"{task}-{selected}-seed{seed}"
    evidence_key = f"{selected}-seed{seed}"
    existing_marker = (
        output_root / "evidence" / _stage_key(stage, task, evidence_key)
        / "stage_result.json"
    )
    if existing_marker.is_file() and _load_json(existing_marker).get("status") != "complete" and not resume:
        raise ControlError(
            "A prior attempt exists; human-reviewed recovery requires --resume-from-checkpoint"
        )
    if resume:
        resume_path = Path(resume).expanduser().resolve()
        if not resume_path.is_file() or run_dir not in resume_path.parents:
            raise ControlError("Resume checkpoint must be a file inside this exact run directory")
    evidence = _write_stage(
        output_root, stage, task=task, candidate=evidence_key,
        status="running", detail={"run_dir": str(run_dir)},
    )
    command = _training_command(
        machine, task=task, route=route, candidate=selected,
        output_dir=run_dir, epochs=epochs, smoke=stage == "smoke",
        seed=seed, resume=resume,
    )
    _run_logged(command, evidence)
    summary = run_dir / "training_summary.json"
    if not summary.is_file():
        raise ControlError(f"Training summary is missing: {summary}")
    (evidence / "stage_result.json").write_text(json.dumps({
        "stage": stage, "task": task, "candidate": selected,
        "status": "complete", "run_dir": str(run_dir),
        "summary_sha256": _canonical_sha256(summary),
    }, ensure_ascii=False, indent=2), encoding="utf-8")


def evaluate(machine: Mapping[str, Any], task: str, route: str, run_dir: str) -> None:
    """Evaluate one completed formal run through the repository entry point."""
    output_root = _output_root(machine)
    if str(machine["runtime"].get("assigned_route", "")).lower() != route:
        raise ControlError("Requested route does not match runtime.assigned_route")
    run = Path(run_dir).expanduser().resolve()
    if run.parent != output_root / "runs" / "train":
        raise ControlError("Evaluation run directory must be a formal run inside OUTPUT_ROOT/runs/train")
    prefix = f"{task}-"
    if not run.name.startswith(prefix) or "-seed" not in run.name:
        raise ControlError("Formal run directory name does not encode task/candidate/seed")
    candidate_seed = run.name[len(prefix):]
    candidate = candidate_seed.split("-seed", 1)[0]
    if candidate not in ({"A0"} if route == "a" else {"B0", "B1"}):
        raise ControlError("Formal run candidate does not match the requested route")
    _require_stage(output_root, f"train_{task}_{candidate_seed}")
    evidence = _write_stage(
        output_root, "evaluate", task=task, candidate=f"{route.upper()}-{run.name}",
        status="running", detail={"run_dir": str(run)},
    )
    backend = "qwen_tokens" if route == "a" else "shared_eo"
    paths = machine["paths"]
    common = [
        "--backend", backend, "--device", str(machine["runtime"].get("device", "cuda:0")),
        "--precision", str(machine["runtime"].get("precision", "bf16")),
    ]
    if task == "scene":
        command = [sys.executable, str(PROJECT_ROOT / "scripts" / "evaluate.py"),
            "--module", "scene_classification", "--dataset", "NWPU-RESISC45",
            "--config", str(PROJECT_ROOT / "configs" / "scene-segmentation.yaml"),
            "--module-config", str(PROJECT_ROOT / "modules" / "scene_classification" / "configs" / "default.yaml"),
            "--data-root", str(_resolve(str(paths["nwpu_root"]), root=PROJECT_ROOT)),
            "--manifest", str(output_root / "data" / "scene" / "val.jsonl"),
            "--checkpoint", str(run / ("qwen_scene_head.pth" if route == "a" else "scene_classifier.pth")),
            *common]
    else:
        command = [sys.executable, str(PROJECT_ROOT / "scripts" / "evaluate.py"),
            "--module", "semantic_segmentation", "--dataset", "ISPRS-Potsdam",
            "--config", str(PROJECT_ROOT / "configs" / "scene-segmentation.yaml"),
            "--module-config", str(PROJECT_ROOT / "modules" / "semantic_segmentation" / "configs" / "default.yaml"),
            "--processed-root", str(_resolve(str(paths["potsdam_root"]), root=PROJECT_ROOT)),
            "--prepared-root", str(output_root / "data" / "potsdam"),
            "--manifest", str(output_root / "data" / "potsdam" / "manifests" / "val.jsonl"),
            "--checkpoint", str(run / ("qwen_segmenter_head.pth" if route == "a" else "segmenter_head.pth")),
            *common]
    if route == "a":
        command += ["--qwen-feature-cache", str(output_root / "cache" / task)]
    else:
        command += ["--encoder-checkpoint", str(run / "eo_encoder.pth")]
    _run_logged(command, evidence)
    (evidence / "stage_result.json").write_text(json.dumps({
        "stage": "evaluate", "task": task, "route": route,
        "status": "complete", "run_dir": str(run),
    }, ensure_ascii=False, indent=2), encoding="utf-8")


def _tensor_signature(payload: Any) -> dict[str, Any]:
    """Describe tensor names, shapes, dtypes, sizes, and finiteness recursively."""
    tensors: list[dict[str, Any]] = []

    def collect(value: Any, name: str) -> None:
        if isinstance(value, torch.Tensor):
            finite = not value.is_floating_point() or bool(torch.isfinite(value).all())
            tensors.append({
                "name": name or "<root>",
                "shape": list(value.shape),
                "dtype": str(value.dtype),
                "numel": value.numel(),
                "finite": finite,
            })
        elif isinstance(value, Mapping):
            for key in sorted(value, key=str):
                collect(value[key], f"{name}.{key}" if name else str(key))
        elif isinstance(value, (list, tuple)):
            for index, child in enumerate(value):
                collect(child, f"{name}[{index}]")

    collect(payload, "")
    return {
        "tensor_count": len(tensors),
        "numel": sum(tensor["numel"] for tensor in tensors),
        "tensors": tensors,
    }


def finalize(
    machine: Mapping[str, Any], task: str, run_dir: str,
    reference_inventory: str | None = None,
) -> None:
    """Inventory artifacts after evaluation and optionally compare cross-OS structure."""
    output_root = _output_root(machine)
    run = Path(run_dir).expanduser().resolve()
    if run.parent != output_root / "runs" / "train":
        raise ControlError("Finalize run directory must be a formal run inside OUTPUT_ROOT/runs/train")
    prefix = f"{task}-"
    if not run.name.startswith(prefix) or "-seed" not in run.name:
        raise ControlError("Formal run directory name does not encode task/candidate/seed")
    candidate = run.name[len(prefix):].split("-seed", 1)[0]
    route = candidate[0]
    if route not in {"A", "B"}:
        raise ControlError("Cannot infer Route A/B from formal run candidate")
    _require_stage(output_root, f"evaluate_{task}_{route}-{run.name}")
    evidence = _write_stage(
        output_root, "finalize", task=task, candidate=run.name,
        status="running", detail={"run_dir": str(run)},
    )
    artifacts = []
    for path in sorted(run.iterdir()):
        if not path.is_file() or path.suffix not in {".pth", ".json"}:
            continue
        entry: dict[str, Any] = {
            "name": path.name, "bytes": path.stat().st_size,
            "sha256": _canonical_sha256(path),
        }
        if path.suffix == ".pth":
            payload = torch.load(path, map_location="cpu", weights_only=False)
            signature = _tensor_signature(payload)
            if not all(tensor["finite"] for tensor in signature["tensors"]):
                raise ControlError(f"Non-finite tensor in {path}")
            entry["tensor_signature"] = signature
        artifacts.append(entry)
    if not artifacts:
        raise ControlError(f"No finalizable artifacts found in {run}")
    if reference_inventory:
        reference_path = Path(reference_inventory).expanduser().resolve()
        reference = json.loads(reference_path.read_text(encoding="utf-8"))
        current_signatures = {
            item["name"]: item.get("tensor_signature") for item in artifacts
            if item.get("tensor_signature") is not None
        }
        reference_signatures = {
            item["name"]: item.get("tensor_signature") for item in reference
            if item.get("tensor_signature") is not None
        }
        if current_signatures != reference_signatures:
            raise ControlError("Cross-OS checkpoint tensor structure mismatch")
    (evidence / "artifact_inventory.json").write_text(
        json.dumps(artifacts, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (evidence / "stage_result.json").write_text(json.dumps({
        "stage": "finalize", "task": task, "status": "complete",
        "run_dir": str(run), "artifacts": len(artifacts),
        "note": "Raw SHA256 is for transfer integrity; tensor signature is the cross-OS structural check.",
    }, ensure_ascii=False, indent=2), encoding="utf-8")


def build_parser() -> argparse.ArgumentParser:
    """Build the controlled execution command-line parser."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=[
        "preflight", "prepare", "cache", "smoke", "screen", "train",
        "evaluate", "finalize",
    ])
    parser.add_argument("--machine-config", required=True)
    parser.add_argument("--task", choices=["scene", "segmentation"])
    parser.add_argument("--route", choices=["a", "b"])
    parser.add_argument("--candidate")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--resume-from-checkpoint")
    parser.add_argument("--run-dir")
    parser.add_argument("--reference-inventory")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Dispatch one controlled stage and return a stable process status."""
    args = build_parser().parse_args(argv)
    try:
        machine = _load_machine(args.machine_config)
        if args.stage == "preflight":
            preflight(machine)
        elif args.stage == "prepare":
            prepare(machine)
        elif args.stage == "cache":
            if not args.task:
                raise ControlError("cache requires --task")
            cache(machine, args.task)
        elif args.stage in {"smoke", "screen", "train"}:
            if not args.task or not args.route:
                raise ControlError(f"{args.stage} requires --task and --route")
            train_stage(
                machine, stage=args.stage, task=args.task, route=args.route,
                candidate=args.candidate, seed=args.seed,
                resume=args.resume_from_checkpoint,
            )
        elif args.stage == "evaluate":
            if not args.task or not args.route or not args.run_dir:
                raise ControlError("evaluate requires --task, --route, and --run-dir")
            evaluate(machine, args.task, args.route, args.run_dir)
        else:
            if not args.task or not args.run_dir:
                raise ControlError("finalize requires --task and --run-dir")
            finalize(machine, args.task, args.run_dir, args.reference_inventory)
        return 0
    except (ControlError, OSError, ValueError, RuntimeError, subprocess.SubprocessError) as error:
        LOGGER.error("[scene-segmentation control] %s", error)
        return 2


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    raise SystemExit(main())
