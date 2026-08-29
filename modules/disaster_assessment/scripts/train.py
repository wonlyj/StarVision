"""Train cached-token disaster heads or the evidence-grounded Qwen LoRA."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Optional, Sequence
import argparse
import hashlib
import json
import re
import sys


PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


def build_parser() -> argparse.ArgumentParser:
    """Return the two-stage disaster training parser."""
    parser = argparse.ArgumentParser(
        description="Train disaster evidence heads or report LoRA"
    )
    parser.add_argument("--stage", choices=["heads", "lora"], default="heads")
    parser.add_argument("--ebd-only", action="store_true")
    parser.add_argument("--manifest")
    parser.add_argument("--caption-quality-report")
    parser.add_argument("--validation-manifest")
    parser.add_argument("--data-root")
    parser.add_argument("--cache-dir")
    parser.add_argument("--validation-cache-dir")
    parser.add_argument("--base-model")
    parser.add_argument("--output")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--gradient-accumulation", type=int, default=4)
    parser.add_argument("--learning-rate", type=float, default=2e-4)
    parser.add_argument("--lora-r", type=int, default=32)
    parser.add_argument("--lora-alpha", type=int, default=64)
    parser.add_argument("--use-4bit", action="store_true")
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--resume-from-checkpoint")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument(
        "--precision",
        choices=["fp32", "fp16", "bf16"],
        default="bf16",
    )
    parser.add_argument("--feature-dim", type=int, default=1024)
    parser.add_argument("--hidden-dim", type=int, default=256)
    parser.add_argument("--num-heads", type=int, default=4)
    parser.add_argument("--num-queries", type=int, default=4)
    parser.add_argument("--max-report-tokens", type=int, default=256)
    parser.add_argument("--dry-run", action="store_true")
    return parser


def _resolved_optional(value: Optional[str]) -> Optional[str]:
    """Render a CLI path deterministically without requiring it to exist."""
    return str(Path(value).expanduser().resolve()) if value else None


def _dry_run_payload(args: argparse.Namespace) -> dict[str, Any]:
    """Return a dependency-free execution contract."""
    return {
        "module": "disaster_assessment",
        "action": "train",
        "stage": args.stage,
        "ebd_only": bool(args.ebd_only),
        "manifest": _resolved_optional(args.manifest),
        "caption_quality_report": _resolved_optional(args.caption_quality_report),
        "validation_manifest": _resolved_optional(args.validation_manifest),
        "data_root": _resolved_optional(args.data_root),
        "cache_dir": _resolved_optional(args.cache_dir),
        "validation_cache_dir": _resolved_optional(args.validation_cache_dir),
        "base_model": args.base_model,
        "output": _resolved_optional(args.output),
        "epochs": int(args.epochs),
        "batch_size": int(args.batch_size),
        "gradient_accumulation": int(args.gradient_accumulation),
        "learning_rate": float(args.learning_rate),
        "lora_r": int(args.lora_r),
        "lora_alpha": int(args.lora_alpha),
        "use_4bit": bool(args.use_4bit),
        "seed": int(args.seed),
        "feature_dim": int(args.feature_dim),
        "hidden_dim": int(args.hidden_dim),
        "num_heads": int(args.num_heads),
        "num_queries": int(args.num_queries),
        "selection_metric": "validation_macro_score",
        "required_supervision": (
            (["hazard_labels", "damage_mask"] if args.ebd_only else ["hazard_labels", "affected_mask", "damage_mask"])
            if args.stage == "heads" else ["two_images", "structured_evidence", "caption"]
        ),
        "expected_outputs": (
            (
                ["disaster_heads.pth", "training_summary.json", "dev-metrics.json"]
                if args.validation_manifest
                else ["disaster_heads.pth", "training_summary.json"]
            )
            if args.stage == "heads"
            else [
                "adapter_config.json",
                "adapter_model.safetensors",
                "training_summary.json",
            ]
        ),
        "caption_language": "en" if args.stage == "lora" else None,
        "dry_run": True,
    }


def _require_real_arguments(args: argparse.Namespace) -> None:
    """Reject a non-dry training request with missing identities or paths."""
    missing = [
        name
        for name in ("manifest", "cache_dir", "base_model", "output")
        if not getattr(args, name)
    ]
    if missing:
        raise ValueError(
            "non-dry disaster training requires: " + ", ".join(missing)
        )
    for name in (
        "epochs",
        "batch_size",
        "gradient_accumulation",
        "feature_dim",
        "hidden_dim",
        "num_heads",
        "num_queries",
    ):
        if int(getattr(args, name)) <= 0:
            raise ValueError(f"{name} must be positive")
    if float(args.learning_rate) <= 0:
        raise ValueError("learning_rate must be positive")
    if args.stage == "lora" and not args.caption_quality_report:
        raise ValueError("--caption-quality-report is required for LoRA training")


def _require_lora_caption_quality(args: argparse.Namespace) -> None:
    """Fail before model imports when LoRA supervision was not quality-approved."""
    from modules.disaster_assessment.scripts.caption_quality import require_caption_quality

    manifest = Path(args.manifest).expanduser().resolve()
    report_path = Path(args.caption_quality_report).expanduser().resolve()
    if not manifest.is_file():
        raise FileNotFoundError(f"LoRA manifest not found: {manifest}")
    try:
        report = json.loads(report_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise ValueError("caption quality report is not valid JSON") from error
    if not isinstance(report, dict):
        raise ValueError("caption quality report must be a JSON object")
    require_caption_quality(report, manifest_sha256=_sha256(manifest))


def _sha256(path: Path) -> str:
    """Return one source-image content identity."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _cache_path(cache_dir: Path, sample_id: str) -> Path:
    """Return a portable collision-safe tensor cache filename."""
    stem = re.sub(r"[^A-Za-z0-9._-]+", "-", sample_id).strip("-")[:48]
    digest = hashlib.sha256(sample_id.encode("utf-8")).hexdigest()[:16]
    return cache_dir / f"{stem or 'sample'}-{digest}.pt"


def _build_head_caches(
    args: argparse.Namespace,
    *,
    manifest_path: Path | None = None,
    cache_path: Path | None = None,
) -> None:
    """Extract frozen shared-Qwen tokens when no validated cache exists."""
    import numpy as np
    import torch
    from PIL import Image

    from modules.disaster_assessment.src.data import (
        DAMAGE_LABELS,
        HAZARD_LABELS,
        load_disaster_manifest,
    )
    from shared.vision_encoder import SharedVisionEncoder

    if not args.data_root:
        raise ValueError(
            "--data-root is required when building missing head token caches"
        )
    manifest = (manifest_path or Path(args.manifest)).expanduser().resolve()
    data_root = Path(args.data_root).expanduser().resolve()
    records = load_disaster_manifest(manifest, root=data_root)
    cache_dir = (cache_path or Path(args.cache_dir)).expanduser().resolve()
    cache_dir.mkdir(parents=True, exist_ok=True)
    encoder = SharedVisionEncoder(
        {
            "type": "shared_mllm",
            "feature_dim": int(args.feature_dim),
            "projection": "adaptive_avg_pool",
            "shared_mllm": {
                "model_path": str(args.base_model),
                "device": str(args.device),
                "precision": str(args.precision),
                "fallback_precisions": ["fp16", "fp32"],
                "local_files_only": True,
                "max_loaded_adapters": 1,
            },
        }
    )
    for record in records:
        target = _cache_path(cache_dir, record.sample_id)
        if target.is_file():
            continue
        encoded = encoder.encode_pair(str(record.image_t1), str(record.image_t2))
        features_t1 = encoded["features_t1"].detach().cpu()
        features_t2 = encoded["features_t2"].detach().cpu()
        width, height = encoded["original_size_t1"]
        hazards = torch.tensor(
            [float(label in record.hazard_labels) for label in HAZARD_LABELS],
            dtype=torch.float32,
        )

        def load_mask(path: Optional[Path]) -> torch.Tensor:
            if path is None:
                return torch.zeros(height, width, dtype=torch.long)
            with Image.open(path) as image:
                values = np.asarray(image).copy()
            if values.ndim == 3:
                values = values[..., 0]
            if values.shape != (height, width):
                raise ValueError(
                    f"mask dimensions do not match images for {record.sample_id}"
                )
            return torch.from_numpy(values.astype(np.int64, copy=False))

        affected = load_mask(record.affected_mask)
        damage = load_mask(record.damage_mask)
        if torch.any((affected < 0) | (affected > 1)):
            raise ValueError("affected mask contains indices outside 0..1")
        if torch.any((damage < 0) | (damage >= len(DAMAGE_LABELS))):
            raise ValueError("damage mask contains indices outside label map")
        temporary = target.with_suffix(".tmp")
        torch.save(
            {
                "sample_id": record.sample_id,
                "features_t1": features_t1,
                "features_t2": features_t2,
                "grid_size": tuple(encoded["grid_size"]),
                "hazards": hazards,
                "affected": affected,
                "damage": damage,
                "hazard_valid": True,
                "affected_valid": record.has_affected_supervision,
                "damage_valid": record.has_damage_supervision,
                "base_model_id": str(args.base_model),
                "processor_id": str(args.base_model),
                "source_image_hashes": [
                    _sha256(record.image_t1),
                    _sha256(record.image_t2),
                ],
                "feature_dim": int(features_t1.shape[-1]),
            },
            temporary,
        )
        temporary.replace(target)


def _evaluate_ebd_heads(
    adapter: Any,
    heads: Any,
    loader: Any,
    *,
    device: Any,
) -> dict[str, float]:
    """Evaluate one EBD-only heads candidate on its separate dev cache."""
    import torch

    from modules.disaster_assessment.src.data import DAMAGE_LABELS, HAZARD_LABELS
    from modules.disaster_assessment.src.training import ebd_only_selection_metrics

    adapter.eval()
    heads.eval()
    hazard_references: dict[str, list[int]] = {}
    hazard_probabilities: dict[str, list[float]] = {}
    damage_references: dict[str, Any] = {}
    damage_predictions: dict[str, Any] = {}
    with torch.inference_mode():
        for batch in loader:
            features_t1 = batch["features_t1"].to(device)
            features_t2 = batch["features_t2"].to(device)
            targets = batch["targets"]
            adapted = adapter(features_t1, features_t2)
            outputs = heads(
                spatial_tokens=adapted["spatial_tokens"],
                global_tokens=adapted["global_tokens"],
                grid_size=batch["grid_size"],
                output_size=tuple(targets.damage.shape[-2:]),
            )
            if "affected_logits" in outputs:
                raise ValueError("EBD-only validation produced affected logits")
            probabilities = torch.sigmoid(outputs["hazard_logits"]).cpu()
            predicted_damage = outputs["damage_logits"].argmax(dim=1).cpu()
            for index, sample_id in enumerate(batch["sample_ids"]):
                hazard_references[str(sample_id)] = [
                    int(value)
                    for value in targets.hazards[index].detach().cpu().tolist()
                ]
                hazard_probabilities[str(sample_id)] = [
                    float(value) for value in probabilities[index].tolist()
                ]
                damage_references[str(sample_id)] = (
                    targets.damage[index].detach().cpu().numpy()
                )
                damage_predictions[str(sample_id)] = predicted_damage[index].numpy()
    return ebd_only_selection_metrics(
        hazard_references=hazard_references,
        hazard_probabilities=hazard_probabilities,
        damage_references=damage_references,
        damage_predictions=damage_predictions,
        hazard_labels=HAZARD_LABELS,
        damage_labels=DAMAGE_LABELS,
    )


def _run_heads(args: argparse.Namespace) -> dict[str, Any]:
    """Train the temporal adapter and evidence heads from frozen tokens."""
    import torch
    from torch.utils.data import DataLoader

    from modules.disaster_assessment.src.data import (
        DAMAGE_LABEL_MAP_ID,
        DAMAGE_LABELS,
        HAZARD_LABELS,
        HAZARD_TAXONOMY_ID,
    )
    from modules.disaster_assessment.src.model import (
        DisasterEvidenceHeads,
        TemporalDisasterAdapter,
        load_disaster_checkpoint,
        save_disaster_checkpoint,
    )
    from modules.disaster_assessment.src.training import (
        CachedPairDataset,
        LossWeights,
        collate_cached_pairs,
        enforce_incremental_parameter_budget,
        train_heads_epoch,
    )

    torch.manual_seed(int(args.seed))
    cache_dir = Path(args.cache_dir).expanduser().resolve()
    if not cache_dir.is_dir() or not any(cache_dir.glob("*.pt")):
        _build_head_caches(args)
    dataset = CachedPairDataset(
        cache_dir,
        expected_base_model_id=str(args.base_model),
        expected_processor_id=str(args.base_model),
        expected_feature_dim=int(args.feature_dim),
    )
    loader = DataLoader(
        dataset,
        batch_size=int(args.batch_size),
        shuffle=True,
        collate_fn=collate_cached_pairs,
    )
    validation_loader = None
    if args.validation_manifest or args.validation_cache_dir:
        if not args.validation_manifest or not args.validation_cache_dir:
            raise ValueError(
                "heads validation requires --validation-manifest and "
                "--validation-cache-dir together"
            )
        if not args.ebd_only:
            raise ValueError("candidate dev selection is defined only for --ebd-only")
        validation_manifest = Path(args.validation_manifest).expanduser().resolve()
        validation_cache_dir = Path(args.validation_cache_dir).expanduser().resolve()
        if not validation_cache_dir.is_dir() or not any(
            validation_cache_dir.glob("*.pt")
        ):
            _build_head_caches(
                args,
                manifest_path=validation_manifest,
                cache_path=validation_cache_dir,
            )
        validation_dataset = CachedPairDataset(
            validation_cache_dir,
            expected_base_model_id=str(args.base_model),
            expected_processor_id=str(args.base_model),
            expected_feature_dim=int(args.feature_dim),
        )
        validation_loader = DataLoader(
            validation_dataset,
            batch_size=int(args.batch_size),
            shuffle=False,
            collate_fn=collate_cached_pairs,
        )
    if args.resume_from_checkpoint:
        adapter, heads, metadata = load_disaster_checkpoint(
            args.resume_from_checkpoint
        )
        if int(metadata["feature_dim"]) != int(args.feature_dim):
            raise ValueError("resume checkpoint feature dimension is incompatible")
        if bool(metadata.get("affected_enabled", True)) == bool(args.ebd_only):
            raise ValueError("resume checkpoint affected capability is incompatible")
    else:
        adapter = TemporalDisasterAdapter(
            int(args.feature_dim),
            hidden_dim=int(args.hidden_dim),
            num_heads=int(args.num_heads),
            num_queries=int(args.num_queries),
        )
        heads = DisasterEvidenceHeads(
            int(args.hidden_dim),
            num_hazards=len(HAZARD_LABELS),
            num_damage_classes=len(DAMAGE_LABELS),
            affected_enabled=not args.ebd_only,
        )
    bundle = torch.nn.ModuleDict({"adapter": adapter, "heads": heads})
    budget = enforce_incremental_parameter_budget(bundle)
    if str(args.device).startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA head training requested but CUDA is unavailable")
    device = torch.device(args.device)
    bundle.to(device)
    optimizer = torch.optim.AdamW(
        bundle.parameters(),
        lr=float(args.learning_rate),
    )
    history = []
    best_validation: dict[str, float] | None = None
    best_validation_epoch: int | None = None
    best_state: dict[str, dict[str, Any]] | None = None
    for epoch in range(int(args.epochs)):
        metrics = train_heads_epoch(
            adapter,
            heads,
            loader,
            optimizer,
            device=device,
            weights=LossWeights(affected=0.0 if args.ebd_only else 1.0),
        )
        epoch_metrics: dict[str, Any] = {"epoch": epoch + 1, **metrics}
        if validation_loader is not None:
            validation = _evaluate_ebd_heads(
                adapter,
                heads,
                validation_loader,
                device=device,
            )
            epoch_metrics["validation"] = validation
            if (
                best_validation is None
                or validation["validation_macro_score"]
                > best_validation["validation_macro_score"]
            ):
                best_validation = validation
                best_validation_epoch = epoch + 1
                best_state = {
                    "adapter": {
                        name: value.detach().cpu().clone()
                        for name, value in adapter.state_dict().items()
                    },
                    "heads": {
                        name: value.detach().cpu().clone()
                        for name, value in heads.state_dict().items()
                    },
                }
        history.append(epoch_metrics)
    if best_state is not None:
        adapter.load_state_dict(best_state["adapter"])
        heads.load_state_dict(best_state["heads"])
    output = Path(args.output).expanduser().resolve()
    checkpoint = output if output.suffix else output / "disaster_heads.pth"
    save_disaster_checkpoint(
        checkpoint,
        adapter.cpu(),
        heads.cpu(),
        hazard_labels=HAZARD_LABELS,
        damage_labels=DAMAGE_LABELS,
        taxonomy_id=HAZARD_TAXONOMY_ID,
        label_map_id=DAMAGE_LABEL_MAP_ID,
    )
    summary = {
        "module": "disaster_assessment",
        "stage": "heads",
        "checkpoint": str(checkpoint),
        "samples": len(dataset),
        "epochs": int(args.epochs),
        "history": history,
        "best_validation": best_validation,
        "best_validation_epoch": best_validation_epoch,
        "parameter_budget": budget,
    }
    summary_path = checkpoint.parent / "training_summary.json"
    summary_path.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    if best_validation is not None:
        (checkpoint.parent / "dev-metrics.json").write_text(
            json.dumps(
                {
                    "module": "disaster_assessment",
                    "stage": "heads-dev-selection",
                    "best_epoch": best_validation_epoch,
                    "metrics": best_validation,
                    "affected_area": "unavailable",
                },
                ensure_ascii=False,
                indent=2,
            ) + "\n",
            encoding="utf-8",
        )
    return summary


def _resolve_model_class() -> Any:
    """Return a compatible Qwen vision-language generation model class."""
    try:
        from transformers import Qwen2VLForConditionalGeneration

        return Qwen2VLForConditionalGeneration
    except ImportError:
        from transformers import AutoModelForImageTextToText

        return AutoModelForImageTextToText


def _run_lora(args: argparse.Namespace) -> dict[str, Any]:
    """Run real attention-side QLoRA with two images and evidence JSON."""
    try:
        import numpy as np
        import torch
        from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
        from PIL import Image
        from torch.utils.data import Dataset
        from transformers import (
            AutoProcessor,
            BitsAndBytesConfig,
            Trainer,
            TrainingArguments,
            set_seed,
        )
    except ImportError as error:
        raise RuntimeError(
            "LoRA training requires torch, transformers, peft, bitsandbytes, "
            "Pillow, and NumPy"
        ) from error

    from modules.disaster_assessment.src.data import (
        DAMAGE_LABELS,
        load_disaster_manifest,
    )
    from modules.disaster_assessment.src.utils import (
        build_evidence_prompt,
        class_statistics,
    )

    if not args.data_root:
        raise ValueError("--data-root is required for LoRA training")
    records = load_disaster_manifest(
        args.manifest,
        root=args.data_root,
    )
    records = [record for record in records if record.captions]
    if not records:
        raise ValueError("LoRA training manifest contains no captions")
    set_seed(int(args.seed))
    processor = AutoProcessor.from_pretrained(
        args.base_model,
        trust_remote_code=True,
        local_files_only=True,
    )
    compute_dtype = {
        "fp32": torch.float32,
        "fp16": torch.float16,
        "bf16": torch.bfloat16,
    }[args.precision]
    quantization = BitsAndBytesConfig(
        load_in_4bit=bool(args.use_4bit),
        load_in_8bit=not bool(args.use_4bit),
        bnb_4bit_compute_dtype=compute_dtype,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
    )
    model = _resolve_model_class().from_pretrained(
        args.base_model,
        quantization_config=quantization,
        device_map="auto",
        trust_remote_code=True,
        local_files_only=True,
    )
    model = prepare_model_for_kbit_training(model)
    model = get_peft_model(
        model,
        LoraConfig(
            r=int(args.lora_r),
            lora_alpha=int(args.lora_alpha),
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
            lora_dropout=0.05,
            bias="none",
            task_type="CAUSAL_LM",
        ),
    )

    def mask_evidence(record: Any) -> tuple[float | None, list[dict[str, Any]]]:
        with Image.open(record.image_t2) as source:
            width, height = source.size
        if record.affected_mask is None:
            affected_ratio = None
        else:
            with Image.open(record.affected_mask) as source:
                affected = np.asarray(source)
            affected_ratio = float(np.count_nonzero(affected == 1) / affected.size)
        if record.damage_mask is None:
            damage = np.zeros((height, width), dtype=np.uint8)
        else:
            with Image.open(record.damage_mask) as source:
                damage = np.asarray(source)
            if damage.ndim == 3:
                damage = damage[..., 0]
        return affected_ratio, class_statistics(damage, DAMAGE_LABELS)

    examples = []
    for record in records:
        if not record.captions:
            continue
        affected_ratio, damage_classes = mask_evidence(record)
        examples.append(
            {
                "images": [str(record.image_t1), str(record.image_t2)],
                "prompt": build_evidence_prompt(
                    primary_hazard=record.hazard_labels[0],
                    hazard_confidence=1.0,
                    affected_ratio=affected_ratio,
                    damage_classes=damage_classes,
                    quality_warnings=["coarse_spatial_evidence"],
                    detailed=True,
                    language="en",
                ),
                "caption": record.captions[0],
            }
        )
    if not examples:
        raise ValueError("LoRA stage requires at least one safe report target")

    class EvidenceDataset(Dataset):
        def __len__(self) -> int:
            return len(examples)

        def __getitem__(self, index: int) -> dict[str, Any]:
            return examples[index]

    class EvidenceCollator:
        def __call__(self, features: list[dict[str, Any]]) -> dict[str, Any]:
            image_batches = []
            full_texts = []
            prompt_texts = []
            for feature in features:
                images = []
                for path in feature["images"]:
                    with Image.open(path) as source:
                        images.append(source.convert("RGB").copy())
                image_batches.append(images)
                content = [
                    {"type": "image", "image": images[0]},
                    {"type": "image", "image": images[1]},
                    {"type": "text", "text": feature["prompt"]},
                ]
                prompt_messages = [{"role": "user", "content": content}]
                full_messages = [
                    *prompt_messages,
                    {"role": "assistant", "content": feature["caption"]},
                ]
                prompt_texts.append(
                    processor.apply_chat_template(
                        prompt_messages,
                        tokenize=False,
                        add_generation_prompt=True,
                    )
                )
                full_texts.append(
                    processor.apply_chat_template(
                        full_messages,
                        tokenize=False,
                        add_generation_prompt=False,
                    )
                )
            encoded = processor(
                text=full_texts,
                images=image_batches,
                return_tensors="pt",
                padding=True,
            )
            prompt_encoded = processor(
                text=prompt_texts,
                images=image_batches,
                return_tensors="pt",
                padding=True,
            )
            labels = encoded["input_ids"].clone()
            prompt_lengths = prompt_encoded["attention_mask"].sum(dim=1)
            for row, length in enumerate(prompt_lengths.tolist()):
                labels[row, : int(length)] = -100
            labels[encoded["attention_mask"] == 0] = -100
            encoded["labels"] = labels
            return dict(encoded)

    output = Path(args.output).expanduser().resolve()
    output.mkdir(parents=True, exist_ok=True)
    training_args = TrainingArguments(
        output_dir=str(output),
        per_device_train_batch_size=int(args.batch_size),
        gradient_accumulation_steps=int(args.gradient_accumulation),
        learning_rate=float(args.learning_rate),
        num_train_epochs=int(args.epochs),
        logging_steps=10,
        save_strategy="epoch",
        save_total_limit=2,
        gradient_checkpointing=True,
        remove_unused_columns=False,
        report_to=[],
        bf16=args.precision == "bf16",
        fp16=args.precision == "fp16",
    )
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=EvidenceDataset(),
        data_collator=EvidenceCollator(),
    )
    trainer.train(resume_from_checkpoint=args.resume_from_checkpoint)
    model.save_pretrained(output)
    processor.save_pretrained(output)
    summary = {
        "module": "disaster_assessment",
        "stage": "lora",
        "output": str(output),
        "samples": len(examples),
        "epochs": int(args.epochs),
        "lora_r": int(args.lora_r),
        "lora_alpha": int(args.lora_alpha),
        "target_modules": ["q_proj", "k_proj", "v_proj", "o_proj"],
        "caption_quality_report": str(Path(args.caption_quality_report).resolve()),
        "caption_language": "en",
    }
    (output / "training_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return summary


def main(argv: Optional[Sequence[str]] = None) -> int:
    """Run a dry plan or one real disaster training stage."""
    args = build_parser().parse_args(argv)
    if args.dry_run:
        print(json.dumps(_dry_run_payload(args), ensure_ascii=False, indent=2))
        return 0
    try:
        _require_real_arguments(args)
        if args.stage == "lora":
            _require_lora_caption_quality(args)
        result = _run_heads(args) if args.stage == "heads" else _run_lora(args)
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return 0
    except (OSError, TypeError, ValueError, RuntimeError, ImportError) as error:
        print(f"[disaster_assessment train] {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
