"""RSCC author-protocol caption metrics for report-only flood evaluation."""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path
from typing import Any, Callable, Protocol, Sequence

import torch


class SentenceEncoder(Protocol):
    def encode(
        self,
        values: Sequence[str],
        *,
        normalize_embeddings: bool,
        batch_size: int,
        show_progress_bar: bool,
    ) -> Any: ...


class TextMetric(Protocol):
    def compute(self, *, predictions: Sequence[str], references: Sequence[str]) -> dict[str, float]: ...


def sharpened_cosine_similarity(
    prediction_embeddings: Any,
    reference_embeddings: Any,
) -> float:
    """Reproduce the released RSCC evaluator's q=0, p=3 ST5-SCS calculation."""
    predictions = torch.as_tensor(prediction_embeddings, dtype=torch.float32)
    references = torch.as_tensor(reference_embeddings, dtype=torch.float32)
    if predictions.ndim != 2 or references.ndim != 2 or predictions.shape != references.shape:
        raise ValueError("ST5 embeddings must have matching [sample, dimension] shapes")
    if predictions.shape[0] == 0:
        raise ValueError("ST5 metric requires at least one aligned caption pair")
    predictions = torch.nn.functional.normalize(predictions, dim=1)
    references = torch.nn.functional.normalize(references, dim=1)
    similarities = (predictions * references).sum(dim=1).clamp(-1, 1)
    return float(similarities.pow(3).abs().mean().item())


def average_word_length(captions: Sequence[str]) -> float:
    if not captions:
        raise ValueError("average word length requires at least one caption")
    return sum(len(caption.split()) for caption in captions) / len(captions)


def compute_author_metric_report(
    pairs: Sequence[dict[str, str]],
    *,
    sentence_encoder: SentenceEncoder,
    rouge_metric: TextMetric,
    meteor_metric: TextMetric,
    batch_size: int,
    bert_proxy_fn: Callable[[Sequence[dict[str, str]]], float] | None = None,
) -> dict[str, Any]:
    """Compute RSCC paper-style metrics overall and separately for each source."""
    if not pairs:
        raise ValueError("author metrics require at least one aligned caption pair")
    _validate_pairs(pairs)
    grouped: dict[str, list[dict[str, str]]] = defaultdict(list)
    for pair in pairs:
        grouped[pair["source_dataset"]].append(pair)
    report = {
        "protocol": "rscc-release-q0-p3",
        "st5_scs": {"q": 0, "p": 3, "formula": "mean(abs(cosine ** 3))"},
        "overall": _score_group(pairs, sentence_encoder, rouge_metric, meteor_metric, batch_size, bert_proxy_fn),
        "by_source": {
            source: _score_group(values, sentence_encoder, rouge_metric, meteor_metric, batch_size, bert_proxy_fn)
            for source, values in sorted(grouped.items())
        },
    }
    return report


def author_audit_rows(pairs: Sequence[dict[str, str]]) -> list[dict[str, Any]]:
    """Export aligned captions without test-derived recommendations or tuning fields."""
    _validate_pairs(pairs)
    return [{
        "sample_id": pair["sample_id"],
        "source_dataset": pair["source_dataset"],
        "reference_caption": pair["reference"],
        "prediction_caption": pair["prediction"],
        "reference_word_count": len(pair["reference"].split()),
        "prediction_word_count": len(pair["prediction"].split()),
    } for pair in pairs]


def load_author_metric_dependencies(
    *,
    sentence_t5_model: Path,
    device: str,
) -> tuple[SentenceEncoder, TextMetric, TextMetric]:
    """Load only the local dependencies used by the released RSCC metric code."""
    if not Path(sentence_t5_model).is_dir():
        raise ValueError(f"local Sentence-T5 model directory not found: {sentence_t5_model}")
    try:
        import evaluate
        from sentence_transformers import SentenceTransformer
    except ImportError as error:
        raise RuntimeError("author metrics require evaluate and sentence-transformers") from error
    try:
        rouge_metric = evaluate.load("rouge")
        meteor_metric = evaluate.load("meteor")
    except Exception as error:
        raise RuntimeError("unable to load cached HuggingFace rouge/meteor metric scripts") from error
    return SentenceTransformer(str(sentence_t5_model), device=device), rouge_metric, meteor_metric


def build_author_bert_proxy(*, model_path: Path, device: str, batch_size: int) -> Callable[[Sequence[dict[str, str]]], float]:
    """Reproduce the released repository's optional unmasked mean-pooled BERT proxy."""
    if not Path(model_path).is_dir():
        raise ValueError(f"local author BERT model directory not found: {model_path}")
    if batch_size <= 0:
        raise ValueError("author metric batch size must be positive")
    try:
        from transformers import AutoModel, AutoTokenizer
    except ImportError as error:
        raise RuntimeError("author BERT proxy requires transformers") from error
    tokenizer = AutoTokenizer.from_pretrained(str(model_path), local_files_only=True)
    model = AutoModel.from_pretrained(str(model_path), local_files_only=True).to(device).eval()

    def score(pairs: Sequence[dict[str, str]]) -> float:
        similarities: list[torch.Tensor] = []
        with torch.inference_mode():
            for start in range(0, len(pairs), batch_size):
                batch = pairs[start:start + batch_size]
                candidates = [pair["prediction"] for pair in batch]
                references = [pair["reference"] for pair in batch]
                candidate_inputs = tokenizer(candidates, return_tensors="pt", padding=True, truncation=True).to(device)
                reference_inputs = tokenizer(references, return_tensors="pt", padding=True, truncation=True).to(device)
                candidate_embeddings = model(**candidate_inputs).last_hidden_state.mean(dim=1)
                reference_embeddings = model(**reference_inputs).last_hidden_state.mean(dim=1)
                similarities.append(torch.nn.functional.cosine_similarity(candidate_embeddings, reference_embeddings).cpu())
        if not similarities:
            raise ValueError("author BERT proxy requires at least one aligned caption pair")
        return float(torch.cat(similarities).mean().item())

    return score


def _score_group(
    pairs: Sequence[dict[str, str]],
    sentence_encoder: SentenceEncoder,
    rouge_metric: TextMetric,
    meteor_metric: TextMetric,
    batch_size: int,
    bert_proxy_fn: Callable[[Sequence[dict[str, str]]], float] | None = None,
) -> dict[str, float | int]:
    predictions = [pair["prediction"] for pair in pairs]
    references = [pair["reference"] for pair in pairs]
    prediction_embeddings = sentence_encoder.encode(
        predictions, normalize_embeddings=True, batch_size=batch_size, show_progress_bar=False,
    )
    reference_embeddings = sentence_encoder.encode(
        references, normalize_embeddings=True, batch_size=batch_size, show_progress_bar=False,
    )
    scores: dict[str, float | int] = {
        "sample_count": len(pairs),
        "rouge_l_percent": round(float(rouge_metric.compute(predictions=predictions, references=references)["rougeL"]) * 100, 6),
        "meteor_percent": round(float(meteor_metric.compute(predictions=predictions, references=references)["meteor"]) * 100, 6),
        "st5_scs_percent": round(sharpened_cosine_similarity(prediction_embeddings, reference_embeddings) * 100, 6),
        "avg_word_length": round(average_word_length(predictions), 6),
    }
    if bert_proxy_fn is not None:
        scores["bert_proxy_percent"] = round(bert_proxy_fn(pairs) * 100, 6)
    return scores


def _validate_pairs(pairs: Sequence[dict[str, str]]) -> None:
    sample_ids: set[str] = set()
    for pair in pairs:
        required = ("sample_id", "source_dataset", "prediction", "reference")
        if any(not isinstance(pair.get(key), str) or not pair[key].strip() for key in required):
            raise ValueError("author metric pairs require non-empty sample id, source, prediction, and reference")
        if pair["sample_id"] in sample_ids:
            raise ValueError(f"duplicate sample id in author metric pairs: {pair['sample_id']}")
        sample_ids.add(pair["sample_id"])
