"""Dev/test evaluation CLI contract; real test evaluation only uses frozen identity."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Sequence

from modules.flood_change_captioning.src.author_metrics import (
    author_audit_rows,
    build_author_bert_proxy,
    compute_author_metric_report,
    load_author_metric_dependencies,
)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Evaluate flood change captioning")
    parser.add_argument("--split", required=True, choices=("dev", "test"))
    parser.add_argument("--manifest")
    parser.add_argument("--predictions")
    parser.add_argument("--output")
    parser.add_argument("--r0-identity")
    parser.add_argument("--author-metrics", action="store_true", help="report RSCC author-protocol metrics")
    parser.add_argument("--author-st5-model", help="local sentence-t5 model directory required by --author-metrics")
    parser.add_argument("--author-bert-model", help="optional local RoBERTa model for the released BERT proxy")
    parser.add_argument("--author-device", default="cuda")
    parser.add_argument("--author-batch-size", type=int, default=16)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    if args.dry_run:
        print(json.dumps({"stage": "R6" if args.split == "test" else "dev", "writes": False, "selection": False}))
        return 0
    if not args.manifest or not args.predictions or not args.output:
        print("[evaluate] --manifest, --predictions, and --output are required")
        return 2
    if args.author_metrics and not args.author_st5_model:
        print("[evaluate] --author-st5-model is required with --author-metrics")
        return 2
    try:
        manifest_bytes = Path(args.manifest).read_bytes()
        if args.r0_identity:
            identity = json.loads(Path(args.r0_identity).read_text(encoding="utf-8"))
            if identity.get("manifest_sha256") != hashlib.sha256(manifest_bytes).hexdigest():
                raise ValueError("R0 identity does not match manifest")
        references = [json.loads(line) for line in manifest_bytes.decode("utf-8").splitlines() if line.strip()]
        references = [row for row in references if row.get("split") == args.split]
        predictions = [json.loads(line) for line in Path(args.predictions).read_text(encoding="utf-8").splitlines() if line.strip()]
        expected, actual = {str(row["sample_id"]) for row in references}, {str(row.get("sample_id", "")) for row in predictions}
        if expected != actual:
            raise ValueError("prediction sample set does not match frozen manifest split")
        if any(not isinstance(row.get("caption"), str) or not row["caption"].strip() for row in predictions):
            raise ValueError("predictions must contain non-empty captions")
        by_source: dict[str, int] = {}
        for row in references:
            by_source[str(row["source_dataset"])] = by_source.get(str(row["source_dataset"]), 0) + 1
        prediction_by_id = {str(row["sample_id"]): str(row["caption"]) for row in predictions}
        metrics = {"split": args.split, "sample_count": len(references), "source_counts": by_source}
        audit: list[dict[str, object]] | None = None
        if args.author_metrics:
            pairs = [{
                "sample_id": str(row["sample_id"]), "source_dataset": str(row["source_dataset"]),
                "reference": str(row["caption"]), "prediction": prediction_by_id[str(row["sample_id"])],
            } for row in references]
            author_metrics = compute_author_metrics(
                pairs, sentence_t5_model=Path(args.author_st5_model), bert_model=Path(args.author_bert_model)
                if args.author_bert_model else None, device=args.author_device, batch_size=args.author_batch_size,
            )
            author_metrics["model_paths"] = {"sentence_t5": str(Path(args.author_st5_model).resolve())}
            if args.author_bert_model:
                author_metrics["model_paths"]["bert_proxy"] = str(Path(args.author_bert_model).resolve())
            metrics["author_metrics"] = author_metrics
            audit = author_audit_rows(pairs)
        output = Path(args.output)
        output.mkdir(parents=True, exist_ok=True)
        (output / "metrics.json").write_text(json.dumps(metrics, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        (output / "predictions.jsonl").write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in predictions), encoding="utf-8")
        if audit is not None:
            (output / "author_audit.jsonl").write_text(
                "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in audit), encoding="utf-8",
            )
        return 0
    except (OSError, RuntimeError, TypeError, ValueError, json.JSONDecodeError) as error:
        print(f"[evaluate] {error}")
        return 2


def compute_author_metrics(
    pairs: list[dict[str, str]], *, sentence_t5_model: Path, bert_model: Path | None,
    device: str, batch_size: int,
) -> dict[str, object]:
    if batch_size <= 0:
        raise ValueError("--author-batch-size must be positive")
    sentence_encoder, rouge_metric, meteor_metric = load_author_metric_dependencies(
        sentence_t5_model=sentence_t5_model, device=device,
    )
    bert_proxy = build_author_bert_proxy(model_path=bert_model, device=device, batch_size=batch_size) if bert_model else None
    return compute_author_metric_report(
        pairs, sentence_encoder=sentence_encoder, rouge_metric=rouge_metric,
        meteor_metric=meteor_metric, batch_size=batch_size, bert_proxy_fn=bert_proxy,
    )


if __name__ == "__main__":
    raise SystemExit(main())
