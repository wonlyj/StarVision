# Flood Change Captioning Author-Metrics Design

## Purpose

Provide an opt-in, report-only evaluation mode that reproduces the automatic
metric protocol released with RSCC: ROUGE-L, METEOR, Sentence-T5 sharpened
cosine similarity (ST5-SCS), and average generated word count. It also supports
the released repository's optional RoBERTa mean-pooled BERT similarity proxy.

## Boundaries

- The frozen R0 manifest, split assignment, Prompt, generation parameters,
  evidence checkpoint, LoRA, and gating threshold are inputs and are never
  changed by this evaluation.
- R6's existing sample-set/non-empty-caption contract remains its default
  behavior. Author metrics run only with `--author-metrics`.
- Test metrics are final reporting only. They must not be used for candidate,
  seed, threshold, or Prompt selection.
- Every heavyweight model is local-path only. Missing optional dependencies or
  models fail clearly; no network download and no proxy substitution occurs.

## Protocol

For each split, predictions are matched by `sample_id` to the frozen reference
caption. The report contains overall and EBD/xBD subgroup metrics. ROUGE-L and
METEOR are calculated by the HuggingFace `evaluate` metric implementations,
matching the released RSCC evaluator's intended calls. ST5-SCS encodes captions
and references separately using a supplied local Sentence-T5 model with
`normalize_embeddings=True`, computes aligned cosine similarity, then averages
`abs(cosine ** 3)` (`q=0`, `p=3`). Average length is the mean count of
whitespace-delimited words.

If `--author-bert-model` is supplied, the report additionally computes the
released repository's BERT proxy: independent padded candidate/reference
encoding by the supplied local transformer, unmasked mean pooling over last
hidden states, then aligned cosine similarity. It is named `bert_proxy_percent`
because it is not BLEURT and must not be reported as BLEURT.

## Outputs

`metrics.json` preserves `split`, `sample_count`, and `source_counts`, then
adds `author_metrics` with the protocol name, model paths, formula parameters,
overall scores, and per-source scores. Scores shown as percentages are scaled
from `[0, 1]` by 100, matching the paper tables. `author_audit.jsonl` records
the sample id, source, reference caption, prediction, and word counts for
blind human review; it does not contain test-derived recommendations.

## Failure Handling

Author metrics require `--author-st5-model`; passing `--author-metrics` without
it is an argument error. Missing `evaluate`, `sentence-transformers`, or
optional transformer dependencies produce clear errors naming the missing
package. Any mismatched or duplicate sample IDs fail before a report is written.

