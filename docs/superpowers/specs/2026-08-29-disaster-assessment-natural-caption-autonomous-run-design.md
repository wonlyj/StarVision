# Disaster Assessment Natural-Caption Autonomous Run Design

## Status

Approved direction: replace the template-caption LoRA workflow with audited natural-language supervision and remove all human-signature gates. Existing `disaster-assessment-round2` outputs remain preserved; this design makes no decision about their use or deployment.

## Problem

The prior R0 converter used `change_caption` only as an existence/safety signal and replaced every accepted source description with a deterministic Chinese template. In the completed R0 artifact, 15,334 training captions collapsed to 1,664 full strings and only four first-clause patterns. This can pass head metrics while training a report LoRA that repeats a template rather than describing the image pair.

The prior runner also required separate H1/H2/H3 and license-approval JSON files. Those signatures did not inspect caption quality and delayed execution without preventing the failed training objective.

## Target Contract

### Natural English report supervision

1. Load EBD-only `change_caption` values from `RSCC_qvq.jsonl`.
2. Keep the source text verbatim only when it passes deterministic safety, language, and structural checks. Never replace an accepted caption with a generated template.
3. Quarantine, rather than rewrite, captions containing unsupported claims: disaster level, casualties/deaths, economic loss, rescue priority, magnitude/intensity/wind-force claims, or asserted external causality not represented by the module evidence contract.
4. The report-LoRA training target language is `en`. The evidence prompt explicitly requires English output, the manifest records `caption_language: "en"`, and official batch inference requests `language: "en"`.
5. Official-test mode requests English directly. Interactive `zh` requests use the existing shared-Qwen localization path used by the other captioning modules; localization still fails closed if translated text does not match the request.

The raw EBD source audit found 18,215 non-empty, mutually distinct descriptions. A small rejected subset is preferable to synthetic replacement text.

### Pre-GPU caption-quality gate

`r0-prepare` produces a raw-source audit and a split-bound `r0/splits/train-caption-quality.json` before any LoRA command can run. The latter is SHA256-bound to the exact `train.jsonl` passed to LoRA and includes source counts, accepted/rejected counts by reason, language distribution, exact duplicate statistics, maximum duplicate share, source-caption SHA256s, and deterministic sample previews.

For this EBD English run, LoRA is permitted only when all conditions hold:

- at least 10,000 accepted captions;
- accepted English proportion is 100%;
- exact-caption uniqueness ratio is at least 0.95;
- no accepted caption occurs in more than 1% of accepted examples;
- no accepted caption contains a forbidden-claim pattern;
- every LoRA manifest caption is traceable to a source-caption SHA256 and marked `en`.

These checks run in the CPU R0 stage. A failure stops before model loading, cache construction, or GPU reservation. They are quality checks, not signatures.

### Automatic training and selection

Remove `APPROVAL_ROOT`, `LICENSE_APPROVAL_FILE`, the H1/H2/H3 templates, and selection-file validation from the runner. Data source and `license_id` remain immutable provenance fields, but no human-created approval document is required.

The runner deterministically selects candidates from recorded dev metrics:

1. capacity: highest `validation_macro_score`, then highest `damage_macro_f1`, then fewest trainable parameters, then lexical candidate id;
2. learning rate: highest `validation_macro_score`, then highest `damage_macro_f1`, then lower learning rate;
3. final model: highest dev `validation_macro_score`, then highest `damage_macro_f1`, then lower seed.

Each selection is written by the runner to `RUN_OUTPUT_DIR/selection/` with the source metric file paths. `final-head.json` records the selected head seed and checkpoint SHA256 before LoRA starts; after the same seed's LoRA completes, `deployment.json` adds the adapter path and SHA256. These records are generated evidence, not approval inputs. `official-test` consumes `deployment.json`.

Package SHA256 checksums remain to detect accidental runner/package mutation; they no longer bind a human signature or require re-approval.

### Report safety and compatibility

The report consistency guard must recognize the English taxonomy names used by the new targets. It must not treat the frozen class label as permission to claim casualties, loss, magnitude, rescue priority, or unobserved causality. The public schema still permits `zh` and `en`; the EBD report-LoRA/official-test contract is explicitly English, while interactive Chinese output uses the established shared-Qwen localization layer.

## Data flow

```text
RSCC_qvq.jsonl / change_caption
  -> EBD filter + source provenance + English quality audit
  -> r0/raw/manifest.jsonl and event-disjoint train/dev/test.jsonl
  -> train-caption-quality.json must pass and match train.jsonl
  -> automatic capacity / LR / seed selection
  -> selected head + same-seed report LoRA
  -> official-test inference in English + evaluation
```

## Non-goals

- No xBD acquisition or affected-area supervision.
- No synthetic template fallback for rejected captions.
- No deletion or overwriting of the prior three-day run.
- No decision to disable, replace, evaluate, or otherwise manage the existing LoRA artifact.
- No claim that raw captions provide pixel-level affected-area labels.

## Verification

Tests must prove that natural safe captions are preserved, unsafe/non-English/repeated captions are quarantined, the quality gate rejects the prior template-like distribution, LoRA cannot start without a passing quality audit, selection is deterministic without approval files, and English primary reports can be localized to Chinese through the shared mechanism. Full disaster-module regression, checksum verification, and an R0 dry run with the current RSCC source are required before a new GPU LoRA run.
