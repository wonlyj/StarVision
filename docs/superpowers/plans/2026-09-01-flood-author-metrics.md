# Flood Author-Metrics Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add an opt-in, source-faithful RSCC automatic-metrics report to flood caption evaluation.

**Architecture:** A focused metric module owns alignment, ST5-SCS arithmetic, word lengths, local model loading, and source subgroup aggregation. The existing R6 evaluator remains the contract boundary and calls the module only when explicitly requested.

**Tech Stack:** Python 3.12, PyTorch, HuggingFace evaluate, sentence-transformers, transformers, JSONL.

**Spec:** `docs/superpowers/specs/2026-09-01-flood-author-metrics-design.md`

## Global Constraints

- Preserve frozen R0/R6 inputs; author metrics are report-only.
- Use only local model directories; never download models or silently substitute a metric.
- Keep R6 default output backward-compatible.
- Do not modify modules outside `modules/flood_change_captioning` or central registries.

### Task 1: Add pure protocol tests

**Files:**
- Create: `modules/flood_change_captioning/tests/test_author_metrics.py`
- Create: `modules/flood_change_captioning/src/author_metrics.py`

- [ ] **Step 1: Write failing tests** for `st5_scs` using fixed normalized embeddings, whitespace word-length averaging, and EBD/xBD report grouping.
- [ ] **Step 2: Run** `pytest modules/flood_change_captioning/tests/test_author_metrics.py -q` and confirm import failure.
- [ ] **Step 3: Implement** pure arithmetic and report assembly without loading external models during tests.
- [ ] **Step 4: Re-run** the focused test and confirm it passes.

### Task 2: Wire the opt-in CLI and audit export

**Files:**
- Modify: `modules/flood_change_captioning/scripts/evaluate.py`
- Modify: `modules/flood_change_captioning/tests/test_scripts.py`

- [ ] **Step 1: Write failing tests** that `--author-metrics` requires `--author-st5-model` and writes an audit JSONL alongside author metrics using a monkeypatched local evaluator.
- [ ] **Step 2: Run** the focused script test and confirm the missing option/metrics behavior fails.
- [ ] **Step 3: Implement** arguments, strict local-only loading, metric invocation, metrics JSON augmentation, and audit export.
- [ ] **Step 4: Re-run** the focused script test and confirm it passes.

### Task 3: Document and verify

**Files:**
- Modify: `docs/training-execution/flood-change-captioning/README.md`
- Modify: `modules/flood_change_captioning/README.md`

- [ ] **Step 1: Document** the local Sentence-T5 path, optional RoBERTa path, report-only test rule, output artifacts, and exact 4090 command.
- [ ] **Step 2: Run** module tests, cross-module regression tests, and `git diff --check`.
- [ ] **Step 3: Commit and push** only after fresh verification.
