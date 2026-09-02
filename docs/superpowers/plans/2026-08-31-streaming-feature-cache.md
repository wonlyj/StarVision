# Streaming Feature Cache Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Replace the monolithic R0.5 visual-token cache with a resumable, bounded-memory shard store for evidence training.

**Architecture:** R0.5 writes float16 paired visual tokens in small atomic shard files plus a canonical JSON index. R1–R3 use a bounded lazy reader which loads at most one shard at a time, and bind candidate identity to the index and shard digests without reading an entire cache into memory.

**Tech Stack:** Python 3.12, PyTorch, JSONL, SHA256.

**Spec:** `docs/superpowers/specs/2026-08-30-flood-change-captioning-design.md`

## Global Constraints

- Do not modify R0 manifest bytes, frozen splits, prompts, thresholds, or source captions.
- Preserve one shared Qwen load during R0.5 extraction; do not load a second Qwen instance.
- Cache generation and all evidence candidates must be resumable and reuse only validated artifacts.
- Production runners must fail clearly for a legacy v1 cache rather than silently loading it.

### Task 1: Add a testable sharded cache format

**Files:**
- Create: `modules/flood_change_captioning/src/feature_store.py`
- Modify: `modules/flood_change_captioning/tests/test_training.py`

- [ ] **Step 1: Write failing tests** for a two-record shard writer, its index, and a lazy reader returning float16 tokens without retaining all records.
- [ ] **Step 2: Run the focused test** and confirm it fails because the store API is absent.
- [ ] **Step 3: Implement** atomic shard writes, canonical index metadata, per-shard streaming digests, resume validation, and a one-shard LRU reader.
- [ ] **Step 4: Run the focused test** and confirm it passes.

### Task 2: Stream R0.5 extraction and consume v2 lazily in R1–R3

**Files:**
- Modify: `modules/flood_change_captioning/scripts/prepare_features.py`
- Modify: `modules/flood_change_captioning/src/training.py`
- Modify: `modules/flood_change_captioning/tests/test_training.py`

- [ ] **Step 1: Write failing tests** requiring v2 evidence training and rejecting a monolithic v1 cache.
- [ ] **Step 2: Run the focused test** and confirm it fails under the v1-only implementation.
- [ ] **Step 3: Implement** per-record float16 extraction followed by shard flushing; make training validate and lazily obtain only the requested record; derive candidate identity from the canonical index digest.
- [ ] **Step 4: Run the focused test** and confirm it passes.

### Task 3: Update the 4090 runbook and verify regression safety

**Files:**
- Modify: `docs/training-execution/flood-change-captioning/README.md`
- Modify: `modules/flood_change_captioning/README.md`

- [ ] **Step 1: Document** the cache directory output, resumable behavior, RAM bound, and rejection of v1 `.pt` caches.
- [ ] **Step 2: Run** the feature-cache and evidence-training tests, then the complete module test suite.
- [ ] **Step 3: Run** `git diff --check` and inspect the diff before handoff.
