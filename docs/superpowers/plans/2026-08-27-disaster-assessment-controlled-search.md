# EBD-only Disaster Assessment Controlled Search Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use `executing-plans` to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Replace the fixed one-shot Round 2 invocation with an EBD-only, dev-only controlled hyperparameter search and approval workflow.

**Architecture:** A versioned search matrix and approval validator drive separate runner stages. `train.py` emits dev metrics for each head candidate; the runner records candidate identities and delegates human choices to read-only approval files. The official-test stage is unavailable until an H3 checkpoint approval.

**Tech Stack:** Python 3.10+, PyTorch, NumPy, PyYAML, pytest, Bash.

---

### Task 1: Define immutable candidate and approval contracts

**Files:**
- Create: `docs/training-execution/disaster-assessment-round2/search-space.yaml`
- Create: `docs/training-execution/disaster-assessment-round2/{capacity,hyperparameter,checkpoint}-selection.template.json`
- Create: `modules/disaster_assessment/tests/test_round2_controls.py`

- [x] Write a failing test that rejects a capacity or learning-rate choice outside the sequential matrix.
- [x] Run `pytest modules/disaster_assessment/tests/test_round2_controls.py -q` and observe the missing-control failure.
- [x] Implement a small validator that reads the immutable matrix and approval JSON, requiring a matching manifest SHA256, `approved_by`, `approved_at_utc`, and evidence under `RUN_OUTPUT_DIR`.
- [x] Re-run the focused tests and confirm pass.

### Task 2: Add dev scoring for head candidates

**Files:**
- Modify: `modules/disaster_assessment/scripts/train.py`
- Modify: `modules/disaster_assessment/src/training.py`
- Modify: `modules/disaster_assessment/tests/test_training.py`
- Modify: `modules/disaster_assessment/tests/test_scripts.py`

- [x] Write a failing test for a head candidate with separate train/dev caches that emits hazard Macro-F1, damage Macro-F1, and their arithmetic selection score without an affected metric.
- [x] Run the focused test and verify RED.
- [x] Build dev caches with the same frozen base-model identity, evaluate after each epoch, preserve the highest dev-score checkpoint, and write `dev-metrics.json` plus candidate identity.
- [x] Re-run focused training tests and confirm GREEN.

### Task 3: Make the Round 2 runner stage-gated

**Files:**
- Modify: `docs/training-execution/disaster-assessment-round2/run_round2.sh`
- Modify: `docs/training-execution/disaster-assessment-round2/preflight.py`
- Modify: `modules/disaster_assessment/tests/test_training_package.py`

- [x] Write failing package tests for `capacity-screen`, `learning-rate-screen`, `three-seed-final-training`, `lora-final-training`, and the three approval files.
- [x] Verify RED.
- [x] Implement stage dispatch: preflight/R0, capacity screen, H1-gated LR screen, H2-gated three-seed head and LoRA final runs, and H3-gated official-test evaluation. Require external `APPROVAL_ROOT`, immutable candidate IDs, outside-repository output, and no test-manifest use before H3.
- [x] Verify GREEN.

### Task 4: Update documents and integrity identity

**Files:**
- Modify: `docs/training-execution/disaster-assessment-round2/{README.md,agent-prompt.md,machine-constraints.md,round2.yaml,immutable-manifest.json,SHA256SUMS}`
- Modify: `docs/modules/disaster-assessment.md`
- Modify: `docs/schemas/disaster-assessment.md`

- [x] Document the G1/H1/G2/H2/G3/H3/G4 sequence, dev-only selection, EBD-only limits, and approval file schema.
- [x] Regenerate the controlled-file checksums and immutable manifest after the package is final.
- [x] Run package/hash tests and confirm every controlled file is LF and hash-matched.

### Task 5: Full regression without commit

**Files:** no production changes expected.

- [x] Run `pytest modules/disaster_assessment/tests tests/test_training_package_archive_support.py -q --basetemp .pytest-tmp -p no:cacheprovider`.
- [x] Run `git diff --check` and inspect `git status --short`.
- [x] Do not commit or push; report the final ready state and the known requirement for human H1/H2/H3 approval on the 4090 host.
