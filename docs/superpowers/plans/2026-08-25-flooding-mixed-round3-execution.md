# Flooding-Mixed Round 3 Execution Package Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use `executing-plans` task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Create an independent, preflight-guarded execution package and a new output root for the RSCC/LEVIR 1:1 mixed LoRA experiment without touching the deployed adapter.

**Architecture:** The package reads externally prepared, path-remapped JSONLs and validates their semantic contract before allowing the existing training CLI to run. A distinct output root stores only experiment evidence and the candidate adapter; deployment remains a separate human-approved action.

**Tech Stack:** Bash, Python 3.11 standard library, existing `modules.change_captioning.scripts.train` CLI, JSONL.

---

### Task 1: Define the mixed-data execution contract

**Files:**
- Create: `docs/training-execution/change_captioning-flooding-round3/training_contract.json`
- Create: `docs/training-execution/change_captioning-flooding-round3/README.md`

- [x] **Step 1: Freeze the first-experiment data counts, scenario ratio, language, prompt contract, and `changed_pair_weight=1.0`.**
- [x] **Step 2: Document that all source Windows paths must be remapped on the Linux training host before preflight.**
- [x] **Step 3: Specify the new adapter output root and prohibit writing to `weights/lora_adapter`.**

### Task 2: Add path remapping and preflight tools

**Files:**
- Create: `docs/training-execution/change_captioning-flooding-round3/remap_jsonl_paths.py`
- Create: `docs/training-execution/change_captioning-flooding-round3/preflight_mixed.py`

- [x] **Step 1: Remap exact absolute path prefixes in JSONL without changing record IDs, prompts, captions, scenarios, or source labels.**
- [x] **Step 2: Validate mixed train/dev counts, 1:1 scenario balance, flood prompt equality, two existing images per row, and fresh output directory.**
- [x] **Step 3: Write a preflight evidence report and hard-fail on any contract violation.**

### Task 3: Add a guarded runner and reserve output root

**Files:**
- Create: `docs/training-execution/change_captioning-flooding-round3/run_round3.sh`
- Create: `modules/change_captioning/outputs/flooding-mixed-round3/`

- [x] **Step 1: Run preflight as a separate stage before training.**
- [x] **Step 2: Invoke the existing training CLI only with the contract’s English, 1:1 JSONLs and `--changed-pair-weight 1.0`, writing `<run>/adapter`.**
- [x] **Step 3: Do not execute the training stage in this preparation task.**
