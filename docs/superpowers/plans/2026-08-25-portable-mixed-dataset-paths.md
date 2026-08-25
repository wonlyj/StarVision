# Portable Mixed Dataset Paths Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use `executing-plans` task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Make the LEVIR/RSCC mixed JSONLs relocatable by storing relative image paths and resolving them through an explicit training `--image-root`.

**Architecture:** Training JSONL records will contain POSIX-style paths relative to one portable dataset root: `images/levir/...` and `images/rscc/...`. The training CLI passes an optional image root to the collator; absolute legacy records remain supported, while relative paths require the explicit root and are rejected if they escape it.

**Tech Stack:** Python 3.11, pytest, existing Qwen2-VL training CLI, JSONL.

---

### Task 1: Add failing path-resolution tests

**Files:**
- Modify: `modules/change_captioning/tests/test_scripts.py`

- [x] **Step 1: Assert that a collator configured with an image root loads a two-image record whose `images` entries are relative paths.**
- [x] **Step 2: Assert that the training dry-run exposes the selected image root in its plan.**
- [x] **Step 3: Run the focused tests and observe failure because `image_root` is not supported.**

### Task 2: Implement explicit image-root resolution

**Files:**
- Modify: `modules/change_captioning/scripts/train.py`

- Test: `modules/change_captioning/tests/test_scripts.py`

- [x] **Step 1: Add `--image-root` and record it in the dry-run plan.**
- [x] **Step 2: Resolve relative image paths under this root in the collator, reject missing root and path traversal, and leave absolute paths unchanged.**
- [x] **Step 3: Pass the selected root into the real training collator.**
- [x] **Step 4: Run focused and module test suites.**

### Task 3: Generate portable annotation artifacts

**Files:**
- Create: `C:\Users\密码1234\Desktop\挑战杯\数据集\change_captioning_mixed\生成可迁移标注.py`
- Create: `C:\Users\密码1234\Desktop\挑战杯\数据集\change_captioning_mixed\portable\annotations\mixed_train_1to1.jsonl`
- Create: `C:\Users\密码1234\Desktop\挑战杯\数据集\change_captioning_mixed\portable\annotations\mixed_dev_1to1.jsonl`
- Create: `C:\Users\密码1234\Desktop\挑战杯\数据集\change_captioning_mixed\portable\数据包说明.md`

- [x] **Step 1: Rewrite only image-path fields to `images/levir/...` or `images/rscc/...`; preserve all semantic fields byte-for-byte.**
- [x] **Step 2: Emit a manifest with row counts and relative-path contract.**
- [x] **Step 3: Validate each rewritten path against its current source and document the required 4090 directory layout and command.**
