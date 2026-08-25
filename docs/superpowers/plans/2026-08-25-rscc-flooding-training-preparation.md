# RSCC Flooding Training Preparation Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use `executing-plans` task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Split the portable RSCC flooding dataset deterministically, document the conditional mixed-LoRA design, and identify the remaining changes required before training.

**Architecture:** Keep all before/after images in one shared `images/` directory and use JSONL fields to establish temporal roles. Produce exact pair-level 80/10/10 train/validation/test JSONLs from the existing 3,539-row portable RSCC JSONL; the split is explicitly limited to within-event Pakistan Flooding evaluation. The repository receives documentation only; no module, adapter, or training code changes are made.

**Tech Stack:** Python 3.11 standard library, JSONL, SHA-256 deterministic ordering, Qwen2-VL chat-conversation schema.

---

### Task 1: Create a deterministic RSCC split

**Files:**
- Create: `C:\Users\密码1234\Desktop\挑战杯\数据集\RSCC\划分数据集.py`
- Create: `C:\Users\密码1234\Desktop\挑战杯\数据集\RSCC\annotations\flooding_train.jsonl`
- Create: `C:\Users\密码1234\Desktop\挑战杯\数据集\RSCC\annotations\flooding_val.jsonl`
- Create: `C:\Users\密码1234\Desktop\挑战杯\数据集\RSCC\annotations\flooding_test.jsonl`
- Create: `C:\Users\密码1234\Desktop\挑战杯\数据集\RSCC\annotations\split_manifest.json`

- [x] **Step 1: Read `RSCC_洪涝条件化训练集_本地版.jsonl` and require unique IDs and exactly two existing images per row.**
- [x] **Step 2: Sort unique pair IDs by `sha256("20260825:" + id)` and allocate exact 80%/10%/10% row counts: 2,831/354/354.**
- [x] **Step 3: Write the three JSONLs without copying images and record counts, seed, source hash, ID-set hashes, and the within-event evaluation limitation in the manifest.**

### Task 2: Validate the split artifacts

**Files:**
- Create: `C:\Users\密码1234\Desktop\挑战杯\数据集\RSCC\验证数据集划分.py`
- Create: `C:\Users\密码1234\Desktop\挑战杯\数据集\RSCC\annotations\split_validation.json`

- [x] **Step 1: Verify that the three ID sets are disjoint and their union equals all 3,539 source IDs.**
- [x] **Step 2: Verify every row retains the canonical flooding prompt, `scenario: flooding`, and two existing image paths under `RSCC\images`.**
- [x] **Step 3: Hard-fail on duplicate IDs, missing images, mixed prompt templates, or unexpected split counts.**

### Task 3: Publish the training design and readiness audit

**Files:**
- Create: `docs\rscc_flooding_conditional_training.md`

- [x] **Step 1: Explain the general-change versus known-flooding task contracts and the shared-image/JSONL layout.**
- [x] **Step 2: Record the exact split counts, constrained interpretation of the test split, and controlled mixed-training ratio requirement.**
- [x] **Step 3: Record readiness findings: the current trainer accepts prepared JSONL but cannot mix two sources automatically; the current module schema and frontend do not expose a scenario selector or conditional prompt selection.**
- [x] **Step 4: State that those code changes, a merged train/dev JSONL preparation step, generic regression evaluation, and a held-out flood-event evaluation are prerequisites for a production training run.**
