# Disaster Assessment Official-Test Artifact Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use `executing-plans` to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Generate identity-bound official-test references, predictions, and resource evidence from the H3-selected EBD-only model, then evaluate them without manual JSON input paths.

**Architecture:** A new `official_test.py` owns artifact construction and real batch inference. It loads the R0 test manifest, derives the frozen test identity, configures one EBD-only module from H3 paths, persists damage masks and reports, measures CUDA/runtime evidence, and writes the three evaluator inputs. The Round 2 runner resolves approved H3 paths and calls this producer before evaluation.

**Tech Stack:** Python 3.10+, PyTorch, Pillow, JSON, Bash, pytest.

---

### Task 1: Define artifact builder contracts

**Files:**
- Create: `modules/disaster_assessment/scripts/official_test.py`
- Create: `modules/disaster_assessment/tests/test_official_test.py`

- [x] Write failing tests for a `build_reference_document(records, manifest_path)` function and a `prediction_document(records, module, output_dir, identity)` function. The expected reference row has `sample_id`, `event_id`, taxonomy-ordered `hazard_targets`, `primary_hazard`, and no `affected_mask`; the expected prediction row has probabilities, a saved relative damage-mask path, report, and no affected-area fields.
- [x] Run `pytest modules/disaster_assessment/tests/test_official_test.py -q --basetemp .pytest-tmp -p no:cacheprovider` and verify collection fails because the producer module is absent.
- [x] Implement the builder functions with strict test-split validation, SHA256 manifest identity, duplicate-identity rejection, module-error rejection, base64 PNG decoding, single-model-identity validation, and EBD-only output rejection.
- [x] Re-run the focused tests and verify pass.

### Task 2: Add a real offline producer CLI

**Files:**
- Modify: `modules/disaster_assessment/scripts/official_test.py`
- Modify: `modules/disaster_assessment/tests/test_official_test.py`

- [x] Write a failing dry-run test requiring `--test-manifest`, `--data-root`, `--base-model`, `--checkpoint`, `--adapter-file`, and `--output-dir`, and declaring the three output JSON paths.
- [x] Implement `main(argv)` so real mode loads the global module configuration, injects the local base model and selected H3 artifacts, runs one real `DisasterAssessmentModule`, measures elapsed time and CUDA peak memory around all test pairs, and atomically writes `references.json`, `predictions.json`, and `resource-report.json` beneath `output-dir`.
- [x] Re-run the focused tests and verify pass without loading real Qwen weights in dry-run or fake-module tests.

### Task 3: Wire the immutable Round 2 stage

**Files:**
- Modify: `docs/training-execution/disaster-assessment-round2/run_round2.sh`
- Modify: `docs/training-execution/disaster-assessment-round2/README.md`
- Modify: `modules/disaster_assessment/tests/test_training_package.py`

- [x] Write a failing package test asserting `official-test` invokes `modules.disaster_assessment.scripts.official_test`, uses `r0/splits/test.jsonl`, resolves H3 checkpoint and adapter fields, and does not require `EVAL_REFERENCES`, `EVAL_PREDICTIONS`, or `RESOURCE_REPORT`.
- [x] Replace the three manual environment requirements with producer invocation and pass its three fixed output paths to `evaluate.py`.
- [x] Re-run the package-focused test and verify pass.

### Task 4: Freeze and deliver

**Files:**
- Modify: `docs/training-execution/disaster-assessment-round2/immutable-manifest.json`
- Modify: `docs/training-execution/disaster-assessment-round2/SHA256SUMS`
- Modify: `docs/superpowers/specs/2026-08-29-disaster-assessment-official-test-design.md`
- Modify: this plan file

- [x] Regenerate controlled-file byte sizes and SHA256 values after runner and README are final.
- [x] Run `pytest modules/disaster_assessment/tests tests/test_training_package_archive_support.py -q --basetemp .pytest-tmp -p no:cacheprovider`, the standalone package checksum verifier, and `git diff --check`.
- [x] Commit and push only `codex/disaster-assessment-mllm`; verify its remote SHA matches local and `main` remains untouched.
