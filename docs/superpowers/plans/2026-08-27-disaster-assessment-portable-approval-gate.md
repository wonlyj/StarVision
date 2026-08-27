# Portable Approval Gate Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use `executing-plans` to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Remove the Windows-incompatible approval-directory write-permission gate while preserving EBD license confirmation and all content-based H1/H2/H3 approvals.

**Architecture:** `run_round2.sh` will continue to require an approval directory and validate every selected JSON through `round2_controls.py`. The runner will no longer infer human independence from `[[ -w "$APPROVAL_ROOT" ]]`; immutable package hashes, approver identity/time, development evidence paths, fixed search matrix, and selected artifact SHA256 remain mandatory.

**Tech Stack:** Bash, Python 3.10+, pytest, SHA256 package identity.

---

### Task 1: Prove the portable approval contract

**Files:**
- Modify: `modules/disaster_assessment/tests/test_training_package.py`
- Modify: `docs/training-execution/disaster-assessment-round2/run_round2.sh`

- [x] Add an assertion that the runner requires `APPROVAL_ROOT` but does not contain the Bash `-w` filesystem-permission gate.
- [x] Run `pytest modules/disaster_assessment/tests/test_training_package.py::test_round2_runner_is_offline_and_gated -q --basetemp .pytest-tmp -p no:cacheprovider` and verify the current package fails because it retains `[[ ! -w ... ]]`.
- [x] Remove only the `[[ ! -w "${APPROVAL_ROOT}" ]]` rejection block; retain the required environment variable and all `round2_controls` calls.
- [x] Re-run the focused test and verify it passes.

### Task 2: Align the frozen operator contract

**Files:**
- Modify: `docs/training-execution/disaster-assessment-round2/README.md`
- Modify: `docs/training-execution/disaster-assessment-round2/agent-prompt.md`
- Modify: `docs/training-execution/disaster-assessment-round2/immutable-manifest.json`
- Modify: `docs/training-execution/disaster-assessment-round2/SHA256SUMS`

- [x] State that `APPROVAL_ROOT` supplies human-authored approvals but need not use a platform-specific read-only mount; it remains forbidden for the training agent to create or edit approvals.
- [x] Keep `LICENSE_APPROVAL_FILE` unchanged as a separate human EBD use authorization.
- [x] Regenerate hashes and byte sizes for every controlled file after the final wording and runner change.
- [x] Run package integrity tests and `python -S -m modules.disaster_assessment.scripts.round2_controls --verify-checksums docs/training-execution/disaster-assessment-round2/SHA256SUMS`.

### Task 3: Regression and delivery

**Files:** no production files beyond Tasks 1-2.

- [x] Run `pytest modules/disaster_assessment/tests tests/test_training_package_archive_support.py -q --basetemp .pytest-tmp -p no:cacheprovider`.
- [ ] Run `git diff --check`, commit the complete change on `codex/disaster-assessment-mllm`, and push that branch only.
- [ ] Confirm the remote branch has the new commit and that `main` was not changed.
