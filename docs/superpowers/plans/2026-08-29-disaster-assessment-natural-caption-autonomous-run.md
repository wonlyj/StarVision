# Disaster Assessment Natural Caption Autonomous Run Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use `executing-plans` to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Train report LoRA on audited natural English RSCC/EBD descriptions, stop template-like captions before GPU work, and run the EBD-only workflow without human-signature files.

**Architecture:** R0 preserves safe source `change_caption` text and emits language and source hash with every caption. A CPU-only quality report binds to the manifest and is mandatory for LoRA. The runner automatically selects capacity, learning rate, and final seed from development metrics, writing evidence to `RUN_OUTPUT_DIR/selection/` rather than reading approval JSON.

**Implementation status (2026-08-29):** Tasks 1–4 are implemented and verified. The remaining Task 5 branch push is intentionally pending user approval; no remote command has been issued.

**Tech Stack:** Python 3.10+, JSONL, PyYAML, Bash, pytest, PyTorch/Qwen after R0 quality validation.

---

### Task 1: Preserve natural captions and create a CPU quality gate

**Files:**
- Create: `modules/disaster_assessment/scripts/caption_quality.py`
- Modify: `modules/disaster_assessment/scripts/prepare_ebd_data.py`
- Modify: `modules/disaster_assessment/src/data.py`
- Modify: `modules/disaster_assessment/tests/test_prepare_ebd_data.py`
- Create: `modules/disaster_assessment/tests/test_caption_quality.py`

- [ ] **Step 1: Write failing conversion tests for preservation and quarantine.**

```python
def test_safe_english_caption_is_preserved_verbatim() -> None:
    target = assess_source_caption(
        "Visible roof collapse and debris are present near the central building."
    )
    assert target.accepted is True
    assert target.text == "Visible roof collapse and debris are present near the central building."
    assert target.language == "en"

def test_causal_or_casualty_caption_is_quarantined() -> None:
    target = assess_source_caption("The hurricane caused 12 casualties.")
    assert target.accepted is False
    assert target.reason in {"forbidden_casualty_claim", "unsupported_causality_claim"}
```

- [ ] **Step 2: Run the conversion tests and confirm the current template behavior fails.**

Run: `pytest modules/disaster_assessment/tests/test_prepare_ebd_data.py -q --basetemp .pytest-tmp -p no:cacheprovider`

Expected: FAIL because the current converter synthesizes Chinese text rather than preserving the source caption.

- [ ] **Step 3: Implement `caption_quality.py` as the sole caption-policy boundary.**

```python
@dataclass(frozen=True)
class CaptionAssessment:
    accepted: bool
    reason: str | None
    text: str
    language: str | None
    source_sha256: str

def assess_source_caption(raw_caption: str) -> CaptionAssessment: ...
def build_caption_quality(records: Sequence[Mapping[str, Any]], *, manifest_sha256: str) -> dict[str, Any]: ...
def require_caption_quality(report: Mapping[str, Any], *, manifest_sha256: str) -> None: ...
```

Use exact case-insensitive rules for disaster level, casualty/death, economic loss, rescue priority, magnitude/intensity/wind-force, and causal phrases `caused by`, `caused`, `due to`, `resulted from`. Accept only non-empty English text. `build_caption_quality` emits accepted/rejected counts, reasons, language counts, uniqueness ratio, maximum duplicate share, manifest hash, deterministic previews, and `passed`. `passed` requires: 10,000+ accepted captions, 100% English, 0.95+ uniqueness ratio, 1% or lower maximum duplicate share, no unsafe accepted caption, and source traceability.

- [ ] **Step 4: Replace template synthesis and extend manifest metadata.**

Accepted rows in `prepare_ebd_data.py` must be written exactly as:

```python
"captions": [assessment.text],
"caption_language": "en",
"caption_source_sha256": assessment.source_sha256,
```

Rejected/absent rows contain `captions: []`, nullable caption metadata, and a reason only in `audit.json`; no synthetic fallback is permitted. Write `caption_quality.json` after finalizing `manifest.jsonl`, binding it to that file's SHA256. Add nullable `caption_language` and `caption_source_sha256` to `DisasterManifestRecord`; require both and a valid SHA256 when captions are non-empty, and preserve both in `to_mapping`.

- [ ] **Step 5: Write quality-gate tests and make them pass.**

```python
def test_quality_gate_rejects_template_dominated_captions() -> None:
    report = build_caption_quality(template_like_records, manifest_sha256="a" * 64)
    assert report["passed"] is False
    assert "uniqueness_ratio_below_minimum" in report["failures"]

def test_quality_gate_accepts_unique_english_caption_records() -> None:
    report = build_caption_quality(natural_records, manifest_sha256="b" * 64)
    require_caption_quality(report, manifest_sha256="b" * 64)
```

Run: `pytest modules/disaster_assessment/tests/test_prepare_ebd_data.py modules/disaster_assessment/tests/test_caption_quality.py -q --basetemp .pytest-tmp -p no:cacheprovider`

Expected: PASS.

- [ ] **Step 6: Commit the isolated R0 quality change.**

```bash
git add modules/disaster_assessment/scripts/caption_quality.py modules/disaster_assessment/scripts/prepare_ebd_data.py modules/disaster_assessment/src/data.py modules/disaster_assessment/tests/test_prepare_ebd_data.py modules/disaster_assessment/tests/test_caption_quality.py
git commit -m "feat(disaster): preserve audited natural captions"
```

### Task 2: Bind LoRA and reports to one English contract

**Files:**
- Modify: `modules/disaster_assessment/scripts/train.py`
- Modify: `modules/disaster_assessment/scripts/official_test.py`
- Modify: `modules/disaster_assessment/src/utils.py`
- Modify: `modules/disaster_assessment/src/module.py`
- Modify: `modules/disaster_assessment/tests/test_scripts.py`
- Modify: `modules/disaster_assessment/tests/test_utils.py`
- Modify: `modules/disaster_assessment/tests/test_official_test.py`

- [ ] **Step 1: Write failing language and quality-precondition tests.**

```python
def test_lora_requires_passing_manifest_bound_quality_report(...):
    assert train_main(["--stage", "lora", ...]) == 2

def test_evidence_prompt_requires_english_output() -> None:
    assert "Respond only in English" in build_evidence_prompt(..., language="en")

def test_official_prediction_requests_english_without_translation(...):
    assert captured_inputs["language"] == "en"
    assert fake_handle.translate_calls == 0
```

- [ ] **Step 2: Confirm they fail before implementation.**

Run: `pytest modules/disaster_assessment/tests/test_scripts.py modules/disaster_assessment/tests/test_utils.py modules/disaster_assessment/tests/test_official_test.py -q --basetemp .pytest-tmp -p no:cacheprovider`

Expected: FAIL because LoRA has no quality-report argument and evidence prompts/localization do not provide this contract.

- [ ] **Step 3: Validate caption quality before GPU imports.**

Add required `--caption-quality-report` for real LoRA. In `train.main`, validate report `passed` and its manifest SHA256 before dispatching `_run_lora`, Transformers, PEFT, or CUDA. Add the report path and `caption_language: "en"` to dry-run output and LoRA `training_summary.json`.

- [ ] **Step 4: Make prompting explicit and remove hidden translation.**

Add `language: str` to `build_evidence_prompt`; append `Respond only in English.` for `en` and an explicit Chinese directive for `zh`. Pass `language="en"` in LoRA examples and retain English official-test batch inputs; interactive Chinese responses use the established shared-Qwen localization layer.

- [ ] **Step 5: Run focused regression and commit.**

Run: `pytest modules/disaster_assessment/tests/test_scripts.py modules/disaster_assessment/tests/test_utils.py modules/disaster_assessment/tests/test_official_test.py modules/disaster_assessment/tests/test_runtime.py -q --basetemp .pytest-tmp -p no:cacheprovider`

Expected: PASS; no path may make a second model call to translate a report.

```bash
git add modules/disaster_assessment/scripts/train.py modules/disaster_assessment/scripts/official_test.py modules/disaster_assessment/src/utils.py modules/disaster_assessment/src/module.py modules/disaster_assessment/tests/test_scripts.py modules/disaster_assessment/tests/test_utils.py modules/disaster_assessment/tests/test_official_test.py
git commit -m "feat(disaster): gate LoRA on natural caption quality"
```

### Task 3: Replace manual approvals with deterministic selection

**Files:**
- Create: `modules/disaster_assessment/scripts/select_candidate.py`
- Create: `modules/disaster_assessment/tests/test_select_candidate.py`
- Modify: `docs/training-execution/disaster-assessment-round2/run_round2.sh`
- Modify: `modules/disaster_assessment/scripts/round2_controls.py`
- Modify: `modules/disaster_assessment/tests/test_round2_controls.py`
- Modify: `modules/disaster_assessment/tests/test_training_package.py`
- Delete: `docs/training-execution/disaster-assessment-round2/capacity-selection.template.json`
- Delete: `docs/training-execution/disaster-assessment-round2/hyperparameter-selection.template.json`
- Delete: `docs/training-execution/disaster-assessment-round2/checkpoint-selection.template.json`

- [ ] **Step 1: Write failing deterministic selector tests.**

```python
def test_capacity_selection_uses_score_damage_parameter_and_id_ties(tmp_path):
    assert select_capacity(metric_paths)["candidate_id"] == "hidden-128"

def test_final_head_selection_hashes_the_selected_checkpoint(tmp_path):
    selected = select_final_head(final_metric_paths)
    assert selected["model_seed"] == 17
    assert len(selected["checkpoint_sha256"]) == 64
```

- [ ] **Step 2: Confirm collection fails because the selector is absent.**

Run: `pytest modules/disaster_assessment/tests/test_select_candidate.py -q --basetemp .pytest-tmp -p no:cacheprovider`

Expected: collection failure for `select_candidate`.

- [ ] **Step 3: Implement `select_candidate.py`.**

Implement `capacity`, `learning-rate`, `final-head`, and `deployment` subcommands. They read generated `dev-metrics.json` and `training_summary.json` only; reject missing metrics/artifacts. Sort capacity by `(-validation_macro_score, -damage_macro_f1, trainable_parameters, candidate_id)`, learning rate by `(-validation_macro_score, -damage_macro_f1, learning_rate)`, and final head by `(-validation_macro_score, -damage_macro_f1, seed)`. Write `RUN_OUTPUT_DIR/selection/<stage>.json` with source metrics. `final-head.json` contains the selected head checkpoint and its SHA256; `deployment.json` adds only the matching seed's completed adapter path and SHA256. The CLI accepts no approver, signature, approval path, or mutable selection input.

- [ ] **Step 4: Rewire the runner and remove approval controls.**

Remove `APPROVAL_ROOT`, `LICENSE_APPROVAL_FILE`, H1/H2/H3 stops, and approval templates. Run selectors after capacity, learning-rate, and final head stages. Train only the automatically selected `selection/final-head.json` seed's LoRA, passing `--caption-quality-report "${RUN_OUTPUT_DIR}/r0/splits/train-caption-quality.json"`; run the `deployment` selector after that adapter exists. `official-test` reads only generated `selection/deployment.json`. Reduce `round2_controls.py` to checksum verification and delete selection validators/tests.

- [ ] **Step 5: Run package tests and commit.**

Run: `pytest modules/disaster_assessment/tests/test_select_candidate.py modules/disaster_assessment/tests/test_round2_controls.py modules/disaster_assessment/tests/test_training_package.py -q --basetemp .pytest-tmp -p no:cacheprovider`

Expected: PASS; no package text contains `APPROVAL_ROOT`, `LICENSE_APPROVAL_FILE`, `H1`, `H2`, `H3`, or a selection template filename.

```bash
git add modules/disaster_assessment/scripts/select_candidate.py modules/disaster_assessment/tests/test_select_candidate.py modules/disaster_assessment/scripts/round2_controls.py modules/disaster_assessment/tests/test_round2_controls.py modules/disaster_assessment/tests/test_training_package.py docs/training-execution/disaster-assessment-round2/run_round2.sh
git rm docs/training-execution/disaster-assessment-round2/capacity-selection.template.json docs/training-execution/disaster-assessment-round2/hyperparameter-selection.template.json docs/training-execution/disaster-assessment-round2/checkpoint-selection.template.json
git commit -m "feat(disaster): automate EBD candidate selection"
```

### Task 4: Freeze the autonomous package and rehearse R0

**Files:**
- Modify: `docs/training-execution/disaster-assessment-round2/README.md`
- Modify: `docs/training-execution/disaster-assessment-round2/agent-prompt.md`
- Modify: `docs/training-execution/disaster-assessment-round2/machine-constraints.md`
- Modify: `docs/training-execution/disaster-assessment-round2/preflight.py`
- Modify: `docs/training-execution/disaster-assessment-round2/round2.yaml`
- Modify: `docs/training-execution/disaster-assessment-round2/immutable-manifest.json`
- Modify: `docs/training-execution/disaster-assessment-round2/SHA256SUMS`
- Modify: `docs/modules/disaster-assessment.md`
- Modify: `docs/schemas/disaster-assessment.md`

- [ ] **Step 1: Write a failing package contract assertion.**

```python
def test_round2_runner_has_no_signature_requirements() -> None:
    assert "APPROVAL_ROOT" not in script
    assert "LICENSE_APPROVAL_FILE" not in script
    assert "caption_quality.json" in script
    assert "select_candidate" in script
```

- [ ] **Step 2: Update executable and human contracts.**

Preflight requires data root, base model, output outside repository, CUDA/BF16, and parameter budget only. Documentation describes raw-English preservation, exact quality thresholds, generated selection records, English-primary LoRA with shared Chinese localization, no manual approval files, and unchanged EBD-only area limitation. Set `round2.yaml` search strategy to `sequential_automatic` and declare caption-quality thresholds and English report-LoRA language.

- [ ] **Step 3: Freeze controlled bytes.**

Remove deleted templates from `immutable-manifest.json` and `SHA256SUMS`; regenerate every changed controlled-file size and SHA256 exactly. Keep checksums as accidental-mutation protection only.

- [ ] **Step 4: Run full verification and a CPU R0 rehearsal.**

```bash
pytest modules/disaster_assessment/tests tests/test_training_package_archive_support.py -q --basetemp .pytest-tmp -p no:cacheprovider
python -S -m modules.disaster_assessment.scripts.round2_controls --verify-checksums docs/training-execution/disaster-assessment-round2/SHA256SUMS
python -m modules.disaster_assessment.scripts.prepare_ebd_data --data-root "C:/Users/密码1234/Desktop/挑战杯/数据集/RSCC" --rscc-jsonl "C:/Users/密码1234/Desktop/挑战杯/数据集/RSCC/RSCC_qvq.jsonl" --output-dir "C:/StarVision-runs/disaster-caption-r0-audit"
git diff --check
```

Expected: tests and checksums pass; `train-caption-quality.json` is `passed: true`, SHA256-bound to `train.jsonl`, and contains natural English source descriptions. Stop before any GPU LoRA command if it fails.

- [ ] **Step 5: Commit the package.**

```bash
git add docs/training-execution/disaster-assessment-round2 docs/modules/disaster-assessment.md docs/schemas/disaster-assessment.md modules/disaster_assessment/tests/test_training_package.py
git commit -m "docs(disaster): freeze autonomous natural caption workflow"
```

### Task 5: Deliver branch-only handoff

**Files:**
- Modify: `docs/superpowers/specs/2026-08-29-disaster-assessment-natural-caption-autonomous-run-design.md`
- Modify: `docs/superpowers/plans/2026-08-29-disaster-assessment-natural-caption-autonomous-run.md`

- [x] **Step 1: Mark completed plan tasks and record the verified R0 evidence directory.**

Verified on 2026-08-29 using `F:\KINGSTON\新建文件夹\disaster-caption-r0-audit\splits-natural`: `train-caption-quality.json` passed with 13,598 accepted/unique English captions, uniqueness ratio `1.0`, maximum duplicate share `0.00007354`, and an exact SHA256 match to `train.jsonl`. Full regression passed 82 tests; the frozen package checksum verifier passed.
- [ ] **Step 2: Push only the feature branch and verify isolation.**

```bash
git branch --show-current
git push origin codex/disaster-assessment-mllm
git rev-parse HEAD
git rev-parse origin/codex/disaster-assessment-mllm
git rev-parse main
```

Expected: local and remote feature-branch SHA match; no command pushes, merges, rebases, or changes `main`.

- [ ] **Step 3: Provide the 4090 handoff.**

State that `r0-prepare` runs first, `train-caption-quality.json` must be `passed: true` before `lora-final-training`, no approval JSON is required, the old output is untouched, and a new output directory is required for the natural-caption run.
