# Disaster Assessment EBD-only Training Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use `executing-plans` to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Replace the obsolete affected-area-dependent training package with an EBD-only, event-safe disaster classification, building-damage, and constrained-report training path.

**Architecture:** Raw EBD and RSCC caption files remain read-only.  A new converter emits a portable EBD-only Manifest, safe report targets, audit records, and deterministic event splits outside the data root.  R1 trains only the shared-Qwen temporal adapter, hazard head, and damage head; R2 trains constrained report QLoRA.  The product contract exposes damage evidence but declares broad affected-area evidence unavailable.

**Tech Stack:** Python 3.10+, PyTorch, Pillow, NumPy, PyYAML, Transformers, PEFT, bitsandbytes, pytest.

**Repository rule:** Do not create a local commit or push any branch.  All data and 4090 outputs remain outside the repository.

---

## File map

- `modules/disaster_assessment/scripts/prepare_ebd_data.py`: raw EBD/RSCC discovery, audit, safety partition, and portable manifest generation.
- `modules/disaster_assessment/src/data.py`: EBD-only manifest metadata and optional affected capability validation.
- `modules/disaster_assessment/src/training.py`: omit affected loss/output metrics when the capability is unavailable.
- `modules/disaster_assessment/src/module.py`: never emit an affected mask in EBD-only production mode.
- `modules/disaster_assessment/scripts/train.py`: support EBD-only head and LoRA contracts.
- `modules/disaster_assessment/scripts/evaluate.py`: EBD-only required metrics and unavailable-capability evaluation.
- `modules/disaster_assessment/tests/`: regression tests for every changed public behavior.
- `docs/schemas/disaster-assessment.md`, `docs/modules/disaster-assessment.md`: capability and report wording contract.
- `docs/training-execution/disaster-assessment-round2/`: new immutable 4090 execution package.
- Delete `docs/training-execution/disaster-assessment-round1/` and update tests that identify its package.

### Task 1: Define EBD source discovery with tests first

**Files:**
- Create: `modules/disaster_assessment/tests/test_prepare_ebd_data.py`
- Create: `modules/disaster_assessment/scripts/prepare_ebd_data.py`

- [ ] **Step 1: Write failing tests for EBD nesting, masks, and event mapping**

```python
def test_build_ebd_records_supports_double_ebd_root(tmp_path: Path) -> None:
    root = make_ebd_event(tmp_path / "EBD" / "EBD" / "HURRICANE-IAN")
    records, audit = build_ebd_records(root.parent.parent, captions={})
    assert records[0]["hazard_labels"] == ["storm"]
    assert records[0]["affected_mask"] is None
    assert audit["invalid_post_masks"] == 0
```

- [ ] **Step 2: Run the new test and verify RED**

Run: `pytest modules/disaster_assessment/tests/test_prepare_ebd_data.py -q`

Expected: import failure because `prepare_ebd_data` does not exist.

- [ ] **Step 3: Implement minimal discovery and validation**

```python
EBD_EVENT_LABELS = {"HURRICANE-IAN": "storm", "EARTHQUAKE-TURKEY": "earthquake"}

def resolve_ebd_root(data_root: Path) -> Path:
    return data_root / "EBD" if (data_root / "EBD" / "EBD").is_dir() else data_root

def build_ebd_records(data_root: Path, captions: Mapping[str, str]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    # pair matching image names, validate RGB 512x512 and post-mask indices 0..4,
    # and return paths relative to data_root with affected_mask=None.
```

- [ ] **Step 4: Run the focused test and verify GREEN**

Run: `pytest modules/disaster_assessment/tests/test_prepare_ebd_data.py -q`

Expected: PASS.

### Task 2: Add provenance, safe report targets, and deterministic event split

**Files:**
- Modify: `modules/disaster_assessment/scripts/prepare_ebd_data.py`
- Modify: `modules/disaster_assessment/tests/test_prepare_ebd_data.py`
- Modify: `modules/disaster_assessment/tests/test_data.py`

- [ ] **Step 1: Write failing tests for unsafe-caption quarantine and portable output**

```python
def test_safe_target_quarantines_disaster_level_claim() -> None:
    target = build_safe_report_target("storm", {0: 4, 4: 2}, "disaster level 4")
    assert target.accepted is False
    assert "disaster level" in target.reason

def test_converter_writes_relative_paths_and_event_disjoint_splits(tmp_path: Path) -> None:
    result = convert_ebd_dataset(source_root, rscc_jsonl, output_dir, seed=20260827)
    assert all(not Path(row["image_t1"]).is_absolute() for row in load_jsonl(result.train_manifest))
```

- [ ] **Step 2: Verify RED**

Run: `pytest modules/disaster_assessment/tests/test_prepare_ebd_data.py modules/disaster_assessment/tests/test_data.py -q`

Expected: FAIL because safe target and converter functions are absent.

- [ ] **Step 3: Implement source identity and safe target generation**

```python
def caption_is_safe(caption: str) -> tuple[bool, str | None]:
    forbidden = ("disaster level", "死亡", "伤亡", "economic loss", "救援")
    return (False, "forbidden_claim") if any(x in caption.lower() for x in forbidden) else (True, None)

def build_safe_report_target(hazard: str, damage_counts: Mapping[int, int], raw_caption: str) -> SafeTarget:
    accepted, reason = caption_is_safe(raw_caption)
    return SafeTarget(accepted, reason, render_evidence_report(hazard, damage_counts))
```

- [ ] **Step 4: Verify GREEN**

Run: `pytest modules/disaster_assessment/tests/test_prepare_ebd_data.py modules/disaster_assessment/tests/test_data.py -q`

Expected: PASS with all paths relative and no event leakage.

### Task 3: Disable the affected capability in model, runtime, and metrics

**Files:**
- Modify: `modules/disaster_assessment/src/training.py`
- Modify: `modules/disaster_assessment/src/module.py`
- Modify: `modules/disaster_assessment/src/metrics.py`
- Modify: `modules/disaster_assessment/tests/test_training.py`
- Modify: `modules/disaster_assessment/tests/test_module.py`
- Modify: `modules/disaster_assessment/tests/test_metrics.py`

- [ ] **Step 1: Write failing tests for unavailable affected evidence**

```python
def test_ebd_only_loss_does_not_require_affected_logits() -> None:
    losses = compute_multitask_loss(outputs_without_affected, batch_without_affected, affected_enabled=False)
    assert "affected" not in losses

def test_ebd_only_result_omits_affected_artifact() -> None:
    result = module_ebd_only(smoke_pair)
    assert result["capabilities"]["affected_area"] == "unavailable"
    assert "affected_mask_png_base64" not in result
```

- [ ] **Step 2: Verify RED**

Run: `pytest modules/disaster_assessment/tests/test_training.py modules/disaster_assessment/tests/test_module.py modules/disaster_assessment/tests/test_metrics.py -q`

Expected: FAIL because the current contract always builds affected evidence.

- [ ] **Step 3: Implement the minimal capability switch**

```python
if affected_enabled and batch["affected_valid"].any():
    losses["affected"] = affected_loss(...)

capabilities = {"affected_area": "unavailable", "building_damage": "available"}
```

- [ ] **Step 4: Verify GREEN**

Run: `pytest modules/disaster_assessment/tests/test_training.py modules/disaster_assessment/tests/test_module.py modules/disaster_assessment/tests/test_metrics.py -q`

Expected: PASS with no affected loss, artifact, ratio, or metric.

### Task 4: Make training and evaluation accept the EBD-only contract

**Files:**
- Modify: `modules/disaster_assessment/scripts/train.py`
- Modify: `modules/disaster_assessment/scripts/evaluate.py`
- Modify: `modules/disaster_assessment/tests/test_scripts.py`

- [ ] **Step 1: Write failing CLI tests**

```python
def test_heads_dry_run_ebd_only_requires_damage_not_affected(capsys: CaptureFixture[str]) -> None:
    assert train_main(["--stage", "heads", "--ebd-only", "--dry-run"]) == 0
    assert "damage_mask" in capsys.readouterr().out
    assert "affected_mask" not in capsys.readouterr().out
```

- [ ] **Step 2: Verify RED**

Run: `pytest modules/disaster_assessment/tests/test_scripts.py -q`

Expected: FAIL because `--ebd-only` is not recognised.

- [ ] **Step 3: Add `--ebd-only` and EBD-only evaluation thresholds**

```python
parser.add_argument("--ebd-only", action="store_true")
required_supervision = ["hazard_labels", "damage_mask"] if args.ebd_only else FULL_SUPERVISION
```

- [ ] **Step 4: Verify GREEN**

Run: `pytest modules/disaster_assessment/tests/test_scripts.py -q`

Expected: PASS.

### Task 5: Replace the execution package and update public documentation

**Files:**
- Delete: `docs/training-execution/disaster-assessment-round1/`
- Create: `docs/training-execution/disaster-assessment-round2/{README.md,agent-prompt.md,machine-constraints.md,round2.yaml,run_round2.sh,immutable-manifest.json,SHA256SUMS}`
- Modify: `modules/disaster_assessment/tests/test_training_package.py`
- Modify: `tests/test_training_package_archive_support.py`
- Modify: `docs/modules/disaster-assessment.md`
- Modify: `docs/schemas/disaster-assessment.md`

- [ ] **Step 1: Write failing tests that identify only Round 2 and reject affected release thresholds**

```python
def test_round2_package_is_ebd_only() -> None:
    config = yaml.safe_load((PACKAGE / "round2.yaml").read_text())
    assert config["supervision"]["affected_enabled"] is False
    assert "affected_miou" not in config["release_thresholds"]
```

- [ ] **Step 2: Verify RED**

Run: `pytest modules/disaster_assessment/tests/test_training_package.py tests/test_training_package_archive_support.py -q`

Expected: FAIL because Round 2 does not exist.

- [ ] **Step 3: Delete Round 1 and create immutable Round 2 files**

```bash
python -m modules.disaster_assessment.scripts.prepare_ebd_data --help
bash docs/training-execution/disaster-assessment-round2/run_round2.sh
```

The runner must run converter/audit, heads with `--ebd-only`, LoRA with safe targets, and EBD-only evaluation; it must require read-only inputs, a real EBD license approval, external output, and no network installation.

- [ ] **Step 4: Update schema/module text**

Document `capabilities.affected_area="unavailable"`, omit affected artifacts and ratios in EBD-only results, and prohibit terminology that calls damage footprint an affected area.

- [ ] **Step 5: Verify GREEN and immutable hashes**

Run: `pytest modules/disaster_assessment/tests/test_training_package.py tests/test_training_package_archive_support.py -q`

Expected: PASS and SHA256SUMS matches every Round 2 controlled file.

### Task 6: Perform preflight and full verification without committing

**Files:**
- Create: `docs/training-execution/disaster-assessment-round2/preflight.py`
- Modify: `docs/training-execution/disaster-assessment-round2/README.md`

- [ ] **Step 1: Write failing preflight tests for external output, data identity, CUDA capability, and parameter budget**

```python
def test_preflight_rejects_output_inside_repository(tmp_path: Path) -> None:
    result = preflight(repository_root=tmp_path, output_dir=tmp_path / "outputs", cuda_available=True)
    assert result["ready"] is False
    assert "output_inside_repository" in result["failures"]
```

- [ ] **Step 2: Verify RED**

Run: `pytest modules/disaster_assessment/tests -q`

Expected: FAIL because the Round 2 preflight is absent.

- [ ] **Step 3: Implement preflight and call it before R0**

```python
def preflight(...):
    return {"ready": not failures, "failures": failures, "base_model": base_identity,
            "incremental_parameters": parameter_count}
```

- [ ] **Step 4: Verify all module tests, dry-runs, and repository state**

Run: `pytest modules/disaster_assessment/tests tests/test_training_package_archive_support.py -q`

Expected: PASS.

Run: `python -m modules.disaster_assessment.scripts.prepare_ebd_data --help`

Expected: exit code 0.

Run: `git status --short`

Expected: intended uncommitted EBD-only changes only; no commit and no push.
