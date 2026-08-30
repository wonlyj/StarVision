# Disaster Assessment xBD External Test Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add a reproducible, evaluation-only xBD pipeline for the frozen disaster head and LoRA on Mexico earthquake, Midwest flooding, and Nepal flooding.

**Architecture:** A focused xBD data module reads selected members from official test/hold archives, rasterizes xBD polygons, and emits portable 512-pixel RSCC-compatible crops. A separate runner performs all-sample evidence inference plus deterministic bilingual report sampling, while an external evaluator reports tile, original-image, event, damage, safety, and diversity metrics without touching Round 2 selection.

**Tech Stack:** Python 3.11+, Pillow, NumPy, PyTorch, pytest, Bash, JSON/JSONL, tar.gz.

---

### Task 1: xBD geometry and damage-mask primitives

**Files:**
- Create: `modules/disaster_assessment/src/xbd_external.py`
- Create: `modules/disaster_assessment/tests/test_xbd_external.py`

- [ ] **Step 1: Write failing WKT and rasterization tests**

```python
def test_rasterize_xbd_damage_uses_priority_and_ignore() -> None:
    features = [
        _feature("no-damage", "POLYGON ((0 0, 8 0, 8 8, 0 8, 0 0))"),
        _feature("destroyed", "POLYGON ((4 4, 12 4, 12 12, 4 12, 4 4))"),
        _feature("un-classified", "POLYGON ((12 12, 15 12, 15 15, 12 15, 12 12))"),
    ]
    mask = rasterize_damage_mask(features, size=(16, 16))
    assert mask[2, 2] == 1
    assert mask[6, 6] == 4
    assert mask[13, 13] == 255

def test_parse_wkt_supports_multipolygon() -> None:
    rings = parse_xbd_wkt(
        "MULTIPOLYGON (((0 0, 2 0, 2 2, 0 0)), ((4 4, 6 4, 6 6, 4 4)))"
    )
    assert len(rings) == 2
```

- [ ] **Step 2: Run the tests and confirm missing-module failure**

Run: `python -m pytest modules/disaster_assessment/tests/test_xbd_external.py -q`

Expected: collection fails because `modules.disaster_assessment.src.xbd_external` does not exist.

- [ ] **Step 3: Implement strict WKT parsing, label mapping, rasterization, cropping, hashing, and IDs**

```python
DAMAGE_SUBTYPE_TO_ID = {
    "no-damage": 1,
    "minor-damage": 2,
    "major-damage": 3,
    "destroyed": 4,
}
PART_BOXES = {
    "part1": (0, 0, 512, 512),
    "part2": (512, 0, 1024, 512),
    "part3": (0, 512, 512, 1024),
    "part4": (512, 512, 1024, 1024),
}

def rasterize_damage_mask(features: Sequence[Mapping[str, Any]], *, size: tuple[int, int]) -> np.ndarray:
    layers = np.zeros((size[1], size[0]), dtype=np.uint8)
    for subtype, class_id in (("no-damage", 1), ("minor-damage", 2), ("major-damage", 3), ("destroyed", 4)):
        _draw_matching_features(layers, features, subtype=subtype, value=class_id)
    _draw_unknown_features(layers, features, value=255)
    return layers
```

- [ ] **Step 4: Run focused tests**

Run: `python -m pytest modules/disaster_assessment/tests/test_xbd_external.py -q`

Expected: all Task 1 tests pass.

- [ ] **Step 5: Commit**

```bash
git add modules/disaster_assessment/src/xbd_external.py modules/disaster_assessment/tests/test_xbd_external.py
git commit -m "feat(disaster): add xBD geometry primitives"
```

### Task 2: Selective archive preparation and portable manifest

**Files:**
- Create: `modules/disaster_assessment/scripts/prepare_xbd_external.py`
- Modify: `modules/disaster_assessment/tests/test_xbd_external.py`
- Modify: `modules/disaster_assessment/src/data.py`
- Modify: `modules/disaster_assessment/tests/test_data.py`

- [ ] **Step 1: Add a synthetic tar.gz fixture and failing preparation tests**

```python
def test_prepare_xbd_external_emits_four_evaluation_only_parts(tmp_path: Path) -> None:
    archive_root = build_xbd_archive_fixture(tmp_path, split="test", event="mexico-earthquake")
    output = tmp_path / "prepared"
    assert prepare_main(["--archive-root", str(archive_root), "--output-dir", str(output)]) == 0
    rows = [json.loads(line) for line in (output / "manifest.jsonl").read_text().splitlines()]
    assert [row["part_id"] for row in rows] == ["part1", "part2", "part3", "part4"]
    assert all(row["evaluation_only"] is True for row in rows)
    assert all(not Path(row["image_t1"]).is_absolute() for row in rows)

def test_training_manifest_rejects_evaluation_only_record(tmp_path: Path) -> None:
    manifest = write_manifest(tmp_path, evaluation_only=True, split="train")
    with pytest.raises(ValueError, match="evaluation-only"):
        load_disaster_manifest(manifest, root=tmp_path)
```

- [ ] **Step 2: Confirm tests fail for missing CLI and guard**

Run: `python -m pytest modules/disaster_assessment/tests/test_xbd_external.py modules/disaster_assessment/tests/test_data.py -q`

Expected: failure for missing `prepare_xbd_external` and accepted evaluation-only train record.

- [ ] **Step 3: Implement archive member indexing and preparation**

```python
ALLOWED_ARCHIVES = (
    "test_images_labels_targets.tar.gz",
    "hold_images_labels_targets.tar.gz",
)
EVENT_TO_HAZARD = {
    "mexico-earthquake": "earthquake",
    "midwest-flooding": "flood",
    "nepal-flooding": "flood",
}

def prepare_archives(archive_root: Path, output_dir: Path) -> dict[str, Any]:
    pairs = index_selected_pairs(archive_root, archives=ALLOWED_ARCHIVES, events=EVENT_TO_HAZARD)
    records = materialize_rscc_crops(pairs, output_dir=output_dir)
    write_manifest(output_dir / "manifest.jsonl", records)
    audit = build_preparation_audit(pairs, records)
    atomic_json(output_dir / "audit.json", audit)
    return audit
```

The CLI validates that the destination is outside the repository, refuses missing/duplicate pairs, requires 1024×1024 aligned images, records archive and derived-file SHA256 values, and writes atomically.

- [ ] **Step 4: Add the training-side guard**

```python
evaluation_only = bool(value.get("evaluation_only", False))
if evaluation_only and split == "train":
    raise ValueError("evaluation-only records cannot enter training")
```

- [ ] **Step 5: Run focused tests and dry-run**

Run: `python -m pytest modules/disaster_assessment/tests/test_xbd_external.py modules/disaster_assessment/tests/test_data.py -q`

Run: `python -m modules.disaster_assessment.scripts.prepare_xbd_external --archive-root E:/xbd/xView2/data --output-dir E:/xbd/xView2/prepared --dry-run`

Expected: tests pass; dry-run lists only test/hold archives and the three allowed events without writing files.

- [ ] **Step 6: Commit**

```bash
git add modules/disaster_assessment/scripts/prepare_xbd_external.py modules/disaster_assessment/src/data.py modules/disaster_assessment/tests/test_xbd_external.py modules/disaster_assessment/tests/test_data.py
git commit -m "feat(disaster): prepare evaluation-only xBD data"
```

### Task 3: Evidence-only inference seam

**Files:**
- Modify: `modules/disaster_assessment/src/module.py`
- Modify: `modules/disaster_assessment/tests/test_module.py`

- [ ] **Step 1: Add a failing test proving evidence inference does not call report generation**

```python
def test_infer_evidence_skips_report_generation(real_module, monkeypatch) -> None:
    monkeypatch.setattr(real_module, "_generate_consistent_report", lambda *args, **kwargs: (_ for _ in ()).throw(AssertionError()))
    processed = real_module.preprocess(valid_inputs())
    result = real_module.infer_evidence(processed)
    assert "hazards" in result
    assert "damage_mask_png_base64" in result
    assert "report" not in result
```

- [ ] **Step 2: Run the focused test and confirm `infer_evidence` is absent**

Run: `python -m pytest modules/disaster_assessment/tests/test_module.py -q`

Expected: failure with missing `infer_evidence`.

- [ ] **Step 3: Refactor `infer` into evidence and report phases**

```python
def infer_evidence(self, processed_inputs: Mapping[str, Any]) -> Dict[str, Any]:
    """Return frozen-head evidence without invoking the language model."""
    return self._infer_evidence_payload(processed_inputs)

def infer(self, processed_inputs: Mapping[str, Any]) -> Dict[str, Any]:
    evidence = self._infer_evidence_payload(processed_inputs)
    return self._attach_report(evidence, processed_inputs)
```

Keep ordinary module output byte-compatible: `infer()` still generates, localizes, validates, and returns the required report and model identity.

- [ ] **Step 4: Run module tests**

Run: `python -m pytest modules/disaster_assessment/tests/test_module.py modules/disaster_assessment/tests/test_runtime.py -q`

Expected: all tests pass and existing output contract is unchanged.

- [ ] **Step 5: Commit**

```bash
git add modules/disaster_assessment/src/module.py modules/disaster_assessment/tests/test_module.py
git commit -m "refactor(disaster): expose evidence-only inference"
```

### Task 4: External batch inference and deterministic report sampling

**Files:**
- Create: `modules/disaster_assessment/scripts/xbd_external_test.py`
- Create: `modules/disaster_assessment/tests/test_xbd_external_test.py`

- [ ] **Step 1: Write failing fake-module tests**

```python
def test_report_sample_is_deterministic_and_zh_is_subset() -> None:
    rows = fixture_rows(events=3, samples_per_event=120)
    first = select_report_samples(rows, english_per_event=100, chinese_per_event=30)
    second = select_report_samples(list(reversed(rows)), english_per_event=100, chinese_per_event=30)
    assert first == second
    assert set(first["zh"]) <= set(first["en"])

def test_external_prediction_uses_evidence_for_all_and_reports_for_sample(tmp_path: Path) -> None:
    outputs = run_external_predictions(records(), module=FakeModule(), output_dir=tmp_path)
    assert len(outputs["head"]["samples"]) == 8
    assert len(outputs["report_en"]["samples"]) == 2
```

- [ ] **Step 2: Confirm missing-runner failure**

Run: `python -m pytest modules/disaster_assessment/tests/test_xbd_external_test.py -q`

Expected: collection fails because the runner module is missing.

- [ ] **Step 3: Implement frozen-model validation, all-sample evidence inference, sampled reports, and resources**

```python
def deterministic_rank(sample_id: str) -> str:
    return hashlib.sha256(sample_id.encode("utf-8")).hexdigest()

def select_report_samples(records, *, english_per_event: int, chinese_per_event: int):
    grouped = group_by_event(records)
    english = [row for event in sorted(grouped) for row in sorted(grouped[event], key=lambda row: deterministic_rank(row.sample_id))[:english_per_event]]
    english_ids = {row.sample_id for row in english}
    chinese = [row for row in english if row.sample_id in select_first_by_event(english, chinese_per_event)]
    return {"en": english, "zh": chinese}
```

The production CLI loads exactly one Qwen base, one frozen head checkpoint, and one LoRA; verifies deployment identities; uses `torch.inference_mode`; saves masks outside the repository; and never imports training entry points.

- [ ] **Step 4: Run tests and CLI dry-run**

Run: `python -m pytest modules/disaster_assessment/tests/test_xbd_external_test.py -q`

Run: `python -m modules.disaster_assessment.scripts.xbd_external_test --manifest E:/xbd/xView2/prepared/manifest.jsonl --data-root E:/xbd/xView2/prepared --round2-output D:/StarVision-runs/disaster-assessment-natural-captions --base-model D:/models/Qwen2-VL-2B-Instruct --output-dir D:/StarVision-runs/disaster-assessment-xbd-external --dry-run`

Expected: tests pass; dry-run declares head, English report, Chinese report, masks, and resource outputs.

- [ ] **Step 5: Commit**

```bash
git add modules/disaster_assessment/scripts/xbd_external_test.py modules/disaster_assessment/tests/test_xbd_external_test.py
git commit -m "feat(disaster): run frozen xBD external inference"
```

### Task 5: Ignore-aware damage, original-image aggregation, and report diversity metrics

**Files:**
- Modify: `modules/disaster_assessment/src/metrics.py`
- Modify: `modules/disaster_assessment/tests/test_metrics.py`
- Create: `modules/disaster_assessment/scripts/evaluate_xbd_external.py`
- Create: `modules/disaster_assessment/tests/test_evaluate_xbd_external.py`

- [ ] **Step 1: Write failing metric tests**

```python
def test_multiclass_metrics_ignore_255() -> None:
    reference = {"a": np.array([[1, 255], [4, 0]], dtype=np.uint8)}
    prediction = {"a": np.array([[1, 4], [4, 0]], dtype=np.uint8)}
    metrics = multiclass_segmentation_metrics(reference, prediction, labels=DAMAGE_LABELS, ignore_index=255)
    assert metrics["ignored_pixels"] == 1
    assert metrics["valid_pixels"] == 3

def test_stitch_parts_restores_1024_mask() -> None:
    stitched = stitch_damage_parts({part: np.full((512, 512), index, dtype=np.uint8) for index, part in enumerate(PART_BOXES, 1)})
    assert stitched.shape == (1024, 1024)
    assert stitched[800, 800] == 4
```

- [ ] **Step 2: Run focused tests and confirm API failures**

Run: `python -m pytest modules/disaster_assessment/tests/test_metrics.py modules/disaster_assessment/tests/test_evaluate_xbd_external.py -q`

Expected: failure because `ignore_index`, stitching, and evaluator are absent.

- [ ] **Step 3: Add optional ignore support without changing existing official-test results**

```python
valid = np.ones(reference.shape, dtype=bool)
if ignore_index is not None:
    valid &= reference != ignore_index
reference_valid = reference[valid]
prediction_valid = prediction[valid]
```

Return `valid_pixels` and `ignored_pixels`; when `ignore_index=None`, retain the current strict index validation and metric values.

- [ ] **Step 4: Implement external evaluator**

The evaluator validates dataset/model identities, aligns every sample, computes tile and stitched-original classification/damage metrics, reports per-event results, and computes language pass, fact consistency, forbidden claims, unique-report ratio, Distinct-1/2, repeated-sentence rate, and template-copy rate for each report language.

- [ ] **Step 5: Run metric/evaluator tests**

Run: `python -m pytest modules/disaster_assessment/tests/test_metrics.py modules/disaster_assessment/tests/test_evaluate_xbd_external.py -q`

Expected: all tests pass and the existing metric suite is unchanged.

- [ ] **Step 6: Commit**

```bash
git add modules/disaster_assessment/src/metrics.py modules/disaster_assessment/tests/test_metrics.py modules/disaster_assessment/scripts/evaluate_xbd_external.py modules/disaster_assessment/tests/test_evaluate_xbd_external.py
git commit -m "feat(disaster): evaluate xBD external generalization"
```

### Task 6: Standalone execution package and documentation

**Files:**
- Create: `docs/training-execution/disaster-assessment-xbd-external/README.md`
- Create: `docs/training-execution/disaster-assessment-xbd-external/run_xbd_external.sh`
- Create: `docs/training-execution/disaster-assessment-xbd-external/external-test.yaml`
- Modify: `docs/modules/disaster-assessment.md`
- Modify: `docs/schemas/disaster-assessment.md`
- Modify: `.gitattributes`
- Create: `modules/disaster_assessment/tests/test_xbd_external_package.py`

- [ ] **Step 1: Write failing package contract tests**

```python
def test_xbd_external_runner_is_evaluation_only() -> None:
    script = RUNNER.read_text(encoding="utf-8")
    assert "prepare-xbd" in script and "external-test" in script
    assert "test_images_labels_targets.tar.gz" in README.read_text(encoding="utf-8")
    assert "hold_images_labels_targets.tar.gz" in README.read_text(encoding="utf-8")
    for forbidden in ("train.py", "optimizer", "APPROVAL_ROOT", "LICENSE_APPROVAL_FILE", "git push"):
        assert forbidden not in script
```

- [ ] **Step 2: Confirm package tests fail**

Run: `python -m pytest modules/disaster_assessment/tests/test_xbd_external_package.py -q`

Expected: failure because the package is absent.

- [ ] **Step 3: Add two-stage runner and frozen configuration**

The shell runner supports `prepare-xbd`, `external-test`, and `evaluate`; requires `XBD_ARCHIVE_ROOT`, `XBD_PREPARED_ROOT`, `BASE_MODEL`, `ROUND2_OUTPUT_DIR`, and `XBD_RUN_OUTPUT_DIR`; refuses repository-contained outputs; and never runs training or writes into Round 2.

- [ ] **Step 4: Update model/schema documentation**

Document the three-event scope, test/hold-only policy, 512 crop plus 1024 stitch metrics, 255 ignore semantics, sampled bilingual reporting, lack of xBD official captions, and the fact that xBD does not enable `affected_area` output.

- [ ] **Step 5: Run package and documentation tests**

Run: `python -m pytest modules/disaster_assessment/tests/test_xbd_external_package.py modules/disaster_assessment/tests/test_schema.py modules/disaster_assessment/tests/test_training_package.py -q`

Expected: all tests pass; the immutable Round 2 identity test still passes unchanged.

- [ ] **Step 6: Commit**

```bash
git add .gitattributes docs/training-execution/disaster-assessment-xbd-external docs/modules/disaster-assessment.md docs/schemas/disaster-assessment.md modules/disaster_assessment/tests/test_xbd_external_package.py
git commit -m "docs(disaster): add xBD external execution package"
```

### Task 7: Regression, real archive audit, and branch delivery

**Files:**
- Modify only if a regression reveals a defect in files introduced by Tasks 1–6.

- [ ] **Step 1: Run static and focused verification**

Run: `python -m compileall -q modules/disaster_assessment`

Run: `python -m pytest modules/disaster_assessment/tests -q`

Expected: compilation succeeds and the complete disaster module test suite passes.

- [ ] **Step 2: Run repository regression tests required by the module contract**

Run: `python -m pytest tests/test_schema_validation.py tests/test_module_registry.py tests/test_worker_artifacts.py -q`

Expected: all available contract tests pass; if a named file is absent, use `rg --files tests` to select its current equivalent and record the exact command.

- [ ] **Step 3: Run the real xBD preparation audit outside the repository**

Run: `bash docs/training-execution/disaster-assessment-xbd-external/run_xbd_external.sh prepare-xbd`

Expected: audit contains only `test`/`hold`, only the three allowed events, no missing/duplicate pair, four crops per accepted original pair, and no output path inside the repository.

- [ ] **Step 4: Verify Git scope**

Run: `git diff --check && git status --short && git log -7 --oneline`

Expected: no whitespace errors, no generated xBD data or model artifacts tracked, and all commits are on `codex/disaster-assessment-mllm`.

- [ ] **Step 5: Push only the current feature branch**

Run: `git push --force-with-lease origin codex/disaster-assessment-mllm`

Expected: remote feature branch updates; `main` is not checked out, merged, or pushed.
