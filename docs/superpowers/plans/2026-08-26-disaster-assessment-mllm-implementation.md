# Disaster Assessment MLLM Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add a ninth StarVision module, `disaster_assessment`, that shares the process-wide Qwen visual backbone, learns dual-temporal disaster features, produces classification and segmentation evidence, and generates an evidence-grounded bilingual report through a disaster LoRA.

**Architecture:** `SharedVisionEncoder.encode_pair()` supplies frozen Qwen spatial tokens to a lightweight `TemporalDisasterAdapter`, a multi-label hazard head, and two token-grid segmentation heads. The same process-wide Qwen base then activates only the `disaster_assessment` LoRA and generates a report from the original image pair plus serialized head evidence; the module never calls another task module and never loads another Qwen instance.

**Tech Stack:** Python 3.12, PyTorch, Transformers/Qwen2-VL, PEFT/QLoRA, Pillow, NumPy, jsonschema, PyYAML, pytest, FastAPI/Pydantic backend, React 18, TypeScript, Vitest.

---

## Delivery rules

- Execute only on local branch `codex/disaster-assessment-mllm`.
- Do not push, merge, rebase onto, or otherwise mutate remote `main` without explicit user approval.
- Follow red-green-refactor for every production behavior.
- Keep real weights, token caches, datasets, predictions, masks, and training outputs outside Git.
- Use project-relative configuration paths only.
- Keep mock mode explicit and deterministic; missing production artifacts are errors.
- Commit after each task with the exact local commit message shown below.
- Stop at the R0 data/license gate if pixel supervision or redistribution rights are not proven.

## File responsibility map

### New module files

| File | Responsibility |
| --- | --- |
| `modules/disaster_assessment/src/data.py` | Versioned hazard/damage label maps, manifest records, event-level split validation |
| `modules/disaster_assessment/src/model.py` | Temporal adapter, classification/evidence heads, checkpoint save/load and identity validation |
| `modules/disaster_assessment/src/utils.py` | Pair inspection, mask encoding/statistics, evidence serialization, report parsing/localization guards |
| `modules/disaster_assessment/src/module.py` | `BaseModule` lifecycle, shared Qwen sessions, head inference, LoRA report generation, schema payload |
| `modules/disaster_assessment/src/training.py` | Cached-token dataset, masked multi-task loss, one-epoch head training primitives |
| `modules/disaster_assessment/src/metrics.py` | Classification, affected-area, damage, calibration and report-consistency metrics |
| `modules/disaster_assessment/scripts/prepare_data.py` | R0 manifest audit and event-safe split generation |
| `modules/disaster_assessment/scripts/train.py` | `heads` and `lora` stage CLI with real execution and `--dry-run` |
| `modules/disaster_assessment/scripts/evaluate.py` | Strict prediction/reference evaluation and resource-report CLI |
| `modules/disaster_assessment/configs/default.yaml` | Runtime defaults only |
| `modules/disaster_assessment/configs/eval.yaml` | Frozen evaluation metrics, thresholds and split identity |
| `modules/disaster_assessment/tests/*` | Module-owned schema, model, data, runtime, script and metric tests |

### Existing integration files

| File group | Change |
| --- | --- |
| `modules/__init__.py`, `configs/default.yaml`, `configs/loader.py` | Register and configure the ninth module while injecting the shared MLLM into its vision encoder |
| `backend/domain/module_catalog.py` | Publish temporal asset roles, optional parameters and three result Artifact kinds |
| `backend/worker/{fake_executor,real_executor,result_adapter}.py` | Deterministic fake payload, deployment-artifact validation, Base64 externalization and summary |
| `frontend/src/lib/{module-contract,home-task,result-presentation}.ts` | Add the module, temporal form, result mapping and hazard/evidence presentation |
| `frontend/src/components/{DashboardChrome,TaskArtboard,EvidencePreview,ResultWorkbench}.tsx` | Add navigation and the two-input/three-output disaster result experience |
| `backend/openapi-v1.json` and tests | Freeze the public ninth-module API |
| Current READMEs/checklists | Replace current eight-module statements with nine-module statements; do not rewrite historical specs/plans |

## Task 1: Freeze the public module contract and deterministic mock

**Files:**
- Create: `modules/disaster_assessment/__init__.py`
- Create: `modules/disaster_assessment/src/__init__.py`
- Create: `modules/disaster_assessment/src/data.py`
- Create: `modules/disaster_assessment/src/module.py`
- Create: `modules/disaster_assessment/tests/__init__.py`
- Create: `modules/disaster_assessment/tests/fixtures/before.ppm`
- Create: `modules/disaster_assessment/tests/fixtures/after.ppm`
- Create: `modules/disaster_assessment/tests/fixtures/smoke_input.json`
- Create: `modules/disaster_assessment/tests/test_schema.py`
- Create: `modules/disaster_assessment/tests/test_module.py`
- Create: `docs/schemas/disaster-assessment.md`
- Create: `docs/modules/disaster-assessment.md`

- [ ] **Step 1: Write failing schema and mock tests**

```python
# modules/disaster_assessment/tests/test_schema.py
from jsonschema import Draft7Validator

from modules.disaster_assessment.src.module import DisasterAssessmentModule


def test_input_schema_requires_an_aligned_temporal_pair():
    schema = DisasterAssessmentModule.input_schema
    assert schema["required"] == ["image_t1", "image_t2"]
    assert schema["additionalProperties"] is False
    Draft7Validator.check_schema(schema)


def test_success_schema_requires_classification_masks_and_report():
    schema = DisasterAssessmentModule.output_schema
    Draft7Validator.check_schema(schema)
    required = set(schema["allOf"][0]["then"]["required"])
    assert {
        "primary_hazard", "hazard_confidence", "hazards",
        "affected_mask_png_base64", "damage_mask_png_base64",
        "overlay_png_base64", "report", "language",
        "taxonomy_id", "label_map_id", "model_identity",
    } <= required
```

```python
# modules/disaster_assessment/tests/test_module.py
from pathlib import Path

from PIL import Image

from modules.disaster_assessment.src.module import DisasterAssessmentModule


def test_explicit_mock_is_deterministic(tmp_path: Path):
    before = tmp_path / "before.png"
    after = tmp_path / "after.png"
    Image.new("RGB", (32, 32), "navy").save(before)
    Image.new("RGB", (32, 32), "blue").save(after)
    module = DisasterAssessmentModule({"mock_mode": True, "device": "cpu"})
    inputs = {"image_t1": str(before), "image_t2": str(after), "language": "zh"}
    first = module(inputs)
    second = module(inputs)
    for key in ("primary_hazard", "hazards", "affected_ratio", "report"):
        assert first[key] == second[key]
    assert first["status"] == "success"
    assert first["language"] == "zh"
```

- [ ] **Step 2: Run the tests and verify import failure**

Run: `python -m pytest modules/disaster_assessment/tests/test_schema.py modules/disaster_assessment/tests/test_module.py -q`

Expected: FAIL during collection with `ModuleNotFoundError: No module named 'modules.disaster_assessment'`.

- [ ] **Step 3: Add versioned label identities and the minimal mock module**

```python
# modules/disaster_assessment/src/data.py
HAZARD_TAXONOMY_ID = "starvision-disaster-hazards-v1"
DAMAGE_LABEL_MAP_ID = "xbd-building-damage-5class-v1"
HAZARD_LABELS = (
    "flood", "wildfire", "earthquake", "storm",
    "volcanic_eruption", "tsunami",
    "no_material_disaster_change", "other_or_unknown",
)
DAMAGE_LABELS = (
    "background", "no_visible_damage", "minor_damage",
    "major_damage", "destroyed",
)
```

Implement `DisasterAssessmentModule` with these exact class facts:

```python
class DisasterAssessmentModule(BaseModule):
    module_name = "disaster_assessment"
    description = "识别双时相灾害影响，输出灾种、空间证据和证据约束报告"
    version = "0.1.0"
    supported_datasets = ["RSCC", "xBD"]
    weight_files = {
        "heads": "weights/disaster_heads.pth",
        "adapter": "weights/lora_adapter",
    }

    def _load_model(self):
        self.mock_mode = bool(self.config.get("mock_mode", False))
        if not self.mock_mode:
            raise RuntimeError("disaster_assessment production artifacts are not loaded")
        return _DeterministicMockDisasterModel()
```

The mock's `predict(width, height, language)` must create deterministic index masks, three valid PNG Base64 strings, `primary_hazard="flood"`, a confidence of `0.9`, a complete `hazards` list, class statistics, a language-matching report, warnings, and fixed mock model identities. Do not read network state or random generators. Add two 2x2 ASCII PPM fixtures and a `smoke_input.json` containing project-relative `image_t1`/`image_t2` paths plus `language="zh"`; these files are reused by acceptance commands.

- [ ] **Step 4: Write the two contract documents from the same field names**

`docs/schemas/disaster-assessment.md` must contain the full Draft-07 input/output schemas and describe the three lossless/preview images. `docs/modules/disaster-assessment.md` must state the shared-Qwen architecture, aligned-pair precondition, coarse-evidence limitation, datasets, metrics, real/mock boundary and artifact conversion.

- [ ] **Step 5: Run schema and mock tests**

Run: `python -m pytest modules/disaster_assessment/tests/test_schema.py modules/disaster_assessment/tests/test_module.py -q`

Expected: PASS, with no CUDA/model download.

- [ ] **Step 6: Commit locally**

```bash
git add modules/disaster_assessment docs/schemas/disaster-assessment.md docs/modules/disaster-assessment.md
git commit -m "feat(disaster-assessment): define module contract"
```

## Task 2: Implement the temporal adapter and evidence heads

**Files:**
- Create: `modules/disaster_assessment/src/model.py`
- Create: `modules/disaster_assessment/tests/test_model.py`
- Modify: `modules/disaster_assessment/src/__init__.py`

- [ ] **Step 1: Write failing tensor-shape and checkpoint-identity tests**

```python
import torch

from modules.disaster_assessment.src.model import (
    DisasterEvidenceHeads,
    TemporalDisasterAdapter,
    load_disaster_checkpoint,
    save_disaster_checkpoint,
)


def test_temporal_adapter_preserves_the_qwen_grid_and_pools_queries():
    adapter = TemporalDisasterAdapter(32, hidden_dim=16, num_heads=4, num_queries=3)
    output = adapter(torch.randn(2, 20, 32), torch.randn(2, 20, 32))
    assert output["spatial_tokens"].shape == (2, 20, 16)
    assert output["global_tokens"].shape == (2, 3, 16)


def test_heads_return_multilabel_and_two_original_size_logits():
    heads = DisasterEvidenceHeads(16, num_hazards=8, num_damage_classes=5)
    output = heads(
        spatial_tokens=torch.randn(2, 20, 16),
        global_tokens=torch.randn(2, 3, 16),
        grid_size=(4, 5),
        output_size=(64, 80),
    )
    assert output["hazard_logits"].shape == (2, 8)
    assert output["affected_logits"].shape == (2, 2, 64, 80)
    assert output["damage_logits"].shape == (2, 5, 64, 80)
```

- [ ] **Step 2: Run the tests and verify missing symbols**

Run: `python -m pytest modules/disaster_assessment/tests/test_model.py -q`

Expected: FAIL because `modules.disaster_assessment.src.model` is absent.

- [ ] **Step 3: Implement `TemporalDisasterAdapter`**

Use the following forward contract exactly:

```python
def forward(self, features_t1: torch.Tensor, features_t2: torch.Tensor) -> dict[str, torch.Tensor]:
    if features_t1.shape != features_t2.shape or features_t1.ndim != 3:
        raise ValueError("temporal features must share [batch, tokens, dim]")
    h1 = self.input_projection(self.input_norm(features_t1))
    h2 = self.input_projection(self.input_norm(features_t2))
    read_after, _ = self.cross_attention(h1, h2, h2, need_weights=False)
    read_before, _ = self.cross_attention(h2, h1, h1, need_weights=False)
    fused = torch.cat((h1, h2, h2 - h1, torch.abs(h2 - h1), read_after, read_before), dim=-1)
    spatial = self.output_norm(self.fusion(fused))
    queries = self.queries.unsqueeze(0).expand(spatial.shape[0], -1, -1)
    global_tokens, _ = self.query_attention(queries, spatial, spatial, need_weights=False)
    return {"spatial_tokens": spatial, "global_tokens": global_tokens}
```

Validate that `hidden_dim % num_heads == 0`, use `batch_first=True`, and keep all dropout values configurable with a deterministic default of `0.0` for tests.

- [ ] **Step 4: Implement `DisasterEvidenceHeads` and checkpoint I/O**

The classification branch must mean-pool global query tokens and emit raw logits. The two evidence decoders must reshape `[B,T,D]` using `grid_size`, use separate 1x1 convolutional decoders, and bilinearly interpolate logits to `output_size`.

`save_disaster_checkpoint()` must write one bundle containing:

```python
{
    "format_version": 1,
    "architecture": "qwen_temporal_disaster_heads_v1",
    "feature_dim": adapter.feature_dim,
    "hidden_dim": adapter.hidden_dim,
    "num_heads": adapter.num_heads,
    "num_queries": adapter.num_queries,
    "hazard_labels": list(hazard_labels),
    "damage_labels": list(damage_labels),
    "taxonomy_id": taxonomy_id,
    "label_map_id": label_map_id,
    "adapter_state_dict": adapter.state_dict(),
    "heads_state_dict": heads.state_dict(),
}
```

`load_disaster_checkpoint()` must reject a wrong architecture, empty label lists, duplicate labels and inconsistent state dictionaries before returning `(adapter, heads, metadata)`.

- [ ] **Step 5: Run model tests**

Run: `python -m pytest modules/disaster_assessment/tests/test_model.py -q`

Expected: PASS on CPU.

- [ ] **Step 6: Commit locally**

```bash
git add modules/disaster_assessment/src/model.py modules/disaster_assessment/src/__init__.py modules/disaster_assessment/tests/test_model.py
git commit -m "feat(disaster-assessment): add temporal evidence heads"
```

## Task 3: Implement pair validation, evidence serialization and mask products

**Files:**
- Create: `modules/disaster_assessment/src/utils.py`
- Create: `modules/disaster_assessment/tests/test_utils.py`

- [ ] **Step 1: Write failing utility tests**

```python
def test_pair_inspection_rejects_different_dimensions(tmp_path):
    before = tmp_path / "before.png"
    after = tmp_path / "after.png"
    Image.new("RGB", (32, 32)).save(before)
    Image.new("RGB", (64, 32)).save(after)
    with pytest.raises(ValueError, match="same dimensions"):
        inspect_aligned_pair(str(before), str(after))


def test_evidence_prompt_contains_only_head_facts():
    prompt = build_evidence_prompt(
        primary_hazard="flood",
        hazard_confidence=0.8,
        affected_ratio=0.25,
        damage_classes=[{"label": "destroyed", "pixel_count": 10, "ratio": 0.01}],
        quality_warnings=["coarse_spatial_evidence"],
        detailed=True,
    )
    assert "flood" in prompt
    assert "0.250000" in prompt
    assert "casualt" not in prompt.lower()
    assert "economic" not in prompt.lower()
```

- [ ] **Step 2: Run the tests and verify missing utilities**

Run: `python -m pytest modules/disaster_assessment/tests/test_utils.py -q`

Expected: FAIL on imports from `modules.disaster_assessment.src.utils`.

- [ ] **Step 3: Implement strict pair inspection**

`inspect_aligned_pair(image_t1, image_t2)` must EXIF-transpose, convert to RGB, require equal positive dimensions, and return copied PIL images plus `(width, height)`. It must not resample either image. Add an optional normalized mean-absolute-difference quality score used only as a warning signal, not as a semantic prediction.

- [ ] **Step 4: Implement deterministic postprocessing helpers**

Add these exact functions and return types:

```python
def probabilities_from_logits(logits: torch.Tensor) -> list[float]:
    values = torch.sigmoid(logits.detach().float()).squeeze(0).cpu().tolist()
    if not isinstance(values, list):
        raise ValueError("hazard logits must contain at least one class")
    return [float(value) for value in values]


def select_hazards(
    labels: Sequence[str],
    probabilities: Sequence[float],
    threshold: float,
) -> tuple[str, float, list[dict[str, Any]]]:
    if len(labels) != len(probabilities) or not labels:
        raise ValueError("hazard labels and probabilities must align")
    rows = [
        {"label": label, "confidence": round(float(score), 6), "detected": score >= threshold}
        for label, score in zip(labels, probabilities)
    ]
    best_index = max(range(len(rows)), key=lambda index: rows[index]["confidence"])
    best = rows[best_index]
    primary = best["label"] if best["confidence"] >= threshold else "other_or_unknown"
    return primary, float(best["confidence"]), rows


def class_statistics(mask: np.ndarray, labels: Sequence[str]) -> list[dict[str, Any]]:
    if mask.ndim != 2 or mask.size == 0:
        raise ValueError("class mask must be a non-empty 2D array")
    total = int(mask.size)
    return [
        {
            "class_id": class_id,
            "label": label,
            "pixel_count": int(np.count_nonzero(mask == class_id)),
            "ratio": round(float(np.count_nonzero(mask == class_id)) / total, 8),
        }
        for class_id, label in enumerate(labels)
    ]


def _png_base64(image: Image.Image) -> str:
    buffer = io.BytesIO()
    image.save(buffer, format="PNG", optimize=True)
    return base64.b64encode(buffer.getvalue()).decode("ascii")


def render_disaster_masks(
    image_t2: Image.Image,
    affected: np.ndarray,
    damage: np.ndarray,
) -> dict[str, str]:
    if affected.shape != damage.shape or affected.shape != (image_t2.height, image_t2.width):
        raise ValueError("evidence masks must match the post-event image")
    affected_image = Image.fromarray(affected.astype(np.uint8), mode="L")
    damage_image = Image.fromarray(damage.astype(np.uint8), mode="L")
    palette = np.asarray(
        [[0, 0, 0], [70, 180, 255], [70, 220, 120], [255, 220, 70], [255, 140, 40], [220, 45, 45]],
        dtype=np.uint8,
    )
    preview = Image.fromarray(palette[np.clip(damage, 0, len(palette) - 1)], mode="RGB")
    overlay = Image.blend(image_t2.convert("RGB"), preview, 0.45)
    return {
        "affected_mask_png_base64": _png_base64(affected_image),
        "damage_mask_png_base64": _png_base64(damage_image),
        "overlay_png_base64": _png_base64(overlay),
    }


def build_evidence_prompt(
    *,
    primary_hazard: str,
    hazard_confidence: float,
    affected_ratio: float,
    damage_classes: list[dict[str, Any]],
    quality_warnings: list[str],
    detailed: bool,
) -> str:
    evidence = {
        "primary_hazard": primary_hazard,
        "hazard_confidence": round(hazard_confidence, 6),
        "affected_ratio": round(affected_ratio, 6),
        "damage_classes": damage_classes,
        "quality_warnings": quality_warnings,
    }
    report_instruction = "Write a detailed report." if detailed else "Write a concise report."
    return (
        "Use only the following model-head evidence:\n"
        + json.dumps(evidence, ensure_ascii=False, sort_keys=True)
        + "\n"
        + report_instruction
        + " Do not infer casualties, economic loss, event magnitude, or a certain external cause."
    )


def ensure_report_language(report: str, language: str, handle: Any) -> str:
    text = report.strip()
    if not text:
        raise ValueError("disaster report must not be empty")
    if language not in {"zh", "en"}:
        raise ValueError("language must be zh or en")
    return localize_generated_text(text, language, handle)
```

`select_hazards` must select `other_or_unknown` when no probability reaches the request threshold. `render_disaster_masks` must return lossless affected/damage index PNGs plus an RGB overlay. `build_evidence_prompt` must use a stable JSON block and explicitly forbid casualty, economic-loss and causal certainty claims.

- [ ] **Step 5: Run utility tests**

Run: `python -m pytest modules/disaster_assessment/tests/test_utils.py -q`

Expected: PASS.

- [ ] **Step 6: Commit locally**

```bash
git add modules/disaster_assessment/src/utils.py modules/disaster_assessment/tests/test_utils.py
git commit -m "feat(disaster-assessment): add evidence utilities"
```

## Task 4: Integrate the shared Qwen backbone and disaster LoRA

**Files:**
- Modify: `modules/disaster_assessment/src/module.py`
- Create: `modules/disaster_assessment/tests/test_runtime.py`
- Modify: `modules/disaster_assessment/tests/test_module.py`
- Modify: `tests/test_mllm_runtime.py`

- [ ] **Step 1: Write failing production-runtime tests with fakes**

```python
def test_production_uses_shared_encoder_and_named_lora(monkeypatch, head_checkpoint, image_pair):
    calls = {"pairs": 0, "adapter": None, "generated": 0}

    class FakeEncoder:
        def __init__(self, config):
            assert "shared_mllm" in config
        def encode_pair(self, image_t1, image_t2):
            calls["pairs"] += 1
            return fake_pair_tokens(feature_dim=32, grid_size=(4, 5))

    class FakeHandle:
        processor = FakeDualImageProcessor()
        def generate(self, **kwargs):
            calls["generated"] += 1
            return "Visible flooding affects part of the mapped area."

    def fake_handle(config, *, adapter_name, adapter_path):
        calls["adapter"] = adapter_name
        return FakeHandle()

    monkeypatch.setattr(module_source, "SharedVisionEncoder", FakeEncoder)
    monkeypatch.setattr(module_source, "get_shared_mllm_handle", fake_handle)
    module = DisasterAssessmentModule(production_config(head_checkpoint))
    result = module({**image_pair, "language": "en"})
    assert result["status"] == "success"
    assert calls == {"pairs": 1, "adapter": "disaster_assessment", "generated": 1}
```

Add a second test that points `checkpoint` or `adapter_path` at a missing path and asserts initialization returns/raises a production error rather than constructing the mock.

Add a process-wide regression test in `tests/test_mllm_runtime.py` that obtains a base visual session and a named disaster LoRA handle from the same normalized `shared_mllm` configuration, then asserts the fake backend's base-model load counter is exactly one. Adapter activation may change; base ownership may not.

- [ ] **Step 2: Run runtime tests and verify the production path fails**

Run: `python -m pytest modules/disaster_assessment/tests/test_runtime.py -q`

Expected: FAIL because the minimal module still rejects non-mock mode.

- [ ] **Step 3: Replace the temporary production rejection with real lazy loading**

Use this ownership split:

```python
def _load_model(self):
    self.mock_mode = bool(self.config.get("mock_mode", False))
    if self.mock_mode:
        self.vision_encoder = None
        self.report_handle = None
        return _DeterministicMockDisasterModel()
    checkpoint = self._resolve_path(self.config.get("checkpoint", self.weight_files["heads"]))
    adapter_path = self._resolve_path(self.config.get("adapter_path", self.weight_files["adapter"]))
    if not checkpoint.is_file():
        raise FileNotFoundError(f"Disaster head checkpoint not found: {checkpoint}")
    if not adapter_path.is_dir():
        raise FileNotFoundError(f"Disaster LoRA adapter not found: {adapter_path}")
    adapter, heads, metadata = load_disaster_checkpoint(checkpoint)
    self.checkpoint_metadata = metadata
    self.vision_encoder = SharedVisionEncoder(self._vision_encoder_config())
    self.report_handle = get_shared_mllm_handle(
        self.config,
        adapter_name=str(self.config.get("adapter_name", self.module_name)),
        adapter_path=str(adapter_path),
    )
    return torch.nn.ModuleDict({"temporal_adapter": adapter, "heads": heads}).eval()
```

`_vision_encoder_config()` must copy `vision_encoder` and inject the already-normalized `shared_mllm` mapping. Move only the adapter/head bundle to the configured device/dtype; never call `from_pretrained` in this module.

- [ ] **Step 4: Implement production inference in two serialized phases**

The first phase calls `self.vision_encoder.encode_pair()` and runs adapter/heads under `torch.inference_mode()`. Convert logits to CPU masks and structured evidence. The second phase renders a two-image Qwen chat prompt with the evidence block and calls `generate_with_model(self.report_handle, model_inputs, fallback_device=self.device)`.

Before calling the temporal adapter, convert each encoder tensor from `[tokens, feature_dim]` to `[1, tokens, feature_dim]`. Use the encoded `grid_size` and `(height, width)` from the validated pair. `_runtime_dtype()` must use FP32 on CPU and allow FP32/FP16/BF16 on CUDA; unsupported precision values are explicit errors.

The report prompt must contain these ordered sections:

```text
1. Primary assessment
2. Visible impact evidence
3. Spatial evidence and damage distribution
4. Uncertainty and limitations
```

Do not inject arbitrary `inputs_embeds`. Use the existing Qwen processor/chat-template path and decode only newly generated tokens, matching `change_captioning` behavior.

- [ ] **Step 5: Implement canonical postprocessing**

Return exactly the schema fields from Task 1, derive `affected_ratio` from the binary index mask, derive `damage_classes` from the damage mask, localize the report to the requested `language`, and include these fixed warnings when applicable:

- `low_hazard_confidence`
- `suspected_pair_misalignment`
- `coarse_spatial_evidence`
- `out_of_taxonomy`

- [ ] **Step 6: Run all module runtime tests**

Run: `python -m pytest modules/disaster_assessment/tests/test_module.py modules/disaster_assessment/tests/test_runtime.py -q`

Expected: PASS without loading a real Qwen because all production dependencies are faked.

- [ ] **Step 7: Commit locally**

```bash
git add modules/disaster_assessment/src/module.py modules/disaster_assessment/tests/test_module.py modules/disaster_assessment/tests/test_runtime.py tests/test_mllm_runtime.py
git commit -m "feat(disaster-assessment): integrate shared Qwen runtime"
```

## Task 5: Register and configure the module

**Files:**
- Modify: `modules/__init__.py`
- Modify: `configs/default.yaml`
- Modify: `configs/loader.py`
- Modify: `.gitignore`
- Create: `modules/disaster_assessment/configs/default.yaml`
- Create: `modules/disaster_assessment/configs/eval.yaml`
- Create: `modules/disaster_assessment/weights/.gitkeep`
- Create: `modules/disaster_assessment/outputs/.gitkeep`
- Modify: `tests/test_module_registration.py`
- Modify: `tests/test_config_loader.py`

- [ ] **Step 1: Write failing registration/config tests**

```python
def test_disaster_assessment_is_discoverable():
    assert MODULE_SPECS["disaster_assessment"] == (
        "modules.disaster_assessment.src.module",
        "DisasterAssessmentModule",
    )


def test_disaster_config_receives_the_same_shared_mllm_mapping():
    config = load_config()
    modules = build_module_configs(config)
    disaster = modules["disaster_assessment"]
    assert disaster["shared_mllm"] == disaster["vision_encoder"]["shared_mllm"]
    assert disaster["vision_encoder"]["type"] == "shared_mllm"
```

- [ ] **Step 2: Run the tests and verify the module is absent**

Run: `python -m pytest tests/test_module_registration.py tests/test_config_loader.py -q`

Expected: FAIL on the missing `MODULE_SPECS` key and missing config section.

- [ ] **Step 3: Add registration and global defaults**

Add to `MODULE_SPECS`:

```python
"disaster_assessment": (
    "modules.disaster_assessment.src.module",
    "DisasterAssessmentModule",
),
```

Add this global module configuration:

```yaml
  disaster_assessment:
    enabled: true
    mock_mode: false
    checkpoint: "modules/disaster_assessment/weights/disaster_heads.pth"
    adapter_name: "disaster_assessment"
    adapter_path: "modules/disaster_assessment/weights/lora_adapter"
    device: "cuda:0"
    precision: "bf16"
    confidence_threshold: 0.5
    detailed: true
    max_report_tokens: 256
    vision_encoder:
      type: "shared_mllm"
      feature_dim: 1024
      projection: "adaptive_avg_pool"
```

Add evaluation metrics `macro_f1`, `ece`, `affected_miou`, `affected_dice`, `damage_macro_f1`, `damage_miou`, `fact_consistency`, and `forbidden_claim_rate`.

- [ ] **Step 4: Generalize shared vision config injection**

Change the loader condition from `module_name == "visual_grounding"` to:

```python
if module_name in {"visual_grounding", "disaster_assessment"}:
    vision_encoder = module_config.setdefault("vision_encoder", {})
    if not isinstance(vision_encoder, MutableMapping):
        raise ConfigError(f"modules.{module_name}.vision_encoder must be an object")
    vision_encoder["shared_mllm"] = deepcopy(shared_mllm)
```

Add positive-integer validation for disaster `vision_encoder.feature_dim` and numeric `[0,1]` validation for `confidence_threshold`. Existing `_normalize_paths()` already normalizes `checkpoint` and `adapter_path`; do not add machine paths.

- [ ] **Step 5: Add module-local runtime/eval YAML files and ignored directories**

The local YAML files must repeat only module-owned defaults and evaluation thresholds. Add `.gitkeep` under `weights/` and `outputs/`. Extend `.gitignore` with an exception that exposes only `modules/*/outputs/.gitkeep` while continuing to ignore every generated output file.

- [ ] **Step 6: Run config/registration tests**

Run: `python -m pytest tests/test_module_registration.py tests/test_config_loader.py -q`

Expected: PASS.

- [ ] **Step 7: Commit locally**

```bash
git add modules/__init__.py configs/default.yaml configs/loader.py .gitignore tests/test_module_registration.py tests/test_config_loader.py modules/disaster_assessment/configs modules/disaster_assessment/weights/.gitkeep modules/disaster_assessment/outputs/.gitkeep
git commit -m "feat(disaster-assessment): register module configuration"
```

## Task 6: Build the R0 data audit and event-safe manifest pipeline

**Files:**
- Modify: `modules/disaster_assessment/src/data.py`
- Create: `modules/disaster_assessment/scripts/prepare_data.py`
- Create: `modules/disaster_assessment/tests/test_data.py`
- Create: `modules/disaster_assessment/tests/fixtures/manifest.jsonl`

- [ ] **Step 1: Write failing manifest and leakage tests**

```python
def test_manifest_requires_event_and_license_identity(tmp_path):
    row = valid_manifest_row()
    row.pop("license_id")
    with pytest.raises(ValueError, match="license_id"):
        DisasterManifestRecord.from_mapping(row, root=tmp_path)


def test_event_ids_cannot_cross_splits():
    records = [record("event-a", "train"), record("event-a", "test")]
    with pytest.raises(ValueError, match="event leakage"):
        validate_event_disjoint_splits(records)


def test_missing_damage_mask_is_not_interpreted_as_background():
    sample = DisasterManifestRecord.from_mapping(
        valid_manifest_row(damage_mask=None), root=fixture_root()
    )
    assert sample.has_damage_supervision is False
```

- [ ] **Step 2: Run the tests and verify missing data types**

Run: `python -m pytest modules/disaster_assessment/tests/test_data.py -q`

Expected: FAIL because manifest records and validators do not exist.

- [ ] **Step 3: Implement the manifest record**

```python
@dataclass(frozen=True)
class DisasterManifestRecord:
    sample_id: str
    event_id: str
    location_id: str
    split: str
    image_t1: Path
    image_t2: Path
    hazard_labels: tuple[str, ...]
    affected_mask: Path | None
    damage_mask: Path | None
    captions: tuple[str, ...]
    source_dataset: str
    license_id: str
    source_sha256: str

    @property
    def has_affected_supervision(self) -> bool:
        return self.affected_mask is not None

    @property
    def has_damage_supervision(self) -> bool:
        return self.damage_mask is not None
```

`from_mapping()` must resolve paths below the supplied data root, reject path escape, verify both images, validate labels against the versioned taxonomy, and require a non-empty license identifier and source hash.

- [ ] **Step 4: Implement deterministic event-level splitting and audit output**

`prepare_data.py` must accept `--input`, `--data-root`, `--output-dir`, `--seed`, `--dev-fraction`, `--test-fraction`, `--require-affected-supervision`, `--require-damage-supervision`, and `--dry-run`. It must group by `event_id`, stratify as far as event counts permit, write `train.jsonl`, `dev.jsonl`, `test.jsonl`, `data_identity.json`, and `audit.json`, then call `validate_event_disjoint_splits()` before success.

`audit.json` must report per split: samples, events, hazard counts, affected-mask count, damage-mask count, caption count, license IDs and missing-file count. It must set `release_decision=false` when paths/hashes/licenses are invalid, events leak across splits, or a requested supervision type has zero valid samples.

- [ ] **Step 5: Run data tests and dry-run**

Run: `python -m pytest modules/disaster_assessment/tests/test_data.py -q`

Expected: PASS.

Run: `python modules/disaster_assessment/scripts/prepare_data.py --input modules/disaster_assessment/tests/fixtures/manifest.jsonl --data-root modules/disaster_assessment/tests/fixtures --output-dir modules/disaster_assessment/outputs/audit --dry-run`

Expected: exit 0 and JSON containing `module: disaster_assessment`, split seed and supervision counts; no output files in dry-run.

- [ ] **Step 6: Commit locally**

```bash
git add modules/disaster_assessment/src/data.py modules/disaster_assessment/scripts/prepare_data.py modules/disaster_assessment/tests/test_data.py modules/disaster_assessment/tests/fixtures/manifest.jsonl
git commit -m "feat(disaster-assessment): add event-safe data audit"
```

## Task 7: Implement cached-token head training and masked multi-task losses

**Files:**
- Create: `modules/disaster_assessment/src/training.py`
- Create: `modules/disaster_assessment/src/metrics.py`
- Create: `modules/disaster_assessment/scripts/train.py`
- Create: `modules/disaster_assessment/tests/test_training.py`
- Create: `modules/disaster_assessment/tests/test_metrics.py`
- Create: `modules/disaster_assessment/tests/test_scripts.py`

- [ ] **Step 1: Write failing masked-loss tests**

```python
def test_missing_pixel_labels_contribute_no_pixel_loss():
    outputs = fake_outputs(batch=2)
    targets = fake_targets(
        hazard_valid=torch.tensor([True, True]),
        affected_valid=torch.tensor([False, False]),
        damage_valid=torch.tensor([False, False]),
    )
    losses = masked_multitask_loss(outputs, targets, LossWeights())
    assert losses["affected"].item() == 0.0
    assert losses["damage"].item() == 0.0
    losses["total"].backward()


def test_parameter_budget_rejects_more_than_thirty_million_parameters():
    with pytest.raises(ValueError, match="30,000,000"):
        enforce_incremental_parameter_budget(FakeModel(30_000_001))
```

- [ ] **Step 2: Run training tests and verify missing training primitives**

Run: `python -m pytest modules/disaster_assessment/tests/test_training.py modules/disaster_assessment/tests/test_metrics.py -q`

Expected: FAIL on imports.

- [ ] **Step 3: Implement cached token records and masked loss**

`CachedPairDataset` must load only `.pt` records containing `features_t1`, `features_t2`, `grid_size`, label tensors and supervision-valid flags. Each cache record must also include base-model identity, processor identity, source-image hashes and feature dimension; reject mismatches before training.

Use this exact loss composition:

```python
total = (
    weights.hazard * masked_bce_with_logits(outputs["hazard_logits"], targets.hazards, targets.hazard_valid)
    + weights.affected * masked_ce_dice(outputs["affected_logits"], targets.affected, targets.affected_valid)
    + weights.damage * masked_ce_dice(outputs["damage_logits"], targets.damage, targets.damage_valid)
)
```

No-valid-sample branches must return `logits.sum() * 0.0` so autograd remains connected.

- [ ] **Step 4: Implement strict metrics**

Add pure functions for macro-F1/per-class F1, affected mIoU/Dice, damage macro-F1/per-class IoU, expected calibration error and structured report fact consistency. All functions must validate equal sample identities and reject duplicate/missing IDs instead of silently intersecting files.

- [ ] **Step 5: Implement the two-stage training CLI**

`train.py` must expose `main(argv=None) -> int` with:

```text
--stage heads|lora
--manifest PATH
--cache-dir PATH
--base-model PATH_OR_ID
--output PATH
--epochs INTEGER
--batch-size INTEGER
--learning-rate NUMBER
--lora-r INTEGER
--lora-alpha INTEGER
--use-4bit
--seed INTEGER
--resume-from-checkpoint PATH
--dry-run
```

`--stage` must default to `heads`, and `main(["--dry-run"])` must succeed without data/model imports so the common acceptance runner can validate the script. Non-dry-run execution must require the manifest, base model and output paths.

For `heads`, freeze Qwen, create/validate token caches through `SharedVisionEncoder`, train only adapter/heads, enforce the incremental parameter budget, select by validation macro score, and save the Task 2 checkpoint bundle. For `lora`, reuse the proven Qwen conversation/collator pattern but include two images plus the fixed evidence JSON block, mask prompt tokens from labels, target language-side attention modules initially, and save only PEFT adapter files.

The dry-run JSON must print stage, resolved inputs, base model, parameter settings, seed, expected outputs and required supervision without importing torch/transformers.

- [ ] **Step 6: Run training/metric/script tests**

Run: `python -m pytest modules/disaster_assessment/tests/test_training.py modules/disaster_assessment/tests/test_metrics.py modules/disaster_assessment/tests/test_scripts.py -q`

Expected: PASS on CPU; tests use synthetic caches and do not train Qwen.

- [ ] **Step 7: Verify both dry-run stages**

Run: `python modules/disaster_assessment/scripts/train.py --stage heads --manifest sample.jsonl --cache-dir cache --base-model Qwen/Qwen2-VL-2B-Instruct --output outputs/heads --dry-run`

Expected: exit 0 and `stage: heads`.

Run: `python modules/disaster_assessment/scripts/train.py --stage lora --manifest sample.jsonl --cache-dir cache --base-model Qwen/Qwen2-VL-2B-Instruct --output outputs/lora --use-4bit --dry-run`

Expected: exit 0 and `stage: lora`, `use_4bit: true`.

- [ ] **Step 8: Commit locally**

```bash
git add modules/disaster_assessment/src/training.py modules/disaster_assessment/src/metrics.py modules/disaster_assessment/scripts/train.py modules/disaster_assessment/tests/test_training.py modules/disaster_assessment/tests/test_metrics.py modules/disaster_assessment/tests/test_scripts.py
git commit -m "feat(disaster-assessment): add staged training pipeline"
```

## Task 8: Add evaluation, unified CLI and module acceptance

**Files:**
- Create: `modules/disaster_assessment/scripts/evaluate.py`
- Modify: `modules/disaster_assessment/tests/test_scripts.py`
- Modify: `tests/test_cli_entrypoints.py`
- Modify: `tests/test_module_acceptance.py`

- [ ] **Step 1: Write failing CLI and acceptance tests**

```python
def test_unified_training_dry_run_dispatches_disaster_assessment(capsys):
    assert train_main(["--module", "disaster_assessment", "--dry-run"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["module"] == "disaster_assessment"


def test_acceptance_runs_disaster_mock_through_the_common_contract(smoke_input):
    report = ModuleAcceptanceRunner().run(
        "disaster_assessment",
        {"mock_mode": True, "device": "cpu"},
        smoke_input=smoke_input,
    )
    assert report.passed
    assert {check.name for check in report.checks} >= {
        "module_import", "canonical_input_schema", "canonical_output_schema",
        "smoke_registration", "smoke_output_schema",
    }
```

- [ ] **Step 2: Run tests and verify missing evaluate/acceptance support**

Run: `python -m pytest tests/test_cli_entrypoints.py tests/test_module_acceptance.py modules/disaster_assessment/tests/test_scripts.py -q`

Expected: FAIL on missing evaluation dispatch or acceptance mapping.

- [ ] **Step 3: Implement strict evaluation CLI**

`evaluate.py` must accept `--references`, `--predictions`, `--config`, `--output`, `--resource-report`, and `--dry-run`. `main(["--dry-run"])` must return zero without requiring files. Real evaluation must validate dataset/taxonomy/label-map/model identities, compute Task 7 metrics, report full-image and event-level aggregates, and write one JSON document only when not dry-running.

The JSON must include `dataset_identity`, `model_identity`, `classification`, `affected_area`, `building_damage`, `report`, `resources`, `warnings`, and `release_decision`. `release_decision` must remain false if required masks are absent or any frozen threshold fails.

- [ ] **Step 4: Verify module acceptance without adding a module-specific code path**

Keep the existing `MODULE_SPECS`-driven choices for training, evaluation and acceptance. The common acceptance runner must import the class, compare canonical schemas, run both script dry-runs and execute the deterministic smoke input. Real-mode missing-weight behavior is already enforced by `DisasterAssessmentModule._load_model`; deployment-path preflight is added to the real Worker in Task 9.

- [ ] **Step 5: Run CLI and acceptance tests**

Run: `python -m pytest tests/test_cli_entrypoints.py tests/test_module_acceptance.py modules/disaster_assessment/tests/test_scripts.py -q`

Expected: PASS.

Run: `python scripts/train_module.py --module disaster_assessment --dry-run`

Expected: exit 0 and script path `modules/disaster_assessment/scripts/train.py`.

Run: `python scripts/evaluate.py --module disaster_assessment --dry-run`

Expected: exit 0 and script path `modules/disaster_assessment/scripts/evaluate.py`.

- [ ] **Step 6: Commit locally**

```bash
git add modules/disaster_assessment/scripts/evaluate.py modules/disaster_assessment/tests/test_scripts.py tests/test_cli_entrypoints.py tests/test_module_acceptance.py
git commit -m "feat(disaster-assessment): add evaluation and acceptance"
```

## Task 9: Integrate the backend catalog, Worker and protected artifacts

**Files:**
- Modify: `backend/domain/module_catalog.py`
- Modify: `backend/worker/fake_executor.py`
- Modify: `backend/worker/real_executor.py`
- Modify: `backend/worker/result_adapter.py`
- Modify: `backend/tests/test_module_catalog.py`
- Modify: `backend/tests/test_result_adapter_security.py`
- Modify: `backend/tests/test_task_worker.py`
- Modify: `backend/tests/test_api_worker_e2e.py`
- Modify: `backend/tests/test_openapi_snapshot.py`
- Modify: `backend/openapi-v1.json`

- [ ] **Step 1: Write failing catalog and Artifact tests**

```python
def test_disaster_capability_is_temporal_and_declares_three_artifacts(client):
    modules = client.get("/api/v1/modules").json()["items"]
    disaster = next(item for item in modules if item["name"] == "disaster_assessment")
    assert disaster["required_asset_roles"] == ["image_t1", "image_t2"]
    assert disaster["result_artifact_kinds"] == [
        "disaster_affected_mask", "disaster_damage_mask", "disaster_assessment_overlay",
    ]


def test_disaster_base64_fields_become_protected_artifacts(result_adapter, task):
    normalized = result_adapter.adapt(task, "step_1", "disaster_assessment", fake_disaster_result())
    assert {item["kind"] for item in normalized.artifacts} == {
        "disaster_affected_mask", "disaster_damage_mask", "disaster_assessment_overlay",
    }
    assert not any("base64" in key for key in normalized.data)
```

- [ ] **Step 2: Run backend tests and verify the ninth module is absent**

Run: `python -m pytest backend/tests/test_module_catalog.py backend/tests/test_result_adapter_security.py -q`

Expected: FAIL on the missing capability and artifacts.

- [ ] **Step 3: Add the browser-safe capability**

```python
"disaster_assessment": ModuleCapability(
    name="disaster_assessment",
    display_name="双时相灾害评估",
    description="识别灾害类型，生成影响区与建筑损伤证据及约束报告。",
    required_asset_roles=("image_t1", "image_t2"),
    optional_parameters={
        "language": {"type": "string", "enum": ["zh", "en"], "default": "zh"},
        "detailed": {"type": "boolean", "default": True},
        "confidence_threshold": {"type": "number", "minimum": 0.0, "maximum": 1.0, "default": 0.5},
    },
    result_artifact_kinds=(
        "disaster_affected_mask", "disaster_damage_mask", "disaster_assessment_overlay",
    ),
    input_schema_version="1.0",
    output_schema_version="1.0",
),
```

- [ ] **Step 4: Add deterministic Fake Worker output and real deployment checks**

The fake result must use the same three PNG Base64 fields and return `primary_hazard`, `hazards`, `affected_ratio`, `damage_classes`, `report`, `quality_warnings`, taxonomy/label-map/model identities and `inference_time_ms`.

Add this real deployment mapping:

```python
"disaster_assessment": ("checkpoint", "adapter_path"),
```

- [ ] **Step 5: Externalize all three binary fields and add a safe summary**

Add a `disaster_assessment` branch before generic path stripping:

```python
elif module_name == "disaster_assessment":
    for field, kind in (
        ("affected_mask_png_base64", "disaster_affected_mask"),
        ("damage_mask_png_base64", "disaster_damage_mask"),
        ("overlay_png_base64", "disaster_assessment_overlay"),
    ):
        encoded = data.pop(field, None)
        if isinstance(encoded, str) and encoded:
            artifacts.append(self._create_png(task, step_id, kind, encoded))
```

Summary text must be `data["report"]` when non-empty, otherwise `灾害评估完成：{primary_hazard}。`. Never include local paths or Base64.

- [ ] **Step 6: Regenerate and verify OpenAPI**

Run: `python backend/scripts/export_openapi.py`

Expected: `backend/openapi-v1.json` changes only for the ninth module/catalog-derived enum surfaces.

- [ ] **Step 7: Run backend integration tests**

Run: `python -m pytest backend/tests/test_module_catalog.py backend/tests/test_result_adapter_security.py backend/tests/test_task_worker.py backend/tests/test_api_worker_e2e.py backend/tests/test_openapi_snapshot.py -q`

Expected: PASS, including downloadable session-protected disaster overlay/masks.

- [ ] **Step 8: Commit locally**

```bash
git add backend/domain/module_catalog.py backend/worker/fake_executor.py backend/worker/real_executor.py backend/worker/result_adapter.py backend/tests/test_module_catalog.py backend/tests/test_result_adapter_security.py backend/tests/test_task_worker.py backend/tests/test_api_worker_e2e.py backend/tests/test_openapi_snapshot.py backend/openapi-v1.json
git commit -m "feat(backend): expose disaster assessment module"
```

## Task 10: Add the ninth module to the frontend contract and navigation

**Files:**
- Modify: `frontend/src/assets.ts`
- Create: `frontend/public/local-assets/shortcut-disaster-assessment.svg`
- Modify: `frontend/src/lib/module-contract.ts`
- Modify: `frontend/src/lib/module-contract.test.ts`
- Modify: `frontend/src/lib/home-task.ts`
- Modify: `frontend/src/lib/home-task.test.ts`
- Modify: `frontend/src/components/DashboardChrome.tsx`
- Modify: `frontend/src/components/DashboardChrome.test.tsx`
- Modify: `frontend/src/components/TaskArtboard.tsx`
- Modify: `frontend/src/components/HomeArtboard.test.tsx`

- [ ] **Step 1: Write failing form, asset-role and navigation tests**

```typescript
expect(moduleFormFor('disaster_assessment')).toEqual({
  evidenceMode: 'temporal',
  fields: [
    { name: 'language', label: '输出语言', type: 'string', required: false, enum: ['zh', 'en'], defaultValue: 'zh' },
    { name: 'detailed', label: '详细报告', type: 'boolean', required: false, defaultValue: true },
    { name: 'confidence_threshold', label: '灾害置信度阈值', type: 'number', required: false, minimum: 0, maximum: 1, defaultValue: 0.5 },
  ],
  defaults: { language: 'zh', detailed: true, confidence_threshold: 0.5 },
});
expect(assetRolesFor('disaster_assessment', ['before', 'after'])).toEqual([
  { asset_id: 'before', role: 'image_t1' },
  { asset_id: 'after', role: 'image_t2' },
]);
```

- [ ] **Step 2: Run frontend contract tests and verify the TypeScript union rejects the module**

Run from `frontend`: `npm test -- --run src/lib/module-contract.test.ts src/lib/home-task.test.ts src/components/DashboardChrome.test.tsx`

Expected: FAIL at TypeScript/test assertions because `disaster_assessment` is not a `ModuleName`.

- [ ] **Step 3: Extend `ModuleName`, forms and task allow-lists**

Add `| 'disaster_assessment'` to `ModuleName`, add the exact form above, add the module to `TaskArtboard`'s `moduleNames`, and add this quick entry:

```typescript
{ module: 'disaster_assessment', label: '灾害评估', detail: '识别灾种、影响范围与损伤证据' }
```

- [ ] **Step 4: Add the navigation asset and exhaustive icon mapping**

Create a local SVG with `viewBox="0 0 48 48"`, a two-frame outline and a warning/impact-area glyph using `currentColor`; do not embed remote resources. Export it as `shortcutDisasterAssessment` from `assets.ts` and map:

```typescript
disaster_assessment: localAssets.shortcutDisasterAssessment,
```

- [ ] **Step 5: Run navigation/form tests**

Run from `frontend`: `npm test -- --run src/lib/module-contract.test.ts src/lib/home-task.test.ts src/components/DashboardChrome.test.tsx src/components/HomeArtboard.test.tsx`

Expected: PASS.

- [ ] **Step 6: Commit locally**

```bash
git add frontend/src/assets.ts frontend/public/local-assets/shortcut-disaster-assessment.svg frontend/src/lib/module-contract.ts frontend/src/lib/module-contract.test.ts frontend/src/lib/home-task.ts frontend/src/lib/home-task.test.ts frontend/src/components/DashboardChrome.tsx frontend/src/components/DashboardChrome.test.tsx frontend/src/components/TaskArtboard.tsx frontend/src/components/HomeArtboard.test.tsx
git commit -m "feat(frontend): add disaster assessment entry"
```

## Task 11: Render the report and three protected evidence artifacts

**Files:**
- Modify: `frontend/src/lib/result-presentation.ts`
- Modify: `frontend/src/lib/result-presentation.test.ts`
- Modify: `frontend/src/components/EvidencePreview.tsx`
- Modify: `frontend/src/components/EvidencePreview.test.tsx`
- Modify: `frontend/src/components/ResultWorkbench.tsx`
- Modify: `frontend/src/components/ResultWorkbench.test.tsx`
- Modify: `frontend/src/styles.css`

- [ ] **Step 1: Write failing disaster result adaptation tests**

```typescript
const presentation = toResultPresentation({
  module_name: 'disaster_assessment', status: 'success', summary: '完成',
  data: {
    report: '检测到洪涝影响。', primary_hazard: 'flood', hazard_confidence: 0.91,
    affected_ratio: 0.25, quality_warnings: ['coarse_spatial_evidence'],
    hazards: [{ label: 'flood', confidence: 0.91, detected: true }],
    damage_classes: [{ label: 'destroyed', pixel_count: 8, ratio: 0.02 }],
  },
  artifacts: [
    artifact('affected', 'disaster_affected_mask'),
    artifact('damage', 'disaster_damage_mask'),
    artifact('overlay', 'disaster_assessment_overlay'),
  ],
}, 'http://api.test');
expect(presentation.text).toBe('检测到洪涝影响。');
expect(presentation.affectedMaskUrl).toContain('/affected/content');
expect(presentation.damageMaskUrl).toContain('/damage/content');
expect(presentation.resultImageUrl).toContain('/overlay/content');
expect(presentation.qualityWarnings).toEqual(['coarse_spatial_evidence']);
```

- [ ] **Step 2: Run result/UI tests and verify missing presentation fields**

Run from `frontend`: `npm test -- --run src/lib/result-presentation.test.ts src/components/EvidencePreview.test.tsx src/components/ResultWorkbench.test.tsx`

Expected: FAIL because disaster Artifact mapping and fields are absent.

- [ ] **Step 3: Extend the browser-safe presentation type**

Add:

```typescript
affectedMaskUrl?: string;
damageMaskUrl?: string;
qualityWarnings?: string[];
```

For `disaster_assessment`, map the three Artifact kinds through `controlledApiImageUrl`, use `report` as result text, expose `hazards` as `topK`, expose `damage_classes` as class statistics, and add metrics for hazard confidence and affected ratio. Do not accept data URLs, `file://`, or untrusted origins.

- [ ] **Step 4: Extend `EvidencePreview` to show both temporal inputs plus overlay**

Set `disasterAssessment = presentation?.module === 'disaster_assessment'`. For this module, keep both source slots visible and append one `ResultOutputFrame` for `disaster_assessment_overlay`; extend `ResultOutputFrame`'s module union with `disaster_assessment` and title it `灾害影响证据图`. Use a three-column desktop grid and one-column responsive layout without overlaying the mask on the wrong time slot.

- [ ] **Step 5: Extend `ResultWorkbench` for report, warnings and masks**

Add module metadata:

```typescript
disaster_assessment: { eyebrow: '灾害评估', title: '双时相灾害评估结果' },
```

Render the report in the main finding card, a `灾害类别候选` list, affected/damage statistics, a visible limitation block for every `qualityWarnings` entry, and protected affected/damage mask figures. Reuse `useProtectedImageSource`; never convert Base64 in the browser.

- [ ] **Step 6: Run focused frontend tests**

Run from `frontend`: `npm test -- --run src/lib/result-presentation.test.ts src/components/EvidencePreview.test.tsx src/components/ResultWorkbench.test.tsx`

Expected: PASS, including hostile URL rejection and protected-session image loading.

- [ ] **Step 7: Commit locally**

```bash
git add frontend/src/lib/result-presentation.ts frontend/src/lib/result-presentation.test.ts frontend/src/components/EvidencePreview.tsx frontend/src/components/EvidencePreview.test.tsx frontend/src/components/ResultWorkbench.tsx frontend/src/components/ResultWorkbench.test.tsx frontend/src/styles.css
git commit -m "feat(frontend): present disaster evidence and report"
```

## Task 12: Create the immutable round-one training package and current documentation

**Files:**
- Create: `docs/training-execution/disaster-assessment-round1/README.md`
- Create: `docs/training-execution/disaster-assessment-round1/agent-prompt.md`
- Create: `docs/training-execution/disaster-assessment-round1/machine-constraints.md`
- Create: `docs/training-execution/disaster-assessment-round1/round1.yaml`
- Create: `docs/training-execution/disaster-assessment-round1/run_round1.sh`
- Create after package freeze: `docs/training-execution/disaster-assessment-round1/immutable-manifest.json`
- Create after package freeze: `docs/training-execution/disaster-assessment-round1/SHA256SUMS`
- Create: `modules/disaster_assessment/README.md`
- Modify: `CLAUDE.md`
- Modify: `README.md`
- Modify: `docs/README.md`
- Modify: `docs/system-integration-acceptance-checklist.md`
- Modify: `docs/api-request-mapping.md`
- Modify: `docs/frontend-state-result-dto.md`
- Modify: `backend/README.md`
- Modify: `backend/docs/deployment-and-recovery.md`
- Modify: `frontend/README.md`
- Modify: `frontend/联调指南.md`
- Modify: `frontend/待完成接口与联调事项.md`
- Modify: `frontend/src/components/README.md`
- Modify: `frontend/src/lib/README.md`
- Test: `tests/test_training_package_archive_support.py`
- Test: `modules/disaster_assessment/tests/test_training_package.py`

- [ ] **Step 1: Write failing package-integrity tests**

```python
def test_round1_package_declares_separate_r0_r1_r2_gates():
    package = Path("docs/training-execution/disaster-assessment-round1")
    readme = (package / "README.md").read_text(encoding="utf-8")
    assert all(stage in readme for stage in ("R0", "R1", "R2"))
    assert "license" in readme.lower()
    assert "event" in readme.lower()


def test_round1_runner_never_writes_weights_into_git_paths():
    script = Path("docs/training-execution/disaster-assessment-round1/run_round1.sh").read_text(encoding="utf-8")
    assert '--output "${RUN_OUTPUT_DIR}"' in script
    assert "modules/disaster_assessment/weights" not in script
```

- [ ] **Step 2: Run package tests and verify files are absent**

Run: `python -m pytest modules/disaster_assessment/tests/test_training_package.py tests/test_training_package_archive_support.py -q`

Expected: FAIL because the new package is absent.

- [ ] **Step 3: Write the versioned round-one package**

`round1.yaml` must freeze seeds, taxonomy/label-map IDs, hidden dimension, attention heads, query count, loss weights, LoRA rank/alpha/target modules, batch/accumulation, selection metric and release thresholds. `run_round1.sh` must require these environment variables without defaulting to machine paths:

```bash
: "${DATA_MANIFEST:?set DATA_MANIFEST}"
: "${DATA_ROOT:?set DATA_ROOT}"
: "${BASE_MODEL:?set BASE_MODEL}"
: "${RUN_OUTPUT_DIR:?set RUN_OUTPUT_DIR outside the repository}"
```

It must execute R0 audit, stop if `release_decision`/license gates fail, then execute R1 heads, R2 LoRA and evaluation in order. `agent-prompt.md` must prohibit changing frozen thresholds after test evaluation. `machine-constraints.md` must distinguish the 12 GB development path from the recommended 24 GB formal-training path.

- [ ] **Step 4: Freeze package identity only after review**

Generate `immutable-manifest.json` containing relative file paths, sizes and SHA256 values. Generate `SHA256SUMS` from the same ordered file list. Exclude the two identity files from their own checksum set and document that any future training change requires `disaster-assessment-round2/`.

- [ ] **Step 5: Update only current documentation**

Update live module lists/counts, request mapping, result DTO, deployment guide and acceptance checklist from eight to nine modules. Add the new module contract and three Artifact kinds. In `CLAUDE.md`, preserve the dated eight-module milestones and append a dated ninth-module feature-branch status/constraints entry; do not rewrite historical claims. Do not edit historical files under `docs/superpowers/specs/` or `docs/superpowers/plans/` that document an earlier eight-module milestone.

- [ ] **Step 6: Run documentation/package tests**

Run: `python -m pytest modules/disaster_assessment/tests/test_training_package.py tests/test_training_package_archive_support.py -q`

Expected: PASS and checksum verification succeeds.

- [ ] **Step 7: Commit locally**

```bash
git add docs/training-execution/disaster-assessment-round1 modules/disaster_assessment/README.md CLAUDE.md README.md docs/README.md docs/system-integration-acceptance-checklist.md docs/api-request-mapping.md docs/frontend-state-result-dto.md backend/README.md backend/docs/deployment-and-recovery.md frontend/README.md frontend/联调指南.md frontend/待完成接口与联调事项.md frontend/src/components/README.md frontend/src/lib/README.md modules/disaster_assessment/tests/test_training_package.py tests/test_training_package_archive_support.py
git commit -m "docs(disaster-assessment): add round one execution package"
```

## Task 13: Run global verification and produce the local handoff

**Files:**
- Inspect: all tracked files introduced or modified in Tasks 1-12
- Create outside Git: module acceptance log, real-evaluation JSON, resource report, example predictions and image artifacts

- [ ] **Step 1: Verify the working tree and local branch**

Run: `git status --short --branch`

Expected: branch `codex/disaster-assessment-mllm`; no unrelated changes.

- [ ] **Step 2: Run all root and module tests**

Run: `python -m pytest tests modules/disaster_assessment/tests -q`

Expected: PASS.

- [ ] **Step 3: Run all backend tests**

Run: `python -m pytest backend/tests -q`

Expected: PASS, including OpenAPI snapshot and Artifact security.

- [ ] **Step 4: Run all frontend checks**

Run from `frontend`: `npm test -- --run`

Expected: PASS.

Run from `frontend`: `npm run build`

Expected: TypeScript/Vite production build succeeds.

- [ ] **Step 5: Run mock acceptance and unified dry-runs**

Run: `python scripts/accept_module.py --module disaster_assessment --smoke --mock --input-file modules/disaster_assessment/tests/fixtures/smoke_input.json`

Expected: schema, import, deterministic inference and script checks PASS.

Run: `python scripts/train_module.py --module disaster_assessment --dry-run`

Expected: exit 0.

Run: `python scripts/evaluate.py --module disaster_assessment --dry-run`

Expected: exit 0.

- [ ] **Step 6: Run real acceptance only when both artifacts exist**

Run: `python scripts/accept_module.py --module disaster_assessment --real --input-file modules/disaster_assessment/tests/fixtures/smoke_input.json`

Expected: either PASS with the reviewed head checkpoint and LoRA adapter, or an explicit `WEIGHTS_MISSING` failure. A missing artifact is not a mock success.

- [ ] **Step 7: Measure resource and application gates**

Record incremental trainable/total parameter counts, head bundle size, LoRA size, process-wide Qwen instance count, cold/warm latency and peak CUDA memory. Confirm target `<=20M` incremental parameters, hard maximum `<=30M`, and project VRAM limits. Run at least one event-isolated real pair through backend E2E and verify classification, three protected artifacts, report and warnings.

- [ ] **Step 8: Check repository hygiene and remote state**

Run: `git status --short`

Expected: clean.

Run: `git log --oneline --decorate -15`

Expected: only local feature commits from this plan above the branch base.

Run: `git branch -vv`

Expected: `codex/disaster-assessment-mllm` has no newly configured push upstream. Do not run `git push`.

- [ ] **Step 9: Route any proven failure back to its owning task**

Do not make a catch-all verification commit. If verification required a tracked change, return to the task that owns that file, repeat its focused test command and use that task's exact `git add` list and commit message. If verification makes no tracked changes, leave the working tree clean and create no commit.

## Execution checkpoints

1. **After Task 6:** Review `audit.json`. Stop if license identity, event-level split or required pixel supervision is incomplete.
2. **After Task 7 R1:** Review classification/segmentation validation metrics and parameter budget before any LoRA training.
3. **After Task 7 R2:** Review report fact consistency and forbidden-claim rate before backend/frontend real-mode exposure.
4. **After Task 12:** Treat the round-one package as immutable; subsequent training changes go into round two.
5. **After Task 13:** Present local commits and evidence to the user. Remote push, PR creation and merge remain separate approval-gated actions.
