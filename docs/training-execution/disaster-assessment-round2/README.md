# disaster_assessment EBD-only Round 2

This immutable execution package prepares and trains the EBD-only disaster-assessment route. It is deliberately limited to hazard classification, building-damage evidence, and evidence-grounded reports. `affected_area` is unavailable: no affected-area mask, ratio, loss, threshold, artifact, or release metric may be produced.

Run this package only on the approved 4090 host. It does not modify source data, the repository, the base Qwen model, or any remote branch. All output must be outside the repository. 真实训练开始前必须通过下述预检与 R0 门禁。

## Required inputs

- `DATA_ROOT`: read-only RSCC root containing the `EBD` data tree.
- `RSCC_JSONL`: read-only `RSCC_qvq.jsonl`; only EBD rows are considered and unsafe source captions are quarantined.
- `BASE_MODEL`: local, read-only Qwen model directory. Network download is not allowed.
- `LICENSE_APPROVAL_FILE`: a read-only JSON approval document with `{"source_dataset":"EBD","approved":true,"approval_id":"...","approved_by":"...","approved_at":"..."}`.
- `RUN_OUTPUT_DIR`: a new or writable directory outside this repository.
- `APPROVAL_ROOT`: a directory containing human-created H1/H2/H3 approval JSON files. Windows and Linux permission semantics are not used as a gate; the training agent must never create or edit these files.
- `official-test` automatically derives the identity-bound EBD-only reference bundle from the frozen R0 `test.jsonl`, runs the H3-selected model pair, and writes predictions plus a measured resource report. Do not supply or hand-edit substitute evaluation JSON files.

## Stages

R0 converts EBD without altering it, attaches provenance, derives deterministic safe report targets, quarantines unsafe RSCC captions, and writes event-disjoint `train/dev/test` manifests. It blocks if damage supervision or any required event split is absent.

R1 freezes the shared Qwen visual backbone and trains only the temporal disaster adapter, hazard head, and building-damage head with `--ebd-only`. Every candidate writes development hazard Macro-F1, building-damage Macro-F1, and their arithmetic `validation_macro_score`; affected-area metrics cannot enter ranking.

R2 report QLoRA remains restricted to safe targets. It uses the H2-frozen recipe and cannot make a release claim by itself. The official test is inaccessible until H3 approves one aligned final head checkpoint and LoRA adapter, each by SHA256.

## Controlled search and human gates

The package runs one named stage at a time, never a Cartesian product:

1. `preflight` then `r0-prepare`.
2. `capacity-screen`: `hidden_dim` 128, 192, 256; one epoch, seed 42, learning rate `1e-4`.
3. **H1:** a human reviews dev metrics/resource evidence and creates read-only `capacity-selection.json` from its template.
4. `learning-rate-screen`: H1 capacity at `5e-5`, `1e-4`, `2e-4`; one epoch, seed 42.
5. **H2:** a human freezes capacity, learning rate, batch/accumulation, BF16, LoRA recipe, and final seeds in `hyperparameter-selection.json`.
6. `three-seed-final-training`: head checkpoints for seeds 17, 42, 73, three epochs each.
7. `lora-final-training`: safe-target QLoRA adapters for the same three seeds and the H2-frozen recipe.
8. **H3:** a human selects aligned head checkpoint and LoRA adapter SHA256s, or records `no_deployment_candidate` in `checkpoint-selection.json`.
9. `official-test`: only an approved H3 candidate unlocks it; it writes `official-test/references.json`, `predictions.json`, `resource-report.json`, and `evaluation.json` beneath `RUN_OUTPUT_DIR`.

Templates and the allowed search matrix are controlled files. An approval must reference this package's `immutable-manifest.json` SHA256 and evidence below `RUN_OUTPUT_DIR`; a template, stale manifest, missing approver identity/time, outside-matrix choice, invalid selected-artifact SHA256, or outside-output evidence is rejected. The `LICENSE_APPROVAL_FILE` remains a separate human EBD-use authorization.

## Run

```bash
export DATA_ROOT=/datasets/RSCC
export RSCC_JSONL=/datasets/RSCC/RSCC_qvq.jsonl
export BASE_MODEL=/models/Qwen2-VL-2B-Instruct
export LICENSE_APPROVAL_FILE=/approvals/ebd.json
export RUN_OUTPUT_DIR=/runs/disaster-assessment-round2
export APPROVAL_ROOT=/approvals/disaster-assessment-round2
bash docs/training-execution/disaster-assessment-round2/run_round2.sh preflight
bash docs/training-execution/disaster-assessment-round2/run_round2.sh r0-prepare
bash docs/training-execution/disaster-assessment-round2/run_round2.sh capacity-screen
```

Stop after every screen for H1/H2/H3; do not manufacture approval files. Before real training, verify this package against `SHA256SUMS`. Do not edit `round2.yaml`, source manifests, data, license approval, search matrix, or thresholds on the 4090 host. A changed controlled file invalidates the package identity and requires a new approved package.
