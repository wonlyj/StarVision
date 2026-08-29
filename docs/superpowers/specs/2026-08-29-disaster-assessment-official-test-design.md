# Disaster Assessment Official-Test Artifact Design

## Decision

Round 2 gains one offline, EBD-only official-test producer. It is the only supported way to create the three artifacts consumed by `evaluate.py`: `references.json`, `predictions.json`, and `resource-report.json`. The runner invokes it only after H3 selects a deployable head checkpoint and aligned LoRA adapter.

## Artifact contract

`references.json` is derived only from the event-disjoint R0 `test.jsonl`. Its `dataset_identity` includes the SHA256 of that exact manifest, the frozen dataset/taxonomy/label-map identifiers, and `split: "test"`. Each row carries sample/event identity, the taxonomy-ordered binary hazard target vector, primary hazard, and the original EBD damage-mask path. No affected-area field is emitted.

`predictions.json` is created by one real `DisasterAssessmentModule` instance configured with the selected head checkpoint, the directory containing the selected adapter file, the requested local Qwen base model, and `ebd_only: true`. It invokes the module once per test pair, fails on any module error, decodes and saves each returned building-damage mask under the output directory, and records the taxonomy-ordered hazard probabilities, report, model identity, and relative mask path. It never writes an affected-area mask or ratio.

`resource-report.json` records host-independent operational evidence: runtime device and precision, sample count, total and mean inference time, CUDA peak allocated/reserved bytes when CUDA is available, and the one model identity observed in the prediction bundle. It is measured around the actual batch run rather than inferred from configuration.

## Control flow

`official-test` retains its H3 validation. When a deployment candidate is approved, it resolves the H3 checkpoint and adapter paths under `RUN_OUTPUT_DIR`, calls the producer with `r0/splits/test.jsonl`, and then calls the existing strict evaluator over the newly created files. No `EVAL_REFERENCES`, `EVAL_PREDICTIONS`, or `RESOURCE_REPORT` environment variable is accepted, preventing manual substitution of development or foreign-split artifacts.

## Failure behavior

The producer rejects a non-test manifest, missing mask supervision, invalid checkpoint/adapter/base-model paths, missing/duplicate sample IDs, module error outputs, inconsistent model identity, or any attempt to expose affected-area fields. It writes only beneath its caller-provided output directory, which remains outside the repository by preflight contract.

## Verification

Unit tests cover deterministic reference identity construction, EBD-only prediction conversion using a fake module, rejection of affected-area output, resource report calculation, dry-run declaration, runner wiring without the three manual environment variables, package hash identity, and the complete disaster test suite.
