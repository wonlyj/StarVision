# EBD-only Disaster Assessment Controlled Search Design

## Decision

Round 2 adopts the existing controlled-training pattern used by the earlier modules: staged candidate screens on event-disjoint train/dev data, human approval files between irreversible decisions, three-seed final replication, and a separately authorized official-test stage. No candidate, approval, or selection may read the official test manifest.

This design supersedes the former single fixed-parameter Round 2 runner. It does not change the EBD-only capability boundary: affected-area supervision, output, metric, artifact, and threshold remain disabled.

## Candidate matrix

The matrix is sequential rather than Cartesian, limiting cost on the 4090 while preserving an attributable decision trail.

1. **G1 capacity screen:** `hidden_dim` = 128, 192, 256; fixed `num_heads=4`, `num_queries=4`, learning rate `1e-4`, seed 42, one epoch.
2. **H1 capacity approval:** a human selects one candidate or explicitly rejects all candidates after reviewing dev metrics, parameter count, and resource evidence.
3. **G2 learning-rate screen:** the H1-selected capacity at `5e-5`, `1e-4`, and `2e-4`; seed 42, one epoch.
4. **H2 hyperparameter approval:** a human freezes capacity, learning rate, batch/accumulation, precision, LoRA rank/alpha/targets, and the final seed set.
5. **G3 final replication:** three seeds 17, 42, 73 at the H2-approved recipe, three epochs each. R1 head candidates are scored on dev; R2 report QLoRA runs for the same seeds on safe targets using the H2-frozen recipe.
6. **H3 checkpoint approval:** a human selects one aligned head checkpoint and LoRA adapter (each with SHA256), or records `no_deployment_candidate` with dev/resource evidence.
7. **G4 official test:** only H3 can unlock a test inference/evaluation request. It is not part of this runner's selection stages.

## Metrics and selection

Each R1 candidate writes dev predictions and `dev-metrics.json`. The primary score is the arithmetic mean of dev hazard Macro-F1 and dev building-damage Macro-F1. A candidate is eligible only when both metrics are present and affected-area evidence remains unavailable. Ties resolve by lower trainable parameter count, then lower peak VRAM, then lexical candidate ID.

R2 keeps its safety gates: fact consistency and forbidden-claim rate are evaluated on the dev bundle. It cannot create a release candidate that exceeds the documented safety threshold.

## Approval contract

Approval files are created by a human in an externally mounted read-only `APPROVAL_ROOT`. Each carries the Round 2 immutable-manifest SHA256, approval identity/time, prior-stage evidence paths, `decision="approved"`, and the selected fields. The runner rejects templates, stale approvals, wrong manifests, unapproved decisions, paths outside `RUN_OUTPUT_DIR`, or selections outside the fixed candidate matrix.

## Verification

Tests cover candidate-matrix validation, dev-only selection, malformed/stale approval rejection, three-seed dispatch, and rejection of an official-test request without H3. The package's controlled-file hashes are regenerated only after all content is final.
