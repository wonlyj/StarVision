# Disaster Assessment EBD-only Training Design

## Status and decision

This design replaces the obsolete `disaster-assessment-round1` execution
package on branch `codex/disaster-assessment-mllm`.  The deployment target is
an EBD-only first training round: EBD is the only permitted source dataset and
xBD is deliberately out of scope.  No source image, source mask, or
`RSCC_qvq.jsonl` line is rewritten.

The supported, evidence-backed product capability is limited to:

- disaster labels observed in EBD;
- coarse building-damage evidence from the EBD post-event 0--4 mask; and
- a constrained report grounded in structured evidence.

It does not support a broad flood/fire/affected-area mask.  An unavailable
capability must be represented explicitly; it must never be replaced by a
damage-footprint mask, an untrained head output, or a caption-derived mask.

## Data contract

### Source layout

The input root is a read-only EBD checkout.  The converter discovers event
directories below either `EBD/<event>` or `EBD/EBD/<event>` so that the same
source package can be mounted at a different root on the 4090 machine.  It
only emits a derived manifest outside the source root.

For each matched image pair the converter creates a portable record with:

- stable `sample_id`, `event_id`, and `location_id`;
- `image_t1`, `image_t2`, and `damage_mask` relative to `DATA_ROOT`;
- `affected_mask: null`;
- an explicit EBD event-to-hazard mapping;
- an audited `license_id` and source-line SHA256 identity;
- raw caption provenance and a separately selected safe report target.

The EBD pre-event `0/255` building-localisation mask is checked for shape and
value validity, but is not passed to the existing five-class damage loss.  The
post-event mask is required to be an index image containing only `0..4`.

### Captions and reporting

Raw RSCC captions remain source evidence, not automatic LoRA targets.  A
versioned safety policy partitions captions into accepted and quarantined
records.  The initial report targets are deterministic templates from true
hazard and damage statistics, with a fixed uncertainty clause.  They reject
disaster-level claims, casualties, economic loss, rescue advice, unsupported
causes, and other prohibited conclusions.

## Model and runtime contract

R1 freezes the shared Qwen vision backbone and trains only
`TemporalDisasterAdapter`, the hazard classifier, and the five-class building
damage head.  The affected-area branch is disabled for EBD-only training and
production inference.  Its loss weight is zero, it has no checkpoint output
contract, and it cannot emit a mask or an affected-area ratio.

R2 trains the existing disaster QLoRA using two source images, frozen
structured evidence, and the safe report target.  It starts only after R1
validation is frozen.  Qwen is still loaded through the shared runtime; no
second base model and no full-Qwen fine-tuning are permitted.

The public result schema and front-end capability metadata must distinguish
`damage_mask` (available after training) from `affected_mask` (unavailable in
`ebd_only_v1`).  Report wording must refer to observed building damage rather
than a total affected geographical area.

## Event split and evaluation

Splits are event-disjoint and are saved with a deterministic seed, source
identity, and manifest hash.  EBD has only twelve events and not every hazard
has multiple events.  Consequently a single split cannot prove generalisation
for every taxonomy label.  The training package will:

- record event and hazard coverage for each split;
- reject empty splits and event leakage;
- mark labels absent from train as unsupported for supervised classification;
- report event-level and tile-level metrics separately; and
- describe results as EBD event-external feasibility evidence, not complete
  multi-hazard release validation.

The release metrics are hazard macro/per-class F1 and calibration over
supported labels, damage macro F1/IoU, report fact consistency, and prohibited
claim rate.  There is no affected mIoU threshold.  A missing test reference,
license approval, damage supervision, resource report, or required metric still
blocks release.

## Execution package

`docs/training-execution/disaster-assessment-round1/` is removed.  A new
`disaster-assessment-round2/` package contains the immutable configuration,
machine constraints, runner, hashes, and training-agent instructions.

The runner accepts read-only `DATA_ROOT`, `DATA_CAPTIONS`, `BASE_MODEL`, and
`LICENSE_APPROVAL_FILE`; it writes all manifests, caches, checkpoints,
predictions, and reports to an external `RUN_OUTPUT_DIR`.  It runs R0, R1, R2,
and final evaluation in order.  The real license approval file must name EBD
and a real approver; fixture approval data is rejected.

## Tests and acceptance

Tests are written before each production change.  They cover source discovery,
path portability, mask validation, event mapping, caption quarantine, absence
of affected supervision, deterministic event splits, R2-only package identity,
runner gating, disabled affected outputs, safe report facts, and dry-run
contracts.  Full module tests and the package hash test must pass before the
4090 handoff.

The 4090 preflight also verifies pinned dependencies, CUDA/BF16 availability,
a single Qwen instance, Qwen/processor identity, incremental parameters at or
below 30M, token-cache identity, and external writable output capacity.  A
small real EBD smoke pass precedes the full run.  No source, code, or training
package change is made on the training machine.

## Explicit non-goals

- Downloading, recreating, or using xBD images or annotations.
- Broad affected-area segmentation or a derived affected-area pseudo-label.
- Full-Qwen fine-tuning, a second vision backbone, or a second Qwen instance.
- Claims of cross-hazard deployment readiness beyond EBD's observed event
  coverage.
