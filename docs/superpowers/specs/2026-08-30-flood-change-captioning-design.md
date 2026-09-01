# Flood Change Captioning Design

**Date:** 2026-08-30
**Status:** approved revision, implementation planning
**Branch:** `codex/flood-change-captioning`

## Objective

Create a new independent StarVision task module, `flood_change_captioning`, for natural-language description of
visible changes between pre-flood and post-flood remote-sensing images. The caller guarantees that the pair belongs
to a flood event. The module does not classify the disaster type.

This design must not modify `main`, existing modules, the orchestrator, backend, frontend, or completed frozen
training packages. The current branch contains documentation only.

## Selected approach

Use the shared Qwen2-VL base as both visual backbone and language model, plus:

1. a lightweight temporal flood adapter;
2. a weakly supervised flood evidence head;
3. exactly one final flood-specific LoRA.

The evidence adapter/head is the inexpensive component used for capacity search, learning-rate search, and final
three-seed selection. Only the automatically selected head seed proceeds to one LoRA training run. This preserves
the proven search discipline without paying for three full LoRA runs.

## Alternatives considered

### Direct dual-image LoRA only

This is the fastest implementation, but it provides no inexpensive component for three-seed selection and no
structured evidence with which to measure whether water, objects, directions, and occlusion are learned. It also
has the highest risk of repeating the previous template-collapse failure.

### Flood segmentation network plus captioner

This could provide stronger spatial grounding, but RSCC EBD/xBD building masks are not floodwater masks. Training a
flood segmentation branch from those labels would create false supervision. This option is rejected for the first
version.

### Selected: temporal evidence head plus one LoRA

This keeps the module within the shared-Qwen architecture, supports cheap controlled search, directly represents
the requested flood-change attributes, and avoids pretending that building masks are flood masks.

## Approved flood-specific gating decision

The temporal adapter/head treats binary change evidence as a candidate-region signal only. It also learns internal
nuisance and non-flood signals for cloud/shadow, seasonal or illumination differences, parallax/misalignment, and
construction/removal. These internal signals are used to avoid false attribution and are never exposed as caption
facts.

Generation has two paths:

1. When at least one water-specific signal exceeds a threshold frozen on dev data, the final flood LoRA generates a
   natural one-to-three-sentence caption. Quality warnings may accompany the result but never veto this path by
   themselves.
2. When water-specific evidence is absent, the module bypasses free-form LoRA generation and returns exactly
   “No clear flood-related change is visible.” or “未观察到明确的洪灾相关变化。” according to the requested
   language.

Construction/removal is never described. In a mixed construction-plus-flood scene, construction is ignored and the
supported flood changes are still described. The deterministic negative sentence is a runtime safety fallback, not
a training target.

## Non-negotiable lessons from the previous disaster module

- Do not put a fragile multi-disaster classifier in front of generation when the input is already known to be flood.
- Do not mistake raw xBD labels for caption data; captions come from RSCC `change_caption`.
- Do not allow valid source captions to become null in the training manifest.
- Do not rewrite captions into a small number of safety templates.
- Do not learn casualties or destruction inferred only from water occlusion; user-authorized disaster levels,
  economic loss, causality, and permanent destruction may remain natural-caption targets.
- Do not treat building-damage masks as flood-extent masks.
- Keep all xBD `part*` crops and duplicate clusters in one split.
- Do not count absent labels as perfect F1 when reporting active-label macro scores.
- Match the native LoRA output language to the training targets.
- Make stages resumable so selector or CLI defects do not retrain completed candidates.
- Test the actual runner path layout before freezing checksums.
- Use automated provenance and validation; do not reintroduce manual approval-file gates.
- Do not describe construction, removal, or generic change as flood change.
- Do not let a warning suppress a caption when independent water-specific evidence remains.

## Data contract

The design-time RSCC snapshot contains 3,540 EBD Pakistan-flooding pairs and 1,780 xBD Midwest-flooding pairs.
Formal R0 must rebuild these counts from source data and record the matched, quarantined, and accepted totals.

Raw records are immutable. Derived records use repository-independent, source-root-relative paths with an `EBD/` or
`xBD/` prefix (rather than absolute user paths), and preserve source dataset, source split, event, scene group,
caption hash, image hashes, and evidence-extractor version. Runtime configuration resolves those two logical roots,
so EBD and xBD may be stored on different volumes without contaminating the frozen manifest.

Weak evidence labels are tri-state (`positive`, `negative`, `unknown`) with an explicit loss mask. Caption silence is
unknown, not negative. Quarantined RSCC image pairs may contribute gate hard negatives only when the quarantine
reason is mechanically auditable; quarantined text is never a LoRA target or prompt fact.

xBD official package identity is used wherever available. When RSCC has no matching official xBD `tier3` sample,
only official xBD `train` scene/duplicate groups use a fixed-seed 80/20 train/dev fallback; official `hold/test`
remains test. EBD is split deterministically by scene group. Exact and near duplicates are clustered before
splitting. Test data is never used for model, prompt, threshold, or seed selection.

## Training decision flow

1. **R0:** data audit, natural-caption safety quarantine, pseudo-change/non-flood audit, split freeze,
   null-caption check, and zero-shot baselines.
2. **R1:** evidence adapter/head capacity screen at hidden dimensions 128, 192, and 256 using seed 42.
3. **R2:** learning-rate screen at 5e-5, 1e-4, and 2e-4 using seed 42 and the selected capacity.
4. **R3:** final evidence head training with seeds 17, 42, and 73.
5. **R4:** automatic selection on source-balanced dev evidence metrics.
6. **R5:** train exactly one rank-32 attention-only QLoRA using the selected head seed.
7. **R6:** run the frozen EBD/xBD official test once and produce caption, evidence, safety, diversity, and resource
   reports.

Each stage is content-addressed and resumable. Selection can be rerun without rerunning valid completed training.

## Generation behavior

The model should produce natural one-to-three-sentence captions rather than a fixed report template. It should
describe visible new or expanded water, water color/turbidity changes, affected buildings/roads/farmland/vegetation,
coarse direction and extent, and objects that become obscured or no longer visible.

When visual support is weak, it should explicitly stay uncertain. “Not visible after the event” must not be
automatically converted to “destroyed.”

English is the single LoRA training and native generation language. Chinese output uses the existing shared-Qwen
localization path and must pass language and fact-preservation checks.

The generation prompt must encode these decisions:

- Binary change evidence is not proof of flood or disaster damage.
- Describe flooding only with water-specific evidence: a new continuous water surface, expansion from an existing
  water boundary, inundated roads/farmland, or objects partly covered or surrounded by water.
- Never describe construction/removal. If it is the only visible change, use the deterministic no-clear-flood-change
  sentence.
- Do not attribute shadow, cloud/cloud-shadow, seasonal vegetation, illumination/global-color differences,
  parallax, or registration offset to flooding.
- A before-visible/after-invisible object is obscured or not clearly visible unless structural destruction is
  directly observable after the flood.
- Do not infer casualties or exact inundated area. Disaster level, economic loss, causality, and permanent
  destruction are user-authorized when supported by evidence or training text, never from simple occlusion alone.

Public warnings include `possible_cloud_or_shadow_change`, `possible_seasonal_or_illumination_change`,
`suspected_pair_misalignment`, and `change_evidence_not_flood_specific`. Warnings express evidence limitations and
can coexist with a positive flood caption.

## Evaluation and release evidence

Evaluation compares the base Qwen, the existing generic change-captioning LoRA, and the new flood module on the same
frozen test set. It reports EBD, xBD, and source-balanced results separately.

Required metric families are:

- BLEU-1, BLEU-2, METEOR-style token-overlap F1, ROUGE-L, and CIDEr-D-style n-gram overlap;
- water-change, affected-object, spatial-relation, and obscuration F1;
- flood-specific gate precision/recall/F1, visible-damage F1, and per-source support counts;
- evidence consistency and forbidden-claim rate;
- construction-mention rate and false-flood-description rate on non-water hard negatives;
- exact duplicate rate, normalized template-cluster share, Distinct-1/2, Self-BLEU, and unique-caption ratio;
- mean/P95 inference latency, peak CUDA memory, model instance count, and model identities.

An evaluation is invalid if test identity differs from the frozen manifest, if any required prediction is missing,
or if an active label is silently omitted from metric support counts.

## Interface and integration boundary

The module contract is defined in `docs/schemas/flood-change-captioning.md`; the detailed design is in
`docs/modules/flood-change-captioning.md`. Future implementation stays within `modules/flood_change_captioning/**`.

Module-local tests will directly register the module with `ToolRegistry` to prove compatibility. Production automatic
discovery currently requires a central `MODULE_SPECS` entry in `modules/__init__.py`. Because this task forbids
changes outside the new module, that one-line integration is explicitly deferred to a separately approved system
integration commit. No backend or frontend work is part of this design.

## Acceptance boundary for this design phase

This phase is complete when the three design documents and implementation plan agree on module name, architecture,
Schema, flood-specific gate, prompt constraints, data split, search/seed workflow, single-LoRA rule, evaluation
metrics, and integration boundary. It does not create module code, training scripts, datasets, execution packages,
checkpoints, or UI changes.
