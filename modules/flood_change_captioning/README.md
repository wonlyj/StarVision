# Flood Change Captioning

`flood_change_captioning` describes visible, water-specific flood changes between ordered remote-sensing images.
It does not classify disasters, segment flood extent, estimate precise inundated area, report casualties, or describe
construction/removal. Disaster level, loss, causality, and permanent destruction may be described only when directly
supported by visible evidence and the frozen model output.

The module has two paths. Reliable water-specific evidence activates the single flood LoRA for a natural English
caption (and controlled Chinese translation when requested). Without such evidence it returns the fixed,
language-specific no-clear-flood-change caption. Construction and removal are never described.

Production requires the shared Qwen runtime, a trained evidence checkpoint, a single final LoRA, and frozen gating
thresholds. Missing production weights are errors; mock operation must be explicitly enabled for tests.

Before R1-R3, run `scripts.prepare_features` on the 4090 host with the frozen R0 manifest and a local Qwen2-VL
directory. The command writes an identity-bound, float16 **sharded** visual-token cache; it never falls back to a
second base model. Evidence training loads one validated shard at a time. If cache extraction is interrupted, rerun
the same command to reuse verified shards; legacy monolithic `.pt` caches are rejected and must be rebuilt.

For report-only text evaluation, `scripts.evaluate --caption-metrics` computes dependency-free BLEU-1, BLEU-2,
METEOR-style token-overlap F1, ROUGE-L, and CIDEr-D-style n-gram overlap from frozen predictions. Run it to a
separate directory so an immutable R6 delivery is never modified.

The central module registry is intentionally not modified on this branch. Module-local tests register an instance
directly with `ToolRegistry`.
