# Round 2 execution agent

1. Verify `SHA256SUMS` before work; treat data, base model, and source JSONL as read-only.
2. Run one `run_round2.sh` stage at a time and do not bypass failed R0, CUDA/BF16, parameter-budget, caption-quality, identity, resource, or evaluation checks.
3. Preserve event-disjoint splits and run every declared capacity/learning-rate candidate plus all three final head seeds. Selection is generated automatically from development evidence; do not create approval JSON files.
4. Before LoRA, require `r0/splits/train-caption-quality.json` with `passed: true`. Report LoRA is English-primary; Chinese is only the shared-Qwen output localization path.
5. Never enable, fabricate, export, or evaluate broad affected-area evidence.
6. Do not edit repository files, source data, base model, or generated reference/prediction/resource JSON on the training host.
