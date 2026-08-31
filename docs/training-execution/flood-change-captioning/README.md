# Flood Change Captioning: 4090 Runbook

Run this only from branch `codex/flood-change-captioning`, after confirming the frozen R0 files under
`modules/flood_change_captioning/outputs/r0/` are present and complete. Do not change the manifest, split seed,
prompt, threshold, or test records during R1-R5.

Set the local Qwen2-VL directory as `<QWEN_DIR>`. First create the visual-token cache:

```powershell
python -m modules.flood_change_captioning.scripts.prepare_features `
  --manifest modules/flood_change_captioning/outputs/r0/manifest.jsonl `
  --r0-identity modules/flood_change_captioning/outputs/r0/dataset-identity.json `
  --data-root <RSCC_ROOT> --derived-xbd-root modules/flood_change_captioning/outputs/r0/derived-xbd `
  --base-model <QWEN_DIR> --output modules/flood_change_captioning/outputs/r0/qwen_visual_tokens
```

`--output` is a cache **directory**, not a `.pt` file. R0.5 writes float16 visual tokens in resumable shards of 32
pairs, with a checksum-bound `index.json`; peak host RAM is bounded by one extraction batch plus one shard rather
than the full frozen manifest. If interrupted, rerun exactly the same command: validated shards are reused and only
missing records are extracted. Do not reuse a legacy `qwen_visual_tokens.pt` cache; it is intentionally rejected
because loading it would materialise the full cache in RAM.

Then run the fixed R1-R6 sequence. `--execute` is intentionally required. R1/R2/R3 reuse only hash-valid completed
candidates; R4 can be rerun without retraining candidates; R5 is one QLoRA run for the selected seed only.

```powershell
python -m modules.flood_change_captioning.scripts.run_pipeline --execute `
  --manifest modules/flood_change_captioning/outputs/r0/manifest.jsonl `
  --r0-identity modules/flood_change_captioning/outputs/r0/dataset-identity.json `
  --feature-cache modules/flood_change_captioning/outputs/r0/qwen_visual_tokens `
  --data-root <RSCC_ROOT> --derived-xbd-root modules/flood_change_captioning/outputs/r0/derived-xbd `
  --base-model <QWEN_DIR> --predictions <FROZEN_TEST_PREDICTIONS_JSONL>
```

The supplied test predictions must contain one non-empty caption for every frozen test `sample_id`; R6 rejects any
missing or extra record. Once R0, R5, and R6 have valid completion markers, create the immutable checksum manifest:

```powershell
python -m modules.flood_change_captioning.scripts.package_training `
  --r0-dir modules/flood_change_captioning/outputs/r0 `
  --r5-dir modules/flood_change_captioning/outputs/r5/final_lora `
  --r6-dir modules/flood_change_captioning/outputs/r6 `
  --output docs/training-execution/flood-change-captioning/delivery
```
