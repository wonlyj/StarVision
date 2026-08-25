# Change Captioning

`change_captioning` describes semantic changes between a before/after remote
sensing image pair. The module inherits `BaseModule`, accepts the shared
`SharedMLLMRuntime`, and exposes deterministic `mock_mode` for CLI and
integration smoke tests.

## Runtime Contract

Input schema:

```json
{
  "image_t1": "path/to/before.png",
  "image_t2": "path/to/after.png",
  "language": "zh",
  "detailed": true
}
```

Output schema:

```json
{
  "status": "success",
  "module": "change_captioning",
  "caption": "generated change description",
  "language": "zh",
  "word_count": 12
}
```

Production inference uses Qwen2-VL style dual-image prompts. The prompt always
contains exactly two `<image>` tokens, one for `image_t1` and one for `image_t2`.
When token ids are returned by `generate`, postprocessing slices off the prompt
length and decodes only newly generated tokens.

## Weights

- Base model: `Qwen/Qwen2-VL-2B-Instruct`
- Adapter output: `modules/change_captioning/weights/lora_adapter`
- Config key: `adapter_path`

## Data Preparation

Expected annotation shape:

```json
[
  {
    "id": "sample_001",
    "image_t1": "A/sample_001.png",
    "image_t2": "B/sample_001.png",
    "captions": [
      "A new building appears beside the road."
    ]
  }
]
```

Prepare training conversations:

```bash
python -m modules.change_captioning.scripts.train \
  --prepare-only \
  --data-root /path/to/LEVIR-MCI \
  --annotation-file annotations.json \
  --prepared-output outputs/change_captioning/train.jsonl
```

Each JSONL row includes absolute image paths, a two-image prompt, and the target
caption in `messages`.

For controlled round-two training, prepare a deterministic pair-level,
`changeflag`-stratified fit/dev split directly from the MCI caption metadata:

```bash
python -m modules.change_captioning.scripts.train \
  --prepare-round2 \
  --data-root datasets/LEVIR-MCI-dataset \
  --annotation-file LevirCCcaptions.json \
  --fit-output outputs/change_captioning/round2/fit.jsonl \
  --dev-output outputs/change_captioning/round2/dev.jsonl \
  --language en \
  --split-seed 20260710 \
  --augmentation-seed 3407
```

All five captions for one image pair stay in the same subset. Round-two seeds
are independent: the split seed controls fit/dev membership, the augmentation
seed records the fixed augmentation policy, and the model seed controls model
initialization and trainer sampling.

## Training

### Round-two status

The approved round-two deployment is `seed=17`, rank 32, attention-only. Its
adapter is installed at the default repository-relative path
`modules/change_captioning/weights/lora_adapter` and has passed default-path
real acceptance. The two pre-existing tests whose old assumptions conflict
with the selected adapter have an explicit disposition record. Selection,
test disposition, samples, and acceptance evidence are indexed in
[`docs/second-round-evaluation/change_captioning/README.md`](../../docs/second-round-evaluation/change_captioning/README.md).

The command below supports local development and compatibility checks. The
completed round-two run is archived under
`docs/training-execution/change_captioning-round2/README.md`; reproducing it
requires its historical source identity and approval gates. Training from the
current code must create a new versioned package instead of refreshing the
round-two manifest or hashes.

Run QLoRA training on AutoDL after preparing the JSONL file:

```bash
python -m modules.change_captioning.scripts.train \
  --train-jsonl outputs/change_captioning/train.jsonl \
  --base-model Qwen/Qwen2-VL-2B-Instruct \
  --output modules/change_captioning/weights/lora_adapter \
  --use-4bit \
  --epochs 3 \
  --batch-size 1
```

The trainer masks prompt tokens in `labels`, so loss is applied only to target
caption tokens.

Controlled training also accepts `--eval-jsonl`, `--model-seed`,
`--changed-pair-weight`, `--early-stopping-patience`,
`--checkpoint-save-steps`, `--checkpoint-save-total-limit`, and
`--resume-from-checkpoint`. When dev data is provided, the trainer evaluates
each epoch and retains the best `eval_loss` checkpoint. Controlled round two
also writes a complete Trainer checkpoint every 500 optimizer steps, retains
at most three checkpoints, and can resume only from a complete checkpoint
inside the same adapter output. Formal recovery must still go through the
round-two wrapper so candidate, seed, data, config, and evidence identity are
validated. Legacy training keeps changed oversampling disabled unless
`--changed-pair-weight` is explicitly supplied.

Prepared JSONL files may use absolute image paths, or paths relative to one
portable dataset root. For relative paths, pass `--image-root` so the training
collator resolves every image beneath that root; paths that escape the root are
rejected. This lets a dataset bundle move between machines without rewriting
its JSONL annotations.

## Evaluation

Evaluate generated predictions against references:

```bash
python -m modules.change_captioning.scripts.evaluate \
  --predictions outputs/change_captioning/predictions.jsonl \
  --references outputs/change_captioning/references.jsonl \
  --output outputs/change_captioning/metrics.json
```

Prediction JSONL rows require `id` and `caption`. Reference rows require the
same `id` plus `references`, `captions`, or `caption`.

Generate real English predictions and require complete, changed/no-change
stratified coverage on the official MCI val split:

```bash
python -m modules.change_captioning.scripts.evaluate \
  --generate-predictions \
  --data-root datasets/LEVIR-MCI-dataset \
  --annotation-file LevirCCcaptions.json \
  --split val \
  --adapter-path modules/change_captioning/weights/lora_adapter \
  --base-model models/Qwen2-VL-2B-Instruct \
  --language en \
  --predictions outputs/change_captioning/round2/val-predictions.jsonl \
  --references outputs/change_captioning/round2/val-references.jsonl \
  --output outputs/change_captioning/round2/val-metrics.json \
  --stratify-field changeflag \
  --require-complete \
  --expected-samples 1333
```

The metric report includes coverage, raw/valid/unique JSONL row audits, timing
coverage, overall proxy metrics, changed/no-change strata, and normalized
change-status accuracy. Blank ids, blank captions/references, non-object JSONL
rows, and duplicate ids fail explicitly. Round-two generation refuses the test
split.

## Acceptance

```bash
python -m pytest modules/change_captioning/tests -q
python scripts/accept_module.py --module change_captioning --json
```
