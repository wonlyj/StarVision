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

## Training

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

## Acceptance

```bash
python -m pytest modules/change_captioning/tests -q
python scripts/accept_module.py --module change_captioning --json
```
