# Image Captioning

Owner: Team Member C
Version: 0.1.0
Dataset: VRSBench Caption

## Purpose

`image_captioning` accepts one remote-sensing image path and returns a Chinese or English caption. The module keeps the integration skeleton contract intact and now includes VRSBench Caption preparation, a QLoRA training launcher, and JSONL-based caption metric evaluation.

## Input

See `docs/schemas/image-captioning.md`.

Required:

- `image`: image path

Optional:

- `language`: `zh` or `en`
- `style`: `detailed`, `concise`, or `bullet_points`

## Mock Smoke

```bash
python scripts/accept_module.py --module image_captioning --smoke --mock --input-file modules/image_captioning/tests/fixtures/smoke_input.json
```

## Training Preparation

Dry-run through the module script or unified dispatcher:

```bash
python scripts/train_module.py --module image_captioning --dry-run
python modules/image_captioning/scripts/train.py --dry-run
```

Prepare VRSBench Caption JSONL without starting model training:

```bash
python modules/image_captioning/scripts/train.py --prepare-only --data-root datasets/VRSBench --prepared-output outputs/image_captioning/train.jsonl
```

Check that non-dry-run can enter the training path and load the base model:

```bash
python modules/image_captioning/scripts/train.py --init-only --data-root datasets/VRSBench --prepared-output outputs/image_captioning/train.jsonl
```

Full training uses 8-bit QLoRA by default and saves the LoRA adapter to `modules/image_captioning/weights/lora_adapter`. Model weights, datasets, prepared JSONL files, and training outputs stay local and are not committed during daily development.

## Evaluation

```bash
python modules/image_captioning/scripts/evaluate.py --dry-run
python modules/image_captioning/scripts/evaluate.py --predictions outputs/image_captioning/predictions.jsonl --references outputs/image_captioning/references.jsonl
```

The lightweight local evaluator reports BLEU-4, METEOR-style overlap, ROUGE-L, and CIDEr-style overlap. CHAIR is exposed in the result schema as `null` until object-level hallucination annotations are provided by the final evaluation pipeline.
