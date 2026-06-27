# Image Captioning

Owner: Team Member C
Version: 0.1.0
Dataset: VRSBench Caption

## Purpose

`image_captioning` accepts one remote-sensing image path and returns a Chinese or English caption. The current branch contains the integration skeleton: BaseModule wiring, strict Schema fields, deterministic mock inference, and dry-run training/evaluation entry points.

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

## Training

Skeleton dry-run:

```bash
python scripts/train_module.py --module image_captioning --dry-run
python modules/image_captioning/scripts/train.py --dry-run
```

Real QLoRA training will be added in the training-preparation phase. Model weights and LoRA adapters stay under `modules/image_captioning/weights/` locally and are not committed during daily development.
