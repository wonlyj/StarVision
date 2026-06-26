# Change Detection

`change_detection` segments changed pixels between a before/after remote sensing
image pair. The module inherits `BaseModule`, keeps deterministic `mock_mode`
for center-dispatch smoke tests, and uses `TinyCDLite` for local supervised
training and checkpoint-backed inference.

## Runtime Contract

Input schema:

```json
{
  "image_t1": "path/to/before.png",
  "image_t2": "path/to/after.png",
  "return_mask_image": true,
  "confidence_threshold": 0.5
}
```

Output schema:

```json
{
  "status": "success",
  "module": "change_detection",
  "change_mask_data": {
    "mask_array_shape": [256, 256],
    "classes": [
      {"id": 0, "name": "background", "pixel_count": 64000},
      {"id": 1, "name": "road", "pixel_count": 512},
      {"id": 2, "name": "building", "pixel_count": 1024}
    ]
  },
  "changed_objects": [],
  "estimated_miou": 0.82
}
```

## Weights

- Checkpoint path: `modules/change_detection/weights/change_detector.pth`
- Config key: `checkpoint`
- Missing production weights fail clearly. Use `mock_mode: true` only for smoke
  tests and center-dispatch integration.

## Data Preparation

Expected annotation shape:

```json
[
  {
    "id": "sample_001",
    "image_t1": "A/sample_001.png",
    "image_t2": "B/sample_001.png",
    "mask": "label/sample_001.png"
  }
]
```

If `annotations.json` is missing, the preparation helper scans LEVIR-style
`A/`, `B/`, and `label/` folders by matching file stems.

Prepare a training manifest:

```bash
python -m modules.change_detection.scripts.train \
  --prepare-only \
  --data-root /path/to/LEVIR-MCI \
  --annotation-file annotations.json \
  --prepared-output outputs/change_detection/train.jsonl
```

Each JSONL row contains absolute `image_t1`, `image_t2`, `images`, and `mask`
paths.

## Training

Run supervised TinyCD-Lite training:

```bash
python -m modules.change_detection.scripts.train \
  --train-jsonl outputs/change_detection/train.jsonl \
  --output modules/change_detection/weights/change_detector.pth \
  --input-size 256,256 \
  --epochs 200 \
  --batch-size 16 \
  --precision fp16
```

The loop loads RGB pairs and nearest-neighbour masks, optimizes cross entropy,
and saves a checkpoint with `state_dict` and training metadata.

## Knowledge Distillation

Use the MCI model from Change-Agent as the preferred teacher for the first
distillation run. The teacher runs outside the StarVision runtime, usually on
AutoDL, and writes cached logits for the fixed LEVIR-MCI training split. The
deployed StarVision module still uses only the lightweight `TinyCDLite` student.

Teacher logits are indexed with JSONL:

```json
{"id": "sample_001", "teacher_logits": "teacher_logits/sample_001.npy"}
```

Each `.npy` file must store logits shaped `[C, H, W]`; `C` must match the
student class count. Relative paths are resolved from the teacher JSONL file.

Run distilled TinyCD-Lite training:

```bash
python -m modules.change_detection.scripts.train \
  --train-jsonl outputs/change_detection/train.jsonl \
  --distill \
  --teacher-logits-jsonl outputs/change_detection/teacher_logits.jsonl \
  --output modules/change_detection/weights/change_detector.pth \
  --alpha 0.3 \
  --temperature 4.0 \
  --input-size 256,256 \
  --epochs 200 \
  --batch-size 16 \
  --precision fp16
```

Distillation loss:

```text
L_total = alpha * CE(student_logits, gt_mask)
        + (1 - alpha) * KL(student_logits / T, teacher_logits / T) * T^2
```

Teacher checkpoints, teacher logits, logs, and final student `.pth` weights are
training artifacts. Do not commit them to Git; keep them in local or AutoDL
storage such as `outputs/change_detection/`,
`modules/change_detection/weights/`, or `/root/autodl-tmp/teachers/` until the
team lead decides on Git LFS or external distribution.

## Evaluation

Evaluate prediction masks against references:

```bash
python -m modules.change_detection.scripts.evaluate \
  --predictions outputs/change_detection/predictions.jsonl \
  --references outputs/change_detection/references.jsonl \
  --output outputs/change_detection/metrics.json
```

Prediction and reference JSONL rows require `id` and `mask`. Non-zero mask
pixels are treated as changed for binary mIoU, precision, recall, and F1.

## Acceptance

```bash
python -m pytest modules/change_detection/tests -q
python scripts/accept_module.py --module change_detection --json
```
