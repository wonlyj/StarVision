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

Current local delivery status on the team lead machine:

- Recommended distilled checkpoint:
  `modules/change_detection/weights/change_detector_ca_best_distill.pth`
- Supervised baseline checkpoint:
  `modules/change_detection/weights/change_detector_best.pth`

The team lead treats these first-round supervised/distilled artifacts as the
end marker for first-round training. This does not mean the module has reached
the final MIoU target; second-round quality improvement remains open.

The code-level default remains `change_detector.pth`. For production checks,
either copy/rename the recommended distilled checkpoint to that default name or
set `modules.change_detection.checkpoint` explicitly.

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
  --val-jsonl outputs/change_detection/val.jsonl \
  --output modules/change_detection/weights/change_detector.pth \
  --best-output modules/change_detection/weights/change_detector_best.pth \
  --input-size 256,256 \
  --epochs 200 \
  --batch-size 16 \
  --loss-type ce_dice \
  --class-weights 1,4,4 \
  --dice-weight 0.7 \
  --augment hflip,vflip,rot90 \
  --precision fp16
```

The loop loads RGB pairs and nearest-neighbour masks, optimizes cross entropy,
Dice/focal variants for imbalanced changed pixels, and saves a checkpoint with
`state_dict` and training metadata. When `--val-jsonl` and `--best-output` are
provided, validation mIoU is computed after each epoch and the best checkpoint
is saved separately from the final checkpoint.

Recommended first pass after the 4090 supervised baseline:

- Use `--loss-type ce_dice --class-weights 1,4,4 --dice-weight 0.7` to reduce
  the conservative low-recall behavior caused by change/background imbalance.
- Keep `--augment hflip,vflip,rot90` enabled for LEVIR-style paired images and
  masks.
- Compare `change_detector_best.pth` against the final checkpoint before
  delivery.
- For inference recall tuning, test `confidence_threshold: 0.3` in
  `modules/change_detection/configs/default.yaml` or pass
  `"confidence_threshold": 0.3` in the module input.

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

First export teacher logits from the external MCI/Change-Agent teacher. Put the
teacher repository and checkpoint on AutoDL or local storage outside Git, then
pass the command template that produces one mask for each image pair:

```bash
python -m modules.change_detection.scripts.export_teacher_logits \
  --train-jsonl outputs/change_detection/train.jsonl \
  --teacher-command "python /root/autodl-tmp/Change-Agent/Multi_change/predict.py --imgA_path {image_t1} --imgB_path {image_t2} --mask_save_path {mask_output}" \
  --teacher-checkpoint /root/autodl-tmp/teachers/MCI_model.pth \
  --output-jsonl outputs/change_detection/teacher_logits.jsonl \
  --logits-dir outputs/change_detection/teacher_logits \
  --mask-dir outputs/change_detection/teacher_masks
```

The `{image_t1}`, `{image_t2}`, `{mask_output}`, `{mask}`, `{id}`, and
`{teacher_checkpoint}` placeholders are replaced per sample. If your teacher CLI
accepts a checkpoint argument, include `{teacher_checkpoint}` in the command
template.

```bash
python -m modules.change_detection.scripts.train \
  --train-jsonl outputs/change_detection/train.jsonl \
  --val-jsonl outputs/change_detection/val.jsonl \
  --distill \
  --teacher-logits-jsonl outputs/change_detection/teacher_logits.jsonl \
  --output modules/change_detection/weights/change_detector.pth \
  --best-output modules/change_detection/weights/change_detector_best.pth \
  --alpha 0.3 \
  --temperature 4.0 \
  --loss-type ce_dice \
  --class-weights 1,4,4 \
  --dice-weight 0.7 \
  --augment hflip,vflip,rot90 \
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
