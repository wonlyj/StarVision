# Change Detection

`change_detection` segments binary changed/unchanged pixels between a
before/after remote sensing image pair. The lightweight `TinyCDLite` student
always outputs two classes: `background` and `change`.

The JSON statistics retain binary class IDs `0/1`. When requested, the PNG
preview maps those values to grayscale intensities `0/255`, so changed pixels
remain visibly distinct in browsers without inventing road/building classes.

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
      {"id": 1, "name": "change", "pixel_count": 1536}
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

The approved deployment is the second-round supervised `seed=42` checkpoint,
installed as `change_detector.pth`. It passed the default-path real acceptance
after evaluation on all 1,333 fixed validation pairs. The second-round distill
`seed=17` candidate and all first-round artifacts remain audit evidence; they
are not the default checkpoint. Selection, filename mapping, metrics, and
acceptance evidence are indexed in
[`docs/second-round-evaluation/change_detection/README.md`](../../docs/second-round-evaluation/change_detection/README.md).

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
  --class-weights 1,4 \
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

- Use `--loss-type ce_dice --class-weights 1,4 --dice-weight 0.7` to reduce
  the conservative low-recall behavior caused by change/background imbalance.
- Keep `--augment hflip,vflip,rot90` enabled for LEVIR-style paired images and
  masks.
- Compare `change_detector_best.pth` against the final checkpoint before
  delivery.
- For inference recall tuning, test `confidence_threshold: 0.3` in
  `modules/change_detection/configs/default.yaml` or pass
  `"confidence_threshold": 0.3` in the module input.

## Knowledge Distillation

Use Change-Agent/MCI as a three-class teacher. It emits raw pre-softmax logits
for `[background, road, building]`; the deployed TinyCD-Lite student remains
binary. At temperature `T`, road and building are combined with `logsumexp`, so
the binary teacher change probability exactly equals `P(road)+P(building)`.

Teacher logits are indexed with JSONL:

```json
{"id": "sample_001", "teacher_logits": "teacher_logits/sample_001.npy"}
```

Each `.npy` file must contain finite float32 raw logits shaped `[3,H,W]` and the
manifest must declare `output_kind=raw_logits` plus checkpoint/source hashes.

Run distilled TinyCD-Lite training:

Export logits directly from `seg_pre` before `argmax`. The teacher repository
and checkpoint stay outside Git:

```bash
python -m modules.change_detection.scripts.export_change_agent_logits \
  --train-jsonl outputs/change_detection/train.jsonl \
  --teacher-repo /root/autodl-tmp/teachers/ChangeAgent_repo/Multi_change \
  --teacher-checkpoint /root/autodl-tmp/teachers/MCI_model.pth \
  --output-jsonl outputs/change_detection/teacher_logits.jsonl \
  --logits-dir outputs/change_detection/teacher_logits \
  --device cuda
```

The legacy `export_teacher_logits.py` mask-to-fixed-margin route is disabled;
it produces hard pseudo labels and must not be described as distillation.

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
  --class-weights 1,4 \
  --dice-weight 0.7 \
  --augment hflip,vflip,rot90 \
  --input-size 256,256 \
  --epochs 200 \
  --batch-size 16 \
  --precision fp16
```

Distillation loss:

```text
teacher_binary = [teacher_bg / T, logsumexp(teacher_road / T, teacher_building / T)]
L_total = (1 - alpha) * hard_loss + alpha * pixel_mean_KL(student / T, teacher_binary) * T^2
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

Prediction and reference JSONL rows require unique, exactly matching `id` and
`mask`. Missing, extra or duplicate IDs fail evaluation. Metrics come from one
dataset-global confusion matrix and include change IoU/F1/precision/recall,
background IoU and mIoU.

Generate checkpoint predictions before evaluation:

```bash
python -m modules.change_detection.scripts.predict \
  --input-jsonl outputs/change_detection/val.jsonl \
  --checkpoint modules/change_detection/weights/change_detector.pth \
  --output-jsonl outputs/change_detection/predictions.jsonl \
  --masks-dir outputs/change_detection/prediction_masks
```

## Controlled Round-Two Archive

The completed single-4090 sequence, human approval gates, strict resume rules,
and artifact policy are archived in
`docs/training-execution/change_detection-round2/README.md`. Reproduction
requires the archived source identity and its `run_round2.sh`. Training from
current code requires a new versioned package instead of refreshed round-two
hashes.

## Acceptance

```bash
python -m pytest modules/change_detection/tests -q
python scripts/accept_module.py --module change_detection --json
```
