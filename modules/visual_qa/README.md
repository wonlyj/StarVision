# Visual QA

`visual_qa` answers natural-language questions about one remote-sensing image.
It inherits `BaseModule`, uses the shared MLLM runtime with a module LoRA
adapter, and exposes deterministic `mock_mode` for integration smoke tests.

## Runtime Contract

Input schema:

```json
{
  "image": "path/to/scene.png",
  "question": "图中有什么？",
  "question_type": "scene",
  "language": "zh"
}
```

Output schema:

```json
{
  "status": "success",
  "module": "visual_qa",
  "answer": "遥感场景",
  "question_type": "scene",
  "confidence": 0.8,
  "refusal": false
}
```

Production inference requires `modules/visual_qa/weights/lora_adapter`.
If the adapter is missing, initialization raises a clear error instead of
falling back to a random or bare model. Use `mock_mode=true` only for local
contract and smoke testing.

## Data Preparation

Expected annotation shape:

```json
[
  {
    "id": "sample_001",
    "image": "Images/sample_001.png",
    "question": "How many ships are visible?",
    "answer": "2",
    "question_type": "quantity"
  }
]
```

Prepare VRSBench conversations with official human QA types:

```bash
python -m modules.visual_qa.scripts.train \
  --prepare-only \
  --data-root /path/to/VRSBench \
  --annotation-file VRSBench_train.json \
  --language en \
  --prepared-output outputs/visual_qa/train.jsonl
```

Create an image-disjoint deterministic train/dev split:

```bash
python -m modules.visual_qa.scripts.train \
  --split-only \
  --train-jsonl outputs/visual_qa/train.jsonl \
  --manifest-dir outputs/visual_qa/manifests \
  --split-seed 20260713 \
  --augmentation-seed 20260714 \
  --dev-ratio 0.1
```

The prepared rows preserve both `raw_question_type` and canonical
`question_type`. MME-RealWorld is filtered to the Remote Sensing subtask;
multiple-choice answers are converted to answer text and option E becomes an
explicit refusal. MME support is implemented but is not part of the fixed
round-two screening matrix.

## Training

### Round-two status

The approved round-two deployment is `clean_weak_rebalance_v1 seed=42`. Its
adapter is installed at the default repository-relative path
`modules/visual_qa/weights/lora_adapter` and passed the fixed-sample and
default-path real acceptance checks. Selection, samples, and acceptance
evidence are indexed in
[`docs/second-round-evaluation/visual_qa/README.md`](../../docs/second-round-evaluation/visual_qa/README.md).

The command below is for local development and compatibility checks only. The
completed round-two run is archived under
`docs/training-execution/visual_qa-round2/README.md`; reproducing it requires
the archived source identity plus its screening and human-selection gates.
Training from current code must create a new versioned package.

Run QLoRA training only after dry-run and init-only validation:

```bash
python -m modules.visual_qa.scripts.train \
  --train-jsonl outputs/visual_qa/manifests/train.jsonl \
  --validation-jsonl outputs/visual_qa/manifests/dev.jsonl \
  --base-model Qwen/Qwen2-VL-2B-Instruct \
  --output modules/visual_qa/weights/lora_adapter \
  --run-dir outputs/visual_qa/run \
  --precision 8bit \
  --compute-dtype bf16 \
  --language en \
  --epochs 1 \
  --batch-size 4 \
  --gradient-accumulation-steps 2 \
  --learning-rate 1e-4 \
  --seed 42 \
  --split-seed 20260713 \
  --augmentation-seed 20260714 \
  --checkpoint-metric eval_loss
```

The collator derives prompt positions from attention masks and verifies that
Qwen chat-template prompt tokens are the exact prefix of the full sequence.
This keeps loss answer-only for both left- and right-padded batches. Type
rebalancing is deterministic from `augmentation_seed`; model randomness uses
the independent `seed`.

## Evaluation

Generate predictions through the production shared-MLLM path and evaluate:

```bash
python -m modules.visual_qa.scripts.evaluate \
  --generate \
  --predictions outputs/visual_qa/predictions.jsonl \
  --references outputs/visual_qa/references.jsonl \
  --adapter-path modules/visual_qa/weights/lora_adapter \
  --base-model /path/to/Qwen2-VL-2B-Instruct \
  --precision int4 \
  --language en \
  --local-files-only \
  --require-complete \
  --output outputs/visual_qa/metrics.json
```

Prediction rows require `id` and `answer`. Reference rows require `id`,
`answer`, and optionally `question_type`, `acceptable_answers`, and explicit
boolean `refusal`. Evaluation reports strict accuracy, conservative equivalent
accuracy, canonical per-type metrics and per-type sample counts. Refusal
accuracy is `null` when references do not contain explicit refusal labels.
`--require-complete` rejects missing or unexpected prediction IDs.

The archived Linux 4090 protocol and human approval gate for the completed
round are defined in `docs/training-execution/visual_qa-round2/`.

## Acceptance

```bash
python -m pytest modules/visual_qa/tests -q
python scripts/accept_module.py --module visual_qa
python scripts/accept_module.py --module visual_qa --smoke --mock \
  --input-file modules/visual_qa/tests/fixtures/smoke_input.json
```
