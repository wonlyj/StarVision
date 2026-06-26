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

Prepare training conversations:

```bash
python -m modules.visual_qa.scripts.train \
  --prepare-only \
  --data-root /path/to/VRSBench \
  --annotation-file annotations.json \
  --prepared-output outputs/visual_qa/train.jsonl
```

MME-RealWorld style `answer_key`/`correct_option` fields are accepted; an `E`
option is converted into a refusal sample.

## Training

Run QLoRA training on AutoDL after preparing JSONL:

```bash
python -m modules.visual_qa.scripts.train \
  --train-jsonl outputs/visual_qa/train.jsonl \
  --base-model Qwen/Qwen2-VL-2B-Instruct \
  --output modules/visual_qa/weights/lora_adapter \
  --use-4bit \
  --epochs 3 \
  --batch-size 1
```

The collator masks prompt tokens in `labels`, so loss is applied only to the
target answer.

## Evaluation

Evaluate generated predictions against references:

```bash
python -m modules.visual_qa.scripts.evaluate \
  --predictions outputs/visual_qa/predictions.jsonl \
  --references outputs/visual_qa/references.jsonl \
  --output outputs/visual_qa/metrics.json
```

Prediction rows require `id` and `answer`. Reference rows require `id`,
`answer`, and optionally `question_type` plus `refusal`.

## Acceptance

```bash
python -m pytest modules/visual_qa/tests -q
python scripts/accept_module.py --module visual_qa
python scripts/accept_module.py --module visual_qa --smoke --mock \
  --input-file modules/visual_qa/tests/fixtures/smoke_input.json
```
