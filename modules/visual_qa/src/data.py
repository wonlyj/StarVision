"""Dataset preparation helpers for visual question answering."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Iterable
import json
import re

from modules.visual_qa.src.utils import build_prompt, classify_question_type


DEFAULT_ANNOTATION = "annotations.json"


def load_vqa_annotations(
    data_root: str | Path,
    annotation_file: str | Path | None = None,
) -> list[dict[str, Any]]:
    """Load VRSBench/MME-style VQA annotations."""
    root = Path(data_root).expanduser().resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"data root not found: {root}")
    annotation_path = _resolve_annotation_path(root, annotation_file)
    payload = json.loads(annotation_path.read_text(encoding="utf-8-sig"))
    records = _records_from_payload(payload)
    if not records:
        raise ValueError(f"no VQA annotations found in {annotation_path}")
    return records


def prepare_vqa_conversations(
    data_root: str | Path,
    annotation_file: str | Path | None = None,
    *,
    language: str = "zh",
    refusal_enabled: bool = True,
    source_dataset: str = "VRSBench",
) -> list[dict[str, Any]]:
    """Convert VQA annotations into Qwen2-VL single-image conversations."""
    root = Path(data_root).expanduser().resolve()
    annotations = load_vqa_annotations(root, annotation_file)
    prepared: list[dict[str, Any]] = []

    for item in annotations:
        item = _normalize_vrsbench_record(item)
        if item is None:
            continue
        image = _resolve_existing_file(root, _first_present(
            item,
            ("image", "image_id", "image_path", "filename", "file_name"),
        ), "image")
        question = _first_present(item, ("question", "query", "prompt"))
        answer = _answer_from_record(item)
        question_type = str(
            item.get("question_type")
            or item.get("type")
            or classify_question_type(question)
        )
        prompt = build_prompt(
            question=question,
            question_type=question_type,
            language=str(item.get("language") or language),
            refusal_enabled=refusal_enabled,
        )
        prepared.append({
            "id": str(item.get("id") or item.get("question_id") or image.stem),
            "image": str(image),
            "images": [str(image)],
            "question": question,
            "answer": answer,
            "question_type": question_type,
            "language": str(item.get("language") or language),
            "refusal": _is_refusal_record(item, answer),
            "source_dataset": str(item.get("source_dataset") or source_dataset),
            "messages": [
                {"role": "user", "content": prompt},
                {"role": "assistant", "content": answer},
            ],
        })

    if not prepared:
        raise ValueError("no VQA training samples were prepared")
    return prepared


def write_jsonl(records: Iterable[dict[str, Any]], output: str | Path) -> int:
    """Write prepared records to JSONL and return the row count."""
    output_path = Path(output).expanduser().resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with output_path.open("w", encoding="utf-8", newline="\n") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
            count += 1
    return count


def _resolve_annotation_path(
    root: Path,
    annotation_file: str | Path | None,
) -> Path:
    path = Path(annotation_file or DEFAULT_ANNOTATION).expanduser()
    if not path.is_absolute():
        path = root / path
    path = path.resolve()
    if not path.is_file():
        raise FileNotFoundError(f"annotation file not found: {path}")
    return path


def _records_from_payload(payload: Any) -> list[dict[str, Any]]:
    if isinstance(payload, list):
        return _expand_records([item for item in payload if isinstance(item, dict)])
    if isinstance(payload, dict):
        for key in ("annotations", "questions", "data", "samples"):
            value = payload.get(key)
            if isinstance(value, list):
                return _expand_records([
                    item for item in value if isinstance(item, dict)
                ])
        return _expand_records([payload])
    raise ValueError("annotation file must contain a JSON object or list")


def _expand_records(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    expanded: list[dict[str, Any]] = []
    for item in records:
        conversations = item.get("conversations")
        if not isinstance(conversations, list):
            expanded.append(item)
            continue
        for index in range(0, len(conversations) - 1, 2):
            user = conversations[index]
            assistant = conversations[index + 1]
            if not isinstance(user, dict) or not isinstance(assistant, dict):
                continue
            question = str(user.get("value", ""))
            if "[vqa]" not in question.lower():
                continue
            answer = str(assistant.get("value", "")).strip()
            if not answer:
                continue
            expanded.append({
                "id": f"{item.get('id', item.get('image', 'sample'))}:{index}",
                "image": item.get("image") or item.get("image_id"),
                "question": _clean_vrsbench_question(question),
                "answer": answer,
                "question_type": classify_question_type(question),
                "source_dataset": item.get("dataset", "VRSBench"),
            })
    return expanded


def _normalize_vrsbench_record(item: dict[str, Any]) -> dict[str, Any] | None:
    normalized = dict(item)
    if "question" not in normalized:
        return normalized
    if "answer" not in normalized:
        for key in ("ground_truth", "gt_answer", "label", "target"):
            value = normalized.get(key)
            if isinstance(value, str) and value.strip():
                normalized["answer"] = value
                break
    if "question_type" not in normalized and isinstance(normalized.get("type"), str):
        normalized["question_type"] = _map_vrsbench_question_type(
            str(normalized["type"])
        )
    return normalized


def _clean_vrsbench_question(value: str) -> str:
    text = value.replace("<image>", " ")
    text = re.sub(r"\[(?:vqa|caption|refer)\]", " ", text, flags=re.IGNORECASE)
    text = text.replace("A short answer to the question is", " ")
    return " ".join(text.split()).strip(" .")


def _map_vrsbench_question_type(value: str) -> str:
    text = value.lower().strip()
    if "color" in text:
        return "color"
    if "count" in text or "number" in text:
        return "quantity"
    if "position" in text or "location" in text:
        return "position"
    if "direction" in text:
        return "direction"
    if "shape" in text:
        return "shape"
    if "size" in text:
        return "size"
    if "reason" in text or "why" in text:
        return "reasoning"
    if "exist" in text or "presence" in text:
        return "presence"
    if "category" in text or "object" in text:
        return "object_category"
    if "scene" in text:
        return "scene"
    return "scene"


def _first_present(item: dict[str, Any], keys: tuple[str, ...]) -> str:
    for key in keys:
        value = item.get(key)
        if isinstance(value, str) and value.strip():
            return " ".join(value.split())
    raise ValueError(f"missing required field; expected one of: {', '.join(keys)}")


def _resolve_existing_file(root: Path, value: str, field_name: str) -> Path:
    path = Path(value).expanduser()
    candidates = [path] if path.is_absolute() else [
        root / path,
        root / "Images_train" / path.name,
        root / "Images_val" / path.name,
    ]
    for candidate in candidates:
        resolved = candidate.resolve()
        if resolved.is_file():
            return resolved
    raise FileNotFoundError(
        f"{field_name} file not found: {candidates[0].resolve()}"
    )


def _answer_from_record(item: dict[str, Any]) -> str:
    for key in ("answer", "gt_answer", "label", "target", "correct_answer"):
        value = item.get(key)
        if isinstance(value, str) and value.strip():
            return " ".join(value.split())
    choices = item.get("choices") or item.get("options")
    answer_key = item.get("answer_key") or item.get("correct_option")
    if isinstance(choices, dict) and isinstance(answer_key, str):
        value = choices.get(answer_key)
        if isinstance(value, str) and value.strip():
            return " ".join(value.split())
    if isinstance(choices, list) and isinstance(answer_key, str):
        index = ord(answer_key.upper()[0]) - ord("A")
        if 0 <= index < len(choices):
            return " ".join(str(choices[index]).split())
    raise ValueError("VQA record must include an answer or correct option")


def _is_refusal_record(item: dict[str, Any], answer: str) -> bool:
    if isinstance(item.get("refusal"), bool):
        return bool(item["refusal"])
    answer_key = str(
        item.get("answer_key")
        or item.get("correct_option")
        or ""
    ).upper()
    return answer_key == "E" or answer.strip().upper() == "E"
