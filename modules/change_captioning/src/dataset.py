"""Dataset preparation helpers for change captioning."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Iterable
import json

from modules.change_captioning.src.utils import build_prompt


DEFAULT_ANNOTATION = "annotations.json"


def load_caption_annotations(
    data_root: str | Path,
    annotation_file: str | Path | None = None,
) -> list[dict[str, Any]]:
    """Load LEVIR-MCI style caption annotations."""
    root = Path(data_root).expanduser().resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"data root not found: {root}")
    annotation_path = _resolve_annotation_path(root, annotation_file)
    payload = json.loads(annotation_path.read_text(encoding="utf-8"))
    records = _records_from_payload(payload)
    if not records:
        raise ValueError(f"no caption annotations found in {annotation_path}")
    return records


def prepare_caption_conversations(
    data_root: str | Path,
    annotation_file: str | Path | None = None,
    *,
    language: str = "zh",
    detailed: bool = True,
) -> list[dict[str, Any]]:
    """Convert annotations into Qwen2-VL dual-image conversation records."""
    root = Path(data_root).expanduser().resolve()
    annotations = load_caption_annotations(root, annotation_file)
    prompt = build_prompt(language, detailed)
    prepared: list[dict[str, Any]] = []

    for item in annotations:
        before = _resolve_existing_file(root, _first_present(
            item,
            ("image_t1", "before", "image1", "A"),
        ), "image_t1")
        after = _resolve_existing_file(root, _first_present(
            item,
            ("image_t2", "after", "image2", "B"),
        ), "image_t2")
        captions = _captions_from_record(item)
        base_id = str(item.get("id") or before.stem)
        for index, caption in enumerate(captions):
            prepared.append({
                "id": base_id,
                "caption_index": index,
                "image_t1": str(before),
                "image_t2": str(after),
                "images": [str(before), str(after)],
                "caption": caption,
                "messages": [
                    {"role": "user", "content": prompt},
                    {"role": "assistant", "content": caption},
                ],
            })

    if not prepared:
        raise ValueError("no caption training samples were prepared")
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
        return [item for item in payload if isinstance(item, dict)]
    if isinstance(payload, dict):
        for key in ("annotations", "images", "data"):
            value = payload.get(key)
            if isinstance(value, list):
                return [item for item in value if isinstance(item, dict)]
        return [payload]
    raise ValueError("annotation file must contain a JSON object or list")


def _first_present(item: dict[str, Any], keys: tuple[str, ...]) -> str:
    for key in keys:
        value = item.get(key)
        if isinstance(value, str) and value:
            return value
    raise ValueError(f"missing required field; expected one of: {', '.join(keys)}")


def _resolve_existing_file(root: Path, value: str, field_name: str) -> Path:
    path = Path(value).expanduser()
    if not path.is_absolute():
        path = root / path
    path = path.resolve()
    if not path.is_file():
        raise FileNotFoundError(f"{field_name} file not found: {path}")
    return path


def _captions_from_record(item: dict[str, Any]) -> list[str]:
    raw = (
        item.get("captions")
        or item.get("references")
        or item.get("sentences")
        or item.get("caption")
    )
    if isinstance(raw, str):
        captions = [raw]
    elif isinstance(raw, list):
        captions = [str(value) for value in raw if str(value).strip()]
    else:
        captions = []
    captions = [" ".join(caption.split()) for caption in captions]
    if not captions:
        raise ValueError("caption record must include caption(s) or references")
    return captions
