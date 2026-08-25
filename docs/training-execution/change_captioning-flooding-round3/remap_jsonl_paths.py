"""Copy a prepared JSONL while remapping exact absolute image-path prefixes."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def parse_mapping(value: str) -> tuple[str, str]:
    old, separator, new = value.partition("=")
    if not separator or not old or not new:
        raise argparse.ArgumentTypeError("mapping must be OLD_PREFIX=NEW_PREFIX")
    return old.rstrip("/\\"), new.rstrip("/\\")


def remap(path_value: str, mappings: list[tuple[str, str]]) -> str:
    normalized = path_value.replace("\\", "/")
    for old, new in mappings:
        old_normalized = old.replace("\\", "/")
        if normalized == old_normalized or normalized.startswith(old_normalized + "/"):
            suffix = normalized[len(old_normalized):].lstrip("/")
            return str(Path(new) / suffix)
    raise ValueError(f"no mapping matches image path: {path_value}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--map", required=True, action="append", type=parse_mapping)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(f"refusing to overwrite {args.output}")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with args.input.open("r", encoding="utf-8") as source, args.output.open("w", encoding="utf-8", newline="\n") as output:
        for line_number, line in enumerate(source, start=1):
            if not line.strip():
                continue
            row = json.loads(line)
            images = row.get("images")
            if images != [row.get("image_t1"), row.get("image_t2")] or not isinstance(images, list) or len(images) != 2:
                raise ValueError(f"line {line_number}: malformed image fields")
            remapped_images = [remap(str(image), args.map) for image in images]
            row["image_t1"], row["image_t2"] = remapped_images
            row["images"] = remapped_images
            output.write(json.dumps(row, ensure_ascii=False) + "\n")
            count += 1
    print(json.dumps({"input": str(args.input), "output": str(args.output), "records": count}, ensure_ascii=False))


if __name__ == "__main__":
    main()
