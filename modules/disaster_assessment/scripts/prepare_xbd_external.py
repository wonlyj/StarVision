"""Prepare selected xBD test/hold events for frozen external evaluation."""

from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import io
import json
from pathlib import Path, PurePosixPath
import re
import tarfile
from typing import Any, Mapping, Sequence

import numpy as np
from PIL import Image

from modules.disaster_assessment.src.data import (
    DAMAGE_LABEL_MAP_ID,
    HAZARD_TAXONOMY_ID,
)
from modules.disaster_assessment.src.xbd_external import (
    PART_BOXES,
    crop_rscc_parts,
    rasterize_damage_mask,
)


PROJECT_ROOT = Path(__file__).resolve().parents[3]
ALLOWED_ARCHIVES = (
    "test_images_labels_targets.tar.gz",
    "hold_images_labels_targets.tar.gz",
)
EVENT_TO_HAZARD = {
    "mexico-earthquake": "earthquake",
    "midwest-flooding": "flood",
    "nepal-flooding": "flood",
}
_ASSET_NAME = re.compile(
    r"^(?P<pair>.+_\d+)_(?P<phase>pre|post)_disaster\.(?P<suffix>png|json)$"
)


def _sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _atomic_json(path: Path, payload: Mapping[str, Any]) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def _atomic_jsonl(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
    temporary.replace(path)


def _archive_directory(root: Path) -> Path:
    candidate = root / "data"
    if all((candidate / name).is_file() for name in ALLOWED_ARCHIVES):
        return candidate
    if all((root / name).is_file() for name in ALLOWED_ARCHIVES):
        return root
    raise FileNotFoundError(
        "xBD archive root must contain test and hold images_labels_targets archives"
    )


def _require_external_output(output: Path) -> None:
    try:
        output.resolve().relative_to(PROJECT_ROOT.resolve())
    except ValueError:
        return
    raise ValueError("xBD prepared output directory must be outside repository")


def _event_for_pair(pair_id: str) -> str | None:
    for event in EVENT_TO_HAZARD:
        if pair_id.startswith(event + "_"):
            return event
    return None


def _selected_member(member_name: str) -> tuple[str, str, str, str] | None:
    path = PurePosixPath(member_name.replace("\\", "/"))
    if len(path.parts) != 3:
        return None
    upstream_split, kind, filename = path.parts
    if upstream_split not in {"test", "hold"} or kind not in {"images", "labels"}:
        return None
    matched = _ASSET_NAME.fullmatch(filename)
    if matched is None:
        return None
    pair_id = matched.group("pair")
    event = _event_for_pair(pair_id)
    if event is None:
        return None
    phase = matched.group("phase")
    suffix = matched.group("suffix")
    if kind == "images" and suffix != "png":
        return None
    if kind == "labels" and (suffix != "json" or phase != "post"):
        return None
    return upstream_split, kind, pair_id, phase


def _pair_state(
    pairs: dict[tuple[str, str], dict[str, Any]],
    *,
    upstream_split: str,
    pair_id: str,
) -> dict[str, Any]:
    key = (upstream_split, pair_id)
    if key not in pairs:
        event = _event_for_pair(pair_id)
        if event is None:
            raise ValueError(f"unsupported xBD pair '{pair_id}'")
        pairs[key] = {
            "upstream_split": upstream_split,
            "pair_id": pair_id,
            "event_id": event,
            "image_paths": {},
            "image_sha256": {},
            "mask_paths": {},
            "mask_sha256": {},
            "label_sha256": None,
        }
    return pairs[key]


def _save_image_parts(
    payload: bytes,
    *,
    output_dir: Path,
    event_id: str,
    pair_id: str,
    phase: str,
) -> tuple[dict[str, str], dict[str, str]]:
    try:
        with Image.open(io.BytesIO(payload)) as source:
            image = source.convert("RGB")
    except OSError as error:
        raise ValueError(f"xBD image cannot be decoded for '{pair_id}'") from error
    parts = crop_rscc_parts(image)
    paths: dict[str, str] = {}
    hashes: dict[str, str] = {}
    directory = output_dir / "images-w512-h512" / event_id
    directory.mkdir(parents=True, exist_ok=True)
    for part_id, part in parts.items():
        path = directory / f"{pair_id}_{phase}_disaster_{part_id}.png"
        part.save(path, format="PNG")
        paths[part_id] = path.relative_to(output_dir).as_posix()
        hashes[part_id] = _sha256_file(path)
    return paths, hashes


def _save_mask_parts(
    payload: bytes,
    *,
    output_dir: Path,
    event_id: str,
    pair_id: str,
) -> tuple[dict[str, str], dict[str, str]]:
    try:
        label = json.loads(payload)
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise ValueError(f"xBD label is invalid JSON for '{pair_id}'") from error
    if not isinstance(label, Mapping):
        raise ValueError(f"xBD label must be an object for '{pair_id}'")
    metadata = label.get("metadata")
    if not isinstance(metadata, Mapping):
        raise ValueError(f"xBD label lacks metadata for '{pair_id}'")
    if metadata.get("disaster") != event_id:
        raise ValueError(f"xBD label event mismatch for '{pair_id}'")
    if int(metadata.get("width", 0)) != 1024 or int(metadata.get("height", 0)) != 1024:
        raise ValueError(f"xBD label must describe a 1024x1024 image for '{pair_id}'")
    features = label.get("features")
    xy = features.get("xy") if isinstance(features, Mapping) else None
    if not isinstance(xy, list):
        raise ValueError(f"xBD label lacks features.xy for '{pair_id}'")
    mask = Image.fromarray(
        rasterize_damage_mask(
            xy,
            size=(1024, 1024),
            unknown_value=0,
        )
    )
    directory = output_dir / "damage-masks-w512-h512" / event_id
    directory.mkdir(parents=True, exist_ok=True)
    paths: dict[str, str] = {}
    hashes: dict[str, str] = {}
    for part_id, part in crop_rscc_parts(mask).items():
        path = directory / f"{pair_id}_post_disaster_{part_id}.png"
        part.save(path, format="PNG")
        paths[part_id] = path.relative_to(output_dir).as_posix()
        hashes[part_id] = _sha256_file(path)
    return paths, hashes


def _scan_archives(archive_dir: Path, output_dir: Path) -> tuple[list[dict[str, Any]], dict[str, str]]:
    pairs: dict[tuple[str, str], dict[str, Any]] = {}
    archive_hashes: dict[str, str] = {}
    for archive_name in ALLOWED_ARCHIVES:
        archive_path = archive_dir / archive_name
        archive_hashes[archive_name] = _sha256_file(archive_path)
        with tarfile.open(archive_path, mode="r|gz") as archive:
            for member in archive:
                if not member.isfile():
                    continue
                selected = _selected_member(member.name)
                if selected is None:
                    continue
                upstream_split, kind, pair_id, phase = selected
                extracted = archive.extractfile(member)
                if extracted is None:
                    raise ValueError(f"cannot read xBD archive member '{member.name}'")
                payload = extracted.read()
                state = _pair_state(
                    pairs,
                    upstream_split=upstream_split,
                    pair_id=pair_id,
                )
                if kind == "images":
                    if phase in state["image_paths"]:
                        raise ValueError(f"duplicate xBD {phase} image for '{pair_id}'")
                    paths, hashes = _save_image_parts(
                        payload,
                        output_dir=output_dir,
                        event_id=state["event_id"],
                        pair_id=pair_id,
                        phase=phase,
                    )
                    state["image_paths"][phase] = paths
                    state["image_sha256"][phase] = {
                        "source": _sha256_bytes(payload),
                        "parts": hashes,
                    }
                else:
                    if state["label_sha256"] is not None:
                        raise ValueError(f"duplicate xBD post label for '{pair_id}'")
                    paths, hashes = _save_mask_parts(
                        payload,
                        output_dir=output_dir,
                        event_id=state["event_id"],
                        pair_id=pair_id,
                    )
                    state["mask_paths"] = paths
                    state["mask_sha256"] = hashes
                    state["label_sha256"] = _sha256_bytes(payload)
    return list(pairs.values()), archive_hashes


def _manifest_rows(pairs: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for pair in sorted(
        pairs,
        key=lambda item: (
            str(item["upstream_split"]),
            str(item["event_id"]),
            str(item["pair_id"]),
        ),
    ):
        pair_id = str(pair["pair_id"])
        if set(pair["image_paths"]) != {"pre", "post"} or not pair["mask_paths"]:
            raise ValueError(f"incomplete xBD image/label pair '{pair_id}'")
        source_identity = hashlib.sha256(
            (
                str(pair["image_sha256"]["pre"]["source"])
                + str(pair["image_sha256"]["post"]["source"])
                + str(pair["label_sha256"])
            ).encode("ascii")
        ).hexdigest()
        for part_id in PART_BOXES:
            rows.append(
                {
                    "sample_id": (
                        f"xbd:{pair['upstream_split']}:{pair['event_id']}:"
                        f"{pair_id}:{part_id}"
                    ),
                    "event_id": str(pair["event_id"]),
                    "location_id": pair_id,
                    "original_pair_id": pair_id,
                    "part_id": part_id,
                    "upstream_split": str(pair["upstream_split"]),
                    "split": "test",
                    "image_t1": pair["image_paths"]["pre"][part_id],
                    "image_t2": pair["image_paths"]["post"][part_id],
                    "hazard_labels": [EVENT_TO_HAZARD[str(pair["event_id"])]],
                    "affected_mask": None,
                    "damage_mask": pair["mask_paths"][part_id],
                    "captions": [],
                    "source_dataset": "xBD",
                    "license_id": "xview2-data-use-terms",
                    "source_sha256": source_identity,
                    "taxonomy_id": HAZARD_TAXONOMY_ID,
                    "label_map_id": DAMAGE_LABEL_MAP_ID,
                    "evaluation_only": True,
                    "file_sha256": {
                        "image_t1": pair["image_sha256"]["pre"]["parts"][part_id],
                        "image_t2": pair["image_sha256"]["post"]["parts"][part_id],
                        "damage_mask": pair["mask_sha256"][part_id],
                        "post_label": pair["label_sha256"],
                    },
                }
            )
    return rows


def prepare_archives(archive_root: Path, output_dir: Path) -> dict[str, Any]:
    archive_dir = _archive_directory(archive_root.resolve())
    output = output_dir.resolve()
    _require_external_output(output)
    output.mkdir(parents=True, exist_ok=True)
    pairs, archive_hashes = _scan_archives(archive_dir, output)
    rows = _manifest_rows(pairs)
    if not rows:
        raise ValueError("xBD archives contain no allowed external-test samples")
    _atomic_jsonl(output / "manifest.jsonl", rows)
    audit = {
        "module": "disaster_assessment",
        "stage": "xbd-external-prepare",
        "evaluation_only": True,
        "archives": archive_hashes,
        "allowed_events": EVENT_TO_HAZARD,
        "upstream_splits": sorted({str(row["upstream_split"]) for row in rows}),
        "original_pairs": len(pairs),
        "crops": len(rows),
        "per_event_crops": dict(sorted(Counter(str(row["event_id"]) for row in rows).items())),
        "manifest_sha256": _sha256_file(output / "manifest.jsonl"),
        "failures": [],
    }
    _atomic_json(output / "audit.json", audit)
    return audit


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Prepare xBD frozen external test data")
    parser.add_argument("--archive-root", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--dry-run", action="store_true")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        archive_root = Path(args.archive_root).expanduser().resolve()
        archive_dir = _archive_directory(archive_root)
        output = Path(args.output_dir).expanduser().resolve()
        _require_external_output(output)
        if args.dry_run:
            print(
                json.dumps(
                    {
                        "module": "disaster_assessment",
                        "stage": "xbd-external-prepare",
                        "evaluation_only": True,
                        "archive_root": str(archive_dir),
                        "archives": [str(archive_dir / name) for name in ALLOWED_ARCHIVES],
                        "events": EVENT_TO_HAZARD,
                        "output_dir": str(output),
                        "dry_run": True,
                    },
                    ensure_ascii=False,
                    indent=2,
                )
            )
            return 0
        audit = prepare_archives(archive_root, output)
        print(json.dumps(audit, ensure_ascii=False, indent=2))
        return 0
    except (OSError, TypeError, ValueError, tarfile.TarError) as error:
        print(f"[disaster_assessment prepare_xbd_external] {error}")
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
