"""Manifest identity and event-safe split tests."""

from dataclasses import replace
import json
from pathlib import Path

import pytest

from modules.disaster_assessment.src.data import (
    DisasterManifestRecord,
    deterministic_event_split,
    load_disaster_manifest,
    validate_event_disjoint_splits,
)
from modules.disaster_assessment.scripts.prepare_data import main as prepare_main


FIXTURES = Path(__file__).parent / "fixtures"


def valid_manifest_row(**overrides: object) -> dict[str, object]:
    """Return one complete repository-fixture manifest row."""
    row: dict[str, object] = {
        "sample_id": "sample-a",
        "event_id": "event-a",
        "location_id": "location-a",
        "split": "train",
        "image_t1": "before.ppm",
        "image_t2": "after.ppm",
        "hazard_labels": ["flood"],
        "affected_mask": "affected.pgm",
        "damage_mask": "damage.pgm",
        "captions": ["Visible flooding affects the mapped area."],
        "caption_language": "en",
        "caption_source_sha256": "b" * 64,
        "source_dataset": "RSCC+xBD-test-fixture",
        "license_id": "fixture-only-license",
        "source_sha256": "a" * 64,
    }
    row.update(overrides)
    return row


def test_manifest_requires_event_and_license_identity() -> None:
    """Every sample is attributable to an event and explicit license."""
    row = valid_manifest_row()
    row.pop("license_id")

    with pytest.raises(ValueError, match="license_id"):
        DisasterManifestRecord.from_mapping(row, root=FIXTURES)


def test_manifest_rejects_paths_outside_the_declared_data_root(
    tmp_path: Path,
) -> None:
    """Dataset-relative fields cannot escape to arbitrary local files."""
    outside = tmp_path.parent / "outside.ppm"
    outside.write_text("P3\n1 1\n255\n0 0 0\n", encoding="ascii")
    row = valid_manifest_row(image_t1="../outside.ppm")

    with pytest.raises(ValueError, match="escapes data root"):
        DisasterManifestRecord.from_mapping(row, root=tmp_path)


def test_training_manifest_rejects_evaluation_only_record() -> None:
    row = valid_manifest_row(evaluation_only=True, split="train")

    with pytest.raises(ValueError, match="evaluation-only"):
        DisasterManifestRecord.from_mapping(row, root=FIXTURES)


def test_event_ids_cannot_cross_splits() -> None:
    """All tiles from one disaster event remain in one split."""
    first = DisasterManifestRecord.from_mapping(
        valid_manifest_row(sample_id="a", split="train"),
        root=FIXTURES,
    )
    second = replace(first, sample_id="b", split="test")

    with pytest.raises(ValueError, match="event leakage"):
        validate_event_disjoint_splits([first, second])


def test_missing_damage_mask_is_not_interpreted_as_background() -> None:
    """Absent supervision stays masked out rather than becoming class zero."""
    sample = DisasterManifestRecord.from_mapping(
        valid_manifest_row(damage_mask=None),
        root=FIXTURES,
    )

    assert sample.has_affected_supervision is True
    assert sample.has_damage_supervision is False


def test_event_split_is_deterministic_and_disjoint() -> None:
    """Seeded splitting assigns complete events and is reproducible."""
    records = [
        DisasterManifestRecord.from_mapping(
            valid_manifest_row(
                sample_id=f"sample-{index}",
                event_id=f"event-{index}",
                location_id=f"location-{index}",
                split="unassigned",
            ),
            root=FIXTURES,
        )
        for index in range(6)
    ]

    first = deterministic_event_split(
        records,
        seed=17,
        dev_fraction=0.2,
        test_fraction=0.2,
    )
    second = deterministic_event_split(
        records,
        seed=17,
        dev_fraction=0.2,
        test_fraction=0.2,
    )

    assert [(row.sample_id, row.split) for row in first] == [
        (row.sample_id, row.split) for row in second
    ]
    assert {row.split for row in first} == {"train", "dev", "test"}
    validate_event_disjoint_splits(first)


def test_fixture_manifest_loads_unique_samples() -> None:
    """The CLI fixture is itself a valid audited manifest."""
    records = load_disaster_manifest(
        FIXTURES / "manifest.jsonl",
        root=FIXTURES,
    )

    assert len(records) == 3
    assert len({record.sample_id for record in records}) == 3


def test_prepare_data_dry_run_audits_without_writing(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Dry-run reports split/supervision evidence with zero output files."""
    output = tmp_path / "audit-output"

    result = prepare_main(
        [
            "--input",
            str(FIXTURES / "manifest.jsonl"),
            "--data-root",
            str(FIXTURES),
            "--output-dir",
            str(output),
            "--seed",
            "17",
            "--dry-run",
        ]
    )
    payload = json.loads(capsys.readouterr().out)

    assert result == 0
    assert payload["module"] == "disaster_assessment"
    assert payload["seed"] == 17
    assert payload["release_decision"] is True
    assert not output.exists()


def test_prepare_data_writes_event_safe_split_and_identity(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Formal preparation writes every frozen audit artifact."""
    output = tmp_path / "prepared"

    result = prepare_main(
        [
            "--input",
            str(FIXTURES / "manifest.jsonl"),
            "--data-root",
            str(FIXTURES),
            "--output-dir",
            str(output),
            "--require-affected-supervision",
            "--require-damage-supervision",
        ]
    )
    payload = json.loads(capsys.readouterr().out)

    assert result == 0
    assert payload["release_decision"] is True
    assert {
        "train.jsonl",
        "train-caption-quality.json",
        "dev.jsonl",
        "test.jsonl",
        "data_identity.json",
        "audit.json",
    } <= {path.name for path in output.iterdir()}
    quality = json.loads((output / "train-caption-quality.json").read_text(encoding="utf-8"))
    assert quality["manifest_sha256"] == __import__("hashlib").sha256(
        (output / "train.jsonl").read_bytes()
    ).hexdigest()
    written = []
    for split in ("train", "dev", "test"):
        written.extend(
            load_disaster_manifest(output / f"{split}.jsonl", root=FIXTURES)
        )
    validate_event_disjoint_splits(written)
