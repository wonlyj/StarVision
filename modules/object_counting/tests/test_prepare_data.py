"""Teacher data preparation tests."""

from pathlib import Path
import json

from modules.object_counting.scripts.prepare_data import (
    import_external_teacher_manifest,
)


def test_external_teacher_import_writes_provenance_and_resources(
    tmp_path: Path,
) -> None:
    source = tmp_path / "raw.jsonl"
    output = tmp_path / "teacher.jsonl"
    checkpoint = tmp_path / "teacher.pth"
    resources = tmp_path / "resources.json"
    class_map = tmp_path / "class_map.json"
    source.write_text(json.dumps({
        "image": "a.png",
        "boxes": [[0.1, 0.1, 0.2, 0.2]],
        "labels": [0],
        "scores": [0.9],
    }) + "\n", encoding="utf-8")
    checkpoint.write_bytes(b"open-source-teacher-checkpoint")
    resources.write_text(json.dumps({
        "inference_seconds": 1.2,
        "images": 1,
        "peak_cuda_memory_mb": 256.0,
    }), encoding="utf-8")
    class_map.write_text(json.dumps({"0": "ship"}), encoding="utf-8")

    result = import_external_teacher_manifest(
        source_manifest=source,
        output_manifest=output,
        teacher_checkpoint=str(checkpoint),
        teacher_name="OrientedFormer",
        teacher_version="v1",
        teacher_license="Apache-2.0",
        teacher_resource_metadata=str(resources),
        teacher_class_map=str(class_map),
        class_names=["vehicle", "ship"],
    )

    record = json.loads(output.read_text(encoding="utf-8"))
    metadata = json.loads(
        output.with_suffix(".jsonl.metadata.json").read_text(encoding="utf-8")
    )
    assert result["records"] == 1
    assert record["teacher"]["teacher_name"] == "OrientedFormer"
    assert record["labels"] == [1]
    assert len(record["teacher"]["checkpoint_sha256"]) == 64
    assert metadata["peak_cuda_memory_mb"] == 256.0
