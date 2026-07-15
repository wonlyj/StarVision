import json
from pathlib import Path
import re

from modules.visual_qa.scripts.train import main as train_main
from modules.visual_qa.src.data import rebalance_records_by_type


def _record(sample_id, image, question_type):
    return {
        "id": sample_id,
        "image": image,
        "images": [image],
        "question": "question",
        "answer": "answer",
        "question_type": question_type,
        "language": "en",
        "messages": [
            {"role": "user", "content": "prompt"},
            {"role": "assistant", "content": "answer"},
        ],
    }


def test_split_manifests_are_deterministic_and_grouped_by_image(tmp_path, capsys):
    source = tmp_path / "all.jsonl"
    rows = [
        _record("a1", "image-a.png", "direction"),
        _record("a2", "image-a.png", "position"),
        _record("b1", "image-b.png", "scene"),
        _record("c1", "image-c.png", "presence"),
        _record("d1", "image-d.png", "size"),
    ]
    source.write_text(
        "\n".join(json.dumps(row) for row in rows) + "\n",
        encoding="utf-8",
    )
    manifest_dir = tmp_path / "manifests"

    code = train_main([
        "--split-only",
        "--train-jsonl", str(source),
        "--manifest-dir", str(manifest_dir),
        "--split-seed", "20260713",
        "--dev-ratio", "0.25",
    ])

    assert code == 0
    summary = json.loads(capsys.readouterr().out)
    train_rows = [json.loads(x) for x in (manifest_dir / "train.jsonl").read_text(encoding="utf-8").splitlines()]
    dev_rows = [json.loads(x) for x in (manifest_dir / "dev.jsonl").read_text(encoding="utf-8").splitlines()]
    assert {row["image"] for row in train_rows}.isdisjoint(
        {row["image"] for row in dev_rows}
    )
    assert summary["split_seed"] == 20260713
    assert summary["manifest_sha256"]["train"]
    assert summary["manifest_sha256"]["dev"]


def test_round2_dry_run_exposes_separate_seeds_and_type_weights(capsys):
    code = train_main([
        "--dry-run",
        "--seed", "42",
        "--split-seed", "20260713",
        "--augmentation-seed", "20260714",
        "--dev-ratio", "0.1",
        "--type-weights", "direction=4,size=2,position=1.5",
        "--validation-jsonl", "dev.jsonl",
        "--checkpoint-metric", "eval_loss",
        "--save-strategy", "steps",
        "--save-steps", "500",
    ])

    assert code == 0
    plan = json.loads(capsys.readouterr().out)
    assert plan["seed"] == 42
    assert plan["split_seed"] == 20260713
    assert plan["augmentation_seed"] == 20260714
    assert plan["type_weights"] == {
        "direction": 4.0,
        "position": 1.5,
        "size": 2.0,
    }
    assert plan["checkpoint_metric"] == "eval_loss"
    assert plan["save_strategy"] == "steps"
    assert plan["save_steps"] == 500


def test_round2_entrypoint_uses_step_checkpoints_and_explicit_resume():
    root = Path(__file__).resolve().parents[3]
    script = (
        root / "docs/training-execution/visual_qa-round2/run_round2.sh"
    ).read_text(encoding="utf-8")

    assert "--save-strategy steps" in script
    assert "--save-steps 500" in script
    assert "--resume-from-checkpoint" in script
    assert "resume checkpoint is outside controlled run directory" in script


def test_round2_wrapper_locked_blobs_match_immutable_manifest():
    root = Path(__file__).resolve().parents[3]
    package = root / "docs/training-execution/visual_qa-round2"
    manifest = json.loads(
        (package / "immutable-manifest.json").read_text(encoding="utf-8")
    )
    script = (package / "run_round2.sh").read_text(encoding="utf-8")
    wrapper_blobs = dict(re.findall(
        r'^\s*assert_blob\s+(\S+)\s+"([0-9a-f]{40})"$',
        script,
        flags=re.MULTILINE,
    ))
    manifest_blobs = manifest["source"]["locked_blobs"]

    for path in (
        "modules/visual_qa/scripts/train.py",
        "modules/visual_qa/scripts/evaluate.py",
        "modules/visual_qa/src/data.py",
    ):
        assert wrapper_blobs[path] == manifest_blobs[path]


def test_type_rebalancing_is_deterministic_and_preserves_canonical_types():
    rows = [
        _record("direction-1", "a.png", "direction"),
        _record("scene-1", "b.png", "scene"),
    ]

    first = rebalance_records_by_type(
        rows,
        type_weights={"direction": 3.0},
        seed=20260714,
    )
    second = rebalance_records_by_type(
        rows,
        type_weights={"direction": 3.0},
        seed=20260714,
    )

    assert first == second
    assert [row["id"] for row in first].count("direction-1") == 3
    assert [row["id"] for row in first].count("scene-1") == 1
    assert all(row["question_type"] in {"direction", "scene"} for row in first)
