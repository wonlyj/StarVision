from pathlib import Path

import pytest

from configs.loader import ConfigError, PROJECT_ROOT, load_config


def test_load_config_resolves_project_paths():
    config = load_config(environ={})

    assert config["_meta"]["project_root"] == str(PROJECT_ROOT)
    assert Path(
        config["orchestrator"]["system_prompt_path"]
    ).is_absolute()
    assert Path(config["datasets"]["vrsbench_path"]).is_absolute()


def test_cli_and_environment_overrides_are_typed():
    config = load_config(
        overrides=[
            "system.device=cpu",
            "orchestrator.temperature=0",
        ],
        environ={
            "STARVISION__MODULES__VISUAL_QA__ENABLED": "false",
        },
    )

    assert config["system"]["device"] == "cpu"
    assert config["orchestrator"]["temperature"] == 0
    assert config["modules"]["visual_qa"]["enabled"] is False


def test_custom_config_deep_merges_default(tmp_path):
    custom = tmp_path / "custom.yaml"
    custom.write_text(
        "system:\n  device: cpu\n"
        "modules:\n  object_counting:\n    min_confidence: 0.7\n",
        encoding="utf-8",
    )

    config = load_config(str(custom), environ={})

    assert config["system"]["device"] == "cpu"
    assert config["system"]["name"] == "星瀚智算"
    assert config["modules"]["object_counting"]["min_confidence"] == 0.7


def test_invalid_override_and_config_are_rejected():
    with pytest.raises(ConfigError, match="key=value"):
        load_config(overrides=["system.device"], environ={})

    with pytest.raises(ConfigError, match="unsupported"):
        load_config(
            overrides=["system.precision=invalid"],
            environ={},
        )
