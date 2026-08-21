"""Tests for frozen training-package Git history checks."""

from __future__ import annotations

from pathlib import Path
import subprocess

import pytest

from tests import training_package_archive_support as archive_support


def test_shallow_checkout_does_not_require_historical_objects(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """A shallow checkout must not fail because older blobs were not fetched."""
    calls: list[list[str]] = []

    def fake_run(args: list[str], **_: object) -> subprocess.CompletedProcess[str]:
        calls.append(args)
        return subprocess.CompletedProcess(args, 0, stdout="true\n", stderr="")

    monkeypatch.setattr(archive_support.subprocess, "run", fake_run)

    archive_support.assert_historical_git_blobs_are_available(
        tmp_path,
        {"shared/mllm_runtime.py": "0" * 40},
    )

    assert calls == [["git", "rev-parse", "--is-shallow-repository"]]


def test_full_checkout_reports_missing_historical_blob(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """A full checkout must report a locked blob that cannot be resolved."""
    responses = iter(
        (
            subprocess.CompletedProcess([], 0, stdout="false\n", stderr=""),
            subprocess.CompletedProcess([], 1, stdout="", stderr="missing"),
        )
    )

    def fake_run(args: list[str], **_: object) -> subprocess.CompletedProcess[str]:
        return next(responses)

    monkeypatch.setattr(archive_support.subprocess, "run", fake_run)

    with pytest.raises(AssertionError, match="shared/mllm_runtime.py"):
        archive_support.assert_historical_git_blobs_are_available(
            tmp_path,
            {"shared/mllm_runtime.py": "0" * 40},
        )
