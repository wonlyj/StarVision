"""Assertions shared by frozen training-package regression tests."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
import subprocess


def assert_historical_git_blobs_are_available(
    repository_root: Path,
    locked_blobs: Mapping[str, str],
) -> None:
    """Verify archived Git blobs when the checkout contains full history."""
    shallow = subprocess.run(
        ["git", "rev-parse", "--is-shallow-repository"],
        cwd=repository_root,
        capture_output=True,
        check=False,
        text=True,
    )
    if shallow.returncode != 0 or shallow.stdout.strip() == "true":
        return

    for relative_path, expected in locked_blobs.items():
        result = subprocess.run(
            ["git", "cat-file", "-t", expected],
            cwd=repository_root,
            capture_output=True,
            check=False,
            text=True,
        )
        assert result.returncode == 0, f"missing historical blob: {relative_path}"
        assert result.stdout.strip() == "blob", relative_path
