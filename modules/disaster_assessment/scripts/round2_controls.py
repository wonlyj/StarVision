"""Verify immutable Round 2 package bytes without human approval inputs."""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify_checksums(checksum_path: Path) -> None:
    """Verify all controlled package files listed in SHA256SUMS."""
    checksums = Path(checksum_path).resolve()
    package = checksums.parent
    try:
        lines = checksums.read_text(encoding="utf-8").splitlines()
    except OSError as error:
        raise ValueError("SHA256SUMS cannot be read") from error
    if not lines:
        raise ValueError("SHA256SUMS is empty")
    seen: set[str] = set()
    for line in lines:
        try:
            expected, relative = line.split("  ", 1)
        except ValueError as error:
            raise ValueError("SHA256SUMS has an invalid line") from error
        candidate = (package / relative).resolve()
        try:
            candidate.relative_to(package)
        except ValueError as error:
            raise ValueError("SHA256SUMS path escapes package") from error
        if relative in seen or not candidate.is_file() or len(expected) != 64:
            raise ValueError("SHA256SUMS has an invalid entry")
        if _sha256(candidate) != expected.lower():
            raise ValueError(f"checksum mismatch: {relative}")
        seen.add(relative)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Verify Round 2 package checksums")
    parser.add_argument("--verify-checksums", required=True)
    args = parser.parse_args(argv)
    try:
        verify_checksums(Path(args.verify_checksums))
    except (OSError, ValueError) as error:
        print(f"[disaster_assessment round2 controls] {error}")
        return 2
    print("Round 2 package checksums verified")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
