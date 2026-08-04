"""Print the canonical identity of a local controlled-training model tree."""

from __future__ import annotations

from pathlib import Path
import argparse
import json

from control import model_tree_identity


def main() -> int:
    """Hash one local model tree and print the auditable JSON identity."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model_dir")
    args = parser.parse_args()
    print(json.dumps(
        model_tree_identity(Path(args.model_dir).expanduser().resolve()),
        indent=2,
    ))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
