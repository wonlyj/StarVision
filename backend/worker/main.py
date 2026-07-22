"""Development-only Fake Worker command-line entry point."""

from __future__ import annotations

import argparse
import time
from pathlib import Path
from typing import Any, Dict, Optional, Sequence

from backend.config import BackendSettings
from backend.domain.models import TaskSnapshot
from backend.infrastructure.sqlite_store import SQLiteStore
from backend.worker.fake_worker import FakeWorker


def _mock_executor(task: TaskSnapshot) -> Dict[str, Any]:
    """Return a deterministic, explicitly marked development result."""
    return {
        "mock": True,
        "response": f"Fake Worker 已接收任务：{task.content}",
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    """Run the development Fake Worker against the durable queue."""
    settings = BackendSettings.from_environment()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--database",
        type=Path,
        default=settings.database_path,
    )
    parser.add_argument("--once", action="store_true")
    parser.add_argument("--poll-seconds", type=float, default=0.25)
    args = parser.parse_args(argv)

    store = SQLiteStore(args.database.resolve())
    store.initialize()
    worker = FakeWorker(store, executor=_mock_executor)
    try:
        while True:
            handled = worker.run_once()
            if args.once:
                return 0
            if not handled:
                time.sleep(max(args.poll_seconds, 0.05))
    except KeyboardInterrupt:
        return 0
    finally:
        store.close()


if __name__ == "__main__":
    raise SystemExit(main())
