"""Environment-backed configuration for the backend foundation."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class BackendSettings:
    """Runtime paths that are safe to construct before CUDA initialization."""

    data_root: Path

    @property
    def database_path(self) -> Path:
        """Return the SQLite database path below the runtime data root."""
        return self.data_root / "db" / "starvision.sqlite3"

    @classmethod
    def from_environment(cls) -> "BackendSettings":
        """Load settings without importing the StarVision model runtime."""
        configured = os.environ.get("STARVISION_BACKEND_DATA_ROOT")
        data_root = (
            Path(configured)
            if configured
            else Path(__file__).resolve().parent / "runtime-data"
        )
        return cls(data_root=data_root.expanduser().resolve())
