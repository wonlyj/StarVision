"""Disaster assessment task module package.

Keep command-line control utilities importable before the ML runtime is present.
"""

from typing import Any


__all__ = ["DisasterAssessmentModule"]


def __getattr__(name: str) -> Any:
    """Load the runtime module only when its public class is requested."""
    if name == "DisasterAssessmentModule":
        from modules.disaster_assessment.src.module import DisasterAssessmentModule

        return DisasterAssessmentModule
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
