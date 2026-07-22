"""Stable backend domain errors."""


class BackendError(Exception):
    """Base class for expected backend failures."""


class IdempotencyConflict(BackendError):
    """Raised when a client request key is reused with another payload."""


class TaskNotFound(BackendError):
    """Raised when a task is missing or belongs to another session."""
