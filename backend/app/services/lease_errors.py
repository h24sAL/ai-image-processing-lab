"""Lease fencing errors for Study Job workers."""
from __future__ import annotations

class LeaseLostError(PermissionError):
    """Raised when a worker no longer holds the job lease (token fence failed)."""
    def __init__(self, message: str = "Lease lost") -> None:
        super().__init__(message)
