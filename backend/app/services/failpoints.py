"""Test/injection failpoints for crash-recovery protocols."""

from __future__ import annotations


class FailpointAbort(RuntimeError):
    """Raised when an active failpoint is hit."""

    def __init__(self, name: str) -> None:
        self.name = name
        super().__init__(f"FailpointAbort:{name}")


_FAILPOINT: str | None = None


def set_failpoint(name: str | None) -> None:
    global _FAILPOINT
    _FAILPOINT = name


def get_failpoint() -> str | None:
    return _FAILPOINT


def check_failpoint(name: str) -> None:
    if _FAILPOINT is not None and _FAILPOINT == name:
        raise FailpointAbort(name)
