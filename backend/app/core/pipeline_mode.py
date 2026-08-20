"""Pipeline execution mode: compatibility vs research_strict."""

from __future__ import annotations

from enum import Enum


class ExecutionMode(str, Enum):
    COMPATIBILITY = "compatibility"
    RESEARCH_STRICT = "research_strict"
