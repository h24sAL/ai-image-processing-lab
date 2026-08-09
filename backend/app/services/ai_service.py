"""Backward-compatible export for the Phase 3 AI service.

IMPORTANT DESIGN RULE:
AI must never decide optimality by itself.
Flow: process -> evaluate quantitatively -> AI interprets metrics.
"""

from app.services.ai.service import AIService

__all__ = ["AIService"]
