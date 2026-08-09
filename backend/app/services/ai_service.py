"""AI analysis / recommendation service stub.

IMPORTANT DESIGN RULE:
AI must never decide optimality by itself.
Flow: process -> evaluate quantitatively -> (later) AI interprets metrics.
"""

from __future__ import annotations

from typing import Any


class AIService:
    """Placeholder for Phase 3. Kept independent from OpenCV pipeline code."""

    def analyze_image(self, features: dict[str, Any]) -> dict[str, Any]:
        raise NotImplementedError("AI image analysis is planned for Phase 3")

    def recommend(
        self,
        goal: str,
        evaluation_results: dict[str, Any],
    ) -> dict[str, Any]:
        raise NotImplementedError(
            "AI recommendation is planned for Phase 3. "
            "Use EvaluationEngine metrics to rank candidates in Phase 1/2."
        )

    def explain_results(self, evaluation_results: dict[str, Any]) -> str:
        raise NotImplementedError("AI explanation is planned for Phase 3")
