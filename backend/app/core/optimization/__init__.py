"""Phase 2 optimization engine (search, scoring, Pareto).

Optimality is determined by quantitative evaluation, not AI claims.
"""

from app.core.optimization.engine import OptimizationEngine, OptimizationResult
from app.core.optimization.goals import GoalDefinition, get_goal, list_goals
from app.core.optimization.pareto import pareto_front_indices

__all__ = [
    "GoalDefinition",
    "OptimizationEngine",
    "OptimizationResult",
    "get_goal",
    "list_goals",
    "pareto_front_indices",
]
