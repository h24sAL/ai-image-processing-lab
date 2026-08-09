"""Sequential Bayesian optimization via scikit-optimize (optional)."""

from __future__ import annotations

import random
from typing import Any, Callable

from app.core.optimization.search import (
    _steps_from_params,
    expand_step_param_grid,
    generate_pipeline_variants,
)
from app.core.pipeline import PipelineStep


def skopt_available() -> bool:
    try:
        import skopt  # noqa: F401

        return True
    except Exception:
        return False


def propose_bayesian_pipelines(
    template: tuple[str, ...],
    search_grids: dict[str, dict[str, list[Any]]],
    *,
    max_trials: int,
    rng: random.Random,
    evaluate: Callable[[list[PipelineStep]], float],
) -> tuple[list[list[PipelineStep]], list[float], str]:
    """Run sequential BO. Returns (pipelines, scores, backend_name)."""
    if not skopt_available() or max_trials <= 0:
        pipelines = generate_pipeline_variants(
            template, search_grids, "bayesian", max_trials=max_trials, rng=rng
        )
        scores = [evaluate(p) for p in pipelines]
        return pipelines, scores, "heuristic_bayesian"

    try:
        from skopt import Optimizer
        from skopt.space import Categorical
    except Exception:
        pipelines = generate_pipeline_variants(
            template, search_grids, "bayesian", max_trials=max_trials, rng=rng
        )
        scores = [evaluate(p) for p in pipelines]
        return pipelines, scores, "heuristic_bayesian"

    per_step_options = [
        expand_step_param_grid(algo_id, search_grids.get(algo_id))
        for algo_id in template
    ]
    # One categorical dimension per pipeline step (index into option list).
    dimensions = []
    for i, options in enumerate(per_step_options):
        if not options:
            options = [{}]
            per_step_options[i] = options
        dimensions.append(Categorical(list(range(len(options))), name=f"step_{i}"))

    opt = Optimizer(
        dimensions=dimensions,
        base_estimator="GP",
        acq_func="EI",
        random_state=rng.randint(0, 10_000_000),
    )

    pipelines: list[list[PipelineStep]] = []
    scores: list[float] = []
    seen: set[str] = set()

    for _ in range(max_trials):
        suggestion = opt.ask()
        indices = [int(v) for v in suggestion]
        params_per_step = [
            per_step_options[i][indices[i]] for i in range(len(template))
        ]
        key = repr(params_per_step)
        if key in seen:
            # Ask again with random fallback if duplicate.
            params_per_step = [rng.choice(opts) for opts in per_step_options]
            key = repr(params_per_step)
            if key in seen and pipelines:
                # Tell optimizer a poor score for duplicate and continue.
                opt.tell(suggestion, 1e6)
                continue
        seen.add(key)
        steps = _steps_from_params(template, params_per_step)
        # skopt minimizes; we maximize score → negate
        try:
            score = float(evaluate(steps))
            opt.tell(suggestion, -score)
        except Exception:
            score = -1.0
            opt.tell(suggestion, 1e6)
        pipelines.append(steps)
        scores.append(score)

    return pipelines, scores, "skopt"
