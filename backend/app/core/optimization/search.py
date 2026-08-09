"""Parameter search strategies: Grid, Random, Bayesian (lightweight)."""

from __future__ import annotations

import itertools
import random
from abc import ABC, abstractmethod
from typing import Any, Iterable

from app.core.algorithms.registry import get_registry
from app.core.pipeline import PipelineStep


def _is_valid_param_set(algorithm_id: str, params: dict[str, Any]) -> bool:
    registry = get_registry()
    try:
        algorithm = registry.get(algorithm_id)
        algorithm.validate_params(params)
        return True
    except (KeyError, ValueError):
        return False


def expand_step_param_grid(
    algorithm_id: str,
    grid: dict[str, list[Any]] | None,
) -> list[dict[str, Any]]:
    """Expand discrete grid for one algorithm; fall back to defaults."""
    registry = get_registry()
    algorithm = registry.get(algorithm_id)
    defaults = algorithm.get_defaults()

    if not grid:
        return [defaults]

    keys = sorted(grid.keys())
    value_lists = [grid[k] for k in keys]
    combos: list[dict[str, Any]] = []
    for values in itertools.product(*value_lists):
        params = dict(defaults)
        params.update(dict(zip(keys, values, strict=True)))
        if _is_valid_param_set(algorithm_id, params):
            combos.append(params)
    return combos or [defaults]


def generate_pipeline_variants(
    template: tuple[str, ...],
    search_grids: dict[str, dict[str, list[Any]]],
    strategy: str,
    *,
    max_trials: int,
    rng: random.Random,
) -> list[list[PipelineStep]]:
    """Create parameter variants for a fixed algorithm template."""
    if strategy == "grid":
        return list(_grid_variants(template, search_grids, max_trials=max_trials))
    if strategy == "random":
        return list(
            _random_variants(template, search_grids, max_trials=max_trials, rng=rng)
        )
    if strategy == "bayesian":
        # Lightweight Bayesian-style search without external BO libs:
        # 1) random explore  2) locally refine around best seeds
        explore = max(1, max_trials // 2)
        refine = max(0, max_trials - explore)
        seeds = list(
            _random_variants(template, search_grids, max_trials=explore, rng=rng)
        )
        refined = list(
            _local_refine_variants(
                template,
                search_grids,
                seeds=seeds,
                max_trials=refine,
                rng=rng,
            )
        )
        return _unique_pipelines(seeds + refined)[:max_trials]
    raise ValueError(f"Unknown search strategy: {strategy}")


def _steps_from_params(
    template: tuple[str, ...],
    params_per_step: list[dict[str, Any]],
) -> list[PipelineStep]:
    return [
        PipelineStep(algorithm_id=algo_id, parameters=params, enabled=True)
        for algo_id, params in zip(template, params_per_step, strict=True)
    ]


def _grid_variants(
    template: tuple[str, ...],
    search_grids: dict[str, dict[str, list[Any]]],
    *,
    max_trials: int,
) -> Iterable[list[PipelineStep]]:
    per_step = [
        expand_step_param_grid(algo_id, search_grids.get(algo_id))
        for algo_id in template
    ]
    count = 0
    for combo in itertools.product(*per_step):
        yield _steps_from_params(template, list(combo))
        count += 1
        if count >= max_trials:
            break


def _random_variants(
    template: tuple[str, ...],
    search_grids: dict[str, dict[str, list[Any]]],
    *,
    max_trials: int,
    rng: random.Random,
) -> Iterable[list[PipelineStep]]:
    per_step_options = [
        expand_step_param_grid(algo_id, search_grids.get(algo_id))
        for algo_id in template
    ]
    seen: set[str] = set()
    attempts = 0
    produced = 0
    max_attempts = max(max_trials * 20, 20)
    while produced < max_trials and attempts < max_attempts:
        attempts += 1
        params_per_step = [rng.choice(options) for options in per_step_options]
        key = repr(params_per_step)
        if key in seen:
            continue
        seen.add(key)
        produced += 1
        yield _steps_from_params(template, params_per_step)


def _local_refine_variants(
    template: tuple[str, ...],
    search_grids: dict[str, dict[str, list[Any]]],
    *,
    seeds: list[list[PipelineStep]],
    max_trials: int,
    rng: random.Random,
) -> Iterable[list[PipelineStep]]:
    if max_trials <= 0 or not seeds:
        return []

    per_step_options = [
        expand_step_param_grid(algo_id, search_grids.get(algo_id))
        for algo_id in template
    ]
    produced = 0
    # Cycle through seeds and nudge one step's params at a time.
    seed_cycle = list(seeds)
    rng.shuffle(seed_cycle)
    idx = 0
    while produced < max_trials and seed_cycle:
        base = seed_cycle[idx % len(seed_cycle)]
        idx += 1
        if not template:
            break
        step_i = rng.randrange(len(template))
        options = per_step_options[step_i]
        if len(options) <= 1:
            continue
        new_params = [dict(s.parameters) for s in base]
        candidate_param = rng.choice(options)
        if candidate_param == new_params[step_i]:
            continue
        new_params[step_i] = candidate_param
        produced += 1
        yield _steps_from_params(template, new_params)


def _unique_pipelines(pipelines: list[list[PipelineStep]]) -> list[list[PipelineStep]]:
    seen: set[str] = set()
    unique: list[list[PipelineStep]] = []
    for pipeline in pipelines:
        key = repr([(s.algorithm_id, s.parameters, s.enabled) for s in pipeline])
        if key in seen:
            continue
        seen.add(key)
        unique.append(pipeline)
    return unique


class SearchStrategy(ABC):
    @abstractmethod
    def generate(
        self,
        template: tuple[str, ...],
        search_grids: dict[str, dict[str, list[Any]]],
        *,
        max_trials: int,
        rng: random.Random,
    ) -> list[list[PipelineStep]]:
        raise NotImplementedError


class GridSearch(SearchStrategy):
    def generate(self, template, search_grids, *, max_trials, rng):  # noqa: ANN001
        return generate_pipeline_variants(
            template, search_grids, "grid", max_trials=max_trials, rng=rng
        )


class RandomSearch(SearchStrategy):
    def generate(self, template, search_grids, *, max_trials, rng):  # noqa: ANN001
        return generate_pipeline_variants(
            template, search_grids, "random", max_trials=max_trials, rng=rng
        )


class BayesianSearch(SearchStrategy):
    def generate(self, template, search_grids, *, max_trials, rng):  # noqa: ANN001
        return generate_pipeline_variants(
            template, search_grids, "bayesian", max_trials=max_trials, rng=rng
        )


STRATEGIES: dict[str, SearchStrategy] = {
    "grid": GridSearch(),
    "random": RandomSearch(),
    "bayesian": BayesianSearch(),
}
