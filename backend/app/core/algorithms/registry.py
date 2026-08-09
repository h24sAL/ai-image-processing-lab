"""Algorithm registry for discoverable, plugin-friendly processors."""

from __future__ import annotations

from typing import TypeVar

from app.core.algorithms.base import BaseAlgorithm

T = TypeVar("T", bound=BaseAlgorithm)


class AlgorithmRegistry:
    def __init__(self) -> None:
        self._algorithms: dict[str, BaseAlgorithm] = {}

    def register(self, algorithm: BaseAlgorithm) -> None:
        if algorithm.id in self._algorithms:
            raise ValueError(f"Algorithm already registered: {algorithm.id}")
        self._algorithms[algorithm.id] = algorithm

    def get(self, algorithm_id: str) -> BaseAlgorithm:
        try:
            return self._algorithms[algorithm_id]
        except KeyError as exc:
            raise KeyError(f"Unknown algorithm: {algorithm_id}") from exc

    def list_all(self) -> list[BaseAlgorithm]:
        return sorted(self._algorithms.values(), key=lambda a: (a.category, a.name))

    def list_by_category(self) -> dict[str, list[BaseAlgorithm]]:
        grouped: dict[str, list[BaseAlgorithm]] = {}
        for algo in self.list_all():
            grouped.setdefault(algo.category, []).append(algo)
        return grouped

    def ids(self) -> list[str]:
        return sorted(self._algorithms.keys())


_REGISTRY = AlgorithmRegistry()


def get_registry() -> AlgorithmRegistry:
    return _REGISTRY


def register_algorithm(cls: type[T]) -> type[T]:
    """Decorator to register an algorithm class instance."""
    instance = cls()
    get_registry().register(instance)
    return cls
