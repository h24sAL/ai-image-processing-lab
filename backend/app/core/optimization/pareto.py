"""Pareto front utilities for multi-objective optimization."""

from __future__ import annotations

from typing import Sequence


def dominates(a: Sequence[float], b: Sequence[float], *, maximize: Sequence[bool]) -> bool:
    """Return True if a dominates b (all not worse, at least one better)."""
    if len(a) != len(b) or len(a) != len(maximize):
        raise ValueError("Objective vectors and directions must have equal length")

    not_worse = True
    better = False
    for av, bv, is_max in zip(a, b, maximize, strict=True):
        if is_max:
            if av < bv:
                not_worse = False
                break
            if av > bv:
                better = True
        else:
            if av > bv:
                not_worse = False
                break
            if av < bv:
                better = True
    return not_worse and better


def pareto_front_indices(
    objectives: Sequence[Sequence[float]],
    *,
    maximize: Sequence[bool],
) -> list[int]:
    """Return indices of non-dominated solutions."""
    n = len(objectives)
    if n == 0:
        return []

    front: list[int] = []
    for i in range(n):
        dominated = False
        for j in range(n):
            if i == j:
                continue
            if dominates(objectives[j], objectives[i], maximize=maximize):
                dominated = True
                break
        if not dominated:
            front.append(i)
    return front
