from app.core.optimization.pareto import dominates, pareto_front_indices


def test_dominates_maximize() -> None:
    assert dominates([2, 2], [1, 1], maximize=[True, True])
    assert not dominates([1, 2], [2, 1], maximize=[True, True])


def test_pareto_front_simple() -> None:
    points = [
        [1.0, 5.0],
        [2.0, 4.0],
        [3.0, 1.0],
        [0.5, 0.5],  # dominated
    ]
    front = pareto_front_indices(points, maximize=[True, True])
    assert set(front) == {0, 1, 2}
