
import numpy as np
import pytest

from knapsack import (
    generate_knapsack,
    validate_solution,
    evaluate_objective,
    calculate_weight,
    is_feasible
)


def test_generator():

    weights, values, capacity = generate_knapsack(
        n=5,
        weight_range=(1, 10),
        value_range=(1, 20),
        capacity_ratio=0.5,
        seed=42
    )

    assert weights.shape == (5,)
    assert values.shape == (5,)

    assert np.all(weights >= 1)
    assert np.all(weights <= 10)

    assert np.all(values >= 1)
    assert np.all(values <= 20)

    assert capacity == int(0.5 * np.sum(weights))


def test_reproducibility():

    w1, v1, c1 = generate_knapsack(10, seed=42)
    w2, v2, c2 = generate_knapsack(10, seed=42)

    assert np.array_equal(w1, w2)
    assert np.array_equal(v1, v2)
    assert c1 == c2


def test_explicit_capacity():

    _, _, capacity = generate_knapsack(
        n=5,
        capacity=7,
        seed=42
    )

    assert capacity == 7


def test_capacity_ratio():

    weights, _, capacity = generate_knapsack(
        n=10,
        capacity_ratio=0.75,
        seed=42
    )

    assert capacity == int(0.75 * np.sum(weights))


def test_zero_capacity():

    _, _, capacity = generate_knapsack(
        n=5,
        capacity_ratio=0,
        seed=42
    )

    assert capacity == 0


def test_invalid_generator_parameters():

    with pytest.raises(ValueError):
        generate_knapsack(n=0)

    with pytest.raises(ValueError):
        generate_knapsack(n=5, capacity_ratio=1.5)

    with pytest.raises(ValueError):
        generate_knapsack(n=5, capacity=-1)


def test_validate_solution():

    assert validate_solution([1, 0, 1], 3)

    assert validate_solution([0, 0, 0], 3)

    assert not validate_solution([1, 2, 1], 3)

    assert not validate_solution([1, -1, 1], 3)

    assert not validate_solution([1, 0], 3)

    assert not validate_solution([[1, 0, 1]], 3)


def test_objective():

    values = np.array([5, 6, 8, 3])
    x = np.array([1, 1, 0, 1])

    assert evaluate_objective(values, x) == 14


def test_empty_solution():

    weights = np.array([3, 4, 5, 2])
    values = np.array([5, 6, 8, 3])
    x = np.array([0, 0, 0, 0])

    assert evaluate_objective(values, x) == 0
    assert calculate_weight(weights, x) == 0
    assert is_feasible(weights, x, 0)


def test_weight():

    weights = np.array([3, 4, 5, 2])
    x = np.array([1, 1, 0, 1])

    assert calculate_weight(weights, x) == 9


def test_feasibility():

    weights = np.array([3, 4, 5, 2])

    assert is_feasible(weights, [1, 1, 0, 1], 10)

    # Exactly equal to capacity
    assert is_feasible(weights, [1, 0, 1, 1], 10)

    # Capacity exceeded
    assert not is_feasible(weights, [1, 1, 1, 1], 10)

    # Invalid binary solution
    assert not is_feasible(weights, [1, 2, 0, 1], 10)


def test_invalid_solution():

    values = np.array([5, 6, 8])
    weights = np.array([3, 4, 5])

    with pytest.raises(ValueError):
        evaluate_objective(values, [1, 2, 0])

    with pytest.raises(ValueError):
        calculate_weight(weights, [1, 0])
