
import numpy as np
import pytest

from knapsack import (
    generate_knapsack,
    evaluate_objective,
    calculate_weight,
    is_feasible
)

from solvers.brute_force import solve_brute_force


def test_brute_force_known_optimum():

    weights = np.array([3, 4, 5])
    values = np.array([5, 6, 8])
    capacity = 7

    result = solve_brute_force(
        weights,
        values,
        capacity
    )

    assert result["objective"] == 11
    assert result["weight"] == 7
    assert result["feasible"]

    assert np.array_equal(
        result["solution"],
        [1, 1, 0]
    )


def test_brute_force_generated_instance():

    weights, values, capacity = generate_knapsack(
        n=5,
        seed=42
    )

    result = solve_brute_force(
        weights,
        values,
        capacity
    )

    assert result["objective"] == 37
    assert result["weight"] == 13
    assert result["feasible"]


def test_brute_force_zero_capacity():

    weights = np.array([3, 4, 5])
    values = np.array([5, 6, 8])

    result = solve_brute_force(
        weights,
        values,
        capacity=0
    )

    assert result["objective"] == 0
    assert result["weight"] == 0
    assert result["feasible"]

    assert np.all(result["solution"] == 0)


def test_brute_force_all_items_fit():

    weights = np.array([3, 4, 5])
    values = np.array([5, 6, 8])

    result = solve_brute_force(
        weights,
        values,
        capacity=12
    )

    assert result["objective"] == 19
    assert result["weight"] == 12

    assert np.all(result["solution"] == 1)


def test_brute_force_number_of_solutions():

    weights, values, capacity = generate_knapsack(
        n=5,
        seed=42
    )

    result = solve_brute_force(
        weights,
        values,
        capacity
    )

    assert result["evaluated_solutions"] == 2 ** 5


def test_brute_force_solution_consistency():

    weights, values, capacity = generate_knapsack(
        n=8,
        seed=123
    )

    result = solve_brute_force(
        weights,
        values,
        capacity
    )

    x = result["solution"]

    assert is_feasible(weights, x, capacity)

    assert result["objective"] == evaluate_objective(
        values,
        x
    )

    assert result["weight"] == calculate_weight(
        weights,
        x
    )

    assert result["runtime"] >= 0


def test_brute_force_size_limit():

    weights = np.ones(21, dtype=int)
    values = np.ones(21, dtype=int)

    with pytest.raises(ValueError):

        solve_brute_force(
            weights,
            values,
            capacity=10,
            max_items=20
        )
