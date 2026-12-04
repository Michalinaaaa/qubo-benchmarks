
import numpy as np
import pytest

from qubo import evaluate_energy
from knapsack import validate_solution
from solvers.tabu_search import solve_tabu_search


def test_known_qubo_optimum():

    Q = np.array([
        [-2, 4, -1],
        [0, -3, 2],
        [0, 0, -1]
    ])

    result = solve_tabu_search(
        Q,
        timeout=20,
        initial_solution=[1, 0, 1],
        seed=42
    )

    assert result["energy"] == -4

    assert np.array_equal(
        result["solution"],
        [1, 0, 1]
    )


def test_solution_consistency():

    Q = np.array([
        [-2, 4],
        [0, -3]
    ])

    result = solve_tabu_search(
        Q,
        seed=42
    )

    assert validate_solution(result["solution"], 2)

    assert np.isclose(
        result["energy"],
        evaluate_energy(Q, result["solution"])
    )

    assert result["runtime"] >= 0


def test_initial_solution_not_worsened():

    Q = np.array([
        [-2, 4, -1],
        [0, -3, 2],
        [0, 0, -1]
    ])

    initial = np.array([0, 1, 0])

    initial_energy = evaluate_energy(Q, initial)

    result = solve_tabu_search(
        Q,
        initial_solution=initial,
        seed=42
    )

    assert result["energy"] <= initial_energy

    # Original solution must remain unchanged
    assert np.array_equal(initial, [0, 1, 0])


def test_invalid_initial_solution():

    Q = np.array([
        [-2, 4],
        [0, -3]
    ])

    with pytest.raises(ValueError):

        solve_tabu_search(
            Q,
            initial_solution=[1, 2]
        )


def test_zero_coefficient_variable():

    Q = np.array([
        [-2, 0],
        [0, 0]
    ])

    result = solve_tabu_search(
        Q,
        initial_solution=[1, 0],
        seed=42
    )

    assert len(result["solution"]) == 2

    assert result["energy"] == -2
