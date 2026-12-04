
import numpy as np
import pytest

from knapsack import (
    generate_knapsack,
    evaluate_objective,
    calculate_weight,
    is_feasible
)

from qubo import knapsack_to_bqm

from solvers.brute_force import solve_brute_force
from solvers.hybrid_solver import solve_hybrid


@pytest.fixture(scope="module")
def hybrid_problem():

    weights, values, capacity = generate_knapsack(
        n=8,
        seed=42
    )

    bqm, slack_terms = knapsack_to_bqm(
        weights, values, capacity
    )

    exact = solve_brute_force(
        weights, values, capacity
    )

    result = solve_hybrid(
        bqm,
        slack_terms,
        weights,
        values,
        capacity,
        backend="sa",
        iterations=5,
        subproblem_size=3,
        tabu_timeout=10,
        num_reads=20,
        num_sweeps=100,
        seed=42
    )

    return weights, values, capacity, bqm, exact, result


def test_hybrid_feasibility(hybrid_problem):

    weights, _, capacity, _, _, result = hybrid_problem

    assert result["feasible"]

    assert is_feasible(
        weights,
        result["solution"],
        capacity
    )


def test_hybrid_objective(hybrid_problem):

    _, values, _, _, exact, result = hybrid_problem

    assert np.isclose(
        result["objective"],
        evaluate_objective(
            values,
            result["solution"]
        )
    )

    assert 0 <= result["objective"] <= exact["objective"]


def test_hybrid_weight(hybrid_problem):

    weights, _, capacity, _, _, result = hybrid_problem

    assert result["weight"] == calculate_weight(
        weights,
        result["solution"]
    )

    assert result["weight"] <= capacity


def test_hybrid_energy(hybrid_problem):

    _, _, _, bqm, _, result = hybrid_problem

    assert np.isclose(
        result["energy"],
        bqm.energy(result["bqm_solution"])
    )


def test_energy_convergence(hybrid_problem):

    result = hybrid_problem[-1]

    energies = [
        entry["energy"]
        for entry in result["history"]
    ]

    assert all(
        current <= previous + 1e-8
        for previous, current in zip(
            energies, energies[1:]
        )
    )


def test_objective_convergence(hybrid_problem):

    result = hybrid_problem[-1]

    objectives = [
        entry["best_objective"]
        for entry in result["history"]
    ]

    assert all(
        current >= previous
        for previous, current in zip(
            objectives, objectives[1:]
        )
    )


def test_iteration_history(hybrid_problem):

    result = hybrid_problem[-1]

    assert len(result["history"]) == 5

    assert result["iterations"] == 5

    assert result["history"][-1]["best_objective"] == (
        result["objective"]
    )

    assert result["runtime"] >= 0


def test_invalid_backend():

    weights = [2, 3]
    values = [4, 5]
    capacity = 3

    bqm, slack_terms = knapsack_to_bqm(
        weights, values, capacity
    )

    with pytest.raises(ValueError):

        solve_hybrid(
            bqm,
            slack_terms,
            weights,
            values,
            capacity,
            backend="invalid",
            subproblem_size=1
        )
