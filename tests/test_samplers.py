
import numpy as np
import dimod
import pytest

from solvers.tabu_search import solve_tabu_search

from solvers.simulated_annealing import (
    solve_simulated_annealing
)


def create_problem():

    return dimod.BinaryQuadraticModel(
        {0: -2, 1: -3},
        {(0, 1): 4},
        0.0,
        dimod.BINARY
    )


@pytest.mark.parametrize(
    "solver",
    [
        solve_tabu_search,
        solve_simulated_annealing
    ]
)
def test_sampler_solution(solver):

    bqm = create_problem()

    result = solver(bqm, seed=42)

    assert set(result["solution"]) == set(bqm.variables)

    assert all(
        value in (0, 1)
        for value in result["solution"].values()
    )

    assert result["runtime"] >= 0


@pytest.mark.parametrize(
    "solver",
    [
        solve_tabu_search,
        solve_simulated_annealing
    ]
)
def test_sampler_energy(solver):

    bqm = create_problem()

    result = solver(bqm, seed=42)

    assert np.isclose(
        result["energy"],
        bqm.energy(result["solution"])
    )


@pytest.mark.parametrize(
    "solver",
    [
        solve_tabu_search,
        solve_simulated_annealing
    ]
)
def test_initial_solution(solver):

    bqm = create_problem()

    initial = {0: 0, 1: 0}

    result = solver(
        bqm,
        seed=42,
        initial_solution=initial
    )

    assert set(result["solution"]) == set(initial)

    assert np.isclose(
        result["energy"],
        bqm.energy(result["solution"])
    )
