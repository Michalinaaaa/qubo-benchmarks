
import numpy as np
import dimod

from qubo import (
    knapsack_to_bqm,
    create_initial_solution
)

from decomposition import (
    select_variables,
    decompose_bqm,
    merge_solution
)


def create_problem():

    weights = [1, 4, 4, 3, 3]
    values = [9, 1, 7, 3, 1]
    capacity = 7

    bqm, slack_terms = knapsack_to_bqm(
        weights, values, capacity
    )

    initial = create_initial_solution(
        bqm, slack_terms, capacity
    )

    return bqm, slack_terms, initial


def test_variable_selection():

    bqm, slack_terms, _ = create_problem()

    selected = select_variables(
        bqm,
        n_items=5,
        subproblem_size=3,
        seed=42
    )

    selected_items = [
        v for v in selected if v in range(5)
    ]

    assert len(selected_items) == 3

    assert len(set(selected)) == len(selected)

    # All auxiliary variables remain adjustable
    for variable, _ in slack_terms:

        assert variable in selected


def test_reproducible_selection():

    bqm, _, _ = create_problem()

    first = select_variables(bqm, 5, 3, seed=42)
    second = select_variables(bqm, 5, 3, seed=42)

    assert first == second


def test_reduced_bqm_variables():

    bqm, _, initial = create_problem()

    selected = select_variables(
        bqm, 5, 3, seed=42
    )

    reduced = decompose_bqm(
        bqm, initial, selected
    )

    assert set(reduced.variables) == set(selected)

    assert reduced.num_variables == len(selected)

    # Original BQM must remain unchanged
    assert bqm.num_variables == 8


def test_energy_equivalence():

    bqm, _, initial = create_problem()

    selected = select_variables(
        bqm, 5, 3, seed=42
    )

    reduced = decompose_bqm(
        bqm, initial, selected
    )

    sampleset = dimod.ExactSolver().sample(reduced)

    # Check every possible subproblem configuration
    for sample, energy in sampleset.data(
        fields=["sample", "energy"]
    ):

        merged = merge_solution(
            initial, dict(sample)
        )

        assert np.isclose(
            bqm.energy(merged),
            energy
        )


def test_solution_merging():

    current = {
        0: 1,
        1: 0,
        2: 1,
        3: 0
    }

    subproblem = {
        1: 1,
        3: 1
    }

    merged = merge_solution(
        current, subproblem
    )

    assert merged == {
        0: 1,
        1: 1,
        2: 1,
        3: 1
    }

    # Original solution must remain unchanged
    assert current[1] == 0
    assert current[3] == 0
