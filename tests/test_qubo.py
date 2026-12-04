
import numpy as np
import dimod
import pytest

from knapsack import (
    evaluate_objective,
    is_feasible
)

from qubo import (
    knapsack_to_bqm,
    create_initial_solution,
    decode_solution
)

from solvers.brute_force import solve_brute_force


def test_bqm_structure():

    weights = np.array([2, 3, 4])
    values = np.array([3, 5, 6])

    bqm, slack_terms = knapsack_to_bqm(
        weights, values, capacity=5
    )

    assert isinstance(bqm, dimod.BinaryQuadraticModel)
    assert bqm.vartype == dimod.BINARY

    assert bqm.num_variables == (
        len(weights) + len(slack_terms)
    )

    assert all(i in bqm.variables for i in range(len(weights)))


def test_initial_solution():

    weights = np.array([2, 3, 4])
    values = np.array([3, 5, 6])
    capacity = 5

    bqm, slack_terms = knapsack_to_bqm(
        weights, values, capacity
    )

    solution = create_initial_solution(
        bqm, slack_terms, capacity
    )

    assert set(solution) == set(bqm.variables)

    x = decode_solution(solution, len(weights))

    assert np.array_equal(x, [0, 0, 0])
    assert np.isclose(bqm.energy(solution), 0)


def test_solution_decoding():

    bqm, slack_terms = knapsack_to_bqm(
        [2, 3, 4], [3, 5, 6], capacity=5
    )

    sample = create_initial_solution(
        bqm, slack_terms, capacity=5
    )

    sample[0] = 1
    sample[2] = 1

    x = decode_solution(sample, n_items=3)

    assert np.array_equal(x, [1, 0, 1])


def test_feasible_solution_energy():

    weights = np.array([2, 3, 4])
    values = np.array([3, 5, 6])
    capacity = 5

    bqm, _ = knapsack_to_bqm(
        weights, values, capacity
    )

    sampleset = dimod.ExactSolver().sample(bqm)

    minimum_energies = {}

    for sample, energy in sampleset.data(
        fields=["sample", "energy"]
    ):

        x = decode_solution(sample, len(weights))

        if is_feasible(weights, x, capacity):

            key = tuple(x)

            minimum_energies[key] = min(
                minimum_energies.get(key, np.inf),
                energy
            )

    # All five feasible item selections
    expected = [
        [0, 0, 0],
        [1, 0, 0],
        [0, 1, 0],
        [0, 0, 1],
        [1, 1, 0]
    ]

    for x in expected:

        assert tuple(x) in minimum_energies

        assert np.isclose(
            minimum_energies[tuple(x)],
            -evaluate_objective(values, np.array(x))
        )


def test_infeasible_solution_penalty():

    weights = np.array([2, 3, 4])
    values = np.array([3, 5, 6])
    capacity = 5

    bqm, _ = knapsack_to_bqm(
        weights, values, capacity
    )

    sampleset = dimod.ExactSolver().sample(bqm)

    found_infeasible = False

    for sample, energy in sampleset.data(
        fields=["sample", "energy"]
    ):

        x = decode_solution(sample, len(weights))

        if not is_feasible(weights, x, capacity):

            found_infeasible = True

            assert energy > 0

    assert found_infeasible


@pytest.mark.parametrize("capacity", [0, 5, 7, 15])
def test_bqm_matches_brute_force(capacity):

    weights = np.array([2, 3, 4])
    values = np.array([3, 5, 6])

    bqm, slack_terms = knapsack_to_bqm(
        weights, values, capacity
    )

    initial = create_initial_solution(
        bqm, slack_terms, capacity
    )

    assert np.isclose(bqm.energy(initial), 0)

    exact = solve_brute_force(
        weights, values, capacity
    )

    sampleset = dimod.ExactSolver().sample(bqm)

    best = sampleset.first

    x = decode_solution(best.sample, len(weights))

    assert is_feasible(weights, x, capacity)

    assert np.isclose(
        evaluate_objective(values, x),
        exact["objective"]
    )

    assert np.isclose(
        best.energy,
        -exact["objective"]
    )


def test_invalid_inputs():

    with pytest.raises(ValueError):
        knapsack_to_bqm([2, 3], [5], 5)

    with pytest.raises(ValueError):
        knapsack_to_bqm([-2, 3], [4, 5], 5)

    with pytest.raises(ValueError):
        knapsack_to_bqm([2, 3], [4, 5], -1)

    with pytest.raises(ValueError):
        knapsack_to_bqm([2, 3], [4, 5], 5, penalty=0)
