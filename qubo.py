
import numpy as np
import dimod


def knapsack_to_bqm(
    weights,
    values,
    capacity,
    penalty=None
):
    """
    Convert the 0/1 Knapsack Problem into a BQM
    using D-Wave Ocean's automatic constraint encoding.
    """

    weights = np.asarray(weights)
    values = np.asarray(values)

    if weights.ndim != 1 or values.ndim != 1:
        raise ValueError("Weights and values must be vectors.")

    if len(weights) == 0 or len(weights) != len(values):
        raise ValueError("Invalid problem dimensions.")

    if np.any(weights <= 0):
        raise ValueError("Weights must be positive.")

    if np.any(weights != np.floor(weights)):
        raise ValueError("Weights must be integers.")

    if capacity < 0 or int(capacity) != capacity:
        raise ValueError("Invalid capacity.")

    capacity = int(capacity)

    # Calculate a sufficient penalty coefficient
    if penalty is None:
        penalty = float(np.maximum(values, 0).sum() + 1)

    if penalty <= 0:
        raise ValueError("Penalty must be positive.")

    # Objective: minimize negative item value
    bqm = dimod.BinaryQuadraticModel(
        {
            i: -float(value)
            for i, value in enumerate(values)
        },
        {},
        0.0,
        dimod.BINARY
    )

    # Automatically encode the capacity constraint
    slack_terms = list(
        bqm.add_linear_inequality_constraint(
            terms=[
                (i, int(weight))
                for i, weight in enumerate(weights)
            ],
            lagrange_multiplier=penalty,
            label="capacity",
            lb=0,
            ub=capacity,
            penalization_method="slack"
        )
    )

    return bqm, slack_terms


def create_initial_solution(bqm, slack_terms, capacity):
    """
    Create a feasible initial sample representing
    an empty knapsack with valid slack variables.
    """

    # Initially, no items are selected
    solution = {
        variable: 0
        for variable in bqm.variables
    }

    remaining_slack = int(capacity)

    # Encode remaining capacity using the automatically
    # generated slack variables and their weights
    for variable, weight in sorted(
        slack_terms,
        key=lambda term: term[1],
        reverse=True
    ):

        if remaining_slack >= weight:

            solution[variable] = 1

            remaining_slack -= weight

    # A redundant capacity constraint may have no slack bits.
    if slack_terms and remaining_slack != 0:
        raise ValueError("Could not encode initial slack.")

    return solution


def decode_solution(solution, n_items):
    """
    Extract original knapsack item variables
    from a complete BQM sample.
    """

    return np.array(
        [solution[i] for i in range(n_items)],
        dtype=int
    )
