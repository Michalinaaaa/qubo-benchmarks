
import numpy as np


def select_variables(
    bqm,
    n_items,
    subproblem_size,
    seed=None
):
    """
    Randomly select item variables and keep
    all auxiliary variables adjustable.
    """

    if not 1 <= subproblem_size <= n_items:
        raise ValueError("Invalid subproblem size.")

    rng = np.random.default_rng(seed)

    # Randomly select item variables
    selected_items = rng.choice(
        n_items,
        size=subproblem_size,
        replace=False
    ).tolist()

    # Automatically identify auxiliary variables
    item_variables = set(range(n_items))

    slack_variables = [
        variable
        for variable in bqm.variables
        if variable not in item_variables
    ]

    return selected_items + slack_variables


def decompose_bqm(
    bqm,
    current_solution,
    selected_variables
):
    """
    Construct a reduced BQM by fixing
    all non-selected variables.
    """

    selected_variables = set(selected_variables)

    # Variables that remain unchanged
    fixed_variables = {
        variable: current_solution[variable]
        for variable in bqm.variables
        if variable not in selected_variables
    }

    # Preserve the original problem
    reduced_bqm = bqm.copy()

    # Automatically fix variables and update energy
    reduced_bqm.fix_variables(fixed_variables)

    return reduced_bqm


def merge_solution(
    current_solution,
    subproblem_solution
):
    """
    Merge the optimized subproblem into
    the original solution.
    """

    return {
        **current_solution,
        **subproblem_solution
    }
