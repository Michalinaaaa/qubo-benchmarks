
import numpy as np

from time import perf_counter
from contextlib import ExitStack

from dwave.system import DWaveSampler, EmbeddingComposite

from knapsack import (
    evaluate_objective,
    calculate_weight,
    is_feasible
)

from qubo import (
    create_initial_solution,
    decode_solution
)

from decomposition import (
    select_variables,
    decompose_bqm,
    merge_solution
)

from solvers.tabu_search import solve_tabu_search

from solvers.simulated_annealing import (
    solve_simulated_annealing
)

from solvers.quantum_annealing import (
    solve_quantum_annealing
)


def solve_hybrid(
    bqm,
    slack_terms,
    weights,
    values,
    capacity,
    backend="sa",
    iterations=20,
    subproblem_size=5,
    tabu_timeout=20,
    num_reads=100,
    num_sweeps=1000,
    annealing_time=20,
    seed=42
):
    """
    Iterative hybrid Tabu Search and Annealing solver.

    Supported backends:
        sa - Simulated Annealing
        qa - Quantum Annealing
    """

    if backend not in ("sa", "qa"):
        raise ValueError("Backend must be 'sa' or 'qa'.")

    if iterations < 1:
        raise ValueError("Iterations must be positive.")

    n_items = len(weights)

    if not 1 <= subproblem_size <= n_items:
        raise ValueError("Invalid subproblem size.")

    start = perf_counter()

    rng = np.random.default_rng(seed)

    # --------------------------------------------------------
    # Initialization
    # --------------------------------------------------------

    current_solution = create_initial_solution(
        bqm,
        slack_terms,
        capacity
    )

    current_energy = bqm.energy(current_solution)

    best_solution = current_solution.copy()

    best_objective = 0.0
    best_weight = 0

    history = []

    # Track feasible solutions independently from QUBO energy
    def update_best(candidate):

        nonlocal best_solution
        nonlocal best_objective
        nonlocal best_weight

        x = decode_solution(candidate, n_items)

        if not is_feasible(weights, x, capacity):
            return

        objective = evaluate_objective(values, x)

        if objective > best_objective:

            best_solution = candidate.copy()
            best_objective = objective

            best_weight = calculate_weight(
                weights, x
            )

    with ExitStack() as stack:

        qa_sampler = None

        # Create QPU connection only once
        if backend == "qa":

            qpu = stack.enter_context(DWaveSampler())

            qa_sampler = EmbeddingComposite(qpu)

        # ----------------------------------------------------
        # Main hybrid optimization loop
        # ----------------------------------------------------

        for iteration in range(1, iterations + 1):

            iteration_seed = int(
                rng.integers(1, 2**31 - 1)
            )

            # 1. Full problem Tabu Search
            tabu_result = solve_tabu_search(
                bqm,
                timeout=tabu_timeout,
                seed=iteration_seed,
                initial_solution=current_solution
            )

            tabu_solution = tabu_result["solution"]
            tabu_energy = bqm.energy(tabu_solution)

            update_best(tabu_solution)

            if tabu_energy < current_energy:

                current_solution = tabu_solution
                current_energy = tabu_energy

            # 2. Select subproblem variables
            selected = select_variables(
                bqm,
                n_items=n_items,
                subproblem_size=subproblem_size,
                seed=iteration_seed
            )

            # 3. Construct reduced BQM
            reduced_bqm = decompose_bqm(
                bqm,
                current_solution,
                selected
            )

            # 4. Extract subproblem initial state
            initial_subproblem = {
                variable: current_solution[variable]
                for variable in reduced_bqm.variables
            }

            # 5. Solve reduced BQM
            if backend == "sa":

                subproblem_result = solve_simulated_annealing(
                    reduced_bqm,
                    num_reads=num_reads,
                    num_sweeps=num_sweeps,
                    seed=iteration_seed,
                    initial_solution=initial_subproblem
                )

            else:

                subproblem_result = solve_quantum_annealing(
                    reduced_bqm,
                    num_reads=num_reads,
                    annealing_time=annealing_time,
                    sampler=qa_sampler
                )

            # 6. Reconstruct full solution
            candidate = merge_solution(
                current_solution,
                subproblem_result["solution"]
            )

            # 7. Evaluate candidate
            candidate_energy = bqm.energy(candidate)

            update_best(candidate)

            # 8. Accept energy improvements
            accepted = candidate_energy < current_energy

            if accepted:

                current_solution = candidate
                current_energy = candidate_energy

            # 9. Record convergence
            history.append({
                "iteration": iteration,
                "energy": float(current_energy),
                "best_objective": best_objective,
                "accepted": accepted,
                "runtime": perf_counter() - start
            })

    # --------------------------------------------------------
    # Final results
    # --------------------------------------------------------

    x = decode_solution(
        best_solution,
        n_items
    )

    return {
        "solver": f"Hybrid TS + {backend.upper()}",
        "backend": backend,
        "solution": x,
        "bqm_solution": best_solution,
        "objective": best_objective,
        "weight": best_weight,
        "feasible": is_feasible(weights, x, capacity),
        "energy": float(bqm.energy(best_solution)),
        "runtime": perf_counter() - start,
        "iterations": iterations,
        "history": history
    }
