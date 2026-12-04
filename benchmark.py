
import pandas as pd
from pathlib import Path

from knapsack import (
    generate_knapsack,
    evaluate_objective,
    calculate_weight,
    is_feasible
)

from qubo import (
    knapsack_to_bqm,
    create_initial_solution,
    decode_solution
)

from solvers.brute_force import solve_brute_force
from solvers.tabu_search import solve_tabu_search
from solvers.hybrid_solver import solve_hybrid


# Benchmark configuration
ITEM_SIZES = [10, 15, 20]
SEED = 42

ITERATIONS = 20
SUBPROBLEM_SIZE = 5
TABU_TIMEOUT = 20

NUM_READS = 100
NUM_SWEEPS = 1000

RUN_QA = False


def calculate_gap(objective, optimum, feasible):

    if not feasible:
        return None

    if optimum == 0:
        return 0.0

    return 100 * (optimum - objective) / optimum


def main():

    results = []
    convergence = []

    Path("results/plots").mkdir(
        parents=True,
        exist_ok=True
    )

    for n_items in ITEM_SIZES:

        print(f"\nBenchmark: {n_items} items")
        print("=" * 40)

        # Generate reproducible Knapsack instance
        weights, values, capacity = generate_knapsack(
            n=n_items,
            seed=SEED
        )

        # Automatic BQM construction
        bqm, slack_terms = knapsack_to_bqm(
            weights,
            values,
            capacity
        )

        initial = create_initial_solution(
            bqm,
            slack_terms,
            capacity
        )

        print("Capacity:", capacity)
        print("BQM variables:", bqm.num_variables)

        # ====================================================
        # Brute Force
        # ====================================================

        exact = solve_brute_force(
            weights,
            values,
            capacity
        )

        optimum = exact["objective"]

        results.append({
            "solver": "Brute Force",
            "n_items": n_items,
            "n_variables": bqm.num_variables,
            "objective": optimum,
            "weight": exact["weight"],
            "capacity": capacity,
            "feasible": True,
            "optimality_gap_percent": 0.0,
            "runtime_seconds": exact["runtime"]
        })

        print(f"Brute Force: {optimum}")

        # ====================================================
        # Standalone Tabu Search
        # ====================================================

        tabu = solve_tabu_search(
            bqm,
            timeout=TABU_TIMEOUT,
            seed=SEED,
            initial_solution=initial
        )

        x = decode_solution(
            tabu["solution"],
            n_items
        )

        objective = evaluate_objective(values, x)
        weight = calculate_weight(weights, x)
        feasible = is_feasible(weights, x, capacity)

        results.append({
            "solver": "Tabu Search",
            "n_items": n_items,
            "n_variables": bqm.num_variables,
            "objective": objective,
            "weight": weight,
            "capacity": capacity,
            "feasible": feasible,
            "optimality_gap_percent": calculate_gap(
                objective, optimum, feasible
            ),
            "runtime_seconds": tabu["runtime"]
        })

        print(f"Tabu Search: {objective}")

        # ====================================================
        # Hybrid optimization
        # ====================================================

        backends = ["sa"]

        if RUN_QA:
            backends.append("qa")

        for backend in backends:

            hybrid = solve_hybrid(
                bqm,
                slack_terms,
                weights,
                values,
                capacity,
                backend=backend,
                iterations=ITERATIONS,
                subproblem_size=SUBPROBLEM_SIZE,
                tabu_timeout=TABU_TIMEOUT,
                num_reads=NUM_READS,
                num_sweeps=NUM_SWEEPS,
                seed=SEED
            )

            solver_name = f"Hybrid TS + {backend.upper()}"

            results.append({
                "solver": solver_name,
                "n_items": n_items,
                "n_variables": bqm.num_variables,
                "objective": hybrid["objective"],
                "weight": hybrid["weight"],
                "capacity": capacity,
                "feasible": hybrid["feasible"],
                "optimality_gap_percent": calculate_gap(
                    hybrid["objective"],
                    optimum,
                    hybrid["feasible"]
                ),
                "runtime_seconds": hybrid["runtime"]
            })

            print(f"{solver_name}: {hybrid['objective']}")

            # Save convergence history
            for entry in hybrid["history"]:

                convergence.append({
                    "solver": solver_name,
                    "n_items": n_items,
                    "optimum": optimum,
                    **entry
                })

    # ========================================================
    # Export results
    # ========================================================

    results_df = pd.DataFrame(results)
    convergence_df = pd.DataFrame(convergence)

    results_df.to_csv(
        "results/benchmarks.csv",
        index=False
    )

    convergence_df.to_csv(
        "results/convergence.csv",
        index=False
    )

    print("\nBenchmark results")
    print("=================")
    print(results_df.to_string(index=False))

    print("\nResults saved successfully.")


if __name__ == "__main__":
    main()
