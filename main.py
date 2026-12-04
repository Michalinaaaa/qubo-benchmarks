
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


def main():

    n_items = 15
    seed = 42

    # Generate Knapsack instance
    weights, values, capacity = generate_knapsack(
        n=n_items,
        seed=seed
    )

    # Automatic BQM construction
    bqm, slack_terms = knapsack_to_bqm(
        weights,
        values,
        capacity
    )

    print("0/1 Knapsack Problem")
    print("====================")
    print("Weights:", weights)
    print("Values:", values)
    print("Capacity:", capacity)

    print("\nBinary Quadratic Model")
    print("======================")
    print("Item variables:", n_items)
    print("Slack variables:", len(slack_terms))
    print("Total variables:", bqm.num_variables)
    print("Interactions:", bqm.num_interactions)

    # Initial feasible configuration
    initial = create_initial_solution(
        bqm,
        slack_terms,
        capacity
    )

    # --------------------------------------------------------
    # Brute Force
    # --------------------------------------------------------

    exact = solve_brute_force(
        weights,
        values,
        capacity
    )

    optimum = exact["objective"]

    print("\nBrute Force")
    print("===========")
    print("Solution:", exact["solution"])
    print("Objective:", optimum)
    print("Weight:", exact["weight"])
    print(f"Runtime: {exact['runtime']:.6f} s")

    # --------------------------------------------------------
    # Tabu Search
    # --------------------------------------------------------

    tabu = solve_tabu_search(
        bqm,
        timeout=20,
        seed=seed,
        initial_solution=initial
    )

    tabu_x = decode_solution(
        tabu["solution"],
        n_items
    )

    tabu_feasible = is_feasible(
        weights,
        tabu_x,
        capacity
    )

    tabu_value = evaluate_objective(
        values,
        tabu_x
    )

    tabu_weight = calculate_weight(
        weights,
        tabu_x
    )

    print("\nTabu Search")
    print("===========")
    print("Solution:", tabu_x)
    print("Objective:", tabu_value)
    print("Weight:", tabu_weight)
    print("Feasible:", tabu_feasible)
    print("Energy:", tabu["energy"])
    print(f"Runtime: {tabu['runtime']:.6f} s")

    if tabu_feasible and optimum > 0:

        gap = 100 * (
            optimum - tabu_value
        ) / optimum

        print(f"Optimality gap: {gap:.2f}%")

    # --------------------------------------------------------
    # Hybrid Tabu Search + Simulated Annealing
    # --------------------------------------------------------

    hybrid = solve_hybrid(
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
        seed=seed
    )

    print("\nHybrid TS + SA")
    print("==============")
    print("Solution:", hybrid["solution"])
    print("Objective:", hybrid["objective"])
    print("Weight:", hybrid["weight"])
    print("Feasible:", hybrid["feasible"])
    print("Energy:", hybrid["energy"])

    print(f"Runtime: {hybrid['runtime']:.6f} s")

    if optimum > 0:

        gap = 100 * (
            optimum - hybrid["objective"]
        ) / optimum

        print(f"Optimality gap: {gap:.2f}%")

    print("\nConvergence")
    print("===========")

    for entry in hybrid["history"]:

        print(
            f"Iteration {entry['iteration']:2d}",
            f"| Energy: {entry['energy']:9.2f}",
            f"| Best objective: {entry['best_objective']:6.2f}",
            f"| Accepted: {entry['accepted']}"
        )


if __name__ == "__main__":
    main()
