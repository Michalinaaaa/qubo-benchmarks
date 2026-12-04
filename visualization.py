
import pandas as pd
import matplotlib.pyplot as plt

from pathlib import Path


PLOT_DIR = Path("results/plots")


def plot_objectives(df):

    data = df.copy()

    # Do not present infeasible objectives as valid solutions
    data.loc[
        ~data["feasible"],
        "objective"
    ] = float("nan")

    data = data.pivot(
        index="n_items",
        columns="solver",
        values="objective"
    )

    ax = data.plot(
        kind="bar",
        figsize=(9, 5)
    )

    ax.set_title("Knapsack Objective Comparison")
    ax.set_xlabel("Number of items")
    ax.set_ylabel("Objective value")
    ax.tick_params(axis="x", rotation=0)

    plt.tight_layout()

    plt.savefig(
        PLOT_DIR / "objective_comparison.png",
        dpi=300
    )

    plt.close()


def plot_optimality_gap(df):

    data = df[df["solver"] != "Brute Force"]

    data = data.pivot(
        index="n_items",
        columns="solver",
        values="optimality_gap_percent"
    )

    ax = data.plot(
        kind="bar",
        figsize=(9, 5)
    )

    ax.set_title("Optimality Gap Comparison")
    ax.set_xlabel("Number of items")
    ax.set_ylabel("Optimality gap [%]")
    ax.tick_params(axis="x", rotation=0)

    plt.tight_layout()

    plt.savefig(
        PLOT_DIR / "optimality_gap.png",
        dpi=300
    )

    plt.close()


def plot_convergence(df):

    fig, ax = plt.subplots(figsize=(9, 5))

    for (solver, n_items), group in df.groupby(
        ["solver", "n_items"]
    ):

        group = group.sort_values("iteration")

        # Normalize objective by exact optimum
        optimum = group["optimum"].iloc[0]

        if optimum > 0:

            quality = (
                100 * group["best_objective"] / optimum
            )

        else:

            quality = group["best_objective"] * 0 + 100

        ax.step(
            group["iteration"],
            quality,
            where="post",
            label=f"{solver}, n={n_items}"
        )

    ax.axhline(
        100,
        linestyle="--",
        color="black",
        label="Exact optimum"
    )

    ax.set_title("Hybrid Solver Convergence")
    ax.set_xlabel("Iteration")
    ax.set_ylabel("Percentage of optimal objective [%]")
    ax.legend()
    ax.grid(alpha=0.3)

    plt.tight_layout()

    plt.savefig(
        PLOT_DIR / "convergence.png",
        dpi=300
    )

    plt.close()


def main():

    PLOT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    results = pd.read_csv(
        "results/benchmarks.csv"
    )

    convergence = pd.read_csv(
        "results/convergence.csv"
    )

    plot_objectives(results)
    plot_optimality_gap(results)
    plot_convergence(convergence)

    print("All plots generated successfully.")


if __name__ == "__main__":
    main()
