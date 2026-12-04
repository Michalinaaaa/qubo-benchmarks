
from time import perf_counter
from dwave.samplers import SimulatedAnnealingSampler


def solve_simulated_annealing(
    bqm,
    num_reads=100,
    num_sweeps=1000,
    seed=None,
    initial_solution=None
):
    """
    Solve a BQM using Simulated Annealing.
    """

    start = perf_counter()

    sampler = SimulatedAnnealingSampler()

    sampleset = sampler.sample(
        bqm,
        num_reads=num_reads,
        num_sweeps=num_sweeps,
        seed=seed,
        initial_states=initial_solution
    )

    best = sampleset.first

    return {
        "solver": "Simulated Annealing",
        "solution": dict(best.sample),
        "energy": float(best.energy),
        "runtime": perf_counter() - start
    }
