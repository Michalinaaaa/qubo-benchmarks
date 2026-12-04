
from time import perf_counter
from dwave.samplers import TabuSampler


def solve_tabu_search(
    bqm,
    num_reads=1,
    timeout=20,
    tenure=None,
    seed=None,
    initial_solution=None
):
    """
    Solve a BQM using D-Wave Ocean's Tabu Search.
    """

    start = perf_counter()

    sampler = TabuSampler()

    sampleset = sampler.sample(
        bqm,
        num_reads=num_reads,
        timeout=timeout,
        tenure=tenure,
        seed=seed,
        initial_states=initial_solution
    )

    best = sampleset.first

    return {
        "solver": "Tabu Search",
        "solution": dict(best.sample),
        "energy": float(best.energy),
        "runtime": perf_counter() - start
    }
