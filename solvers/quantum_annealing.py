
from time import perf_counter

from dwave.system import (
    DWaveSampler,
    EmbeddingComposite
)


def solve_quantum_annealing(
    bqm,
    num_reads=100,
    annealing_time=20,
    chain_strength=None,
    sampler=None
):
    """
    Solve a BQM using a D-Wave quantum annealer.
    """

    start = perf_counter()

    parameters = {
        "num_reads": num_reads,
        "annealing_time": annealing_time
    }

    if chain_strength is not None:

        parameters["chain_strength"] = chain_strength

    if sampler is None:

        with DWaveSampler() as qpu:

            embedded_sampler = EmbeddingComposite(qpu)

            sampleset = embedded_sampler.sample(
                bqm,
                **parameters
            )

            best = sampleset.first

    else:

        sampleset = sampler.sample(
            bqm,
            **parameters
        )

        best = sampleset.first

    return {
        "solver": "Quantum Annealing",
        "solution": dict(best.sample),
        "energy": float(best.energy),
        "runtime": perf_counter() - start
    }
