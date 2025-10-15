
from dwave.samplers import SimulatedAnnealingSampler
from dwave.samplers import TabuSampler

# A simple QUBO problem with two binary variables
Q = {
    (0, 0): -2,
    (1, 1): -3,
    (0, 1): 4
}

# Simulated Annealing
sa_sampler = SimulatedAnnealingSampler()
sa_result = sa_sampler.sample_qubo(Q, num_reads=10)

# Tabu Search
ts_sampler = TabuSampler()
ts_result = ts_sampler.sample_qubo(Q, num_reads=10)

print("Simulated Annealing:")
print(sa_result.first)

print("\nTabu Search:")
print(ts_result.first)
