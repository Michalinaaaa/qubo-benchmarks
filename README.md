# Iterative Hybrid Tabu Search and Annealing for the 0/1 Knapsack Problem

## Overview

This project implements an iterative hybrid optimization algorithm
for the standard 0/1 Knapsack Problem using Tabu Search and
QUBO decomposition.

The algorithm combines classical Tabu Search with an interchangeable
annealing backend that optimizes smaller subproblems extracted from
the original Binary Quadratic Model (BQM).

Two annealing backends are supported:

- Simulated Annealing (SA) – local classical execution.
- Quantum Annealing (QA) – optional execution on D-Wave quantum hardware.

## Mathematical Formulation

The standard 0/1 Knapsack Problem is defined as:

$$
\max_{x \in \{0,1\}^n} \sum_{i=1}^{n} v_i x_i
$$

subject to:

$$
\sum_{i=1}^{n} w_i x_i \leq C
$$

where:

- $x_i$ indicates whether item $i$ is selected.
- $v_i$ is the value of item $i$.
- $w_i$ is the weight of item $i$.
- $C$ is the knapsack capacity.

### QUBO formulation

Binary slack variables transform the inequality constraint into
an equality:

$$
\sum_{i=1}^{n} w_i x_i + s = C
$$

The resulting QUBO objective is:

$$
E(x,y) =
-\sum_{i=1}^{n} v_i x_i +
P\left(
\sum_{i=1}^{n} w_i x_i +
\sum_{j=0}^{m-1}a_j y_j-C
\right)^2
$$

where $y_j$ are binary slack variables, $a_j$ are their encoding
weights and $P$ is the penalty coefficient.

The number of slack variables and their encoding weights are
automatically determined by D-Wave Ocean's
`add_linear_inequality_constraint()` function.

The implementation uses the sufficient penalty:

$$
P = 1 + \sum_{i=1}^{n}\max(v_i,0)
$$

for integer weights and capacity.

The resulting objective is represented as:

$$
E(z)=z^TQz+c
$$

where $z$ contains both item and slack variables.

The QUBO is stored directly as a `dimod.BinaryQuadraticModel`,
which contains the linear coefficients, quadratic coefficients
and constant energy offset.

Energy evaluation is performed using `bqm.energy()`.

## Hybrid Optimization Algorithm

The algorithm starts with an empty feasible knapsack and
iteratively performs the following steps:

1. Optimize the full BQM using Tabu Search initialized
   from the current solution.
2. Accept the Tabu Search solution if its BQM energy improves.
3. Randomly select a subset of item variables.
4. Fix the remaining item variables using dimod.
5. Keep all slack variables adjustable.
6. Optimize the reduced BQM using SA or QA.
7. Merge the optimized variables into the original solution.
8. Evaluate full BQM energy and feasibility.
9. Accept the candidate if its BQM energy improves.
10. Track the best feasible knapsack solution independently
    across both optimization stages.
11. Repeat for a fixed number of iterations.

### QUBO decomposition

Non-selected variables are fixed according to the current
solution using dimod's `fix_variables()` functionality.

The reduced BQM preserves the energy of the original problem:

$$
E_{\mathrm{full}}(z)
=
E_{\mathrm{reduced}}(z_S)
$$

The contributions of fixed variables and the original constant
offset are automatically incorporated into the reduced BQM.

All slack variables remain adjustable, allowing the selected
items to be optimized without unnecessarily restricting the
remaining knapsack capacity.

## Usage

Run the default hybrid TS + SA configuration:

```bash
python main.py
```

Run a larger problem by modifying `n_items` in `main.py`.

Configure hybrid optimization parameters by modifying
`iterations`, `subproblem_size`, `tabu_timeout`,
`num_reads` and `num_sweeps` in the `solve_hybrid()` call.

Run the optional quantum backend by setting:

```python
backend="qa"
```

Quantum Annealing requires a configured D-Wave Leap account
with Solver API access.

## Benchmarking

Run the classical benchmark:

```bash
python benchmark.py
```

Run the benchmark with optional quantum hardware experiments
by setting the following parameter in `benchmark.py`:

```python
RUN_QA = True
```

Generate visualizations:

```bash
python visualization.py
```

Experimental results are stored in the `results/` directory.

### Experimental configuration

| Parameter | Value |
|---|---|
| Number of items | 10, 15, 20 |
| Weight range | 1–10 |
| Value range | 1–20 |
| Capacity ratio | 0.5 |
| Instance seed | 42 |
| Hybrid iterations | 20 |
| Selected item variables | 5 |
| Slack variables | All |
| Tabu Search timeout per read | 20 ms |
| TS reads per call | 1 |
| SA reads | 100 |
| SA sweeps | 1000 |
| Variable selection | Random |

Standalone Tabu Search executes one Tabu Search call, while
the hybrid algorithm executes 20 Tabu Search calls combined
with annealing-based subproblem optimization.

The two methods therefore use different computational budgets.

## Experimental Results

The following results were obtained using classical execution.
Quantum Annealing hardware execution has not yet been verified.

### Solution quality

| Items | Exact optimum | Tabu Search | Hybrid TS + SA |
|---:|---:|---:|---:|
| 10 | 95 | 32 | 95 |
| 15 | 128 | 62 | 127 |
| 20 | 180 | 65 | 170 |

### Optimality gap

| Items | Tabu Search | Hybrid TS + SA |
|---:|---:|---:|
| 10 | 66.32% | 0.00% |
| 15 | 51.56% | 0.78% |
| 20 | 63.89% | 5.56% |
| Mean | 60.59% | 2.11% |

### Execution time

| Items | Brute force [s] | TS [s] | Hybrid TS + SA [s] |
|---:|---:|---:|---:|
| 10 | 0.0067 | 0.0267 | 0.7141 |
| 15 | 0.1945 | 0.0217 | 0.7393 |
| 20 | 6.4997 | 0.0220 | 0.7467 |

### Convergence

![Solver convergence](results/plots/convergence.png)

### Optimality gap

![Optimality gap](results/plots/optimality_gap.png)

### Observations

- Hybrid TS + SA improved solution quality on all three
  tested instances compared with standalone Tabu Search.
- The exact optimum was reached for the 10-item instance.
- The mean optimality gap decreased from 60.59% to 2.11%.
- For the 20-item instance, the hybrid method was approximately
  8.7 times faster than brute force, but did not reach the exact optimum.
- Additional Tabu Search and annealing stages increased execution
  time compared with standalone Tabu Search.
- The results represent single runs on three problem instances
  and do not establish general performance or scalability guarantees.

## Project Structure

```text
.
├── knapsack.py
├── qubo.py
├── decomposition.py
├── main.py
├── benchmark.py
├── visualization.py
├── requirements.txt
├── solvers/
│   ├── brute_force.py
│   ├── tabu_search.py
│   ├── simulated_annealing.py
│   ├── quantum_annealing.py
│   └── hybrid_solver.py
└── results/
    ├── benchmarks.csv
    ├── convergence.csv
    └── plots/
        ├── convergence.png
        ├── optimality_gap.png
        └── objective_comparison.png
```

## Technologies

Python, NumPy, D-Wave Ocean SDK, dimod, pandas,
Matplotlib and pytest.