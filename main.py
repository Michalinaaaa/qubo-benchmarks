
import numpy as np
import pandas as pd
import matplotlib
import dimod
import pytest

from dwave.samplers import SimulatedAnnealingSampler
from dwave.samplers import TabuSampler
from dwave.system import DWaveSampler, EmbeddingComposite


def main():
    print("Environment test")
    print("-------------------------")
    print("NumPy:", np.__version__)
    print("Pandas:", pd.__version__)
    print("Matplotlib:", matplotlib.__version__)
    print("Dimod:", dimod.__version__)
    print("Pytest:", pytest.__version__)

    print("Simulated Annealing: OK")
    print("Tabu Search: OK")
    print("Quantum Annealing imports: OK")

    print("-------------------------")
    print("All dependencies imported successfully!")


if __name__ == "__main__":
    main()
