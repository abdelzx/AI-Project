"""One place that knows all algorithms, used by the GUI, the CLI and the experiments."""

from ga import GA_DEFAULTS, run_ga
from greedy import run_greedy
from ma import MA_DEFAULTS, run_ma

ALGORITHMS = {
    "Greedy": run_greedy,
    "GA": run_ga,
    "MA": run_ma,
}
FULL_NAMES = {
    "Greedy": "Greedy baseline",
    "GA": "Genetic algorithm",
    "MA": "Memetic algorithm",
}
DEFAULTS = {"Greedy": {}, "GA": GA_DEFAULTS, "MA": MA_DEFAULTS}


def run_algorithm(name, inst, params=None, seed=0, on_progress=None, should_stop=None):
    """Run the algorithm with the given short name ("Greedy", "GA" or "MA")."""
    if name not in ALGORITHMS:
        raise ValueError("Unknown algorithm: %s" % name)
    return ALGORITHMS[name](inst, params, seed, on_progress, should_stop)
