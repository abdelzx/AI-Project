"""Genetic algorithm (GA) for the slot-assignment encoding.

Generational GA with tournament selection (size 2), uniform crossover,
move/swap mutation and elitism.  The run stops when the budget of fitness
evaluations is used up.  This is Algorithm 1 of the report.
"""

import random
import time

from fitness import evaluate
from operators import mutate, random_chromosome, tournament, uniform_crossover
from result import RunResult

GA_DEFAULTS = {
    "pop_size": 8,           # P
    "crossover_rate": 0.9,   # pc
    "mutation_rate": None,   # pm per gene; None means 1/G
    "elite": 2,              # E, individuals copied unchanged
    "budget": 60000,         # B, number of fitness evaluations
}


def check_ga_params(params, inst):
    """Fill in defaults and check the ranges.  Raises ValueError with a clear text."""
    p = dict(GA_DEFAULTS)
    p.update({k: v for k, v in (params or {}).items() if v is not None})
    if p["mutation_rate"] is None:
        p["mutation_rate"] = 1.0 / inst.G
    if not isinstance(p["pop_size"], int) or p["pop_size"] < 4:
        raise ValueError("Population size must be a whole number of at least 4.")
    if not 0.0 <= p["crossover_rate"] <= 1.0:
        raise ValueError("Crossover rate must be between 0 and 1.")
    if not 0.0 <= p["mutation_rate"] <= 1.0:
        raise ValueError("Mutation rate must be between 0 and 1.")
    if not isinstance(p["elite"], int) or not 0 <= p["elite"] < p["pop_size"]:
        raise ValueError("Elite size must be at least 0 and smaller than the population.")
    if not isinstance(p["budget"], int) or p["budget"] < p["pop_size"]:
        raise ValueError("The evaluation budget must be at least the population size.")
    return p


def run_ga(inst, params=None, seed=0, on_progress=None, should_stop=None):
    """Run the GA once.

    inst         the problem instance
    params       dict with any of the keys of GA_DEFAULTS
    seed         seed of the random generator (same seed, same result)
    on_progress  optional function(evaluations, generation, best_f, best_slots,
                 mean_f) called after every generation
    should_stop  optional function() -> bool; the run ends early when it is True
    Returns a RunResult.
    """
    p = check_ga_params(params, inst)
    rng = random.Random(seed)
    size, budget, elite = p["pop_size"], p["budget"], p["elite"]
    start = time.perf_counter()
    cpu_start = time.process_time()

    population = []
    for _ in range(size):
        chromosome = random_chromosome(inst, rng)
        population.append((evaluate(inst, chromosome), chromosome))
    evals = size
    population.sort(key=lambda pair: pair[0])
    best = population[0]
    history = [(evals, best[0])]
    generation = 0
    stopped = False

    while evals < budget:
        if should_stop and should_stop():
            stopped = True
            break
        children = []
        while len(children) < size - elite and evals < budget:
            parent1 = tournament(population, rng)
            parent2 = tournament(population, rng)
            if rng.random() < p["crossover_rate"]:
                child = uniform_crossover(parent1[1], parent2[1], rng)
            else:
                child = list(parent1[1])
            mutate(inst, child, rng, p["mutation_rate"])
            children.append((evaluate(inst, child), child))
            evals += 1
        # elitism: the E best of the old population survive unchanged
        population = children + population[:elite]
        population.sort(key=lambda pair: pair[0])
        if population[0][0] < best[0]:
            best = population[0]
        generation += 1
        history.append((evals, best[0]))
        if on_progress:
            mean_f = sum(pair[0] for pair in population) / len(population)
            on_progress(evals, generation, best[0], best[1], mean_f)

    elapsed = time.perf_counter() - start
    cpu = time.process_time() - cpu_start
    return RunResult("GA", inst, best[1], evals, generation, elapsed, history,
                     p, seed, stopped, cpu)
