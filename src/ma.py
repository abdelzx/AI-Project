"""Memetic algorithm (MA): the GA of ga.py with a local search on the children.

The local search is a hill climber on single games.  One step takes a game
that is involved in a violation, tries every open slot of its venue and moves
the game to the best one if the schedule does not get worse.  Every slot that
is tried counts as one fitness evaluation, so the MA and the GA stop after
the same number of evaluations.  This is Algorithm 2 of the report.
"""

import random
import time

from fitness import State, evaluate
from ga import GA_DEFAULTS, check_ga_params
from operators import mutate, random_chromosome, tournament, uniform_crossover
from result import RunResult

MA_DEFAULTS = dict(GA_DEFAULTS)
MA_DEFAULTS.update({
    "ls_rate": 1.0,     # pLS, probability that a child gets local search
    "ls_steps": 10,     # L, number of games the local search tries to move
    "ls_sample": 0,     # q, slots tried per game (0 = every open slot of the venue)
    "ls_cost": "partial",   # how a tried slot is charged to the budget, see MOVE_COST
})

# A tried slot is evaluated incrementally: only the two teams of the moved game
# are scanned again instead of all n teams.  "partial" charges it 2/n of a full
# evaluation (its real share of the work), "full" charges it a whole evaluation.
MOVE_COST = ("partial", "full")


def check_ma_params(params, inst):
    """Fill in defaults and check the ranges of the GA and the local search part."""
    merged = dict(MA_DEFAULTS)
    merged.update({k: v for k, v in (params or {}).items() if v is not None})
    ls_rate, ls_steps = merged.pop("ls_rate"), merged.pop("ls_steps")
    ls_sample = merged.pop("ls_sample")
    ls_cost = merged.pop("ls_cost")
    p = check_ga_params(merged, inst)
    if not 0.0 <= ls_rate <= 1.0:
        raise ValueError("Local search rate must be between 0 and 1.")
    if not isinstance(ls_steps, int) or ls_steps < 1:
        raise ValueError("Local search steps must be a whole number of at least 1.")
    if not isinstance(ls_sample, int) or ls_sample < 0:
        raise ValueError("Slots tried per game must be 0 (all) or a positive whole number.")
    if ls_cost not in MOVE_COST:
        raise ValueError("ls_cost must be 'partial' or 'full'.")
    p["ls_rate"], p["ls_steps"], p["ls_sample"] = ls_rate, ls_steps, ls_sample
    p["ls_cost"] = ls_cost
    return p


def local_search(inst, chromosome, rng, steps, evals_left, sample=0, move_cost=1.0):
    """Improve a chromosome with at most ``steps`` single-game moves.

    One step picks a game (one that is in a hard violation if there is any,
    otherwise any game), tries ``sample`` random open slots of its venue (all
    of them if sample is 0) and moves the game to the best tried slot if the
    schedule does not get worse.

    Returns (f, chromosome, evaluations_used).  Building the State costs one
    evaluation because it computes f of the chromosome.  Preparing a game and
    every tried slot cost ``move_cost`` evaluations each.  The search stops
    early when ``evals_left`` is used up.
    """
    state = State(inst, chromosome)
    used = 1.0
    for _ in range(steps):
        if used >= evals_left:
            break
        if state.h1 + state.h2 + state.h3:
            pool = state.hard_games()
            g = pool[rng.randrange(len(pool))]
        else:
            g = rng.randrange(inst.G)
        current = state.slots[g]
        base = state.prepare(g)
        used += move_cost
        options = inst.avail_slots[g]
        if sample and sample < len(options):
            options = rng.sample(options, sample)
        best_value = None
        best_slots = []
        for slot in options:
            if slot == current:
                continue
            if used >= evals_left:
                break
            value = state.move_value(g, slot, base)
            used += move_cost
            if best_value is None or value < best_value:
                best_value, best_slots = value, [slot]
            elif value == best_value:
                best_slots.append(slot)
        # accept the best slot if it is not worse (equal moves are allowed so
        # the search can walk along plateaus)
        if best_value is not None and best_value <= state.f:
            state.apply(g, best_slots[rng.randrange(len(best_slots))], base)
    return state.f, state.slots, used


def run_ma(inst, params=None, seed=0, on_progress=None, should_stop=None):
    """Run the MA once.  Arguments and result are the same as for run_ga.

    Extra parameters: ls_rate (pLS) and ls_steps (L).
    """
    p = check_ma_params(params, inst)
    rng = random.Random(seed)
    size, budget, elite = p["pop_size"], p["budget"], p["elite"]
    ls_rate, ls_steps, ls_sample = p["ls_rate"], p["ls_steps"], p["ls_sample"]
    move_cost = 2.0 / inst.n if p["ls_cost"] == "partial" else 1.0
    start = time.perf_counter()
    cpu_start = time.process_time()

    # initial population: random chromosomes, each improved by local search
    population = []
    evals = 0.0
    for _ in range(size):
        chromosome = random_chromosome(inst, rng)
        if evals < budget:
            f, chromosome, used = local_search(inst, chromosome, rng, ls_steps,
                                               budget - evals, ls_sample, move_cost)
        else:
            f, used = evaluate(inst, chromosome), 0
        evals += used
        population.append((f, chromosome))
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
            if rng.random() < ls_rate:
                # memetic step: the improved child replaces the child
                f, child, used = local_search(inst, child, rng, ls_steps,
                                              budget - evals, ls_sample, move_cost)
                evals += used
            else:
                f = evaluate(inst, child)
                evals += 1
            children.append((f, child))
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
    return RunResult("MA", inst, best[1], evals, generation, elapsed, history,
                     p, seed, stopped, cpu)
