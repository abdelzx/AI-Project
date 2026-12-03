"""Greedy baseline: a first-fit constructor with a rest rule.

The games are taken in the order of a classical round-robin table (circle
method, first half and then the mirrored second half).  Every game is put in
the earliest slot in which
    1. its venue is open and free,
    2. neither team already plays on that day, and
    3. both teams have had at least min_rest rest days since their last game.
If no slot satisfies rule 3 the earliest slot that satisfies rules 1 and 2 is
used, and if there is none the slot with the smallest increase of f.

This is what a league organiser would do by hand.  It is deterministic, uses
no search, and gives the baseline schedule the GA and the MA are compared to.
"""

import time

from fitness import State
from instance import SLOTS_PER_DAY
from result import RunResult


def round_robin_order(inst):
    """Game indices in circle-method order (double round robin).

    Round r of the first half pairs the teams with the usual rotation; home
    and away alternate between rounds.  The second half repeats the rounds
    with home and away swapped.
    """
    n = inst.n
    index = {game: g for g, game in enumerate(inst.games)}
    ring = list(range(n))
    first_half = []
    for rnd in range(n - 1):
        for k in range(n // 2):
            a, b = ring[k], ring[n - 1 - k]
            if (rnd + k) % 2:
                a, b = b, a
            first_half.append((a, b))
        ring = [ring[0]] + [ring[-1]] + ring[1:-1]     # rotate all but the first
    order = [index[game] for game in first_half]
    order += [index[(b, a)] for (a, b) in first_half]
    return order


def run_greedy(inst, params=None, seed=0, on_progress=None, should_stop=None):
    """Build the baseline schedule.  Returns a RunResult.

    The number of slot checks is reported as the number of evaluations so the
    cost can be compared with the budget of the GA and the MA.
    """
    start = time.perf_counter()
    cpu_start = time.process_time()
    state = State(inst, [-1] * inst.G)
    last_day = [None] * inst.n            # day of the latest game of each team
    checks = 0
    history = []
    order = round_robin_order(inst)
    for count, g in enumerate(order, 1):
        i, j = inst.games[g]
        venue = inst.game_venue[g]
        with_rest = None
        without_rest = None
        for slot in inst.avail_slots[g]:
            checks += 1
            day = slot // SLOTS_PER_DAY
            if state.venue_count[venue][slot]:
                continue
            if state.day_count[i][day] or state.day_count[j][day]:
                continue
            if without_rest is None:
                without_rest = slot
            rested = all(last_day[t] is None or day - last_day[t] - 1 >= inst.min_rest
                         for t in (i, j))
            if rested:
                with_rest = slot
                break
        if with_rest is not None:
            chosen = with_rest
        elif without_rest is not None:
            chosen = without_rest
        else:
            # no hard-feasible slot is left: take the cheapest one
            base = state.prepare(g)
            chosen = min(inst.avail_slots[g],
                         key=lambda s: state.move_value(g, s, base))
            checks += len(inst.avail_slots[g])
        state.apply(g, chosen)
        day = chosen // SLOTS_PER_DAY
        for t in (i, j):
            if last_day[t] is None or day > last_day[t]:
                last_day[t] = day
        if on_progress and (count % max(1, inst.G // 40) == 0 or count == inst.G):
            shown = [s if s >= 0 else None for s in state.slots]
            on_progress(checks, count, state.f, shown, state.f)
    history.append((checks, state.f))
    elapsed = time.perf_counter() - start
    cpu = time.process_time() - cpu_start
    return RunResult("Greedy", inst, state.slots, checks, 0, elapsed, history,
                     {}, seed, cpu_s=cpu)
