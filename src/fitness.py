"""Objective function of the tournament scheduling problem.

A schedule is a list ``slots`` of length G; ``slots[g]`` is the time slot of
game g (this is also the chromosome of the GA and the MA).

    f(x) = W * (h1 + h2 + h3) + w1*s1 + w2*s2 + w3*s3 + w4*s4 + w5*s5

    h1  a team plays more than one game on a day (counted per extra game)
    h2  a venue hosts more than one game in a slot (per extra game)
    h3  a game is in a slot in which its venue is closed
    s1  two consecutive games of a team with fewer than min_rest rest days
    s2  sum over all games of the difference in rest days of the two teams
        (rest is capped at rest_cap days; a team is fully rested before its
        first game)
    s3  per team, half of the difference between early and late games
    s4  per team, every game beyond three in a row at home or away
    s5  the two games of a pair less than repeat_gap days apart

Only the full evaluation is implemented here; the incremental State used by
the local search is added later.
"""

from instance import SLOTS_PER_DAY

HARD_KEYS = ("h1", "h2", "h3")
SOFT_KEYS = ("s1", "s2", "s3", "s4", "s5")
CONSTRAINT_TEXT = {
    "h1": "H1 team plays twice on a day",
    "h2": "H2 venue double-booked",
    "h3": "H3 venue not available",
    "s1": "S1 too little rest",
    "s2": "S2 rest difference (days)",
    "s3": "S3 early/late imbalance",
    "s4": "S4 more than 3 home/away in a row",
    "s5": "S5 return game too soon",
}


def _scan_team(seq, min_rest, rest_cap):
    """Walk through the games of one team in time order.

    seq is a sorted list of (slot, code) with code = 2*game + side.
    Returns (h1, s1, s3, s4, rests) where rests[k] is the capped rest of the
    team before the k-th game of seq.
    """
    h1 = s1 = s4 = early = 0
    rests = []
    prev_day = None
    run_side = -1
    run_len = 0
    for slot, code in seq:
        day = slot // SLOTS_PER_DAY
        if slot % SLOTS_PER_DAY == 0:
            early += 1
        if prev_day is None:
            rests.append(rest_cap)            # fresh at the start of the season
        else:
            rest = day - prev_day - 1
            if rest < 0:
                h1 += 1                       # second game on the same day
            if rest < min_rest:
                s1 += 1
            rests.append(0 if rest < 0 else (rest_cap if rest > rest_cap else rest))
        side = code & 1
        if side == run_side:
            run_len += 1
            if run_len > 3:
                s4 += 1
        else:
            run_side = side
            run_len = 1
        prev_day = day
    s3 = abs(2 * early - len(seq)) // 2
    return h1, s1, s3, s4, rests


def evaluate(inst, slots, detail=False):
    """Full evaluation of a schedule.

    Returns f, or (f, counts) when detail is True, where counts is a dict
    with the keys h1, h2, h3, s1, ..., s5, hard and soft.
    """
    w = inst.weights
    min_rest, cap = inst.min_rest, inst.rest_cap
    m = inst.m
    # H3 and H2: one pass over the games
    h3 = 0
    h2 = 0
    used = set()
    for g, slot in enumerate(slots):
        venue = inst.game_venue[g]
        if not inst.available[venue][slot]:
            h3 += 1
        key = venue * m + slot
        if key in used:
            h2 += 1
        else:
            used.add(key)
    # per team: H1, S1, S3, S4 and the rest before every game
    h1 = s1 = s3 = s4 = 0
    rest = [0] * (2 * inst.G)
    for games in inst.team_games:
        seq = sorted((slots[g], 2 * g + side) for g, side in games)
        a, b, c, d, rests = _scan_team(seq, min_rest, cap)
        h1 += a
        s1 += b
        s3 += c
        s4 += d
        for (_, code), r in zip(seq, rests):
            rest[code] = r
    # S2: rest difference of the two opponents; S5: gap between (i,j) and (j,i)
    s2 = 0
    s5 = 0
    gap = inst.repeat_gap
    rev = inst.rev
    for g in range(inst.G):
        s2 += abs(rest[2 * g] - rest[2 * g + 1])
        h = rev[g]
        if g < h and abs(slots[g] // SLOTS_PER_DAY - slots[h] // SLOTS_PER_DAY) < gap:
            s5 += 1
    hard = h1 + h2 + h3
    soft = w["w1"] * s1 + w["w2"] * s2 + w["w3"] * s3 + w["w4"] * s4 + w["w5"] * s5
    f = w["W"] * hard + soft
    if not detail:
        return f
    return f, {"h1": h1, "h2": h2, "h3": h3, "s1": s1, "s2": s2, "s3": s3,
               "s4": s4, "s5": s5, "hard": hard, "soft": soft}
