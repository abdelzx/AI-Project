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

Two ways of computing f are provided:
    evaluate()   full evaluation of a chromosome, O(n^2 log n)
    State        keeps counters so that the effect of moving ONE game can be
                 computed in O(n log n) (incremental evaluation, used by the
                 local search of the memetic algorithm and by the greedy
                 baseline)
"""

from bisect import bisect_left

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


class State:
    """A schedule together with the counters needed for incremental evaluation.

    ``move_value(g, b)`` returns the value f would have if game g were moved
    to slot b, without changing the schedule; ``apply(g, b)`` performs the
    move.  A slot value of -1 means "game not placed yet" (used by the greedy
    constructor), such games are ignored by every constraint.
    """

    def __init__(self, inst, slots):
        """Build all counters from a list of slots (-1 = game not placed)."""
        self.inst = inst
        self.slots = list(slots)
        n, m = inst.n, inst.m
        self.day_count = [[0] * inst.n_days for _ in range(n)]     # H1
        self.venue_count = [[0] * m for _ in range(inst.n_venues)]  # H2
        self.h1 = self.h2 = self.h3 = 0
        for g, slot in enumerate(self.slots):
            if slot < 0:
                continue
            i, j = inst.games[g]
            venue = inst.game_venue[g]
            day = slot // SLOTS_PER_DAY
            for t in (i, j):
                if self.day_count[t][day]:
                    self.h1 += 1
                self.day_count[t][day] += 1
            if self.venue_count[venue][slot]:
                self.h2 += 1
            self.venue_count[venue][slot] += 1
            if not inst.available[venue][slot]:
                self.h3 += 1
        # soft parts per team and rest before every game
        self.team_soft = [(0, 0, 0)] * n          # (s1, s3, s4) of each team
        self.rest = [inst.rest_cap] * (2 * inst.G)
        for t in range(n):
            seq = self._sequence(t)
            _, a, b, c, rests = _scan_team(seq, inst.min_rest, inst.rest_cap)
            self.team_soft[t] = (a, b, c)
            for (_, code), r in zip(seq, rests):
                self.rest[code] = r
        self.s1 = sum(p[0] for p in self.team_soft)
        self.s3 = sum(p[1] for p in self.team_soft)
        self.s4 = sum(p[2] for p in self.team_soft)
        self.s2 = sum(self._s2_of(g) for g in range(inst.G))
        self.s5 = sum(self._s5_of(g, self.slots[g]) for g in range(inst.G)
                      if g < inst.rev[g])
        self.f = self._total()

    # -- helpers --------------------------------------------------------
    def _sequence(self, team, skip=-1):
        """Sorted (slot, code) list of the placed games of a team, without game skip."""
        slots = self.slots
        return sorted((slots[g], 2 * g + side)
                      for g, side in self.inst.team_games[team]
                      if g != skip and slots[g] >= 0)

    def _s2_of(self, g):
        """S2 term of game g (0 while the game is not placed)."""
        if self.slots[g] < 0:
            return 0
        return abs(self.rest[2 * g] - self.rest[2 * g + 1])

    def _s5_of(self, g, slot):
        """S5 term of the pair of game g if g is in the given slot."""
        other = self.slots[self.inst.rev[g]]
        if slot < 0 or other < 0:
            return 0
        gap = abs(slot // SLOTS_PER_DAY - other // SLOTS_PER_DAY)
        return 1 if gap < self.inst.repeat_gap else 0

    def _total(self):
        """f computed from the stored violation counts."""
        w = self.inst.weights
        return (w["W"] * (self.h1 + self.h2 + self.h3) + w["w1"] * self.s1
                + w["w2"] * self.s2 + w["w3"] * self.s3 + w["w4"] * self.s4
                + w["w5"] * self.s5)

    def counts(self):
        """Dictionary of violation counts in the same format as evaluate()."""
        w = self.inst.weights
        hard = self.h1 + self.h2 + self.h3
        soft = self.f - w["W"] * hard
        return {"h1": self.h1, "h2": self.h2, "h3": self.h3, "s1": self.s1,
                "s2": self.s2, "s3": self.s3, "s4": self.s4, "s5": self.s5,
                "hard": hard, "soft": soft}

    def hard_games(self):
        """Games that take part in a hard violation (H1, H2 or H3)."""
        inst = self.inst
        found = []
        for g, slot in enumerate(self.slots):
            if slot < 0:
                continue
            i, j = inst.games[g]
            venue = inst.game_venue[g]
            day = slot // SLOTS_PER_DAY
            if (self.day_count[i][day] > 1 or self.day_count[j][day] > 1
                    or self.venue_count[venue][slot] > 1
                    or not inst.available[venue][slot]):
                found.append(g)
        return found

    # -- incremental evaluation -----------------------------------------
    def prepare(self, g):
        """Sort the other games of the two teams of g once.

        The result is passed to move_value() for every slot that is tried
        for game g, so the two sorts are not repeated for each slot.
        """
        i, j = self.inst.games[g]
        return self._sequence(i, skip=g), self._sequence(j, skip=g)

    def _try(self, g, b, base):
        """Evaluate game g in slot b.  Returns everything apply() needs."""
        inst = self.inst
        w = inst.weights
        a = self.slots[g]
        i, j = inst.games[g]
        venue = inst.game_venue[g]
        d_hard = 0
        # H1: one game per team and day
        day_a = a // SLOTS_PER_DAY if a >= 0 else -1
        day_b = b // SLOTS_PER_DAY
        if day_a != day_b:
            for t in (i, j):
                row = self.day_count[t]
                if day_a >= 0 and row[day_a] > 1:
                    d_hard -= 1
                if row[day_b] >= 1:
                    d_hard += 1
        # H2: one game per venue and slot;  H3: venue open
        row = self.venue_count[venue]
        if a >= 0:
            if row[a] > 1:
                d_hard -= 1
            if not inst.available[venue][a]:
                d_hard -= 1
        if row[b] >= 1:
            d_hard += 1
        if not inst.available[venue][b]:
            d_hard += 1
        # S1, S3, S4 of the two teams and their new rests
        new_rest = {}
        parts = []
        d_soft = 0
        for team, side, others in ((i, 0, base[0]), (j, 1, base[1])):
            item = (b, 2 * g + side)
            pos = bisect_left(others, item)
            seq = others[:pos] + [item] + others[pos:]
            _, s1, s3, s4, rests = _scan_team(seq, inst.min_rest, inst.rest_cap)
            old = self.team_soft[team]
            d_soft += (w["w1"] * (s1 - old[0]) + w["w3"] * (s3 - old[1])
                       + w["w4"] * (s4 - old[2]))
            parts.append((s1, s3, s4))
            for (_, code), r in zip(seq, rests):
                new_rest[code] = r
        # S2 of every game that shares a team with g
        rest = self.rest
        d_s2 = 0
        slots = self.slots
        for h in inst.affected[g]:
            if h != g and slots[h] < 0:
                continue
            new = abs(new_rest.get(2 * h, rest[2 * h])
                      - new_rest.get(2 * h + 1, rest[2 * h + 1]))
            old_term = abs(rest[2 * h] - rest[2 * h + 1]) if slots[h] >= 0 else 0
            d_s2 += new - old_term
        d_s5 = self._s5_of(g, b) - self._s5_of(g, a)
        d_soft += w["w2"] * d_s2 + w["w5"] * d_s5
        value = self.f + w["W"] * d_hard + d_soft
        return value, parts, new_rest, d_s2, d_s5

    def move_value(self, g, b, base=None):
        """Value of f if game g were moved to slot b (the schedule is not changed)."""
        if b == self.slots[g]:
            return self.f
        if base is None:
            base = self.prepare(g)
        return self._try(g, b, base)[0]

    def apply(self, g, b, base=None):
        """Move game g to slot b and update all counters.  Returns the new f."""
        inst = self.inst
        a = self.slots[g]
        if a == b:
            return self.f
        if base is None:
            base = self.prepare(g)
        value, parts, new_rest, d_s2, d_s5 = self._try(g, b, base)
        i, j = inst.games[g]
        venue = inst.game_venue[g]
        day_b = b // SLOTS_PER_DAY
        for t in (i, j):
            row = self.day_count[t]
            if a >= 0:
                day_a = a // SLOTS_PER_DAY
                row[day_a] -= 1
                if row[day_a] >= 1:
                    self.h1 -= 1
            if row[day_b] >= 1:
                self.h1 += 1
            row[day_b] += 1
        row = self.venue_count[venue]
        if a >= 0:
            row[a] -= 1
            if row[a] >= 1:
                self.h2 -= 1
            if not inst.available[venue][a]:
                self.h3 -= 1
        if row[b] >= 1:
            self.h2 += 1
        row[b] += 1
        if not inst.available[venue][b]:
            self.h3 += 1
        for team, part in ((i, parts[0]), (j, parts[1])):
            old = self.team_soft[team]
            self.s1 += part[0] - old[0]
            self.s3 += part[1] - old[1]
            self.s4 += part[2] - old[2]
            self.team_soft[team] = part
        for code, r in new_rest.items():
            self.rest[code] = r
        self.s2 += d_s2
        self.s5 += d_s5
        self.slots[g] = b
        self.f = value
        return value


def describe_violations(inst, slots, limit=200):
    """Human-readable list of the violations of a schedule (for the GUI and CLI)."""
    lines = []
    m = inst.m
    by_key = {}
    for g, slot in enumerate(slots):
        venue = inst.game_venue[g]
        if not inst.available[venue][slot]:
            lines.append("H3  %s is closed on %s (%s)" % (
                inst.venue_names[venue], inst.slot_label(slot), inst.game_label(g)))
        by_key.setdefault(venue * m + slot, []).append(g)
    for key, group in sorted(by_key.items()):
        if len(group) > 1:
            lines.append("H2  %s hosts %d games on %s: %s" % (
                inst.venue_names[key // m], len(group), inst.slot_label(key % m),
                "; ".join(inst.game_label(g) for g in group)))
    rest = [0] * (2 * inst.G)
    for team, games in enumerate(inst.team_games):
        name = inst.team_names[team]
        seq = sorted((slots[g], 2 * g + side) for g, side in games)
        prev_day = None
        run_side, run_len = -1, 0
        early = 0
        for slot, code in seq:
            day = slot // SLOTS_PER_DAY
            early += 1 if slot % SLOTS_PER_DAY == 0 else 0
            if prev_day is None:
                rest[code] = inst.rest_cap
            else:
                gap = day - prev_day - 1
                if gap < 0:
                    lines.append("H1  %s plays twice on day %d" % (name, day + 1))
                if gap < inst.min_rest:
                    lines.append("S1  %s has %d rest day(s) before day %d"
                                 % (name, max(gap, 0), day + 1))
                rest[code] = 0 if gap < 0 else min(gap, inst.rest_cap)
            side = code & 1
            if side == run_side:
                run_len += 1
                if run_len > 3:
                    lines.append("S4  %s plays game %d in a row %s on day %d" % (
                        name, run_len, "at home" if side == 0 else "away", day + 1))
            else:
                run_side, run_len = side, 1
            prev_day = day
        diff = abs(2 * early - len(seq)) // 2
        if diff:
            lines.append("S3  %s has %d early and %d late games"
                         % (name, early, len(seq) - early))
    for g in range(inst.G):
        diff = abs(rest[2 * g] - rest[2 * g + 1])
        if diff:
            lines.append("S2  %s on %s: rest differs by %d day(s)" % (
                inst.game_label(g), inst.slot_label(slots[g]), diff))
        h = inst.rev[g]
        if g < h:
            gap = abs(slots[g] // SLOTS_PER_DAY - slots[h] // SLOTS_PER_DAY)
            if gap < inst.repeat_gap:
                lines.append("S5  %s and the return game are only %d day(s) apart"
                             % (inst.game_label(g), gap))
    lines.sort()
    if len(lines) > limit:
        extra = len(lines) - limit
        lines = lines[:limit] + ["... and %d more" % extra]
    return lines
