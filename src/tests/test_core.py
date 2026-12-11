"""Tests of the core modules.  Run from the src folder with

    python -m unittest discover -s tests -v
"""

import os
import random
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from fitness import State, _scan_team, evaluate
from ga import run_ga
from greedy import round_robin_order, run_greedy
from instance import Instance, InstanceError, generate_instance, load_instance, save_instance
from ma import run_ma
from operators import mutate, random_chromosome, uniform_crossover
from schedule_io import ScheduleError, load_schedule, save_schedule_csv, save_schedule_json
from stats import rank_sum_test, summary


INSTANCE_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__)))), "data", "instances")
A, B, C, D = 0, 1, 2, 3


def tiny_instance(days=6, closed=()):
    """4 teams, 3 halls (Team A and Team D share Hall 1), always open except
    for the (hall, slot) pairs in closed."""
    available = [[True] * (2 * days) for _ in range(3)]
    for hall, slot in closed:
        available[hall][slot] = False
    return Instance("tiny", ["Team A", "Team B", "Team C", "Team D"],
                    ["Hall 1", "Hall 2", "Hall 3"], [0, 1, 2, 0], days,
                    available, min_rest=1, repeat_gap=2)


def slots_from_plan(inst, plan):
    """plan maps (home, away) to (day, 'E' or 'L'); days are counted from 1."""
    index = {game: g for g, game in enumerate(inst.games)}
    slots = [None] * inst.G
    for game, (day, band) in plan.items():
        slots[index[game]] = 2 * (day - 1) + (1 if band == "L" else 0)
    assert None not in slots
    return slots


class EvaluationTests(unittest.TestCase):
    """The objective function and the incremental evaluation."""
    def test_hand_counted_schedule(self):
        """A schedule whose violations were counted by hand."""
        inst = tiny_instance()
        index = {game: g for g, game in enumerate(inst.games)}
        slots = [0] * inst.G
        # day 1: A-B early (Hall 1), C-D early (Hall 3)
        # day 2: A-C early,           B-D early
        # day 3: A-D early,           B-C early
        # day 4..6: the return games in the late slots
        plan = {(0, 1): 0, (2, 3): 0, (0, 2): 2, (1, 3): 2, (0, 3): 4, (1, 2): 4,
                (1, 0): 7, (3, 2): 7, (2, 0): 9, (3, 1): 9, (3, 0): 11, (2, 1): 11}
        for game, slot in plan.items():
            slots[index[game]] = slot
        f, c = evaluate(inst, slots, detail=True)
        self.assertEqual((c["h1"], c["h2"], c["h3"]), (0, 0, 0))
        # every team plays on 6 consecutive days: 5 pairs without a rest day
        self.assertEqual(c["s1"], 4 * 5)
        # all teams always have the same rest (0), except in round 1 (both fresh)
        self.assertEqual(c["s2"], 0)
        self.assertEqual(c["s3"], 0)          # 3 early and 3 late games each
        self.assertEqual(c["s4"], 0)          # nobody has 4 home or away in a row
        self.assertEqual(c["s5"], 0)          # return games are 3 days later
        self.assertEqual(f, 5 * 20)

    def check_counts(self, inst, slots, expected, f_expected):
        """Full evaluation and the counters of State both give the hand count."""
        f, counts = evaluate(inst, slots, detail=True)
        for key, value in expected.items():
            self.assertEqual(counts[key], value, key)
        self.assertEqual(f, f_expected)
        state = State(inst, slots)
        self.assertEqual(state.f, f_expected)
        self.assertEqual(state.counts(), counts)

    def test_hand_counted_spread_schedule(self):
        """One round every second day, all games early: only S3 is violated.

        Every team has exactly one rest day between its games, so S1 = 0 and
        the rest of the two opponents is always equal (S2 = 0).  Home/away
        patterns are HHHAAA, AHHHAA, HAAAHH and AAAHHH (S4 = 0) and return
        games are 6 days later (S5 = 0).  Each team has 6 early and 0 late
        games: 6 / 2 = 3 per team, S3 = 12 and f = 2 * 12 = 24.
        """
        inst = tiny_instance(days=12)
        plan = {(A, B): (1, "E"), (C, D): (1, "E"), (A, C): (3, "E"), (B, D): (3, "E"),
                (A, D): (5, "E"), (B, C): (5, "E"), (B, A): (7, "E"), (D, C): (7, "E"),
                (C, A): (9, "E"), (D, B): (9, "E"), (D, A): (11, "E"), (C, B): (11, "E")}
        self.check_counts(inst, slots_from_plan(inst, plan),
                          {"h1": 0, "h2": 0, "h3": 0, "s1": 0, "s2": 0, "s3": 12,
                           "s4": 0, "s5": 0}, 24)

    def test_hand_counted_hard_violations(self):
        """A schedule with a known number of H1, H2 and H3 violations.

        Day 1: A-B and D-C are both early in Hall 1 (shared hall)   -> H2 = 1.
        Day 9: C-A and D-B early, C-B late.  Team C and Team B play twice on
        that day                                                     -> H1 = 2.
        Hall 3 is closed in the late slot of day 9, where C-B is     -> H3 = 1.
        Soft: the second game of B and of C on day 9 comes without rest
        (S1 = 2); both have rest 0 there, all other rests are equal (S2 = 0);
        A and D have 6 early games (3 each), B and C have 5 early and 1 late
        (2 each), S3 = 10; S4 = 0 and S5 = 0.
        f = 10000 * 4 + 5 * 2 + 2 * 10 = 40030.
        """
        late_day_9 = 2 * (9 - 1) + 1
        inst = tiny_instance(days=12, closed=[(2, late_day_9)])
        plan = {(A, B): (1, "E"), (D, C): (1, "E"), (A, C): (3, "E"), (B, D): (3, "E"),
                (A, D): (5, "E"), (B, C): (5, "E"), (B, A): (7, "E"), (C, D): (7, "E"),
                (C, A): (9, "E"), (D, B): (9, "E"), (D, A): (11, "E"), (C, B): (9, "L")}
        self.check_counts(inst, slots_from_plan(inst, plan),
                          {"h1": 2, "h2": 1, "h3": 1, "s1": 2, "s2": 0, "s3": 10,
                           "s4": 0, "s5": 0}, 40030)

    def test_hand_counted_one_game_per_day(self):
        """One game per day for 12 days: S1, S2, S3 and S5 counted by hand.

        Rest before each game (fresh = 3, more than 3 days counts as 3):
            A: d1 3, d2 0, d5 2, d6 0, d9 2, d10 0        -> 3 x no rest
            B: d1 3, d2 0, d7 3 (4 days), d8 0, d11 2, d12 0  -> 3 x no rest
            C: d3 3, d4 0, d5 0, d7 1, d9 1, d11 1        -> 2 x no rest
            D: d3 3, d4 0, d6 1, d8 1, d10 1, d12 1       -> 1 x no rest
        S1 = 9.  Rest differences per game, day 1 to day 12:
        0 0 0 0 2 1 2 1 1 1 1 1, S2 = 10.  A and B have 3 early and 3 late
        games, C has 5 early and 1 late, D has 1 early and 5 late: S3 = 4.
        A-B/B-A and C-D/D-C are one day apart: S5 = 2.  S4 = 0.
        f = 5 * 9 + 10 + 2 * 4 + 4 * 2 = 71.
        """
        inst = tiny_instance(days=12)
        plan = {(A, B): (1, "E"), (B, A): (2, "L"), (C, D): (3, "E"), (D, C): (4, "L"),
                (A, C): (5, "E"), (A, D): (6, "L"), (B, C): (7, "E"), (B, D): (8, "L"),
                (C, A): (9, "E"), (D, A): (10, "L"), (C, B): (11, "E"), (D, B): (12, "L")}
        self.check_counts(inst, slots_from_plan(inst, plan),
                          {"h1": 0, "h2": 0, "h3": 0, "s1": 9, "s2": 10, "s3": 4,
                           "s4": 0, "s5": 2}, 71)

    def test_home_away_runs_of_one_team(self):
        """S4 for one team: 5 home games and then 4 away games in a row.

        With four teams a team has only three home games, so S4 cannot be
        violated in the schedules above.  Here the games of a single team are
        given directly: the 4th and 5th home game and the 4th away game are
        counted, S4 = 3.  One game every second day, so H1 = 0 and S1 = 0.
        """
        home, away = 0, 1
        sides = [home] * 5 + [away] * 4
        seq = [(4 * k, 2 * k + side) for k, side in enumerate(sides)]
        h1, s1, s3, s4, rests = _scan_team(seq, 1, 3)
        self.assertEqual((h1, s1, s4), (0, 0, 3))
        self.assertEqual(rests, [3] + [1] * 8)

    def test_double_booking_adds_one_h2(self):
        """Moving a game onto another game in the same hall adds exactly one H2."""
        inst = generate_instance(8, seed=1)
        result = run_greedy(inst)
        self.assertEqual(result.counts["hard"], 0)
        slots = list(result.slots)
        venue_games = [g for g in range(inst.G) if inst.game_venue[g] == 0]
        slots[venue_games[0]] = slots[venue_games[1]]
        self.assertEqual(evaluate(inst, slots, detail=True)[1]["h2"], 1)

    def test_incremental_equals_full(self):
        """move_value() and apply() agree with a full evaluation after every move."""
        for n in (4, 8, 12):
            inst = generate_instance(n, seed=7)
            rng = random.Random(n)
            state = State(inst, random_chromosome(inst, rng))
            self.assertEqual(state.f, evaluate(inst, state.slots))
            for _ in range(1500):
                g, slot = rng.randrange(inst.G), rng.randrange(inst.m)
                moved = list(state.slots)
                moved[g] = slot
                self.assertEqual(state.move_value(g, slot), evaluate(inst, moved))
                if rng.random() < 0.5:
                    state.apply(g, slot)
                    f, counts = evaluate(inst, state.slots, detail=True)
                    self.assertEqual(state.f, f)
                    self.assertEqual(state.counts(), counts)


class BuilderTests(unittest.TestCase):
    """Every schedule that the constructors produce is a valid schedule."""
    def is_valid(self, inst, slots):
        """Checks H1 to H3 directly, without using the objective function."""
        if len(slots) != inst.G:
            return False
        hall_slots = set()
        team_days = set()
        for g, slot in enumerate(slots):
            if not 0 <= slot < inst.m:
                return False
            hall = inst.game_venue[g]
            if not inst.available[hall][slot]:
                return False                        # H3
            if (hall, slot) in hall_slots:
                return False                        # H2
            hall_slots.add((hall, slot))
            for team in inst.games[g]:
                if (team, slot // 2) in team_days:
                    return False                    # H1
                team_days.add((team, slot // 2))
        return True

    def test_greedy_schedule_is_valid_on_every_instance(self):
        """The baseline places every game once and breaks no hard constraint
        on the seven instance files of the report (4 to 32 teams)."""
        files = sorted(name for name in os.listdir(INSTANCE_DIR) if name.endswith(".json"))
        self.assertEqual(len(files), 7)
        for name in files:
            inst = load_instance(os.path.join(INSTANCE_DIR, name))
            result = run_greedy(inst)
            self.assertTrue(self.is_valid(inst, result.slots), name)
            self.assertEqual(result.counts["hard"], 0, name)
            self.assertEqual(evaluate(inst, result.slots), result.f, name)

    def test_checker_rejects_a_broken_schedule(self):
        """The direct check above really fails when a hard rule is broken."""
        inst = load_instance(os.path.join(INSTANCE_DIR, "league08.json"))
        slots = list(run_greedy(inst).slots)
        first, second = [g for g in range(inst.G) if inst.game_venue[g] == 0][:2]
        slots[first] = slots[second]
        self.assertFalse(self.is_valid(inst, slots))


class OperatorTests(unittest.TestCase):
    """Genetic operators and the game order of the baseline."""
    def test_operators_keep_venues_open(self):
        """Random chromosomes, crossover and mutation never violate H3."""
        inst = generate_instance(8, seed=2)
        rng = random.Random(5)
        a, b = random_chromosome(inst, rng), random_chromosome(inst, rng)
        for _ in range(300):
            child = uniform_crossover(a, b, rng)
            mutate(inst, child, rng, 0.2)
            self.assertEqual(evaluate(inst, child, detail=True)[1]["h3"], 0)
            a, b = b, child

    def test_round_robin_order_has_every_game_once(self):
        """The circle-method order is a permutation of all games."""
        inst = generate_instance(10, seed=1)
        self.assertEqual(sorted(round_robin_order(inst)), list(range(inst.G)))


class AlgorithmTests(unittest.TestCase):
    """Reproducibility, budget and parameter checks of the GA and the MA."""
    def test_same_seed_same_result(self):
        """Two runs with the same seed give the same schedule and history."""
        inst = generate_instance(8, seed=1)
        for run in (run_ga, run_ma):
            first = run(inst, {"budget": 3000}, seed=11)
            second = run(inst, {"budget": 3000}, seed=11)
            self.assertEqual(first.slots, second.slots)
            self.assertEqual(first.history, second.history)

    def test_budget_is_respected(self):
        """The GA uses exactly B evaluations, the MA at most one tried slot more."""
        inst = generate_instance(8, seed=1)
        self.assertEqual(run_ga(inst, {"budget": 2500}, seed=1).evaluations, 2500)
        used = run_ma(inst, {"budget": 2500}, seed=1).evaluations
        self.assertLessEqual(used, 2500 + 1)
        self.assertGreaterEqual(used, 2500)

    def test_search_beats_random_start(self):
        """Best f never gets worse during a run and ends below the start value."""
        inst = generate_instance(8, seed=1)
        for run in (run_ga, run_ma):
            result = run(inst, {"budget": 5000}, seed=3)
            values = [f for _, f in result.history]
            self.assertTrue(all(b <= a for a, b in zip(values, values[1:])))
            self.assertLess(values[-1], values[0])
            self.assertEqual(result.f, values[-1])

    def test_bad_parameters_are_rejected(self):
        """Parameters out of range raise ValueError."""
        inst = generate_instance(8, seed=1)
        with self.assertRaises(ValueError):
            run_ga(inst, {"pop_size": 2})
        with self.assertRaises(ValueError):
            run_ga(inst, {"mutation_rate": 1.5})
        with self.assertRaises(ValueError):
            run_ma(inst, {"ls_steps": 0})


class FileTests(unittest.TestCase):
    """Instance and schedule files and the handling of invalid input."""
    def test_instance_round_trip(self):
        """Saving and loading an instance gives the same instance."""
        inst = generate_instance(8, seed=4)
        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, "inst.json")
            save_instance(inst, path)
            again = load_instance(path)
        self.assertEqual(inst.to_dict(), again.to_dict())

    def test_schedule_round_trip(self):
        """Saving and loading a schedule (CSV and JSON) gives the same slots."""
        inst = generate_instance(8, seed=4)
        slots = run_greedy(inst).slots
        with tempfile.TemporaryDirectory() as folder:
            for name, save in (("s.csv", save_schedule_csv), ("s.json", save_schedule_json)):
                path = os.path.join(folder, name)
                save(inst, slots, path)
                self.assertEqual(load_schedule(inst, path), slots)

    def test_invalid_input_is_reported(self):
        """Wrong generator values and wrong files raise clear errors."""
        with self.assertRaises(InstanceError):
            generate_instance(7)
        with self.assertRaises(InstanceError):
            generate_instance(8, n_days=5)
        with self.assertRaises(InstanceError):
            load_instance("this_file_does_not_exist.json")
        inst = generate_instance(4, seed=1)
        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, "bad.csv")
            with open(path, "w") as handle:
                handle.write("day,time,home,away,venue\n1,early,Team A,Team B,Hall 1\n")
            with self.assertRaises(ScheduleError):
                load_schedule(inst, path)


class StatsTests(unittest.TestCase):
    """The statistics helpers."""
    def test_summary(self):
        """Mean, median, standard deviation, best and worst of a small sample."""
        s = summary([2, 4, 4, 4, 5, 5, 7, 9])
        self.assertEqual(s["mean"], 5)
        self.assertEqual(s["median"], 4.5)
        self.assertAlmostEqual(s["std"], 2.13809, places=4)
        self.assertEqual((s["best"], s["worst"]), (2, 9))

    def test_rank_sum_known_value(self):
        """Checked against scipy.stats.mannwhitneyu (asymptotic method, with
        continuity correction): U = 10.0, p = 0.0028272720911168."""
        a = [1.1, 2.2, 3.3, 4.4, 5.5, 6.6, 7.7, 8.8, 9.9, 10.1]
        b = [5.6, 7.8, 9.1, 10.2, 11.3, 12.4, 13.5, 14.6, 15.7, 16.8]
        u, z, p = rank_sum_test(a, b)
        self.assertEqual(u, 10.0)
        self.assertAlmostEqual(p, 0.0028272720911168, places=10)


if __name__ == "__main__":
    unittest.main()
