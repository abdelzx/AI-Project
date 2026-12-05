"""Tests of the core modules.  Run from the src folder with

    python -m unittest discover -s tests -v
"""

import os
import random
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from fitness import State, evaluate
from ga import run_ga
from greedy import round_robin_order, run_greedy
from instance import Instance, InstanceError, generate_instance, load_instance, save_instance
from ma import run_ma
from operators import mutate, random_chromosome, uniform_crossover
from schedule_io import ScheduleError, load_schedule, save_schedule_csv, save_schedule_json
from stats import rank_sum_test, summary


def tiny_instance():
    """4 teams, 3 halls (Team A and Team D share Hall 1), 6 days, always open."""
    return Instance("tiny", ["Team A", "Team B", "Team C", "Team D"],
                    ["Hall 1", "Hall 2", "Hall 3"], [0, 1, 2, 0], 6,
                    [[True] * 12 for _ in range(3)], min_rest=1, repeat_gap=2)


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
