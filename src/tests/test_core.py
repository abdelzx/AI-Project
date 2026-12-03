"""Tests of the core modules.  Run from the src folder with

    python -m unittest discover -s tests -v
"""

import os
import random
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from fitness import State, evaluate
from instance import Instance
from operators import random_chromosome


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
        plan = {(0, 1): 0, (2, 3): 0, (0, 2): 2, (1, 3): 2, (0, 3): 4, (1, 2): 4,
                (1, 0): 7, (3, 2): 7, (2, 0): 9, (3, 1): 9, (3, 0): 11, (2, 1): 11}
        for game, slot in plan.items():
            slots[index[game]] = slot
        f, c = evaluate(inst, slots, detail=True)
        self.assertEqual((c["h1"], c["h2"], c["h3"]), (0, 0, 0))
        self.assertEqual(c["s1"], 4 * 5)
        self.assertEqual(c["s2"], 0)
        self.assertEqual(c["s3"], 0)
        self.assertEqual(c["s4"], 0)
        self.assertEqual(c["s5"], 0)
        self.assertEqual(f, 5 * 20)

    def test_double_booking_adds_one_h2(self):
        """Inserting a second game into an occupied (venue, slot) adds one H2."""
        inst = tiny_instance()
        index = {game: g for g, game in enumerate(inst.games)}
        plan = {(0, 1): 0, (2, 3): 0, (0, 2): 2, (1, 3): 2, (0, 3): 4, (1, 2): 4,
                (1, 0): 7, (3, 2): 7, (2, 0): 9, (3, 1): 9, (3, 0): 11, (2, 1): 11}
        slots = [0] * inst.G
        for game, slot in plan.items():
            slots[index[game]] = slot
        _, before = evaluate(inst, slots, detail=True)
        self.assertEqual(before["h2"], 0)
        slots[index[(0, 3)]] = 0
        _, after = evaluate(inst, slots, detail=True)
        self.assertEqual(after["h2"] - before["h2"], 1)

    def test_incremental_equals_full(self):
        """move_value() and apply() agree with a full evaluation after every move."""
        inst = tiny_instance()
        rng = random.Random(0)
        state = State(inst, random_chromosome(inst, rng))
        self.assertEqual(state.f, evaluate(inst, state.slots))
        for _ in range(1500):
            g = rng.randrange(inst.G)
            slot = rng.choice(inst.avail_slots[g])
            moved = list(state.slots)
            moved[g] = slot
            self.assertEqual(state.move_value(g, slot), evaluate(inst, moved))
            if rng.random() < 0.5:
                state.apply(g, slot)
                f, counts = evaluate(inst, state.slots, detail=True)
                self.assertEqual(state.f, f)
                self.assertEqual(state.counts(), counts)


if __name__ == "__main__":
    unittest.main()
