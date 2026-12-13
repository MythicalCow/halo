"""Boundary checks for the fixed selection rule."""

import unittest

from locked import choose
from receiver_data import DEV, HOLD, examples
from rush import BLIND, replay


class GateTests(unittest.TestCase):
    def test_all_requirements(self):
        diff = {"delta": 0.021, "reserved_delta": 0}
        self.assertTrue(choose(diff, 2, 0, 1))
        for wins, invalid, sacks in [(1, 0, 1), (3, 1, 0), (3, 0, 2)]:
            self.assertFalse(choose(diff, wins, invalid, sacks))
        self.assertFalse(choose(dict(diff, delta=0.02), 3, 0, 0))
        self.assertFalse(choose(dict(diff, reserved_delta=-0.001), 3, 0, 0))

    def test_training_states(self):
        self.assertEqual(len(set(DEV + HOLD + BLIND)), 9)
        for play, chat in examples():
            env = replay(play, chat)
            self.assertFalse(env.done)
            self.assertNotIn("Coach:", chat[-1]["content"])
            self.assertTrue(env.view()["pressure"] >= 0.4 or env.view()["t"] >= 3)
