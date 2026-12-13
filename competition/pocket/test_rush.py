"""Test the curriculum and scoring with public observations only."""

import unittest

from online_report import compare
from rush import BLIND, fresh, prefixes, replay


class RushTests(unittest.TestCase):
    def test_curriculum(self):
        rows = prefixes()
        self.assertEqual(len(rows), 240)
        for i, (play, chat) in enumerate(rows):
            self.assertEqual(replay(play, chat).view()["pressure"] >= 0.4, bool(i % 2))
            self.assertTrue(all("Coach:" not in turn["content"] for turn in chat))
        held = {p["fingerprint"] for seed in BLIND for p in fresh(seed)}
        self.assertEqual(len(held), 96)
        self.assertTrue(held.isdisjoint({p["fingerprint"] for p, _ in rows}))

    def test_invalid_is_retained(self):
        invalid = {"outcome": "invalid", "utility": -14}
        valid = {"outcome": "throw", "utility": 0}
        result = compare([invalid, valid, valid, valid], [valid] * 4)
        self.assertEqual(result["delta"], 3.5)
        self.assertEqual(result["valid_delta"], 0)
