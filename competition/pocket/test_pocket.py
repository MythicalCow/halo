"""Regression checks for the exact competition evaluation and training pairs."""

import unittest

from data import demonstration, evaluation, pair, rotate
from score import metrics, play_batch
from sim.env import FootballEnv
from sim.planning import plan_family
from sim.scenarios import family


class CompetitionTests(unittest.TestCase):
    def test_rotations_and_identity(self):
        (p, q), (r, s) = evaluation(14371, 1)
        self.assertEqual(FootballEnv(p).reset(), FootballEnv(r).reset())
        self.assertEqual(FootballEnv(q).reset(), FootballEnv(s).reset())
        self.assertNotEqual(p["true_coverage"], r["true_coverage"])
        pid = next(iter(p["letters"]))

        def same_receiver(batch):
            self.assertEqual(len(batch), 2)
            return ["THROW " + w["letters"][pid] for w in (p, q)]

        good = play_batch([p, q], same_receiver)
        self.assertEqual(metrics(good)["consistent_pair_rate"], 1)
        self.assertEqual(good[0]["utility"], good[1]["utility"])
        biased = play_batch([p, q], lambda batch: ["THROW " + p["letters"][pid]] * len(batch))
        self.assertEqual(metrics(biased)["same_receiver"], 0)

    def test_history_and_invalid(self):
        p, q = next(evaluation(29117, 1))

        def respond(batch):
            if len(batch) == 2:
                return ["NO", "WAIT"]
            self.assertEqual([m["role"] for m in batch[0]], ["user", "assistant", "user"])
            self.assertEqual(batch[0][1]["content"], "WAIT")
            return ["THROW " + next(iter(q["letters"].values()))]

        rows = play_batch([p, q], respond)
        self.assertEqual(metrics(rows)["valid"], 0.5)
        self.assertEqual(rows[0]["utility"], -14)
        self.assertEqual(rows[1]["waits"], 1)

    def test_teacher(self):
        worlds = family("pocket-v2-1", "train", 0)
        paths = plan_family(worlds)
        seen = set()
        for p, path in zip(worlds, paths, strict=True):
            row = demonstration(p, path, seen)
            if row:
                a, b = pair(p, row)
                self.assertNotEqual(a["messages"][-1], b["messages"][-1])
                self.assertEqual(a["messages"][0]["content"], FootballEnv(p).reset())
                self.assertEqual(b["messages"][0]["content"], FootballEnv(rotate(p, 0)).reset())
                return
        self.fail("No eligible training example")
