"""Regression checks for the exact competition evaluation and training pairs."""

import unittest

from control import decide
from data import demonstration, evaluation, pair, rotate
from pressure import cases, coached, compact
from score import metrics, play_batch
from sim.env import FootballEnv
from sim.planning import plan_family
from sim.scenarios import family
from target_check import comparison


class CompetitionTests(unittest.TestCase):
    def test_target_check(self):
        play = next(coached())["play"]
        row = play_batch([play], lambda batch: [decide(batch[0], False)])[0]
        self.assertEqual(comparison(play, row), (row["utility"], row["utility"], 0))
        with self.assertRaises(ValueError):
            comparison(play, dict(row, waits=1))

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

    def test_compact_view(self):
        row = next(cases())
        p = row["play"]
        a, b = FootballEnv(p), FootballEnv(dict(p, observation_mode="full"))
        obs = a.reset()
        for _ in range(7):
            self.assertEqual("Pocket HOT" in obs, a.view()["pressure"] >= 0.4)
            self.assertNotIn(p["fingerprint"], obs)
            text = "WAIT" if a.view()["can_wait"] else "THROW " + next(iter(p["letters"].values()))
            obs, *r = a.step(text)
            self.assertEqual(r, list(b.step(text)[1:]))
            if a.done:
                break
        self.assertTrue(a.done)
        self.assertEqual(compact(p), p)

    def test_coach_is_advisory(self):
        hot = False
        for row in coached():
            p = row["play"]
            a, b = FootballEnv(p), FootballEnv(compact(p))
            x, y = a.reset(), b.reset()
            while not a.done:
                self.assertEqual(x.split("\nCoach:")[0], y)
                self.assertEqual("Coach:" in x, a.view()["pressure"] >= 0.4)
                hot = hot or "Coach:" in x
                x, *out = a.step("WAIT")
                y, *ref = b.step("WAIT")
                self.assertEqual(out, ref)
            if hot:
                break
        self.assertTrue(hot)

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
