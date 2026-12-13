"""Verify the compact training file, held-out plays and earlier split boundaries."""

import argparse
import hashlib
import json
import logging
from pathlib import Path

from data import EVAL_SEEDS, TRAIN_SEED, evaluation, rotate
from pressure import COUNT, TRAIN, cases, coached, compact
from sim.env import FootballEnv
from sim.scenarios import family


def verify(root):
    path = root / "train.jsonl"
    if (
        hashlib.sha256(path.read_bytes()).hexdigest()
        != "40a5b01c68945544ef7c0b17f51b62a9e1438b822dc765e0ba9e93789ff0ae72"
    ):
        raise ValueError("training digest differs")
    prior = {family(TRAIN_SEED, "train", i)[0]["fingerprint"] for i in range(300)}
    for seeds, n in [(EVAL_SEEDS, 12), ((78233, 96739, 116531), 40)]:
        prior.update(p["fingerprint"] for seed in seeds for p, _ in evaluation(seed, n))
    openings = set()
    current = set()
    for i in range(COUNT):
        worlds = family(TRAIN, "train", i, adaptive=True)
        current.add(worlds[0]["fingerprint"])
        for p in worlds:
            for v in (p, rotate(p, i)):
                openings.add(FootballEnv(compact(v)).reset())
    if len(current) != COUNT or current & prior:
        raise ValueError("training family collision")
    held = set()
    with (root / "test.jsonl").open() as f:
        for line, expected in zip(f, cases(), strict=True):
            if json.loads(line) != json.loads(json.dumps(expected)):
                raise ValueError("test set differs")
            for key in ("play", "rotated"):
                p = expected[key]
                held.add(p["fingerprint"])
                if FootballEnv(p).reset() in openings:
                    raise ValueError("reused opening")
    if len(held) != 96 or held & (prior | current):
        raise ValueError("test family collision")
    new = set()
    with (root / "coached.jsonl").open() as f:
        for line, expected in zip(f, coached(), strict=True):
            if json.loads(line) != json.loads(json.dumps(expected)):
                raise ValueError("coached set differs")
            for key in ("play", "rotated"):
                p = expected[key]
                new.add(p["fingerprint"])
                if FootballEnv(p).reset() in openings:
                    raise ValueError("coached opening reused")
    if len(new) != 96 or new & (prior | current | held):
        raise ValueError("coached family collision")
    logging.info("Verified 96 additional coached families")
    logging.info("Verified %s new training and %s test families", len(current), len(held))


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    verify(parser.parse_args().root)
