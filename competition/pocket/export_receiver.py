"""Audit family separation across all experiments before exporting the last splits."""

import argparse
from pathlib import Path

from data import EVAL_SEEDS, TRAIN_SEED, evaluation, rotate, write
from pressure import COUNT, FINAL, SEEDS, TRAIN, compact
from receiver_data import DEV, HOLD, examples
from rush import BLIND, prefixes
from sim.env import FootballEnv
from sim.scenarios import family


def export(root):
    root.mkdir(parents=True, exist_ok=True)
    fingerprints = set()
    observations = set()

    def add(plays, count):
        keys = set()
        seen = set()
        for p in plays:
            keys.add(p["fingerprint"])
            seen.add(FootballEnv(compact(p)).reset())
        if len(keys) != count or keys & fingerprints or seen & observations:
            raise ValueError("split overlap")
        fingerprints.update(keys)
        observations.update(seen)

    for seed, n, adaptive in [(TRAIN_SEED, 300, False), (TRAIN, COUNT, True)]:
        add((v for i in range(n) for p in family(seed, "train", i, adaptive=adaptive) for v in (p, rotate(p, i))), n)
    add((p for p, _ in prefixes()), 207)
    for seeds, n in [(EVAL_SEEDS, 12), ((78233, 96739, 116531), 40), (FINAL + SEEDS + BLIND, 32)]:
        add((p for seed in seeds for pair in evaluation(seed, n) for p in pair), len(seeds) * n)
    train = list(examples())
    add((p for p, _ in train), 384)
    write(root / "receiver.jsonl", ({"play": p, "messages": chat} for p, chat in train))
    for name, seeds, count in [("development", DEV, 24), ("confirmation", HOLD, 48)]:
        rows = [{"seed": seed, "play": compact(p)} for seed in seeds for pair in evaluation(seed, count) for p in pair]
        add((r["play"] for r in rows), len(seeds) * count)
        write(root / (name + ".jsonl"), rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    export(parser.parse_args().root)
