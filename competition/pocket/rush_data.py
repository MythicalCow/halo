"""Export the exact online curriculum and verify the blind split."""

import argparse
import logging
from pathlib import Path

from data import EVAL_SEEDS, TRAIN_SEED, evaluation, rotate, write
from pressure import COUNT, FINAL, SEEDS, TRAIN, compact
from rush import BLIND, fresh, prefixes, replay
from sim.env import FootballEnv
from sim.scenarios import family


def export(root):
    root.mkdir(parents=True, exist_ok=True)
    old = {family(TRAIN_SEED, "train", i)[0]["fingerprint"] for i in range(300)}
    for seeds, n in [(EVAL_SEEDS, 12), ((78233, 96739, 116531), 40), (FINAL + SEEDS, 32)]:
        old.update(p["fingerprint"] for seed in seeds for p, _ in evaluation(seed, n))
    prompts = set()
    for i in range(COUNT):
        for play in family(TRAIN, "train", i, adaptive=True):
            old.add(play["fingerprint"])
            for v in (play, rotate(play, i)):
                prompts.add(FootballEnv(compact(v)).reset())
    train = prefixes()
    for i, (p, chat) in enumerate(train):
        env = replay(p, chat)
        if (env.view()["pressure"] >= 0.4) != bool(i % 2) or p["fingerprint"] in old:
            raise ValueError("invalid curriculum")
        prompts.add(chat[0]["content"])
    old.update(p["fingerprint"] for p, _ in train)
    held = [{"seed": seed, "play": p} for seed in BLIND for p in fresh(seed)]
    keys = {row["play"]["fingerprint"] for row in held}
    if len(keys) != 96 or old & keys or any(FootballEnv(row["play"]).reset() in prompts for row in held):
        raise ValueError("blind split leakage")
    write(root / "train.jsonl", ({"play": p, "messages": chat} for p, chat in train))
    write(root / "blind.jsonl", held)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    export(parser.parse_args().output)
