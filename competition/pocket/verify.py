"""Verify dataset separation, paired labels and teacher replay before training."""

import argparse
import hashlib
import json
import logging
from pathlib import Path

from data import EVAL_SEEDS, TRAIN_SEED, evaluation, rotate
from sim.env import FootballEnv
from sim.scenarios import family


def check(root):
    train = root / "train.jsonl"
    if (
        hashlib.sha256(train.read_bytes()).hexdigest()
        != "ec9b4cbf98cb449d1d81e5f5b76d0990293479d050522fe296cec53b4f8e0607"
    ):
        raise ValueError("training set differs from the run")
    openings = set()
    fingerprints = set()
    for i in range(300):
        worlds = family(TRAIN_SEED, "train", i)
        fingerprints.add(worlds[0]["fingerprint"])
        for play in worlds:
            for variant in (play, rotate(play, i)):
                openings.add(FootballEnv(variant).reset())
    primary, keys = set(), set()
    n = 0
    with (root / "eval.jsonl").open() as f:
        expected = ({"seed": seed, "play": p, "rotated": q} for seed in EVAL_SEEDS for p, q in evaluation(seed))
        for line, row in zip(f, expected, strict=True):
            if json.loads(line) != json.loads(json.dumps(row)):
                raise ValueError("evaluation drift")
            for key in ("play", "rotated"):
                p = row[key]
                if p["fingerprint"] in fingerprints or FootballEnv(p).reset() in openings:
                    raise ValueError("evaluation overlap")
                n += 1
                primary.add(FootballEnv(p).reset())
                keys.add(p["fingerprint"])
    openings.update(primary)
    fingerprints.update(keys)
    extra = 0
    with (root / "replication.jsonl").open() as f:
        expected = (
            {"seed": seed, "play": p, "rotated": q} for seed in (78233, 96739, 116531) for p, q in evaluation(seed, 40)
        )
        for line, row in zip(f, expected, strict=True):
            if json.loads(line) != json.loads(json.dumps(row)):
                raise ValueError("evaluation drift")
            for key in ("play", "rotated"):
                p = row[key]
                if p["fingerprint"] in fingerprints or FootballEnv(p).reset() in openings:
                    raise ValueError("evaluation overlap")
                extra += 1
    return {
        "training_families": len(fingerprints - keys),
        "replication_episodes": extra,
        "eval_episodes": n,
        "overlap": 0,
    }


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    logging.info("%s", check(parser.parse_args().root))
