"""Replay throws against the widest receiver at the model's release time."""

import json
import random
import sys
from pathlib import Path
from statistics import mean

from control import decide
from pressure import FINAL, coached
from sim.env import FootballEnv


def comparison(play, row):
    env = FootballEnv(play)
    obs = env.reset()
    for action in row["actions"][:-1]:
        obs, _, done, _ = env.step(action)
        if done:
            raise ValueError("premature end")
    action = decide([{"content": obs}], False)
    env.step(action)
    if row["outcome"] != "throw" or env.info["outcome"] != "throw":
        raise ValueError("requires two valid throws")
    if row["waits"] != env.waits:
        raise ValueError("release time differs")
    return row["utility"], env.info["utility"], int(row["receiver"] != env.info["receiver"])


def summarize(groups):
    rng = random.Random(4431)
    diffs = [mean(a - b for a, b, _ in g) for g in groups]
    samples = sorted(mean(rng.choices(diffs, k=len(groups))) for _ in range(10000))
    pairs = [x for g in groups for x in g]
    return {
        "families": len(groups),
        "plays": len(pairs),
        "trained_ep": mean(x[0] for x in pairs),
        "widest_ep": mean(x[1] for x in pairs),
        "different_target": sum(x[2] for x in pairs),
        "delta_ep": mean(diffs),
        "family_bootstrap_95": [samples[249], samples[9749]],
    }


def run(root):
    paths = [root / "coached" / "trained" / f"{seed}.json" for seed in FINAL]
    rows = [r for path in paths for r in json.loads(path.read_text())["rows"]]
    plays = [row[k] for row in coached() for k in ("play", "rotated")]
    buckets = {"all": [], "familiar": [], "reserved": []}
    for i in range(0, len(plays), 4):
        group = plays[i : i + 4]
        if len({p["fingerprint"] for p in group}) != 1:
            raise ValueError("family mismatch")
        split = {"fresh": "reserved", "test": "familiar"}[group[0]["split"]]
        values = [comparison(p, r) for p, r in zip(group, rows[i : i + 4], strict=True)]
        buckets["all"].append(values)
        buckets[split].append(values)
    if len(rows) != len(plays):
        raise ValueError("log length mismatch")
    return {k: summarize(v) for k, v in buckets.items()}


if __name__ == "__main__":
    sys.stdout.write(json.dumps(run(Path(__file__).parent / "results"), indent=2) + "\n")
