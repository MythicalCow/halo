"""Audit unassisted base, supervised and online policies on the same families."""

import argparse
import json
import random
from pathlib import Path
from statistics import mean

from control import decide
from replay import stats
from rush import BLIND, fresh
from score import metrics, play_batch
from sim.env import FootballEnv


def compare(x, y):
    pairs = list(zip(x, y, strict=True))
    if len(pairs) % 4 or not pairs:
        raise ValueError("expected four plays per family")
    changes = [b["utility"] - a["utility"] for a, b in pairs]
    valid = [b["utility"] - a["utility"] for a, b in pairs if "invalid" not in (a["outcome"], b["outcome"])]
    groups = [mean(changes[i : i + 4]) for i in range(0, len(pairs), 4)]
    rng = random.Random(4431)
    sample = sorted(mean(rng.choices(groups, k=len(groups))) for _ in range(10000))
    return {
        "delta": mean(changes),
        "interval": [sample[249], sample[9749]],
        "valid_delta": mean(valid) if valid else None,
        "valid_pairs": len(valid),
        "reserved_delta": mean(groups[1::2]) if len(groups) > 1 else None,
    }


def audit(root, seeds=BLIND):
    policies = ["base", "parent", "online"]
    results = {k: [] for k in [*policies, "script"]}
    for seed in seeds:
        plays = fresh(seed)
        for name in policies:
            data = json.loads((root / name / f"{seed}.json").read_text())
            for play, row in zip(plays, data["rows"], strict=True):
                env = FootballEnv(play)
                for text in row["actions"]:
                    env.step(text)
                if (
                    not env.done
                    or abs(env.info["utility"] - row["utility"]) > 1e-8
                    or env.info["outcome"] != row["outcome"]
                    or env.waits != row["waits"]
                    or env.info.get("receiver") != row["receiver"]
                ):
                    raise ValueError("replay mismatch")
            if {"seed": seed, **metrics(data["rows"])} != data["summary"]:
                raise ValueError("seed metrics differ")
            results[name].extend(data["rows"])
        results["script"].extend(play_batch(plays, lambda batch: [decide(chat, True) for chat in batch]))
    report = {k: stats(v) for k, v in results.items()}
    for name in policies:
        log = json.loads((root / name / "summary.json").read_text())
        if abs(log["mean_ep"] - report[name]["ep"]) > 1e-8 or log["per_seed"] != [
            json.loads((root / name / f"{s}.json").read_text())["summary"] for s in seeds
        ]:
            raise ValueError("aggregate mismatch")
    for name in ("parent", "base", "script"):
        report["vs_" + name] = compare(results[name], results["online"])
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("--seeds", nargs=3, type=int, default=BLIND)
    args = parser.parse_args()
    report = audit(args.root, args.seeds)
    path = args.root / "report.json"
    if path.exists() and json.loads(path.read_text()) != report:
        raise ValueError("report mismatch")
    if not path.exists():
        path.write_text(json.dumps(report, indent=2) + "\n")
