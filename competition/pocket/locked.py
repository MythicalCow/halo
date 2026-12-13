"""Reproduce the frozen promotion decision and replay all held-out actions."""

import argparse
import json
from pathlib import Path
from statistics import mean

from control import decide
from data import evaluation
from online_report import compare
from pressure import compact
from receiver_data import DEV, HOLD
from replay import stats
from score import metrics, play_batch
from sim.env import FootballEnv


def choose(diff, wins, invalid_change, sack_change):
    return (
        diff["delta"] > 0.02 and wins >= 2 and diff["reserved_delta"] >= 0 and invalid_change <= 0 and sack_change <= 1
    )


def evaluate(root, development):
    names, seeds, count = (("incumbent", "candidate"), DEV, 24) if development else (("base", "selected"), HOLD, 48)
    records = {k: [] for k in names}
    summaries = {k: [] for k in names}
    controls = []
    for seed in seeds:
        plays = [compact(p) for pair in evaluation(seed, count) for p in pair]
        for name in names:
            data = json.loads((root / name / f"{seed}.json").read_text())
            for p, row in zip(plays, data["rows"], strict=True):
                env = FootballEnv(p)
                for action in row["actions"]:
                    env.step(action)
                if (
                    not env.done
                    or env.info["outcome"] != row["outcome"]
                    or env.waits != row["waits"]
                    or env.info.get("receiver") != row["receiver"]
                    or abs(env.info["utility"] - row["utility"]) > 1e-8
                ):
                    raise ValueError("replay mismatch")
            if data["summary"] != {"seed": seed, **metrics(data["rows"])}:
                raise ValueError("score drift")
            records[name].extend(data["rows"])
            summaries[name].append(data["summary"])
        if not development:
            controls.extend(play_batch(plays, lambda batch: [decide(t, True) for t in batch]))
    report = {k: stats(v) for k, v in records.items()}
    for name in names:
        log = json.loads((root / name / "summary.json").read_text())
        if log["per_seed"] != summaries[name] or log["mean_ep"] != mean(x["ep"] for x in summaries[name]):
            raise ValueError("summary drift")
    a, b = names
    diff = compare(records[a], records[b])
    report["paired"] = diff
    wins = sum(y["ep"] > x["ep"] for x, y in zip(summaries[a], summaries[b], strict=True))
    report["seed_wins"] = wins
    if development:
        report["promote"] = choose(
            diff,
            wins,
            report[b]["invalid_count"] - report[a]["invalid_count"],
            report[b]["sacks"] - report[a]["sacks"],
        )
    else:
        report["script"] = stats(controls)
        report["vs_script"] = compare(controls, records[b])
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("--development", action="store_true")
    args = parser.parse_args()
    result = evaluate(args.root, args.development)
    file = args.root / "report.json"
    if file.exists() and json.loads(file.read_text()) != result:
        raise ValueError("report drift")
    if not file.exists():
        file.write_text(json.dumps(result, indent=2) + "\n")
