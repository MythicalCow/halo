import argparse
import json
import random
import statistics as st
from pathlib import Path

from data import EVAL_SEEDS, evaluation
from pressure import FINAL, SEEDS, compact
from score import metrics
from sim.env import FootballEnv


def audit(root):
    rows = []
    seeds, count = ((78233, 96739, 116531), 40) if root.parent.name == "replication" else (EVAL_SEEDS, 12)
    if root.parent.name == "confirmation":
        seeds, count = SEEDS, 32
    if root.parent.name == "coached":
        seeds, count = FINAL, 32
    summary = json.loads((root / "summary.json").read_text())
    summaries = []
    for seed in seeds:
        log = json.loads((root / f"{seed}.json").read_text())
        records = log["rows"]
        assert log["summary"] == dict(seed=seed, **metrics(records))
        summaries.append(log["summary"])
        plays = [p for pair in evaluation(seed, count) for p in pair]
        if root.parent.name == "confirmation":
            plays = [compact(p) for p in plays]
        if root.parent.name == "coached":
            plays = [dict(p, observation_mode="coach") for p in plays]
        for p, r in zip(plays, records, strict=True):
            e = FootballEnv(p)
            for action in r["actions"]:
                e.step(action)
            assert (
                e.done
                and abs(e.info["utility"] - r["utility"]) < 1e-8
                and e.info["outcome"] == r["outcome"]
                and e.info.get("receiver") == r["receiver"]
                and e.waits == r["waits"]
            )
        rows.extend(records)
    if summaries != summary["per_seed"] or abs(summary["mean_ep"] - metrics(rows)["ep"]) > 1e-9:
        raise ValueError("summary mismatch")
    return rows


def stats(rows):
    valid = [r for r in rows if r["outcome"] != "invalid"]
    return dict(
        metrics(rows),
        valid_only_ep=st.mean(r["utility"] for r in valid) if valid else None,
        invalid_count=len(rows) - len(valid),
        sacks=sum(r["outcome"] == "sack" for r in rows),
    )


def analyze(root):
    base, trained = [audit(root / k) for k in ("base", "trained")]
    both = [
        (x["utility"], y["utility"])
        for x, y in zip(base, trained, strict=True)
        if "invalid" not in (x["outcome"], y["outcome"])
    ]
    families = [
        st.mean(trained[j]["utility"] - base[j]["utility"] for j in range(i, i + 4)) for i in range(0, len(base), 4)
    ]
    rng = random.Random(4431)
    samples = sorted(st.mean(rng.choices(families, k=len(families))) for _ in range(10000))
    return {
        "base": stats(base),
        "trained": stats(trained),
        "delta_ep": st.mean(families),
        "n_families": len(families),
        "family_bootstrap_95": [samples[249], samples[9749]],
        "common_valid_count": len(both),
        "common_valid_delta": st.mean(y - x for x, y in both) if both else None,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Recompute scores and bootstrap whole families from saved actions.")
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    for folder, name in [
        ("coached", "coached_analysis.json"),
        ("confirmation", "confirmation_analysis.json"),
        ("evaluation", "analysis.json"),
        ("replication", "replication_analysis.json"),
    ]:
        report = analyze(args.root / folder)
        path = args.root / name
        if path.exists() and json.loads(path.read_text()) != report:
            raise ValueError(f"report mismatch in {path}")
        if not path.exists():
            path.write_text(json.dumps(report, indent=2) + "\n")
