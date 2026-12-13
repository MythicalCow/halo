"""Two non-learning controls on the final field reports, without hidden state."""

import json
import re
import sys
from statistics import mean

from pressure import FINAL, coached
from score import metrics, play_batch


def decide(turn, patient):
    # Parse just the rendered observation supplied to either model.
    obs = turn[-1]["content"]
    if (
        patient
        and "Pocket STABLE" in obs
        and "WAIT" in obs.splitlines()[-1]
        and float(re.search(r"elapsed ([0-9.]+)s", obs)[1]) < 3
    ):
        return "WAIT"
    targets = [line.split(" | ") for line in obs.splitlines() if re.match(r"^[A-Z] ", line)]
    return "THROW " + max(targets, key=lambda t: float(t[2]))[0][0]


def run():
    records = list(coached())
    result = {}
    for name, patient in [("widest_now", False), ("widest_after_wait", True)]:
        rows = []
        per_seed = []
        for seed in FINAL:
            plays = [item[k] for item in records if item["seed"] == seed for k in ("play", "rotated")]

            def respond(batch, wait=patient):
                return [decide(t, wait) for t in batch]

            batch = play_batch(plays, respond)
            per_seed.append({"seed": seed, **metrics(batch)})
            rows.extend(batch)
        result[name] = {"per_seed": per_seed, "mean_ep": mean(x["ep"] for x in per_seed), "overall": metrics(rows)}
    return result


if __name__ == "__main__":
    sys.stdout.write(json.dumps(run(), indent=2) + "\n")
