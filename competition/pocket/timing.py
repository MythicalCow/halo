"""Compare a fixed delay against the pressure rule on identical test families."""

import json
import sys

from control import decide
from rush import BLIND, fresh
from score import metrics, play_batch


def once(batch):
    return ["WAIT" if len(chat) == 1 else decide(chat, False) for chat in batch]


def run():
    result = {}
    for name, respond in (("one_wait", once), ("pressure", lambda batch: [decide(chat, True) for chat in batch])):
        results = []
        seeds = []
        for seed in BLIND:
            batch = play_batch(fresh(seed), respond)
            seeds.append({"seed": seed, **metrics(batch)})
            results.extend(batch)
        result[name] = {"seeds": seeds, "overall": metrics(results)}
    return result


if __name__ == "__main__":
    sys.stdout.write(json.dumps(run(), indent=2) + "\n")
