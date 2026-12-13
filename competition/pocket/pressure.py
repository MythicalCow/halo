"""Fresh, closed-loop pocket drills with a short public scouting report."""

import argparse
from pathlib import Path

from data import evaluation, rotate, write
from sim.env import FootballEnv
from sim.planning import plan_family
from sim.scenarios import family

FINAL = (324181, 450797, 561019)
SEEDS = (178021, 210967, 253067)
TRAIN = "pocket-shift-3"
COUNT = 240


def compact(p):
    return dict(p, observation_mode="compact")


def coached():
    for seed in FINAL:
        for p, q in evaluation(seed, 32):
            yield {
                "seed": seed,
                "play": dict(p, observation_mode="coach"),
                "rotated": dict(q, observation_mode="coach"),
            }


def cases():
    for seed in SEEDS:
        for p, q in evaluation(seed, 32):
            yield {"seed": seed, "play": compact(p), "rotated": compact(q)}


def drills():
    seen = set()
    for i in range(COUNT):
        worlds = [compact(p) for p in family(TRAIN, "train", i, adaptive=True)]
        plans = plan_family(worlds)
        for j in range(8):
            p = worlds[j]
            if (j // 2) % 2 != i % 2:
                continue
            a, b = FootballEnv(p), FootballEnv(rotate(p, i))
            x, y = a.reset(), b.reset()
            left, right = [], []
            for node in plans[j]:
                if x != node["obs"]:
                    raise ValueError("trace drift")
                act = node["recommendation"]
                if a.view()["pressure"] >= 0.4 or a.view()["t"] >= 3.0:
                    act = max((k for k in node["values"] if k.startswith("THROW")), key=node["values"].get)
                alt = act if act == "WAIT" else "THROW " + b.params["letters"][a.letter_to_id[act[-1]]]
                for hist, obs, text in [(left, x, act), (right, y, alt)]:
                    hist.extend(
                        [{"role": "user", "content": obs}, {"role": "assistant", "content": "ACTION: " + text}]
                    )
                x, ra, da, ia = a.step(act)
                y, rb, db, ib = b.step(alt)
                if (ra, da, ia.get("receiver")) != (rb, db, ib.get("receiver")):
                    raise ValueError("pair drift")
                if da:
                    break
            if not a.done:
                raise ValueError("unfinished demonstration")
            if ia["outcome"] == "throw":
                for hist in (left, right):
                    key = tuple(m["content"] for m in hist)
                    if key not in seen:
                        seen.add(key)
                        yield {"messages": hist}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("out", type=Path)
    root = parser.parse_args().out
    root.mkdir(parents=True, exist_ok=True)
    write(root / "test.jsonl", cases())
    write(root / "coached.jsonl", coached())
    write(root / "train.jsonl", drills())
