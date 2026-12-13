"""Regenerate paired training examples and independent evaluation families."""

import argparse
import hashlib
import json
import logging
from pathlib import Path

from sim.decision import Action
from sim.env import FootballEnv
from sim.planning import plan_family, teacher
from sim.scenarios import family

TRAIN_SEED = "pocket-v2-1"
EVAL_SEEDS = (14371, 29117, 44839)


def rotate(play, index):
    """Keep the eligible set fixed, including any gaps from a blocking back."""
    labels = sorted(play["letters"].values())
    shift = 1 + index % (len(labels) - 1)
    mapping = dict(zip(labels, labels[shift:] + labels[:shift], strict=False))
    return dict(play, letters={k: mapping[v] for k, v in play["letters"].items()})


def demonstration(play, path, seen):
    """Select one unambiguous teacher conversation, deduplicated by history."""
    episode = teacher(play, path)
    if episode["info"]["outcome"] != "throw":
        return None
    for node in path[: len(episode["actions"])]:
        best, second = sorted(node["values"].values(), reverse=True)[:2]
        if best - second < 0.01:
            return None
    key = json.dumps(episode["messages"])
    if key in seen:
        return None
    seen.add(key)
    return {
        "episode_id": play["episode_id"],
        "messages": episode["messages"],
        "reward": episode["reward"],
    }


def pair(play, row):
    # Use the same permutation in all four possible worlds of one family.
    alt = rotate(play, int(play["episode_id"].rsplit("_", 1)[1]) // 4)
    original, shifted = FootballEnv(play), FootballEnv(alt)
    x, y = original.reset(), shifted.reset()
    messages = row["messages"]
    new = []
    for i in range(0, len(messages), 2):
        if original.done or messages[i] != {"role": "user", "content": x}:
            raise ValueError("stale demonstration")
        text = messages[i + 1]["content"]
        act = Action.parse(text)
        if not act or messages[i + 1]["role"] != "assistant":
            raise ValueError("invalid teacher action")
        reply = "ACTION: WAIT"
        if act.kind == "THROW":
            receiver = original.letter_to_id[act.letter]
            reply = "ACTION: THROW " + alt["letters"][receiver]
        new.extend([{"role": "user", "content": y}, {"role": "assistant", "content": reply}])
        x, r, done, a = original.step(text)
        y, s, ended, b = shifted.step(reply)
        if (r, done, a.get("receiver"), a["t"]) != (
            s,
            ended,
            b.get("receiver"),
            b["t"],
        ):
            raise ValueError("relabeling changed physical result")
    if not original.done or original.info["outcome"] != "throw" or abs(original.reward - row["reward"]) > 1e-9:
        raise ValueError("invalid demonstration result")
    return [{"messages": messages}, {"messages": new}]


def evaluation(seed, count=12):
    for i in range(count):
        split = "test" if i % 2 == 0 else "fresh"
        worlds = family(f"pocket-halo-{seed}", split, i, adaptive=True)
        # Each family gets both rotations at the same protection and technique.
        branch = (i // 2) % 2 + 4 * ((i // 4) % 2)
        for j in (branch, branch + 2):
            yield worlds[j], rotate(worlds[j], i)


def training():
    seen = set()
    for i in range(300):
        plays = family(TRAIN_SEED, "train", i)
        for play, path in zip(plays, plan_family(plays), strict=True):
            row = demonstration(play, path, seen)
            if row is not None:
                yield from pair(play, row)


def write(path, rows):
    with path.open("x") as f:
        for r in rows:
            f.write(json.dumps(r, separators=(",", ":"), allow_nan=False) + "\n")
    logging.info("%s %s", path, hashlib.sha256(path.read_bytes()).hexdigest())


def main():
    logging.basicConfig(level=logging.INFO)
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("output", type=Path)
    args = ap.parse_args()
    args.output.mkdir(exist_ok=True, parents=True)
    write(args.output / "train.jsonl", training())
    write(
        args.output / "eval.jsonl",
        ({"seed": seed, "play": p, "rotated": q} for seed in EVAL_SEEDS for p, q in evaluation(seed)),
    )

    write(
        args.output / "replication.jsonl",
        ({"seed": seed, "play": p, "rotated": q} for seed in (78233, 96739, 116531) for p, q in evaluation(seed, 40)),
    )


if __name__ == "__main__":
    main()
