"""Observed decision prefixes for a pressure curriculum and fresh unassisted tests."""

import random

from data import evaluation
from pressure import compact
from sim.env import FootballEnv
from sim.scenarios import family

BLIND = (634217, 735029, 846137)
SOURCE = "pocket-read-rush-4"


def fresh(seed):
    return [compact(p) for pair in evaluation(seed, 32) for p in pair]


def prefixes():
    rng = random.Random(9127)
    pools = [[], []]
    for index in range(480):
        worlds = family(SOURCE, "train", index, adaptive=True)
        for branch in (1 + 2 * (index % 2) + 4 * ((index // 2) % 2), 2 * (index % 2) + 4 * ((index // 2) % 2)):
            play = compact(worlds[branch])
            env = FootballEnv(play)
            chat = [{"role": "user", "content": env.reset()}]
            while not env.done:
                v = env.view()
                hot = v["pressure"] >= 0.4
                if hot or v["t"] >= 2.5:
                    pools[int(hot)].append((play, chat))
                    break
                obs, _, _, _ = env.step("WAIT")
                chat = chat + [{"role": "assistant", "content": "ACTION: WAIT"}, {"role": "user", "content": obs}]
    for pool in pools:
        rng.shuffle(pool)
    if min(map(len, pools)) < 120:
        raise ValueError([len(x) for x in pools])
    return [item for pair in zip(pools[0][:120], pools[1][:120], strict=True) for item in pair]


def replay(play, chat):
    env = FootballEnv(play)
    obs = env.reset()
    for i in range(0, len(chat), 2):
        if chat[i]["content"] != obs:
            raise ValueError("stale observation")
        if i + 1 < len(chat):
            obs, _, _, _ = env.step("WAIT")
    return env
