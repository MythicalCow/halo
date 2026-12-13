"""Generate terminal receiver decisions without consulting any test outcome."""

import random

from data import rotate
from pressure import compact
from sim.env import FootballEnv
from sim.scenarios import family

DEV = (1009003, 1009837, 1011149)
HOLD = (1900813, 1902079, 1903519)


def examples():
    rng = random.Random(7193)
    for i in range(384):
        w = family("pocket-receiver-1", "train", i, adaptive=True)
        p = compact(w[rng.randrange(8)])
        if i % 2:
            p = rotate(p, i)
        e = FootballEnv(p)
        chat = [{"role": "user", "content": e.reset()}]
        while e.view()["t"] < 3 and e.view()["pressure"] < 0.4:
            obs, _, done, _ = e.step("WAIT")
            if done:
                break
            chat.extend([{"role": "assistant", "content": "ACTION: WAIT"}, {"role": "user", "content": obs}])
        if not e.done:
            yield p, chat
