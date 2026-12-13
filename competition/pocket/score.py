"""Run text-only agents through independent interactive plays."""

from statistics import mean

from sim.env import FootballEnv


def play_batch(plays, respond):
    envs = [FootballEnv(p) for p in plays]
    messages = [[{"role": "user", "content": e.reset()}] for e in envs]
    actions = [[] for _ in plays]
    for _ in range(7):
        active = [i for i, e in enumerate(envs) if not e.done]
        if not active:
            break
        replies = respond([messages[i] for i in active])
        for i, text in zip(active, replies, strict=True):
            actions[i].append(text)
            obs, _, done, _ = envs[i].step(text)
            if not done:
                messages[i].extend([{"role": "assistant", "content": text}, {"role": "user", "content": obs}])
    if not all(e.done for e in envs):
        raise RuntimeError("unfinished play")
    return [
        {
            "actions": a,
            "utility": e.info["utility"],
            "outcome": e.info["outcome"],
            "receiver": e.info.get("receiver"),
            "waits": e.waits,
        }
        for a, e in zip(actions, envs, strict=True)
    ]


def metrics(rows):
    pairs = list(zip(rows[::2], rows[1::2], strict=True))
    throws = [(x, y) for x, y in pairs if x["receiver"] and y["receiver"]]
    return {
        "plays": len(rows),
        "ep": mean(x["utility"] for x in rows),
        "valid": mean(x["outcome"] != "invalid" for x in rows),
        "sack": mean(x["outcome"] == "sack" for x in rows),
        "waits": mean(x["waits"] for x in rows),
        "both_threw": len(throws),
        "same_receiver": sum(x["receiver"] == y["receiver"] for x, y in throws),
        "consistent_pair_rate": sum(x["receiver"] == y["receiver"] and x["waits"] == y["waits"] for x, y in throws)
        / len(pairs),
    }
