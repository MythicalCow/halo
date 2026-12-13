"""Independent v2 play families. Each family has two rotations x two protection outcomes."""

from __future__ import annotations

import hashlib
import json
import random
from itertools import accumulate
from pathlib import Path

from . import config
from .generator import (
    ELIGIBLES,
    build_assignments,
    clamp,
    concept_routes,
    route_waypoints,
    sample_scenario,
    shell_starts,
)

MODE = "pocket_v2"
VERSION = 2
# The shell is part of the common pre-snap information. No branch is chosen
# based on a target, throw result or advantage threshold.
ROTATIONS = {
    "S0": ("C0", "C3"),
    "S1MID": ("C1", "C3"),
    "S2": ("C2", "C4"),
    "SQ": ("C4", "C1"),
    "S1SWAP": ("C3", "C2"),
}
SITUATIONS = json.loads(Path(__file__).with_name("situations.json").read_text())["counts"]
CUMULATIVE = list(accumulate(x[-1] for x in SITUATIONS))
RANGES = [(1, 2), (3, 5), (6, 9), (10, 10), (11, 15), (16, 25)]


def situation(rng):
    down, bucket, zone, qtr, _ = rng.choices(SITUATIONS, cum_weights=CUMULATIVE)[0]
    line = rng.randint(max(1, zone * 20 + 1), min(99, zone * 20 + 20))
    togo = min(line, rng.randint(*RANGES[bucket]))
    return {"down": down, "togo": togo, "yardline100": line, "qtr": qtr}


def fingerprint(p):
    """Ignore seeds, label permutations and the four latent branches."""
    rows = sorted((x["id"], x["role"], round(x["x"], 1), round(x["y"], 1), x.get("route")) for x in p["players"])
    canonical = [p["formation"], p["concept"], p["situation"], rows]
    return hashlib.sha256(json.dumps(canonical, sort_keys=True).encode()).hexdigest()


def _shells(concept, split):
    # Reserve every shell containing the held-out coverage for this concept.
    reserved = {
        "Smash": "C2",
        "Flood": "C4",
        "Curl-Flat": "C3",
        "Four Verts": "C1",
        "Slant-Flat": "C0",
        "Mesh-lite": "C2",
    }[concept]
    return [s for s, rotations in ROTATIONS.items() if (reserved in rotations) == (split == "fresh")]


def _align_front(roster, bx):
    """Body centers in yards. The ball is at y=0, offense faces positive y."""
    for i, pid in enumerate(("LT_O", "LG_O", "C_O", "RG_O", "RT_O")):
        roster[pid].update(x=round(bx + (i - 2) * 1.2, 2), y=-0.65)
    # The two outside ends and five linemen are on the line. Both inside
    # receivers are uncovered backs, including the TE in trips right.
    for pid in ("X", "Z"):
        roster[pid]["y"] = -0.45
    for pid in ("Y", "H"):
        roster[pid]["y"] = -1.85
    roster["QB"].update(x=bx, y=-5.0)


def _align_shell(defense, starts, form, shell, bx):
    """Retain shell variation while keeping the front out of the neutral zone."""
    for pid in ("LE", "LT", "RT", "RE"):
        x, y = defense[pid]
        defense[pid] = (x, y + 0.65)
    for pid in ("MIKE", "WILL"):
        x, y = defense[pid]
        defense[pid] = (x, y + 1.65)
    for pid in ("LCB", "RCB", "NB"):
        x, y = defense[pid]
        # shell_starts measures press/off depth relative to the receiver.
        wr = {"LCB": "X", "RCB": "Z", "NB": "H"}[pid]
        defense[pid] = (x, max(1.0, y - starts[wr][1]))
    if shell == "S0":
        # In trips the nickel already has H. The other inside match is Y.
        defense["FS"] = (starts["Y"][0], defense["FS"][1])
        defense["SS"] = (bx + (4.4 if form == "2x2" else 5.6), 2.35)
    if shell in ("S1MID", "S1SWAP"):
        down = "SS" if shell == "S1MID" else "FS"
        defense[down] = (starts["H"][0] - 2.65, defense[down][1] + 1.3)


def family(seed, split="train", index=0, *, adaptive=False):
    """Four base worlds, optionally crossed with two coverage techniques. All worlds share the same field at 0.5 s. Later entries may reveal a rotation."""
    key = f"{seed}/{split}/{index}"
    rng = random.Random("generate/" + key)
    p = sample_scenario(key, split=split, idx=index)
    form, concept, bx = p["formation"], p["concept"], p["ball_x"]
    shell = rng.choice(_shells(concept, split))
    sit = situation(rng)
    # Return base player abilities to their position distributions. Legacy man
    # and deep-zone speed floors would otherwise reveal the original coverage.
    starts = {}
    roster = {x["id"]: x for x in p["players"]}
    _align_front(roster, bx)
    for pl in roster.values():
        if pl["role"] not in ("QB", "OL"):
            pl["speed"] = round(config.PLAYER_SPEED[pl["speed_key"]] + rng.uniform(-0.35, 0.35), 2)
    routes = concept_routes(concept, p["numbering"])
    protect = rng.random() < 0.24
    routes["RB"] = rng.choice(["Swing", "Flat", "Sit", "Slant"])
    # Variants break the deterministic concept -> target mapping.
    if rng.random() < 0.65:
        routes[rng.choice(["X", "Z", "H", "Y"])] = rng.choice(
            ["Hitch", "Post", "Curl", "Slant", "Seam", "Out", "Drag", "Dig"]
        )
    for row in ELIGIBLES[form]:
        pid = row["id"]
        pl = roster[pid]
        x = round(clamp(pl["x"] + rng.uniform(-1.6, 1.6), 1.0, 52.3), 2)
        if form == "3x1" and pid == "Y":
            x = max(x, round(bx + 4.5, 2))
        if pid == "RB":
            x = round(bx + rng.choice([-1, 1]) * rng.uniform(1.8, 2.6), 2)
        pl["x"] = x
        starts[pid] = (x, pl["y"])
        if pid == "RB" and protect:
            pl.pop("route")
            pl.pop("letter")
            p["letters"].pop(pid)
            continue
        route = route_waypoints(routes[pid], starts[pid], bx, sit["yardline100"])
        stretch = rng.uniform(0.83, 1.15)
        route["waypoints"] = [
            [wx, round(min(sit["yardline100"] + 7, wy * stretch), 2)] for wx, wy in route["waypoints"]
        ]
        if pid == "RB" and routes[pid] in ("Slant", "Sit", "Flat"):
            # Clear the pass set outside the tackle before turning upfield.
            side = -1 if x < bx else 1
            route["waypoints"].insert(0, [round(bx + side * 4.9, 2), -2.8])
        pl["route"] = route
    defense = shell_starts(shell, starts, p["numbering"], bx, rng)
    _align_shell(defense, starts, form, shell, bx)
    for did, (x, y) in defense.items():
        roster[did].update(x=round(clamp(x, 0.5, 52.8), 2), y=round(min(y, sit["yardline100"] + 7), 2))
    # Remove the legacy clock entirely. Use an explicit finite prior over
    # unobserved rotations and protection wins instead.
    p = {
        k: p[k]
        for k in (
            "split",
            "formation",
            "concept",
            "ball_x",
            "players",
            "letters",
            "numbering",
        )
    }
    p.update(
        mode=MODE,
        schema_version=VERSION,
        situation=sit,
        shell_id=shell,
        family_id=hashlib.sha256(key.encode()).hexdigest()[:20],
        protect=protect,
        rotation_at={"S0": 0.5, "S2": 1.0, "S1MID": 0.5, "SQ": 1.0, "S1SWAP": 1.5}[shell],
        protection=rng.choice(["slide left", "slide right", "balanced"]),
    )
    # Enter a subset of the drills partway through the drop. Selection
    # depends only on the play seed, never the realized value of an action.
    p["entry_time"] = rng.choice([0.5, 0.5, 1.0, 1.5])
    p["fingerprint"] = fingerprint(p)
    if adaptive:
        p.update(adaptive=True, entry_time=0.5)
    return alternatives(p, index)


def alternatives(p, index=None):
    """Construct the complete world prior using only shared play design.

    Deployments never require alternative worlds for stepping. The teacher
    integrates over these possibilities, conditioned on the visible history.
    """
    if p.get("adaptive"):
        if index is None:
            index = int(p["episode_id"].rsplit("_", 1)[-1]) // 8
        base = dict(p)
        base.pop("adaptive")
        base.pop("match_coverage", None)
        worlds = alternatives(base, index)
        return [
            dict(
                w,
                adaptive=True,
                match_coverage=bool(j),
                branch=4 * j + i,
                episode_id=f"{p['split']}_{8 * index + 4 * j + i:06d}",
            )
            for j in range(2)
            for i, w in enumerate(worlds)
        ]
    if index is None:
        index = int(p["episode_id"].rsplit("_", 1)[-1]) // 4
    worlds = []
    for cov in ROTATIONS[p["shell_id"]]:
        rush = "P6" if cov == "C0" else ("P5" if cov in ("C1", "C3") and p["shell_id"] in ("S0", "S1SWAP") else "P4")
        jobs = build_assignments(cov, p["numbering"], p["ball_x"], rush)
        if p["protect"] and jobs["MIKE"]["type"] == "MAN":
            jobs["MIKE"] = build_assignments("C3", p["numbering"], p["ball_x"], "P4")["MIKE"]
        for quick in (False, True):
            branch = len(worlds)
            # Teams can identify which edge the protection leaves vulnerable.
            # Which matchup breaks and when is latent until movement reveals it.
            left = p["protection"] == "slide right" or (p["protection"] == "balanced" and p["ball_x"] < 26.65)
            win = ("LE" if left else "RE") if quick else ("RT" if left else "LT")
            # A five-man slide can lose the inside gap immediately after
            # the first look. No rush timer ends a play. Losing the matchup
            # simply lets the defender pursue from the next simulation tick.
            inside = quick and not p["protect"] and p["protection"] != "balanced"
            if inside:
                win = "LT" if left else "RT"
            blocks = {}
            for did, blocker in zip(
                ("LE", "LT", "RT", "RE", "WILL", "SS"),
                ("LT_O", "LG_O", "RG_O", "RT_O", "C_O", "RB"),
                strict=False,
            ):
                if jobs[did]["type"] != "RUSH":
                    continue
                if blocker == "RB" and not p["protect"]:
                    continue
                # Seeded player abilities set small matchup differences.
                player = next(x for x in p["players"] if x["id"] == did)
                boost = (player["speed"] - config.PLAYER_SPEED[player["speed_key"]]) * 0.65
                release = (0.95 if quick else 2.15) if did == win else 2.8
                if p["protect"] and did == win:
                    release += 0.45
                blocks[did] = {
                    "id": blocker,
                    "until": (0.5 if inside and did == win else round(release - boost, 1)),
                }
            worlds.append(
                dict(
                    p,
                    episode_id=f"{p['split']}_{4 * index + branch:06d}",
                    true_coverage=cov,
                    assignments=jobs,
                    blocks=blocks,
                    branch=branch,
                )
            )
    return worlds


def sample_play(seed, split="train", idx=0):
    return family(seed, split, idx // 4)[idx % 4]
