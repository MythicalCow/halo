"""Scenario generation: formations, routes, shells, coverage assignments.

A scenario `params` dict is fully JSON-serializable and sufficient to
recompute every tick deterministically (see dynamics.Sim).
"""

from __future__ import annotations

import math
import random

from . import config

# ---------------------------------------------------------------- players

# id, display role, speed key, side numbering, start offset (dx, dy) per formation
ELIGIBLES = {
    "2x2": [
        {"id": "X", "role": "WR", "speed_key": "WR", "token": "L1", "dx": -18.0, "dy": 0.0},
        {"id": "Y", "role": "TE", "speed_key": "TE", "token": "L2", "dx": -8.0, "dy": 0.0},
        {"id": "Z", "role": "WR", "speed_key": "WR", "token": "R1", "dx": 18.0, "dy": 0.0},
        {"id": "H", "role": "WR", "speed_key": "WR_SLOT", "token": "R2", "dx": 10.0, "dy": -0.2},
        {"id": "RB", "role": "RB", "speed_key": "RB", "token": "RB", "dx": 1.5, "dy": -5.2},
    ],
    "3x1": [
        {"id": "X", "role": "WR", "speed_key": "WR", "token": "L1", "dx": -18.0, "dy": 0.0},
        {"id": "Z", "role": "WR", "speed_key": "WR", "token": "R1", "dx": 18.0, "dy": 0.0},
        {"id": "H", "role": "WR", "speed_key": "WR_SLOT", "token": "R2", "dx": 11.5, "dy": -0.2},
        {"id": "Y", "role": "TE", "speed_key": "TE", "token": "R3", "dx": 4.0, "dy": 0.0},
        {"id": "RB", "role": "RB", "speed_key": "RB", "token": "RB", "dx": -6.0, "dy": -5.2},
    ],
}

DEFENDERS = [
    {"id": "LE", "role": "DL", "speed_key": "DL"},
    {"id": "LT", "role": "DL", "speed_key": "DL"},
    {"id": "RT", "role": "DL", "speed_key": "DL"},
    {"id": "RE", "role": "DL", "speed_key": "DL"},
    {"id": "MIKE", "role": "LB", "speed_key": "LB"},
    {"id": "WILL", "role": "LB", "speed_key": "LB"},
    {"id": "LCB", "role": "CB", "speed_key": "CB"},
    {"id": "RCB", "role": "CB", "speed_key": "CB"},
    {"id": "NB", "role": "NB", "speed_key": "NB"},
    {"id": "FS", "role": "FS", "speed_key": "FS"},
    {"id": "SS", "role": "SS", "speed_key": "SS"},
]
DL_IDS = ["LE", "LT", "RT", "RE"]
OL_IDS = ["LT_O", "LG_O", "C_O", "RG_O", "RT_O"]

# ---------------------------------------------------------------- routes
# waypoints: (lat, depth); lat>0 toward center, lat<0 toward own sideline.
# Breaking routes stem straight upfield, then cut. Dig/out/corner/post break
# from 12 yards (inside the 8-15 window). Curl pushes past 10 and works back.
# Hitch settles in the 4-8 window. Go has no lateral aim point.
ROUTES = {
    "Flat": {"waypoints": [(-4.0, 2.0)], "settle": True},
    "Swing": {"waypoints": [(-3.5, -1.0), (-7.5, 2.0)], "settle": False},
    "Hitch": {"waypoints": [(0.0, 6.0)], "settle": True},
    "Slant": {"waypoints": [(0.0, 4.5), (8.0, 12.5), (11.0, 18.0)], "settle": False},
    "Curl": {"waypoints": [(0.0, 12.5), (0.0, 10.0)], "settle": True},
    "Out": {"waypoints": [(0.0, 12.0), (-9.0, 12.0)], "settle": True},
    "Dig": {"waypoints": [(0.0, 12.0), (14.0, 12.0), (20.0, 12.0)], "settle": False},
    # The first break is sharp (about 70°), so a few yards of lateral show up
    # before the route has climbed out of the 8–15 window, even when the
    # sideline shortens the aim point. The last point carries it deeper.
    "Corner": {"waypoints": [(0.0, 10.0), (-6.5, 14.0), (-8.0, 22.0)], "settle": False},
    "Post": {"waypoints": [(0.0, 10.0), (10.0, 17.0), (12.0, 26.0)], "settle": False},
    "Go": {"waypoints": [(0.0, 42.0)], "settle": False},
    "Seam": {"waypoints": [(0.0, 28.0)], "settle": False},
    "Sail": {"waypoints": [(0.0, 10.0), (-6.0, 12.0), (-8.0, 19.0)], "settle": False},
    "Drag": {"waypoints": [], "settle": True, "special": "drag"},
    "Sit": {"waypoints": [(5.0, 6.0)], "settle": True},
}

# concept -> token -> route name. Token OTHER_INSIDE resolves to L2 if
# present in the formation, else R3.
CONCEPTS = {
    "Smash": {"L1": "Go", "OTHER_INSIDE": "Flat", "R1": "Corner", "R2": "Hitch", "RB": "Swing"},
    "Flood": {"L1": "Dig", "OTHER_INSIDE": "Flat", "R1": "Go", "R2": "Sail", "RB": "Swing"},
    "Curl-Flat": {"L1": "Curl", "OTHER_INSIDE": "Flat", "R1": "Go", "R2": "Out", "RB": "Swing"},
    "Slant-Flat": {"L1": "Slant", "OTHER_INSIDE": "Flat", "R1": "Go", "R2": "Hitch", "RB": "Swing"},
    "Four Verts": {"L1": "Go", "OTHER_INSIDE": "Seam", "R1": "Go", "R2": "Seam", "R3": "Post", "RB": "Swing"},
    "Mesh-lite": {"L1": "Drag", "OTHER_INSIDE": "Sit", "R1": "Go", "R2": "Drag", "R3": "Sit", "RB": "Swing"},
}


def clamp(v, lo, hi):
    return max(lo, min(hi, v))


def _weighted(rng: random.Random, weights: dict) -> str:
    items = list(weights.items())
    total = sum(w for _, w in items)
    r = rng.random() * total
    acc = 0.0
    for k, w in items:
        acc += w
        if r <= acc:
            return k
    return items[-1][0]


# ---------------------------------------------------------------- assignments


def _rect(landmark, zone_type):
    x, y = landmark
    if zone_type == "deep":
        return [clamp(x - 9, 0.5, 52.8), clamp(x + 9, 0.5, 52.8), 9.0, 45.0]
    if zone_type == "quarter":
        return [clamp(x - 6.5, 0.5, 52.8), clamp(x + 6.5, 0.5, 52.8), 8.5, 45.0]
    if zone_type == "flat":
        return [clamp(x - 9, 0.5, 52.8), clamp(x + 9, 0.5, 52.8), -2.0, 6.5]
    if zone_type == "curl":
        return [clamp(x - 6, 0.5, 52.8), clamp(x + 6, 0.5, 52.8), 6.5, 13.0]
    # hook
    return [clamp(x - 5, 0.5, 52.8), clamp(x + 5, 0.5, 52.8), 6.0, 12.0]


def _zone(bx, landmark, zone_type, key, carry=False):
    job = {
        "type": "ZONE",
        "landmark": [round(float(landmark[0]), 2), round(float(landmark[1]), 2)],
        "zone_type": zone_type,
        "key": key,
        "rect": [round(float(v), 2) for v in _rect(landmark, zone_type)],
    }
    if carry:
        job["carry_key"] = True
    return job


def _formation_eligibles(numbering):
    keys = set(numbering)
    for elig in ELIGIBLES.values():
        if {e["token"] for e in elig} == keys:
            return elig
    return None


def _align_dx(numbering, token):
    elig = _formation_eligibles(numbering)
    if not elig:
        return -1.0 if token in ("L1", "L2") else 1.0
    for e in elig:
        if e["token"] == token:
            return e["dx"]
    return 1.0


def _lev(numbering, token, inside, mag=1.65):
    """Horizontal shade from the player's actual alignment side.

    Outside is toward that player's sideline. Inside is toward the ball.
    The back's side comes from his alignment, not from a fixed token.
    """
    outside = -1.0 if _align_dx(numbering, token) < 0 else 1.0
    sign = -outside if inside else outside
    return [round(sign * mag, 2), 0.0]


def _man(receiver, leverage, lag_key):
    return {
        "type": "MAN",
        "receiver": receiver,
        "leverage": [float(leverage[0]), float(leverage[1])],
        "lag": config.MAN_LAG[lag_key],
    }


def build_assignments(coverage, numbering, bx, pressure):
    """numbering: token -> receiver id (tokens L1,L2,R1,R2,R3,RB; missing=None)."""

    def tok(t):
        return numbering.get(t)

    jobs = {}
    # DL always rush
    dl_spots = {"LE": -3.2, "LT": -1.0, "RT": 1.0, "RE": 3.2}
    for d in DL_IDS:
        jobs[d] = {"type": "RUSH", "blocker": [round(bx + dl_spots[d], 2), 0.0]}

    if coverage == "C0":
        # Cover 0: press-man with inside leverage. The back is played in front.
        inside_tok = "L2" if tok("L2") else "R3"
        jobs["LCB"] = _man(tok("L1"), _lev(numbering, "L1", inside=True, mag=1.65), "C0")
        jobs["RCB"] = _man(tok("R1"), _lev(numbering, "R1", inside=True, mag=1.65), "C0")
        jobs["NB"] = _man(tok("R2"), _lev(numbering, "R2", inside=True, mag=1.55), "C0")
        jobs["FS"] = _man(tok(inside_tok), _lev(numbering, inside_tok, inside=True, mag=1.55), "NB")
        jobs["MIKE"] = _man(tok("RB"), _lev(numbering, "RB", inside=True, mag=1.25), "LB")
        jobs["WILL"] = {"type": "RUSH", "blocker": [round(bx + 2.0, 2), 0.0]}
        jobs["SS"] = {"type": "RUSH", "blocker": [round(bx + 4.0, 2), 0.0]}
    elif coverage == "C1":
        # Cover 1: outside leverage on the corners, inside on the second defender.
        second_tok = "L2" if tok("L2") else "R3"
        jobs["LCB"] = _man(tok("L1"), _lev(numbering, "L1", inside=False, mag=1.65), "CB")
        jobs["RCB"] = _man(tok("R1"), _lev(numbering, "R1", inside=False, mag=1.65), "CB")
        jobs["NB"] = _man(tok("R2"), _lev(numbering, "R2", inside=False, mag=1.55), "NB")
        jobs["SS"] = _man(tok(second_tok), _lev(numbering, second_tok, inside=True, mag=1.55), "SS")
        jobs["MIKE"] = _man(tok("RB"), _lev(numbering, "RB", inside=True, mag=1.25), "LB")
        jobs["WILL"] = _zone(bx, (bx, 9.0), "hook", tok("RB"))
        jobs["FS"] = _zone(bx, (bx, 13.5), "deep", tok("L2") or tok("R2"))
    elif coverage == "C2":
        jobs["LCB"] = _zone(bx, (3.5, 3.5), "flat", tok("L1"))
        jobs["RCB"] = _zone(bx, (49.8, 3.5), "flat", tok("R1"))
        jobs["FS"] = _zone(bx, (bx - 13, 15.0), "deep", tok("L1"))
        jobs["SS"] = _zone(bx, (bx + 13, 15.0), "deep", tok("R1"))
        jobs["NB"] = _zone(bx, (bx + 12, 10.0), "curl", tok("R2"))
        jobs["WILL"] = _zone(bx, (bx - 12, 10.0), "curl", tok("L2") or tok("L1"))
        jobs["MIKE"] = _zone(bx, (bx, 9.0), "hook", tok("RB"))
    elif coverage == "C3":
        jobs["LCB"] = _zone(bx, (bx - 17.5, 15.0), "deep", tok("L1"))
        jobs["RCB"] = _zone(bx, (bx + 17.5, 15.0), "deep", tok("R1"))
        jobs["FS"] = _zone(bx, (bx, 15.0), "deep", tok("R2") or tok("L2"))
        jobs["SS"] = _zone(bx, (bx + 10, 8.0), "curl", tok("R2"))
        jobs["NB"] = _zone(bx, (49.0, 6.0), "curl", tok("R2"))
        jobs["MIKE"] = _zone(bx, (bx, 9.0), "hook", tok("RB"))
        jobs["WILL"] = _zone(bx, (4.3, 6.0), "curl", tok("L2") or tok("L1"))
    elif coverage == "C4":
        jobs["LCB"] = _zone(bx, (bx - 18, 12.5), "quarter", tok("L1"))
        jobs["RCB"] = _zone(bx, (bx + 18, 12.5), "quarter", tok("R1"))
        jobs["FS"] = _zone(bx, (bx - 6, 12.5), "quarter", tok("L2") or tok("RB"), carry=True)
        jobs["SS"] = _zone(bx, (bx + 6, 12.5), "quarter", tok("R2"), carry=True)
        jobs["NB"] = _zone(bx, (bx + 12, 10.0), "curl", tok("R2"))
        jobs["MIKE"] = _zone(bx, (bx, 9.0), "hook", tok("RB"))
        jobs["WILL"] = _zone(bx, (bx - 12, 10.0), "curl", tok("L2") or tok("L1"))
    else:
        raise ValueError(coverage)

    # pressure-package overrides
    if pressure == "P5" and coverage in ("C1", "C3"):
        jobs["WILL"] = {"type": "RUSH", "blocker": [round(bx + 2.0, 2), 0.0]}
    return jobs


def align_man_leverage(dstarts, assignments, recv_starts):
    """Put each man defender on his job's leverage side at the snap.

    Wide receivers are pressed (a short cushion). An 8-yard off alignment
    cannot stay with a receiver of the same speed, and a crossing route
    would then be closer than the assigned man. Backs stay at box depth
    because a linebacker cannot align in the backfield. Nobody starts
    behind the line of scrimmage.
    """
    out = dict(dstarts)
    for did, job in assignments.items():
        if job["type"] != "MAN":
            continue
        rx, ry = recv_starts[job["receiver"]]
        _sx, sy = out[did]
        lx, ly = job["leverage"]
        x = rx + lx
        if sy >= 10.0:
            # He is a deep safety in this shell. Stay high so the pre-snap
            # picture keeps the shell's deep count, and line up over his man
            # so the leverage side is already his at the snap.
            y = sy
        elif ry < -1.0:
            y = max(sy, 1.5)
        else:
            y = max(0.40, ry + 0.55 + ly)
        out[did] = (clamp(x, 0.8, 52.5), max(y, -0.05))
    return out


def rusher_count(pressure):
    return {"P4": 4, "P5": 5, "P6": 6}[pressure]


# ---------------------------------------------------------------- shells

CB_SHELL_PROBS = {
    "S2": [("press", 0.15), ("off5", 0.60), ("off8", 0.25)],
    "SQ": [("press", 0.15), ("off5", 0.45), ("off8", 0.40)],
    "S1MID": [("press", 0.50), ("off5", 0.35), ("off8", 0.15)],
    "S1SWAP": [("press", 0.50), ("off5", 0.35), ("off8", 0.15)],
    "S0": [("press", 0.70), ("off5", 0.30), ("off8", 0.0)],
}


def _cb_start(rng, recv_pos, bx, shell, side):
    table = CB_SHELL_PROBS[shell]
    kind = _weighted(rng, dict(table))
    rx, ry = recv_pos
    toward_sideline = -1.0 if rx < bx else 1.0
    # Cushion is DOWNFIELD (+y, defense side): press ~0.5 yd off the LOS,
    # off coverage 5/8 yd past the LOS — never in the offensive backfield.
    if kind == "press":
        return (rx + toward_sideline * 0.7, ry + 0.5), kind
    cushion = 5.0 if kind == "off5" else 8.0
    lev = -toward_sideline * (0.5 if kind == "off5" else 1.0)
    return (rx + lev, ry + cushion), kind


def shell_starts(shell, elig_starts, numbering, bx, rng):
    """Return {defender_id: (x, y)} starting positions for the shell."""
    pos = {}
    for d, dx in zip(DL_IDS, [-3.2, -1.0, 1.0, 3.2], strict=False):
        pos[d] = (bx + dx + rng.uniform(-0.3, 0.3), 0.3 + rng.uniform(-0.1, 0.1))
    # Linebackers: 1.5 is walked-up, otherwise a 1.9-2.3 box fit.
    # Shallow enough that a man linebacker is closer to the back than to
    # a split receiver at the snap.
    for lb, dx in (("MIKE", -2.2), ("WILL", 2.2)):
        depth = rng.choices([2.3, 1.9, 1.5], weights=[0.45, 0.35, 0.20])[0]
        pos[lb] = (bx + dx + rng.uniform(-0.5, 0.5), depth)
    # corners over their outside receivers
    for cb, token in (("LCB", "L1"), ("RCB", "R1")):
        rec = numbering.get(token)
        p, _kind = _cb_start(rng, elig_starts[rec], bx, shell, token)
        pos[cb] = p
    # nickel over strong-side slot (R2)
    slot = elig_starts[numbering["R2"]]
    kind = rng.choices(["press", "off5"], weights=[0.5, 0.5])[0]
    if kind == "press":
        pos["NB"] = (slot[0] - 0.5, slot[1] + 0.5)
    else:
        pos["NB"] = (slot[0] + 0.5, slot[1] + 5.0)

    # safeties by shell template
    def deep(x, y_lo=11.0, y_hi=16.0):
        return (clamp(x + rng.uniform(-1.5, 1.5), 1.5, 51.8), clamp(rng.uniform(y_lo, y_hi), 1.0, 40.0))

    if shell == "S2":
        pos["FS"] = deep(bx - 13)
        pos["SS"] = deep(bx + 13)
    elif shell == "SQ":
        pos["FS"] = (bx - 6 + rng.uniform(-1, 1), clamp(12 + rng.uniform(-1, 1), 11, 16))
        pos["SS"] = (bx + 7 + rng.uniform(-1, 1), clamp(10.5 + rng.uniform(-1, 1), 10, 16))
    elif shell == "S1MID":
        pos["FS"] = deep(bx)
        pos["SS"] = (slot[0] - 1.0, 4.0 + rng.uniform(-1.0, 1.0))
    elif shell == "S1SWAP":
        pos["SS"] = deep(bx)
        pos["FS"] = (slot[0] - 1.0, 5.0 + rng.uniform(-1.0, 1.0))
    elif shell == "S0":
        inside = elig_starts[numbering.get("L2") or numbering["R2"]]
        pos["FS"] = (inside[0], 6.0 + rng.uniform(-1.0, 1.0))
        pos["SS"] = (slot[0] - 1.0, 1.0)
    else:
        raise ValueError(shell)
    return pos


# ---------------------------------------------------------------- routes


def route_waypoints(route_name, start, bx, yardline100):
    sx, sy = start
    inward = 1.0 if sx < bx else -1.0
    spec = ROUTES[route_name]
    if spec.get("special") == "drag":
        # Stem to the mesh depth, then cross. The two drags sit at different
        # depths, and both stay above the swing (which tops out at y=2), so a
        # man defender can keep his own man through the rub.
        depth = 5.2 if sx < bx else 8.6
        far = clamp(config.FIELD_X_MAX - sx, 1.5, 51.8)
        pts = [(round(sx, 2), depth), (round(far, 2), depth)]
    else:
        pts = []
        for lat, depth in spec["waypoints"]:
            x = clamp(sx + lat * inward, 1.5, 51.8)
            # depth is absolute yards past the LOS (not relative to start):
            # the RB starts at y=-5.2, a swing must still reach y=-1 then y=+2.
            y = clamp(float(depth), -8.0, float(yardline100))
            pts.append((round(x, 2), round(y, 2)))
    return {"name": route_name, "waypoints": [[round(x, 2), round(y, 2)] for x, y in pts], "settle": spec["settle"]}


def concept_routes(concept, numbering):
    """token -> route name, resolving OTHER_INSIDE."""
    out = {}
    other = "L2" if numbering.get("L2") else "R3"
    for token, route in CONCEPTS[concept].items():
        t = other if token == "OTHER_INSIDE" else token
        rec = numbering.get(t)
        if rec:
            out[rec] = route
    return out


# ---------------------------------------------------------------- scenario


def _speed(rng, speed_key):
    base = config.PLAYER_SPEED[speed_key]
    sd = config.SPEED_JITTER_SD[speed_key]
    return round(clamp(rng.gauss(base, sd), base - 0.45, base + 0.35), 2)


def sample_scenario(seed, split="train", mode="natural", idx=0):
    """mode: 'natural' (test/fresh priors) or 'uniform_cells' (training)."""
    rng = random.Random(str(seed))

    if mode == "uniform_cells":
        coverage = rng.choice(config.COVERAGES)
        shell = rng.choice(list(config.SHELL_CONDITIONAL[coverage].keys()))
    else:
        coverage = _weighted(rng, config.COVERAGE_PRIORS)
        shell = _weighted(rng, config.SHELL_CONDITIONAL[coverage])

    formation = rng.choice(config.FORMATIONS)
    concept = rng.choice(list(CONCEPTS.keys()))
    ball_x = rng.choices([23.6, 29.7, 26.65], weights=[0.4, 0.4, 0.2])[0]
    down = rng.choices([1, 2, 3], weights=[0.38, 0.32, 0.30])[0]
    togo = rng.randint(3, 12)
    yardline100 = rng.randint(25, 75)
    qtr = rng.randint(1, 3)

    if coverage == "C0":
        pressure = "P6"
    elif coverage in ("C1", "C3") and rng.random() < 0.20:
        pressure = "P5"
    else:
        pressure = "P4"
    median = config.SACK_MEDIAN[rusher_count(pressure)]
    sack_deadline = clamp(
        math.exp(rng.gauss(math.log(median), config.SACK_SIGMA)), config.SACK_DEADLINE_MIN, config.SACK_DEADLINE_MAX
    )

    eligibles = ELIGIBLES[formation]
    numbering = {e["token"]: e["id"] for e in eligibles}
    starts = {}
    for e in eligibles:
        starts[e["id"]] = (round(clamp(ball_x + e["dx"], 1.5, 51.8), 2), round(ball_x * 0 + e["dy"], 2))
    route_names = concept_routes(concept, numbering)
    routes = {}
    for e in eligibles:
        routes[e["id"]] = route_waypoints(route_names[e["id"]], starts[e["id"]], ball_x, yardline100)

    # letters shuffled per episode
    letters = ["A", "B", "C", "D", "E"]
    ids = [e["id"] for e in eligibles]
    rng.shuffle(ids)
    letter_by_id = {rid: letters[i] for i, rid in enumerate(ids)}

    dstarts = shell_starts(shell, starts, numbering, ball_x, rng)
    assignments = build_assignments(coverage, numbering, ball_x, pressure)
    dstarts = align_man_leverage(dstarts, assignments, starts)

    players = []
    players.append(
        {
            "id": "QB",
            "team": "O",
            "role": "QB",
            "speed_key": "RB",
            "x": round(ball_x, 2),
            "y": -5.0,
            "speed": _speed(rng, "RB"),
        }
    )
    for i, oid in enumerate(OL_IDS):
        players.append(
            {
                "id": oid,
                "team": "O",
                "role": "OL",
                "speed_key": "DL",
                "x": round(ball_x - 2.0 + i * 1.0, 2),
                "y": 0.0,
                "speed": 5.5,
            }
        )
    for e in eligibles:
        x, y = starts[e["id"]]
        players.append(
            {
                "id": e["id"],
                "team": "O",
                "role": e["role"],
                "speed_key": e["speed_key"],
                "token": e["token"],
                "x": x,
                "y": y,
                "speed": _speed(rng, e["speed_key"]),
                "route": routes[e["id"]],
                "letter": letter_by_id[e["id"]],
            }
        )
    for d in DEFENDERS:
        x, y = dstarts[d["id"]]
        players.append(
            {
                "id": d["id"],
                "team": "D",
                "role": d["role"],
                "speed_key": d["speed_key"],
                "x": round(clamp(x, 0.5, 52.8), 2),
                "y": round(y, 2),
                "speed": _speed(rng, d["speed_key"]),
            }
        )
    # A man defender has to be able to hold the shade. His stored top speed
    # is at least a shade above his assignment so equal-effort tracking does
    # not open a gap another receiver can step into.
    by_id = {pl["id"]: pl for pl in players}
    for did, job in assignments.items():
        if job["type"] != "MAN" or not job.get("receiver"):
            continue
        rec = by_id.get(job["receiver"])
        dpl = by_id.get(did)
        if rec and dpl:
            dpl["speed"] = round(max(dpl["speed"], rec["speed"] + 0.15), 2)
    # Deep zones have to be able to stay over the top of a vertical. A safety
    # who is a step slower than the receiver trails, and the go then wins the
    # flight race on every coverage.
    fastest = max((pl["speed"] for pl in players if pl.get("route")), default=0.0)
    for did, job in assignments.items():
        if job.get("zone_type") not in ("deep", "quarter"):
            continue
        dpl = by_id.get(did)
        if dpl:
            dpl["speed"] = round(max(dpl["speed"], fastest + 0.10), 2)

    shown_safeties = config.SHELL_DEEP_COUNT[shell]
    # Shown rushers: DL plus front/box defenders (LBs, safeties) walked up
    # to the line in the shell. Press corners/NB at the line over a receiver
    # are coverage alignment, not rush threats, and are excluded.
    shown_rushers = sum(
        1
        for d in DEFENDERS
        if d["id"] in DL_IDS or (d["id"] in ("MIKE", "WILL", "FS", "SS") and dstarts[d["id"]][1] <= 1.5)
    )

    return {
        "episode_id": f"{split}_{idx:06d}",
        "seed_root": str(seed),
        "split": split,
        "situation": {"down": down, "togo": togo, "yardline100": yardline100, "qtr": qtr},
        "ball_x": ball_x,
        "formation": formation,
        "concept": concept,
        "true_coverage": coverage,
        "shell_id": shell,
        "pressure": pressure,
        "sack_deadline": round(float(sack_deadline), 3),
        "shown_safeties": shown_safeties,
        "shown_rushers": shown_rushers,
        "numbering": numbering,
        "letters": letter_by_id,  # receiver id -> letter
        "players": players,  # initial states (t=0)
        "assignments": assignments,  # defender id -> job
    }
