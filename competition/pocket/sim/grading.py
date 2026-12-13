"""Pocket Read v2 throw and sack grader; deterministic, observation-only geometry."""

from __future__ import annotations

import json
import math
from functools import lru_cache
from pathlib import Path

from . import config
from .dynamics import project_receiver

_CAL = json.loads((Path(__file__).with_name("calibration.json")).read_text())
_YAC = json.loads(Path(__file__).with_name("after_catch.json").read_text())["curve"]
_EP_CORRECTIONS = _CAL.get("ep_corrections", {})
_EP_ANCHORS = [
    (99, -1.7),
    (90, -0.9),
    (75, -0.1),
    (60, 0.75),
    (50, 1.35),
    (40, 1.95),
    (32, 3),
    (25, 3.55),
    (15, 4.35),
    (10, 4.85),
    (5, 5.5),
    (1, 6.2),
]


def _clamp(value, low, high):
    return max(low, min(high, value))


def _sigmoid(value):
    return 1 / (1 + math.exp(-_clamp(value, -20, 20)))


def _base_ep(down, togo, yardline):
    yardline = _clamp(float(yardline), 1, 99)
    value = _EP_ANCHORS[-1][1]
    for (x0, y0), (x1, y1) in zip(_EP_ANCHORS, _EP_ANCHORS[1:], strict=False):
        if x1 <= yardline <= x0:
            value = y1 + (yardline - x1) / (x0 - x1) * (y0 - y1)
            break
    value += {1: 0, 2: -0.30, 3: -0.72, 4: -1.15}.get(int(down), -1.15)
    value -= 0.045 * max(0, float(togo) - 10)
    return value


def _value_grid():
    """Smooth the sparse EP residuals; enforce field, down and distance order."""
    grid = {}
    for d in range(1, 5):
        for dist in range(1, 31):
            values = [7.0]
            for yl in range(1, 100):
                # Blend neighboring bin residuals rather than rewarding a bin edge.
                a = max(0.0, min(4.0, (dist - 2.5) / 5))
                b = max(0.0, min(9.0, (yl - 5) / 10))
                adjust = 0.0
                for i in (int(a), int(a) + 1):
                    for j in (int(b), int(b) + 1):
                        adjust += (
                            (1 - abs(a - i)) * (1 - abs(b - j)) * _EP_CORRECTIONS.get(f"{d}|{5 * i}|{10 * j}", 0.0)
                        )
                v = _base_ep(d, dist, yl) + adjust
                if d > 1:
                    v = min(v, grid[d - 1, dist][yl])
                if dist > 1:
                    v = min(v, grid[d, dist - 1][yl])
                values.append(max(-7, min(values[-1], v)))
            grid[d, dist] = values
    return grid


_GRID = _value_grid()


def _ep(down, togo, yardline):
    values = _GRID[int(down), max(1, min(30, round(togo)))]
    y = max(1, min(99, yardline))
    i = int(y)
    return values[i] + (y - i) * (values[min(99, i + 1)] - values[i])


def _situation(params):
    return params.get("situation", params)


def start_ep(params):
    situation = _situation(params)
    return float(
        _ep(
            situation.get("down", 1),
            situation.get("togo", 10),
            situation.get("yardline100", 50),
        )
    )


def _next_ep(situation, gain, yardline_after):
    down = int(situation.get("down", 1))
    togo = float(situation.get("togo", 10))
    if yardline_after <= 0:
        return 6.8
    if yardline_after >= 100:
        return -2.5
    if gain >= togo:
        return _ep(1, min(10, yardline_after), yardline_after)
    if down < 4:
        return _ep(down + 1, togo - gain, yardline_after)
    return -_ep(1, 10, 100 - yardline_after)


def _incomplete(situation):
    down = int(situation.get("down", 1))
    togo = float(situation.get("togo", 10))
    yardline = float(situation.get("yardline100", 50))
    if down < 4:
        return _ep(down + 1, togo, yardline)
    return -_ep(1, 10, 100 - yardline)


def sack_ev(params, sim):
    situation = _situation(params)
    qb = sim.players.get("QB", {})
    sack_yards = max(0.0, -float(qb.get("y", -7.0)))
    yardline_after = float(situation.get("yardline100", 50)) + sack_yards
    down = int(situation.get("down", 1))
    togo = float(situation.get("togo", 10)) + sack_yards
    if yardline_after >= 100:
        return -2.5
    if down < 4:
        return float(_ep(down + 1, togo, yardline_after))
    return float(-_ep(1, 10, 100 - yardline_after))


def _depth_bin(depth):
    if depth < 0:
        return "behind"
    if depth < 10:
        return "0_10"
    if depth < 20:
        return "10_20"
    return "20_plus"


def _choose_power(distance):
    return int(_clamp(round((distance - 17) / 3.25) + 1, 1, 10))


@lru_cache(maxsize=32768)
def _catch_at(down, togo, goal, depth):
    """Conditional EP, conversion probability and realized YAC at a yard marker."""
    if depth >= goal:
        return 6.8, 1.0, 0.0
    hist = _YAC[str(max(-8, min(40, depth)))]
    situation = {"down": down, "togo": togo}
    total = sum(hist)
    ep = conversion = yards = 0.0
    for i, weight in enumerate(hist):
        if not weight:
            continue
        gain = min(goal, max(goal - 100, depth + i - 10))
        ep += weight * _next_ep(situation, gain, goal - gain)
        conversion += weight * (gain >= togo)
        yards += weight * (gain - depth)
    return ep / total, conversion / total, yards / total


def _catch_value(situation, depth):
    # Interpolate the outcomes too. A discrete histogram at a fractional
    # catch point would otherwise move a whole mass over the sticks at once.
    args = (situation["down"], situation["togo"], situation["yardline100"])
    lo = math.floor(depth)
    left = _catch_at(*args, lo)
    right = _catch_at(*args, lo + 1)
    return tuple(x + (depth - lo) * (y - x) for x, y in zip(left, right, strict=False))


def _defender_geometry(sim, receiver_point, qb_point, flight):
    """Pursue the catch point after reaction and check the moving ball in flight."""
    ix, iy = receiver_point
    qx, qy = qb_point
    steps = max(2, math.ceil(flight / 0.12))
    dt = flight / steps
    closest = (99.0, None)
    lane = 0.0
    for pid, d in sim.players.items():
        if d.get("team") != "D":
            continue
        x, y = d["x"], d["y"]
        vx, vy = d["vx"], d["vy"]
        speed = d.get("speed", 8.0)
        max_dv = d.get("accel", 6.0) * dt
        for k in range(1, steps + 1):
            dx, dy = ix - x, iy - y
            distance = math.hypot(dx, dy)
            if k * dt > 0.15 and distance > 1e-8:
                # The desired vector and initial velocity are both capped.
                # Blending the two keeps speed bounded even through a cut.
                scale = min(speed / distance, 1 / dt)
                ax, ay = scale * dx - vx, scale * dy - vy
                norm = math.hypot(ax, ay)
                ratio = min(1.0, max_dv / max(norm, 1e-8))
                vx += ax * ratio
                vy += ay * ratio
            x += vx * dt
            y += vy * dt
            u = k / steps
            if 0.14 < u < 0.93:
                # Intercept only if the defender and ball are there together.
                gap = math.hypot(x - qx - u * (ix - qx), y - qy - u * (iy - qy))
                lane = max(lane, 1 - gap / 2.1)
        closest = min(closest, (math.hypot(x - ix, y - iy), pid))
    return closest[0], lane, closest[1]


def _interception_ep(situation, air_yards, ix):
    yardline = float(situation.get("yardline100", 50))
    if air_yards >= yardline:
        return -_ep(1, 10, 80)
    return_yards = 3.0 if ix < 5.0 or ix > 48.3 else 7.0
    offense_yardline = yardline - air_yards + return_yards
    if offense_yardline >= 100:
        return -6.8
    opponent_yardline = 100 - max(1, offense_yardline)
    return -_ep(1, 10, opponent_yardline)


def evaluate(params, sim, receiver_id):
    situation = _situation(params)
    qb = sim.players.get("QB") or {"x": sim.ball_x, "y": -6.0}
    receiver = sim.players[receiver_id]
    extra = sim.rec_extra.get(receiver_id, {"wp": 0, "seg_factor": 1.0, "settled": False, "prev_dir": None})
    route = receiver.get("route") or {"waypoints": [], "settle": False}
    distance = math.hypot(receiver["x"] - qb["x"], receiver["y"] - qb["y"])
    power = _choose_power(distance)
    flight = config.flight_time(distance, power)
    # Solve for a single arrival time. Even if a route cut prevents
    # convergence, price the catch and defense at the same final instant.
    for iteration in range(24):
        projected, _ = project_receiver(
            receiver,
            extra,
            route,
            receiver.get("speed", 9.0),
            receiver.get("accel", 6.0),
            flight,
            sim.goal_y,
        )
        ix = _clamp(projected["x"], 0.7, 52.6)
        iy = _clamp(projected["y"], -8, sim.goal_y)
        distance = math.hypot(ix - qb["x"], iy - qb["y"])
        next_power = max(power, _choose_power(distance))
        next_flight = config.flight_time(distance, next_power)
        if iteration == 23 or (next_power == power and abs(next_flight - flight) < 1e-6):
            break
        power, flight = next_power, next_flight
    air_yards = float(iy)
    pressure_value = getattr(sim, "pressure", 0.0)
    pressure = pressure_value() if callable(pressure_value) else pressure_value
    pressure = float(_clamp(float(pressure or 0.0), 0, 1))
    sep, lane, contest = _defender_geometry(sim, (ix, iy), (qb["x"], qb["y"]), flight)
    # The fitted curve is marginal over real throw choices. Geometry is a
    # separate, bounded simulation assumption and can be sensitivity tested.
    y = _clamp(air_yards, -8.0, 50.0)
    lo = math.floor(y)
    p0, p1 = (_CAL["curve"][str(i)] for i in (lo, min(50, lo + 1)))
    _, base_catch, base_int = [a + (y - lo) * (b - a) for a, b in zip(p0, p1, strict=False)]
    space = _clamp((sep - 2.25) / 2.5, -0.9, 1.0)
    edge = min(ix, 53.3 - ix)
    margin = 0.83 * space - 0.55 * pressure - 0.42 * lane - 0.22 * max(0, 2 - edge)
    shortfall = max(0.0, distance - config.power_max_range(power))
    p_catch = _sigmoid(math.log(base_catch / (1 - base_catch)) + margin - 0.55 * shortfall)
    p_int = _clamp(base_int * (1.0 - 0.48 * space + 0.55 * lane + 0.28 * pressure), 0.001, 0.16)
    p_catch = min(p_catch, 1 - p_int)
    p_inc = 1.0 - p_int - p_catch
    ep_catch, conversion, eyac = _catch_value(situation, air_yards)
    ep_int = _interception_ep(situation, air_yards, ix)
    ep_inc = _incomplete(situation)
    ev = _clamp(p_catch * ep_catch + p_int * ep_int + p_inc * ep_inc, -7, 7)
    return {
        "ev": float(ev),
        "p_catch": float(p_catch),
        "p_int": float(p_int),
        "p_inc": float(p_inc),
        "p_conversion": float(p_catch * conversion),
        "ep_catch": float(_clamp(ep_catch, -7, 7)),
        "ep_int": float(_clamp(ep_int, -7, 7)),
        "ep_inc": float(_clamp(ep_inc, -7, 7)),
        "air_yards": float(air_yards),
        "eyac": float(eyac),
        "flight": float(flight),
        "sep": float(sep),
        "pressure": pressure,
        "lane": lane,
        "shortfall": shortfall,
        "intercept": [float(ix), float(iy)],
        "power": float(power),
        "receiver": receiver_id,
        "contest_defender": contest,
    }
