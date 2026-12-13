"""Pocket Read v2's public action, observation, transition and reward contract."""

from __future__ import annotations

import math
import random
import re
from dataclasses import dataclass

from . import config, grading
from .pocket import PocketSim

LAST = config.DECISION_NODES[-1]
INVALID_UTILITY = -14.0


@dataclass(frozen=True)
class Action:
    kind: str
    letter: str | None = None

    @classmethod
    def parse(cls, text):
        if not isinstance(text, str):
            return None
        m = re.fullmatch(
            r"(?:ACTION:[ \t]*)?(WAIT|THROW[ \t]+([A-E]))",
            text.strip(),
            re.I | re.ASCII,
        )
        if not m:
            return None
        return cls("THROW", m[2].upper()) if m[2] else cls("WAIT")

    def __str__(self):
        return self.kind + (" " + self.letter if self.letter else "")


def observe(p, sim):
    """Return rounded copies only. No jobs, clocks, seeds or simulator references."""
    pressure, dist, closing, blocked, did = sim.rush()
    players = []
    for pid, pl in sorted(sim.players.items()):
        row = {k: round(pl[k], 2) for k in ("x", "y", "vx", "vy", "speed")}
        row.update(
            id=pid,
            role=pl["role"],
            team=pl["team"],
            letter=p["letters"].get(pid),
            route=pl["route"]["name"] if pl["route"] else None,
        )
        players.append(row)
    defense = [pl for pl in players if pl["team"] == "D"]
    receivers = []
    for row in players:
        if not row["letter"]:
            continue
        sep, nearest = min((math.hypot(row["x"] - d["x"], row["y"] - d["y"]), d["id"]) for d in defense)
        pl = sim.players[row["id"]]
        receivers.append(
            dict(
                row,
                sep=round(sep, 2),
                nearest=nearest,
                stage=sim.stage(row["id"]),
                waypoints=[list(point) for point in pl["route"]["waypoints"]],
            )
        )
    receivers.sort(key=lambda x: x["letter"])
    can_wait = sim.t < LAST and not sim.sacked
    return {
        "phase": "live",
        "done": False,
        "decisions_left": 1 + round((LAST - sim.t) / 0.5),
        "t": sim.t,
        "situation": dict(p["situation"]),
        "formation": p["formation"],
        "concept": p["concept"],
        "alignment": p["shell_id"],
        "protection": p["protection"],
        "players": players,
        "receivers": receivers,
        "pressure": round(pressure, 3),
        "threat": did,
        "screened": blocked,
        "distance": round(dist, 2),
        "closing": round(closing, 2),
        "can_wait": can_wait,
        "legal_actions": (["WAIT"] if can_wait else []) + ["THROW " + r["letter"] for r in receivers],
    }


def _compact(v, initial=False):
    """A lossy read from the rounded public view, with instantaneous gap speed."""
    s = v["situation"]
    lines = []
    if initial:
        lines += [
            "Play quarterback. Maximize expected points. WAIT 0.5s for routes to develop or THROW now. A sack ends the play. One action only.",
            f"{v['formation']} {v['concept']}, {v['protection']}, {v['alignment']}. Depth from scrimmage. Gap to nearest defender in yards. Trend in yd/s (+ opening).",
        ]
    lines += [
        f"Down {s['down']} and {s['togo']}, goal {s['yardline100']} yd | t={v['t']:.1f}s | {v['decisions_left']} decisions left",
        f"Rush {v['threat']} {v['distance']:.1f} yd, closing {v['closing']:.1f} yd/s, {'blocked' if v['screened'] else 'clear'}, pressure {v['pressure']}",
        "Target route | depth | gap | trend | defender",
    ]
    p = {q["id"]: q for q in v["players"]}
    for r in v["receivers"]:
        d = p[r["nearest"]]
        slope = sum((r[k] - d[k]) * (r["v" + k] - d["v" + k]) for k in ("x", "y")) / max(
            0.01, math.hypot(r["x"] - d["x"], r["y"] - d["y"])
        )
        lines.append(
            f"{r['letter']} {r['route']} {r['stage']} | {r['y']:.1f} | {r['sep']:.1f} | {slope:+.1f} | {d['id']} {'deep' if d['y'] > r['y'] else 'under'}"
        )
    danger = "HOT" if v["pressure"] >= 0.4 else "STABLE"
    lines.append(f"Pocket {danger} | elapsed {v['t']:.1f}s")
    lines.append("Reply with ACTION: followed by one of [" + " | ".join(v["legal_actions"]) + "]")
    return "\n".join(lines)


def render(v, initial=False, mode="full"):
    if mode == "coach":
        report = _compact(v, initial)
        if v["pressure"] >= 0.4:
            return (
                report
                + "\nCoach: HOT rush. Throw now to avoid a sack. Reply with ACTION: THROW and a legal target letter."
            )
        return report
    if mode == "compact":
        return _compact(v, initial)
    if mode != "full":
        raise ValueError("unknown observation mode")

    s = v["situation"]
    spot = ("own " + str(100 - s["yardline100"])) if s["yardline100"] > 50 else "opponent " + str(s["yardline100"])
    lines = []
    if initial:
        lines.extend(
            [
                "You are the quarterback. Maximize expected points on this play. Choose exactly one action, no explanation.",
                "WAIT advances 0.5s and risks a sack. THROW <letter> releases now. Speed is automatic.",
                "x is yards from the left sideline (0 to 53.3), y is yards past scrimmage. Velocity in yd/s. Pressure ranges from 0 to 1.",
                f"Q{s['qtr']} | down {s['down']} and {s['togo']} at {spot} | {v['formation']} {v['concept']} | protection {v['protection']} | shown alignment {v['alignment']}",
                "Planned routes (waypoints x,y)",
            ]
        )
        for r in v["receivers"]:
            points = " ".join(f"{x},{y}" for x, y in r["waypoints"])
            lines.append(f"{r['letter']} {r['id']} {r['route']} {points}")
    lines.append(
        f"t={v['t']:.1f}s | {v['decisions_left']} decisions left | first down y={s['togo']} | goal y={s['yardline100']} | pressure {v['pressure']} | "
        f"{v['threat']} {v['distance']} yd closing {v['closing']} yd/s {'blocked' if v['screened'] else 'clear'}"
    )
    lines.append("Player role x y vx vy top_speed")
    by_id = {r["id"]: r for r in v["receivers"]}
    for pl in v["players"]:
        r = by_id.get(pl["id"])
        label = ("Target " + r["letter"] + " " if r else ("DEF " if pl["team"] == "D" else "OFF ")) + pl["id"]
        suffix = f" {r['route']} {r['stage']} sep {r['sep']} vs {r['nearest']}" if r else ""
        lines.append(f"{label} {pl['role']} {pl['x']} {pl['y']} {pl['vx']} {pl['vy']} {pl['speed']}{suffix}")
    lines.append("Reply with ACTION: followed by one of [" + " | ".join(v["legal_actions"]) + "]")
    return "\n".join(lines)


def reset(env):
    env.sim = PocketSim(env.params)
    env.phase = "live"
    env.waits = 0
    env.sim.advance_to(env.params["entry_time"])
    if env.sim.sacked:
        raise ValueError("no playable decision before contact")
    return render(
        observe(env.params, env.sim),
        initial=True,
        mode=env.params.get("observation_mode", "full"),
    )


def utility_grade(utility):
    # All state values in [-7,7]. Zero is reserved for invalid actions.
    return 0.01 + 0.99 * (max(-14.0, min(14.0, utility)) + 14.0) / 28.0


def _finish(env, outcome, ev=None, detail=None):
    env.done = True
    env.phase = "done"
    base = grading.start_ep(env.params)
    utility = ev - base if ev is not None else INVALID_UTILITY
    env.reward = utility_grade(utility) if ev is not None else 0.0
    env.info = {
        "outcome": outcome,
        "ev_chosen": ev,
        "ep_before": base,
        "utility": utility,
        "t": env.sim.t,
        "turns": env.turns,
        "waits": env.waits,
        "pressure": env.sim.pressure(),
        "mode": env.mode,
    }
    if detail:
        env.info.update(
            receiver=detail["receiver"],
            letter=env.params["letters"][detail["receiver"]],
            p_catch=detail["p_catch"],
            p_int=detail["p_int"],
            p_inc=detail["p_inc"],
            throw_detail=detail,
        )
    return "", env.reward, True, env.info


def step(env, text):
    action = Action.parse(text)
    if action is None:
        return _finish(env, "invalid")
    if action.kind == "WAIT":
        if env.sim.t >= LAST:
            return _finish(env, "invalid")
        env.waits += 1
        env.sim.advance_to(env.sim.t + 0.5)
        if env.sim.sacked:
            return _finish(env, "sack", grading.sack_ev(env.params, env.sim))
        return (
            render(
                observe(env.params, env.sim),
                mode=env.params.get("observation_mode", "full"),
            ),
            0.0,
            False,
            {"phase": "live", "t": env.sim.t, "waits": env.waits},
        )
    pid = env.letter_to_id.get(action.letter)
    if not pid:
        return _finish(env, "invalid")
    detail = grading.evaluate(env.params, env.sim, pid)
    return _finish(env, "throw", detail["ev"], detail)


def sampled_result(info, seed):
    """Independent risk evaluation. Training always uses deterministic expected EP."""
    if info["outcome"] != "throw":
        return info["outcome"], info["ev_chosen"]
    d = info["throw_detail"]
    u = random.Random(seed).random()
    if u < d["p_catch"]:
        return "catch", d["ep_catch"]
    if u < d["p_catch"] + d["p_int"]:
        return "interception", d["ep_int"]
    return "incomplete", d["ep_inc"]
