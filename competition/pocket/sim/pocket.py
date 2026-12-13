"""Contact, pressure and pass protection in synthetic plays."""

from __future__ import annotations

import math

from .dynamics import Sim, _move_toward


def threats(players):
    """Observable rush geometry, identical for rendering and grading.

    A blocker between the defender and passer attenuates the threat. A
    defender already in contact cannot be screened by a distant lineman.
    """
    qb = players["QB"]
    blockers = [p for p in players.values() if p["team"] == "O" and p["id"] != "QB" and not p["route"]]
    for p in players.values():
        if p["team"] != "D":
            continue
        x, y = p["x"] - qb["x"], p["y"] - qb["y"]
        dist = math.hypot(x, y)
        closing = ((qb["vx"] - p["vx"]) * x + (qb["vy"] - p["vy"]) * y) / max(0.01, dist)
        blocked = False
        if dist > 1.1 and dist < 10:
            for b in blockers:
                dx, dy = b["x"] - qb["x"], b["y"] - qb["y"]
                along = (x * dx + y * dy) / dist
                if 0.45 < along < dist - 0.05 and abs(x * dy - y * dx) / dist < 0.72:
                    blocked = True
                    break
        # A defender 0.5 seconds from contact affects the throw even if
        # another, stationary defender happens to be closer.
        eta = (dist - 1.0) / max(2.0, closing)
        urgency = max(0, min(1, 1.0 - eta / 1.0)) if dist < 7 else 0
        yield (urgency * (0.12 if blocked else 1), dist, closing, blocked, p["id"])


class PocketSim(Sim):
    """A v2 simulation has no recorded clip, sack clock or future-frame reader."""

    def __init__(self, params):
        if params.get("schema_version") != 2 or params.get("mode") != "pocket_v2":
            raise ValueError("expected a v2 synthetic play")
        if any(k in params for k in ("frames", "game_id", "play_id", "play_end", "sack_deadline")):
            raise ValueError("recordings and legacy end labels are not synthetic plays")
        if len(params["players"]) != 22 or any(pl.get("name") for pl in params["players"]):
            raise ValueError("expected an anonymous 22-player roster")
        super().__init__(params)
        self.goal_y += 8.5  # Allow routes inside the end zone.
        self.sacked = False
        self._front = tuple(
            (pid, job) for pid, job in params["assignments"].items() if pid in ("LE", "LT", "RT", "RE")
        )
        self._full = tuple(sorted(params["assignments"].items()))
        self._threats = None
        self._matches = {}

    def _match_jobs(self):
        """React to releases after the shell breaks. No playbook or future reads."""
        coverage = self.params["true_coverage"]
        numbers = self.params["numbering"]
        for side, corner, safety, flat in (
            ("L", "LCB", "FS", "WILL"),
            ("R", "RCB", "SS", "NB"),
        ):
            slot = numbers.get(side + "2")
            if not slot:
                continue
            outside = numbers[side + "1"]
            rec = self.players[slot]
            y, vx, vy = rec["y"], rec["vx"], rec["vy"]
            vertical = y >= 5 and vy > 3 and vy > abs(vx)
            out = y < 6 and vx * (1 if side == "R" else -1) > 3 and abs(vx) > vy
            if coverage == "C3":
                # Seam-flat defender carries a vertical or widens with a quick out.
                if (vertical or out) and self.params["assignments"][flat]["type"] == "ZONE":
                    self._matches.setdefault(flat, slot)
            elif coverage == "C4":
                # Safety takes the slot vertical, or helps over #1 on an early out.
                if vertical:
                    self._matches.setdefault(safety, slot)
                elif out and self.players[outside]["vy"] > 3:
                    self._matches.setdefault(safety, outside)
            elif coverage == "C2" and out:
                self._matches.setdefault(corner, slot)
        if not self._matches:
            return self._full
        jobs = dict(self._full)
        for did, rid in self._matches.items():
            jobs[did] = {"type": "MAN", "receiver": rid, "leverage": (0.0, 0.0), "lag": 0.15}
        return tuple(jobs.items())

    def _jobs(self):
        # Defenders stay in the shown shell until the rotation. Backpedal
        # velocity is shared across the latent worlds until this point.
        if self.t + 1e-8 < self.params["rotation_at"]:
            for did, _ in self._full:
                pl = self.players[did]
                if pl["role"] != "DL":
                    start = self.meta[did]
                    _move_toward(pl, start["x"], min(start["y"] + 0.9, self.goal_y), 1.45, 4, 0.1)
            return self._front
        if self.params.get("match_coverage", False):
            return self._match_jobs()
        return self._full

    def _step_ol(self, dt):
        super()._step_ol(dt)
        if self.params["protect"]:
            rb = self.players["RB"]
            side = -1 if self.meta["RB"]["x"] < self.ball_x else 1
            _move_toward(rb, self.ball_x + side * 2.8, -3.4, 4.2, rb["accel"], dt)

    def _defender_target(self, did, job, snap):
        if job["type"] != "RUSH":
            return super()._defender_target(did, job, snap)
        block = self.params["blocks"].get(did)
        if block and self.t + 1e-8 < block["until"]:
            guard = self.players[block["id"]]
            offset = -0.35 if guard["x"] < self.ball_x else 0.35
            return guard["x"] + offset, guard["y"] + 1.15
        qb = self.players["QB"]
        # Break around the outside shoulder before pursuit.
        pl = self.players[did]
        if block:
            guard = self.players[block["id"]]
            side = -1 if guard["x"] < self.ball_x else 1
            if pl["y"] > guard["y"] - 0.25 and abs(pl["x"] - guard["x"]) < 0.88:
                return guard["x"] + side * 1.25, guard["y"] - 1.1
        return qb["x"] + 0.1 * qb["vx"], qb["y"] + 0.1 * qb["vy"]

    def _space_defenders(self):
        """Give defenders body width without changing a runner's route or the ball spot."""
        # Resolve against fixed offensive coordinates first, then teammates in
        # stable order. A close defender still contacts the QB at one yard.
        bodies = [self.players[k] for k in sorted(self.players) if self.players[k]["team"] == "O"]
        for pid, _ in self._full:
            player = self.players[pid]
            x, y = player["x"], player["y"]
            clearance = 0.98 if player["role"] == "DL" else 0.83
            for _ in range(4):
                moved = False
                for other in bodies:
                    dx, dy = x - other["x"], y - other["y"]
                    if abs(dx) >= clearance or abs(dy) >= clearance:
                        continue
                    distance = math.hypot(dx, dy)
                    if distance >= clearance - 1e-6:
                        continue
                    if distance < 1e-8:
                        dx, dy, distance = 0, 1, 1
                    x = max(0.5, min(52.8, other["x"] + clearance * dx / distance))
                    y = max(-8, min(self.goal_y, other["y"] + clearance * dy / distance))
                    moved = True
                if not moved:
                    break
            player.update(x=x, y=y)
            bodies.append(player)

    def advance_to(self, target):
        if target < self.t or abs(target * 10 - round(target * 10)) > 1e-7:
            raise ValueError("v2 advances on forward 0.1 second ticks")
        while not self.sacked and self.t + 1e-8 < target:
            self._step(0.1)
            self._space_defenders()
            self.t = round(self.t + 0.1, 1)
            self._threats = None
            qb = self.players["QB"]
            self.sacked = any(
                p["team"] == "D" and math.hypot(p["x"] - qb["x"], p["y"] - qb["y"]) <= 1.0
                for p in self.players.values()
            )

    def rush(self):
        if self._threats is None:
            self._threats = max(threats(self.players), key=lambda z: (z[0], -z[1], z[-1]))
        return self._threats

    def pressure(self):
        return self.rush()[0]
