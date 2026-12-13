"""Tick dynamics: receivers on routes, defenders per assignment jobs.

Internal step dt=0.1s. Receiver position history is kept per tick so man
defenders can target lagged positions, and throw evaluation can project
receivers into the future with the same movement code.

In legacy modes only, the rush leash is timed to the sampled sack deadline so a heavier rush is
in sack range sooner. Contact does not end the play; the env clock does.
"""

from __future__ import annotations

import math

from . import config


def _clamp(v, lo, hi):
    return max(lo, min(hi, v))


def _move_man(state, tx, ty, tvx, tvy, speed, accel, dt):
    """Stay on a moving shade point. Match its velocity and close the error.

    The settle brake used for landmarks is wrong here: sqrt(2*a*d) is slower
    than a receiver at full speed, so the cushion grows until a different
    eligible is closer. Acceleration still caps the step, so a break is not
    teleported onto.
    """
    ex, ey = tx - state["x"], ty - state["y"]
    dist = math.hypot(ex, ey)
    gain = 2.0 if dist < 0.05 else min(10.0, 3.5 + speed / max(dist, 0.15))
    dvx, dvy = tvx + ex * gain, tvy + ey * gain
    mag = math.hypot(dvx, dvy)
    if mag > speed and mag > 1e-9:
        dvx *= speed / mag
        dvy *= speed / mag
    ax, ay = dvx - state["vx"], dvy - state["vy"]
    am = math.hypot(ax, ay)
    maxdv = accel * dt
    if am > maxdv and am > 1e-9:
        ax *= maxdv / am
        ay *= maxdv / am
    state["vx"] += ax
    state["vy"] += ay
    spd = math.hypot(state["vx"], state["vy"])
    if spd > speed and spd > 1e-9:
        state["vx"] *= speed / spd
        state["vy"] *= speed / spd
    state["x"] += state["vx"] * dt
    state["y"] += state["vy"] * dt


def _move_toward(state, tx, ty, speed, accel, dt, brake=True):
    """One velocity-limited step toward (tx, ty). Mutates state dict.

    When braking, desired speed is sqrt(2*a*d) so a settle point is reached
    without a large overshoot. Intermediate cuts pass brake=False and carry
    speed into the break.
    """
    dx, dy = tx - state["x"], ty - state["y"]
    dist = math.hypot(dx, dy)
    if dist < 1e-6:
        dvx, dvy = 0.0, 0.0
    else:
        desired = min(speed, math.sqrt(max(0.0, 2.0 * accel * dist)) + 0.25) if brake else speed
        dvx, dvy = dx / dist * desired, dy / dist * desired
    vx, vy = state["vx"], state["vy"]
    dvx -= vx
    dvy -= vy
    mag = math.hypot(dvx, dvy)
    maxdv = accel * dt
    if mag > maxdv and mag > 1e-9:
        dvx *= maxdv / mag
        dvy *= maxdv / mag
    state["vx"] = vx + dvx
    state["vy"] = vy + dvy
    spd = math.hypot(state["vx"], state["vy"])
    if spd > speed and spd > 1e-9:
        state["vx"] *= speed / spd
        state["vy"] *= speed / spd
    state["x"] += state["vx"] * dt
    state["y"] += state["vy"] * dt


def _angle_between(a, b):
    ma = math.hypot(*a)
    mb = math.hypot(*b)
    if ma < 1e-9 or mb < 1e-9:
        return 0.0
    c = _clamp((a[0] * b[0] + a[1] * b[1]) / (ma * mb), -1.0, 1.0)
    return math.degrees(math.acos(c))


def _cut_retain(ang):
    """Speed kept through a cut. Sharper than ~45 degrees bleeds speed.

    A square cut keeps about a third of the entry speed so the receiver
    does not drift several yards past the break depth on leftover momentum.
    """
    if ang <= 45.0:
        return 1.0
    t = min(1.0, (ang - 45.0) / 50.0)
    return 0.62 - 0.34 * t


def new_receiver_extra():
    return {"wp": 0, "seg_factor": 1.0, "settled": False, "prev_dir": None}


def step_receiver(state, extra, route, speed, accel, dt, goal_y):
    """Advance one receiver state (dict with x,y,vx,vy) along its route."""
    if extra["settled"]:
        _move_toward(state, state["x"], state["y"], 0.0, accel, dt, brake=True)
        return state
    wps = route["waypoints"]
    if not wps:
        _move_toward(state, state["x"], state["y"], 0.0, accel, dt, brake=True)
        return state
    tx, ty = wps[min(extra["wp"], len(wps) - 1)]
    dx, dy = tx - state["x"], ty - state["y"]
    dist = math.hypot(dx, dy)
    # A full-speed stem can step past a waypoint in one 0.1s tick. Treat
    # that as arrival so the cut still happens at the stem depth.
    # Only a small overshoot counts. A comeback (curl) sits ~2 yards back
    # and must not be marked "passed" while the receiver is still going up.
    passed = (dx * state["vx"] + dy * state["vy"]) < 0.0 and dist < 1.15
    if dist < 0.55 or passed:
        if extra["wp"] >= len(wps) - 1:
            if route["settle"]:
                extra["settled"] = True
                _move_toward(state, state["x"], state["y"], 0.0, accel, dt, brake=True)
                state["x"] = _clamp(state["x"], 0.5, 52.8)
                state["y"] = _clamp(state["y"], -8.0, goal_y)
                return state
        else:
            nxt = wps[extra["wp"] + 1]
            nxt_dir = (nxt[0] - tx, nxt[1] - ty)
            vm = math.hypot(state["vx"], state["vy"])
            if vm > 0.4:
                incoming = (state["vx"], state["vy"])
            elif extra["prev_dir"] is not None:
                incoming = extra["prev_dir"]
            else:
                incoming = (dx, dy)
            ang = _angle_between(incoming, nxt_dir)
            retain = _cut_retain(ang)
            if retain < 0.999:
                state["vx"] *= retain
                state["vy"] *= retain
            extra["prev_dir"] = nxt_dir
            extra["wp"] += 1
            tx, ty = wps[extra["wp"]]
    last = extra["wp"] >= len(wps) - 1
    _move_toward(state, tx, ty, speed * extra["seg_factor"], accel, dt, brake=last)
    state["x"] = _clamp(state["x"], 0.5, 52.8)
    state["y"] = _clamp(state["y"], -8.0, goal_y)
    return state


def receiver_stage(state, extra, route):
    if extra["settled"]:
        return "settled"
    wps = route["waypoints"]
    if not wps:
        return "settled"
    tx, ty = wps[min(extra["wp"], len(wps) - 1)]
    if math.hypot(tx - state["x"], ty - state["y"]) < 1.2 and extra["wp"] < len(wps) - 1:
        return "break"
    return "stem"


def project_receiver(state, extra, route, speed, accel, dt_ahead, goal_y):
    """Copy a receiver state forward dt_ahead seconds. Returns (state, extra)."""
    s = dict(state)
    e = dict(extra)
    remaining = float(dt_ahead)
    while remaining > 1e-9:
        step = min(config.DT, remaining)
        step_receiver(s, e, route, speed, accel, step, goal_y)
        remaining -= step
    return s, e


def rush_arrival_time(n_rushers, deadline):
    """When the first rusher is timed to reach the quarterback.

    Heavier pressure arrives sooner. The time is always before `deadline`
    so the picture matches the sack clock without replacing it.
    """
    deadline = float(deadline)
    if n_rushers >= 6:
        floor, frac, slack = 2.25, 0.74, 0.12
    elif n_rushers == 5:
        floor, frac, slack = 2.50, 0.84, 0.08
    else:
        floor, frac, slack = 2.75, 0.92, 0.05
    return min(deadline - slack, max(floor, deadline * frac))


class Sim:
    """Full-field tick simulation for one scenario."""

    def __init__(self, params):
        self.params = params
        self.goal_y = float(params["situation"]["yardline100"])
        self.ball_x = float(params["ball_x"])
        # Five-step plant: one more yard behind the snap depth, on the ball.
        self.qb_plant = (self.ball_x, -6.0)
        self.players = {}
        self.meta = {}
        for p in params["players"]:
            self.players[p["id"]] = {
                "id": p["id"],
                "x": float(p["x"]),
                "y": float(p["y"]),
                "vx": 0.0,
                "vy": 0.0,
                "speed": float(p["speed"]),
                "accel": config.PLAYER_ACCEL.get(p["speed_key"], 6.0),
                "team": p["team"],
                "role": p["role"],
                "token": p.get("token"),
                "route": p.get("route"),
            }
            self.meta[p["id"]] = p
        self.ol_anchor = {}
        for pid, pl in self.players.items():
            if pl["role"] != "OL":
                continue
            dx = pl["x"] - self.ball_x
            wide = abs(dx) >= 1.6
            if dx > 0.4:
                kick = 0.30
            elif dx < -0.4:
                kick = -0.30
            else:
                kick = 0.0
            self.ol_anchor[pid] = (pl["x"] + kick, -2.05 if wide else -1.70)
        self.t = 0.0
        self.rec_extra = {
            pid: new_receiver_extra() for pid, pl in self.players.items() if pl["team"] == "O" and pl["route"]
        }
        self.history = {pid: [(pl["x"], pl["y"])] for pid, pl in self.players.items() if pid in self.rec_extra}
        self.recorded_frames = params.get("frames")
        if params.get("mode") == "pocket_v2":
            self._t_arrive = None
        elif self.recorded_frames:
            self._n_rush = sum(1 for j in params.get("assignments", {}).values() if j.get("type") == "RUSH")
            self._t_arrive = float(params.get("sack_deadline", 3.5))
        else:
            self._n_rush = sum(1 for j in params["assignments"].values() if j["type"] == "RUSH")
            self._t_arrive = rush_arrival_time(self._n_rush, params["sack_deadline"])

    # -- helpers ---------------------------------------------------------
    def pos(self, pid):
        pl = self.players[pid]
        return pl["x"], pl["y"]

    def _history_pos(self, pid, t):
        hist = self.history[pid]
        idx = int(round(max(t, 0.0) / config.DT))
        idx = max(0, min(idx, len(hist) - 1))
        return hist[idx]

    def stage(self, pid):
        if self.recorded_frames:
            pl = self.players[pid]
            sp = math.hypot(pl["vx"], pl["vy"])
            if sp < 0.8:
                return "settled"
            if abs(pl["vx"]) > 0.6 * sp and self.t >= 0.4:
                return "break"
            return "stem"
        return receiver_stage(self.players[pid], self.rec_extra[pid], self.players[pid]["route"])

    def advance_to(self, target):
        target = float(target)
        if self.recorded_frames:
            idx = max(0, min(len(self.recorded_frames) - 1, int(round(target / config.DT))))
            frame = self.recorded_frames[idx]
            fplayers = frame["players"]
            for pid, pl in self.players.items():
                if pid in fplayers:
                    x, y, vx, vy = fplayers[pid]
                    pl["x"], pl["y"], pl["vx"], pl["vy"] = float(x), float(y), float(vx), float(vy)
            self.t = round(target, 10)
            return
        while self.t < target - 1e-9:
            dt = min(config.DT, target - self.t)
            self._step(dt)
            self.t = round(self.t + dt, 10)

    # -- one tick --------------------------------------------------------
    def _rush_leash(self, gap_x):
        """Point on the rush path. Holds at the line, then closes by t_arrive."""
        t0 = 0.40
        sx, sy = float(gap_x), 0.15
        px, py = self.qb_plant
        dx, dy = px - sx, py - sy
        dist = math.hypot(dx, dy)
        if dist < 1e-6:
            return px, py
        stop = min(1.0, dist - 0.2)
        travel = max(0.0, dist - stop)
        if self.t <= t0 or travel < 1e-6:
            return sx, sy
        T = max(0.2, self._t_arrive - t0)
        tau = self.t - t0
        a, vmax = 3.6, 4.8
        t_a = vmax / a
        d_a = 0.5 * a * t_a * t_a
        t_nat = math.sqrt(2.0 * travel / a) if travel <= d_a else t_a + (travel - d_a) / vmax
        hold = max(0.0, T - t_nat)
        u = tau - hold
        if u <= 0.0:
            s = 0.0
        elif travel <= d_a:
            s = min(travel, 0.5 * a * u * u)
        elif u <= t_a:
            s = 0.5 * a * u * u
        else:
            s = min(travel, d_a + vmax * (u - t_a))
        ux, uy = dx / dist, dy / dist
        return sx + ux * s, sy + uy * s

    def _zone_target(self, job, snap):
        lx, ly = job["landmark"]
        rect = job["rect"]
        zt = job.get("zone_type")
        key = job.get("key")
        kx = ky = None
        if key and key in snap:
            kx, ky = snap[key]
        if zt in ("flat", "curl", "hook"):
            # Underneath zones squeeze to a threat inside the landmark and
            # sink back when that threat leaves. They do not run a go.
            if kx is not None and rect[0] <= kx <= rect[1] and rect[2] <= ky <= rect[3]:
                tx = _clamp(0.60 * kx + 0.40 * lx, rect[0], rect[1])
                ty = _clamp(0.60 * ky + 0.40 * ly, rect[2], rect[3])
            else:
                tx, ty = lx, ly
            ty = min(ty, max(rect[3], ly) + 0.4, 14.0)
            return tx, ty
        # Deep / quarter: a floor keeps them from chasing a flat to the line.
        # carry_key (the inside quarters) also takes a vertical that enters
        # the rect. Their stored key is often the back, who never gets there.
        floor = max(8.0, ly - 2.0)
        threats = []
        if kx is not None and ky >= 8.0 and ky + 1.0 >= rect[2]:
            threats.append((kx, ky))
        if job.get("carry_key"):
            carried = self._carry_vertical(job, ly)
            if carried is not None:
                threats.append(carried)
        if threats:
            kx, ky = max(threats, key=lambda pt: pt[1])
            # Over the top, not a step behind. A trailing safety loses the
            # flight race and the go grades out as the answer on every play.
            tx = _clamp(kx, rect[0] - 1.5, rect[1] + 1.5)
            ty = _clamp(max(ly, ky + 1.15), floor, rect[3] + 3.0)
            return tx, ty
        return lx, max(ly, floor)

    def _carry_vertical(self, job, landmark_y):
        """Deepest upfield receiver inside this zone. Ignores settled routes."""
        carried = self._carry_player(job, landmark_y)
        if carried is None:
            return None
        return (carried["x"], carried["y"])

    def _carry_player(self, job, landmark_y):
        rect = job["rect"]
        best = None
        for pid in self.rec_extra:
            pl = self.players[pid]
            x, y = pl["x"], pl["y"]
            if x < rect[0] - 1.5 or x > rect[1] + 1.5 or y < 8.0:
                continue
            if pl["vy"] < 0.4 and y < landmark_y + 1.0:
                continue
            if best is None or y > best["y"]:
                best = pl
        return best

    def _carry_velocity(self, job):
        """Velocity of the vertical this deep zone is topping. Keeps him in phase."""
        ly = job["landmark"][1]
        pl = self._carry_player(job, ly)
        key = job.get("key")
        if key and key in self.players:
            keyed = self.players[key]
            if keyed["y"] >= 8.0 and (pl is None or keyed["y"] >= pl["y"]):
                pl = keyed
        if pl is None:
            return 0.0, 0.0
        return pl["vx"], pl["vy"]

    def _nearest_other(self, rid, cx, cy):
        best = 99.0
        for pid in self.rec_extra:
            if pid == rid:
                continue
            o = self.players[pid]
            best = min(best, math.hypot(o["x"] - cx, o["y"] - cy))
        return best

    def _leverage_scale(self, rid, cx, cy, lx, ly):
        """Shrink the cushion when a rub would put the shade on someone else.

        The stored leverage side is unchanged. Only the magnitude gives way,
        and only enough that this defender is still nearer his own man.
        """
        scale = 1.0
        for _ in range(8):
            px, py = cx + lx * scale, cy + ly * scale
            own = math.hypot(px - cx, py - cy)
            tight = False
            for pid in self.rec_extra:
                if pid == rid:
                    continue
                o = self.players[pid]
                other = math.hypot(px - o["x"], py - o["y"])
                if own + 0.40 >= other:
                    tight = True
                    break
            if not tight:
                return scale
            scale *= 0.62
        return max(0.08, scale)

    def _man_aim(self, job):
        """Shade point, its velocity, and the assigned leverage vector.

        A short trail (the job lag) keeps him off the receiver's hip so a
        throw window survives, but the trail is cut when another eligible
        is close enough that trailing would lose the man.
        """
        rid = job["receiver"]
        rec = self.players[rid]
        cx, cy = rec["x"], rec["y"]
        lx, ly = job["leverage"]
        scale = self._leverage_scale(rid, cx, cy, lx, ly)
        ox, oy = lx * scale, ly * scale
        off = math.hypot(ox, oy)
        nearest = self._nearest_other(rid, cx, cy)
        # Grow the trail with the route. A full lag on the first step puts
        # the shade behind the line and the defender spends the stem chasing.
        origin = self.meta[rid]
        traveled = math.hypot(cx - float(origin["x"]), cy - float(origin["y"]))
        trail_budget = nearest * 0.5 - 0.50 - off
        # Cap the trail under a yard. A curl comes back only ~2.5 yards, and a
        # longer trail parks the defender on that comeback as the stem arrives.
        want = min(0.70, max(0.0, float(job.get("lag", 0.15))) * max(rec["speed"], 1.0))
        want = min(want, traveled * 0.35)
        trail = min(want, max(0.0, trail_budget))
        rvx, rvy = rec["vx"], rec["vy"]
        sp = math.hypot(rvx, rvy)
        if sp > 0.4 and trail > 0.0:
            tx = cx + ox - rvx / sp * trail
            ty = cy + oy - rvy / sp * trail
        else:
            tx, ty = cx + ox, cy + oy
        # A pressed defender starts a half-yard downfield of a receiver who is
        # still on the line. Aiming at the hip makes him retreat, then he
        # spends the stem chasing. On an upfield release, stack just in front.
        if rvy >= -0.05 and abs(rvx) <= abs(rvy) + 0.35:
            ty = max(ty, cy + 0.55)
        return tx, ty, rvx, rvy

    def _lock_leverage(self, pl, rec, lx, ly, dt, pre_x, pre_y):
        """Nudge back onto the assigned side without outrunning this tick."""
        lev = math.hypot(lx, ly)
        if lev < 1e-6:
            return
        ux, uy = lx / lev, ly / lev
        dot = (pl["x"] - rec["x"]) * ux + (pl["y"] - rec["y"]) * uy
        if dot >= 0.10:
            return
        need = 0.10 - dot
        cap = pl["speed"] * dt
        nudge = min(need, cap)
        dx, dy = pl["x"] - pre_x, pl["y"] - pre_y
        moved = math.hypot(dx, dy)
        remain = cap - nudge
        if moved > 1e-9 and remain < moved:
            scale = max(0.0, remain) / moved
            pl["x"] = pre_x + dx * scale + ux * nudge
            pl["y"] = pre_y + dy * scale + uy * nudge
        else:
            pl["x"] += ux * nudge
            pl["y"] += uy * nudge

    def _defender_target(self, did, job, snap):
        if job["type"] == "ZONE":
            return self._zone_target(job, snap)
        return self._rush_leash(job["blocker"][0])

    def _step_qb(self, dt):
        qb = self.players["QB"]
        _move_toward(qb, self.qb_plant[0], self.qb_plant[1], min(3.2, qb["speed"]), qb["accel"], dt, brake=True)
        qb["x"] = _clamp(qb["x"], self.ball_x - 1.6, self.ball_x + 1.6)
        qb["y"] = _clamp(qb["y"], -7.2, -4.2)

    def _step_ol(self, dt):
        for pid, (ax, ay) in self.ol_anchor.items():
            pl = self.players[pid]
            _move_toward(pl, ax, ay, min(4.5, pl["speed"]), pl["accel"], dt, brake=True)
            pl["x"] = _clamp(pl["x"], 0.5, 52.8)
            pl["y"] = _clamp(pl["y"], -4.2, 0.15)

    def _jobs(self):
        return self.params["assignments"].items()

    def _step(self, dt):
        snap = {pid: (pl["x"], pl["y"]) for pid, pl in self.players.items()}
        for pid, extra in self.rec_extra.items():
            pl = self.players[pid]
            step_receiver(pl, extra, pl["route"], pl["speed"], pl["accel"], dt, self.goal_y)
        self._step_qb(dt)
        self._step_ol(dt)
        for did, job in self._jobs():
            pl = self.players[did]
            pre_x, pre_y = pl["x"], pl["y"]
            if job["type"] == "MAN" and job.get("receiver") in self.players:
                tx, ty, tvx, tvy = self._man_aim(job)
                _move_man(pl, tx, ty, tvx, tvy, pl["speed"], pl["accel"], dt)
                rec = self.players[job["receiver"]]
                lx, ly = job["leverage"]
                self._lock_leverage(pl, rec, lx, ly, dt, pre_x, pre_y)
            else:
                tx, ty = self._defender_target(did, job, snap)
                if (
                    job["type"] == "ZONE"
                    and job.get("zone_type") in ("deep", "quarter")
                    and ty > job["landmark"][1] + 0.4
                ):
                    tvx, tvy = self._carry_velocity(job)
                    # He has been sitting on the landmark. Flip the hips to the
                    # route's speed once it arrives, or he is late for the throw.
                    if tvy > 1.0 and pl["vy"] < tvy - 0.4 and ty <= pl["y"] + 2.8:
                        spd = math.hypot(pl["vx"], pl["vy"])
                        if spd < tvy:
                            pl["vy"] = min(pl["speed"], tvy)
                            if math.hypot(pl["vx"], pl["vy"]) > pl["speed"]:
                                scale = pl["speed"] / math.hypot(pl["vx"], pl["vy"])
                                pl["vx"] *= scale
                                pl["vy"] *= scale
                    _move_man(pl, tx, ty, tvx, tvy, pl["speed"], pl["accel"], dt)
                else:
                    _move_toward(pl, tx, ty, pl["speed"], pl["accel"], dt, brake=True)
            pl["x"] = _clamp(pl["x"], 0.5, 52.8)
            pl["y"] = _clamp(pl["y"], -8.0, self.goal_y + 5.0)
        for pid in self.history:
            pl = self.players[pid]
            self.history[pid].append((pl["x"], pl["y"]))

    def snapshot(self):
        out = []
        for pid, pl in self.players.items():
            row = {
                "id": pid,
                "team": pl["team"],
                "role": pl["role"],
                "x": round(pl["x"], 2),
                "y": round(pl["y"], 2),
                "vx": round(pl["vx"], 2),
                "vy": round(pl["vy"], 2),
            }
            if pid in self.rec_extra:
                row["stage"] = self.stage(pid)
                row["token"] = pl["token"]
                row["route_name"] = pl["route"]["name"]
            out.append(row)
        return {"t": round(self.t, 2), "players": out}
