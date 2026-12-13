"""Finite-horizon teacher. Only observations can split a belief over possible plays."""

from __future__ import annotations

from collections import defaultdict
from statistics import fmean

from . import config, grading
from .decision import observe, render, utility_grade
from .pocket import PocketSim
from .scenarios import alternatives


def trace(p):
    """Enumerate reachable WAIT prefixes and price every legal release.

    WAIT is the only action that continues the play. A trace therefore
    contains every reachable nonterminal state of one world.
    """
    sim = PocketSim(p)
    nodes = []
    for t in config.DECISION_NODES:
        if t < p["entry_time"]:
            continue
        sim.advance_to(t)
        if sim.sacked:
            nodes[-1].update(sack_if_wait=True, sack_ev=grading.sack_ev(p, sim), contact_t=sim.t)
            break
        v = observe(p, sim)
        throws = {r["letter"]: grading.evaluate(p, sim, r["id"]) for r in v["receivers"]}
        routes = {r["letter"]: r["waypoints"][sim.rec_extra[r["id"]]["wp"] :] for r in v["receivers"]}
        nodes.append(
            {
                "view": v,
                "routes": routes,
                "obs": render(v, initial=not nodes, mode=p.get("observation_mode", "full")),
                "throws": throws,
                "sack_if_wait": False,
                "sack_ev": None,
            }
        )
    return nodes


def solve(traces):
    """Backward induction, grouping equal observable *histories* at each tick.

    Each trace is a possible world with equal prior mass. No max over
    unobserved continuations. A survived next step updates the posterior.
    """
    groups = defaultdict(list)
    for path in traces:
        key = ()
        for i, node in enumerate(path):
            key += (node["obs"],)
            groups[key].append((path, i))
    for _key, group in sorted(groups.items(), key=lambda kv: -len(kv[0])):
        node = group[0][0][group[0][1]]
        q = {"THROW " + k: fmean(path[i]["throws"][k]["ev"] for path, i in group) for k in node["throws"]}
        if node["view"]["can_wait"]:
            q["WAIT"] = fmean(
                path[i]["sack_ev"] if path[i]["sack_if_wait"] else path[i + 1]["value"] for path, i in group
            )
        # Favor a release when waiting only ties it. This also avoids
        # generating a contradictory label for observationally equal worlds.
        best = max(q, key=q.get)
        for path, i in group:
            path[i].update(values=q, recommendation=best, value=q[best], belief_size=len(group))
    return traces


def plan_family(worlds):
    size = 8 if worlds and worlds[0].get("adaptive") else 4
    if (
        len(worlds) != size
        or {w["branch"] for w in worlds} != set(range(size))
        or any(bool(w.get("adaptive")) != (size == 8) for w in worlds)
        or any(w.get("match_coverage", False) != (w["branch"] >= 4) for w in worlds)
        or len({w["family_id"] for w in worlds}) != 1
    ):
        raise ValueError("the teacher needs all worlds of a single family")
    return solve([trace(p) for p in worlds])


def teacher(p, nodes=None):
    if nodes is None:
        nodes = plan_family(alternatives(p))[p["branch"]]
    messages = []
    actions = []
    for i, node in enumerate(nodes):
        a = node["recommendation"]
        messages.extend(
            [
                {"role": "user", "content": node["obs"]},
                {"role": "assistant", "content": "ACTION: " + a},
            ]
        )
        actions.append({"kind": a.split()[0], "text": a, "t": node["view"]["t"]})
        if a == "WAIT" and not node["sack_if_wait"]:
            continue
        ev = node["sack_ev"] if a == "WAIT" else node["throws"][a[-1]]["ev"]
        info = {
            "outcome": "sack" if a == "WAIT" else "throw",
            "ev_chosen": ev,
            "waits": i + int(a == "WAIT"),
            "t": node.get("contact_t") if a == "WAIT" else node["view"]["t"],
        }
        return {
            "actions": actions,
            "messages": messages,
            "info": info,
            "reward": utility_grade(ev - grading.start_ep(p)),
        }
    raise AssertionError("a final decision must release the ball")
