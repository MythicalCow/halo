"""Pocket Read v0 constants. Single source of truth for sim parameters.

All values are the locked v0 defaults from the design doc. They are
synthetic starting points (not calibrated claims) and are tuned via
the monotonicity/behaviour tests in tests/.
"""

from __future__ import annotations

DT = 0.1
DECISION_NODES = [0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5]
FORCED_NODE = 3.5
FIELD_X_MAX = 53.3

# Role speeds (yd/s) and accelerations (yd/s^2).
# Skill accel is low enough that a standing start is still under 90% of
# top speed at 1.0s, and high enough that a vertical route is at top
# speed (hence above 70%) by 2.0s. See tests.
PLAYER_SPEED = {
    "WR": 9.7,
    "WR_SLOT": 9.6,
    "TE": 8.8,
    "RB": 9.0,
    "CB": 9.8,
    "NB": 9.6,
    "FS": 9.4,
    "SS": 9.2,
    "LB": 8.8,
    "DL": 7.2,
}
PLAYER_ACCEL = {
    "WR": 6.3,
    "WR_SLOT": 6.2,
    "TE": 5.4,
    "RB": 5.5,
    "CB": 7.2,
    "NB": 7.0,
    "FS": 6.8,
    "SS": 6.8,
    "LB": 6.4,
    "DL": 7.5,
}
SPEED_JITTER_SD = {
    "WR": 0.18,
    "WR_SLOT": 0.18,
    "TE": 0.15,
    "RB": 0.15,
    "CB": 0.15,
    "NB": 0.15,
    "FS": 0.15,
    "SS": 0.15,
    "LB": 0.15,
    "DL": 0.15,
}

# Man-coverage reaction lags (s) by defender role group / coverage
MAN_LAG = {"C0": 0.12, "CB": 0.18, "NB": 0.22, "SS": 0.22, "LB": 0.30}
# Defender arrival-race reaction delays (s) in throw evaluation
RACE_REACT = {"man": 0.15, "zone": 0.25, "deep": 0.30}
RACE_SPEED_FACTOR = 0.92


# Throw power 1..10
def power_speed(p: int) -> float:
    return 17.0 + 0.89 * (p - 1)


def power_max_range(p: int) -> float:
    return 20.0 + 3.33 * (p - 1)


def flight_time(dist: float, p: int) -> float:
    return dist / power_speed(p) * (1.0 + 0.004 * dist)


DROP_BASE_PER_POWER = 0.008
DROP_QUAD_PER_POWER = 0.0022
DROP_CAP = 0.30

# Sack deadline medians by rusher count, lognormal sigma.
# The clock still ends the play. Rush lanes are timed to arrive inside
# SACK_RANGE near this deadline; a heavier rush arrives sooner.
SACK_MEDIAN = {4: 3.45, 5: 3.15, 6: 2.90}
SACK_SIGMA = 0.14
SACK_RANGE = 2.0
SACK_DEADLINE_MIN = 2.85
SACK_DEADLINE_MAX = 4.6

# Reward
THROW_SCORE_EP_SCALE = 3.0
READ_WEIGHT = 0.15
READ_COMPONENT_WEIGHTS = {
    "shell_safeties": 0.30,
    "shown_rushers": 0.20,
    "coverage_call": 0.30,
    "first_lean": 0.20,
}

# Coverage priors (natural distribution) and shell conditionals
COVERAGE_PRIORS = {"C1": 0.30, "C3": 0.25, "C2": 0.20, "C4": 0.15, "C0": 0.10}
SHELL_CONDITIONAL = {
    "C0": {"S0": 0.65, "S1MID": 0.25, "S2": 0.10},
    "C1": {"S1MID": 0.55, "S2": 0.25, "S0": 0.20},
    "C2": {"S2": 0.70, "SQ": 0.15, "S1MID": 0.15},
    "C3": {"S1MID": 0.55, "S2": 0.25, "S1SWAP": 0.20},
    "C4": {"S2": 0.45, "SQ": 0.35, "S1MID": 0.20},
}
SHELL_DEEP_COUNT = {"S2": 2, "SQ": 2, "S1MID": 1, "S1SWAP": 1, "S0": 0}
MODAL_SHELL = {"C0": "S0", "C1": "S1MID", "C2": "S2", "C3": "S1MID", "C4": "S2"}
HONEST_COVERAGE_FOR_SHELL = {"S0": "C0", "S1MID": "C3", "S1SWAP": "C3", "S2": "C2", "SQ": "C4"}

COVERAGES = ["C0", "C1", "C2", "C3", "C4"]
FORMATIONS = ["2x2", "3x1"]
