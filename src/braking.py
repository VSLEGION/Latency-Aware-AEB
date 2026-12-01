"""braking.py — the braking physics (BUILD_SPEC Section 2).

This is the *measuring instrument* of the project. It is pure math: no models,
no files, no hardware. Everything here is deterministic and unit-tested.

Scenario: the ego car drives at constant speed ``v`` (m/s) straight toward a
*stopped* vehicle. The perception stack takes some total time ``T`` to notice
the obstacle and start braking; then the car decelerates at ``a`` until stopped.

Symbols (all SI units: meters, seconds, m/s, m/s^2):
    R   detection horizon  - farthest range the model reliably sees cars (m)
    t   perception latency, p99 - the slowest 1% of frames (s)
    T   total delay = t + t_drop + t_sys (s)
    a   max braking deceleration (m/s^2)
    v   ego speed (m/s)

The key relationships:
    S(v) = v*T + v^2 / (2a)        distance needed to stop
    M(v) = R - S(v)               safety margin; >= 0 means it stops in time
    v_max = fastest v with M(v) >= 0
    v_star = crossover speed between two models (range gained / latency added)
"""

from __future__ import annotations

import math
from typing import Optional

# ---------------------------------------------------------------------------
# Fixed constants (BUILD_SPEC Section 2). These are the same for every model
# and every piece of hardware, so they are part of the instrument, not a knob.
# ---------------------------------------------------------------------------
K_CONFIRM = 3          # confirmation frames before we trust a detection
CAMERA_PERIOD = 0.1    # seconds per frame at 10 Hz
T_SYS = 0.2 + (K_CONFIRM - 1) * CAMERA_PERIOD   # = 0.4 s actuation+confirmation
DEFAULT_A = 6.0        # m/s^2 nominal braking deceleration


def t_drop(p50: float, k: int = K_CONFIRM, camera_period: float = CAMERA_PERIOD) -> float:
    """Extra wait when the model is slower than the camera.

    If the model's median latency ``p50`` exceeds the camera period (0.1 s at
    10 Hz), each of the ``k-1`` confirmation frames costs the overflow time.

        t_drop = (k - 1) * max(0, p50 - camera_period)

    If the model keeps up with the camera (p50 <= camera_period) this is 0.
    """
    return (k - 1) * max(0.0, p50 - camera_period)


def t_total(t_latency: float, p50: float, t_sys: float = T_SYS) -> float:
    """Total delay T from a detection appearing to the brakes engaging.

        T = t_latency(p99) + t_drop(p50) + t_sys

    ``t_latency`` is the p99 perception latency; ``p50`` feeds t_drop.
    """
    return t_latency + t_drop(p50) + t_sys


def stopping_distance(v: float, T: float, a: float = DEFAULT_A) -> float:
    """S(v) = distance (m) to stop from speed v with total delay T.

        S(v) = v*T + v^2 / (2a)

    First term: distance travelled during the delay (still at full speed).
    Second term: distance travelled while braking to a stop.
    """
    return v * T + (v * v) / (2.0 * a)


def safety_margin(v: float, R: float, T: float, a: float = DEFAULT_A) -> float:
    """M(v) = R - S(v). Positive means the car stops before the obstacle."""
    return R - stopping_distance(v, T, a)


def v_max(R: float, T: float, a: float = DEFAULT_A) -> float:
    """Fastest speed (m/s) that still stops in time, i.e. the v where M(v) = 0.

    Solve S(v) = R for v. S(v) = v*T + v^2/(2a) = R is a quadratic in v:
        v^2/(2a) + T*v - R = 0
    whose positive root is:
        v_max = a * ( -T + sqrt(T^2 + 2R/a) )
    """
    if R <= 0:
        return 0.0
    return a * (-T + math.sqrt(T * T + 2.0 * R / a))


def v_star(R_A: float, R_B: float, T_A: float, T_B: float) -> Optional[float]:
    """Crossover speed between a more-accurate model A and a faster model B.

    Model A sees farther (R_A > R_B) but is slower (T_A > T_B). Above v_star the
    faster model B gives the larger safety margin and is the safer choice.

        v_star = (R_A - R_B) / (T_A - T_B)

    The braking constants ``a`` and ``t_sys`` cancel out of this ratio: the
    crossover depends only on range gained per latency added.

    Returns None when T_A <= T_B (A is both more accurate and not slower, so it
    dominates at every speed and there is no crossover).
    """
    if T_A <= T_B:
        return None
    return (R_A - R_B) / (T_A - T_B)
