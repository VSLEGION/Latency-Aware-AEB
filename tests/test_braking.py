"""Unit tests for the braking math (BUILD_SPEC Section 2).

These three checks are required by the spec. If they pass, the measuring
instrument is correct and we can trust every number built on top of it.
"""

import math

from src.braking import T_SYS, safety_margin, stopping_distance, v_max, v_star


def test_t_sys_constant():
    # Fixed system delay = 0.2 + (k-1)*0.1 with k=3 -> 0.4 s
    assert math.isclose(T_SYS, 0.4, abs_tol=1e-9)


def test_v_max_and_stopping_distance():
    # R=40, T=0.4, a=6 -> v_max ~= 19.64 m/s and S(v_max) ~= 40.0
    vm = v_max(R=40.0, T=0.4, a=6.0)
    assert math.isclose(vm, 19.64, abs_tol=0.01)

    s = stopping_distance(v=vm, T=0.4, a=6.0)
    assert math.isclose(s, 40.0, abs_tol=0.01)

    # At v_max the safety margin is zero by definition.
    assert math.isclose(safety_margin(vm, R=40.0, T=0.4, a=6.0), 0.0, abs_tol=1e-6)


def test_v_star_crossover():
    # R_A=45, R_B=40, T_A=0.3, T_B=0.1 -> v_star = 25.0
    vs = v_star(R_A=45.0, R_B=40.0, T_A=0.3, T_B=0.1)
    assert vs is not None
    assert math.isclose(vs, 25.0, abs_tol=1e-9)


def test_v_star_none_when_A_not_slower():
    # If T_A <= T_B there is no crossover: A dominates everywhere.
    assert v_star(R_A=45.0, R_B=40.0, T_A=0.1, T_B=0.3) is None
    assert v_star(R_A=45.0, R_B=40.0, T_A=0.2, T_B=0.2) is None
