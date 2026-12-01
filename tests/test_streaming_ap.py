"""Tests for streaming_ap.py (BUILD_SPEC 10.2).

The two properties the spec asks for: sAP <= AP always, and the gap grows with
latency. We isolate them with a stationary scene (so only the streaming schedule
differs) and also show lag-induced mismatch with a fast-moving car.
"""

import numpy as np

from src import streaming_ap as sap


def test_constant_and_random_samplers():
    c = sap.constant_sampler(0.3)
    assert c(0) == 0.3 and c(99) == 0.3
    r = sap.make_latency_sampler([0.1, 0.2, 0.3], seed=0)
    assert all(r(k) in (0.1, 0.2, 0.3) for k in range(20))


def test_simulate_stream_constant_latency():
    # latency 0.25 s = 2.5 frames; n=6
    assert sap.simulate_stream(6, sap.constant_sampler(0.25), period=0.1) == \
        [-1, -1, -1, 0, 0, 2]


def test_simulate_stream_monotonic_and_bounded():
    src = sap.simulate_stream(12, sap.make_latency_sampler([0.07, 0.15], seed=1))
    prev = -1
    for i, s in enumerate(src):
        assert s <= i and s >= prev      # never from the future, never regresses
        prev = s


def _stationary_data(n=6):
    b = np.array([[10, 10, 50, 50]], dtype=float)
    gt_index, det_index = {}, {}
    for i in range(n):
        gt_index[("0000", i)] = (b, np.array([10.0]), np.zeros((0, 4)))
        det_index[("0000", i)] = (b, np.array([0.9]))
    return det_index, gt_index, {"0000": list(range(n))}


def test_streaming_le_offline_with_startup_penalty():
    det, gt, fl = _stationary_data(6)
    ap, s = sap.offline_and_streaming_ap(det, gt, fl, sap.constant_sampler(0.25))
    assert np.isclose(ap, 1.0)           # offline: every frame has its own output
    assert s <= ap
    assert np.isclose(s, 0.5)            # 3 of 6 frames have no finished output yet


def test_gap_grows_with_latency():
    det, gt, fl = _stationary_data(6)
    _, s_small = sap.offline_and_streaming_ap(det, gt, fl, sap.constant_sampler(0.05))
    _, s_mid = sap.offline_and_streaming_ap(det, gt, fl, sap.constant_sampler(0.25))
    _, s_big = sap.offline_and_streaming_ap(det, gt, fl, sap.constant_sampler(0.55))
    assert s_small > s_mid > s_big       # slower -> lower sAP
    assert np.isclose(s_big, 0.0)        # nothing finishes within the clip


def test_motion_lag_reduces_ap():
    # fast-moving car: a lagged detection no longer overlaps the current GT
    def box(i):
        return [i * 60.0, 0.0, i * 60.0 + 20.0, 40.0]
    gt_index, det_index = {}, {}
    for i in range(6):
        b = np.array([box(i)], dtype=float)
        gt_index[("0000", i)] = (b, np.array([10.0]), np.zeros((0, 4)))
        det_index[("0000", i)] = (b, np.array([0.9]))
    fl = {"0000": list(range(6))}
    ap, s = sap.offline_and_streaming_ap(det_index, gt_index, fl,
                                         sap.constant_sampler(0.25))
    assert np.isclose(ap, 1.0) and s < ap


def test_frame_lists_from_gt():
    gt = {("0000", 2): None, ("0000", 0): None, ("0001", 5): None}
    assert sap.frame_lists_from_gt(gt) == {"0000": [0, 2], "0001": [5]}
