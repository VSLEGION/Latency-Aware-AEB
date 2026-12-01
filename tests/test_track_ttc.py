"""Tests for track_ttc.py (BUILD_SPEC 10.4)."""

import numpy as np

from src import track_ttc as tt

F, CY = 721.5377, 172.854


def test_kalman_cv_tracks_constant_velocity():
    kf = tt.KalmanCV(dt=1.0, q=1.0, x0=0.0, r0=1.0)
    for t in range(1, 30):
        kf.predict()
        kf.update(float(t), r=0.5)       # measurements 1,2,3,... (rate 1)
    assert abs(kf.value - 29) < 1.0
    assert abs(kf.rate - 1.0) < 0.2


def test_weighted_range_fusion_and_fallback():
    d, var = tt.weighted_range(20.0, 2.0, 22.0, 1.0)
    assert np.isclose(d, (20 * 0.25 + 22 * 1.0) / 1.25)
    assert np.isclose(var, 1.0 / 1.25)
    # route (b) undefined -> route (a) alone
    d2, var2 = tt.weighted_range(20.0, 2.0, float("nan"), None)
    assert d2 == 20.0 and np.isclose(var2, 4.0)


def test_ttc_formulas():
    assert np.isclose(tt.ttc_from_range(10.0, -5.0), 2.0)
    assert tt.ttc_from_range(10.0, -0.1) is None     # not closing
    assert tt.ttc_from_range(10.0, 3.0) is None       # receding
    assert np.isclose(tt.ttc_from_looming(0.5), 2.0)
    assert tt.ttc_from_looming(0.0) is None
    assert tt.ttc_from_looming(-1.0) is None


def test_gt_ttc_series():
    ranges = [30 - i for i in range(5)]   # 30,29,28,27,26 ; rate -10 m/s at dt=0.1
    ttc = tt.gt_ttc_series(ranges, dt=0.1)
    assert ttc[0] is None
    assert np.isclose(ttc[1], 29 / 10.0)
    assert np.isclose(ttc[4], 26 / 10.0)


def _approaching_track(speed=10.0, dt=0.1, n=25, d0=30.0):
    true_d = [d0 - speed * dt * i for i in range(n)]
    boxes = []
    for d in true_d:
        h = F * 1.5 / d
        yb = CY + F * 1.65 / d
        yt = yb - h
        boxes.append(np.array([600 - h * 0.4, yt, 600 + h * 0.4, yb]))
    return true_d, boxes


def test_estimate_track_ttc_recovers_gt():
    true_d, boxes = _approaching_track()
    kf_ttc, loom_ttc, rng = tt.estimate_track_ttc(boxes, F, CY, std_by_bin={})
    gt = tt.gt_ttc_series(true_d)

    def med_rel(est):
        rel = [abs(est[i] - gt[i]) / gt[i]
               for i in range(8, len(gt)) if est[i] is not None and gt[i] is not None]
        return float(np.median(rel))

    kf_err, loom_err = med_rel(kf_ttc), med_rel(loom_ttc)
    # both recover GT TTC; the range-based KF is the more accurate method, and
    # the range-free looming check is close behind (the expected 10.4 finding)
    assert kf_err < 0.1
    assert loom_err < 0.35
    assert kf_err < loom_err
    # KF range should track the true range closely once converged
    assert abs(rng[-1] - true_d[-1]) < 2.0


def test_abs_errors_filters_far_and_missing():
    est = [1.0, 2.0, None, 4.0]
    gt = [1.2, None, 3.0, 4.5]
    far = [10.0, 10.0, 10.0, 40.0]       # last one beyond near_m=30
    errs = tt.abs_errors(est, gt, max_gt_range=far, near_m=30.0)
    assert np.isclose(errs, [abs(1.0 - 1.2)]).all()   # only index 0 qualifies
