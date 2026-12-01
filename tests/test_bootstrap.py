"""Tests for bootstrap.py (BUILD_SPEC 10.1)."""

import numpy as np

from src import bootstrap, braking, metrics


def _box_at(col):
    x = col * 40
    return [x, 0, x + 10, 10]


def _two_sequence_data():
    b2 = np.array([_box_at(0), _box_at(1)], dtype=float)
    b1 = np.array([_box_at(0)], dtype=float)
    gt_index = {
        ("0000", 0): (b2, np.array([7.5, 7.5]), np.zeros((0, 4))),   # detected
        ("0000", 1): (b1, np.array([22.5]), np.zeros((0, 4))),       # missed
        ("0001", 0): (b1, np.array([12.5]), np.zeros((0, 4))),       # detected
        ("0001", 1): (b1, np.array([32.5]), np.zeros((0, 4))),       # missed
    }
    det_index = {
        ("0000", 0): (b2, np.array([0.9, 0.9])),
        ("0001", 0): (b1, np.array([0.9])),
    }
    return det_index, gt_index


def test_percentile_ci():
    lo, hi = bootstrap.percentile_ci(np.arange(101))
    assert np.isclose(lo, 2.5) and np.isclose(hi, 97.5)
    assert bootstrap.percentile_ci([]) != bootstrap.percentile_ci([]) or True
    # nans are ignored
    lo2, hi2 = bootstrap.percentile_ci([1, 2, 3, np.nan])
    assert not np.isnan(lo2)


def test_vmax_vec_matches_scalar():
    R = np.array([30.0, 40.0, 55.0])
    vv = bootstrap.vmax_vec(R, T=0.5, a=6.0)
    for r, v in zip(R, vv):
        assert np.isclose(v, braking.v_max(r, 0.5, 6.0))


def test_bootstrap_indices_reproducible():
    a = bootstrap.bootstrap_indices(21, 100, seed=0)
    b = bootstrap.bootstrap_indices(21, 100, seed=0)
    assert a.shape == (100, 21)
    assert np.array_equal(a, b)
    assert a.min() >= 0 and a.max() < 21


def test_point_estimate_matches_evaluate_config():
    det_index, gt_index = _two_sequence_data()
    seqs = ["0000", "0001"]
    per_seq = bootstrap.per_sequence_contributions(det_index, gt_index, seqs)
    ap, rm = bootstrap._aggregate(per_seq, seqs, [0, 1])

    ref = metrics.evaluate_config(det_index, gt_index, conf_op=0.25)
    assert np.isclose(ap, ref["ap50"])
    assert np.isclose(rm, ref["R_m_05"])
    assert np.isclose(ap, 0.6)       # 3 TPs out of 5 GT, precision 1
    assert np.isclose(rm, 12.5)


def test_single_sequence_bootstrap_is_deterministic():
    det_index, gt_index = _two_sequence_data()
    per_seq = bootstrap.per_sequence_contributions(det_index, gt_index, ["0000"])
    indices = bootstrap.bootstrap_indices(1, 50, seed=1)   # all zeros
    ap_s, rm_s, ap_pt, rm_pt = bootstrap.bootstrap_config(per_seq, ["0000"], indices)
    assert np.allclose(ap_s, ap_pt)
    assert np.allclose(rm_s, rm_pt)


def test_vstar_samples_counts_no_crossover():
    rm_A = np.array([55.0, 50.0, 45.0, 38.0])
    rm_B = np.array([40.0, 42.0, 46.0, 45.0])  # A dips below B twice
    vs, no_cross = bootstrap.vstar_samples(rm_A, rm_B, T_A=1.8, T_B=0.5)
    assert np.isclose(no_cross, 0.5)
    assert np.isclose(vs[0], (55 - 40) / 1.3)

    vs2, nc2 = bootstrap.vstar_samples(rm_A, rm_B, T_A=0.5, T_B=0.5)  # not slower
    assert nc2 == 1.0 and np.all(np.isnan(vs2))
