"""Tests for range_routes.py (BUILD_SPEC 10.3)."""

import csv
import os

import numpy as np

from src import metrics, range_routes as rr

F = 721.5377
CY = 172.854


def test_range_box_height():
    # d = f * 1.5 / h_px ; h_px=100 -> 10.82 m
    assert np.isclose(rr.range_box_height(F, [0, 0, 0, 100]), F * 1.5 / 100)


def test_range_ground_contact_value_and_nan():
    # d = f * 1.65 / (y_bottom - c_y) ; denom=100 -> 11.9 m
    assert np.isclose(rr.range_ground_contact(F, CY + 100, CY), F * 1.65 / 100)
    # box bottom at/above horizon -> undefined
    assert np.isnan(rr.range_ground_contact(F, CY, CY))
    assert np.isnan(rr.range_ground_contact(F, CY - 5, CY))


def test_match_frame_returns_gt_idx():
    gt = np.array([[0, 0, 10, 10], [20, 20, 30, 30]])
    det = np.array([[0, 0, 10, 10], [20, 20, 29, 29]])
    score = np.array([0.9, 0.8])
    labels, gtm, det_gt = metrics.match_frame(det, score, gt, np.zeros((0, 4)),
                                              return_gt_idx=True)
    assert list(labels) == ["tp", "tp"]
    assert det_gt.tolist() == [0, 1]
    # backward compatible 2-tuple when flag omitted
    assert len(metrics.match_frame(det, score, gt, np.zeros((0, 4)))) == 2


def test_matched_pairs_carries_gt_range():
    gt = np.array([[0, 0, 10, 10], [20, 20, 30, 30]], dtype=float)
    ranges = np.array([5.0, 10.0])
    det = gt.copy()
    pairs = rr.matched_pairs(det, np.array([0.9, 0.8]), gt, ranges, np.zeros((0, 4)))
    got = sorted(r for _, r in pairs)
    assert got == [5.0, 10.0]


def test_box_height_recovers_perfect_box():
    # a box whose height exactly encodes range 20 -> ~0 error
    r = 20.0
    h_px = F * 1.5 / r
    box = [100, 180 - h_px, 160, 180]
    assert np.isclose(rr.range_box_height(F, box), r)


def test_aggregate_errors():
    _, centers = rr.range_bins()
    errs = {0: [1.0, 2.0, 3.0], 1: []}
    rows = rr.aggregate_errors(errs, centers)
    assert rows[0]["n"] == 3 and np.isclose(rows[0]["median_abs_err"], 2.0)
    assert rows[1]["n"] == 0 and np.isnan(rows[1]["median_abs_err"])


def _write_dets(path, rows):
    with open(path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["seq", "frame", "x1", "y1", "x2", "y2", "score", "cls"])
        for r in rows:
            w.writerow(r)


def test_collect_route_errors_and_consistency(tmp_path):
    r = 20.0
    h_px = F * 1.5 / r
    box = [100.0, 180 - h_px, 160.0, 180.0]
    gt_index = {("0000", 0): (np.array([box]), np.array([r]), np.zeros((0, 4)))}
    calib = {"0000": (F, CY)}
    det_path = str(tmp_path / "yolo11n_fp32.csv")
    _write_dets(det_path, [["0000", 0, *[round(v, 2) for v in box], 0.9, 2]])

    err, centers, n_pairs, frac = rr.collect_route_errors([det_path], gt_index, calib)
    bi = int(r // rr.RANGE_BIN_M)              # bin index 2 (range 20)
    # box-height route recovers range -> ~0 error in that bin
    assert len(err["box_height"][bi]) == 1
    assert err["box_height"][bi][0] < 0.5
    assert n_pairs == 1
    assert 0.0 <= frac <= 1.0


def test_load_p95_margin(tmp_path):
    p = str(tmp_path / "range_error.csv")
    with open(p, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["route", "bin_lo", "bin_hi", "bin_center", "n",
                    "median_abs_err", "p95_abs_err"])
        w.writerow(["box_height", 10, 20, 15.0, 50, 1.2, 4.5])
        w.writerow(["box_height", 20, 30, 25.0, 30, 2.1, 8.0])
        w.writerow(["ground_contact", 10, 20, 15.0, 40, 3.0, 11.0])
    margin = rr.load_p95_margin(p, "box_height")
    assert margin == {15.0: 4.5, 25.0: 8.0}
