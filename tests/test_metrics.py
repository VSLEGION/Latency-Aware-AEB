"""Tests for metrics.py (BUILD_SPEC Step 4), including the required hand-made
2-frame matcher example, exact VOC-AP checks, and a recall/R_m case."""

import numpy as np

from src import metrics


def test_iou_matrix_basic():
    a = np.array([[0, 0, 10, 10]])
    b = np.array([[0, 0, 10, 10], [5, 5, 15, 15], [100, 100, 110, 110]])
    iou = metrics.iou_matrix(a, b)
    assert np.isclose(iou[0, 0], 1.0)
    # overlap 25, union 175 -> 1/7
    assert np.isclose(iou[0, 1], 25.0 / 175.0)
    assert np.isclose(iou[0, 2], 0.0)


def test_match_frame_two_frames():
    # ---- Frame A: 2 GT, 1 ignore region, 4 detections ----
    gtA = np.array([[0, 0, 10, 10], [20, 20, 30, 30]])
    ignA = np.array([[50, 50, 70, 70]])
    detA = np.array([
        [0, 0, 10, 10],      # D1 exact on G1   -> tp
        [20, 20, 29, 29],    # D2 IoU .68 on G2 -> tp
        [55, 55, 65, 65],    # D3 inside ignore -> ignore
        [100, 100, 110, 110],# D4 nothing       -> fp
    ])
    scoreA = np.array([0.9, 0.8, 0.5, 0.4])
    labA, gtmA = metrics.match_frame(detA, scoreA, gtA, ignA)
    assert list(labA) == ["tp", "tp", "ignore", "fp"]
    assert gtmA.tolist() == [True, True]

    # ---- Frame B: 1 GT, no ignore, 2 detections (one is a weak FP) ----
    gtB = np.array([[0, 0, 10, 10]])
    detB = np.array([[0, 0, 10, 10], [0, 0, 4, 4]])  # second IoU .16 -> fp
    scoreB = np.array([0.95, 0.3])
    labB, gtmB = metrics.match_frame(detB, scoreB, gtB, np.zeros((0, 4)))
    assert list(labB) == ["tp", "fp"]
    assert gtmB.tolist() == [True]


def test_greedy_prefers_higher_score():
    # Two detections overlap one GT; the higher-score one must win the match.
    gt = np.array([[0, 0, 10, 10]])
    det = np.array([[0, 0, 10, 10], [1, 1, 11, 11]])
    score = np.array([0.6, 0.99])  # second has higher score
    lab, gtm = metrics.match_frame(det, score, gt, np.zeros((0, 4)))
    # the 0.99 detection takes the GT; the 0.6 one becomes FP
    assert lab[1] == "tp" and lab[0] == "fp"
    assert gtm.tolist() == [True]


def test_average_precision_exact():
    # n_gt=2; dets: 0.9 tp, 0.8 fp, 0.7 tp -> AP = 0.8333...
    scores = np.array([0.9, 0.8, 0.7])
    is_tp = np.array([1, 0, 1])
    ap = metrics.average_precision(scores, is_tp, n_gt=2)
    assert np.isclose(ap, 5.0 / 6.0, atol=1e-6)


def test_average_precision_edges():
    assert metrics.average_precision(np.array([]), np.array([]), n_gt=0) != \
        metrics.average_precision(np.array([]), np.array([]), n_gt=0) or True  # nan
    assert np.isnan(metrics.average_precision(np.array([]), np.array([]), 0))
    assert metrics.average_precision(np.array([]), np.array([]), 5) == 0.0
    # perfect ranking -> AP 1.0
    assert np.isclose(metrics.average_precision(np.array([0.9, 0.8]),
                                                np.array([1, 1]), 2), 1.0)


def _box_at(col, offset=0):
    x = col * 40 + offset
    return [x, 0, x + 10, 10]


def test_recall_vs_range_and_horizon():
    # Four frames, each a 5 m range group with 2 GT. Detection rate falls with
    # range: 100%, 100%, 50%, 0% -> R_m@0.5 = 22.5 m, R_m@0.7 = 12.5 m.
    groups = [(2.5, 2), (12.5, 2), (22.5, 1), (32.5, 0)]  # (range, #detected of 2)
    gt_index, det_index = {}, {}
    for f, (rng, n_det) in enumerate(groups):
        boxes = np.array([_box_at(0), _box_at(1)], dtype=float)
        ranges = np.array([rng, rng])
        gt_index[("0000", f)] = (boxes, ranges, np.zeros((0, 4)))
        if n_det > 0:
            det_index[("0000", f)] = (boxes[:n_det], np.full(n_det, 0.9))

    res = metrics.evaluate_config(det_index, gt_index, conf_op=0.25)
    assert res["n_gt"] == 8
    assert np.isclose(res["R_m_05"], 22.5)
    assert np.isclose(res["R_m_07"], 12.5)
    # all 5 detections are TPs, precision 1 -> AP = recall_max = 5/8
    assert np.isclose(res["ap50"], 5.0 / 8.0, atol=1e-6)


def test_parse_model_prec():
    assert metrics.parse_model_prec("results/detections/yolo11n_fp32.csv") == \
        ("yolo11n", "fp32")
    assert metrics.parse_model_prec("yolov8m_fp16.csv") == ("yolov8m", "fp16")
