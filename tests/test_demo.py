"""Tests for demo.py (BUILD_SPEC Step 8): range/BRAKE/lag helpers + a synthetic
side-by-side render to a real MP4."""

import csv
import os

import numpy as np

from src import demo
from tests.test_kitti import build_synthetic_kitti


def test_estimate_range():
    # d = f * 1.5 / h_px ; f=721.5377, h_px=100 -> 10.82 m
    r = demo.estimate_range(721.5377, [0, 0, 0, 100])
    assert np.isclose(r, 721.5377 * 1.5 / 100)


def test_latency_lag_frames():
    assert demo.latency_lag_frames(0.6) == 6       # 600 ms / 100 ms
    assert demo.latency_lag_frames(0.12) == 1
    assert demo.latency_lag_frames(0.0) == 0


def test_should_brake():
    assert demo.should_brake(30.0, 40.0) is True
    assert demo.should_brake(50.0, 40.0) is False
    assert demo.should_brake(None, 40.0) is False


def test_nearest_threat_picks_closest_and_filters_tiny():
    boxes = np.array([[0, 0, 0, 100],   # h=100 -> ~10.8 m
                      [0, 0, 0, 50],     # h=50  -> ~21.6 m
                      [0, 0, 0, 2]])     # h=2 (too small) -> filtered
    r = demo.nearest_threat(721.5377, boxes)
    assert np.isclose(r, demo.estimate_range(721.5377, [0, 0, 0, 100]))
    assert demo.nearest_threat(721.5377, np.zeros((0, 4))) is None


def test_draw_and_compose_shapes():
    img = np.zeros((60, 200, 3), dtype=np.uint8)
    panel = demo.draw_panel(img, [[10, 10, 40, 40]], [12.0], 25.0, 40.0,
                            True, "FAST: yolo11n_fp32", 12.0)
    assert panel.shape == img.shape
    combined = demo.compose_side_by_side(panel, panel)
    assert combined.shape[0] == 60
    assert combined.shape[1] == 200 * 2 + 4   # two panels + separator


def test_load_latency_delay(tmp_path):
    p = str(tmp_path / "latency.csv")
    with open(p, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["timestamp", "hardware", "device_name", "model", "prec",
                    "imgsz", "n", "p50_ms", "p99_ms", "mean_ms", "min_ms", "std_ms"])
        w.writerow(["t", "cpu4_embedded_proxy", "d", "yolo11m", "fp32", 1280,
                    500, 500, 600, 550, 499, 9])
    T, p99 = demo.load_latency_delay(p, "cpu4_embedded_proxy", "yolo11m", "fp32")
    assert np.isclose(p99, 0.6)
    assert np.isclose(T, 1.8)                 # 0.6 + t_drop(0.5)=0.8 + 0.4
    # missing row -> defaults
    assert demo.load_latency_delay(p, "x", "y", "z") == (0.4, 0.0)


def _write_dets(path, seq, rows):
    with open(path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["seq", "frame", "x1", "y1", "x2", "y2", "score", "cls"])
        for fr, box in rows:
            w.writerow([seq, fr, *box, 0.9, 2])


def test_render_demo_writes_mp4(tmp_path):
    root = build_synthetic_kitti(str(tmp_path / "kitti"))
    det_dir = str(tmp_path / "det")
    os.makedirs(det_dir, exist_ok=True)
    _write_dets(os.path.join(det_dir, "yolo11n_fp32.csv"), "0000",
                [(0, [10, 10, 40, 40]), (1, [20, 10, 60, 45])])
    _write_dets(os.path.join(det_dir, "yolo11m_fp32.csv"), "0000",
                [(0, [50, 10, 90, 45]), (1, [20, 10, 60, 45])])

    out = str(tmp_path / "demo.mp4")
    path, n = demo.render_demo(
        root, 0, "yolo11n_fp32", "yolo11m_fp32", det_dir, out,
        latency_csv=None, speed=25.0, fps=10, max_frames=10)
    assert n == 2                              # two frames in synthetic KITTI
    assert os.path.exists(path) and os.path.getsize(path) > 0
