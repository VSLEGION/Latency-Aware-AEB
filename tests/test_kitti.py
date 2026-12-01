"""Tests for the KITTI loader against a synthetic mini-dataset (BUILD_SPEC Step 2).

We cannot ship the real KITTI data (registration-gated, lives on HPC), so we
build a tiny fake dataset in the standard tracking layout and verify the loader's
classification, occlusion, range, calib, and drawing behavior end-to-end.
"""

import os

import numpy as np
from PIL import Image

from src import kitti


def _label_line(frame, tid, cls, occ, bbox, loc):
    # frame track_id type truncated occluded alpha x1 y1 x2 y2 h w l x y z ry
    x1, y1, x2, y2 = bbox
    x, y, z = loc
    return (f"{frame} {tid} {cls} 0.0 {occ} 0.0 "
            f"{x1} {y1} {x2} {y2} 1.5 1.6 4.0 {x} {y} {z} 0.0\n")


def build_synthetic_kitti(root, split="training"):
    img_d = os.path.join(root, "data_tracking_image_2", split, "image_02", "0000")
    lbl_d = os.path.join(root, "data_tracking_label_2", split, "label_02")
    cal_d = os.path.join(root, "data_tracking_calib", split, "calib")
    for d in (img_d, lbl_d, cal_d):
        os.makedirs(d, exist_ok=True)

    # two blank images
    for f in (0, 1):
        Image.new("RGB", (200, 60), (30, 30, 30)).save(
            os.path.join(img_d, f"{f:06d}.png"))

    lines = [
        # frame 0
        _label_line(0, 1, "Car", 0, (10, 10, 40, 40), (3.0, 1.5, 4.0)),    # range 5
        _label_line(0, 2, "Van", 1, (50, 10, 90, 45), (0.0, 1.5, 10.0)),   # range 10
        _label_line(0, 3, "Car", 2, (95, 10, 120, 40), (1.0, 1.5, 20.0)),  # occ2 -> ignore
        _label_line(0, 4, "Truck", 0, (120, 10, 180, 50), (0.0, 1.5, 15.0)),  # ignore
        _label_line(0, 5, "DontCare", 0, (0, 0, 10, 10), (0.0, 0.0, 0.0)),    # ignore
        _label_line(0, 6, "Pedestrian", 0, (5, 5, 12, 40), (2.0, 1.5, 6.0)),  # dropped
        # frame 1
        _label_line(1, 1, "Car", 0, (20, 10, 60, 45), (6.0, 1.5, 8.0)),    # range 10
        _label_line(1, 7, "Car", 3, (70, 10, 95, 40), (1.0, 1.5, 25.0)),   # occ3 -> ignore
    ]
    with open(os.path.join(lbl_d, "0000.txt"), "w") as fh:
        fh.writelines(lines)

    # KITTI-style calib: P2 as 3x4 row-major
    fx, fy, cx, cy = 721.5377, 721.5377, 609.5593, 172.854
    P2 = f"{fx} 0 {cx} 0 0 {fy} {cy} 0 0 0 1 0"
    with open(os.path.join(cal_d, "0000.txt"), "w") as fh:
        fh.write(f"P2: {P2}\n")
    return root


def test_sequence_listing_and_counts(tmp_path):
    root = build_synthetic_kitti(str(tmp_path))
    assert kitti.list_sequences(root) == ["0000"]

    c = kitti.sequence_counts(root, 0)
    assert c == {"seq": "0000", "frames": 2, "gt": 3, "car": 2, "van": 1, "ignore": 4}


def test_gt_classification_and_ranges(tmp_path):
    root = build_synthetic_kitti(str(tmp_path))
    fr0 = kitti.load_frame(root, 0, 0)

    # Only visible Car + Van are GT; Pedestrian dropped; the rest are ignore.
    assert sorted(fr0.gt_classes) == ["Car", "Van"]
    assert fr0.gt_boxes.shape == (2, 4)
    # ignore = occluded Car (occ2) + Truck + DontCare
    assert fr0.ignore_boxes.shape == (3, 4)

    # ranges: Car sqrt(3^2+4^2)=5, Van sqrt(0+10^2)=10
    ranges = sorted(fr0.gt_ranges.tolist())
    assert np.isclose(ranges[0], 5.0)
    assert np.isclose(ranges[1], 10.0)


def test_occluded_as_ignore_toggle(tmp_path):
    root = build_synthetic_kitti(str(tmp_path))
    labels = kitti.load_labels(root, 0, occluded_as_ignore=False)
    slot0 = labels[0]
    assert len(slot0["gt"]) == 2          # unchanged
    assert len(slot0["ignore"]) == 2      # only Truck + DontCare now


def test_calib_focal_length(tmp_path):
    root = build_synthetic_kitti(str(tmp_path))
    calib = kitti.load_calib(root, 0)
    assert calib["P2"].shape == (3, 4)
    assert np.isclose(float(calib["fx"]), 721.5377)
    assert np.isclose(float(calib["cy"]), 172.854)


def test_frame_image_path_exists(tmp_path):
    root = build_synthetic_kitti(str(tmp_path))
    fr = kitti.load_frame(root, 0, 1)
    assert os.path.exists(fr.image_path)
    # frame 1: one Car GT, one occ3 Car -> ignore
    assert fr.gt_classes == ["Car"]
    assert fr.ignore_boxes.shape == (1, 4)


def test_draw_frame_writes_png(tmp_path):
    root = build_synthetic_kitti(str(tmp_path))
    fr = kitti.load_frame(root, 0, 0)
    out = os.path.join(str(tmp_path), "check_gt_demo.png")
    kitti.draw_frame(fr, out)
    assert os.path.exists(out) and os.path.getsize(out) > 0
