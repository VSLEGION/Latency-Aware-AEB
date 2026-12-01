"""range_routes.py — three monocular range estimators (BUILD_SPEC 10.3).

For every matched detection (a detection that is a true positive against a GT
car), estimate the range three independent ways and compare to the GT range:

    (a) Box height     d = f * H / h_px,            H = 1.5 m (car height)
    (b) Ground contact d = f * h_cam / (y_bottom - c_y),  h_cam = 1.65 m (KITTI)
    (c) Depth network  median metric depth in the box   (optional; needs a model)

Output: error vs GT range per 10 m bin (median & p95 abs error) -> range_error.csv,
plus a consistency check flagging detections where routes (a) and (b) disagree by
> 20%. The p95 error per bin is saved and reused by 10.5 as a safety margin.

Routes (a) and (b) are pure geometry (no model, no GPU), so the whole module is
model-agnostic: we pool matched detections across all configs to characterize
each route's inherent accuracy.
"""

from __future__ import annotations

import argparse
import csv
import glob
import os
from typing import Dict, List, Optional, Tuple

import numpy as np

from src import kitti, metrics

CAR_HEIGHT_M = 1.5
CAM_HEIGHT_M = 1.65
RANGE_BIN_M = 10.0
RANGE_MAX_M = 80.0
DISAGREE_FRAC = 0.20


# --- pure range routes ------------------------------------------------------
def range_box_height(f: float, box, car_h: float = CAR_HEIGHT_M) -> float:
    """(a) d = f * H / h_px."""
    h_px = max(float(box[3]) - float(box[1]), 1e-6)
    return f * car_h / h_px


def range_ground_contact(f: float, y_bottom: float, c_y: float,
                         h_cam: float = CAM_HEIGHT_M) -> float:
    """(b) d = f * h_cam / (y_bottom - c_y). NaN if the box bottom is at/above
    the horizon (y_bottom <= c_y), where the model is undefined."""
    denom = float(y_bottom) - float(c_y)
    if denom <= 1e-6:
        return float("nan")
    return f * h_cam / denom


# --- matching ---------------------------------------------------------------
def matched_pairs(det_boxes, det_scores, gt_boxes, gt_ranges, ignore_boxes,
                  iou_thr: float = metrics.IOU_THR) -> List[Tuple[np.ndarray, float]]:
    """Return [(det_box, gt_range)] for each true-positive detection."""
    labels, _, det_gt = metrics.match_frame(
        det_boxes, det_scores, gt_boxes, ignore_boxes, iou_thr, return_gt_idx=True)
    out = []
    for di, lab in enumerate(labels):
        if lab == "tp":
            out.append((np.asarray(det_boxes[di], dtype=float),
                        float(gt_ranges[det_gt[di]])))
    return out


# --- binning / aggregation --------------------------------------------------
def range_bins(bin_m: float = RANGE_BIN_M, max_m: float = RANGE_MAX_M):
    edges = np.arange(0.0, max_m + bin_m, bin_m)
    centers = (edges[:-1] + edges[1:]) / 2.0
    return edges, centers


def aggregate_errors(errors_by_bin: Dict[int, List[float]], centers) -> List[dict]:
    """median & p95 abs error per bin from a {bin_idx: [abs errors]} map."""
    rows = []
    for bi, center in enumerate(centers):
        errs = np.asarray(errors_by_bin.get(bi, []), dtype=float)
        errs = errs[~np.isnan(errs)]
        if errs.size == 0:
            rows.append({"bin_center": center, "n": 0,
                         "median_abs_err": np.nan, "p95_abs_err": np.nan})
        else:
            rows.append({"bin_center": center, "n": int(errs.size),
                         "median_abs_err": float(np.median(errs)),
                         "p95_abs_err": float(np.percentile(errs, 95))})
    return rows


# --- collection over the dataset --------------------------------------------
def collect_route_errors(det_paths: List[str], gt_index, calib_by_seq,
                         iou_thr: float = metrics.IOU_THR):
    """Pool matched detections across all configs; return per-route per-bin
    abs-error lists and the consistency fraction between routes (a) and (b)."""
    _, centers = range_bins()
    nbins = len(centers)
    err = {"box_height": {i: [] for i in range(nbins)},
           "ground_contact": {i: [] for i in range(nbins)}}
    n_pairs = 0
    n_disagree = 0

    for path in det_paths:
        det_index = metrics.load_detections(path)
        for (seq, frame), (boxes, scores) in det_index.items():
            gtb, gtr, ign = gt_index.get(
                (seq, frame), (np.zeros((0, 4)), np.zeros((0,)), np.zeros((0, 4))))
            if len(gtb) == 0:
                continue
            f, c_y = calib_by_seq.get(seq, (None, None))
            if f is None:
                continue
            for det_box, gt_rng in matched_pairs(boxes, scores, gtb, gtr, ign, iou_thr):
                bi = int(gt_rng // RANGE_BIN_M)
                if not (0 <= bi < nbins):
                    continue
                da = range_box_height(f, det_box)
                db = range_ground_contact(f, det_box[3], c_y)
                err["box_height"][bi].append(abs(da - gt_rng))
                if not np.isnan(db):
                    err["ground_contact"][bi].append(abs(db - gt_rng))
                    n_pairs += 1
                    mean_d = (da + db) / 2.0
                    if mean_d > 0 and abs(da - db) / mean_d > DISAGREE_FRAC:
                        n_disagree += 1
    frac_disagree = (n_disagree / n_pairs) if n_pairs else 0.0
    return err, centers, n_pairs, frac_disagree


def load_p95_margin(range_error_csv: str, route: str = "box_height") -> Dict[float, float]:
    """For 10.5: {bin_center: p95_abs_err} for a given route (NaN -> skipped)."""
    out = {}
    if not os.path.exists(range_error_csv):
        return out
    with open(range_error_csv, newline="") as fh:
        for r in csv.DictReader(fh):
            if r["route"] != route or r["p95_abs_err"] in ("", "nan"):
                continue
            out[float(r["bin_center"])] = float(r["p95_abs_err"])
    return out


# --- CLI --------------------------------------------------------------------
def _load_cfg(path):
    try:
        import yaml
    except Exception:
        return {}
    if not os.path.exists(path):
        return {}
    with open(path) as fh:
        return yaml.safe_load(fh) or {}


def build_calib_by_seq(data_root, sequences) -> Dict[str, Tuple[float, float]]:
    out = {}
    for seq in sequences:
        try:
            cal = kitti.load_calib(data_root, seq)
            out[kitti._seq_str(seq)] = (float(cal["fx"]), float(cal["cy"]))
        except (FileNotFoundError, KeyError):
            continue
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description="Monocular range routes (Phase B 10.3).")
    ap.add_argument("--config", default="configs/exp.yaml")
    ap.add_argument("--data-root", default=None)
    ap.add_argument("--detections-dir", default="results/detections")
    ap.add_argument("--out", default="results/range_error.csv")
    ap.add_argument("--consistency-out", default="results/range_consistency.csv")
    args = ap.parse_args(argv)

    cfg = _load_cfg(args.config)
    data_root = args.data_root or cfg.get("paths", {}).get("data_root")
    sequences = cfg.get("sequences") or kitti.list_sequences(data_root)
    gt_index = metrics.build_gt_index(data_root, sequences)
    calib_by_seq = build_calib_by_seq(data_root, sequences)

    det_paths = sorted(glob.glob(os.path.join(args.detections_dir, "*.csv")))
    err, centers, n_pairs, frac = collect_route_errors(det_paths, gt_index, calib_by_seq)

    edges, _ = range_bins()
    rows = []
    for route in ("box_height", "ground_contact"):
        for r in aggregate_errors(err[route], centers):
            lo = r["bin_center"] - RANGE_BIN_M / 2
            rows.append([route, lo, lo + RANGE_BIN_M, r["bin_center"], r["n"],
                         "" if np.isnan(r["median_abs_err"]) else round(r["median_abs_err"], 3),
                         "" if np.isnan(r["p95_abs_err"]) else round(r["p95_abs_err"], 3)])

    os.makedirs(os.path.dirname(os.path.abspath(args.out)) or ".", exist_ok=True)
    with open(args.out, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["route", "bin_lo", "bin_hi", "bin_center", "n",
                    "median_abs_err", "p95_abs_err"])
        w.writerows(rows)
    with open(args.consistency_out, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["n_pairs", "frac_disagree_gt20pct"])
        w.writerow([n_pairs, round(frac, 4)])

    print(f"wrote {args.out} and {args.consistency_out}")
    print(f"routes (a),(b) disagree >20% on {frac*100:.1f}% of {n_pairs} pairs")


if __name__ == "__main__":
    main()
