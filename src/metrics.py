"""metrics.py — accuracy and detection horizon (BUILD_SPEC Step 4).

Turns raw detections (from detect.py) plus KITTI ground truth (from kitti.py)
into the two numbers the braking analysis needs per config:

    AP50  : VOC all-point average precision at IoU >= 0.5  -> results/ap.csv
    R_m   : detection horizon = farthest 5 m range bin where recall >= 0.5
            (also reported at 0.7 as a sensitivity check)   -> results/ap.csv
    recall-vs-range curve at the operating threshold conf=0.25
                                                            -> results/recall_range.csv

Matching (per frame):
    - Greedy by descending score. Each detection takes the highest-IoU unmatched
      GT with IoU >= 0.5 -> true positive. GT can be matched once.
    - A leftover detection that falls mostly inside an IGNORE region
      (intersection-over-detection-area >= 0.5) is dropped: neither TP nor FP.
      (IoA, not IoU, because DontCare/ignore regions are large and irregular.)
    - Any other leftover detection is a false positive.
Matching is class-agnostic: a COCO car/bus/truck may match a KITTI Car/Van.
"""

from __future__ import annotations

import csv
import glob
import os
from typing import Dict, List, Optional, Tuple

import numpy as np

from src import kitti

RANGE_BIN_M = 5.0
RANGE_MAX_M = 80.0
CONF_OP = 0.25
IOU_THR = 0.5
IGNORE_IOA_THR = 0.5


# --- geometry ---------------------------------------------------------------
def iou_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Pairwise IoU between boxes a (N,4) and b (M,4) -> (N,M)."""
    a = np.asarray(a, dtype=float).reshape(-1, 4)
    b = np.asarray(b, dtype=float).reshape(-1, 4)
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)))
    area_a = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    area_b = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    lt = np.maximum(a[:, None, :2], b[None, :, :2])
    rb = np.minimum(a[:, None, 2:], b[None, :, 2:])
    wh = np.clip(rb - lt, 0, None)
    inter = wh[..., 0] * wh[..., 1]
    union = area_a[:, None] + area_b[None, :] - inter
    return np.where(union > 0, inter / union, 0.0)


def ioa_matrix(dets: np.ndarray, ign: np.ndarray) -> np.ndarray:
    """Intersection-over-detection-area between dets (N,4) and ignore (M,4)."""
    dets = np.asarray(dets, dtype=float).reshape(-1, 4)
    ign = np.asarray(ign, dtype=float).reshape(-1, 4)
    if len(dets) == 0 or len(ign) == 0:
        return np.zeros((len(dets), len(ign)))
    area_d = np.maximum((dets[:, 2] - dets[:, 0]) * (dets[:, 3] - dets[:, 1]), 1e-9)
    lt = np.maximum(dets[:, None, :2], ign[None, :, :2])
    rb = np.minimum(dets[:, None, 2:], ign[None, :, 2:])
    wh = np.clip(rb - lt, 0, None)
    inter = wh[..., 0] * wh[..., 1]
    return inter / area_d[:, None]


# --- matching ---------------------------------------------------------------
def match_frame(
    det_boxes: np.ndarray,
    det_scores: np.ndarray,
    gt_boxes: np.ndarray,
    ignore_boxes: np.ndarray,
    iou_thr: float = IOU_THR,
    ignore_ioa_thr: float = IGNORE_IOA_THR,
    return_gt_idx: bool = False,
):
    """Greedy match for one frame.

    Returns:
        det_label : (Nd,) array of "tp" / "fp" / "ignore"
        gt_matched: (Ng,) bool array, True where a GT was matched by some TP
    If return_gt_idx is True, also returns det_gt: (Nd,) int array giving, for
    each TP detection, the index of the GT it matched (-1 otherwise). This lets
    callers (e.g. range_routes.py) pair a detection with its GT's range.
    """
    det_boxes = np.asarray(det_boxes, dtype=float).reshape(-1, 4)
    det_scores = np.asarray(det_scores, dtype=float).reshape(-1)
    gt_boxes = np.asarray(gt_boxes, dtype=float).reshape(-1, 4)
    ignore_boxes = np.asarray(ignore_boxes, dtype=float).reshape(-1, 4)

    Nd, Ng = len(det_boxes), len(gt_boxes)
    det_label = np.array(["fp"] * Nd, dtype=object)
    gt_matched = np.zeros(Ng, dtype=bool)
    det_gt = np.full(Nd, -1, dtype=int)
    if Nd == 0:
        return (det_label, gt_matched, det_gt) if return_gt_idx else (det_label, gt_matched)

    ious = iou_matrix(det_boxes, gt_boxes) if Ng else np.zeros((Nd, 0))
    ioas = ioa_matrix(det_boxes, ignore_boxes) if len(ignore_boxes) else np.zeros((Nd, 0))
    order = np.argsort(-det_scores, kind="stable")

    for di in order:
        matched = False
        if Ng:
            best_iou, best_g = iou_thr, -1
            row = ious[di]
            for g in range(Ng):
                if not gt_matched[g] and row[g] >= best_iou:
                    best_iou, best_g = row[g], g
            if best_g >= 0:
                det_label[di] = "tp"
                gt_matched[best_g] = True
                det_gt[di] = best_g
                matched = True
        if not matched:
            if ioas.shape[1] and ioas[di].max() >= ignore_ioa_thr:
                det_label[di] = "ignore"
            else:
                det_label[di] = "fp"
    return (det_label, gt_matched, det_gt) if return_gt_idx else (det_label, gt_matched)


# --- average precision (VOC all-point) --------------------------------------
def voc_ap(recall: np.ndarray, precision: np.ndarray) -> float:
    """All-point interpolated AP (Pascal VOC 2010+)."""
    mrec = np.concatenate(([0.0], recall, [1.0]))
    mpre = np.concatenate(([0.0], precision, [0.0]))
    for i in range(mpre.size - 1, 0, -1):
        mpre[i - 1] = max(mpre[i - 1], mpre[i])
    idx = np.where(mrec[1:] != mrec[:-1])[0]
    return float(np.sum((mrec[idx + 1] - mrec[idx]) * mpre[idx + 1]))


def average_precision(scores: np.ndarray, is_tp: np.ndarray, n_gt: int) -> float:
    """AP from per-detection scores and TP flags (ignored dets already removed)."""
    if n_gt == 0:
        return float("nan")
    if len(scores) == 0:
        return 0.0
    scores = np.asarray(scores, dtype=float)
    is_tp = np.asarray(is_tp, dtype=float)
    order = np.argsort(-scores, kind="stable")
    tp = is_tp[order]
    fp = 1.0 - tp
    ctp = np.cumsum(tp)
    cfp = np.cumsum(fp)
    recall = ctp / n_gt
    precision = ctp / np.maximum(ctp + cfp, 1e-12)
    return voc_ap(recall, precision)


# --- range binning ----------------------------------------------------------
def range_bins(bin_m: float = RANGE_BIN_M, max_m: float = RANGE_MAX_M):
    edges = np.arange(0.0, max_m + bin_m, bin_m)
    centers = (edges[:-1] + edges[1:]) / 2.0
    return edges, centers


def detection_horizon(centers: np.ndarray, recall: np.ndarray,
                      n_gt: np.ndarray, thr: float = 0.5) -> float:
    """Farthest bin center with recall >= thr (and at least one GT in the bin)."""
    ok = (recall >= thr) & (n_gt > 0)
    if not np.any(ok):
        return 0.0
    return float(centers[np.where(ok)[0].max()])


# --- data loading -----------------------------------------------------------
def load_detections(path: str) -> Dict[Tuple[str, int], Tuple[np.ndarray, np.ndarray]]:
    """Read a detections CSV into {(seq, frame): (boxes Nx4, scores N)}."""
    by_frame: Dict[Tuple[str, int], List[Tuple[list, float]]] = {}
    with open(path, "r", newline="") as fh:
        for r in csv.DictReader(fh):
            key = (r["seq"], int(r["frame"]))
            box = [float(r["x1"]), float(r["y1"]), float(r["x2"]), float(r["y2"])]
            by_frame.setdefault(key, []).append((box, float(r["score"])))
    out = {}
    for key, items in by_frame.items():
        boxes = np.array([b for b, _ in items], dtype=float)
        scores = np.array([s for _, s in items], dtype=float)
        out[key] = (boxes, scores)
    return out


def build_gt_index(data_root: str, sequences, split: str = "training"):
    """{(seq, frame): (gt_boxes, gt_ranges, ignore_boxes)} for all labeled frames."""
    index = {}
    for seq in sequences:
        labels = kitti.load_labels(data_root, seq, split)
        for frame in labels:
            fr = kitti.load_frame(data_root, seq, frame, split, labels=labels)
            index[(fr.seq, fr.frame)] = (fr.gt_boxes, fr.gt_ranges, fr.ignore_boxes)
    return index


# --- the per-config evaluation ----------------------------------------------
def evaluate_config(
    det_index: Dict[Tuple[str, int], Tuple[np.ndarray, np.ndarray]],
    gt_index: Dict[Tuple[str, int], Tuple[np.ndarray, np.ndarray, np.ndarray]],
    conf_op: float = CONF_OP,
    iou_thr: float = IOU_THR,
) -> dict:
    """Compute AP50, recall-vs-range, and R_m for one config."""
    edges, centers = range_bins()
    nbins = len(centers)

    # ---- AP50 over all detections (full score sweep) ----
    all_scores: List[float] = []
    all_tp: List[float] = []
    n_gt_total = sum(len(g[0]) for g in gt_index.values())

    for key, (boxes, scores) in det_index.items():
        gt_boxes, _, ign = gt_index.get(key, (np.zeros((0, 4)), np.zeros((0,)), np.zeros((0, 4))))
        labels, _ = match_frame(boxes, scores, gt_boxes, ign, iou_thr)
        for lab, sc in zip(labels, scores):
            if lab == "ignore":
                continue
            all_scores.append(sc)
            all_tp.append(1.0 if lab == "tp" else 0.0)
    ap50 = average_precision(np.array(all_scores), np.array(all_tp), n_gt_total)

    # ---- recall vs range at the operating threshold ----
    bin_total = np.zeros(nbins)
    bin_hit = np.zeros(nbins)
    for key, (gt_boxes, gt_ranges, ign) in gt_index.items():
        if len(gt_boxes) == 0:
            continue
        boxes, scores = det_index.get(key, (np.zeros((0, 4)), np.zeros((0,))))
        if len(boxes):
            keep = scores >= conf_op
            boxes, scores = boxes[keep], scores[keep]
        _, gt_matched = match_frame(boxes, scores, gt_boxes, ign, iou_thr)
        for g in range(len(gt_boxes)):
            rng = gt_ranges[g]
            bi = int(rng // RANGE_BIN_M)
            if bi < 0 or bi >= nbins:
                continue
            bin_total[bi] += 1
            if gt_matched[g]:
                bin_hit[bi] += 1

    with np.errstate(invalid="ignore", divide="ignore"):
        recall = np.where(bin_total > 0, bin_hit / bin_total, np.nan)
    R_m_05 = detection_horizon(centers, np.nan_to_num(recall, nan=0.0), bin_total, 0.5)
    R_m_07 = detection_horizon(centers, np.nan_to_num(recall, nan=0.0), bin_total, 0.7)

    return {
        "ap50": ap50,
        "R_m_05": R_m_05,
        "R_m_07": R_m_07,
        "n_gt": int(n_gt_total),
        "n_det": int(sum(len(s) for _, s in det_index.values())),
        "centers": centers,
        "edges": edges,
        "bin_total": bin_total,
        "bin_hit": bin_hit,
        "recall": recall,
    }


# --- CLI: evaluate every detections CSV -> ap.csv + recall_range.csv ---------
def parse_model_prec(path: str) -> Tuple[str, str]:
    name = os.path.splitext(os.path.basename(path))[0]
    model, prec = name.rsplit("_", 1)
    return model, prec


def main(argv=None):
    import argparse
    try:
        import yaml
    except Exception:
        yaml = None

    ap = argparse.ArgumentParser(description="AP50 + recall-range + R_m (Step 4).")
    ap.add_argument("--config", default="configs/exp.yaml")
    ap.add_argument("--data-root", default=None)
    ap.add_argument("--detections-dir", default="results/detections")
    ap.add_argument("--out", default="results")
    args = ap.parse_args(argv)

    cfg = {}
    if yaml and os.path.exists(args.config):
        with open(args.config) as fh:
            cfg = yaml.safe_load(fh) or {}
    data_root = args.data_root or cfg.get("paths", {}).get("data_root")
    sequences = cfg.get("sequences") or kitti.list_sequences(data_root)
    conf_op = float(cfg.get("conf_op", CONF_OP))

    gt_index = build_gt_index(data_root, sequences)

    det_files = sorted(glob.glob(os.path.join(args.detections_dir, "*.csv")))
    if not det_files:
        raise SystemExit(f"No detection CSVs in {args.detections_dir}")

    os.makedirs(args.out, exist_ok=True)
    ap_rows = []
    recall_rows = []
    for path in det_files:
        model, prec = parse_model_prec(path)
        det_index = load_detections(path)
        res = evaluate_config(det_index, gt_index, conf_op=conf_op)
        ap_rows.append([model, prec, round(res["ap50"], 4),
                        res["R_m_05"], res["R_m_07"], res["n_gt"], res["n_det"]])
        for c, lo, tot, hit, rec in zip(res["centers"], res["edges"][:-1],
                                        res["bin_total"], res["bin_hit"], res["recall"]):
            recall_rows.append([model, prec, lo, lo + RANGE_BIN_M, c,
                                int(tot), int(hit),
                                "" if np.isnan(rec) else round(float(rec), 4)])
        print(f"{model}_{prec}: AP50={res['ap50']:.3f}  "
              f"R_m@0.5={res['R_m_05']:.1f}m  R_m@0.7={res['R_m_07']:.1f}m")

    with open(os.path.join(args.out, "ap.csv"), "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["model", "prec", "ap50", "R_m_05", "R_m_07", "n_gt", "n_det"])
        w.writerows(ap_rows)
    with open(os.path.join(args.out, "recall_range.csv"), "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["model", "prec", "bin_lo", "bin_hi", "bin_center",
                    "n_gt", "n_recalled", "recall"])
        w.writerows(recall_rows)
    print(f"wrote {args.out}/ap.csv and {args.out}/recall_range.csv")


if __name__ == "__main__":
    main()
