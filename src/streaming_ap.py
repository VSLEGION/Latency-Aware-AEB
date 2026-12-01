"""streaming_ap.py — latency-aware accuracy (BUILD_SPEC 10.2).

Streaming perception (Li, Wang & Ramanan, "Towards Streaming Perception", ECCV
2020). The camera runs at 10 Hz. The detector processes one frame at a time;
when it finishes it grabs the NEWEST available frame (anything in between is
skipped). Each inference's latency is drawn from the raw timing samples
(results/latency_raw/*.npy).

At each query time t_i = i/10 s, the evaluator asks the detector for its most
recent *finished* output and scores it against the ground truth AT t_i — not
against the frame the detector actually saw. Because the detector lags, its
latest output describes an older world state, so streaming AP (sAP) is lower
than offline AP, and the gap grows with latency.

    AP50   : offline — detections for frame i scored vs GT for frame i
    sAP50  : streaming — latest finished output scored vs GT at the query time

Both are computed through the SAME matching code (identity schedule vs the
simulated schedule), so the only difference is the latency lag.
"""

from __future__ import annotations

import argparse
import csv
import glob
import os
from typing import Callable, Dict, List, Sequence, Tuple

import numpy as np

from src import braking, metrics

CAMERA_PERIOD = 0.1  # 10 Hz


# --- latency samplers -------------------------------------------------------
def constant_sampler(latency_s: float) -> Callable[[int], float]:
    return lambda k: latency_s


def make_latency_sampler(samples_s: Sequence[float], seed: int = 0) -> Callable[[int], float]:
    """Draw each inference's latency from the raw samples (seconds), with replacement."""
    s = np.asarray(samples_s, dtype=float)
    rng = np.random.default_rng(seed)
    return lambda k: float(s[rng.integers(len(s))])


# --- the streaming schedule -------------------------------------------------
def simulate_stream(n_frames: int, sampler: Callable[[int], float],
                    period: float = CAMERA_PERIOD) -> List[int]:
    """For each query frame i, the stream-index of the latest FINISHED output.

    Returns source[i] = the frame index whose detection is the most recent
    finished result at time i*period, or -1 if nothing has finished yet.
    """
    if n_frames <= 0:
        return []
    timeline: List[Tuple[float, int]] = []
    t = 0.0
    k = 0
    guard = 0
    while guard < 100000:
        guard += 1
        frame_idx = min(int(t / period + 1e-9), n_frames - 1)
        L = max(sampler(k), 1e-6)          # positive latency
        k += 1
        finish = t + L
        timeline.append((finish, frame_idx))
        t = finish
        if frame_idx >= n_frames - 1:
            break

    source = [-1] * n_frames
    for i in range(n_frames):
        ti = i * period
        src = -1
        for finish, fidx in timeline:      # timeline is sorted by finish time
            if finish <= ti + 1e-9:
                src = fidx
            else:
                break
        source[i] = src
    return source


# --- evaluation -------------------------------------------------------------
def evaluate_schedule(det_index, gt_index, frame_lists: Dict[str, List[int]],
                      source_by_seq: Dict[str, List[int]],
                      iou_thr: float = metrics.IOU_THR) -> float:
    """AP50 where each query frame's prediction comes from source_by_seq.

    source stream-index -1 means 'no prediction yet' (all GT in that frame miss).
    GT and its ignore regions are taken at the QUERY frame (current world state).
    """
    empty = (np.zeros((0, 4)), np.zeros((0,)), np.zeros((0, 4)))
    scores: List[float] = []
    tp: List[float] = []
    n_gt = 0
    for seq, frames in frame_lists.items():
        src = source_by_seq[seq]
        for i, frame_no in enumerate(frames):
            gt_boxes, _, gt_ign = gt_index.get((seq, frame_no), empty)
            n_gt += len(gt_boxes)
            s_idx = src[i]
            if s_idx < 0:
                continue                   # no finished output -> GT all missed
            src_frame = frames[s_idx]
            boxes, sc = det_index.get((seq, src_frame), (np.zeros((0, 4)), np.zeros((0,))))
            labels, _ = metrics.match_frame(boxes, sc, gt_boxes, gt_ign, iou_thr)
            for lab, s_ in zip(labels, sc):
                if lab == "ignore":
                    continue
                scores.append(s_)
                tp.append(1.0 if lab == "tp" else 0.0)
    return metrics.average_precision(np.asarray(scores), np.asarray(tp), n_gt)


def offline_and_streaming_ap(det_index, gt_index, frame_lists, sampler,
                             iou_thr: float = metrics.IOU_THR,
                             period: float = CAMERA_PERIOD) -> Tuple[float, float]:
    """Return (AP50 offline, sAP50 streaming) using the same matching code."""
    offline = {seq: list(range(len(fr))) for seq, fr in frame_lists.items()}
    streaming = {seq: simulate_stream(len(fr), sampler, period)
                 for seq, fr in frame_lists.items()}
    ap = evaluate_schedule(det_index, gt_index, frame_lists, offline, iou_thr)
    sap = evaluate_schedule(det_index, gt_index, frame_lists, streaming, iou_thr)
    return ap, sap


# --- IO / CLI ---------------------------------------------------------------
def frame_lists_from_gt(gt_index) -> Dict[str, List[int]]:
    lists: Dict[str, set] = {}
    for (seq, frame) in gt_index.keys():
        lists.setdefault(seq, set()).add(frame)
    return {seq: sorted(fs) for seq, fs in lists.items()}


def _load_cfg(path):
    try:
        import yaml
    except Exception:
        return {}
    if not os.path.exists(path):
        return {}
    with open(path) as fh:
        return yaml.safe_load(fh) or {}


def _mean_latency_from_csv(latency_csv, hardware, model, prec) -> float:
    if not os.path.exists(latency_csv):
        return 0.1
    with open(latency_csv, newline="") as fh:
        for r in csv.DictReader(fh):
            if r["hardware"] == hardware and r["model"] == model and r["prec"] == prec:
                return float(r["mean_ms"]) / 1e3
    return 0.1


def main(argv=None):
    ap = argparse.ArgumentParser(description="Streaming AP (Phase B 10.2).")
    ap.add_argument("--config", default="configs/exp.yaml")
    ap.add_argument("--data-root", default=None)
    ap.add_argument("--detections-dir", default="results/detections")
    ap.add_argument("--latency-raw", default="results/latency_raw")
    ap.add_argument("--latency-csv", default="results/latency.csv")
    ap.add_argument("--out", default="results/streaming_ap.csv")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)

    cfg = _load_cfg(args.config)
    data_root = args.data_root or cfg.get("paths", {}).get("data_root")
    gt_index = metrics.build_gt_index(data_root, cfg.get("sequences") or
                                      metrics.kitti.list_sequences(data_root))
    frame_lists = frame_lists_from_gt(gt_index)

    rows = []
    for det_path in sorted(glob.glob(os.path.join(args.detections_dir, "*.csv"))):
        model, prec = metrics.parse_model_prec(det_path)
        det_index = metrics.load_detections(det_path)
        # each hardware = a raw-samples file for this config
        raw_files = sorted(glob.glob(os.path.join(
            args.latency_raw, f"*_{model}_{prec}.npy")))
        hardwares = [os.path.basename(f)[:-len(f"_{model}_{prec}.npy")]
                     for f in raw_files] or ["(mean)"]
        for hw, raw in zip(hardwares, raw_files or [None]):
            if raw and os.path.exists(raw):
                sampler = make_latency_sampler(np.load(raw), args.seed)
            else:
                sampler = constant_sampler(
                    _mean_latency_from_csv(args.latency_csv, hw, model, prec))
            ap_v, sap_v = offline_and_streaming_ap(
                det_index, gt_index, frame_lists, sampler)
            rows.append([model, prec, hw, round(ap_v, 4), round(sap_v, 4),
                         round(ap_v - sap_v, 4)])
            print(f"{model}_{prec} @ {hw}: AP={ap_v:.3f}  sAP={sap_v:.3f}  "
                  f"gap={ap_v - sap_v:.3f}")

    os.makedirs(os.path.dirname(os.path.abspath(args.out)) or ".", exist_ok=True)
    with open(args.out, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["model", "prec", "hardware", "ap50", "sap50", "gap"])
        w.writerows(rows)
    print(f"wrote {args.out}  ({len(rows)} rows)")


if __name__ == "__main__":
    main()
