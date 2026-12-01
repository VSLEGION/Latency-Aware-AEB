"""bootstrap.py — confidence intervals by resampling sequences (BUILD_SPEC 10.1).

We resample the 21 KITTI sequences WITH REPLACEMENT (default 1000 times) and
recompute AP50, R_m, v_max and v* on each resample. The 95% CI is the 2.5th-97.5th
percentile band. Every headline number on the slides then carries a CI.

Why resample whole sequences (not frames)? Frames within a sequence are highly
correlated (the same cars tracked over time), so the sequence is the independent
unit. Latency is a fixed measured quantity, so only the accuracy side (AP50, R_m)
is resampled; those propagate into v_max and v* through the braking math.

Key trick: one shared resample-index matrix is used for every config, so R_m for
model A and model B come from the SAME resample on each iteration. That pairing is
what makes the v* CI meaningful.

The matching/metric recomputation reuses metrics.py; only the aggregation changes.
"""

from __future__ import annotations

import argparse
import csv
import os
from typing import Dict, List, Optional, Tuple

import numpy as np

from src import braking, metrics


# --- CI helpers -------------------------------------------------------------
def percentile_ci(samples, level: float = 0.95) -> Tuple[float, float]:
    s = np.asarray(samples, dtype=float)
    s = s[~np.isnan(s)]
    if s.size == 0:
        return float("nan"), float("nan")
    lo = (1.0 - level) / 2.0 * 100.0
    hi = (1.0 + level) / 2.0 * 100.0
    return float(np.percentile(s, lo)), float(np.percentile(s, hi))


def vmax_vec(R_m, T: float, a: float) -> np.ndarray:
    """Vectorized braking.v_max over an array of R_m (same T, a)."""
    R = np.asarray(R_m, dtype=float)
    return a * (-T + np.sqrt(T * T + 2.0 * R / a))


# --- per-sequence contributions ---------------------------------------------
def per_sequence_contributions(det_index, gt_index, sequences,
                               conf_op: float = metrics.CONF_OP,
                               iou_thr: float = metrics.IOU_THR) -> Dict[str, dict]:
    """For each sequence, the pieces needed to recompute AP50 and R_m:
    AP detection (score, is_tp) pairs, n_gt, and per-range-bin (total, hit).

    Matching is within-frame, so per-sequence pieces simply add up across a
    resample — exactly what the bootstrap needs.
    """
    _, centers = metrics.range_bins()
    nbins = len(centers)
    empty = (np.zeros((0, 4)), np.zeros((0,)), np.zeros((0, 4)))

    # group frames by sequence
    det_by_seq: Dict[str, list] = {}
    for (s, f), v in det_index.items():
        det_by_seq.setdefault(s, []).append((f, v))
    gt_by_seq: Dict[str, list] = {}
    for (s, f), v in gt_index.items():
        gt_by_seq.setdefault(s, []).append((f, v))

    out: Dict[str, dict] = {}
    for seq in sequences:
        scores, tp = [], []
        n_gt = 0
        bt = np.zeros(nbins)
        bh = np.zeros(nbins)

        for f, (boxes, sc) in det_by_seq.get(seq, []):
            gtb, _, ign = gt_index.get((seq, f), empty)
            labels, _ = metrics.match_frame(boxes, sc, gtb, ign, iou_thr)
            for lab, s_ in zip(labels, sc):
                if lab == "ignore":
                    continue
                scores.append(s_)
                tp.append(1.0 if lab == "tp" else 0.0)

        for f, (gtb, gtr, ign) in gt_by_seq.get(seq, []):
            n_gt += len(gtb)
            if len(gtb) == 0:
                continue
            boxes, sc = det_index.get((seq, f), (np.zeros((0, 4)), np.zeros((0,))))
            if len(boxes):
                keep = sc >= conf_op
                boxes, sc = boxes[keep], sc[keep]
            _, gtm = metrics.match_frame(boxes, sc, gtb, ign, iou_thr)
            for g in range(len(gtb)):
                bi = int(gtr[g] // metrics.RANGE_BIN_M)
                if 0 <= bi < nbins:
                    bt[bi] += 1
                    if gtm[g]:
                        bh[bi] += 1

        out[seq] = {"scores": np.asarray(scores), "tp": np.asarray(tp),
                    "n_gt": int(n_gt), "bin_total": bt, "bin_hit": bh}
    return out


def _aggregate(per_seq: Dict[str, dict], seqs: List[str], idx) -> Tuple[float, float]:
    """AP50 and R_m for a chosen (possibly repeated) set of sequence indices."""
    _, centers = metrics.range_bins()
    scores, tp = [], []
    n_gt = 0
    bt = np.zeros(len(centers))
    bh = np.zeros(len(centers))
    for i in idx:
        d = per_seq[seqs[i]]
        if d["scores"].size:
            scores.append(d["scores"])
            tp.append(d["tp"])
        n_gt += d["n_gt"]
        bt = bt + d["bin_total"]
        bh = bh + d["bin_hit"]
    scores = np.concatenate(scores) if scores else np.zeros((0,))
    tp = np.concatenate(tp) if tp else np.zeros((0,))
    ap = metrics.average_precision(scores, tp, n_gt)
    with np.errstate(invalid="ignore", divide="ignore"):
        recall = np.where(bt > 0, bh / bt, 0.0)
    rm = metrics.detection_horizon(centers, recall, bt, 0.5)
    return ap, rm


def bootstrap_indices(n_seq: int, n_boot: int, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rng.integers(0, n_seq, size=(n_boot, n_seq))


def bootstrap_config(per_seq: Dict[str, dict], seqs: List[str],
                     indices: np.ndarray) -> Tuple[np.ndarray, np.ndarray, float, float]:
    """Return (ap_samples, rm_samples, ap_point, rm_point) for one config.

    The point estimate uses every sequence once; the samples use `indices`.
    """
    ap_point, rm_point = _aggregate(per_seq, seqs, list(range(len(seqs))))
    n = indices.shape[0]
    ap_s = np.empty(n)
    rm_s = np.empty(n)
    for b in range(n):
        ap_s[b], rm_s[b] = _aggregate(per_seq, seqs, indices[b])
    return ap_s, rm_s, ap_point, rm_point


def vstar_samples(rm_A: np.ndarray, rm_B: np.ndarray,
                  T_A: float, T_B: float) -> Tuple[np.ndarray, float]:
    """Paired v* samples and the fraction with 'no crossover' in range.

    With fixed latency (T_A > T_B), v* = (R_A - R_B)/(T_A - T_B). A resample where
    the accurate model's R_m drops below the fast model's gives v* <= 0, i.e. no
    crossover in the valid speed range — we count that fraction honestly.
    """
    if T_A <= T_B:
        return np.full(rm_A.shape, np.nan), 1.0
    vs = (rm_A - rm_B) / (T_A - T_B)
    no_cross = float(np.mean(vs <= 0))
    return vs, no_cross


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


def main(argv=None):
    from src import analyze  # for load_latency

    ap = argparse.ArgumentParser(description="Bootstrap CIs (Phase B 10.1).")
    ap.add_argument("--config", default="configs/exp.yaml")
    ap.add_argument("--data-root", default=None)
    ap.add_argument("--detections-dir", default="results/detections")
    ap.add_argument("--latency", default="results/latency.csv")
    ap.add_argument("--out", default="results/ci.csv")
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)

    cfg = _load_cfg(args.config)
    data_root = args.data_root or cfg.get("paths", {}).get("data_root")
    conf_op = float(cfg.get("conf_op", metrics.CONF_OP))
    a = float(cfg.get("a_nominal", braking.DEFAULT_A))
    t_sys = float(cfg.get("t_sys", braking.T_SYS))

    gt_index = metrics.build_gt_index(data_root, cfg.get("sequences") or
                                      metrics.kitti.list_sequences(data_root))
    seqs = sorted({s for (s, _) in gt_index.keys()})
    indices = bootstrap_indices(len(seqs), args.n_boot, args.seed)

    import glob
    det_files = sorted(glob.glob(os.path.join(args.detections_dir, "*.csv")))
    rm_samples: Dict[str, np.ndarray] = {}
    rows: List[dict] = []
    for path in det_files:
        model, prec = metrics.parse_model_prec(path)
        cfg_name = f"{model}_{prec}"
        det_index = metrics.load_detections(path)
        per_seq = per_sequence_contributions(det_index, gt_index, seqs, conf_op)
        ap_s, rm_s, ap_pt, rm_pt = bootstrap_config(per_seq, seqs, indices)
        rm_samples[cfg_name] = rm_s
        for metric, pt, s in (("ap50", ap_pt, ap_s), ("R_m", rm_pt, rm_s)):
            lo, hi = percentile_ci(s)
            rows.append({"metric": metric, "hardware": "", "config_a": cfg_name,
                         "config_b": "", "point": round(pt, 4),
                         "ci_lo": round(lo, 4), "ci_hi": round(hi, 4), "note": ""})

    # propagate to v_max and v* per hardware (latency fixed)
    lat = analyze.load_latency(args.latency) if os.path.exists(args.latency) else []
    T_by = {}  # (hardware, cfg) -> T_mh
    for lr in lat:
        p50_s, p99_s = lr["p50_ms"] / 1e3, lr["p99_ms"] / 1e3
        T_by[(lr["hardware"], f"{lr['model']}_{lr['prec']}")] = \
            braking.t_total(p99_s, p50_s, t_sys)

    for (hw, cfg_name), T in T_by.items():
        if cfg_name not in rm_samples:
            continue
        vm = vmax_vec(rm_samples[cfg_name], T, a)
        lo, hi = percentile_ci(vm)
        rows.append({"metric": "v_max", "hardware": hw, "config_a": cfg_name,
                     "config_b": "", "point": round(float(np.median(vm)), 3),
                     "ci_lo": round(lo, 3), "ci_hi": round(hi, 3), "note": ""})

    hardwares = sorted({hw for (hw, _) in T_by.keys()})
    cfg_names = sorted(rm_samples.keys())
    for hw in hardwares:
        for i in range(len(cfg_names)):
            for j in range(i + 1, len(cfg_names)):
                ca, cb = cfg_names[i], cfg_names[j]
                if (hw, ca) not in T_by or (hw, cb) not in T_by:
                    continue
                # A = more accurate (larger median R_m)
                if np.median(rm_samples[ca]) >= np.median(rm_samples[cb]):
                    A, B = ca, cb
                else:
                    A, B = cb, ca
                vs, no_cross = vstar_samples(rm_samples[A], rm_samples[B],
                                             T_by[(hw, A)], T_by[(hw, B)])
                lo, hi = percentile_ci(vs)
                note = f"no_cross_frac={no_cross:.2f}" if no_cross > 0 else ""
                rows.append({"metric": "v_star", "hardware": hw, "config_a": A,
                             "config_b": B, "point": round(float(np.nanmedian(vs)), 3),
                             "ci_lo": round(lo, 3), "ci_hi": round(hi, 3), "note": note})

    os.makedirs(os.path.dirname(os.path.abspath(args.out)) or ".", exist_ok=True)
    header = ["metric", "hardware", "config_a", "config_b", "point",
              "ci_lo", "ci_hi", "note"]
    with open(args.out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=header)
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {args.out}  ({len(rows)} CI rows, n_boot={args.n_boot})")


if __name__ == "__main__":
    main()
