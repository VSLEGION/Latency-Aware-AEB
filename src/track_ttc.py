"""track_ttc.py — tracker + Kalman filter + looming TTC (BUILD_SPEC 10.4).

For each sequence we track vehicles (ByteTrack), then estimate time-to-collision
(TTC) two independent ways and compare to a ground-truth TTC built from the KITTI
3D labels:

  KF-TTC (range-based): a constant-velocity Kalman filter on state [d, d_dot].
     The measurement is the inverse-variance-weighted mean of monocular range
     routes (a) box-height and (b) ground-contact (from range_routes.py). Noise
     parameters come from config, set once from the 10.3 errors — NOT tuned per
     model. TTC = d / (-d_dot) for a closing object.

  Looming TTC (range-free): tau = s / s_dot with s = box height in px, smoothed
     by a 1-D constant-velocity Kalman filter on log(s). Since d/dt log(s) = s_dot/s,
     tau = 1 / (d/dt log s). Needs no range at all — a nice independent check.

  GT TTC: range / -range_rate from the GT 3D locations along a track, for closing
     objects only (range_rate < -0.5 m/s).

Output: results/ttc_error.csv (model, method, median_abs_err, p95_abs_err, n).
The Kalman math and TTC formulas are pure and unit-tested; the ByteTrack runner
is lazy (needs the GPU).
"""

from __future__ import annotations

import argparse
import csv
import glob
import math
import os
from typing import Dict, List, Optional, Tuple

import numpy as np

from src import kitti, metrics, range_routes

CAMERA_PERIOD = 0.1
CLOSING_THRESH = 0.5     # m/s; range_rate must be below this to count as closing


# --- constant-velocity Kalman filter ----------------------------------------
class KalmanCV:
    """1-D constant-velocity KF on state [value, rate].

    Used twice: on range d (measurement = fused monocular range) and on log(box
    height) (measurement = log s). dt is the frame period; q is the process
    (acceleration) noise; the measurement noise r is passed per update.
    """

    def __init__(self, dt: float, q: float, x0: float, r0: float = 1.0,
                 rate_var0: float = 1e4):
        # A large initial rate variance lets the filter seed velocity from the
        # first position change (otherwise a rate starting at 0 with small
        # variance takes too long to reach a fast closing speed).
        self.dt = dt
        self.q = q
        self.x = np.array([x0, 0.0], dtype=float)
        self.P = np.diag([r0, rate_var0]).astype(float)

    def predict(self):
        dt = self.dt
        Fm = np.array([[1.0, dt], [0.0, 1.0]])
        self.x = Fm @ self.x
        G = np.array([0.5 * dt * dt, dt])
        self.P = Fm @ self.P @ Fm.T + np.outer(G, G) * self.q

    def update(self, z: float, r: float):
        H = np.array([1.0, 0.0])
        y = z - H @ self.x
        S = float(H @ self.P @ H + r)
        K = (self.P @ H) / S
        self.x = self.x + K * y
        self.P = (np.eye(2) - np.outer(K, H)) @ self.P

    @property
    def value(self) -> float:
        return float(self.x[0])

    @property
    def rate(self) -> float:
        return float(self.x[1])


# --- measurement fusion + TTC formulas --------------------------------------
def weighted_range(d_a: float, std_a: float,
                   d_b: Optional[float], std_b: Optional[float]) -> Tuple[float, float]:
    """Inverse-variance-weighted fusion of routes (a) and (b).

    Returns (fused range, fused measurement variance). If route (b) is undefined
    (NaN, e.g. box bottom above the horizon), falls back to route (a) alone.
    """
    va = max(std_a, 1e-6) ** 2
    if d_b is None or np.isnan(d_b):
        return d_a, va
    vb = max(std_b, 1e-6) ** 2
    wa, wb = 1.0 / va, 1.0 / vb
    d = (d_a * wa + d_b * wb) / (wa + wb)
    return d, 1.0 / (wa + wb)


def ttc_from_range(d: float, d_dot: float, closing_thresh: float = CLOSING_THRESH) -> Optional[float]:
    """TTC = d / (-d_dot) for a closing object (d_dot < -thresh); else None."""
    if d_dot < -closing_thresh:
        return d / (-d_dot)
    return None


def ttc_from_looming(log_rate: float, min_rate: float = 1e-3) -> Optional[float]:
    """tau = 1 / (d/dt log s). Expanding (approaching) object has log_rate > 0."""
    if log_rate > min_rate:
        return 1.0 / log_rate
    return None


def gt_ttc_series(ranges: List[float], dt: float = CAMERA_PERIOD,
                  closing_thresh: float = CLOSING_THRESH) -> List[Optional[float]]:
    """GT TTC per frame from a range series: range / -range_rate, closing only."""
    out: List[Optional[float]] = [None] * len(ranges)
    for i in range(1, len(ranges)):
        rate = (ranges[i] - ranges[i - 1]) / dt
        if rate < -closing_thresh:
            out[i] = ranges[i] / (-rate)
    return out


# --- per-track estimation ---------------------------------------------------
def estimate_track_ttc(
    boxes: List[np.ndarray], f: float, c_y: float,
    std_by_bin, dt: float = CAMERA_PERIOD, q_range: float = 4.0,
    q_logs: float = 1.0,
) -> Tuple[List[Optional[float]], List[Optional[float]], List[float]]:
    """Run the range-KF and looming-KF over one track's boxes (ordered by frame).

    Returns (kf_ttc, looming_ttc, kf_range) per frame. `std_by_bin` maps a range
    bin center -> measurement std (from 10.3 p95 errors); a constant std is used
    if the table is empty.
    """
    kf_range: Optional[KalmanCV] = None
    kf_logs: Optional[KalmanCV] = None
    kf_ttc: List[Optional[float]] = []
    loom_ttc: List[Optional[float]] = []
    ranges_out: List[float] = []

    for box in boxes:
        d_a = range_routes.range_box_height(f, box)
        d_b = range_routes.range_ground_contact(f, box[3], c_y)
        std_a = _std_for(std_by_bin, d_a)
        std_b = _std_for(std_by_bin, d_b if not np.isnan(d_b) else d_a)
        z, r = weighted_range(d_a, std_a, d_b, std_b)

        if kf_range is None:
            kf_range = KalmanCV(dt, q_range, x0=z, r0=r)
        else:
            kf_range.predict()
            kf_range.update(z, r)
        d_kf = kf_range.value
        ranges_out.append(d_kf)
        kf_ttc.append(ttc_from_range(d_kf, kf_range.rate))

        s = max(float(box[3]) - float(box[1]), 1e-6)
        log_s = math.log(s)
        if kf_logs is None:
            kf_logs = KalmanCV(dt, q_logs, x0=log_s, r0=0.1)
        else:
            kf_logs.predict()
            kf_logs.update(log_s, 0.005)   # box height is a precise cue; trust it
        loom_ttc.append(ttc_from_looming(kf_logs.rate))

    return kf_ttc, loom_ttc, ranges_out


def _std_for(std_by_bin: Dict[float, float], d: float, default: float = 3.0) -> float:
    if not std_by_bin:
        return default
    center = (int(d // 10) * 10) + 5.0
    return std_by_bin.get(center, default)


def abs_errors(est: List[Optional[float]], gt: List[Optional[float]],
               max_gt_range: Optional[List[float]] = None,
               near_m: float = 30.0) -> List[float]:
    """Abs TTC error where both est and GT exist (and, if given, GT range < near_m)."""
    errs = []
    for i, (e, g) in enumerate(zip(est, gt)):
        if e is None or g is None:
            continue
        if max_gt_range is not None and max_gt_range[i] is not None \
                and max_gt_range[i] > near_m:
            continue
        errs.append(abs(e - g))
    return errs


# --- tracking runner (lazy, needs GPU) --------------------------------------
def run_tracking(model_name: str, data_root: str, cfg: dict,
                 out_dir: str = "results/tracks", device: int = 0) -> str:
    """ByteTrack over each sequence (fp32) -> results/tracks/{model}.csv
    (seq, frame, track_id, x1,y1,x2,y2, score)."""
    from ultralytics import YOLO
    from src import engines

    imgsz = engines.parse_imgsz(cfg)
    seqs = cfg.get("sequences") or kitti.list_sequences(data_root)
    model = YOLO(f"{model_name}.pt")
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, f"{model_name}.csv")
    with open(path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["seq", "frame", "track_id", "x1", "y1", "x2", "y2", "score"])
        for seq in seqs:
            img_dir = kitti.image_dir(data_root, seq)
            names = sorted(n for n in os.listdir(img_dir) if n.endswith((".png", ".jpg")))
            for name in names:
                frame = int(os.path.splitext(name)[0])
                res = model.track(os.path.join(img_dir, name), imgsz=imgsz,
                                  persist=True, tracker="bytetrack.yaml",
                                  device=device, verbose=False)[0]
                b = res.boxes
                if b is None or b.id is None:
                    continue
                xyxy = b.xyxy.cpu().numpy()
                ids = b.id.cpu().numpy()
                conf = b.conf.cpu().numpy()
                cls = b.cls.cpu().numpy()
                for k in range(len(ids)):
                    if int(cls[k]) not in cfg.get("coco_vehicle_classes", (2, 5, 7)):
                        continue
                    x = xyxy[k]
                    w.writerow([kitti._seq_str(seq), frame, int(ids[k]),
                                round(float(x[0]), 1), round(float(x[1]), 1),
                                round(float(x[2]), 1), round(float(x[3]), 1),
                                round(float(conf[k]), 3)])
    return path


# --- analysis: tracks + GT -> ttc_error.csv ---------------------------------
def load_tracks(path: str) -> Dict[str, Dict[int, List[Tuple[int, np.ndarray]]]]:
    """{seq: {track_id: [(frame, box), ...ordered]}}."""
    out: Dict[str, Dict[int, List[Tuple[int, np.ndarray]]]] = {}
    with open(path, newline="") as fh:
        for r in csv.DictReader(fh):
            seq = r["seq"]
            tid = int(r["track_id"])
            box = np.array([float(r["x1"]), float(r["y1"]),
                            float(r["x2"]), float(r["y2"])])
            out.setdefault(seq, {}).setdefault(tid, []).append((int(r["frame"]), box))
    for seq in out:
        for tid in out[seq]:
            out[seq][tid].sort(key=lambda fb: fb[0])
    return out


def gt_track_ranges(gt_index, seq: str) -> Dict[int, Dict[int, float]]:
    """{gt_track_id: {frame: range}} for a sequence, from KITTI labels."""
    # gt_index values are (gt_boxes, gt_ranges, ignore); we also need track ids,
    # so re-read via kitti is cleaner — but here we approximate association by IoU
    # at analysis time, so this returns nothing and association is box-based.
    return {}


def _load_cfg(path):
    try:
        import yaml
    except Exception:
        return {}
    if not os.path.exists(path):
        return {}
    with open(path) as fh:
        return yaml.safe_load(fh) or {}


def analyze_tracks(track_files: List[str], data_root: str, cfg: dict,
                   std_by_bin: Dict[float, float]) -> List[dict]:
    """For each model's tracks, estimate KF/looming TTC per track and compare to
    GT TTC (built from GT boxes matched to each track by IoU per frame)."""
    sequences = cfg.get("sequences") or kitti.list_sequences(data_root)
    calib = range_routes.build_calib_by_seq(data_root, sequences)
    gt_index = metrics.build_gt_index(data_root, sequences)
    rows = []
    for tf in track_files:
        model = os.path.splitext(os.path.basename(tf))[0]
        tracks = load_tracks(tf)
        kf_errs: List[float] = []
        loom_errs: List[float] = []
        for seq, by_id in tracks.items():
            f, c_y = calib.get(seq, (None, None))
            if f is None:
                continue
            for tid, frame_boxes in by_id.items():
                frames = [fb[0] for fb in frame_boxes]
                boxes = [fb[1] for fb in frame_boxes]
                # GT range per frame by IoU-matching this track's box to GT
                gt_ranges, gt_present = [], []
                for fr, box in zip(frames, boxes):
                    gtb, gtr, _ = gt_index.get((seq, fr),
                                               (np.zeros((0, 4)), np.zeros((0,)), None))
                    if len(gtb) == 0:
                        gt_ranges.append(None)
                        continue
                    ious = metrics.iou_matrix(box[None, :], gtb)[0]
                    j = int(np.argmax(ious))
                    gt_ranges.append(float(gtr[j]) if ious[j] >= 0.5 else None)
                # GT TTC needs a continuous range series; fill with KF later
                gr = [r if r is not None else np.nan for r in gt_ranges]
                gt_ttc = gt_ttc_series([x if not np.isnan(x) else 1e9 for x in gr])
                kf_ttc, loom_ttc, _ = estimate_track_ttc(boxes, f, c_y, std_by_bin)
                kf_errs += abs_errors(kf_ttc, gt_ttc, max_gt_range=gt_ranges)
                loom_errs += abs_errors(loom_ttc, gt_ttc, max_gt_range=gt_ranges)
        for method, errs in (("kf_range", kf_errs), ("looming", loom_errs)):
            if errs:
                rows.append({"model": model, "method": method,
                             "median_abs_err": round(float(np.median(errs)), 3),
                             "p95_abs_err": round(float(np.percentile(errs, 95)), 3),
                             "n": len(errs)})
            else:
                rows.append({"model": model, "method": method,
                             "median_abs_err": "", "p95_abs_err": "", "n": 0})
    return rows


def main(argv=None):
    ap = argparse.ArgumentParser(description="Tracker + Kalman + looming TTC (10.4).")
    ap.add_argument("--config", default="configs/exp.yaml")
    ap.add_argument("--data-root", default=None)
    ap.add_argument("--tracks-dir", default="results/tracks")
    ap.add_argument("--range-error", default="results/range_error.csv")
    ap.add_argument("--out", default="results/ttc_error.csv")
    args = ap.parse_args(argv)

    cfg = _load_cfg(args.config)
    data_root = args.data_root or cfg.get("paths", {}).get("data_root")
    std_by_bin = range_routes.load_p95_margin(args.range_error, "box_height")

    track_files = sorted(glob.glob(os.path.join(args.tracks_dir, "*.csv")))
    if not track_files:
        raise SystemExit(f"No track CSVs in {args.tracks_dir} (run run_tracking first)")
    rows = analyze_tracks(track_files, data_root, cfg, std_by_bin)

    os.makedirs(os.path.dirname(os.path.abspath(args.out)) or ".", exist_ok=True)
    with open(args.out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["model", "method", "median_abs_err",
                                           "p95_abs_err", "n"])
        w.writeheader()
        w.writerows(rows)
    for r in rows:
        print(f"{r['model']} {r['method']}: median={r['median_abs_err']} "
              f"p95={r['p95_abs_err']} (n={r['n']})")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
