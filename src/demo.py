"""demo.py — side-by-side overlay video: fast model vs accurate model (Step 8).

Renders one KITTI sequence twice, side by side: a fast model (left) and an
accurate model (right), both under the CPU embedded-proxy latency. Each panel
shows detection boxes, a monocular range estimate, the ego speed and required
stopping distance, and a BRAKE banner when the nearest vehicle is within
stopping distance.

Design: detections are read from the Step 3 CSVs (not re-run), so the demo is
reproducible and needs no GPU. Latency enters two ways, both honest:
  1. Frame lag  — a slow model's displayed boxes come from an earlier frame
     (lag = round(p99 / camera_period)), so stale boxes visibly trail the scene.
  2. Stopping distance — S(v) uses that model's full delay T_mh, so the slower
     model needs more distance to stop at the same speed.

Monocular range (box-height prior):  d = f * H / h_px,  H = 1.5 m car height.
BRAKE when the nearest vehicle range d <= S(v) at the chosen speed.

(Phase B 10.4 re-renders this with Kalman-filtered range and looming TTC.)
"""

from __future__ import annotations

import argparse
import csv
import os
from typing import Dict, List, Optional, Tuple

import numpy as np

from src import braking, kitti

CAR_HEIGHT_M = 1.5
CAMERA_PERIOD = 0.1  # 10 Hz


# --- pure helpers -----------------------------------------------------------
def estimate_range(f: float, box, car_h: float = CAR_HEIGHT_M) -> float:
    """Monocular range from box height: d = f * H / h_px."""
    h_px = max(float(box[3]) - float(box[1]), 1e-6)
    return f * car_h / h_px


def box_ranges(f: float, boxes) -> List[float]:
    return [estimate_range(f, b) for b in boxes]


def nearest_threat(f: float, boxes, min_h_px: float = 3.0) -> Optional[float]:
    """Closest vehicle range (m), ignoring boxes too small to trust. None if empty."""
    ranges = [estimate_range(f, b) for b in boxes
              if (float(b[3]) - float(b[1])) >= min_h_px]
    return min(ranges) if ranges else None


def latency_lag_frames(p99_s: float, period: float = CAMERA_PERIOD) -> int:
    """How many frames behind the displayed detection is, given p99 latency."""
    return max(0, int(round(p99_s / period)))


def should_brake(threat: Optional[float], S_v: float) -> bool:
    return threat is not None and threat <= S_v


# --- IO ---------------------------------------------------------------------
def load_seq_detections(path: str, seq: str, conf: float = 0.25) -> Dict[int, np.ndarray]:
    """{frame: boxes Nx4} for one sequence, kept above the operating threshold."""
    frames: Dict[int, list] = {}
    with open(path, newline="") as fh:
        for r in csv.DictReader(fh):
            if r["seq"] != seq or float(r["score"]) < conf:
                continue
            frames.setdefault(int(r["frame"]), []).append(
                [float(r["x1"]), float(r["y1"]), float(r["x2"]), float(r["y2"])])
    return {k: np.array(v, dtype=float) for k, v in frames.items()}


def load_latency_delay(latency_csv: str, hardware: str, model: str, prec: str,
                       t_sys: float = braking.T_SYS) -> Tuple[float, float]:
    """Return (T_mh seconds, p99 seconds) for a config on a hardware, or (t_sys, 0)."""
    if not latency_csv or not os.path.exists(latency_csv):
        return t_sys, 0.0
    with open(latency_csv, newline="") as fh:
        for r in csv.DictReader(fh):
            if r["hardware"] == hardware and r["model"] == model and r["prec"] == prec:
                p50_s = float(r["p50_ms"]) / 1e3
                p99_s = float(r["p99_ms"]) / 1e3
                return braking.t_total(p99_s, p50_s, t_sys), p99_s
    return t_sys, 0.0


# --- drawing (cv2) ----------------------------------------------------------
def draw_panel(img, boxes, ranges, speed, S_v, braking_now, title, threat):
    """Overlay boxes + ranges + HUD + BRAKE banner on a copy of img (BGR)."""
    import cv2

    out = img.copy()
    h, w = out.shape[:2]
    fs = max(0.4, w / 1400.0)            # font scale relative to width
    th = max(1, int(round(fs * 2)))

    band = int(h * 0.16)
    for box, rng in zip(boxes, ranges):
        x1, y1, x2, y2 = [int(round(v)) for v in box]
        y1 = max(y1, band + 2)           # keep boxes/labels clear of the top strip
        cv2.rectangle(out, (x1, y1), (x2, y2), (0, 220, 0), th)
        cv2.putText(out, f"{rng:.0f}m", (x1, max(band + 14, y1 - 4)),
                    cv2.FONT_HERSHEY_SIMPLEX, fs, (0, 220, 0), th, cv2.LINE_AA)

    # top status strip: red when braking, dark otherwise; holds title (+ BRAKE)
    cv2.rectangle(out, (0, 0), (w, band), (0, 0, 200) if braking_now else (40, 40, 40), -1)
    cv2.putText(out, title, (6, int(band * 0.68)), cv2.FONT_HERSHEY_SIMPLEX,
                fs * 0.8, (255, 255, 255), th, cv2.LINE_AA)
    if braking_now:
        cv2.putText(out, "BRAKE", (int(w * 0.62), int(band * 0.74)),
                    cv2.FONT_HERSHEY_SIMPLEX, fs * 1.3, (255, 255, 255),
                    th + 1, cv2.LINE_AA)

    # HUD below the strip
    hud = [f"v={speed:.0f} m/s   S(v)={S_v:.0f} m",
           f"nearest={'--' if threat is None else f'{threat:.0f} m'}"]
    for i, line in enumerate(hud):
        y = band + int(18 * fs) + i * int(22 * fs)
        cv2.putText(out, line, (6, y), cv2.FONT_HERSHEY_SIMPLEX, fs,
                    (255, 255, 255), th, cv2.LINE_AA)
    return out


def compose_side_by_side(left, right):
    import cv2
    h = max(left.shape[0], right.shape[0])
    def fit(im):
        if im.shape[0] != h:
            scale = h / im.shape[0]
            im = cv2.resize(im, (int(im.shape[1] * scale), h))
        return im
    left, right = fit(left), fit(right)
    sep = np.full((h, 4, 3), 255, dtype=np.uint8)
    return np.hstack([left, sep, right])


# --- render -----------------------------------------------------------------
def render_demo(data_root: str, seq, fast_cfg: str, accurate_cfg: str,
                detections_dir: str, out_path: str, latency_csv: Optional[str] = None,
                hardware: str = "cpu4_embedded_proxy", speed: float = 25.0,
                a: float = braking.DEFAULT_A, fps: int = 10, max_frames: int = 300,
                conf: float = 0.25, t_sys: float = braking.T_SYS) -> Tuple[str, int]:
    """Write a side-by-side MP4. Returns (out_path, n_frames_written)."""
    import cv2

    seq_s = kitti._seq_str(seq)
    fx = float(kitti.load_calib(data_root, seq)["fx"])

    panels = {}
    for side, cfg in (("fast", fast_cfg), ("accurate", accurate_cfg)):
        model, prec = cfg.rsplit("_", 1)
        det_path = os.path.join(detections_dir, f"{cfg}.csv")
        dets = load_seq_detections(det_path, seq_s, conf)
        T, p99 = load_latency_delay(latency_csv, hardware, model, prec, t_sys)
        panels[side] = {
            "model": model, "dets": dets,
            "S_v": braking.stopping_distance(speed, T, a),
            "lag": latency_lag_frames(p99),
            "title": f"{'FAST' if side == 'fast' else 'ACCURATE'}: {cfg}",
        }

    img_dir = kitti.image_dir(data_root, seq)
    names = sorted(n for n in os.listdir(img_dir) if n.endswith((".png", ".jpg")))
    frame_nos = [int(os.path.splitext(n)[0]) for n in names][:max_frames]
    if not frame_nos:
        raise SystemExit(f"No frames for sequence {seq_s}")

    writer = None
    n_written = 0
    os.makedirs(os.path.dirname(os.path.abspath(out_path)) or ".", exist_ok=True)
    for i, frame_no in enumerate(frame_nos):
        img = cv2.imread(os.path.join(img_dir, f"{frame_no:06d}.png"))
        if img is None:
            continue
        sides = []
        for side in ("fast", "accurate"):
            p = panels[side]
            src_idx = max(0, i - p["lag"])                 # latency lag
            boxes = p["dets"].get(frame_nos[src_idx], np.zeros((0, 4)))
            rngs = box_ranges(fx, boxes)
            threat = nearest_threat(fx, boxes)
            brake = should_brake(threat, p["S_v"])
            sides.append(draw_panel(img, boxes, rngs, speed, p["S_v"], brake,
                                    p["title"], threat))
        combined = compose_side_by_side(sides[0], sides[1])
        if writer is None:
            h, w = combined.shape[:2]
            writer = cv2.VideoWriter(out_path, cv2.VideoWriter_fourcc(*"mp4v"),
                                     fps, (w, h))
        writer.write(combined)
        n_written += 1
    if writer is not None:
        writer.release()
    return out_path, n_written


def main(argv=None):
    try:
        import yaml
    except Exception:
        yaml = None

    ap = argparse.ArgumentParser(description="Side-by-side AEB demo video (Step 8).")
    ap.add_argument("--config", default="configs/exp.yaml")
    ap.add_argument("--data-root", default=None)
    ap.add_argument("--seq", default="0019", help="busy sequence, e.g. 0001 or 0019")
    ap.add_argument("--fast", default="yolo11n_fp32")
    ap.add_argument("--accurate", default="yolo11m_fp32")
    ap.add_argument("--detections-dir", default="results/detections")
    ap.add_argument("--latency-csv", default="results/latency.csv")
    ap.add_argument("--hardware", default="cpu4_embedded_proxy")
    ap.add_argument("--speed", type=float, default=25.0)
    ap.add_argument("--a", type=float, default=braking.DEFAULT_A)
    ap.add_argument("--fps", type=int, default=10)
    ap.add_argument("--max-frames", type=int, default=300)
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--out", default="figures/demo.mp4")
    args = ap.parse_args(argv)

    cfg = {}
    if yaml and os.path.exists(args.config):
        with open(args.config) as fh:
            cfg = yaml.safe_load(fh) or {}
    data_root = args.data_root or cfg.get("paths", {}).get("data_root")
    if not data_root:
        raise SystemExit("No data_root (set paths.data_root or pass --data-root)")

    out, n = render_demo(
        data_root, args.seq, args.fast, args.accurate, args.detections_dir,
        args.out, latency_csv=args.latency_csv, hardware=args.hardware,
        speed=args.speed, a=args.a, fps=args.fps, max_frames=args.max_frames,
        conf=args.conf)
    secs = n / max(args.fps, 1)
    print(f"wrote {out}  ({n} frames, ~{secs:.1f}s @ {args.fps} fps)")
    print("For H.264 (spec): ffmpeg -y -i "
          f"{out} -c:v libx264 -preset veryfast -pix_fmt yuv420p "
          f"{os.path.splitext(out)[0]}_h264.mp4")


if __name__ == "__main__":
    main()
