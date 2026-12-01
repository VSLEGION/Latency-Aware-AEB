"""smoke_local.py — run the WHOLE pipeline on synthetic data, no GPU/KITTI needed.

This is a developer sanity tool, NOT part of the experiment. It fabricates a tiny
KITTI-shaped dataset (moving cars), fake detections for 3 models, and fake latency
numbers, then runs metrics -> analyze -> bootstrap -> streaming_ap -> plots -> demo.
Everything lands in ./smoke_out so you can open the CSVs, the F1-F6 PNGs, and the
demo MP4 and see what the real run will produce.

    python scripts/smoke_local.py
    # then open smoke_out/figures/*.png and smoke_out/demo.mp4

The real experiment uses real KITTI + real GPU/CPU runs; see README "How to reproduce".
"""

import csv
import math
import os
import sys

import numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)

from src import analyze, bootstrap, demo, metrics, plots, streaming_ap  # noqa: E402

OUT = os.path.join(HERE, "smoke_out")
KITTI = os.path.join(OUT, "kitti")
DET = os.path.join(OUT, "results", "detections")
RAW = os.path.join(OUT, "results", "latency_raw")
RES = os.path.join(OUT, "results")
FIG = os.path.join(OUT, "figures")

F = 721.5377           # focal length
SEQS = ["0000", "0001", "0002"]
N_FRAMES = 16
# per-model detection horizon and latency (gpu p50/p99, cpu p50/p99 in ms)
MODELS = {
    "yolo11n": dict(reach=26, gpu=(8, 10), cpu=(80, 100)),
    "yolo11s": dict(reach=42, gpu=(14, 18), cpu=(260, 330)),
    "yolo11m": dict(reach=56, gpu=(16, 20), cpu=(500, 600)),
}


def box_from_range(cx, rng):
    """A car at range rng gets a box whose height follows d = f*1.5/h_px."""
    h = max(F * 1.5 / rng, 6.0)
    w = h * 0.85
    y2 = 180
    return [cx - w / 2, y2 - h, cx + w / 2, y2]


def build_dataset():
    for d in (DET, RAW, FIG):
        os.makedirs(d, exist_ok=True)
    # tracks: (lane_cx, start_range) approaching ~1.6 m/frame
    tracks = [(120, 52), (300, 40), (480, 30), (560, 18)]
    rng = np.random.default_rng(0)
    det_rows = {m: [] for m in MODELS}

    for seq in SEQS:
        img_d = os.path.join(KITTI, "data_tracking_image_2", "training", "image_02", seq)
        lbl_d = os.path.join(KITTI, "data_tracking_label_2", "training", "label_02")
        cal_d = os.path.join(KITTI, "data_tracking_calib", "training", "calib")
        for d in (img_d, lbl_d, cal_d):
            os.makedirs(d, exist_ok=True)
        with open(os.path.join(cal_d, f"{seq}.txt"), "w") as fh:
            fh.write(f"P2: {F} 0 609.6 0 0 {F} 172.9 0 0 0 1 0\n")

        lines = []
        for f in range(N_FRAMES):
            img = np.full((200, 640, 3), (45, 45, 48), np.uint8)
            img[180:, :] = (90, 90, 95)
            Image.fromarray(img).save(os.path.join(img_d, f"{f:06d}.png"))
            for ti, (cx, r0) in enumerate(tracks):
                r = max(r0 - f * 1.6, 4.0)
                x1, y1, x2, y2 = box_from_range(cx, r)
                lines.append(f"{f} {ti} Car 0 0 0 {x1:.1f} {y1:.1f} {x2:.1f} "
                             f"{y2:.1f} 1.5 1.6 4 0 1.5 {r:.1f} 0\n")
                for m, spec in MODELS.items():
                    # detected if within the model's horizon (soft edge + noise)
                    if r <= spec["reach"] + rng.normal(0, 2.5):
                        det_rows[m].append((seq, f, round(x1, 1), round(y1, 1),
                                            round(x2, 1), round(y2, 1),
                                            round(float(0.6 + rng.random() * 0.39), 3), 2))
        with open(os.path.join(lbl_d, f"{seq}.txt"), "w") as fh:
            fh.writelines(lines)

    for m, rows in det_rows.items():
        with open(os.path.join(DET, f"{m}_fp32.csv"), "w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["seq", "frame", "x1", "y1", "x2", "y2", "score", "cls"])
            w.writerows(rows)

    # latency.csv + raw samples
    lat = os.path.join(RES, "latency.csv")
    with open(lat, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["timestamp", "hardware", "device_name", "model", "prec",
                    "imgsz", "n", "p50_ms", "p99_ms", "mean_ms", "min_ms", "std_ms"])
        for m, spec in MODELS.items():
            for hw, (p50, p99) in (("gpu_hpc", spec["gpu"]),
                                   ("cpu4_embedded_proxy", spec["cpu"])):
                w.writerow(["t", hw, "dev", m, "fp32", 1280, 500, p50, p99,
                            (p50 + p99) / 2, p50 - 1, 5])
                lo, hi = p50 / 1e3, p99 / 1e3
                np.save(os.path.join(RAW, f"{hw}_{m}_fp32.npy"),
                        lo + rng.random(500) * (hi - lo) * 1.3)
    return lat


def main():
    print(f"building synthetic dataset in {OUT} ...")
    lat_csv = build_dataset()
    seqs = metrics.kitti.list_sequences(KITTI)
    gt_index = metrics.build_gt_index(KITTI, seqs)

    print("metrics  -> ap.csv, recall_range.csv")
    metrics.main(["--data-root", KITTI, "--detections-dir", DET, "--out", RES,
                  "--config", "none"])
    print("analyze  -> braking/crossovers/ranks/sensitivity/vstar_scale.csv")
    analyze.main(["--ap", os.path.join(RES, "ap.csv"), "--latency", lat_csv,
                  "--out", RES, "--config", "none"])
    print("bootstrap-> ci.csv")
    bootstrap.main(["--data-root", KITTI, "--detections-dir", DET,
                    "--latency", lat_csv, "--out", os.path.join(RES, "ci.csv"),
                    "--n-boot", "200", "--config", "none"])
    print("streaming-> streaming_ap.csv")
    streaming_ap.main(["--data-root", KITTI, "--detections-dir", DET,
                       "--latency-raw", RAW, "--latency-csv", lat_csv,
                       "--out", os.path.join(RES, "streaming_ap.csv"),
                       "--config", "none"])
    print("plots    -> F1..F6")
    plots.main(["--results", RES, "--figures", FIG])
    print("demo     -> demo.mp4")
    demo.render_demo(KITTI, 0, "yolo11n_fp32", "yolo11m_fp32", DET,
                     os.path.join(OUT, "demo.mp4"), latency_csv=lat_csv,
                     hardware="cpu4_embedded_proxy", speed=25, fps=8,
                     max_frames=N_FRAMES)

    print("\nDONE. Open these:")
    print(f"  CSVs:    {RES}")
    print(f"  Figures: {FIG}  (F1..F6 .png)")
    print(f"  Video:   {os.path.join(OUT, 'demo.mp4')}")


if __name__ == "__main__":
    main()
