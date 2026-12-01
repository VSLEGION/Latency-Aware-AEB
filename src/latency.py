"""latency.py — perception latency timing on the current hardware (BUILD_SPEC Step 5).

For one (model, precision) on one machine: batch size 1, real KITTI frames,
imgsz=1280, 50 warmup + 500 timed predicts. We time the FULL model.predict call
(preprocess + inference + NMS), with torch.cuda.synchronize() around each timed
call on a GPU so the GPU clock is actually finished before we stop the timer.

Outputs:
    results/latency.csv                 (append one row: p50/p99/mean + hardware)
    results/latency_raw/{hw}_{model}_{prec}.npy   (every raw sample; Phase B needs them)

Hardware points (run this script once per config per machine):
    H1  HPC GPU                 fp32 + fp16   (slurm/latency.sbatch)
    H2  Laptop RTX 5070 Ti      fp32 + fp16   (WSL2)
    H3  CPU, 4 threads          fp32 only     --device cpu --cpu-threads 4
                                              -> labeled cpu4_embedded_proxy
    H4  Jetson TX1 (optional)   --hardware-name jetson_tx1

The timing loop takes injectable predict/sync callables, so the measurement
logic is unit-tested without torch or a GPU.
"""

from __future__ import annotations

import argparse
import csv
import os
import re
import time
from typing import Callable, List, Optional, Sequence

import numpy as np

from src import kitti, runlog

LATENCY_HEADER = ["timestamp", "hardware", "device_name", "model", "prec",
                  "imgsz", "n", "p50_ms", "p99_ms", "mean_ms", "min_ms", "std_ms"]


# --- pure helpers (unit-tested) ---------------------------------------------
def compute_stats(samples_sec: Sequence[float]) -> dict:
    """Summary stats in milliseconds from per-call times in seconds."""
    s = np.asarray(samples_sec, dtype=float)
    if s.size == 0:
        raise ValueError("no timing samples")
    return {
        "n": int(s.size),
        "p50_ms": float(np.percentile(s, 50)) * 1e3,
        "p99_ms": float(np.percentile(s, 99)) * 1e3,
        "mean_ms": float(s.mean()) * 1e3,
        "min_ms": float(s.min()) * 1e3,
        "std_ms": float(s.std()) * 1e3,
    }


def slugify(text: str) -> str:
    return re.sub(r"[^A-Za-z0-9]+", "_", str(text)).strip("_").lower()


def resolve_hardware_name(device: str, cpu_threads: int = 4,
                          override: Optional[str] = None,
                          gpu_name: Optional[str] = None) -> str:
    """Pick the hardware label used in latency.csv and the raw filename."""
    if override:
        return slugify(override)
    if str(device).lower().startswith("cpu"):
        return f"cpu{cpu_threads}_embedded_proxy"
    if gpu_name:
        return slugify(gpu_name)
    return "gpu"


def validate_precision(device: str, prec: str) -> None:
    if str(device).lower().startswith("cpu") and prec == "fp16":
        raise ValueError("fp16 is GPU-only; the H3 CPU proxy runs fp32 (BUILD_SPEC Step 5)")


def measure_latency(
    predict_fn: Callable[[str], object],
    frame_paths: Sequence[str],
    warmup: int = 50,
    timed: int = 500,
    sync_fn: Optional[Callable[[], None]] = None,
) -> np.ndarray:
    """Time `predict_fn` over cycled frames. Returns `timed` samples in seconds.

    `sync_fn` (e.g. torch.cuda.synchronize) is called before starting and after
    stopping each timer so GPU work is fully flushed into the measurement.
    """
    if not frame_paths:
        raise ValueError("no frames to time")
    nf = len(frame_paths)

    for i in range(warmup):           # warm up caches / CUDA kernels; not timed
        predict_fn(frame_paths[i % nf])

    samples = np.empty(timed, dtype=float)
    for i in range(timed):
        path = frame_paths[i % nf]
        if sync_fn:
            sync_fn()
        t0 = time.perf_counter()
        predict_fn(path)
        if sync_fn:
            sync_fn()
        samples[i] = time.perf_counter() - t0
    return samples


# --- IO ---------------------------------------------------------------------
def save_raw(samples: np.ndarray, raw_dir: str, hardware: str,
             model: str, prec: str) -> str:
    os.makedirs(raw_dir, exist_ok=True)
    path = os.path.join(raw_dir, f"{hardware}_{model}_{prec}.npy")
    np.save(path, np.asarray(samples, dtype=float))
    return path


def write_latency_csv(out_csv: str, hardware: str, device_name: str, model: str,
                      prec: str, imgsz: int, stats: dict) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(out_csv)) or ".", exist_ok=True)
    new = not os.path.exists(out_csv) or os.path.getsize(out_csv) == 0
    with open(out_csv, "a", newline="") as fh:
        w = csv.writer(fh)
        if new:
            w.writerow(LATENCY_HEADER)
        w.writerow([
            time.strftime("%Y-%m-%dT%H:%M:%S"), hardware, device_name, model, prec,
            imgsz, stats["n"],
            round(stats["p50_ms"], 4), round(stats["p99_ms"], 4),
            round(stats["mean_ms"], 4), round(stats["min_ms"], 4),
            round(stats["std_ms"], 4),
        ])


def collect_frames(data_root: str, sequences, n_frames: int) -> List[str]:
    """Gather up to n_frames real image paths across the given sequences."""
    paths: List[str] = []
    for seq in sequences:
        img_dir = kitti.image_dir(data_root, seq)
        if not os.path.isdir(img_dir):
            continue
        for name in sorted(os.listdir(img_dir)):
            if name.endswith((".png", ".jpg")):
                paths.append(os.path.join(img_dir, name))
                if len(paths) >= n_frames:
                    return paths
    return paths


# --- the full run (lazy torch/ultralytics) ----------------------------------
def run_latency(model_name: str, prec: str, data_root: str, cfg: dict,
                device: str = "cuda:0", cpu_threads: int = 4,
                warmup: int = 50, timed: int = 500, n_frames: int = 200,
                hardware_name: Optional[str] = None,
                out_csv: str = "results/latency.csv",
                raw_dir: str = "results/latency_raw") -> dict:
    import torch  # lazy
    from ultralytics import YOLO

    is_cpu = str(device).lower().startswith("cpu")
    validate_precision("cpu" if is_cpu else "cuda", prec)
    if is_cpu:
        torch.set_num_threads(cpu_threads)

    imgsz = int(cfg.get("imgsz", 1280))
    sequences = cfg.get("sequences") or kitti.list_sequences(data_root)
    frames = collect_frames(data_root, sequences, n_frames)
    if not frames:
        raise SystemExit(f"No frames found under {data_root}")

    model = YOLO(f"{model_name}.pt")
    half = prec == "fp16"
    ul_device = "cpu" if is_cpu else 0

    def predict_fn(path):
        model.predict(path, imgsz=imgsz, half=half, device=ul_device,
                      verbose=False)

    sync_fn = None
    gpu_name = None
    if not is_cpu and torch.cuda.is_available():
        sync_fn = torch.cuda.synchronize
        gpu_name = torch.cuda.get_device_name(0)

    samples = measure_latency(predict_fn, frames, warmup, timed, sync_fn)
    stats = compute_stats(samples)
    hw = resolve_hardware_name("cpu" if is_cpu else device, cpu_threads,
                               hardware_name, gpu_name)
    raw_path = save_raw(samples, raw_dir, hw, model_name, prec)
    write_latency_csv(out_csv, hw, gpu_name or ("cpu" if is_cpu else "gpu"),
                      model_name, prec, imgsz, stats)
    runlog.append_run(
        device=hw, model=model_name, precision=prec, input_res=imgsz,
        latency_p50_ms=round(stats["p50_ms"], 3),
        latency_p99_ms=round(stats["p99_ms"], 3),
        notes=f"latency.py -> {out_csv}; raw={raw_path}; n={stats['n']}",
    )
    return {"stats": stats, "hardware": hw, "raw": raw_path}


def _load_cfg(path: str) -> dict:
    try:
        import yaml
    except Exception:
        return {}
    if not os.path.exists(path):
        return {}
    with open(path) as fh:
        return yaml.safe_load(fh) or {}


def main(argv=None):
    ap = argparse.ArgumentParser(description="Perception latency p50/p99 (Step 5).")
    ap.add_argument("--model", required=True)
    ap.add_argument("--prec", required=True, choices=["fp32", "fp16"])
    ap.add_argument("--config", default="configs/exp.yaml")
    ap.add_argument("--data-root", default=None)
    ap.add_argument("--device", default="cuda:0", help="cuda:0 or cpu")
    ap.add_argument("--cpu-threads", type=int, default=4)
    ap.add_argument("--warmup", type=int, default=50)
    ap.add_argument("--timed", type=int, default=500)
    ap.add_argument("--n-frames", type=int, default=200)
    ap.add_argument("--hardware-name", default=None,
                    help="override label, e.g. jetson_tx1 (H4)")
    ap.add_argument("--out", default="results/latency.csv")
    ap.add_argument("--raw-dir", default="results/latency_raw")
    args = ap.parse_args(argv)

    cfg = _load_cfg(args.config)
    data_root = args.data_root or cfg.get("paths", {}).get("data_root")
    if not data_root:
        raise SystemExit("No data_root (set paths.data_root or pass --data-root)")

    out = run_latency(
        args.model, args.prec, data_root, cfg, device=args.device,
        cpu_threads=args.cpu_threads, warmup=args.warmup, timed=args.timed,
        n_frames=args.n_frames, hardware_name=args.hardware_name,
        out_csv=args.out, raw_dir=args.raw_dir)
    s = out["stats"]
    print(f"{out['hardware']}  {args.model}_{args.prec}: "
          f"p50={s['p50_ms']:.2f}ms  p99={s['p99_ms']:.2f}ms  "
          f"mean={s['mean_ms']:.2f}ms  (n={s['n']}) -> {out['raw']}")


if __name__ == "__main__":
    main()
