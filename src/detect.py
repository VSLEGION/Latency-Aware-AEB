"""detect.py — run a pretrained YOLO detector over KITTI and save detections.

BUILD_SPEC Step 3. One config = one (model, precision). Runs on the HPC GPU via
slurm/detect.sbatch. No training; COCO-pretrained weights only.

Saves results/detections/{model}_{prec}.csv with columns:
    seq, frame, x1, y1, x2, y2, score, cls
We keep only COCO vehicle classes (car=2, bus=5, truck=7) and treat them
class-agnostically against GT vehicles later (metrics.py).

Settings (from configs/exp.yaml): imgsz=1280 (far cars vanish at 640),
conf=0.001 (low, so the AP sweep has the full precision/recall curve),
iou=0.7 (NMS). fp16 => Ultralytics half=True (GPU only).

The heavy YOLO import is lazy so this module (and its pure helpers) import fine
on a machine without Ultralytics/CUDA, which is what the unit tests rely on.
"""

from __future__ import annotations

import argparse
import csv
import os
from typing import List, Sequence, Tuple

try:
    import yaml  # optional at import time; required by the CLI
except Exception:  # pragma: no cover
    yaml = None

from src import engines, kitti, runlog

DET_HEADER = ["seq", "frame", "x1", "y1", "x2", "y2", "score", "cls"]
DEFAULT_VEHICLE_CLASSES = (2, 5, 7)  # COCO car, bus, truck


def extract_vehicle_rows(
    seq: str,
    frame: int,
    xyxy: Sequence[Sequence[float]],
    conf: Sequence[float],
    cls: Sequence[float],
    vehicle_classes: Sequence[int] = DEFAULT_VEHICLE_CLASSES,
) -> List[tuple]:
    """Turn one frame's raw detections into CSV rows, keeping only vehicles.

    `xyxy` are pixel boxes (x1,y1,x2,y2); `conf` scores; `cls` COCO class ids.
    """
    keep = set(int(c) for c in vehicle_classes)
    rows: List[tuple] = []
    for box, s, c in zip(xyxy, conf, cls):
        ci = int(c)
        if ci in keep:
            x1, y1, x2, y2 = (float(box[0]), float(box[1]),
                              float(box[2]), float(box[3]))
            rows.append((str(seq), int(frame), round(x1, 2), round(y1, 2),
                         round(x2, 2), round(y2, 2), round(float(s), 5), ci))
    return rows


def write_detections_csv(rows: Sequence[tuple], path: str) -> str:
    os.makedirs(os.path.dirname(os.path.abspath(path)) or ".", exist_ok=True)
    with open(path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(DET_HEADER)
        w.writerows(rows)
    return path


def read_detections_csv(path: str) -> List[dict]:
    with open(path, "r", newline="") as fh:
        return list(csv.DictReader(fh))


def run_config(
    model_name: str,
    prec: str,
    cfg: dict,
    data_root: str,
    out_dir: str = "results/detections",
    device: int = 0,
    limit_frames: int | None = None,
    hardware: str | None = None,
) -> Tuple[str, int]:
    """Run one (model, precision) over all configured sequences; save a CSV.

    Returns (csv_path, num_rows). `limit_frames` caps frames per sequence for a
    quick interactive smoke test before launching the full sbatch.
    """
    from ultralytics import YOLO  # lazy: needs GPU env

    weights = engines.weights_path(model_name, prec, cfg)
    imgsz = engines.parse_imgsz(cfg)
    # fp16/int8 use TensorRT engines (precision baked in); half only applies to a
    # .pt fallback for fp16.
    half = prec == "fp16" and str(weights).endswith(".pt")
    conf = float(cfg.get("conf_ap", 0.001))
    iou = float(cfg.get("iou_nms", 0.7))
    veh = cfg.get("coco_vehicle_classes", DEFAULT_VEHICLE_CLASSES)
    seqs = cfg.get("sequences", kitti.list_sequences(data_root))

    model = YOLO(weights)
    rows: List[tuple] = []
    for seq in seqs:
        n = 0
        for fr in kitti.iter_frames(data_root, seq):
            res = model.predict(fr.image_path, imgsz=imgsz, conf=conf, iou=iou,
                                half=half, device=device, verbose=False)[0]
            b = res.boxes
            if b is not None and len(b) > 0:
                rows.extend(extract_vehicle_rows(
                    fr.seq, fr.frame,
                    b.xyxy.cpu().numpy(), b.conf.cpu().numpy(),
                    b.cls.cpu().numpy(), veh))
            n += 1
            if limit_frames and n >= limit_frames:
                break

    path = os.path.join(out_dir, f"{model_name}_{prec}.csv")
    write_detections_csv(rows, path)

    runlog.append_run(
        device=hardware or f"gpu{device}", model=model_name, precision=prec,
        input_res=engines.imgsz_label(imgsz),
        sequence_ids=";".join(str(s) for s in seqs),
        notes=f"detect.py -> {path} rows={len(rows)} conf={conf} iou={iou}",
    )
    return path, len(rows)


def _load_cfg(path: str) -> dict:
    if yaml is None:
        raise RuntimeError("pyyaml is required to read the config")
    with open(path, "r") as fh:
        return yaml.safe_load(fh)


def main(argv=None):
    ap = argparse.ArgumentParser(description="Run YOLO detections over KITTI (Step 3).")
    ap.add_argument("--model", required=True, help="e.g. yolo11n / yolo11s / yolo11m")
    ap.add_argument("--prec", required=True, choices=["fp32", "fp16", "int8"])
    ap.add_argument("--config", default="configs/exp.yaml")
    ap.add_argument("--data-root", default=None, help="override paths.data_root")
    ap.add_argument("--out", default="results/detections")
    ap.add_argument("--device", type=int, default=0)
    ap.add_argument("--limit-frames", type=int, default=None,
                    help="cap frames/sequence for a smoke test")
    ap.add_argument("--hardware-name", default=None)
    args = ap.parse_args(argv)

    cfg = _load_cfg(args.config)
    data_root = args.data_root or cfg.get("paths", {}).get("data_root")
    if not data_root:
        raise SystemExit("No data_root (set paths.data_root in config or pass --data-root)")

    path, n = run_config(args.model, args.prec, cfg, data_root, out_dir=args.out,
                         device=args.device, limit_frames=args.limit_frames,
                         hardware=args.hardware_name)
    print(f"wrote {path}  ({n} detection rows)")


if __name__ == "__main__":
    main()
