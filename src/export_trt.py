"""export_trt.py — build TensorRT FP16 + INT8 engines (BUILD_SPEC Step 3a).

For each model, export two TensorRT engines at the fixed input size (384, 1280):
    FP16: model.export(format="engine", half=True,  imgsz=(384,1280), device=0)
    INT8: model.export(format="engine", int8=True,  imgsz=(384,1280),
                       data=<calib yaml>, device=0)   # calibrated on KITTI *testing* frames

INT8 is calibrated on ~300 KITTI testing frames (never the evaluation frames).
We write a tiny Ultralytics dataset YAML pointing at those calibration images.

Fallback (BUILD_SPEC Step 3a): if TensorRT won't build after two tries, use
PyTorch half=True for FP16 and drop INT8 — note it in the README.

The Ultralytics import is lazy, so the pure helpers (calib YAML, engine naming)
are testable without a GPU.
"""

from __future__ import annotations

import argparse
import os
import shutil
from typing import List, Optional

from src import engines


def write_calib_yaml(calib_images_dir: str, out_yaml: str,
                     class_name: str = "vehicle") -> str:
    """Write a minimal Ultralytics dataset YAML for INT8 calibration images.

    Ultralytics reads the `val` images for calibration. We point both train/val
    at the calibration directory (testing frames), never the evaluation frames.
    """
    calib_images_dir = os.path.expanduser(calib_images_dir)
    os.makedirs(os.path.dirname(os.path.abspath(out_yaml)) or ".", exist_ok=True)
    content = (
        f"# INT8 calibration set (KITTI testing frames) — NOT evaluation data\n"
        f"path: {calib_images_dir}\n"
        f"train: .\n"
        f"val: .\n"
        f"names:\n  0: {class_name}\n"
    )
    with open(out_yaml, "w") as fh:
        fh.write(content)
    return out_yaml


def export_engine(model_name: str, prec: str, imgsz, out_dir: str,
                  device: int = 0, calib_yaml: Optional[str] = None,
                  weights: Optional[str] = None) -> str:
    """Build one TensorRT engine and move it to {out_dir}/{model}_{prec}.engine."""
    if prec not in engines.ENGINE_PRECISIONS:
        raise ValueError(f"export_engine only builds {engines.ENGINE_PRECISIONS}")
    from ultralytics import YOLO  # lazy: needs GPU + TensorRT

    os.makedirs(out_dir, exist_ok=True)
    imgsz_arg = list(imgsz) if isinstance(imgsz, (list, tuple)) else imgsz
    model = YOLO(weights or f"{model_name}.pt")

    kwargs = dict(format="engine", imgsz=imgsz_arg, device=device)
    if prec == "fp16":
        kwargs["half"] = True
    else:  # int8
        kwargs["int8"] = True
        if calib_yaml:
            kwargs["data"] = calib_yaml

    produced = model.export(**kwargs)           # returns the engine path
    target = os.path.join(out_dir, engines.engine_name(model_name, prec))
    if str(produced) != target:
        shutil.move(str(produced), target)
    return target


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
    ap = argparse.ArgumentParser(description="Build TensorRT engines (Step 3a).")
    ap.add_argument("--config", default="configs/exp.yaml")
    ap.add_argument("--models", nargs="*", default=None)
    ap.add_argument("--precisions", nargs="*", default=["fp16", "int8"])
    ap.add_argument("--device", type=int, default=0)
    args = ap.parse_args(argv)

    cfg = _load_cfg(args.config)
    models = args.models or cfg.get("models", ["yolo11n", "yolo11s", "yolo11m"])
    imgsz = engines.parse_imgsz(cfg)
    out_dir = cfg.get("paths", {}).get("engines_dir", "results/engines")
    calib_images = cfg.get("paths", {}).get("calib_images", "")

    calib_yaml = None
    if "int8" in args.precisions and calib_images:
        calib_yaml = write_calib_yaml(calib_images, os.path.join(out_dir, "calib.yaml"))
        print(f"wrote calibration yaml -> {calib_yaml}")

    for model in models:
        for prec in args.precisions:
            try:
                path = export_engine(model, prec, imgsz, out_dir,
                                     device=args.device, calib_yaml=calib_yaml)
                print(f"built {path}")
            except Exception as e:  # noqa: BLE001 — fall back and keep going
                print(f"FAILED {model} {prec}: {e}\n"
                      f"  (fallback: use PyTorch half=True for fp16, drop int8)")


if __name__ == "__main__":
    main()
