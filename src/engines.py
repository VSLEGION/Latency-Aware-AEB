"""engines.py — shared helpers for weights paths, precisions, and image size.

With the laptop/TensorRT setup (BUILD_SPEC Step 3a/3b) a config's weights depend
on its precision:
    fp32 -> PyTorch .pt
    fp16 -> TensorRT engine  {model}_fp16.engine
    int8 -> TensorRT engine  {model}_int8.engine
and the image size is a fixed (height, width) = (384, 1280), not a scalar.

detect.py and latency.py both use these so the rules live in one place.
"""

from __future__ import annotations

import os
from typing import Tuple, Union

DEFAULT_IMGSZ = (384, 1280)
ENGINE_PRECISIONS = ("fp16", "int8")


def parse_imgsz(cfg: dict) -> Union[int, Tuple[int, int]]:
    """Return imgsz as (h, w) tuple, or an int if the config gives a scalar."""
    v = cfg.get("imgsz", list(DEFAULT_IMGSZ))
    if isinstance(v, (list, tuple)):
        return (int(v[0]), int(v[1]))
    return int(v)


def imgsz_label(imgsz) -> str:
    if isinstance(imgsz, (list, tuple)):
        return f"{int(imgsz[0])}x{int(imgsz[1])}"
    return str(int(imgsz))


def uses_engine(prec: str) -> bool:
    return prec in ENGINE_PRECISIONS


def engine_name(model: str, prec: str) -> str:
    return f"{model}_{prec}.engine"


def weights_path(model: str, prec: str, cfg: dict) -> str:
    """Path to the weights/engine for a (model, precision)."""
    paths = cfg.get("paths", {}) or {}
    if uses_engine(prec):
        edir = paths.get("engines_dir", "results/engines")
        return os.path.join(edir, engine_name(model, prec))
    wdir = paths.get("weights_dir", "") or ""
    return os.path.join(wdir, f"{model}.pt") if wdir else f"{model}.pt"
