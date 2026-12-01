"""Tests for latency.py (BUILD_SPEC Step 5).

The timing loop and stats are pure and tested directly. run_latency is exercised
with a fake torch + fake ultralytics so the wiring (cpu threads, csv, npy, log)
is verified without a GPU.
"""

import sys
import types

import numpy as np
import pytest

from src import latency, runlog
from tests.test_kitti import build_synthetic_kitti


def test_compute_stats():
    s = np.array([0.01, 0.02, 0.03, 0.04, 0.05])  # seconds
    st = latency.compute_stats(s)
    assert st["n"] == 5
    assert np.isclose(st["p50_ms"], 30.0)
    assert np.isclose(st["mean_ms"], 30.0)
    assert np.isclose(st["min_ms"], 10.0)
    assert st["p99_ms"] > st["p50_ms"]


def test_resolve_hardware_name():
    assert latency.resolve_hardware_name("cpu", 4) == "cpu4_embedded_proxy"
    assert latency.resolve_hardware_name("cuda:0", gpu_name="NVIDIA GeForce RTX 5070 Ti") \
        == "nvidia_geforce_rtx_5070_ti"
    assert latency.resolve_hardware_name("cuda:0", override="Jetson TX1") == "jetson_tx1"


def test_validate_precision():
    with pytest.raises(ValueError):
        latency.validate_precision("cpu", "fp16")
    with pytest.raises(ValueError):
        latency.validate_precision("cpu", "int8")  # CPU proxy is fp32 only
    latency.validate_precision("cpu", "fp32")      # ok
    latency.validate_precision("cuda", "fp16")     # ok
    latency.validate_precision("cuda", "int8")     # ok


def test_measure_latency_counts_and_cycles():
    calls = {"predict": 0, "sync": 0, "paths": []}

    def predict_fn(p):
        calls["predict"] += 1
        calls["paths"].append(p)

    def sync_fn():
        calls["sync"] += 1

    frames = ["a", "b"]
    samples = latency.measure_latency(predict_fn, frames, warmup=3, timed=5,
                                      sync_fn=sync_fn)
    assert samples.shape == (5,)
    assert calls["predict"] == 3 + 5          # warmup + timed
    assert calls["sync"] == 2 * 5             # before + after each timed call
    # timed phase cycles frames: a, b, a, b, a
    assert calls["paths"][3:] == ["a", "b", "a", "b", "a"]


def test_measure_latency_requires_frames():
    with pytest.raises(ValueError):
        latency.measure_latency(lambda p: None, [], warmup=0, timed=1)


def test_save_and_write(tmp_path):
    s = np.array([0.01, 0.02, 0.03])
    raw = latency.save_raw(s, str(tmp_path / "raw"), "cpu4_embedded_proxy",
                           "yolo11n", "fp32")
    assert np.load(raw).shape == (3,)

    out = str(tmp_path / "latency.csv")
    latency.write_latency_csv(out, "cpu4_embedded_proxy", "cpu", "yolo11n",
                              "fp32", 1280, latency.compute_stats(s))
    latency.write_latency_csv(out, "cpu4_embedded_proxy", "cpu", "yolo11s",
                              "fp32", 1280, latency.compute_stats(s))
    with open(out) as fh:
        lines = [ln for ln in fh.read().splitlines() if ln.strip()]
    assert lines[0].startswith("timestamp,hardware")
    assert len(lines) == 3  # header + 2 rows


def _install_fakes(monkeypatch):
    # fake torch
    ft = types.ModuleType("torch")
    rec = {"threads": None}
    ft.set_num_threads = lambda n: rec.__setitem__("threads", n)
    ft.cuda = types.SimpleNamespace(
        is_available=lambda: False,
        synchronize=lambda: None,
        get_device_name=lambda i=0: "fake-gpu",
    )
    monkeypatch.setitem(sys.modules, "torch", ft)

    # fake ultralytics
    ul = types.ModuleType("ultralytics")

    class YOLO:
        def __init__(self, name): self.name = name
        def predict(self, *a, **k): return []

    ul.YOLO = YOLO
    monkeypatch.setitem(sys.modules, "ultralytics", ul)
    return rec


def test_run_latency_cpu_end_to_end(tmp_path, monkeypatch):
    root = build_synthetic_kitti(str(tmp_path / "kitti"))
    rec = _install_fakes(monkeypatch)
    monkeypatch.setattr(runlog, "append_run", lambda **kw: {})

    out_csv = str(tmp_path / "latency.csv")
    raw_dir = str(tmp_path / "raw")
    res = latency.run_latency(
        "yolo11n", "fp32", root, cfg={"imgsz": 64, "sequences": [0]},
        device="cpu", cpu_threads=4, warmup=2, timed=4, n_frames=2,
        out_csv=out_csv, raw_dir=raw_dir)

    assert res["hardware"] == "cpu4_embedded_proxy"
    assert res["stats"]["n"] == 4
    assert rec["threads"] == 4                     # torch.set_num_threads(4)
    assert np.load(res["raw"]).shape == (4,)
    with open(out_csv) as fh:
        lines = [ln for ln in fh.read().splitlines() if ln.strip()]
    assert len(lines) == 2                          # header + 1 row


def test_run_latency_cpu_fp16_rejected(tmp_path, monkeypatch):
    root = build_synthetic_kitti(str(tmp_path / "kitti"))
    _install_fakes(monkeypatch)
    monkeypatch.setattr(runlog, "append_run", lambda **kw: {})
    with pytest.raises(ValueError):
        latency.run_latency("yolo11n", "fp16", root, cfg={"sequences": [0]},
                            device="cpu")
