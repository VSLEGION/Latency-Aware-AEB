"""Tests for engines.py and export_trt.py pure helpers (BUILD_SPEC Step 3a/3b)."""

import os

from src import engines, export_trt


def test_parse_imgsz_tuple_and_scalar():
    assert engines.parse_imgsz({"imgsz": [384, 1280]}) == (384, 1280)
    assert engines.parse_imgsz({"imgsz": 640}) == 640
    assert engines.parse_imgsz({}) == (384, 1280)       # default


def test_imgsz_label():
    assert engines.imgsz_label((384, 1280)) == "384x1280"
    assert engines.imgsz_label(640) == "640"


def test_uses_engine_and_names():
    assert engines.uses_engine("fp16") and engines.uses_engine("int8")
    assert not engines.uses_engine("fp32")
    assert engines.engine_name("yolo11n", "fp16") == "yolo11n_fp16.engine"


def test_weights_path_by_precision():
    cfg = {"paths": {"engines_dir": "results/engines", "weights_dir": ""}}
    assert engines.weights_path("yolo11n", "fp32", cfg) == "yolo11n.pt"
    assert engines.weights_path("yolo11m", "fp16", cfg) == \
        os.path.join("results/engines", "yolo11m_fp16.engine")
    assert engines.weights_path("yolo11s", "int8", cfg) == \
        os.path.join("results/engines", "yolo11s_int8.engine")
    # weights_dir honored for fp32
    cfg2 = {"paths": {"weights_dir": "/w"}}
    assert engines.weights_path("yolo11n", "fp32", cfg2) == os.path.join("/w", "yolo11n.pt")


def test_write_calib_yaml(tmp_path):
    out = str(tmp_path / "calib.yaml")
    export_trt.write_calib_yaml(str(tmp_path / "imgs"), out)
    text = open(out).read()
    assert "path:" in text and "val:" in text and "names:" in text
    assert os.path.exists(out)


def test_export_engine_rejects_fp32():
    import pytest
    with pytest.raises(ValueError):
        export_trt.export_engine("yolo11n", "fp32", (384, 1280), "out")
