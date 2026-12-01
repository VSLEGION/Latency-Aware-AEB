"""Tests for detect.py and runlog.py (BUILD_SPEC Step 3).

No GPU or Ultralytics here: we inject a fake `ultralytics.YOLO` so the full
run_config path (iterate frames -> predict -> filter vehicles -> write CSV ->
log run) is exercised against the synthetic KITTI from test_kitti.
"""

import sys
import types

import numpy as np

from src import detect, runlog
from tests.test_kitti import build_synthetic_kitti


def test_extract_vehicle_rows_filters_non_vehicles():
    xyxy = [[10, 10, 40, 40], [50, 10, 90, 45], [5, 5, 12, 40]]
    conf = [0.9, 0.8, 0.7]
    cls = [2, 7, 0]  # car, truck, person
    rows = detect.extract_vehicle_rows("0000", 3, xyxy, conf, cls,
                                       vehicle_classes=(2, 5, 7))
    assert len(rows) == 2                      # person dropped
    assert {r[7] for r in rows} == {2, 7}      # cls preserved
    assert rows[0][:2] == ("0000", 3)          # seq, frame
    assert rows[0][2:6] == (10.0, 10.0, 40.0, 40.0)


def test_csv_roundtrip(tmp_path):
    rows = [("0000", 0, 1.0, 2.0, 3.0, 4.0, 0.5, 2),
            ("0000", 1, 5.0, 6.0, 7.0, 8.0, 0.9, 5)]
    path = str(tmp_path / "yolo11n_fp32.csv")
    detect.write_detections_csv(rows, path)
    back = detect.read_detections_csv(path)
    assert len(back) == 2
    assert back[0]["seq"] == "0000" and back[0]["cls"] == "2"
    assert float(back[1]["score"]) == 0.9


def test_runlog_append(tmp_path):
    runs = str(tmp_path / "runs.csv")
    header = ("run_id,date,git_sha,device,model,precision,input_res,seed,"
              "sequence_ids,latency_p50_ms,latency_p99_ms,accuracy_metric,"
              "accuracy_value,ttc_mae_s,brake_timing_err_s,missed_brakes,"
              "false_brakes_per_km,ego_speed_bin,notes\n")
    with open(runs, "w") as fh:
        fh.write(header)

    row = runlog.append_run(runs_csv=runs, device="gpu0", model="yolo11n",
                            precision="fp32", input_res=1280, notes="hi",
                            unknown_field="folded")
    assert row["model"] == "yolo11n"
    assert row["run_id"] == "1"
    assert "unknown_field=folded" in row["notes"]  # unknown kwargs folded in

    # a second append increments run_id and keeps one header line
    runlog.append_run(runs_csv=runs, device="cpu", model="yolo11s", precision="fp16")
    with open(runs) as fh:
        lines = [ln for ln in fh.read().splitlines() if ln.strip()]
    assert len(lines) == 3  # header + 2 rows


def _install_fake_ultralytics(monkeypatch, detections):
    class _T:
        def __init__(self, a): self._a = a
        def cpu(self): return self
        def numpy(self): return self._a

    class _Boxes:
        def __init__(self, xyxy, conf, cls):
            self.xyxy, self.conf, self.cls = _T(xyxy), _T(conf), _T(cls)
            self._n = len(xyxy)
        def __len__(self): return self._n

    class _Res:
        def __init__(self, boxes): self.boxes = boxes

    class YOLO:
        def __init__(self, name): self.name = name
        def predict(self, *a, **k):
            xyxy = np.array([d[:4] for d in detections], dtype=float)
            conf = np.array([d[4] for d in detections], dtype=float)
            cls = np.array([d[5] for d in detections], dtype=float)
            return [_Res(_Boxes(xyxy, conf, cls))]

    mod = types.ModuleType("ultralytics")
    mod.YOLO = YOLO
    monkeypatch.setitem(sys.modules, "ultralytics", mod)


def test_run_config_end_to_end(tmp_path, monkeypatch):
    root = build_synthetic_kitti(str(tmp_path / "kitti"))
    # fake detector returns: car(2), truck(7), person(0) -> 2 vehicles kept
    _install_fake_ultralytics(monkeypatch, [
        (10, 10, 40, 40, 0.9, 2),
        (50, 10, 90, 45, 0.8, 7),
        (5, 5, 12, 40, 0.7, 0),
    ])
    # don't touch the real runs.csv
    calls = {}
    monkeypatch.setattr(runlog, "append_run",
                        lambda **kw: calls.update(kw) or {})

    cfg = {"imgsz": 1280, "conf_ap": 0.001, "iou_nms": 0.7,
           "coco_vehicle_classes": [2, 5, 7], "sequences": ["0000"]}
    out_dir = str(tmp_path / "det")
    path, n = detect.run_config("yolo11n", "fp32", cfg, root, out_dir=out_dir)

    assert path.endswith("yolo11n_fp32.csv")
    assert n == 4                      # 2 frames x 2 vehicles
    back = detect.read_detections_csv(path)
    assert len(back) == 4
    assert all(int(r["cls"]) in (2, 5, 7) for r in back)
    assert calls.get("model") == "yolo11n"  # run was logged
