"""Smoke tests for plots.py (BUILD_SPEC Step 7).

We generate the analyze CSVs from small ap/latency fixtures, then render all five
figures and assert each PNG is produced and non-empty. (Pixel-perfect figure
content isn't asserted; the underlying numbers are covered by test_analyze.)
"""

import os

from src import analyze, plots


def _write_inputs(d):
    with open(os.path.join(d, "ap.csv"), "w") as fh:
        fh.write("model,prec,ap50,R_m_05,R_m_07,n_gt,n_det\n"
                 "yolo11n,fp32,0.50,40,35,1000,5000\n"
                 "yolo11m,fp32,0.80,55,50,1000,5400\n")
    with open(os.path.join(d, "latency.csv"), "w") as fh:
        fh.write("timestamp,hardware,device_name,model,prec,imgsz,n,"
                 "p50_ms,p99_ms,mean_ms,min_ms,std_ms\n"
                 "t,gpu,dev,yolo11n,fp32,1280,500,8,10,9,7,1\n"
                 "t,gpu,dev,yolo11m,fp32,1280,500,16,20,18,15,1\n"
                 "t,cpu4_embedded_proxy,dev,yolo11n,fp32,1280,500,80,100,90,79,5\n"
                 "t,cpu4_embedded_proxy,dev,yolo11m,fp32,1280,500,500,600,550,499,9\n")
    with open(os.path.join(d, "recall_range.csv"), "w") as fh:
        fh.write("model,prec,bin_lo,bin_hi,bin_center,n_gt,n_recalled,recall\n")
        for model, horizon in [("yolo11n", 40), ("yolo11m", 55)]:
            for c in range(2, 80, 5):
                rec = max(0.0, 1.0 - c / (horizon * 1.3))
                fh.write(f"{model},fp32,{c-2},{c+3},{c+0.5},10,"
                         f"{int(rec*10)},{round(rec,3)}\n")


def test_render_all_figures(tmp_path):
    res = str(tmp_path / "results")
    figs = str(tmp_path / "figures")
    os.makedirs(res, exist_ok=True)
    _write_inputs(res)

    # produce braking/crossovers/ranks/sensitivity/vstar_scale
    analyze.main(["--ap", os.path.join(res, "ap.csv"),
                  "--latency", os.path.join(res, "latency.csv"),
                  "--out", res, "--config", os.path.join(res, "no_such.yaml")])

    plots._style()
    outputs = [
        plots.fig_ap_vs_latency(res, figs),
        plots.fig_recall_range(res, figs),
        plots.fig_safety_margin(res, figs),
        plots.fig_rank_table(res, figs),
        plots.fig_vstar_scale(res, figs),
    ]
    assert all(o is not None for o in outputs)
    for name in ["F1_ap_vs_latency.png", "F2_recall_range.png",
                 "F3_safety_margin.png", "F4_rank_table.png",
                 "F5_vstar_scale.png"]:
        p = os.path.join(figs, name)
        assert os.path.exists(p) and os.path.getsize(p) > 0


def test_missing_csv_returns_none(tmp_path):
    empty = str(tmp_path / "empty")
    os.makedirs(empty, exist_ok=True)
    assert plots.fig_safety_margin(empty, str(tmp_path / "f")) is None
    assert plots.fig_ap_vs_latency(empty, str(tmp_path / "f")) is None
