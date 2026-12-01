"""plots.py — all figures for the talk (BUILD_SPEC Step 7).

One clean 300-dpi PNG per figure, large fonts, short titles. Every figure reads
only from results/*.csv (produced by the scripts), so no number is hand-typed.

    F1  AP50 vs p99 latency      (color = hardware, marker = model)
    F2  recall vs range          (one line per model, R_m marked)
    F3  safety margin M(v)        <-- the main result (panel per hardware)
    F4  rank table               (AP rank vs v_max rank per hardware)
    F5  v* vs latency scale       (band for real driving speeds)

Each figure function is independent and skips gracefully if its CSV is missing.
"""

from __future__ import annotations

import argparse
import os
from typing import Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src import braking

HIGHWAY_BAND = (25.0, 35.0)      # m/s, typical highway speeds (F3)
REAL_SPEED_BAND = (15.0, 35.0)   # m/s, real driving speeds (F5)
MODEL_COLORS = ["#1f77b4", "#d62728", "#2ca02c", "#9467bd", "#ff7f0e"]
MODEL_MARKERS = ["o", "s", "^", "D", "v"]


def _style():
    plt.rcParams.update({
        "figure.dpi": 120, "savefig.dpi": 300,
        "font.size": 14, "axes.titlesize": 16, "axes.labelsize": 14,
        "legend.fontsize": 11, "axes.grid": True, "grid.alpha": 0.3,
    })


def _read(results_dir: str, name: str) -> Optional[pd.DataFrame]:
    path = os.path.join(results_dir, name)
    if not os.path.exists(path):
        print(f"  (skip: {name} not found)")
        return None
    return pd.read_csv(path)


def _model_style(models):
    models = list(dict.fromkeys(models))
    return ({m: MODEL_COLORS[i % len(MODEL_COLORS)] for i, m in enumerate(models)},
            {m: MODEL_MARKERS[i % len(MODEL_MARKERS)] for i, m in enumerate(models)})


def _save(fig, figures_dir: str, name: str) -> str:
    os.makedirs(figures_dir, exist_ok=True)
    path = os.path.join(figures_dir, name)
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    print(f"  wrote {path}")
    return path


# --- F1: AP50 vs p99 latency ------------------------------------------------
def fig_ap_vs_latency(results_dir, figures_dir):
    ap = _read(results_dir, "ap.csv")
    lat = _read(results_dir, "latency.csv")
    if ap is None or lat is None:
        return None
    df = lat.merge(ap[["model", "prec", "ap50"]], on=["model", "prec"], how="inner")
    _, markers = _model_style(df["model"])
    hardwares = list(dict.fromkeys(df["hardware"]))
    hw_colors = {h: MODEL_COLORS[i % len(MODEL_COLORS)] for i, h in enumerate(hardwares)}

    fig, ax = plt.subplots(figsize=(8, 6))
    for _, r in df.iterrows():
        filled = str(r["prec"]).lower() == "fp32"
        ax.scatter(r["p99_ms"], r["ap50"], s=160,
                   marker=markers[r["model"]],
                   facecolors=hw_colors[r["hardware"]] if filled else "none",
                   edgecolors=hw_colors[r["hardware"]], linewidths=2, zorder=3)
    ax.set_xscale("log")
    ax.set_xlabel("p99 latency (ms, log)")
    ax.set_ylabel("AP50")
    ax.set_title("Accuracy vs latency")
    hw_handles = [plt.Line2D([0], [0], marker="o", color="w",
                  markerfacecolor=hw_colors[h], markersize=12, label=h)
                  for h in hardwares]
    md_handles = [plt.Line2D([0], [0], marker=markers[m], color="gray",
                  linestyle="none", markersize=11, label=m)
                  for m in dict.fromkeys(df["model"])]
    leg1 = ax.legend(handles=hw_handles, title="hardware", loc="lower left")
    ax.add_artist(leg1)
    ax.legend(handles=md_handles, title="model (filled=fp32, open=fp16)",
              loc="lower right")
    return _save(fig, figures_dir, "F1_ap_vs_latency.png")


# --- F2: recall vs range ----------------------------------------------------
def fig_recall_range(results_dir, figures_dir, prec="fp32"):
    rr = _read(results_dir, "recall_range.csv")
    ap = _read(results_dir, "ap.csv")
    if rr is None:
        return None
    rr = rr[rr["prec"] == prec]
    colors, markers = _model_style(rr["model"])

    fig, ax = plt.subplots(figsize=(8, 6))
    for model, sub in rr.groupby("model"):
        sub = sub.sort_values("bin_center")
        rec = pd.to_numeric(sub["recall"], errors="coerce")
        ax.plot(sub["bin_center"], rec, marker=markers[model], color=colors[model],
                label=model, linewidth=2)
        if ap is not None:
            row = ap[(ap["model"] == model) & (ap["prec"] == prec)]
            if len(row):
                R_m = float(row["R_m_05"].iloc[0])
                ax.axvline(R_m, color=colors[model], linestyle=":", alpha=0.7)
                ax.annotate(f"R_m={R_m:.0f}", (R_m, 0.05), color=colors[model],
                            rotation=90, va="bottom", fontsize=10)
    ax.axhline(0.5, color="k", linestyle="--", alpha=0.6, label="recall=0.5")
    ax.set_xlabel("range (m)")
    ax.set_ylabel("recall")
    ax.set_ylim(0, 1.02)
    ax.set_title(f"Detection horizon ({prec})")
    ax.legend(loc="upper right")
    return _save(fig, figures_dir, "F2_recall_range.png")


# --- F3: safety margin M(v) — THE MAIN RESULT -------------------------------
def fig_safety_margin(results_dir, figures_dir, vmax_speed=40.0):
    br = _read(results_dir, "braking.csv")
    cross = _read(results_dir, "crossovers.csv")
    if br is None:
        return None
    hardwares = list(dict.fromkeys(br["hardware"]))
    colors, _ = _model_style(br["model"])
    v = np.linspace(0, vmax_speed, 400)

    fig, axes = plt.subplots(1, len(hardwares), figsize=(7 * len(hardwares), 6),
                             squeeze=False)
    for ax, hw in zip(axes[0], hardwares):
        sub = br[br["hardware"] == hw]
        for _, r in sub.iterrows():
            a = float(r["a"]); T = float(r["T_mh_s"]); R = float(r["R_m"])
            M = R - np.array([braking.stopping_distance(vi, T, a) for vi in v])
            ax.plot(v, M, color=colors[r["model"]], linewidth=2.5, label=r["model"])
        # crossover markers (same-prec pairs, within view)
        if cross is not None:
            cs = cross[cross["hardware"] == hw]
            for _, cr in cs.iterrows():
                if str(cr.get("same_prec", True)) not in ("True", "true", "1", "True"):
                    continue
                vs = pd.to_numeric(pd.Series([cr["v_star"]]), errors="coerce").iloc[0]
                if vs is None or np.isnan(vs) or not (0 <= vs <= vmax_speed):
                    continue
                model, prec = str(cr["accurate"]).rsplit("_", 1)
                rr = sub[(sub["model"] == model) & (sub["prec"] == prec)]
                if not len(rr):
                    continue
                a = float(rr["a"].iloc[0]); T = float(rr["T_mh_s"].iloc[0])
                R = float(rr["R_m"].iloc[0])
                Mv = R - braking.stopping_distance(vs, T, a)
                ax.plot(vs, Mv, "k*", markersize=16, zorder=5)
                ax.annotate(f"v*={vs:.0f}", (vs, Mv), textcoords="offset points",
                            xytext=(6, 6), fontsize=10, fontweight="bold")
        ax.axhline(0, color="k", linewidth=1.5)          # 0-margin line
        ax.axvspan(*HIGHWAY_BAND, color="orange", alpha=0.15)  # highway band
        ax.set_title(hw)
        ax.set_xlabel("speed v (m/s)")
        ax.set_ylabel("safety margin M(v) = R_m − S(v)   [m]")
        ax.legend(loc="lower left")
    fig.suptitle("Safety margin vs speed  (above 0 = stops in time)",
                 fontsize=18, y=1.02)
    return _save(fig, figures_dir, "F3_safety_margin.png")


# --- F4: rank table ---------------------------------------------------------
def fig_rank_table(results_dir, figures_dir):
    rk = _read(results_dir, "ranks.csv")
    if rk is None:
        return None
    hardwares = list(dict.fromkeys(rk["hardware"]))
    fig, axes = plt.subplots(len(hardwares), 1,
                             figsize=(7, 1.2 + 0.9 * len(hardwares) *
                                      max(1, rk.groupby("hardware").size().max() / 2)),
                             squeeze=False)
    for ax, hw in zip(axes[:, 0], hardwares):
        ax.axis("off")
        sub = rk[rk["hardware"] == hw].sort_values("rank_ap")
        cells, colors = [], []
        for _, r in sub.iterrows():
            flip = int(r["rank_ap"]) != int(r["rank_vmax"])
            cells.append([f"{r['model']}_{r['prec']}", f"{r['ap50']:.3f}",
                          int(r["rank_ap"]), int(r["rank_vmax"]),
                          "FLIP" if flip else ""])
            colors.append(["#ffe0e0" if flip else "white"] * 5)
        tbl = ax.table(cellText=cells,
                       colLabels=["config", "AP50", "AP rank", "v_max rank", ""],
                       cellColours=colors, loc="center", cellLoc="center")
        tbl.auto_set_font_size(False)
        tbl.set_fontsize(11)
        tbl.scale(1, 1.6)
        ax.set_title(hw, fontsize=14, fontweight="bold")
    fig.suptitle("AP rank vs braking-safety (v_max) rank", fontsize=16, y=1.0)
    return _save(fig, figures_dir, "F4_rank_table.png")


# --- F5: v* vs latency scale ------------------------------------------------
def fig_vstar_scale(results_dir, figures_dir):
    vs = _read(results_dir, "vstar_scale.csv")
    if vs is None:
        return None
    vs = vs.copy()
    vs["v_star_num"] = pd.to_numeric(vs["v_star"], errors="coerce")
    fig, ax = plt.subplots(figsize=(8, 6))
    pairs = list(dict.fromkeys(zip(vs["accurate"], vs["fast"])))
    for i, (acc, fast) in enumerate(pairs):
        sub = vs[(vs["accurate"] == acc) & (vs["fast"] == fast)].sort_values("scale")
        ax.plot(sub["scale"], sub["v_star_num"], marker="o",
                color=MODEL_COLORS[i % len(MODEL_COLORS)], linewidth=2,
                label=f"{acc} vs {fast}")
    ax.axhspan(*REAL_SPEED_BAND, color="green", alpha=0.12,
               label="real driving speeds")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("latency scale factor (slower hardware →)")
    ax.set_ylabel("crossover speed v* (m/s)")
    ax.set_title("v* falls as hardware slows")
    ax.legend(loc="upper right", fontsize=9)
    return _save(fig, figures_dir, "F5_vstar_scale.png")


# --- F6: AP vs streaming AP (Phase B 10.2) ----------------------------------
def fig_streaming_ap(results_dir, figures_dir):
    sa = _read(results_dir, "streaming_ap.csv")
    if sa is None:
        return None
    sa = sa.copy()
    sa["config"] = sa["model"].astype(str) + "_" + sa["prec"].astype(str)
    hardwares = list(dict.fromkeys(sa["hardware"]))
    fig, axes = plt.subplots(1, len(hardwares), figsize=(6 * len(hardwares), 5),
                             squeeze=False, sharey=True)
    for ax, hw in zip(axes[0], hardwares):
        sub = sa[sa["hardware"] == hw]
        x = np.arange(len(sub))
        ax.bar(x - 0.2, sub["ap50"], 0.4, label="AP50", color="#1f77b4")
        ax.bar(x + 0.2, sub["sap50"], 0.4, label="sAP50", color="#d62728")
        ax.set_xticks(x)
        ax.set_xticklabels(sub["config"], rotation=30, ha="right", fontsize=9)
        ax.set_title(hw)
        ax.set_ylabel("AP")
        ax.legend()
    fig.suptitle("Offline AP vs streaming AP (latency-aware)", fontsize=16, y=1.02)
    return _save(fig, figures_dir, "F6_streaming_ap.png")


# --- F7: monocular range error per bin (Phase B 10.3) -----------------------
def fig_range_error(results_dir, figures_dir):
    re = _read(results_dir, "range_error.csv")
    if re is None:
        return None
    re = re.copy()
    for col in ("median_abs_err", "p95_abs_err"):
        re[col] = pd.to_numeric(re[col], errors="coerce")
    routes = list(dict.fromkeys(re["route"]))
    fig, ax = plt.subplots(figsize=(8, 6))
    for i, route in enumerate(routes):
        sub = re[re["route"] == route].sort_values("bin_center")
        color = MODEL_COLORS[i % len(MODEL_COLORS)]
        ax.plot(sub["bin_center"], sub["median_abs_err"], marker="o",
                color=color, linewidth=2, label=f"{route} (median)")
        ax.plot(sub["bin_center"], sub["p95_abs_err"], marker="^", linestyle="--",
                color=color, linewidth=1.5, alpha=0.7, label=f"{route} (p95)")
    ax.set_xlabel("GT range (m)")
    ax.set_ylabel("absolute range error (m)")
    ax.set_title("Monocular range error by distance")
    ax.legend(loc="upper left", fontsize=9)
    return _save(fig, figures_dir, "F7_range_error.png")


def main(argv=None):
    ap = argparse.ArgumentParser(description="Render all figures (Step 7).")
    ap.add_argument("--results", default="results")
    ap.add_argument("--figures", default="figures")
    args = ap.parse_args(argv)
    _style()
    print("rendering figures:")
    fig_ap_vs_latency(args.results, args.figures)
    fig_recall_range(args.results, args.figures)
    fig_safety_margin(args.results, args.figures)
    fig_rank_table(args.results, args.figures)
    fig_vstar_scale(args.results, args.figures)
    fig_streaming_ap(args.results, args.figures)
    fig_range_error(args.results, args.figures)
    print("done.")


if __name__ == "__main__":
    main()
