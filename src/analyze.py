"""analyze.py — join accuracy + latency into braking outcomes (BUILD_SPEC Step 6).

This is where the whole project comes together. For each (hardware, model, prec)
we combine the detection horizon R_m (from metrics.py / ap.csv) with the measured
latency (from latency.py / latency.csv) and run the braking math (braking.py):

    T_mh  = p99_latency + t_drop(p50) + t_sys          total delay
    v_max = fastest speed that still stops within R_m
    v*    = pairwise crossover speed (range gained / latency added)

Outputs:
    results/braking.csv      one row per (hardware, model, prec): R_m, T, v_max
    results/crossovers.csv   pairwise v* within each hardware
    results/ranks.csv        AP rank vs v_max rank per hardware (the rank flip)
    results/sensitivity.csv  v_max under a in {4.8, 6.0, 7.2}
    results/vstar_scale.csv  v* as H1 latency is scaled x{1,2,5,10,20} (F5)

Everything is deterministic and unit-tested; no models or hardware needed here.
"""

from __future__ import annotations

import argparse
import csv
import os
from typing import Dict, List, Optional, Tuple

from src import braking

A_SWEEP = [4.8, 6.0, 7.2]
LATENCY_SCALE = [1, 2, 5, 10, 20]


# --- loading ----------------------------------------------------------------
def load_ap(path: str) -> Dict[Tuple[str, str], dict]:
    """{(model, prec): row} from ap.csv (keeps R_m_05 as the detection horizon)."""
    out = {}
    with open(path, newline="") as fh:
        for r in csv.DictReader(fh):
            out[(r["model"], r["prec"])] = {
                "ap50": float(r["ap50"]),
                "R_m": float(r["R_m_05"]),
                "R_m_07": float(r.get("R_m_07", r["R_m_05"]) or 0.0),
            }
    return out


def load_latency(path: str) -> List[dict]:
    """Rows from latency.csv; last row wins per (hardware, model, prec)."""
    by_key: Dict[Tuple[str, str, str], dict] = {}
    with open(path, newline="") as fh:
        for r in csv.DictReader(fh):
            key = (r["hardware"], r["model"], r["prec"])
            by_key[key] = {
                "hardware": r["hardware"], "model": r["model"], "prec": r["prec"],
                "p50_ms": float(r["p50_ms"]), "p99_ms": float(r["p99_ms"]),
                "mean_ms": float(r.get("mean_ms", r["p50_ms"])),
            }
    return list(by_key.values())


# --- core combination -------------------------------------------------------
def build_configs(ap: Dict[Tuple[str, str], dict], latency_rows: List[dict],
                  a: float = braking.DEFAULT_A,
                  t_sys: float = braking.T_SYS) -> List[dict]:
    """Join AP/R_m with latency and compute T_mh and v_max per config."""
    configs = []
    for lr in latency_rows:
        apr = ap.get((lr["model"], lr["prec"]))
        if apr is None:
            continue
        p50_s = lr["p50_ms"] / 1e3
        p99_s = lr["p99_ms"] / 1e3
        T = braking.t_total(p99_s, p50_s, t_sys)
        R_m = apr["R_m"]
        configs.append({
            "hardware": lr["hardware"], "model": lr["model"], "prec": lr["prec"],
            "ap50": apr["ap50"], "R_m": R_m,
            "p50_ms": lr["p50_ms"], "p99_ms": lr["p99_ms"],
            "t_drop_s": braking.t_drop(p50_s), "t_sys_s": t_sys,
            "T_mh_s": T, "a": a, "v_max": braking.v_max(R_m, T, a),
        })
    return configs


def rank_configs(configs: List[dict]) -> List[dict]:
    """Add rank_ap and rank_vmax (1 = best) within each hardware."""
    out = []
    by_hw: Dict[str, List[dict]] = {}
    for c in configs:
        by_hw.setdefault(c["hardware"], []).append(dict(c))
    for hw, group in by_hw.items():
        for i, c in enumerate(sorted(group, key=lambda x: -x["ap50"]), 1):
            c["rank_ap"] = i
        for i, c in enumerate(sorted(group, key=lambda x: -x["v_max"]), 1):
            c["rank_vmax"] = i
        out.extend(group)
    return out


def ranking_flips(configs: List[dict]) -> Dict[str, bool]:
    """Per hardware: does ordering configs by AP differ from ordering by v_max?"""
    flips = {}
    by_hw: Dict[str, List[dict]] = {}
    for c in configs:
        by_hw.setdefault(c["hardware"], []).append(c)
    for hw, group in by_hw.items():
        order_ap = [c["model"] + "_" + c["prec"]
                    for c in sorted(group, key=lambda x: -x["ap50"])]
        order_vm = [c["model"] + "_" + c["prec"]
                    for c in sorted(group, key=lambda x: -x["v_max"])]
        flips[hw] = order_ap != order_vm
    return flips


def pairwise_crossovers(configs: List[dict]) -> List[dict]:
    """v* for every within-hardware pair. A = the more accurate (larger R_m)."""
    rows = []
    by_hw: Dict[str, List[dict]] = {}
    for c in configs:
        by_hw.setdefault(c["hardware"], []).append(c)
    for hw, group in by_hw.items():
        for i in range(len(group)):
            for j in range(i + 1, len(group)):
                ci, cj = group[i], group[j]
                # A is the more accurate (larger detection horizon)
                A, B = (ci, cj) if ci["R_m"] >= cj["R_m"] else (cj, ci)
                vs = braking.v_star(A["R_m"], B["R_m"], A["T_mh_s"], B["T_mh_s"])
                rows.append({
                    "hardware": hw,
                    "accurate": f"{A['model']}_{A['prec']}",
                    "fast": f"{B['model']}_{B['prec']}",
                    "R_A": A["R_m"], "R_B": B["R_m"],
                    "T_A": round(A["T_mh_s"], 5), "T_B": round(B["T_mh_s"], 5),
                    "v_star": "none" if vs is None else round(vs, 3),
                    "same_prec": A["prec"] == B["prec"],
                })
    return rows


# --- sensitivity sweeps -----------------------------------------------------
def sweep_a(configs: List[dict], a_values=A_SWEEP) -> List[dict]:
    """Recompute v_max under each deceleration a (R_m and T_mh unchanged)."""
    rows = []
    for c in configs:
        for a in a_values:
            rows.append({
                "hardware": c["hardware"], "model": c["model"], "prec": c["prec"],
                "a": a, "R_m": c["R_m"], "T_mh_s": round(c["T_mh_s"], 5),
                "v_max": round(braking.v_max(c["R_m"], c["T_mh_s"], a), 3),
            })
    return rows


def pick_base_hardware(latency_rows: List[dict]) -> Optional[str]:
    """Fastest non-CPU hardware (lowest mean p99) = H1 for the scale sweep."""
    agg: Dict[str, List[float]] = {}
    for lr in latency_rows:
        if "cpu" in lr["hardware"].lower():
            continue
        agg.setdefault(lr["hardware"], []).append(lr["p99_ms"])
    if not agg:  # only CPU present; fall back to any
        for lr in latency_rows:
            agg.setdefault(lr["hardware"], []).append(lr["p99_ms"])
    if not agg:
        return None
    return min(agg, key=lambda h: sum(agg[h]) / len(agg[h]))


def sweep_latency_scale(ap: Dict[Tuple[str, str], dict], latency_rows: List[dict],
                        base_hardware: str, scales=LATENCY_SCALE,
                        a: float = braking.DEFAULT_A,
                        t_sys: float = braking.T_SYS) -> List[dict]:
    """Scale the base hardware's latencies x{scales} and record pairwise v*.

    This is the F5 story: as hardware slows (scale up), v* falls into real
    driving speeds. Only same-prec model pairs are reported (clean comparison).
    """
    base_rows = [lr for lr in latency_rows if lr["hardware"] == base_hardware]
    rows = []
    for s in scales:
        scaled = [dict(lr, p50_ms=lr["p50_ms"] * s, p99_ms=lr["p99_ms"] * s,
                       hardware=f"{base_hardware}_x{s}") for lr in base_rows]
        configs = build_configs(ap, scaled, a=a, t_sys=t_sys)
        for cr in pairwise_crossovers(configs):
            if not cr["same_prec"]:
                continue
            rows.append({
                "scale": s, "prec": configs[0]["prec"] if configs else "",
                "accurate": cr["accurate"], "fast": cr["fast"],
                "R_A": cr["R_A"], "R_B": cr["R_B"],
                "T_A": cr["T_A"], "T_B": cr["T_B"], "v_star": cr["v_star"],
            })
    return rows


# --- writing ----------------------------------------------------------------
def _write(path: str, header: List[str], rows: List[dict]):
    os.makedirs(os.path.dirname(os.path.abspath(path)) or ".", exist_ok=True)
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=header)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in header})


def main(argv=None):
    try:
        import yaml
    except Exception:
        yaml = None

    ap_arg = argparse.ArgumentParser(description="Braking analysis (Step 6).")
    ap_arg.add_argument("--config", default="configs/exp.yaml")
    ap_arg.add_argument("--ap", default="results/ap.csv")
    ap_arg.add_argument("--latency", default="results/latency.csv")
    ap_arg.add_argument("--out", default="results")
    ap_arg.add_argument("--base-hardware", default=None,
                        help="hardware to scale for the v* sweep (default: fastest GPU)")
    args = ap_arg.parse_args(argv)

    cfg = {}
    if yaml and os.path.exists(args.config):
        with open(args.config) as fh:
            cfg = yaml.safe_load(fh) or {}
    a_nom = float(cfg.get("a_nominal", braking.DEFAULT_A))
    t_sys = float(cfg.get("t_sys", braking.T_SYS))
    a_sweep = cfg.get("a_sweep", A_SWEEP)
    scales = cfg.get("latency_scale", LATENCY_SCALE)

    ap = load_ap(args.ap)
    latency_rows = load_latency(args.latency)
    configs = build_configs(ap, latency_rows, a=a_nom, t_sys=t_sys)
    if not configs:
        raise SystemExit("No joinable (model,prec) between ap.csv and latency.csv")
    ranked = rank_configs(configs)

    _write(os.path.join(args.out, "braking.csv"),
           ["hardware", "model", "prec", "ap50", "R_m", "p50_ms", "p99_ms",
            "t_drop_s", "t_sys_s", "T_mh_s", "a", "v_max"],
           [{**c, "T_mh_s": round(c["T_mh_s"], 5), "t_drop_s": round(c["t_drop_s"], 5),
             "v_max": round(c["v_max"], 3)} for c in configs])

    _write(os.path.join(args.out, "crossovers.csv"),
           ["hardware", "accurate", "fast", "R_A", "R_B", "T_A", "T_B",
            "v_star", "same_prec"], pairwise_crossovers(configs))

    _write(os.path.join(args.out, "ranks.csv"),
           ["hardware", "model", "prec", "ap50", "v_max", "rank_ap", "rank_vmax"],
           [{**c, "v_max": round(c["v_max"], 3)} for c in ranked])

    _write(os.path.join(args.out, "sensitivity.csv"),
           ["hardware", "model", "prec", "a", "R_m", "T_mh_s", "v_max"],
           sweep_a(configs, a_sweep))

    base = args.base_hardware or pick_base_hardware(latency_rows)
    if base:
        _write(os.path.join(args.out, "vstar_scale.csv"),
               ["scale", "prec", "accurate", "fast", "R_A", "R_B", "T_A", "T_B",
                "v_star"],
               sweep_latency_scale(ap, latency_rows, base, scales, a_nom, t_sys))

    # The Step 6 "done when": state the rank flip per hardware.
    flips = ranking_flips(configs)
    print(f"base hardware for v* scale sweep: {base}")
    for hw, flipped in flips.items():
        print(f"[{hw}] AP ranking vs v_max ranking: "
              f"{'FLIPS' if flipped else 'same'}")
    print(f"wrote braking.csv, crossovers.csv, ranks.csv, sensitivity.csv, "
          f"vstar_scale.csv to {args.out}/")


if __name__ == "__main__":
    main()
