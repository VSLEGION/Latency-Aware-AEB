"""Tests for analyze.py (BUILD_SPEC Step 6).

The fixture reproduces the project's headline claim: a more-accurate-but-slower
model (m) beats a fast model (n) on the GPU, but on the slow CPU proxy the
v_max ranking flips (n becomes the safer choice) even though m still wins AP.
"""

import numpy as np

from src import analyze, braking


def _fixture():
    ap = {
        ("n", "fp32"): {"ap50": 0.5, "R_m": 40.0, "R_m_07": 35.0},
        ("m", "fp32"): {"ap50": 0.8, "R_m": 55.0, "R_m_07": 50.0},
    }
    latency = [
        # fast GPU: tiny latency gap between n and m
        {"hardware": "gpu", "model": "n", "prec": "fp32",
         "p50_ms": 8, "p99_ms": 10, "mean_ms": 9},
        {"hardware": "gpu", "model": "m", "prec": "fp32",
         "p50_ms": 16, "p99_ms": 20, "mean_ms": 18},
        # slow CPU proxy: m is much slower than n
        {"hardware": "cpu4_embedded_proxy", "model": "n", "prec": "fp32",
         "p50_ms": 80, "p99_ms": 100, "mean_ms": 90},
        {"hardware": "cpu4_embedded_proxy", "model": "m", "prec": "fp32",
         "p50_ms": 500, "p99_ms": 600, "mean_ms": 550},
    ]
    return ap, latency


def test_build_configs_matches_braking_math():
    ap, latency = _fixture()
    configs = analyze.build_configs(ap, latency, a=6.0, t_sys=0.4)
    assert len(configs) == 4
    gpu_m = next(c for c in configs if c["hardware"] == "gpu" and c["model"] == "m")
    # T = p99 + t_drop(p50<0.1 -> 0) + 0.4 = 0.02 + 0.4 = 0.42
    assert np.isclose(gpu_m["T_mh_s"], 0.42, atol=1e-6)
    assert np.isclose(gpu_m["v_max"], braking.v_max(55.0, 0.42, 6.0), atol=1e-6)

    cpu_m = next(c for c in configs
                 if c["hardware"].startswith("cpu") and c["model"] == "m")
    # p50=0.5 > 0.1 -> t_drop = 2*0.4 = 0.8 ; T = 0.6 + 0.8 + 0.4 = 1.8
    assert np.isclose(cpu_m["t_drop_s"], 0.8, atol=1e-6)
    assert np.isclose(cpu_m["T_mh_s"], 1.8, atol=1e-6)


def test_rank_flip_gpu_vs_cpu():
    ap, latency = _fixture()
    configs = analyze.build_configs(ap, latency)
    flips = analyze.ranking_flips(configs)
    assert flips["gpu"] is False               # accuracy wins on GPU
    assert flips["cpu4_embedded_proxy"] is True  # speed wins on the proxy

    ranked = analyze.rank_configs(configs)
    cpu = {c["model"]: c for c in ranked if c["hardware"].startswith("cpu")}
    assert cpu["m"]["rank_ap"] == 1            # m best by accuracy
    assert cpu["n"]["rank_vmax"] == 1          # n best by braking safety


def test_crossovers_realistic_on_cpu_unrealistic_on_gpu():
    ap, latency = _fixture()
    configs = analyze.build_configs(ap, latency)
    rows = {r["hardware"]: r for r in analyze.pairwise_crossovers(configs)}

    cpu = rows["cpu4_embedded_proxy"]
    assert cpu["accurate"] == "m_fp32" and cpu["fast"] == "n_fp32"
    # v* = (55-40)/(1.8-0.5) = 11.54 m/s -> real driving speed, speed wins
    assert np.isclose(cpu["v_star"], 15.0 / 1.3, atol=0.05)

    gpu = rows["gpu"]
    # v* = (55-40)/(0.42-0.41) = 1500 m/s -> unreachable, accuracy wins
    assert gpu["v_star"] > 500


def test_crossover_none_when_accurate_also_faster():
    configs = [
        {"hardware": "h", "model": "A", "prec": "fp32", "R_m": 55.0,
         "T_mh_s": 0.4, "ap50": 0.8, "v_max": 0.0},
        {"hardware": "h", "model": "B", "prec": "fp32", "R_m": 40.0,
         "T_mh_s": 0.5, "ap50": 0.5, "v_max": 0.0},
    ]
    row = analyze.pairwise_crossovers(configs)[0]
    assert row["accurate"] == "A_fp32"
    assert row["v_star"] == "none"             # A dominates (more accurate AND faster)


def test_sweep_a_changes_vmax():
    ap, latency = _fixture()
    configs = analyze.build_configs(ap, latency)
    rows = analyze.sweep_a(configs, [4.8, 6.0, 7.2])
    assert len(rows) == len(configs) * 3
    one = [r for r in rows if r["hardware"] == "gpu" and r["model"] == "m"]
    vmaxes = {r["a"]: r["v_max"] for r in one}
    assert vmaxes[7.2] > vmaxes[6.0] > vmaxes[4.8]  # harder braking -> faster ok


def test_vstar_falls_as_latency_scales():
    ap, latency = _fixture()
    base = analyze.pick_base_hardware(latency)
    assert base == "gpu"                       # fastest non-CPU
    rows = analyze.sweep_latency_scale(ap, latency, base, [1, 2, 5, 10, 20])
    vstar = {r["scale"]: r["v_star"] for r in rows}
    # as the base hardware is slowed, the crossover drops toward real speeds
    assert vstar[1] > vstar[20]
