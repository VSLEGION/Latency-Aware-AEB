# Milliseconds to Meters
### Latency-Aware Evaluation of Monocular Perception for Embedded Emergency Braking

CMPE 249 — Intelligent Autonomous Systems · San José State University, Fall 2026
Instructor: Dr. Kaikai Liu

| | |
|---|---|
| **Author** | Vaishanth Srinivasan (019156930) — solo |
| **Data** | KITTI Tracking (training split, 21 sequences) |
| **Hardware** | Laptop RTX 5070 Ti GPU — fp32 / fp16-TRT / int8-TRT (H1) · 4-thread CPU *proxy* (H2) · 2-thread CPU *proxy* (H3) · HPC GPU / Jetson TX1 (H4, optional) |
| **Runs on** | The student's laptop (Windows + WSL2); no cluster required |
| **Proposal** | [`docs/249_ISA_Proposal_VaishanthSrinivasan.pdf`](docs/249_ISA_Proposal_VaishanthSrinivasan.pdf) |

---

## The claim (one sentence)

> **Ranking perception models by accuracy is not the same as ranking them by braking safety.** Inference latency turns directly into stopping distance, and the speed `v*` at which a faster, less-accurate model becomes the *safer* choice depends on the hardware.

The braking model is a fixed **measuring instrument** — a standard, published physics model. This project does **not** propose a new collision-avoidance system, a better detector, or any trained model. It holds the instrument fixed and varies only the **model**, the **precision**, and the **hardware**.

**Falsifiability.** The claim fails if no crossover exists in the observed speed range, if the ordering is invariant to precision, or if `v*` is identical across devices. Each is a reportable outcome.

---

## Two honesty notes (read these first)

1. **Collision outcomes are *computed*, not observed.** Replayed KITTI footage cannot react to a braking decision, so safety is derived from the braking model, not measured in the world. That is exactly why the braking model is a fixed, published instrument, and why results are shown under a sensitivity sweep (and, in Phase B, three decision rules).
2. **The CPU run is a *proxy* for embedded-class compute, not a measured embedded board.** The 4-thread and 2-thread CPU points (`cpu4_embedded_proxy`, `cpu2_embedded_proxy`) stand in for a power-limited processor; neither is a Jetson. A real board (H4) can be appended later via `--hardware-name`.
3. **Laptop timing is noisy.** A laptop throttles when hot, and that noise lands straight in p99. We control it with a protocol (plugged in, Best-performance power mode, apps closed, 30 s cooldown between configs, each config run twice and the median kept, GPU temp/clock logged) — see Step 5. It is still a laptop, not a lab bench.

---

## Method (the braking math)

Scenario: the ego car drives at speed **v** toward a **stopped** vehicle (worst case for AEB). For model *m* on hardware *h*:

| Symbol | Meaning |
|---|---|
| `R_m` | **Detection horizon** — farthest range the model reliably sees cars (from KITTI labels + detections) |
| `t_mh` | Perception latency, **p99** (slowest 1% of frames), measured on device |
| `t_drop` | Camera-sync wait: `(k-1)·max(0, p50 − 0.1)`, with k = 3 confirmation frames at 10 Hz |
| `t_sys` | Fixed system delay = `0.2 + (k-1)·0.1 = 0.4 s` (same for all) |
| `a` | Max braking deceleration = `6.0 m/s²` (swept ±20%: 4.8–7.2) |

```
T_mh  = t_mh + t_drop + t_sys                      # total delay
S(v)  = v·T_mh + v² / (2a)                          # distance needed to stop
M(v)  = R_m − S(v)                                  # safety margin; ≥ 0 = stops in time
v_max = a · ( −T_mh + sqrt(T_mh² + 2·R_m/a) )       # fastest speed that still stops

v* = (R_A − R_B) / (T_A − T_B)                       # crossover: A accurate+slow vs B fast
```

**The key insight:** `a` and `t_sys` *cancel* out of `v*`, so the crossover is driven only by **(range gained) / (latency added)**. A fast GPU gives a tiny latency gap → `v*` is unrealistically high (accuracy wins). Slow embedded-class hardware gives a big latency gap → `v*` falls into real driving speeds (speed wins). If `T_A ≤ T_B` there is no crossover (A dominates); reported as `none`.

All of this lives in [`src/braking.py`](src/braking.py) and is unit-tested in [`tests/test_braking.py`](tests/test_braking.py).

---

## Pipeline

```
KITTI frames ─► detect.py ─► metrics.py ─► analyze.py ─► plots.py
 (kitti.py)     YOLO dets     AP50, R_m     T_mh, v_max   F1–F5
                              recall-range   v*, ranks
                 latency.py ─────────────────┘
                 p50 / p99 per hardware
```

| Module | Role |
|---|---|
| [`src/kitti.py`](src/kitti.py) | Load KITTI Tracking labels/calib/frames; GT boxes + ranges + ignore regions |
| [`src/export_trt.py`](src/export_trt.py) | Build TensorRT FP16 + INT8 engines (INT8 calibrated on KITTI testing frames) |
| [`src/detect.py`](src/detect.py) | Run pretrained YOLO / TRT engines (COCO weights) → detections CSV per config |
| [`src/metrics.py`](src/metrics.py) | IoU matching, AP50 (VOC), recall-vs-range, detection horizon `R_m` |
| [`src/latency.py`](src/latency.py) | p50/p99 timing per hardware; saves raw samples for Phase B |
| [`src/braking.py`](src/braking.py) | The braking math above (pure, fixed instrument) |
| [`src/analyze.py`](src/analyze.py) | Join accuracy + latency → `v_max`, pairwise `v*`, ranks, sensitivity sweeps |
| [`src/plots.py`](src/plots.py) | Figures F1–F5 |

**No training.** Detectors are COCO-pretrained (`yolo11n/s/m`, fallback `yolov8n/s/m`) at three precisions — `fp32` (PyTorch), `fp16` and `int8` (TensorRT engines), all at a fixed input size `(384, 1280)`. COCO car/bus/truck are treated as one "vehicle" class and matched class-agnostically against KITTI Car/Van.

---

## Data

KITTI Tracking **training** split, all 21 sequences (0000–0020, ~8k frames) for evaluation. Download is registration-gated (cvlibs.net, ~15 GB images). Keep it in the **WSL filesystem** (e.g. `~/data/kitti`), not under `/mnt/c` (cross-filesystem reads are very slow). Also grab ~300 frames from the **testing** sequences for INT8 calibration only (never evaluated on, never calibrated on the evaluation frames).

- **Ground truth** = classes **Car, Van**, occlusion ≤ 1. GT range = `sqrt(x² + z²)` from the 3D label (camera frame).
- **Ignore** (neither TP nor FP) = **Truck, DontCare**, plus heavily/fully occluded (2/3) Car/Van.
- Detections kept as "vehicle" = COCO **car(2), bus(5), truck(7)**.

---

## Results

Every number is produced by a script and lives in a CSV under `results/` — **no number is hand-typed** (BUILD_SPEC rule 5). After a run:

| File | Contents |
|---|---|
| `results/ap.csv` | AP50 + `R_m` per config |
| `results/recall_range.csv` | recall per 5 m range bin |
| `results/latency.csv` | p50/p99/mean per hardware |
| `results/braking.csv` | `R_m`, `T_mh`, `v_max` per config |
| `results/crossovers.csv` | pairwise `v*` per hardware |
| `results/ranks.csv` | AP rank vs `v_max` rank (the rank flip) |
| `results/sensitivity.csv`, `results/vstar_scale.csv` | sweeps over `a` and latency scale |

Figures (`figures/`, 300 dpi): **F1** accuracy vs latency · **F2** detection horizon · **F3 (main result)** safety margin vs speed with crossovers · **F4** rank table · **F5** `v*` vs latency scale · **F6** offline vs streaming AP · **F7** monocular range error.

The headline check: on the fast GPU the AP ranking and the `v_max` ranking **agree** (accuracy wins); on the CPU embedded proxy they **flip** (speed wins), and `analyze.py` prints this verdict per hardware.

---

## How to reproduce (laptop, WSL2)

**Environment** (run inside WSL2; the 5070 Ti is Blackwell, so PyTorch must be the CUDA 12.8+ build):
```bash
bash env/setup_wsl.sh          # venv, cu128 torch, ultralytics, tensorrt; writes results/env.txt
# edit configs/exp.yaml: set paths.data_root (and paths.calib_images for INT8)
```

**Everything, end to end:**
```bash
bash scripts/run_all.sh        # engines → detect → metrics → latency → analyze → Phase B → figures → demo
```

Or step by step:
```bash
pytest tests/ -q                                             # 1 · braking math + all logic (no GPU)
python -m src.kitti --data-root ~/data/kitti --samples 3      # 2 · loader check -> figures/check_gt_*.png
python -m src.export_trt --config configs/exp.yaml            # 3a · build FP16 + INT8 engines
python -m src.detect --model yolo11n --prec int8 --config configs/exp.yaml   # 3b · detections (loop 3×3)
python -m src.metrics --config configs/exp.yaml              # 4 · AP50 + R_m
python -m src.latency --model yolo11n --prec fp32 --device cuda:0 --config configs/exp.yaml  # 5 · H1 GPU
python -m src.latency --model yolo11n --prec fp32 --device cpu --cpu-threads 4 --config configs/exp.yaml  # 5 · H2 proxy
python -m src.analyze --config configs/exp.yaml             # 6 · braking analysis
python -m src.plots --results results --figures figures      # 7 · figures
```

**Latency protocol (Step 5, laptop):** plugged in, Windows power mode = Best performance, other apps closed. Each config runs **twice** with a **30 s cooldown** between (`--repeat 2 --pause 30`), and the median run (by p50) is kept; the GPU temp/SM-clock are logged to `runs.csv`. If the two p50s differ by > 10%, it warns so you can re-run cooler.

Every run appends one row to `experiments/runs.csv` (timestamp, git hash, device, model, precision, output file) — **no result counts without a row.**

---

## Known limitations

1. **Counterfactual braking.** Outcomes are computed from a fixed braking model over replayed footage, not observed; the system never actuates. Bounded by the `a` ±20% and latency-scale sweeps (and, in Phase B, three decision rules).
2. **CPU proxy, not a measured embedded board.** `cpu4_embedded_proxy` approximates power-limited compute; it is not a Jetson. H4 leaves a hook to append a real board.
3. **Stationary-obstacle scenario.** Only a stopped lead vehicle (worst case for AEB) is modeled; moving-lead dynamics are out of scope for Phase A.
4. **A single dataset.** KITTI is daytime, clear, mostly urban. Latency matters most at highway speed, so claims are bounded to the observed range (a typical-highway 30 m/s point is reported separately in Phase B).
5. **Laptop timing noise.** Latency is measured on a thermally-throttling laptop, not a lab bench. The Step 5 protocol (power mode, cooldowns, run-twice-keep-median, thermal logging) controls it, and the p50 spread across repeats is logged — but it remains a laptop. If TensorRT INT8 won't build on this hardware, the fallback is PyTorch FP16 with INT8 dropped (noted in `runs.csv`).

---

## Repository layout

```
.
├── README.md
├── BUILD_SPEC.md              # the build plan this repo implements
├── configs/exp.yaml           # models, precisions, imgsz, braking constants, paths
├── env/requirements.txt  env/setup_wsl.sh
├── scripts/run_all.sh         # runs every step end to end
├── src/                       # kitti, export_trt, detect, metrics, latency, braking,
│                              #   analyze, plots, demo + Phase B (bootstrap, streaming_ap, range_routes, ...)
├── tests/                     # one test module per src module
├── results/  figures/         # produced by the scripts
├── experiments/runs.csv       # one row per run
└── docs/                      # proposal, literature survey, novelty audit
```

---

## Phase B (A+ extensions) and future work

Gated on F3 existing with real numbers, in order (BUILD_SPEC §10): bootstrap confidence intervals · streaming AP · three monocular range routes · tracker + Kalman + looming TTC · three decision rules (stopping-distance, RSS, AEB-TTC) · real KITTI-speed exposure · p50-vs-p99. **Stretch:** an extra hardware point (HPC GPU or Jetson TX1), IEEE-style report draft.

## References

Full annotated survey: [`docs/literature_survey.md`](docs/literature_survey.md). Streaming perception baseline: Li, Wang & Ramanan, *Towards Streaming Perception*, ECCV 2020.
