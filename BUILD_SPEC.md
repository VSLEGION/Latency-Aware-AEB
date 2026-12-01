# BUILD_SPEC — "Milliseconds to Meters" (3-day build)

> **For Claude Code.** You are building a class project for CMPE 249 (Intelligent Autonomous Systems, SJSU).
> **Everything runs on the student's laptop (RTX 5070 Ti, Windows + WSL2).**
> The student presents in **2 days**. He's a beginner at ML with an aerospace background, so explain
> what you're doing in plain language and use short steps. **Always choose the simplest working version.**
> Finish each step, check it, commit it, then start the next one.

---

## 0. What we are proving (one sentence)

**Ranking perception models by accuracy is not the same as ranking them by braking safety. Inference
latency turns directly into stopping distance, and the speed where a faster, less accurate model
becomes the safer choice (the crossover speed v\*) depends on the hardware.**

The braking model is the **measuring instrument**. It stays fixed. Only the model, the precision,
and the hardware change. Do **not** try to build a better detector or collision system.

---

## 1. Hard rules

1. **No training.** Use pretrained detectors only (Ultralytics YOLO, COCO weights).
2. **Two phases.** Phase A = Steps 1–7 (the core result). Phase B = Section 10 (the A+ extensions).
   **Do not start Phase B until figure F3 exists and its numbers come from real runs.** Phase B items run in the
   order listed. Do not add anything that isn't in this spec (no LiDAR fusion, new datasets, or training).
3. **Be honest in outputs.** Collision outcomes are *computed* from recorded footage, not observed.
   The CPU run is a *proxy* for embedded hardware, not a measured embedded board. Say both plainly
   in the README and on the slides.
4. **Log every run** as one row in `experiments/runs.csv` (timestamp, git hash, script, config, hardware, output file).
5. **Every number on a slide must come from a CSV in `results/`, produced by a script.** No hand-typed numbers.

---

## 2. The math (implement exactly this)

Scenario: the ego car drives at speed **v** toward a **stopped vehicle** (the worst case for emergency braking).

For model **m** running on hardware **h**:

| Symbol | Meaning | Source |
|---|---|---|
| `R_m` | **Detection horizon**: the farthest range at which model m reliably sees cars | KITTI labels + detections (Step 4) |
| `t_mh` | Perception latency, **p99** (the slowest 1% of frames) | Measured (Step 5) |
| `t_drop` | Extra wait when the model is slower than the 10 Hz camera: `(k-1) * max(0, p50 - 0.1)`, with k = 3 confirmation frames | Computed |
| `t_sys` | Fixed system delay (actuation + confirmation at 10 Hz) = **0.2 + (k-1)*0.1 = 0.4 s** | Constant, same for all |
| `a` | Max braking deceleration = **6.0 m/s²** (sweep 4.8–7.2, i.e. ±20%) | Constant |

```
T_mh(total delay) = t_mh + t_drop + t_sys
S(v)  = v * T_mh + v^2 / (2a)          # distance needed to stop
M(v)  = R_m - S(v)                      # safety margin; >= 0 means it stops in time
v_max = a * ( -T_mh + sqrt(T_mh^2 + 2*R_m/a) )   # fastest speed that still stops in time

# Crossover between model A (more accurate: R_A > R_B, but slower: T_A > T_B) and model B:
v_star = (R_A - R_B) / (T_A - T_B)      # above v_star, the faster model B is the safer one
```

Key insight for the talk: `a` and `t_sys` **cancel out** of `v_star`, so the crossover is driven
only by **(range gained) / (latency added)**. Fast GPU → tiny latency gap → v\* is unrealistically
high (accuracy wins). Slow embedded-class hardware → big latency gap → v\* falls into real
driving speeds (speed wins). If `T_A <= T_B` there is no crossover (A dominates); report "none".

### Required unit tests (`tests/test_braking.py`)
- `R=40, T=0.4, a=6` → `v_max ≈ 19.64 m/s` and `S(19.64) ≈ 40.0`
- `R_A=45, R_B=40, T_A=0.3, T_B=0.1` → `v_star = 25.0`
- `T_A <= T_B` → `v_star is None`

---

## 3. Environment: laptop, RTX 5070 Ti (12 GB) in WSL2

The 5070 Ti is a **Blackwell** GPU (compute capability 12.0). Older PyTorch/CUDA builds will **not** see it.

1. Windows side: install an up-to-date NVIDIA driver (the GPU driver is shared into WSL, so **don't** install a Linux driver inside WSL). Install WSL2 with Ubuntu 22.04 or 24.04.
2. Inside WSL: `nvidia-smi` must show the 5070 Ti. If it doesn't, stop and fix this first.
3. Create a venv or conda env with Python 3.11. Install PyTorch from the **CUDA 12.8 (cu128) or newer** wheel index
   (check pytorch.org for the current command), then
   `pip install ultralytics numpy pandas matplotlib pyyaml tqdm opencv-python-headless pytest`.
4. TensorRT (for FP16/INT8 engines): `pip install tensorrt` (a version that supports Blackwell, i.e. 10.8+), plus `onnx onnxslim`.
   Ultralytics can also auto-install it during the first `export(format="engine")`.
5. Verify: `torch.cuda.is_available()` → True, `torch.cuda.get_device_name()` → 5070 Ti, and one test
   `YOLO("yolo11n.pt").predict(img, device=0)` works. Save the GPU name, driver version, and torch/TensorRT versions to `results/env.txt`.

Keep the repo and the data **inside the WSL filesystem** (e.g. `~/ms2m`, `~/data/kitti`), not under `/mnt/c/`. Reading files across to Windows is very slow.
Store everything in `env/setup_wsl.sh` so it can be rerun.

---

## 4. Data: KITTI Tracking (training split only)

Needed: `data_tracking_image_2` (left color images), `data_tracking_label_2`, `data_tracking_calib`,
and `data_tracking_oxts` (ego speed, used in Phase B 10.6).
Download from cvlibs.net. Registration is required, so ask the student to do this part. That's roughly 15 GB for the images.
Use all 21 **training** sequences (0000–0020, ~8k frames) for evaluation. Use ~300 frames from the **testing**
sequences only as INT8 calibration images (never evaluate on them, and never calibrate on the evaluation frames).

Labels: one line per object per frame. Use classes **Car, Van** as ground truth (GT). Treat **Truck,
DontCare** as *ignore* regions, meaning detections there are neither true positives nor false positives.
Skip objects with occlusion = 2 or 3 (heavily or fully hidden). GT range = `sqrt(x^2 + z^2)` from the
label's 3D location (camera frame, meters).

Detections: keep COCO classes **car(2), bus(5), truck(7)** as "vehicle", and match class-agnostically
against the GT vehicles.

---

## 5. Repo layout

```
ms2m/
  README.md               # what, why, how to reproduce, honest limitations
  env/requirements.txt  env/setup_wsl.sh
  scripts/run_all.sh      # runs every step end to end
  src/export_trt.py       # builds TensorRT FP16 + INT8 engines
  configs/exp.yaml        # models, precisions, imgsz, k, t_sys, a, paths
  src/kitti.py            # load labels/calib/frames
  src/detect.py           # run detectors, save detections
  src/metrics.py          # matching, AP50, recall-vs-range, R_m
  src/latency.py          # p50/p99 timing on current hardware
  src/braking.py          # Section 2 math only
  src/analyze.py          # joins everything -> braking.csv, ranks, v_star
  src/plots.py            # all figures
  src/demo.py             # (optional) overlay video
  src/bootstrap.py        # Phase B: confidence intervals
  src/streaming_ap.py     # Phase B: latency-aware AP
  src/range_routes.py     # Phase B: 3 monocular range estimators
  src/track_ttc.py        # Phase B: tracker + Kalman filter + looming TTC
  src/rules.py            # Phase B: 3 decision rules (R1 lives in braking.py)
  src/exposure.py         # Phase B: real KITTI ego speeds vs v_max
  report/                 # Phase B: written report draft
  tests/test_braking.py  tests/test_metrics.py
  results/  figures/  experiments/runs.csv
```

---

## 6. Build steps (each has a "done when" check)

**Step 1: Setup.** Create the env, repo, and `runs.csv`; run `pytest` on the braking tests (write `braking.py` first, since it's pure math).
*Done when:* braking tests pass and the 5070 Ti is visible from PyTorch inside WSL.

**Step 2: KITTI loader.** `kitti.py` returns, for each (seq, frame): image path, GT boxes, GT ranges, and ignore boxes.
*Done when:* you print counts per sequence and draw GT boxes plus range on 3 sample frames, saved to `figures/check_gt_*.png`.

**Step 3a: Build TensorRT engines (`export_trt.py`).** For each model `yolo11n, yolo11s, yolo11m` (fall back to `yolov8n/s/m` if needed):
- `model.export(format="engine", half=True, imgsz=(384,1280), device=0)` → FP16 engine
- `model.export(format="engine", int8=True, imgsz=(384,1280), data=<calib yaml>, device=0)` → INT8 engine, calibrated on the ~300 KITTI *testing* frames (write a small dataset yaml pointing at them)

Fixed input size `(384,1280)` (height, width) everywhere, because KITTI frames are 375×1242. Use the same size for PyTorch runs.
*Fallback:* if TensorRT won't build after two tries, use PyTorch `half=True` for FP16, drop INT8, and note it in the README.

**Step 3b: Detection runs (laptop GPU).** Configs = 3 models × 3 precisions:
`fp32` (PyTorch `.pt`), `fp16` (TRT engine), `int8` (TRT engine). Use `conf=0.001` for AP and `iou=0.7`.
Save `results/detections/{model}_{prec}.csv` (seq, frame, x1,y1,x2,y2, score, cls).
*Done when:* 9 files exist, the row counts look sane, and INT8 AP is a bit lower than FP32 (if it's much lower, check the calibration).

**Step 4: Accuracy and detection horizon (`metrics.py`).**
- Greedy IoU≥0.5 matching per frame, highest score first, with ignore handling.
- **AP50** (VOC all-point interpolation) per config → `results/ap.csv`.
- **Recall vs range** at operating threshold `conf=0.25`, 5 m bins from 0–80 m → `results/recall_range.csv`.
- **R_m** = the farthest bin center where recall ≥ 0.5 (also save the value at 0.7 as a sensitivity check) → in `ap.csv`.
- Unit test the matcher on a hand-made 2-frame example.
*Done when:* larger models show higher AP and larger R_m (if not, investigate before moving on).

**Step 5: Latency (`latency.py`).** For each model × precision: batch size 1, real KITTI frames, `imgsz=(384,1280)`,
50 warmup + 500 timed runs. Time the full `model.predict` call (preprocess + inference + NMS) with
`torch.cuda.synchronize()` around it. Record p50, p99, mean, and the hardware name → append to `results/latency.csv`.
Also save **every raw timing sample** to `results/latency_raw/{hardware}_{model}_{prec}.npy` (Phase B needs them).
Run it on:
- **H1: Laptop GPU, RTX 5070 Ti** — fp32, fp16-TRT, int8-TRT (9 configs)
- **H2: Laptop CPU, 4 threads** (`torch.set_num_threads(4)`, fp32 PyTorch, `device="cpu"`), labeled `cpu4_embedded_proxy` (3 configs). This is the "weak car computer" stand-in.
- **H3: Laptop CPU, 2 threads** (same, labeled `cpu2_embedded_proxy`). Optional: a second, slower embedded-class point.
- **H4 (optional):** SJSU HPC GPU or a Jetson TX1. Leave a `--hardware-name` flag so numbers can be appended later.

**Laptop timing protocol** (laptops slow down when hot, and this noise lands straight in p99):
plugged in, Windows power mode = Best performance, other apps closed, and a 30 s pause between configs.
Log the GPU temperature and SM clock (`nvidia-smi --query-gpu=temperature.gpu,clocks.sm --format=csv`) before and after each config.
**Run each config twice.** If the two p50s differ by > 10%, run it a third time and keep the median run. Note this in the README.
Detection accuracy doesn't depend on hardware, so the GPU detections from Step 3b are reused for H2/H3 (CPU runs fp32 only).

*Done when:* `latency.csv` covers H1 (9 configs) + H2 (3 configs) at minimum.

**Step 6: Braking analysis (`analyze.py`).** Join AP/R_m with latency per hardware. Compute `T_mh`,
`v_max`, and pairwise `v_star` for every pair. Rank models by AP and by v_max, separately per hardware.
Outputs: `results/braking.csv`, `results/crossovers.csv`, `results/ranks.csv`.
Also run sensitivity sweeps: `a` in {4.8, 6.0, 7.2}, and a **latency scale** factor in {1, 2, 5, 10, 20} applied
to H1 latencies (this shows v\* falling as hardware gets slower).
*Done when:* the ranks table exists and you can state in one sentence whether the rankings flip on the CPU proxy (H2) vs the GPU (H1).

**Step 7: Figures (`plots.py`).** One clean PNG per figure, 300 dpi, large fonts, short titles.
- **F1** AP50 vs p99 latency, with color = hardware and marker = model.
- **F2** Recall vs range per model, with R_m marked.
- **F3 (main result)** Safety margin M(v) vs speed v (0–40 m/s), one panel per hardware, one line per model, crossover points marked, a 0-margin line, and a shaded band for typical highway speeds (25–35 m/s).
- **F4** Rank table: AP rank vs v_max rank per hardware (draw as a figure).
- **F5** v\* vs latency scale factor, with a horizontal band for real driving speeds.


**Step 8: Demo video (`demo.py`).** One KITTI sequence with lots of cars ahead (e.g. 0001 or 0019).
Draw detection boxes, a monocular range estimate `d = f * 1.5 / h_px` (f from calib, car height 1.5 m), and a
**BRAKE** banner when `d <= S(v)` at a chosen speed. Make two side-by-side variants: fast model vs accurate model
on CPU-proxy latency. MP4, ≤ 30 s, encoded H.264 (`-preset veryfast`). Once Phase B is done, re-render it with the
Kalman-filtered range and TTC from Section 10.4.

**Step 9: README.** Cover the claim, method (Section 2), results table, figures, how to reproduce (exact commands), and limitations:
counterfactual braking, CPU proxy instead of a measured embedded board, stationary-obstacle scenario, a single
dataset, and laptop timing noise (with the protocol used to control it).

---

## 7. Presentation outline (≈12 slides, built from `figures/` and `results/`)

1. Title: *Milliseconds to Meters*
2. The problem: accuracy leaderboards ignore time, and at 30 m/s every 100 ms costs 3 m of stopping distance
3. The gap: the nearest latency-aware work (streaming AP and similar) runs on desktop GPUs and reports accuracy, not a physical outcome
4. Pipeline diagram: *camera → detector → tracker + Kalman filter → range/TTC → decision rule → BRAKE*, with latency entering at the decision. The decision layer is a fixed instrument.
5. The one equation: `v* = ΔR / ΔT`, and why `a` and actuation delay cancel
6. Setup: KITTI tracking, 3 YOLO sizes × 3 precisions (FP32 / FP16 / INT8), laptop GPU vs CPU proxy, 3 decision rules
7. F1 + F2: accuracy vs latency, and the detection horizon
8. F6: streaming AP. Latency-aware accuracy already changes the leaderboard.
9. **F3: the main result** (with bootstrap error bars). Crossover speeds on GPU vs the embedded proxy.
10. F4 + F8: the rank flip holds under all 3 decision rules (robustness)
11. F5 + F9: v\* falls as hardware slows, and how much real KITTI driving would be unsafe
12. Limitations (counterfactual outcomes, CPU proxy, stationary obstacle) + future work (real Jetson/Orin, closed-loop simulation e.g. CARLA, uncertainty propagation) + demo video

---

## 8. Timeline

| When | Do |
|---|---|
| **Day 1** | Phase A Steps 1–5. Start the KITTI download first (it's the slowest part). Build the engines, run detections, and run tracking (10.4) on the GPU while writing metrics code. **Start the CPU latency runs overnight** (they're slow). |
| **Day 2 morning** | Steps 6–7 → **F3 locked by noon.** |
| **Day 2 afternoon/night** | Phase B: 10.1 → 10.2 → 10.3 → 10.4 → 10.5 → 10.6. |
| **Day 3 morning** | Final figures, Step 8 demo, README. **Freeze all numbers by noon.** |
| **Day 3 afternoon** | Slides (Section 7), Q&A prep (Section 11), **rehearse twice with a timer.** |

---

## 9. Priority list (cut from the bottom if behind)

**Must have (Phase A):** braking math + tests · detections for 3 models · AP50 + R_m · FP32 + INT8 on the laptop GPU · latency on laptop GPU and CPU proxy · F3 · rank table · demo video · slides.
**A+ (Phase B, in order):** bootstrap CIs · streaming AP · 3 decision rules · Kalman + looming TTC · 3 range routes · real-speed exposure · p50-vs-p99 comparison · FP16 engines · 2-thread CPU point.
**Stretch (only if everything above is done):** HPC GPU or Jetson TX1 as an extra hardware point · report draft.

If a step fails twice, stop and pick the simpler fallback (e.g. drop FP16, fall back from TensorRT to PyTorch, or use 5 sequences instead of 21). **Finishing on time matters more than finishing everything.**

---

## 10. Phase B: A+ extensions

Each item adds evidence that the main claim holds, without changing the claim. Every item must produce a CSV and a figure (or table) that goes on a slide.

### 10.1 Confidence intervals (`bootstrap.py`)
Bootstrap **over sequences** (resample the 21 sequences with replacement, 1000 times) and recompute AP50, R_m, v_max and v\*.
Report the 95% CI for each → `results/ci.csv`. Add error bars to F3 and F4.
If a v\* CI includes "no crossover", say so honestly.
*Done when:* every headline number on the slides has a CI.

### 10.2 Streaming AP: latency-aware accuracy (`streaming_ap.py`)
Implement the streaming perception idea (Li, Wang & Ramanan, ECCV 2020). The camera runs at 10 Hz.
The model processes one frame at a time, and when it finishes it picks up the **newest** available frame
(frames in between are skipped). Draw each frame's latency from the raw samples (`latency_raw/`).
At each frame time t_i, score the **most recent finished output** against the GT **at t_i**, not against the frame the model saw.
→ `results/streaming_ap.csv` (model, prec, hardware, AP50, sAP50). **F6:** grouped bars, AP vs sAP per hardware.
Check: sAP ≤ AP always, and the gap grows with latency.
If the student gives you a specific paper figure to reproduce (e.g. from arXiv:2507.00190 or 2504.19115), match its setup and report how close you get.

### 10.3 Three monocular range routes (`range_routes.py`)
For each matched detection, estimate range three independent ways:
- **(a) Box height:** `d = f * H / h_px`, with H = 1.5 m
- **(b) Ground contact:** `d = f * h_cam / (y_bottom - c_y)`, with camera height h_cam = 1.65 m (KITTI) and c_y from calib
- **(c) Depth network (optional):** a pretrained metric depth model (e.g. Depth Anything V2 Metric-Outdoor, Small; download on the head node). Use the median depth inside the box.

Compute the error vs GT range per 10 m bin (median abs error, p95 abs error) → `results/range_error.csv`, **F7**.
Consistency check: flag detections where routes disagree by > 20% and report how often.
Save the **p95 range error per bin**, which 10.5 uses as a safety margin.

### 10.4 Tracker + Kalman filter + looming TTC (`track_ttc.py`)
- Tracking: `model.track(persist=True, tracker="bytetrack.yaml")` on each sequence (GPU, fp32, all 3 models).
- **Kalman filter:** constant velocity on state `[d, ḋ]`, with the measurement = the inverse-variance-weighted mean of routes (a) and (b). Keep noise parameters in config, set once from the 10.3 errors, and **don't tune them per model**.
- **Looming TTC:** `τ = s / ṡ`, with s = box height in px, smoothed with a separate 1-D Kalman filter on log(s). (This needs no range at all, which makes it a nice independent check.)
- GT TTC = `range / -range_rate` from the GT 3D locations along each track, for closing objects only (range_rate < -0.5 m/s).
- Report TTC error (median, p95) per model, for KF-TTC vs looming-TTC → `results/ttc_error.csv`.
*Done when:* TTC errors are reasonable for close objects (< 30 m) and you can say which TTC method is better and why.

### 10.5 Three decision rules: robustness of the instrument (`rules.py`)
Run the whole Section 6 analysis under each rule. Use the effective range `R_eff = R_m - e95(R_m)` (the p95 range error from 10.3) for all rules.
- **R1 Stopping distance:** Section 2 (already built).
- **R2 RSS longitudinal** (Shalev-Shwartz et al., 2017), stopped lead vehicle:
  `d_min = v*ρ + ½ a_acc ρ² + (v + ρ a_acc)² / (2 a_brake_min)`, with ρ = T_mh, a_acc = 2 m/s², a_brake_min = 4 m/s² (config). v_max solves `d_min = R_eff`.
- **R3 AEB TTC threshold:** brake when TTC ≤ τ_th = 1.6 s. Braking starts at range `min(R_eff, v*τ_th)` and must cover `v*T_mh + v²/(2a)`. Solve for v_max numerically (bisection, 0–60 m/s).

Outputs: `results/ranks_by_rule.csv`. **F8:** small multiples, one panel per rule × hardware, showing the rank flip.
The claim is **robust** if the AP ranking ≠ the v_max ranking on the embedded proxy under all 3 rules. If it isn't, report which rule breaks it. That is a finding too.

### 10.6 Real-world exposure (`exposure.py`)
Load KITTI tracking **OXTS** (`data_tracking_oxts`); speed = `sqrt(vf² + vl²)`. For each model × hardware × rule, compute the
**% of real driving frames where ego speed > v_max**, meaning the share of time this perception stack is too slow for the speed driven.
Also report the result at a typical highway speed (30 m/s), since KITTI is mostly urban. **F9:** a histogram of KITTI speeds with v_max lines per config.

### 10.7 Tail latency matters
Recompute v_max with p50 instead of p99, and report `Δv_max = v_max(p50) - v_max(p99)` per config → one small table. This is the "why p99" slide: averages hide the worst frames.

### 10.8 Stretch only
- An extra hardware point: run `latency.py --hardware-name hpc_gpu` (or `jetson_tx1`) and append the results.
- Report draft in `report/report.md` (IEEE structure: abstract, intro, related work, method, experiments, results, limitations, conclusion), written from the CSVs.

---

## 11. Q&A prep (write `report/qa.md`, one short answer each, using real numbers)

1. "Why not just use a faster GPU?" → Embedded cars have power and cost limits. F5 shows how v\* moves with hardware speed.
2. "Collisions are computed, not observed. Isn't that cheating?" → Replayed footage can't react to braking. That's why the braking model is a fixed, published instrument, and why results are shown under 3 rules + a sensitivity sweep.
3. "Why p99 and not average latency?" → Point to 10.7.
4. "Why a CPU instead of a real Jetson?" → It's a proxy for embedded-class compute. Be honest about this, and give the latency ratio vs GPU.
5. "Why no training?" → The claim is about *deployment choices among existing models*. Training would change the variable we're measuring.
6. "How does this differ from streaming AP?" → Streaming AP is still an accuracy score. This project turns latency into meters and a pass/fail braking outcome.
7. "How confident are you in v\*?" → Give the bootstrap CI from 10.1.