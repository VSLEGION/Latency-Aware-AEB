# Latency-Aware Evaluation of Monocular Perception for Embedded Emergency Braking

CMPE 249 — Intelligent Autonomous Systems
San José State University, Fall 2026 · Instructor: Dr. Kaikai Liu

| | |
|---|---|
| **Author** | Vaishanth Srinivasan (019156930) — solo |
| **Track** | Deployment (primary), Research (secondary) |
| **Research lanes** | #6 Safety and Evaluation · #2 End-to-End Driving (behavior metrics) |
| **Hardware** | Jetson TX1 (FP32/FP16) · RTX 5070 Ti Laptop 12 GB (development) · Jetson Orin (requested) |
| **Data** | KITTI |
| **Proposal** | [`docs/proposal.pdf`](docs/249_ISA_Proposal_VaishanthSrinivasan.pdf) |

---

## Abstract

Automatic emergency braking (AEB) is now mandated on new light vehicles in the United States, and in mass-market implementations it runs on a single forward camera and a power-constrained embedded processor. Recent work has established that inference latency changes which perception model is best: Tanaka et al. show that accounting for latency can reverse model rankings outright, with BEVFormer exceeding PointPillars in conventional mAP (41.7 vs. 39.0) yet falling far behind once latency is included (18.3 vs. 38.0 latency-aware mAP).

What remains unexamined is that this reordering cannot be a fixed property of a model pair. Latency converts into lost stopping distance at a rate proportional to vehicle speed — at 30 m/s, every 100 ms consumes 3 m — so the safest choice of model must itself depend on how fast the vehicle is travelling.

This project measures true inference latency for monocular perception models at several numeric precisions on embedded hardware, injects that latency into a physics-based braking decision, and asks **at what speed** the safer choice flips from an accurate model to a fast one. Results are reported as braking outcomes derived from vehicle dynamics rather than as detection accuracy. A null result that bounds the crossover is treated as a valid outcome.

> **Scope disclaimer.** Collision avoidance systems are mature and widely deployed. This work does *not* propose a new one. It uses a standard, physics-based braking model as an **evaluation instrument** to test whether current perception-model selection criteria predict safety outcomes on embedded hardware.

---

## Central claim

> The ranking of perception models by deployment safety is **speed-dependent**. There exists a vehicle speed `v*` above which a lower-precision, lower-accuracy model produces better braking outcomes than a higher-accuracy one, and `v*` depends on the hardware generation.

**Falsifiability.** The claim fails if no crossover exists within the observed speed range, if the ordering is invariant to precision, or if `v*` is identical across devices. Each is a reportable outcome.

---

## Architecture

```
   video frames ──► M0  Perception (pretrained: detector + tracker + depth)
                         │
                    M1  State estimator — Kalman filter → state + covariance
                         │
                    M2  Optical kinematics — τ = s/ṡ, bearing rate
                         │
                    M3  Metric grounding — three independent range routes
                         │
                    M5  Collision dynamics — CPA, minimum separation
                         │
   M4 Ego model  ───────►│
   M8 Latency    ───────►│
                    M6  Braking requirement — d = v·t_lat + v²/2a + margin
                         │
                         ▼
                  BRAKE / NO BRAKE
```

M1–M6 and M8 are built from scratch. M0 is entirely pretrained. **No model is trained in this project.**

---

## Scope tiers

Cut order fixed in advance so schedule pressure removes the intended items.

### Tier 1 — core (a complete project on its own)
- [ ] Detector + tracker running on KITTI sequences
- [ ] M1 Kalman state estimator
- [ ] M2 looming time-to-collision, validated against LiDAR ground truth
- [ ] M3 range via known-size prior + one depth network
- [ ] M4 ego speed from KITTI OXTS
- [ ] M6 stopping-distance braking decision
- [ ] Reproduce the L-mAP-versus-latency relationship of Tanaka et al. in the monocular 2D setting
- [ ] 3 perception models timed on Jetson TX1, FP32 vs FP16
- [ ] Ranking comparison: accuracy vs braking outcome
- [ ] Speed sweep → crossover speed `v*`
- [ ] Report, presentation, demo video

### Tier 2 — targets A+
- [ ] RSS as a second decision rule
- [ ] p99 tail latency rather than mean
- [ ] Sensitivity analysis: does the conclusion survive ±20% error in assumed `a_max`?
- [ ] Third independent range route (ground plane) as a consistency check

### Tier 3 — stretch; becomes Future Work if undone
- [ ] Jetson Orin arm: INT8, DLA, second hardware generation
- [ ] Uncertainty propagation through the decision layer (M7)
- [ ] Residual (grey-box) learning on the physics estimator
- [ ] Differentiable decision layer — train perception *for braking*, not for mAP
- [ ] Corruption robustness (fog, rain, low light, motion blur)

---

## Repository layout

```
.
├── README.md
├── docs/
│   ├── proposal.pdf            # Canvas submission
│   ├── literature_survey.md    # annotated survey, 14 sources
│   └── novelty_audit.md        # AI novelty & feasibility audit
├── src/
│   ├── m0_perception/          # detector, tracker, depth wrappers
│   ├── m1_state/               # Kalman filter
│   ├── m2_optical/             # looming TTC, bearing rate
│   ├── m3_range/               # metric grounding
│   ├── m4_ego/                 # ego state from OXTS
│   ├── m5_collision/           # CPA, threat assessment
│   ├── m6_braking/             # decision rules
│   ├── m8_latency/             # on-device timing harness
│   └── eval/                   # ranking comparison, sweeps, plots
├── experiments/
│   └── runs.csv                # one row per run — see below
├── configs/
└── notebooks/
```

## Experiment logging

Every run appends one row to `experiments/runs.csv`, committed to git. **No result counts unless it has a row.**

```
run_id, date, git_sha, device, model, precision, input_res, seed,
sequence_ids, latency_p50_ms, latency_p99_ms, accuracy_metric,
accuracy_value, ttc_mae_s, brake_timing_err_s, missed_brakes,
false_brakes_per_km, ego_speed_bin, notes
```

---

## Reproducibility

- All perception models are pretrained and public. No model is trained here.
- Data: KITTI, public, with splits documented in `configs/`.
- Seeds fixed and logged; reported numbers are medians over ≥3 runs with dispersion.
- Device state at measurement time (power mode, clocks, thermal) recorded with every latency figure.

## Known limitations

1. **Outcomes are counterfactual.** Replayed footage does not change when the system decides to brake, so collision avoidance is computed from the braking model rather than observed. Tested against a ±20% perturbation of `a_max`.
2. **KITTI is daytime, clear, mostly urban.** Latency matters most at highway speed; claims are bounded to the observed range.
3. **Degradations are synthetic.** Simulated fog/rain/blur is not real weather.
4. **Open loop.** The decision is computed, never executed.
5. **TX1 cannot do INT8.** Maxwell (compute 5.3) lacks `DP4A`, so FP32→FP16 stands in for the precision axis unless the Orin becomes available.

## Status

| Item | State |
|---|---|
| Proposal package | Complete |
| Environment setup | In progress |
| Tier 1 | Not started |

## References

Full annotated survey with all 14 verified sources: [`docs/literature_survey.md`](docs/literature_survey.md)
