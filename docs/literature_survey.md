# Literature & SOTA Survey

**Project:** Milliseconds to Meters — Latency-Aware Evaluation of Monocular Perception for Embedded Emergency Braking
**Author:** Vaishanth Srinivasan
**Course:** CMPE 249, Fall 2026

---

## How to read this survey

Papers are grouped by the four literatures this project sits between. For each: what it establishes, why it matters here, and **what it leaves open**. The final section shows how those open ends intersect to form the gap this project addresses.

Depth of engagement is marked honestly:
**[F]** read in full · **[P]** partial — abstract, method, and results sections · **[R]** reference/context

---

## Theme A — Latency-aware perception evaluation

These papers establish that latency is a first-class concern for perception evaluation. They are the direct antecedents of this work.

### A1. Rethink 3D Object Detection from Physical World (2025) **[F]**
`arXiv:2507.00190` — **the anchor paper for this project**

Argues that mAP fails to capture real-world detection performance because "evaluation methods in 3D object detection do not account for *time*, a fundamental concept in physics." Proposes two metrics: **L-AP** (latency-aware AP, shifting detections forward by object velocity × inference time) and **P-AP** (planning-aware AP, using corner-distance matching, occlusion filtering, and penalising distance overestimation). Validated against nuPlan closed-loop planning scores. Baselines include PointPillars, CenterPoint, TransFusion, BEVFusion, BEVFormer, in PyTorch and TensorRT.

**Why it matters here:** it independently establishes the central premise — latency is physics, not just engineering overhead — and validates that detection quality correlates with planning safety outcomes.

**What it leaves open:**
- **No quantization.** Latency is reduced through hyperparameter tuning only; model compression is explicitly not studied.
- **Desktop GPUs only** (RTX 3090, RTX 4060 Ti). Not the deployment hardware class, where the effect is largest.
- Outcome is a simulator planning score, not a physical braking distance derived from vehicle dynamics.

**Used in this project as:** the reproduction target. Regenerating an L-AP figure satisfies the course's "Reproduce" step and anchors the extension.

### A2. Towards Latency-Aware 3D Streaming Perception (LASP) (2025) **[F]**
`arXiv:2504.19115`

Proposes evaluating perception at specified query timestamps within a streaming window, accounting for "the inevitable latency inherent in real-time processing." Addresses latency through temporal alignment and trajectory prediction rather than acceleration, reporting results without TensorRT.

**What it leaves open:**
- **Detection accuracy only.** Reports mAP, NDS, translation error — no collision, braking, or safety-margin outcome. Latency-induced detection failures are never converted into consequences.
- **No compression or quantization** as a latency lever.
- Minimal stated limitations; notably no acknowledgment that detection accuracy ≠ safety assurance.

### A3. Real-time open-vocabulary perception for mobile robots on edge devices (2025) **[P]**
*Frontiers in Robotics and AI* — systematic analysis of the accuracy–latency trade-off

Establishes that the accuracy–latency trade-off is real and measurable on edge hardware, in a robotics context.

**What it leaves open:** the trade-off is characterised but never converted into a *safety* decision or a physical outcome. It stops at Pareto curves in accuracy-vs-milliseconds space, which is precisely the unit mismatch this project resolves.

### A4. Real-time Object Detection for Streaming Perception (2022) **[R]**
`arXiv:2203.12338` — foundational

Introduced streaming perception and the sAP metric: by the time the model finishes, the world has moved, so evaluate against the world as it is at output time, not input time. Establishes the conceptual frame that A1 and A2 build on.

---

## Theme B — Decision-centric and criticality-weighted perception metrics

These establish the principle that perception should be evaluated by its downstream effect, not intrinsically.

### B1. Learning to Evaluate Perception Models Using Planner-Centric Metrics (2020) **[P]**
Philion, Kar, Fidler — CVPR 2020 · `arXiv:2004.08745` · [code](https://github.com/nv-tlabs/planning-centric-metrics)

The seminal argument that mAP treats all detection errors as equal when a planner does not: a missed pedestrian in the ego path and a missed parked car 60 m away are the same to mAP and radically different to a driver. Proposes PKL, weighting detection errors by their effect on planner output.

*Older than the 1–3 year window and included as foundational context, not as recent SOTA.*

**What it leaves open:** applied to LiDAR-based 3D detection with a learned planner. **Never applied to monocular depth**, never with braking as the decision, and latency is not part of the framework at all.

### B2. Effort-Based Criticality Metrics for Evaluating 3D Perception Errors (2026) **[P]**
`arXiv:2603.28029`

Extends criticality weighting by quantifying the evasive *effort* a perception error imposes on the ego vehicle — a physically grounded weighting rather than a learned one.

**Why it matters here:** the closest published work in spirit — physics-grounded consequence rather than detection statistics. **What it leaves open:** perception errors are still treated as given; the *source* of those errors (model choice, precision, latency) is not the variable under study.

### B3. Object Criticality for Safer Navigation (2024) **[P]**
`arXiv:2406.10232`

Argues detection quality should be weighted by object criticality to the ego trajectory, formalising which objects actually matter.

**What it leaves open:** static criticality; no latency, no hardware, no precision axis.

---

## Theme C — Quantization and its non-uniform effects

These establish that compression is not a uniform tax on model quality.

### C1. Quantization Robustness to Input Degradations for Object Detection (2025) **[P]**
`arXiv:2508.19600`

YOLO variants (nano → extra-large) on COCO across FP32, FP16 (TensorRT), dynamic UINT8 (ONNX), and static INT8 (TensorRT), under seven degradations. Introduces degradation-aware calibration — exposing the TensorRT calibrator to a mix of clean and degraded images. Finds it "did not yield consistent, broad improvements in robustness over standard clean-data calibration."

**Why it matters here:** the most complete published account of quantized detection under adverse input, and it establishes the tooling path (TensorRT static INT8 with a controllable calibration set).

**What it leaves open:** results reported as **overall mAP50-95 only**, with no disaggregation by class frequency or object size — and no connection to any downstream decision. A null result on an aggregate metric is exactly the signature of an effect that averages away.

### C2. Explaining How Quantization Disparately Skews a Model (2025) **[F]**
`arXiv:2509.07222`

Demonstrates that post-training quantization systematically worsens disparities across groups, tracing a causal chain: weight changes → increased sparsity → reduced logit variance → shifted softmax probabilities.

**Why it matters here:** direct evidence that quantization damage is **not uniformly distributed** — which is the mechanism by which a quantized model could lose accuracy specifically where it matters.

**What it leaves open:** image classification only (UTKFace, ResNet18), demographic fairness framing, weight-only quantization. Not detection, not driving, not latency, no downstream task.

---

## Theme D — Monocular time-to-collision and depth for driving

These establish the perception substrate and its metric weaknesses.

### D1. Instantaneous Time-to-Collision Estimation using a Constant Jerk Model and a Monocular Camera (2025) **[P]**
*Transportation Engineering* (ScienceDirect)

Recent monocular TTC estimation using a constant-jerk motion model. Establishes that monocular TTC is a solved, credible primitive — **which is why it is used here as an instrument rather than presented as a contribution.**

### D2. Introducing a Class-Aware Metric for Monocular Depth Estimation: An Automotive Perspective (2024) **[P]**
`arXiv:2409.04086`

Argues standard depth metrics (AbsRel, RMSE, δ<1.25), averaged over all pixels, misrepresent automotive utility, and proposes class-aware weighting.

**Why it matters here:** independent confirmation that the depth community's metrics are misaligned with driving needs. **What it leaves open:** still per-frame and still accuracy-space. No temporal derivative, no latency, no decision.

### D3. PTC-Depth: Pose-Refined Monocular Depth Estimation with Temporal Consistency (2026) **[P]**
`arXiv:2604.01791`

Treats temporal inconsistency in monocular depth as a problem to be solved architecturally.

**Why it matters here:** confirms the inconsistency is real and significant. Braking depends on Ż — the *time derivative* of depth — so temporal inconsistency is precisely the failure mode that matters and that per-frame metrics cannot see. **What it leaves open:** whether that inconsistency actually breaks downstream decisions is never measured.

---

## Regulatory context (not a research paper)

### R1. FMVSS No. 127 — Automatic Emergency Braking Systems for Light Vehicles (2024)
NHTSA final rule, *Federal Register* 2024-09054

Mandates AEB on new light vehicles in the United States. Establishes that the question "do perception-model selection criteria predict braking performance" has regulatory weight and applies to a very large vehicle population — most of which uses a single forward camera and a cost-constrained processor, not a multi-sensor robotaxi stack.

---

## Synthesis — where the gap is

Reading across the four themes:

| Established | By whom | Still missing |
|---|---|---|
| Latency changes what perception is worth | A1, A2, A4 | Never with quantization as the lever; never on embedded hardware |
| Perception should be judged by downstream consequence | B1, B2, B3 | Never applied to monocular depth; never with braking as the decision |
| Quantization damage is non-uniform | C1, C2 | Never connected to a decision; never on a safety task |
| Depth metrics misrepresent driving utility | D2, D3 | Never converted into a decision outcome |

Every neighbouring literature stops one step short of the same place. **Nobody has measured what quantization does to a braking decision on the hardware that actually performs it.**

Three specific gaps, closed by this project:

1. **Quantization as the latency lever.** A1 and A2 both explicitly exclude it, despite compression being the primary lever in real edge deployment.
2. **Embedded hardware.** Both run on desktop GPUs, where inference is fast enough to mask the effect.
3. **A physical safety outcome.** All four literatures report accuracy-space or simulator-space results. None reports stopping distance derived from vehicle dynamics.

**The resulting research question:**

> Does ranking monocular perception models by accuracy predict ranking them by braking outcome on embedded hardware — and is there a vehicle speed above which a lower-precision, lower-accuracy model becomes the safer deployment choice?

---

## Reading plan

| Priority | Papers | Purpose |
|---|---|---|
| Must read fully before implementation | A1, A2, B1 | Method and metric design |
| Must read before the quantization arm | C1, C2 | Tooling and expected failure modes |
| Read before writing the report | B2, B3, D2, D3 | Positioning and related work |
| Context | A3, A4, D1, R1 | Framing and motivation |
