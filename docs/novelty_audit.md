# AI Novelty & Feasibility Audit

**Project:** Milliseconds to Meters — Latency-Aware Evaluation of Monocular Perception for Embedded Emergency Braking
**Author:** Vaishanth Srinivasan
**Audit conducted:** September 2026, using Claude (Opus 5) with live literature search
**Method:** iterative adversarial critique across five candidate project directions; the four that failed this audit are recorded in §6

---

## 1. Verdict

| Axis | Assessment |
|---|---|
| **Novelty** | **Moderate–strong.** Not a new method — a measurement nobody has taken, in a gap that two 2025 papers each leave open in writing. |
| **Red-ocean risk** | **Low**, conditional on framing discipline (see §4). |
| **Saturation** | Neighbouring areas are active; the specific intersection is empty. |
| **Feasibility** | **High.** No training. All perception pretrained. Runs on hardware in hand. |
| **Failure tolerance** | **Very high.** Every outcome, including a null, is reportable. |
| **Principal risk** | **Effect size may be small** and is unknown until measured (§5.1). |

---

## 2. Novelty assessment

The contribution is not a system. It is a measurement, and its novelty rests on an intersection of four active literatures, none of which reaches the intersection.

**The strongest evidence is the closest papers' own scope statements.** Two 2025 works propose latency-aware perception metrics:

- **arXiv:2507.00190** — proposes latency-aware AP; validates against nuPlan planning scores. Quantization is *explicitly excluded* ("focuses on inference latency optimization through hyperparameter tuning, not model compression techniques"). Experiments run on RTX 3090 and RTX 4060 Ti.
- **arXiv:2504.19115** — evaluates detection accuracy under latency. Does *not* explore compression or quantization. Reports mAP/NDS and translation error; **no** collision, braking, or safety-margin outcome.

Both omit the same three things, and those three things are the project:

1. **Quantization as the latency lever** — despite compression being the primary lever used in actual edge deployment. This omission is conspicuous rather than incidental.
2. **Embedded hardware** — desktop GPUs are fast enough that the accuracy/latency safety trade largely disappears. Measuring on a Jetson is not a convenience; it is the condition under which the effect is observable.
3. **A physical safety outcome** — all neighbouring work reports accuracy-space or simulator-space results. None derives stopping distance from vehicle dynamics.

Supporting evidence from adjacent literatures:
- Planner-centric evaluation (CVPR 2020) established the principle but has never been applied to monocular depth, and does not consider latency.
- Quantization is known to damage models *non-uniformly* (arXiv:2509.07222), but only demonstrated for classification and demographic fairness — never for a safety-critical decision.
- Depth metrics are known to misrepresent automotive utility (arXiv:2409.04086) and depth is known to be temporally inconsistent (arXiv:2604.01791), but neither is connected to a downstream decision.

**Assessment:** this is a legitimate research contribution of the "unrun controlled experiment" type rather than the "new architecture" type. That class of contribution is *harder to scoop*, because closing it confers no advantage to a well-resourced lab — it requires the slow hardware they do not use and the careful measurement that does not produce a leaderboard number.

---

## 3. The strongest objection, and the response

> **"Automatic emergency braking already exists. Waymo, Mobileye and Bosch have solved this. What is new?"**

This objection is correct on its premise and irrelevant to the claim, and the proposal must say so explicitly.

**The braking model is the measuring instrument, not the finding.** The project does not claim a novel collision-avoidance system, and should state that in its opening paragraph. The claim is about *how perception models are selected*, not about how vehicles brake.

Three reasons industry practice does not close the gap:

1. **Industry does not publish this.** Whatever accuracy–latency–safety trade curves exist inside an AV company are proprietary. For research purposes, an unpublished result is not a known result — it cannot be cited, checked, or built on.
2. **The industry case is a different case.** Robotaxi stacks use LiDAR, radar and multiple cameras on custom silicon with generous power budgets. They are not choosing between FP16 and INT8 on a Jetson. The mass-market AEB now mandated by FMVSS No. 127 typically uses **one forward camera and a cost-constrained processor** — a larger vehicle population and a far less studied regime.
3. **Folk knowledge is not measurement.** Practitioners have intuitions that latency matters. No published work gives a crossover speed as a function of precision and hardware generation. Widely-held unmeasured beliefs are precisely the ones that turn out mis-sized.

**Recommended proposal language:**

> *"Collision avoidance systems are mature and widely deployed. This work does not propose a new one. It uses a standard, physics-based braking model as an evaluation instrument to test whether current perception-model selection criteria predict safety outcomes on embedded hardware."*

---

## 4. Red-ocean risk

**Current risk: low.** The project requires no compute advantage, competes on no leaderboard, and its central resource — slow embedded hardware — is one that well-funded labs actively avoid.

**But the risk is conditional, and there is one specific drift that would destroy it:**

> ⚠️ **If the project drifts toward "build a better collision detector," it becomes red ocean immediately** and competes against commercial products with orders of magnitude more resources.

**Mitigation, to be enforced throughout:** every experiment must vary the *model/precision/hardware* configuration and hold the *decision layer* fixed. The moment the decision layer becomes the object of improvement rather than the instrument of measurement, the project has drifted. This is the single most likely way this project fails, and it fails by becoming uninteresting rather than by producing wrong results.

**Saturated areas correctly avoided:** BEV/fusion leaderboard chasing; generative scenario synthesis; VLA robustness benchmarking (crowded rapidly through 2025–26 — Eva-VLA, LIBERO-Para, FATE-VLA); new-generator papers for synthetic driving data.

---

## 5. Feasibility audit

### 5.1 Principal risk — effect size is unknown until measured

The project's headline result requires latency differences between models to be material relative to braking distances. On a Jetson TX1 this is likely; it is not certain.

- **If models differ by ~20 ms and braking takes 50 m**, the crossover exists but is practically irrelevant.
- **Mitigation:** the TX1's slowness works in the project's favour, and the deliberate inclusion of models spanning a wide compute range widens the latency spread. A tight bound on a small effect remains a publishable, honest result — the metric-blindness claim (do accuracy rankings predict braking rankings?) survives independently of the crossover's magnitude.

### 5.2 Counterfactual outcomes

Replayed footage does not change when the system decides to brake, so "would the vehicle have collided" is **computed from the braking model, not observed.** This is standard and legitimate but must be stated plainly, and the conclusion must be shown to survive a ±20% perturbation in assumed maximum deceleration.

### 5.3 Dataset speed range

KITTI is predominantly urban and moderate-speed; latency matters most at highway speed. The high-speed regime will be partly extrapolated, which is weaker evidence. **Action:** identify a higher-speed sequence source early, or bound the claim explicitly to the observed speed range.

### 5.4 Hardware constraint

The Jetson TX1 (Maxwell, compute 5.3) **cannot perform INT8 inference** — DP4A was introduced with Pascal (6.1). Its software stack is also frozen at JetPack 4.6.x (Ubuntu 18.04, CUDA 10.2, Python 3.6, TensorRT 8.2), which is end-of-life; models must be exported to ONNX on the development machine and rebuilt as TensorRT engines on the device, and modern transformer-based models are unlikely to convert.

**This is reframed as an experimental variable rather than a limitation:** TX1 (FP32/FP16, 2015) and Orin (FP32/FP16/INT8 + DLA, 2022) constitute two hardware generations, and the crossover speed is expected to differ between them. Model selection is constrained to CNN architectures that convert cleanly to TensorRT 8.2.

### 5.5 Solo execution

The project is scoped in three tiers (see README) with the cut order fixed in advance. Tier 1 constitutes a complete project independently of Tiers 2 and 3.

---

## 6. Directions rejected during this audit

Recorded for transparency about the selection process.

| Direction | Why rejected |
|---|---|
| Long-tail damage from quantization, per-class | Sound but modest ceiling; reads as an engineering study rather than a research claim |
| Selection rules for generated synthetic data | Strong gap (VERIA's own stated limitation) but ~55 GPU-hours plus a diffusion pipeline — too heavy for solo execution |
| Physical feasibility audit of trajectory predictors | Excellent gap and strong result available, but analysis-only with a weak demo and no system built |
| VLA spatial-grounding stress test | Lane crowded rapidly during 2025–26 |
| Pure aerospace trajectory project | Maximum differentiation but no established baselines or comparable prior work, weakening any claim |

The selected direction was reached by requiring simultaneously: a CV component, physics constructed by the author, a system that acts, embedded deployment, and no model training.

---

## 7. Weakest points, stated honestly

1. **The components are all known.** Monocular TTC, planner-centric metrics, TensorRT quantization and stopping-distance models all exist. The contribution is the connection, not the parts. This is a legitimate but not spectacular form of novelty, and the proposal should claim it accurately rather than overstate it.
2. **The effect may be small** (§5.1).
3. **One central result rests on a model rather than an observation** (§5.2).
4. **Reviewers may mistake it for engineering.** Mitigated by leading with the evaluation-methodology framing and by reproducing a published latency-aware metric before extending it.

---

## 8. Recommendation

**Proceed.** The gap is real, evidenced by the explicit scope statements of the two nearest papers, and the required hardware is in hand. The project is feasible solo without training any model, and every outcome — including a null — is reportable.

The primary discipline to maintain is **framing**: this is an evaluation-methodology contribution that happens to require building a system, not a systems contribution. Confusing the two is the failure mode.
