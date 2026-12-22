# Bayesian Sequential Decision Framework







A modular framework for online Bayesian inference, changepoint detection, and adaptive stopping policies under uncertainty.

> [!TIP]
> **TL;DR**
> - **What it does:** Wraps any frame-level classifier in a sequential Bayesian decision layer that decides *when* enough evidence has accumulated to emit a prediction, trading off latency against accuracy rather than waiting for a video clip to end.
> - **Validated synthetic results ($K = 10$, 10 seeds):** Switching HMM belief filtering (`M2`) cuts post-transition perseveration by **92%** over static Bayesian accumulation (`0.026` vs. `0.323`) and reduces boundary latency by **23%** over raw confidence thresholding (`16.4` vs. `21.4` frames). The empirical Dynamic Programming (`DP`) comparator lowers Bayes risk at the two higher cost ratios in the saved report, by up to **67%** at `cw/ce = 0.20`.
> - **Exploratory real-data pilot (WLASL, $N = 14$):** End-to-end integration works on real MediaPipe + MLP probability streams, though accuracy is low (`0.0%–35.7%`). Diagnostic auditing traced this to three concrete root causes: pre-onset commitment (stopping at frames `0–4.6` before gestures begin around frame `28.1`), BOCPD false positives on single-sign clips that lack real transitions, and coarse-node prior saturation at $K = 5$.

**Devlog:** [Further explanation of `evidence.py` and `belief.py`](https://medium.com/@ayushibhattacharya88/devlog-1-bayesian-sequential-decision-framework-pt-1-490c5b16657e)

## Evidence Scope

> [!IMPORTANT]
> This repository evaluates the framework across **two separate tracks**, and their numbers are never blended:
> 1. **Synthetic evidence (headline results):** Controlled synthetic probability streams across 10 predeclared seeds, statistically supported with paired bootstrap 95% CIs (`results/full_synthetic_report.json`).
> 2. **Real WLASL pilot (exploratory):** A small ($N = 14$), internally audited diagnostic evaluation on real sign-language video streams (`results/findings.md`).

## Motivation & Core Contributions

Imagine playing rock, paper, scissors. Your hand does not teleport from rock to paper instantly. There is a physical transition period where your fingers uncurl, and if you pause a video at the start of that movement, even a human struggles to tell what sign is coming next. Information in the real world accumulates frame by frame until a concrete story forms.

Most sequential recognition systems only answer *what is the final class once the clip is over?* Real-time systems have to answer a harder question: *when do we have enough evidence to commit?* Decide too early and you guess on transition noise; wait until the end and you are too slow to be useful.

This framework decouples the decision layer from the neural network (`Classifier -> probabilities -> Bayesian engine`). You can swap out the upstream classifier without touching a single line of the Bayesian engine.

### Five Stopping Policies at a Glance

| Policy | Mechanism | Memory | Handles Transitions? | Output Granularity |
|---|---|---|---|---|
| **`M0` Raw** | Single-frame softmax threshold | None | Instant (no stale history) | Leaf class |
| **`M1` Static Bayes** | Tempered recursive Bayes update | Infinite | No (prone to perseveration) | Leaf class |
| **`M2` Switching HMM** | Sticky HMM mixing prior ($\rho$) | Exponentially decayed | Yes (smooth forgetting) | Leaf class |
| **`M3` Bayesian + BOCPD** | Online changepoint detector | Reset on spike | Yes (explicit belief & emitter reset) | Leaf class |
| **`MT` Hierarchical Tree** | Coarse-to-fine taxonomy belief | Exponentially decayed | Yes (early parent commitment) | Coarse parent or leaf |

```mermaid
flowchart LR
    P["Per-Frame Probabilities (T x K)"] --> M0["M0: Raw Threshold<br/>(Memoryless)"]
    P --> M1["M1: Static Bayes<br/>(Tempered Accumulation)"]
    P --> M2["M2: Switching HMM<br/>(Sticky Prior Mixing)"]
    P --> M3["M3: Bayes + BOCPD<br/>(Changepoint Reset)"]
    P --> MT["MT: Hierarchical Tree<br/>(Coarse-to-Fine Nodes)"]

    M0 --> D["Decision & Stopping Output<br/>(Class + Emission Frame)"]
    M1 --> D
    M2 --> D
    M3 --> D
    MT --> D

    style P fill:#1E293B,stroke:#94A3B8,color:#F8FAFC
    style M0 fill:#475569,stroke:#CBD5E1,color:#F8FAFC
    style M1 fill:#1D4ED8,stroke:#93C5FD,color:#EFF6FF
    style M2 fill:#15803D,stroke:#86EFAC,color:#F0FDF4
    style M3 fill:#C2410C,stroke:#FDBA74,color:#FFF7ED
    style MT fill:#6D28D9,stroke:#C4B5FD,color:#F5F3FF
    style D fill:#0F766E,stroke:#5EEAD4,color:#F0FDFA
```

## Method at a Glance

The decision layer operates on **probability trays**, pre-computed per-frame softmax probability matrices ($T \times K$) exported by an upstream classifier. A classifier outputs discriminative posteriors rather than generative likelihoods; this framework treats them as tempered pseudo-likelihoods to update its state.

### 1. Tempered Recursive Bayes Update (`M1`)
Consecutive video frames are temporally correlated: if a hand is blurry at frame $t$, it is likely still blurry at frame $t+1$. Naive Bayes double-counts overlapping noise and becomes overconfident. Tempering each frame's evidence with $\lambda \in (0, 1]$ prevents overconfidence:

```math
b_t(k) \propto b_{t-1}(k) \, p(x_t \mid k)^\lambda
```

### 2. Switching Prior / Sticky HMM (`M2`)
Once `M1` accumulates strong log-odds for "Rock", incoming evidence for "Paper" struggles to overturn it (*perseveration*). `M2` models a sticky Hidden Markov Model by mixing the previous belief with a uniform reset distribution at switching rate $\rho \in (0, 1)$ before fusing frame $t$:

```math
\tilde{b}_t(k) = (1 - \rho) \, b_{t-1}(k) + \frac{\rho}{K}
```

### 3. Myopic Bayes-Risk Stopping Rule
Given a per-frame waiting cost $c_w$ and a misclassification error cost $c_e$, the myopic rule stops and emits the most likely class once immediate expected error risk drops below the cost of waiting one more frame (inducing threshold $`\tau = 1 - c_w / c_e`$):

```math
c_e \left(1 - \max_k b_t(k)\right) \le c_w \iff \max_k b_t(k) \ge 1 - \frac{c_w}{c_e}
```

### 4. BOCPD Run-Length Posterior (`M3`)
Rather than leaking belief at a constant rate like `M2`, BOCPD tracks the run length $r_t$ (frames since the last transition) under hazard rate $h \in (0, 1)$ and predictive compatibility $\pi_t^{(r)}$, evaluating changepoints under the new-run predictive $\pi_t^{(0)} = 1/K$. When changepoint mass spikes, the policy resets the class belief and emitter rather than resetting BOCPD's run-length posterior:

```math
P(r_t = r \mid x_{1:t}) \propto P(r_{t-1} = r - 1 \mid x_{1:t-1}) \, (1 - h) \, \pi_t^{(r-1)} \quad (r > 0)
```

```math
P(r_t = 0 \mid x_{1:t}) \propto \sum_{r'} P(r_{t-1} = r' \mid x_{1:t-1}) \, h \, \pi_t^{(0)}
```

### 5. Hierarchical Specificity (`MT`)
When evidence cannot yet separate "Apple" from "Onion", it may still support the parent group "Food". `MT` evaluates internal tree nodes $v$ with leaf count $|v|$ across $K$ classes, committing to the most specific node satisfying both $`B_t(v) = \sum_{k \in v} b_t(k) \ge \tau`$ and a minimum specificity floor `min_sp`:

```math
\mathrm{sp}(v) = \frac{K - |v|}{K - 1}
```

## Experimental Pipeline

```mermaid
flowchart LR
    V["Raw Video<br/>(or Synthetic Stream)"] --> L["MediaPipe<br/>Landmarks"]
    L --> C["MLP<br/>Classifier"]
    C --> T["Probability Trays<br/>(T x K)"]
    T --> B["Bayesian Inference<br/>(M1 / M2 / M3 / MT)"]
    B --> S["Stopping Policy<br/>(Myopic / DP / Tree)"]
    S --> E["Evaluation<br/>(Latency, Risk, Perseveration)"]

    style V fill:#0F172A,stroke:#64748B,color:#F8FAFC
    style L fill:#1E3A8A,stroke:#60A5FA,color:#EFF6FF
    style C fill:#312E81,stroke:#818CF8,color:#EEF2FF
    style T fill:#0E7490,stroke:#22D3EE,color:#ECFEFF
    style B fill:#166534,stroke:#4ADE80,color:#F0FDF4
    style S fill:#9A3412,stroke:#FB923C,color:#FFF7ED
    style E fill:#581C87,stroke:#C084FC,color:#FAF5FF
```



## Results

We evaluated the framework across both a controlled synthetic generator (`evidence.py`, with co-articulation ramps and AR(1) correlated noise) and a real WLASL-derived probability dataset.

### Synthetic (Headline, Validated)

The synthetic benchmark tests five properties: belief filtering, adaptation across sign boundaries, the latency-accuracy frontier, probability calibration, and Bayes-risk minimization across four cost ratios.

> [!NOTE]
> **Myopic vs. Empirical DP Comparator:** The myopic policy is a one-step heuristic baseline that checks whether stopping now beats paying $c_w$ for one step. The `DP` comparator is an empirical finite-horizon approximation (not a universal optimality guarantee) whose estimates reflect its finite sample, discretized grid, and frozen fallback assumptions. In the saved report, it has higher risk at `cw/ce = 0.02` and `0.05`, and lower risk at `0.10` and `0.20`.

#### Stopping Frontier: Myopic vs. DP Reference Across Cost Ratios
`cw/ce` = ratio of per-frame wait cost ($c_w$) to misclassification error cost ($c_e$); **Risk** = realized Bayes risk $`c_w \cdot \text{Latency} + c_e \cdot (1 - \text{Accuracy})`$. All values are 10-seed means rounded to four decimal places.

| Cost Ratio (`cw/ce`) | Myopic Accuracy | Myopic Latency | Myopic Risk | DP Accuracy | DP Latency | DP Risk |
|---------------------:|----------------:|---------------:|------------:|------------:|-----------:|--------:|
| 0.02 | **0.9430** | 17.7095 | **0.4112** | 0.7810 | **15.1260** | 0.5215 |
| 0.05 | **0.8850** | 16.0365 | **0.9168** | 0.1600 | **1.5750** | 0.9188 |
| 0.10 | **0.8055** | 14.3125 | 1.6258 | 0.1050 | **0.0300** | **0.8980** |
| 0.20 | **0.6685** | 11.8315 | 2.6978 | 0.1050 | **0.0010** | **0.8952** |



#### Perseveration: Stale Re-emission Rate by Method
When a signer transitions from "Rock" to "Paper":
- `per_r` (Perseveration Rate): fraction of post-transition emissions that keep naming the *previous* sign.
- `err_r` (Sequence Error): overall fraction of incorrect emissions across multi-sign sequences (`N/A` for `MT`, since hierarchical emissions are not flat leaf predictions).
- `hdel` (Boundary Latency): average frames needed to emit the new sign after the ground truth switches.

| Method | Perseveration Rate (`per_r` ↓) | Sequence Error (`err_r` ↓) | Boundary Latency (`hdel` ↓) |
|--------|-------------------------------:|---------------------------:|----------------------------:|
| M1 static | 0.323 | 0.438 | 27.9 |
| M2 switch | **0.026** | 0.107 | 16.4 |
| M3 BOCPD  | 0.134 | 0.267 | 20.2 |
| MT tree   | N/A | N/A | **14.6** |
| M0 raw    | 0.078 | **0.066** | 21.4 |

`M0 raw` has lower sequence error (`0.066`) than `M2` (`0.107`) because it carries zero memory across boundaries. Compared with `M0`, `M2` reduces boundary latency by **23%** (`16.4` vs. `21.4` frames) and cuts perseveration by roughly **3x** (`0.026` vs. `0.078`) when transition frames briefly spike the old class. `M1 static` locks onto the first sign (`32.3%` perseveration, `27.9`-frame delay), whereas `MT tree` responds fastest (`14.6` frames) by committing to a coarse parent node while the boundary is still ambiguous.



#### Reliability & Calibration



#### Hierarchical Tree Specificity Sweep



### Real WLASL Pilot (Exploratory, N=14)

The same Bayesian engine was evaluated on real `.pth` MLP classifier outputs across $N = 14$ validation sequences from WLASL using a 4-configuration ablation grid sweeping minimum wait time (`t_min`) and confidence threshold (`tau`).

> [!WARNING]
> Across all 20 policy-configuration combinations, accuracy ranges from `0.0%` to `35.7%` (chance is `20.0%` for 5 classes). At $N = 14$, no single policy is statistically superior; this pilot is strictly diagnostic.

#### Real-Data Pilot Ablation Grid (N=14 Validation Sequences)

| Configuration | Method | Accuracy (%) | Mean Stop Frame | Mean Emissions |
|---------------|--------|-------------:|----------------:|---------------:|
| Baseline (`t_min=0, tau=0.50`) | M0 | 28.6% | 4.6 | 1.29 |
| Baseline (`t_min=0, tau=0.50`) | M1 | 28.6% | 3.4 | 1.57 |
| Baseline (`t_min=0, tau=0.50`) | M2 | 28.6% | 3.4 | 2.07 |
| Baseline (`t_min=0, tau=0.50`) | M3 | 28.6% | 3.4 | 2.29 |
| Baseline (`t_min=0, tau=0.50`) | MT | 21.4% | 0.0 | 1.93 |
| Baseline + `t_min=15` (`t_min=15, tau=0.50`) | M0 | 21.4% | 48.6 | 0.29 |
| Baseline + `t_min=15` (`t_min=15, tau=0.50`) | M1 | 14.3% | 42.5 | 0.57 |
| Baseline + `t_min=15` (`t_min=15, tau=0.50`) | M2 | 21.4% | 34.4 | 1.07 |
| Baseline + `t_min=15` (`t_min=15, tau=0.50`) | M3 | 14.3% | 35.0 | 1.29 |
| Baseline + `t_min=15` (`t_min=15, tau=0.50`) | MT | 14.3% | 41.6 | 0.86 |
| Baseline + higher `tau` (`t_min=0, tau=0.75`) | M0 | 0.0% | 55.6 | 0.00 |
| Baseline + higher `tau` (`t_min=0, tau=0.75`) | M1 | 28.6% | 7.4 | 1.43 |
| Baseline + higher `tau` (`t_min=0, tau=0.75`) | M2 | 28.6% | 7.6 | 1.57 |
| Baseline + higher `tau` (`t_min=0, tau=0.75`) | M3 | 28.6% | 7.3 | 1.71 |
| Baseline + higher `tau` (`t_min=0, tau=0.75`) | MT | 28.6% | 6.5 | 1.43 |
| Both together (`t_min=15, tau=0.75`) | M0 | 0.0% | 55.6 | 0.00 |
| Both together (`t_min=15, tau=0.75`) | M1 | 21.4% | 44.6 | 0.50 |
| Both together (`t_min=15, tau=0.75`) | M2 | **35.7%** | 38.3 | 0.64 |
| Both together (`t_min=15, tau=0.75`) | M3 | 21.4% | 40.9 | 0.79 |
| Both together (`t_min=15, tau=0.75`) | MT | 14.3% | 42.4 | 0.50 |









## Key Diagnostic Findings

**1. End-to-end integration runs.**
The Bayesian engine ingests real `.pth` classifier probability trays, runs recursive filtering, tracks changepoints, and evaluates hierarchical trees without structural failure.

**2. Policies often commit before the target gesture begins.**
Across all 14 real videos, baseline policies stop between frames `0` and `4.6`, while diagnostic onset estimates place meaningful target-gesture onset around frame `28.1` on average. Early idle or arm-lifting frames produce biased MLP probabilities that push the filter over threshold prematurely. Adding `t_min=15` and `tau=0.75` shifts `M2`'s mean stop frame to `38.3` and raises observed accuracy from `28.6%` (4/14) to `35.7%` (5/14), a one-sequence exploratory difference.

**3. BOCPD looks for transitions that do not exist in isolated clips.**
Across all four ablation settings, `55.6%–70.0%` of extra BOCPD emissions after the first decision were false positives. Because WLASL clips are isolated single-sign recordings with one constant label, classifier jitter triggers noise-driven false alarms rather than genuine transitions.

**4. Why `MT` committed at frame 0 (and why the synthetic benchmark is immune).**
In the baseline real pilot (`K = 5`), `MT` had a mean stop frame of `0.0`: under a uniform 5-class prior ($0.20$ per class), the 3-leaf coarse parent node `{0,1,4}` starts at frame 0 with aggregate mass $3 \times 0.20 = 0.60 \ge \tau$ ($\tau = 0.50$) and specificity $`(5 - 3)/(5 - 1) = 0.50 \ge \text{min\_sp}`$ (`0.25`), satisfying both stopping criteria at initialization.

> [!NOTE]
> **Why this does NOT affect the synthetic headline benchmark ($K = 10$ proof):**
> In `src/experiments.py`, $K = 10$, $\tau = 0.80$, and `min_sp = 0.25`. Under a uniform prior $b_0(k) = 0.10$, reaching $\tau = 0.80$ requires a coarse node with at least 8 leaves ($8 \times 0.10 = 0.80$). However, an 8-leaf node has specificity:
> ```math
> \text{sp}(v) = \frac{10 - 8}{10 - 1} = \frac{2}{9} \approx 0.2222 < 0.25
> ```
> Because $0.2222$ is strictly below `min_sp = 0.25`, instant frame-0 commitment under a uniform prior is mathematically impossible in the $K = 10$ synthetic benchmark.

**5. Internal verification identified and removed a fallback scoring bug.**
Audit of the real-pilot evaluation script (`results/findings.md`) caught a bug where conservative policies that refused to emit (such as `M0` at `tau=0.75`, with `0%` emissions) fell back to the final-frame argmax and were credited with `64.3%` accuracy. The fallback was removed and all four ablation configurations were re-scored so non-emissions receive zero credit.

## What This Repository Is (and Isn't)

This repository is **not** a state-of-the-art sign-language recognizer. Sign language recognition is simply the test bed. The core deliverable is the reusable **Bayesian sequential decision layer** (belief filtering, tempering, switching priors, changepoint resets, and optimal stopping mechanics), which you can attach to any noisy sequential classifier where decision timing matters.

## Limitations & Future Work

**Current real-pilot limitations:**
- **Tiny validation sample ($N = 14$)** and a **simple MLP backbone** with poorly calibrated rest-pose probabilities.
- **Isolated single-sign clips** instead of continuous multi-sign streams, depriving `M2` and `M3` of real transitions (Finding 3).
- **Small-vocabulary tree calibration ($K \le 5$):** Using `MT` on 5 classes requires raising $\tau$ or `min_sp` to prevent frame-0 prior saturation (Finding 4), and BOCPD's `h` and `cp_thr` need recalibration for real sensor noise.

**Planned directions:**
- **Dynamic Policy Optimization (MDP):** Framing optimal stopping as an MDP and training RL agents to adapt wait cost ($c_w$), error cost ($c_e$), and switching rate ($\rho$) dynamically based on stream volatility.
- **Multi-Agent Reinforcement Learning (MARL):** Running competing decision agents on the same stream to study Nash-equilibrium speed-accuracy trade-offs.
- **Continuous Gesture Streams & Deep Backbones:** Moving to continuous multi-sign video with Transformer or CNN backbones.

## Repository Structure

```text
Bayesian-decision-framework/
├── src/                                # Core decision-layer Python library & test suite
│   ├── evidence.py                     # Synthetic evidence stream generator
│   ├── belief.py                       # Recursive Bayesian filter & switching HMM
│   ├── stopping.py                     # Optimal stopping (Bayes tau & empirical DP reference)
│   ├── changepoint.py                  # Bayesian Online Changepoint Detection (BOCPD)
│   ├── tree_belief.py                  # Hierarchical coarse-to-fine belief tree
│   ├── policies.py                     # M0, M1, M2, M3, MT policy implementations
│   ├── metrics.py                      # Latency, perseveration, accuracy & specificity metrics
│   ├── experiments.py                  # Benchmark runner & plotting tools
│   ├── protocol.py                     # Study protocol & boundary invariants
│   ├── reporting.py                    # Report generation & JSON schema validation
│   ├── style.py                        # Self-contained plotting & Matplotlib helpers
│   ├── evaluate_validation.py          # Real-data pilot evaluation pipeline (exploratory)
│   ├── run_ablation_study.py           # Real-data pilot ablation experiment runner (exploratory)
│   ├── test_fixtures/                  # Deterministic test configuration & golden regression data
│   └── test_*.py                       # Full remediation, property, & preservation test suite
│
├── results/                            # Experimental reports & diagnostic audits
│   ├── full_synthetic_report.json      # 10-seed synthetic benchmark results
│   ├── evaluation_summary.json         # WLASL real pilot summary
│   ├── evaluation_results.csv          # Per-sequence real pilot results
│   ├── ablation_study_summary.json     # 4-config ablation summary
│   ├── ablation_study_results.csv      # 4-config per-sequence ablation results
│   └── findings.md                     # WLASL diagnostic audit report
│
├── figures/                            # Generated plots for README & reports
│   ├── pipeline_flowchart.png          # Experimental pipeline diagram
│   ├── frontier.png                    # Myopic vs. DP stopping frontier
│   ├── perseveration.png               # Stale re-emission comparison
│   ├── reliability.png                 # Probability calibration curve
│   ├── tree_specificity.png            # Hierarchical tree specificity
│   └── val_*.png                       # WLASL real-data evaluation & ablation plots
│
├── .python-version                     # Pinned CPython 3.11.9 runtime version
├── LICENSE                             # MIT License
├── README.md                           # Main documentation, methods table, & audit notes
├── requirements.txt                    # Pinned Python dependencies
└── pytest.ini                          # Pytest configuration & custom markers
```

### Note on Exploratory Evaluation Modules
`evaluate_validation.py` and `run_ablation_study.py` are standalone exploratory pilot scripts excluded from `pytest`'s default collection (`test_*.py` pattern in `pytest.ini`) and never imported by the synthetic benchmark modules (`experiments.py` or `test_*.py`).

## Setup & Reproduction

Requires Python 3.11 and the pinned dependencies in `requirements.txt` (`numpy==2.2.6`, `matplotlib==3.10.7`, `seaborn==0.13.2`, `pytest==9.0.2`, `hypothesis==6.112.1`):

```bash
pip install -r requirements.txt
```

Run the complete noninteractive test suite (covering all 11 defect-remediation clauses and 9 preservation requirements):

```bash
MPLBACKEND=Agg pytest -q
```

Regenerate `results/full_synthetic_report.json` and the four synthetic headline figures across all 10 predeclared seeds from scratch:

```bash
python src/experiments.py --out results/full_synthetic_report.json
```

## License / Citation

Released under the [MIT License](https://www.google.com/search?q=LICENSE). This research codebase is provided as an open-source reference implementation of the Bayesian Sequential Decision Framework:

```bibtex
@software{bhattacharya2026bayesian,
  author       = {Bhattacharya, Ayushi},
  title        = {Bayesian Sequential Decision Framework},
  year         = {2026},
  url          = {https://github.com/aiyu221b3/Bayesian-Decision-Framework},
  license      = {MIT}
}
```
