# Online Mixture of Autoregressive Experts — Learning to Gate Levinson–Durbin Predictors

ECE 685D final project (Project 1). An online forecaster for a vector time series
$X_1, X_2, \dots \in \mathbb{R}^n$ that combines $L$ vector-AR experts of orders $1..L$ through a softmax gate:

$$\tilde X_m = \sum_{i=1}^{L} \gamma_i\, Y_m(i), \qquad \gamma = \mathrm{softmax}\big(\mathrm{center}(\log w) + g_\theta(u)\big).$$

* **Experts** – VAR($p$) models re-fitted at every step from exponentially weighted autocovariances with one
  run of the (multichannel, Whittle) **Levinson–Durbin** recursion, with a stability guard.
* **Backbone** – the fixed rule of Algorithm 1 of Ding, Zhou & Tarokh [1] (exponential weighting + fixed share), $w$.
* **Learned residual** – a small MLP $g_\theta$, zero at initialization (so the system starts *exactly* as
  Algorithm 1), trained online with one AdamW step per time step and weight decay pulling it back to Algorithm 1.
* **Baselines** – Algorithm 1 alone, online FPE order selection, RLS linear stacking, the best single expert in
  hindsight; references: uniform average, segment oracle, per-step oracle; plus the full "learning ladder"
  (Hedge → Algorithm 1 → learned $(\eta,\alpha)$ → + residual → plain MLP gate).

Everything is strictly online (no look-ahead, verified bit-for-bit), runs on a laptop CPU, and **one command
reproduces every table and figure** in [`outputs/`](outputs/).

---

## Contents

1. [Quick start](#1-quick-start)
2. [Results at a glance](#2-results-at-a-glance)
3. [Repository layout](#3-repository-layout)
4. [Pipeline / workflow](#4-pipeline--workflow)
5. [Method](#5-method)
6. [Evaluation protocol](#6-evaluation-protocol)
7. [Where every figure and table comes from](#7-where-every-figure-and-table-comes-from)
8. [Implementation decisions not fixed by the project description](#8-implementation-decisions-not-fixed-by-the-project-description)
9. [Tests](#9-tests)
10. [References](#10-references)

---

## 1. Quick start

The repository retains the core implementation, reproducible experiments and tests, pinned data,
and report materials. Figures are kept only as PDFs; tables remain in CSV and Markdown, with a
combined `outputs/SUMMARY.md`. Temporary caches/logs and duplicate downloads are not retained.
The `--plots-only` command requires caches from a previous run; after cleanup, run step 05 normally.

```bash
# Python >= 3.10 for the general dependencies; a CPU build of PyTorch is enough
pip install -r requirements.txt          # numpy, scipy, pandas, matplotlib, torch, pytest

python experiments/run_all.py            # unit tests + steps 01..06, writes outputs/ and outputs/SUMMARY.md
```

| Command | What it does | Runtime / notes |
|---|---|---|
| `python experiments/run_all.py` | full pipeline: tests, data, expert checks, tuning, sanity checks, main experiments, ablations, output validation | runtime recorded in `outputs/run_manifest.json` |
| `python experiments/run_all.py --quick` | reduced tuning grids, 1 ablation seed (smoke test); writes to `outputs_quick/` so it never overwrites the real results | a few minutes |
| `python experiments/run_all.py --from 05` | resume from a step (earlier outputs are reused) | – |
| `python experiments/run_all.py --jobs 4` | limit the number of worker processes (default `min(8, cpus-1)`) | – |
| `python experiments/05_main.py --plots-only` | redraw main figures/tables from cached runs | ≈ 15 s |
| `python -m pytest -q` | unit tests only | ≈ 10 s |
| `python experiments/07_validate.py` | verify result coverage, finite metrics, required figures and data hashes | no retraining |

Each step can also be run on its own (`python experiments/0X_name.py --help`), in the order 01 → 06.
The complete ETTh1 and SILSO source snapshots are bundled in `data/snapshots/`; step 01 verifies their SHA-256 hashes. The default pipeline requires no data download.

`requirements.txt` contains the five runtime dependencies plus pytest for the required tests.
`outputs/run_manifest.json` records the exact package versions and Python version of the verified run.
To run into a separate directory in PowerShell, set `$env:OMAR_OUTPUTS = 'outputs_fresh'` before running
the pipeline. Remove that variable afterward with `Remove-Item Env:OMAR_OUTPUTS`. A fresh directory has
no caches. Resuming with `--from` assumes earlier steps were generated from the same source and settings;
rerun the complete pipeline after changing data or hyperparameters.

> **Reproducibility.** All seeds are fixed (`omar/config.py`): synthetic data and gate initialization use
> seeds 0, 1, 2; tuning uses a separate synthetic stream with seed 1000. The pinned SILSO snapshot contains all 3334 months through 2026-10,
> including its four provisional final months. No date or definitive-value filter is applied.
> Computations are in float64; parallel workers are single-threaded, so results do not depend on `--jobs`.

---

## 2. Results at a glance

The authoritative numbers for the report are generated by the pipeline:

* [`outputs/SUMMARY.md`](outputs/SUMMARY.md): main results, sanity checks and all ablation tables.
* [`main_results_long.csv`](outputs/05_main/tables/main_results_long.csv): unrounded metrics for every dataset, method and seed.
* [`proposed_vs_alg1.md`](outputs/05_main/tables/proposed_vs_alg1.md): paired relative differences to Algorithm 1.
* [`relative_to_best_expert.md`](outputs/05_main/tables/relative_to_best_expert.md): gains or losses against the best fixed AR expert.
* [`c_heterogeneous_experts.md`](outputs/06_ablation/tables/c_heterogeneous_experts.md): effect of adding non-AR experts.
* [`run_manifest.json`](outputs/run_manifest.json): versions, data/source/result hashes and coverage validation.

The switching synthetic experiments favor mixtures over the best fixed expert, but the incremental gain
from the learned residual over fixed share is small. ETTh1 provides stronger evidence for learning,
particularly with heterogeneous experts. On sunspots, the default residual does not beat the best fixed
AR expert; RLS and even the uniform average perform better. Since the uniform average is itself a convex
mixture, these results do not isolate the convexity constraint as the cause of the neural gate's weakness.

Report the three seeds as mean ± **sample** standard deviation. Real series are fixed, so their seed
variation reflects gate initialization, not uncertainty over independently sampled real-world series.
Ablation settings are evaluated for sensitivity analysis; do not use their held-out results to replace
the hyperparameters chosen on the tuning window. Negative regret to a segment oracle is possible because
a mixture can outperform every single expert in a segment. The per-step oracle is also a reference over
individual experts, not a universal lower bound over convex mixtures.

---

## 3. Repository layout

```
.
├── README.md                     this file
├── requirements.txt              dependencies for experiments and tests
├── docs/method_notes.md          derivations of every component (for the report's method section)
├── omar/                         the library: every algorithm lives here
│   ├── config.py                 single source of truth: paths, protocol constants, datasets, tuning grids
│   ├── data/
│   │   ├── synthetic.py          regime-switching VAR, drifting AR(1), stable-coefficient sampler, exact autocovariances
│   │   ├── real.py               snapshot verification + loaders for ETTh1 and SILSO sunspots
│   │   ├── standardize.py        causal per-channel standardization (expanding / warm-up statistics)
│   │   └── datasets.py           registry: dataset key + seed -> standardized stream, windows, segments, ground truth
│   ├── experts/
│   │   ├── levinson.py           scalar + Whittle (multichannel) Levinson-Durbin, stability guard, direct solve
│   │   ├── ar_bank.py            online bank of VAR(1..L) experts (EW autocovariances + LD at every step)
│   │   └── simple_experts.py     seasonal naive and exponential smoothing experts (ablation c)
│   ├── combiners/
│   │   ├── fixed_share.py        Algorithm 1 of [1] / Hedge (+ vectorized tuning grid, top-k)
│   │   ├── neural_gate.py        PROPOSED residual gate and the plain MLP gate (PyTorch, AdamW)
│   │   ├── features.py           scale-free gate inputs (error window, EWMAs, log w, X, log det Sigma)
│   │   ├── learned_share.py      Algorithm 1 with (eta, alpha) learned online (forward-mode / RTRL gradients)
│   │   └── baselines.py          uniform average, online FPE order selection, RLS stacking
│   ├── stream.py                 ExpertStream / RunResult containers
│   ├── metrics.py                cumulative MSE, decayed average, regrets, oracles
│   ├── analysis.py               re-adaptation after regime switches
│   ├── tuning.py                 tuning stages A (lam, eta, alpha) and B (gate hyperparameters)
│   ├── pipeline.py               cached expert streams, method registry, run_job, parallel_map
│   ├── plotting.py               figure style (fixed color per method) and helpers
│   └── reporting.py              logging, CSV + Markdown tables, "mean ± std" formatting
├── experiments/                  one script per pipeline step (run in this order)
│   ├── 01_prepare_data.py        verify snapshots + describe datasets
│   ├── 02_check_experts.py       project Step 2: LD vs direct solve, convergence, Sigma_p flattening, guard
│   ├── 03_tune.py                Sec. 1.5: hyperparameter tuning -> outputs/03_tuning/hparams.json
│   ├── 04_sanity.py              project Step 3: fail-fast sanity checks (a), (b) + end-to-end no-look-ahead test
│   ├── 05_main.py                project Step 4: all methods x all datasets x 3 seeds, figures
│   ├── 06_ablation.py            project Step 5: ablations (a)-(d)
│   ├── run_all.py                runs everything in order + writes outputs/SUMMARY.md
│   └── _bootstrap.py             import path / single-threaded BLAS (imported by every script)
├── tests/                        pytest unit tests (Levinson-Durbin vs direct solve, causality, update rules)
├── data/snapshots/               full source data + SHA-256 manifest (bundled for offline reproduction)
└── outputs/                      ALL results, one folder per step
    ├── SUMMARY.md                every key table in one file (auto-generated)
    ├── 01_data/  02_experts/  03_tuning/  04_sanity/  05_main/  06_ablation/
    │     └── tables/*.csv + *.md,  figures/*.pdf
    ├── logs/                     temporary run logs (generated only when running experiments; git-ignored)
    └── cache/                    temporary expert/run caches (generated only when running experiments; git-ignored)
```

---

## 4. Pipeline / workflow

```
01 data ─► 02 experts ─► 03 tuning ─► 04 sanity ─► 05 main ─► 06 ablation ─► outputs/SUMMARY.md
   │                        │                         │            ▲
   ▼                        ▼                         └────────────┘
data/snapshots/    03_tuning/hparams.json      05_main/tables/main_results_long.csv
                   (read by 04, 05 and 06)     (06 reuses it for the ladder and (d))

shared cache: outputs/cache/experts/*.npz = expert forecasts, computed once, reused by every step and method
```

| Step | Script | Project description | What it produces |
|---|---|---|---|
| 01 | `01_prepare_data.py` | Sec. 1.2 Dataset | verifies pinned ETTh1 + sunspots; dataset table; overview figures |
| 02 | `02_check_experts.py` | **Step 2** Implement the experts | LD = direct solve (all orders, $n \in \{1,2,3,7\}$); timing vs $L$; coefficient and $\Sigma_p$ convergence on $T=\infty$, flattening at $p_0 = 4$; guard statistics; order identifiability |
| 03 | `03_tune.py` | Sec. 1.5 Hyperparameters | stage A: $\lambda \times \eta \times \alpha$ for Algorithm 1; stage B: residual (lr, wd), plain gate (lr, wd), learned-$(\eta,\alpha)$ lr, SES constant → `hparams.json` |
| 04 | `04_sanity.py` | **Step 3** sanity checks | (a) frozen residual = Algorithm 1; (b) stationary data: mixture ≈ best expert ≈ FPE; (c) no look-ahead |
| 05 | `05_main.py` | **Step 4** Experiments | main tables (synthetic $n=1$, synthetic $n=3$, real), $\gamma$ trajectories vs true order, re-adaptation, error-vs-time and regret curves |
| 06 | `06_ablation.py` | **Step 5** Ablation and discussion | (a) $L$, $\lambda$, $K$, features, replay; (b) learning ladder, lr × wd sweep, top-$k$; (c) non-AR experts; (d) when does the mixture win |

**Why it is fast and still strictly online.** The experts never read anything the combiner produces, so
running the expert bank over the whole stream first (row $m$ computed from $X_{1..m-1}$ only) and then each
combiner over the cached forecasts is *identical* to interleaving the six sub-steps of the online update.
The expert forecasts are cached in `outputs/cache/experts/` and shared by every method (as required: "all
run on the same stream, with the same experts"), and independent (dataset, seed, method) jobs run in parallel
processes. The equivalence and causality are checked by perturbing the raw series from a time $m^\star$ on and
verifying that every forecast and gate weight used up to $m^\star$ is bit-identical (step 04 (c), unit tests).

---

## 5. Method

Full derivations: [`docs/method_notes.md`](docs/method_notes.md).

**Online update at every step $m$** (project Sec. 1.3): (1) experts predict $Y_m(1..L)$; (2) the gate predicts
$\gamma_m$; (3) $X_m$ is observed; (4) $\hat R(k) \leftarrow \lambda \hat R(k) + (1-\lambda) X_m X_{m-k}^\top$ and Levinson–Durbin is
re-run; (5) the backbone takes the exponential + fixed-share step; (6) one AdamW step on $\|X_m - \tilde X_m\|^2$ with
$Y_m$ and $\log w$ detached.

| Component | Implementation | Key choices |
|---|---|---|
| AR experts | `omar/experts/ar_bank.py`, `levinson.py` | $L = 8$; $\hat R(0) \mathrel{+}= \epsilon\,\mathrm{tr}(\hat R(0))/n\,I$, $\epsilon = 10^{-3}$; guard $\sigma_{\max}(\Sigma_f^{-1/2}\Delta\Sigma_b^{-\top/2}) < 1 - 10^{-4}$; failed orders keep last step's coefficients |
| Algorithm 1 | `omar/combiners/fixed_share.py` | log-space updates; $(\eta, \alpha)$ tuned |
| Residual gate | `omar/combiners/neural_gate.py`, `features.py` | $u \in \mathbb{R}^{(K+3)L}$ ($K = 5$ error vectors, EWMAs $\beta \in \{0.9, 0.99\}$, $\mathrm{center}(\log w)$) made scale-free by centered logs; hidden 32 (2,344 parameters); $W_2 = b_2 = 0$; `torch.optim.AdamW`, lr $\le 10^{-3}$, wd tuned; float64 |
| FPE | `omar/combiners/baselines.py` | $\log\det\Sigma_p + n\log\frac{N_\text{eff}+pn+1}{N_\text{eff}-pn-1}$, $N_\text{eff} = 1/(1-\lambda)$, one-hot |
| RLS stacking | `omar/combiners/baselines.py` | unconstrained $w \in \mathbb{R}^L$ shared across channels, $P_0 = I$, $w_0 = 1/L$, $\lambda_\text{rls} = 1$ |
| Learned $(\eta,\alpha)$ | `omar/combiners/learned_share.py` | $\eta = e^a$, $\alpha = \sigma(b)$, RTRL sensitivity (exact at fixed parameters; online approximation during updates), Adam |
| Plain MLP gate | `omar/combiners/neural_gate.py` (`backbone=None`) | logits $= g_\theta(u)$ only (no $\log w$ input) |

---

## 6. Evaluation protocol

| Item | Setting |
|---|---|
| Datasets | synthetic regime-switching VAR, $n \in \{1, 3\}$, length $10^4$, $T \in \{500, 2000, \infty\}$ (19 / 4 / 0 switches), order cycle 2→6→3→8, coefficients redrawn per regime (spectral radius 0.9), $N(0, I)$ noise, 200-step burn-in per regime; drifting AR(1) of [1, Ex. 4] (0.9 → −0.9 over the first half, then 0.8); ETTh1 (7 channels, 17,420 steps, `date` dropped); SILSO monthly sunspots (3,334 steps) |
| Warm-up | $T_0 = 5L = 40$ steps: initialize $\hat R$, LD, the gate's error window; backbone uniform at $T_0$; nothing scored before |
| Standardization | per channel, $z_m = (x_m - \mu_{m-1})/\sigma_{m-1}$ with expanding-window statistics of the past (warm-up statistics inside the warm-up) |
| Tuning | synthetic: a separate stream (seed 1000); real: the first 20 % of the series. Tuned: $\lambda$, Algorithm 1's $(\eta, \alpha)$, the residual's lr and weight decay (+ ladder / ablation-only parameters) |
| Evaluation | synthetic: seeds 0, 1, 2 (data + gate init), $m \in [T_0, 10^4)$; real: the remaining 80 %, processed exactly once (the series is run online from $T_0$, only the last 80 % is scored), gate seeds 0, 1, 2 |
| Metrics | cumulative MSE $\frac1M\sum\ell_m$ with $\ell_m = \lVert X_m - \tilde X_m\rVert^2$; decayed average ($\beta = 0.99$, zero initial value, no bias correction); regret to the best fixed expert, to the segment oracle (true regimes; 500-step blocks on real data), to the per-step oracle; mean ± std over seeds |

---

## 7. Where every figure and table comes from

All paths are relative to `outputs/`. Every table exists as `.csv` and `.md`, every figure as `.pdf`.
To regenerate one item, run its step (or `run_all.py --from <step>`). Step 05 can redraw from cached runs
with `05_main.py --plots-only`; otherwise each experiment step recomputes its own results.

| Output | Content | Project item |
|---|---|---|
| **Step 01 – `experiments/01_prepare_data.py`** | | |
| `01_data/tables/datasets` | sizes, warm-up, tuning / evaluation windows, segments | Sec. 1.2, 1.5 |
| `01_data/figures/synthetic_overview` | the six regime-switching streams (seed 0) shaded by true order | Sec. 1.2 |
| `01_data/figures/drift_overview` | drifting AR(1) and its true coefficient | Sec. 1.2 |
| `01_data/figures/etth1_overview`, `sunspots_overview` | real series with the 20 % / 80 % split | Sec. 1.2 |
| **Step 02 – `experiments/02_check_experts.py`** | | |
| `02_experts/tables/levinson_vs_direct` | LD vs `np.linalg.solve` (all orders, n = 1, 2, 3, 7): max error ~1e-16 | Step 2, Sec. 1.4 |
| `02_experts/tables/levinson_timing_vs_L` | all orders at once: LD vs L direct solves, L = 8…64 | Step 1 (ii) |
| `02_experts/figures/coef_convergence` (+ table) | relative error of the AR(4) coefficients vs time, λ ∈ {0.99, 0.999, 0.9999} | Step 2 |
| `02_experts/figures/sigma_vs_order` (+ table) | $(1/n)\log\det\Sigma_p$ vs p: online vs exact population, flattening at $p_0 = 4$ | Step 2 |
| `02_experts/figures/sigma_over_time` | $\Sigma_p$ trajectories, p = 1..8 | Step 2 |
| `02_experts/tables/guard_stats` | how often the stability guard stops the recursion, per dataset and λ | Sec. 1.3 |
| `02_experts/tables/order_identifiability` | population gain of the true last lag under our generator | Sec. 1.2 |
| **Step 03 – `experiments/03_tune.py`** | | |
| `03_tuning/hparams.json`, `tables/selected_hparams` | selected λ, η, α, lr, wd (+ ladder / ablation parameters) | Sec. 1.5 |
| `03_tuning/tables/alg1_grid.csv`, `lambda_selection`, `gate_grid`, `ses_grid` | full tuning grids | Sec. 1.5 |
| `03_tuning/figures/alg1_grid_heatmaps` | Algorithm 1 tuning loss over (η, α) at the selected λ | Sec. 1.5 |
| **Step 04 – `experiments/04_sanity.py`** | | |
| `04_sanity/tables/a_frozen_residual_equals_alg1` | sanity check (a): max \|γ − w\| < 1e-13 on every dataset | Step 3 (a) |
| `04_sanity/tables/b_stationary_matches_best_and_fpe` | sanity check (b) on T = ∞, 3 seeds | Step 3 (b) |
| `04_sanity/tables/c_no_lookahead` | perturbed future → everything before m* bit-identical | Sec. 1.5 |
| **Step 05 – `experiments/05_main.py`** | | |
| `05_main/tables/main_synthetic_n1`, `main_synthetic_n3`, `main_real` | cum. MSE + regrets (best expert / segment oracle / per-step oracle) for every method and reference, mean ± std | Step 4, Sec. 1.7 |
| `05_main/tables/relative_to_best_expert`, `proposed_vs_alg1` | paired and best-expert comparisons | Step 4 |
| `05_main/tables/readaptation` (+ `readaptation_per_switch.csv`) | re-adaptation time and switch cost | Step 4 |
| `05_main/tables/main_results_long.csv` | every (dataset, seed, method) row | – |
| `05_main/figures/gamma_<dataset>`, `gamma_zoom_<dataset>` | $\gamma_i$ trajectories (proposed, Algorithm 1) and mean order vs true order | Step 4, Sec. 1.7 |
| `05_main/figures/drift_tracking` | AR(1) coefficient tracking, gate weights, decayed loss | Step 4 |
| `05_main/figures/error_curves_<group>` | decayed running average of the loss, and its excess over the best expert | Step 4, Sec. 1.7 |
| `05_main/figures/regret_curves_<group>` | cumulative regret to the best expert over time | Step 4 |
| `05_main/figures/regret_to_segment_<group>` | regret to the segment oracle, including the per-step oracle reference | Step 4 |
| `05_main/figures/switch_response` | loss aligned at regime switches | Step 4 |
| **Step 06 – `experiments/06_ablation.py`** | | |
| `06_ablation/tables/a_num_experts_L_*` | L ∈ {4, 8, 12} | Step 5 (a) |
| `06_ablation/tables/a_forgetting_lambda_*`, `figures/lambda_ablation` | λ ∈ {0.97 … 0.9995} | Step 5 (a) |
| `06_ablation/tables/a_K`, `a_features`, `a_replay` | error window K, gate input features, replay buffer | Step 5 (a), Sec. 1.3 |
| `06_ablation/tables/b_learning_ladder`, `figures/learning_ladder` | Hedge → Alg. 1 → learned (η, α) → + residual → plain MLP, with seed variance | Step 5 (b) |
| `06_ablation/tables/b_lr_wd_sweep`, `figures/lr_wd_sweep` | residual lr × weight decay | Step 5 (b) |
| `06_ablation/tables/b_topk_gating` | top-k sparse gating, k ∈ {1, 2, 3} | Step 5 (b) |
| `06_ablation/tables/c_heterogeneous_experts` | + SES (+ seasonal naive 24 on ETTh1) | Step 5 (c) |
| `06_ablation/tables/d_characterization`, `figures/d_gain_vs_switching_potential` | when the mixture beats the best single expert | Step 5 (d) |
| `06_ablation/tables/ablation_results_long.csv` | every ablation row | – |

Ablations (a)–(c) use the datasets `syn_n1_T500`, `syn_n3_T500`, `etth1`, `sunspots` × 3 seeds
(`config.ABLATION_KEYS`); the ladder and (d) use all nine datasets from step 05.

---

## 8. Implementation decisions not fixed by the project description

| Decision | Choice and reason |
|---|---|
| Scale of the Gaussian coefficient draws | $A_k \sim N(0, 0.1^2/n)$, then $A_k \leftarrow c^k A_k$ with $c = 0.9/\rho$, which multiplies every companion eigenvalue by $c$ (spectral radius exactly 0.9). A small initial scale keeps $c$ near 1 so that high lags are not geometrically suppressed; with unit-variance draws the order-8 lag improves $\log\det\Sigma$ by < 0.01 and the true order is unidentifiable. See `02_experts/tables/order_identifiability.md`. |
| Experts with no valid fit yet | an order that has never passed the guard copies the highest valid order (zero-padded) instead of predicting 0 |
| Bias correction of $\hat R$ | divide by $1 - \lambda^m$ before LD, so $\Sigma_p$ is in data units from the first steps (coefficients are scale-invariant) |
| Standardization | expanding-window statistics (causal) for every dataset, which also handles the level shifts of ETTh1 |
| Tuning data for synthetic sets | a separate stream (seed 1000) so the evaluation seeds are never seen during tuning |
| Selecting λ | jointly with $(\eta, \alpha)$ by Algorithm 1's tuning loss; every method then uses the same experts |
| Segment oracle | true regimes on synthetic data (two halves for the drifting AR(1)), 500-step blocks aligned with the evaluation window on real data |
| Gate warm-up | error window / EWMAs filled with the last warm-up errors; the gate is not trained during warm-up |
| Feature floor | $\mathrm{slog}(e) = \mathrm{center}(\log(e + 0.01\,\bar e))$: scale-free, bounded when an error is ≈ 0 |
| Learned $(\eta, \alpha)$ | starts from tuned eta and alpha clipped to [1e-5, 0.5] so its logit is finite; online Adam updates may improve or worsen prediction |
| Plain MLP gate | its own (wider) lr grid; inputs exclude $\log w$ |
| Sunspots | all 3334 months of the pinned full snapshot through 2026-10, including provisional values |
| Precision / speed | float64 everywhere (sanity check (a) holds to $10^{-13}$); fused AdamW kernel; single-threaded workers, process-level parallelism |
| Re-adaptation time | steps until the gate's mean order crosses the midpoint between the old and the new true order and stays there for 25 steps |

---

## 9. Tests

```bash
python -m pytest -q        # 30 tests, ~10 s
```

* `tests/test_levinson.py` – Levinson–Durbin (scalar and Whittle) against `np.linalg.solve` of the
  block-Toeplitz Yule–Walker system for $n \in \{1,2,3,7\}$ and all orders; exact recovery of $A$ and
  $\Sigma_p = I$ ($p \ge p_0$) from population autocovariances; the stability guard on invalid input; stability of
  the generator.
* `tests/test_online.py` – causality of standardization, experts and gates under a perturbed future; frozen
  residual = Algorithm 1; the fixed-share update rule; vectorized grid = streaming implementation; RLS = ridge
  closed form; RTRL gradient of the learned $(\eta,\alpha)$ = finite differences.
* `tests/test_protocol.py` – prescribed decayed-average recurrence, evaluation-window oracle metrics,
  causal sunspot missing-value handling, cache invalidation, and one baseline match per ablation seed.

---

## 10. References

The first nine entries follow the course handout numbering, so the report can use the same references.

1. J. Ding, J. Zhou, and V. Tarokh, "Asymptotically optimal prediction for time-varying data generating
   processes," *IEEE Transactions on Information Theory*, vol. 65, no. 5, pp. 3034-3067, 2019.
2. J. Durbin, "The fitting of time-series models," *Review of the International Statistical Institute*,
   vol. 28, pp. 233-244, 1960.
3. P. Whittle, "On the fitting of multivariate autoregressions, and the approximate canonical
   factorization of a spectral density matrix," *Biometrika*, vol. 50, pp. 129-134, 1963.
4. H. Akaike, "Fitting autoregressive models for prediction," *Annals of the Institute of Statistical
   Mathematics*, vol. 21, pp. 243-247, 1969.
5. N. Cesa-Bianchi and G. Lugosi, *Prediction, Learning, and Games*, Cambridge University Press, 2006,
   Chapters 2-3; Y. Freund and R. E. Schapire, "A decision-theoretic generalization of on-line learning
   and an application to boosting," *JCSS*, vol. 55, pp. 119-139, 1997.
6. R. A. Jacobs, M. I. Jordan, S. J. Nowlan, and G. E. Hinton, "Adaptive mixtures of local experts,"
   *Neural Computation*, vol. 3, no. 1, pp. 79-87, 1991.
7. N. Shazeer et al., "Outrageously large neural networks: The sparsely-gated mixture-of-experts layer,"
   ICLR 2017, arXiv:1701.06538.
8. D. H. Wolpert, "Stacked generalization," *Neural Networks*, vol. 5, no. 2, pp. 241-259, 1992;
   L. Breiman, "Stacked regressions," *Machine Learning*, vol. 24, pp. 49-64, 1996.
9. S. Haykin, *Adaptive Filter Theory*, 5th ed., Pearson, 2014, Chapter 10.

Additional implementation and data references:

* R. A. Wiggins and E. A. Robinson, "Recursive solution to the multichannel filtering problem,"
  *J. Geophysical Research*, vol. 70, pp. 1885-1891, 1965.
* I. Loshchilov and F. Hutter, "Decoupled weight decay regularization," ICLR 2019.
* H. Zhou et al., "Informer: Beyond efficient transformer for long sequence time-series forecasting,"
  AAAI 2021; [ETDataset](https://github.com/zhouhaoyi/ETDataset).
* SILSO World Data Center, Royal Observatory of Belgium;
  [Monthly mean total sunspot number](https://www.sidc.be/SILSO/datafiles).
