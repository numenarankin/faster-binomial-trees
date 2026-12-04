# High-Performance American Option Pricing with Stacked Binomial Trees

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

**Sub-millisecond CPU chains, 204M+ options/sec on 8x NVIDIA H200 GPUs, and 18 years of real U.S. ETF option history (53.4 million contracts) priced in 0.52 seconds.**

This repository documents the design, mathematical engineering, systems optimization, and cloud GPU scaling of a high-precision American option pricing engine built for the Chicago Booth Security Pricing final project. Starting from a textbook pure-Python Cox-Ross-Rubinstein (CRR) binomial tree that takes **86.3 seconds** (subset-scaled from 100 stratified contracts) to price a single 8,169-contract SPY option chain to `$0.01` root-mean-square (RMS) accuracy, we sequentially stack **14 numerical, algorithmic, and hardware enhancements** across Cython/C, Rust AVX2+FMA, and multi-tier FP64 CUDA.

On a single NVIDIA H100 GPU, our winning stacked engine (`v16`) prices the same 8,169-contract chain in **0.24 ms** (fixed `N=51`, `RMS = $0.00778`, `362,605x` faster than pure-Python CRR at equal portfolio RMS) or **5.71 ms** at `$0.00010` portfolio RMS (`tol=1e-4`, `P99 |Err| = $0.00035`). Scaled across an 8x GPU cluster on Modal, it prices **10.55 million** historical SPY trades in **55.5 ms** (8x H100, `$0.00049` compute cost) and **53.41 million** SPY, QQQ, and IWM quotes spanning 2008 to 2025 in **0.52 seconds** (8x H200, `$0.0052` compute cost), with **zero NaNs** and **bit-identical (`0.0` max diff)** results between 1 GPU and 8 GPUs.

**Additional WRDS benchmark (August 28, 2025):** Eight H100s priced **225,870 American contracts on 4,047 underlying securities** in **1.098 ms** of warm wall time at 51 steps in the base scenario. Against an independent PDE reference for every contract, RMS error was **$0.00230** and 99th-percentile absolute error was **$0.00567** per share. This is a separate one-day experiment, not the December chain or the 18-year throughput test.

At a one-tenth-of-a-penny target (`P99 |Err| ≤ $0.001` per share), the same eight H100s finished both dividend scenarios in **5.59 ms** of summed warm pricing time (**2.74 ms** base + **2.85 ms** high-dividend at fixed `N=201`), for about **`$0.00005`** of Modal H100 compute at the current list rate (`$0.001192` per GPU-second). Setting the adaptive engine to `tol=0.001` took **16.60 ms** / **`$0.00016`**. Modal attaches at most **8 H100s per container**, so this batch is already at the single-node maximum; more GPUs would require multi-node sharding and would mainly cut overhead-limited wall time, not GPU-seconds. Against **QuantLib 1.44** on the same August chains (Apple M5 Max CPU), no stock American engine — binomial CRR/LR, QD+, QD-FP, BAW/BS/Ju, or coarse FD — matched GPU wall time; the fastest competitive-accuracy CPU engine (`QdFpAmericanEngine` fast scheme) still needed **~4.3 s** for the market day versus **1.10 ms** on 8x H100. On the same Mac, our best CPU engine (`v14r`) beat QuantLib QD+ and QdFp-fast by about **~100x to 135x** on the SPY chain (and still **~18x to 57x** at one thread). Full methodology, SPY one-H100 scores, and reproduction scripts: [experiments/wrds_august_2025](experiments/wrds_august_2025/README.md).

---

## Table of Contents

0. [Presentation Outline](#0-presentation-outline)
1. [What Are Binomial Trees and Why Do They Matter?](#1-what-are-binomial-trees-and-why-do-they-matter)
2. [Benchmark Methodology, Oracle Accuracy, and Project Scope](#2-benchmark-methodology-oracle-accuracy-and-project-scope)
3. [Sequential Algorithm Evolution: Math, CS, and What Failed](#3-sequential-algorithm-evolution-math-cs-and-what-failed)
4. [The Winning Stacked Architecture (`v14r` CPU and `v16` GPU)](#4-the-winning-stacked-architecture-v14r-cpu-and-v16-gpu)
5. [GPU Hardware Engineering and Serverless Cloud Deployment](#5-gpu-hardware-engineering-and-serverless-cloud-deployment)
6. [Benchmark Results: Single-Chain Accuracy, Tail Errors, and Hardware Comparison](#6-benchmark-results-single-chain-accuracy-tail-errors-and-hardware-comparison)
7. [Real-World Market Scale: 18 Years of SPY, QQQ, and IWM on 8x GPUs](#7-real-world-market-scale-18-years-of-spy-qqq-and-iwm-on-8x-gpus)
8. [Economic and Practical Implications](#8-economic-and-practical-implications)
9. [Quickstart, Data Pipeline, and Reproducibility](#9-quickstart-data-pipeline-and-reproducibility)

---

## 0. Presentation Outline

~8 minutes total. Speaker order and talking points map onto the numbered sections below.

### Intro — Kai
Brief framing: who we are, what this project is, and how the talk will flow (problem → methods → results → implications).

### Jason — The problem (~1 min)
*What are we doing, and why does it matter?*
- What are binomial trees?
- What is Cox–Ross–Rubinstein (CRR)?
- Why do we care about American option trees in particular?
- Can we make them faster without giving up usable accuracy?

→ Sections [1](#1-what-are-binomial-trees-and-why-do-they-matter)–[2](#2-benchmark-methodology-oracle-accuracy-and-project-scope)

### Rankin — The enhancements (~3 min)
*How are we doing it?*
- The three improvements from the original assignment
- The additional layers we stacked on top (numerical, algorithmic, and systems)
- The theory for why each layer should help: the math of why one algorithm is faster or more accurate than another at equal error

→ Sections [3](#3-sequential-algorithm-evolution-math-cs-and-what-failed)–[5](#5-gpu-hardware-engineering-and-serverless-cloud-deployment)

### Kai — Benchmarking (~2 min)
*What were the results?*
- What actually happened when we measured the stack
- Headline speed and accuracy results (CPU `v14r`, GPU `v16`, WRDS market day, QuantLib comparisons)
- What worked, what did not, and why the failures failed

→ Sections [3](#3-sequential-algorithm-evolution-math-cs-and-what-failed) (failures), [6](#6-benchmark-results-single-chain-accuracy-tail-errors-and-hardware-comparison)–[7](#7-real-world-market-scale-18-years-of-spy-qqq-and-iwm-on-8x-gpus), and [8.4](#84-quantlib-comparison-on-the-august-wrds-day)

### Chelsea — Implications (~2 min)
*What do the results mean, and why does that matter?*
- The accuracy vs. speed tradeoff in practice
- Why wall-clock speed matters for research, risk, and trading workflows
- Structural meaning: pricing compute stops being the scarce resource
- Who benefits — including individual investors and small teams who can now run binomial trees at meaningful scale on a laptop or cheap cloud GPUs
- Honest limits: our baseline is a textbook CRR tree, not a production institutional pricer, so the relative speedups are partly against a deliberately slow starting point
- Closing note: the absolute times and cloud economics still open the door; availability of these algorithms plus on-demand cloud compute democratizes access to pricing machinery that used to sit behind desk clusters — and, with it, more of the research and order-flow analysis that depends on that machinery

→ Section [8](#8-economic-and-practical-implications)

### Slide figures (by speaker)

PNG charts live in [`assets/presentation/`](assets/presentation/). Filenames start with the speaker they support. To regenerate after editing numbers or layout:

```bash
python3 scripts/presentation/make_presentation_charts.py
```

Inputs: [`assets/presentation/chart_data.json`](assets/presentation/chart_data.json). Plotting code: [`scripts/presentation/make_presentation_charts.py`](scripts/presentation/make_presentation_charts.py).

| File | Helps |
| :--- | :--- |
| `kai_intro_talk_roadmap.png` | Kai — intro roadmap |
| `jason_american_tree_mental_model.png` | Jason — why Americans need a tree |
| `jason_why_naive_trees_are_expensive.png` | Jason — O(N²) cost |
| `rankin_enhancement_speedup_ladder.png` | Rankin — stacked speedups |
| `rankin_why_LR_richardson_uses_fewer_nodes.png` | Rankin — fewer nodes at equal accuracy |
| `kai_headline_wall_times_spy_and_gpu.png` | Kai — headline timings |
| `kai_same_mac_v14r_vs_quantlib_spy.png` | Kai — local v14r vs QuantLib |
| `kai_what_worked_and_what_failed.png` | Kai — wins vs failures |
| `chelsea_accuracy_vs_speed_pareto_spy.png` | Chelsea — accuracy vs speed |
| `chelsea_democratization_wall_times_across_scales.png` | Chelsea — scale / access |
| `chelsea_who_benefits_from_fast_trees.png` | Chelsea — who benefits |

---

## 1. What Are Binomial Trees and Why Do They Matter?

### 1.1 The Core Problem: Why Black-Scholes Is Not Enough

Every exchange-listed single-stock and ETF option in the United States (SPY, QQQ, IWM, AAPL, NVDA, TSLA) is **American-style**: the holder can exercise the contract at *any* moment up to expiration $T$, not just at maturity.

For European options, the Black-Scholes-Merton (BSM) formula yields an exact closed-form price in nanoseconds. For American options, early exercise introduces a **free-boundary optimal stopping problem**: at every instant $t \in [0, T]$ and stock price $S_t$, the holder must decide whether the immediate intrinsic payoff exceeds the continuation value of holding the option alive. No general closed-form analytical solution exists for finite-maturity American puts or dividend-paying American calls. Numerical methods are mandatory.

### 1.2 How a Binomial Tree Works

Introduced by Cox, Ross, and Rubinstein (1979), a binomial tree discretizes continuous geometric Brownian motion into $N$ discrete time steps of length $\Delta t = T / N$. At each step, the underlying price $S$ moves either up by a factor $u$ (with risk-neutral probability $p$) or down by a factor $d$ (with probability $1 - p$).

Because an up-then-down move equals a down-then-up move ($S \cdot u \cdot d = S \cdot d \cdot u$), the tree **recombines** into a lattice with $n + 1$ nodes at step $n$, rather than $2^n$ paths. Pricing proceeds in two phases:

1. **Terminal Payoff ($n = N$):** Compute the exact expiration payoff at all $N + 1$ terminal nodes:
   $$V_{N, j} = \max\bigl(\xi (S_0 u^j d^{N-j} - K),\; 0\bigr), \quad j = 0, \dots, N$$
   where $\xi = +1$ for a call and $\xi = -1$ for a put.
2. **Backward Induction ($n = N - 1, \dots, 0$):** Step backward through time. At every node $(n, j)$, compare the discounted risk-neutral continuation value against the immediate exercise payoff:
   $$V_{n, j} = \max\Bigl(e^{-r \Delta t}\bigl[p V_{n+1, j+1} + (1 - p) V_{n+1, j}\bigr],\; \xi (S_{n, j} - K)\Bigr)$$

When the loop reaches $n = 0$, the single remaining value $V_{0, 0}$ is the fair American option price.

### 1.3 Why Naïve Trees Are Computationally Expensive

A single $N$-step tree evaluates $\frac{(N+1)(N+2)}{2} = O(N^2)$ nodes. Worse, standard CRR trees suffer from **oscillatory ("sawtooth") convergence**: as $N$ increases, the discrete terminal nodes sweep back and forth across the strike kink $K$, causing the pricing error to alternate in sign between even and odd $N$ and decay slowly at $O(1/N)$. Achieving institutional-grade `$0.0001` accuracy with a naïve CRR tree requires $N \approx 34{,}000$ steps per option (~580 million lattice nodes per contract), which is computationally untenable across tens of thousands of live contracts or millions of historical quotes.

---

## 2. Benchmark Methodology, Oracle Accuracy, and Project Scope

### 2.1 Ground-Truth Reference Oracle

To eliminate circular validation (comparing one binomial tree against a slightly larger binomial tree), all single-chain accuracy metrics in Section 6 are evaluated against an independent, lattice-free **Step 2 Reference Oracle** (`scripts/data/_reference_oracle.pyx`, `scripts/data/compute_reference_prices.py`):

* **Method:** Quadratic-graded spatial grid Rannacher Crank-Nicolson finite-difference PDE solver with Brennan-Schwartz projected SOR for the American free boundary, combined with Richardson extrapolation across spatial/temporal refinements.
* **Verified Oracle Precision:** $\text{RMS} \le 2 \times 10^{-6}$ (`$0.000002`), roughly 50x tighter than our tightest `$0.0001` target tolerance.
* **Scope Boundary:** The Step 2 PDE oracle was computed and frozen on both 8,169-contract SPY benchmark chains (`benchmark_chain.parquet` and `benchmark_chain_high_div.parquet`). **No PDE oracle was run on the 10.55M, 20.70M, or 53.41M 18-year historical datasets** in Section 7; on those large-scale runs, correctness is verified via zero NaN/Inf outputs, no-arbitrage sanity checks, and exact `0.0` bit-equality between 1-GPU and 8-GPU execution.

### 2.2 Benchmark Datasets

| Dataset | Contracts | Source & Filter | Interest / Dividend Regime | Accuracy Oracle |
| :--- | ---: | :--- | :--- | :--- |
| **SPY Base Chain** (`benchmark_chain.parquet`) | 8,169 | Real SPY quotes (2025-12-11 & 2025-12-12), `vol > 0`, `T > 7/365` | $r = 4.5\%$, $q = 1.3\%$ (puts exercise early; calls near-European) | Frozen Step 2 PDE (`ref_price`) |
| **SPY High-Div Chain** (`benchmark_chain_high_div.parquet`) | 8,169 | Same 8,169 real SPY contracts with elevated continuous yield | $r = 4.5\%$, $q = 5.0\%$ ($q > r$: *both* calls and puts exercise early) | Frozen Step 2 PDE (`ref_price`) |
| **18-Year SPY Trades** (`spy_18yr_vol_gt_0.parquet`, `12.42 MiB`) | 10,551,756 | Real SPY options (2008-01-02 to 2025-12-12), `vol > 0` | $r = 4.5\%$, $q = 1.3\%$ | Scale/parity run (no PDE oracle) |
| **18-Year 3-ETF Active** (`spy_qqq_iwm_18yr.parquet`, `has_vol=True`) | 20,700,054 | Real SPY, QQQ, IWM options (2008-01-02 to 2025-12-15), `vol > 0` | $r = 4.5\%$, $q \in \{1.3\%, 0.6\%, 1.4\%\}$ | Scale/parity run (no PDE oracle) |
| **18-Year 3-ETF All Quotes** (`spy_qqq_iwm_18yr.parquet`, `38.60 MiB`) | 53,407,063 | All valid SPY, QQQ, IWM quotes (2008-01-02 to 2025-12-15), incl. `vol = 0` | $r = 4.5\%$, $q \in \{1.3\%, 0.6\%, 1.4\%\}$ | Scale/parity run (no PDE oracle) |

### 2.3 Mapping to the Chicago Booth Project Prompt

The course specification (Chicago Booth Security Pricing specification) proposes four core enhancements plus multi-option batching. Every prompt area was implemented, rigorously ablated, and either retained or replaced with a mathematically superior mechanism:

| Prompt Enhancement | Implementations Evaluated | Empirical Verdict |
| :--- | :--- | :--- |
| **1. Moment Matching** | Tian 3-moment (`v05`, `v05b`), Leisen-Reimer Peizer-Pratt Method 2 (`v06`, `v06b`) | **Kept LR + Richardson (`v06b`)**; Tian underperformed plain CRR at fixed $N$. |
| **2. Early Exercise Boundary Tracking** | 3-zone monotone boundary pruning (`v07`), Chen-Joshi OTM cone truncation (`v11`), Permanent Cone Exit (`v13`/`v14`/`v16`) | **Kept**; OTM truncation + Permanent Cone Exit cut inner-loop checks and nodes by 2x to 5x. |
| **3. Terminal Black-Scholes (BBS)** | CRR+BBS (`v04`), CRR+BBSR (`v04b`), Tian+BBS (`v05b`), LR+BBS (`v06_lr_bbs`) | **Helped CRR (`v04`/`v04b`), HURT LR (`v06_lr_bbs`)** by 2.2x to 3.8x due to Peizer-Pratt's $-1/(2N)$ variance deficit (Section 3.3). |
| **4. Compilation & Batching** | NumPy (`v02`), Cython/C (`v03`..`v14`), Shared Lattice (`v08`), OpenMP (`v09`), Rust AVX2 (`v10_rust_simd`, `v14r`), CUDA FP64 (`v15`, `v16`) | **Kept** Cython/Rust/CUDA per-option parallelism; rejected CRR shared lattices because LR beats CRR by >10x in node count. |

---

## 3. Sequential Algorithm Evolution: Math, CS, and What Failed

Rather than jumping directly to GPU kernels, we engineered and benchmarked each enhancement in isolation on the same 8,169-contract SPY base chain (`Intel Core Ultra 7 155H`, Linux/WSL2) before stacking winners. Below is the chronological progression, including **four enhancements that failed or underperformed** and the mathematical/systems reasons why theory diverged from reality.

### 3.1 Summary of Sequential Progression (SPY Base Chain, $q = 1.3\%$)

*Note on `v01` timing scope:* `v01_crr_pure_python` was timed directly on all 8,169 contracts up to `N = 101` (`3.68 s` at `N = 100`). At `N = 200..501`, `v01` was timed on a 100-contract stratified subset and scaled by `81.69x` (`86.30 s` at `N = 500`), while its full-chain accuracy was verified bit-identically via `v03`. Every other variant (`v02` through `v16`) was timed directly on the full 8,169-contract chain.

| Stage | Variant | Core Change | Hardware | Fixed `N=500/501` Time | Equal-RMS Time (`RMS <= $0.01`, $N^*$) | Cumulative Speedup (`RMS <= $0.01`) | Verdict |
| :---: | :--- | :--- | :--- | ---: | ---: | ---: | :--- |
| **0** | `v01_crr_pure_python` | Textbook CRR in pure Python | 1 CPU core | 86.30 s *(scaled)* | 86.30 s (`N=500`) | **1.0x** | Baseline |
| **1** | `v02_crr_numpy_batch` | 2D NumPy vectorization across all $M$ options | 1 CPU core | 1.49 s | 1.49 s (`N=500`) | **57.9x** | **Helped (58x)** |
| **2** | `v03_crr_compiled` | Cython/C (`-O3 -march=native`), 1D in-place buffer | 1 CPU core | 240.1 ms | 240.1 ms (`N=500`) | **359x** | **Helped (6.2x over v02)** |
| **3** | `v04_crr_bbs` | Broadie-Detemple Terminal Black-Scholes (BBS) | 1 CPU core | 260.2 ms | 50.6 ms (`N=200`) | **1,707x** | **Helped CRR (4.7x over v03)** |
| **4** | `v04b_crr_bbsr` | CRR + BBS + Richardson Extrapolation | 1 CPU core | 329.8 ms | 19.0 ms (`N=50`) | **4,535x** | **Helped CRR (2.7x over v04)** |
| **F1** | `v05_tian` / `v05b` | Tian 3rd-moment tree (with & without BBS) | 1 CPU core | 326.8 / 257.4 ms | 326.8 / 257.4 ms (`N=500`) | 264x / 335x | **FAILED (slower than CRR+BBS)** |
| **5** | `v06_lr` | Leisen-Reimer (Peizer-Pratt Method 2) | 1 CPU core | 293.1 ms | 25.2 ms (`N=151`) | **3,419x** | **Helped (9.5x over v03)** |
| **F2** | `v06_lr_bbs` | Leisen-Reimer + Terminal Black-Scholes | 1 CPU core | 245.8 ms | 245.8 ms (`N=501`) | 351x | **FAILED (3.1x WORSE RMS)** |
| **6** | `v06b_lr_richardson` | LR + Richardson ($N$ paired with canonical $N_{\text{half}}$) | 1 CPU core | 289.6 ms | 7.84 ms (`N=31`) | **11,009x** | **Helped (3.2x over v06)** |
| **7** | `v07_lr_rich_pruned` | Monotone 3-zone early-exercise boundary pruning | 1 CPU core | 227.7 ms | 6.90 ms (`N=31`) | **12,507x** | **Helped (1.14x..1.53x)** |
| **F3** | `v08_shared_lattice` | Shared $(T, \sigma)$ lattice (CRR / Tian+BBS, 8t) | 8 CPU threads | 35.0 / 29.7 ms | 35.0 / 29.7 ms (`N=500`) | 2,465x / 2,904x | **FAILED vs LR (15x slower)** |
| **8** | `v09_parallel_lr_rich` | OpenMP per-option parallel LR + Richardson + Pruning | 8 CPU threads | 36.7 ms | 2.02 ms (`N=31`) | **42,758x** | **Helped (3.4x..6.5x)** |
| **9** | `v10_lr_adaptive_n` | Adaptive odd-$N$ doubling + $L^2$ Lagrange + Tier-0 | 8 CPU threads | *adaptive* | 2.85 ms (`tol=1e-2`, `RMS=0.00146`) / 32.25 ms (`tol=1e-4`) | **30,281x** | **Helped (3.5x..6x at tight tol)** |
| **10** | `v11_lr_otm_truncated` | Chen-Joshi OTM pruning + Permanent Cone Exit | 8 / 14 CPU threads | *stacked* | *stacked into v14* | *stacked* | **Helped (1.2x..2.1x at high $N$)** |
| **11** | `v12_lr_hybrid_opt` | Hybrid-core 14t LPT + MXCSR FTZ/DAZ + FMA | 14 CPU threads | *stacked* | *stacked into v14* | *stacked* | **Helped (1.2x..1.4x)** |
| **12** | `v13_kstep_fusion` | $K=4$ multi-step temporal register fusion (`v14`) | 14 CPU threads | 11.87 ms | 1.53 ms (`tol=1e-2`) / 8.90 ms (`tol=1e-4`) | **56,568x** | **Helped (1.15x..1.35x; 2x+ vs v10 at 8t `1e-4`)** |
| **F4** | `v12_avx512` / `v14_opt` | Sub-step AVX2/AVX-512 intra-tree SIMD & prefetch | 14 CPU threads | *no net gain* | *no net gain* | *rejected* | **FAILED (loop-carried dep / L1)** |
| **13** | `v14r_rust_stacked_lr` | Rust LLVM + 4-wide cross-option AVX2+FMA | 14 CPU threads | 12.23 ms *(0.97x)* | 1.23 ms (`tol=1e-2`) / 7.49 ms (`tol=1e-4`) | **70,093x** | **Helped adaptive (1.10x..1.49x)** |
| **14** | `v16_cuda_stacked_gpu` | Multi-tier FP64 CUDA (Tier 0 / 0.5 / 1 / 2 / 3) | 1x H100 GPU | 3.12 ms | **0.238 ms** (`N=51`) / 5.71 ms (`tol=1e-4`) | **362,605x** | **Winner on GPU (204M/s on 8x)** |

---

### 3.2 Mathematical and CS Deep Dive: Every Enhancement That Worked

#### Stage 0: Pure-Python CRR (`v01_crr_pure_python`) and Homework Baselines
* **Math:** CRR sets $u = e^{\sigma\sqrt{\Delta t}}$, $d = 1/u$, $p = \frac{e^{(r-q)\Delta t} - d}{u - d}$. It matches the first two moments of log-returns to $O(\Delta t)$, but leaves the strike $K$ misaligned with terminal lattice nodes, creating an $O(1/N)$ sawtooth error whose amplitude depends on the fractional position of $\ln(K/S_0)$ between adjacent grid levels.
* **CS Bottleneck:** CPython's bytecode interpreter dynamically dispatches every floating-point operation, boxes scalars as 28-byte heap `PyFloatObject` structs, and executes pointer-chasing list loops. In the Step 1 head-to-head at `N=100`, `v01` took `3.089 s` on the full chain (`0.435 ms/opt` on the 100-contract subset), actually beating the uncompiled per-option 1D NumPy homework script `crr_binomial.py` (`3.742 s`, `1.21x` slower on the full chain and `0.84x` speed / `1.19x` slower on the 100-contract subset) because NumPy's per-step C-API dispatch overhead exceeds CPython loop overhead on tiny arrays of length $\le 100$ (in the later Step 9 Pareto sweep under full-grid thermal load, `v01` at `N=100` measured `3.68 s`). The second homework baseline (`enhanced_binomial_tree.py`), which computes 3-node Greeks and control variates by tracking European and American lattices simultaneously and returning a `pandas.Series` per contract, is `1.6x to 1.9x` slower still.

#### Stage 1: 2D NumPy Cross-Option Vectorization (`v02_crr_numpy_batch` -> **57.9x**)
* **CS Mechanism:** Instead of looping over $M = 8{,}169$ contracts in Python, we pack all contracts into contiguous `(M, N+1)` arrays and run one Python loop of length $N$ issuing BLAS/NumPy C ufuncs over all $M$ options at once. This amortizes CPython interpreter overhead by $M\times$.
* **Why It Plateaus at 58x:** Every NumPy binary operation (`p * v[:, 1:] + (1 - p) * v[:, :-1]`, `np.maximum(...)`) allocates a fresh temporary `(M, n+1)` array. At `M = 8,169` and `N = 500`, each temporary is `32.7 MB`, spilling past the CPU's L2 (`2 MB`) and L3 (`24 MB`) caches into main DRAM (~60 GB/s). The backward step `w_u * v[j+1] + w_d * v[j]` performs **3 FLOPs** (2 multiplies + 1 add) while streaming at least 16 bytes/node with register carry (or 24 bytes without), giving an arithmetic intensity of **`0.1875 FLOP/byte`** (`0.125 FLOP/byte` uncarried), orders of magnitude below modern CPU ridge points (~10 to 20 FLOP/byte). NumPy is strictly DRAM-bandwidth bound.

#### Stage 2: Compiled Cython/C with 1D In-Place Backward Sweep (`v03_crr_compiled` -> **359x**)
* **CS Mechanism:** Compiling to native C (`-O3 -march=native`) removes Python overhead and lets us invert the loop order: **option outer loop, time step inner loop**, using a single 1D stack/L1 buffer `v[0..N]` updated in-place from left to right:
  ```c
  for (int j = 0; j <= n; j++) {
      v[j] = fmax(w_u * v[j + 1] + w_d * v[j], intrinsic_j);
  }
  ```
* **Why It Gives 6.2x Over NumPy:** For $N = 500$, `v[0..N]` occupies only **`4.0 KB`**, fitting completely inside the core's `48 KB` L1 data cache (~200+ GB/s per core, 4-cycle latency) instead of streaming `32 MB` slabs through DRAM.

#### Stage 3 & Stage 4: Terminal Black-Scholes (`v04_crr_bbs` -> **1,707x**) and Richardson Extrapolation (`v04b_crr_bbsr` -> **4,535x**)
* **Math (Broadie-Detemple BBS):** The CRR sawtooth error originates from the non-differentiable terminal payoff kink $\max(\xi(S - K), 0)$ at step $N$. Initializing layer $n = N - 1$ directly with the smooth analytical Black-Scholes formula over one remaining step $\Delta t$ eliminates the kink, replacing erratic oscillation with a smooth, monotone $O(1/N)$ error expansion:
  $$V_{\text{BBS}}(N) = V_{\text{exact}} + \frac{c_1}{N} + \frac{c_2}{N^2} + \cdots$$
* **Math (Richardson Extrapolation, BBSR):** Once the error is smooth, evaluating the tree at $N$ and $N/2$ and taking the linear combination
  $$V_{\text{BBSR}}(N) = 2 V_{\text{BBS}}(N) - V_{\text{BBS}}(N/2) = V_{\text{exact}} - \frac{c_2}{N^2} + \cdots$$
  cancels the leading $c_1 / N$ error term for European components and strongly suppresses it for American options (empirical convergence order jumps from $\alpha \approx 0.94$ to $\alpha = 1.264$ base / $1.281$ high-div). This drops required steps for `RMS <= $0.01` from $N = 500$ to $N = 50$, cutting total lattice nodes by ~60x (paying a `1.25x` work factor for the $N/2$ tree).

#### Stage 5 & Stage 6: Leisen-Reimer (`v06_lr` -> **3,419x**) + Canonical Odd-$N$ Richardson (`v06b_lr_richardson` -> **11,009x**)
* **Math (Peizer-Pratt Method 2 Inversion):** Instead of choosing $(u, d)$ symmetrically around $S_0$, Leisen and Reimer (1996) use an **odd** number of steps $N$ and invert the normal CDF via Peizer-Pratt Method 2 to define $p' = h^{-1}(d_1)$ and $p = h^{-1}(d_2)$, where:
  $$h^{-1}(z) = \frac{1}{2} + \operatorname{sgn}(z)\sqrt{\frac{1}{4} - \frac{1}{4}\exp\left(-\left(\frac{z}{N + \frac{1}{3} + \frac{0.1}{N + 1}}\right)^2 \left(N + \frac{1}{6}\right)\right)}$$
  Setting $u = e^{(r-q)\Delta t} \frac{p'}{p}$ and $d = e^{(r-q)\Delta t} \frac{1 - p'}{1 - p}$ automatically **centers the terminal binomial distribution directly on the strike $K$** (so the strike always falls cleanly between nodes $j = (N-1)/2$ and $j = (N+1)/2$, completely killing parity oscillation without requiring a single Black-Scholes evaluation at step $N-1$).
* **Empirical American Convergence Order & Richardson Pairing:** For European options, Leisen-Reimer achieves $O(1/N^2)$ convergence directly. For **American** options, however, discrete early-exercise checks along the smooth free boundary $S^*(t)$ reintroduce an $O(1/N)$ discretization error, limiting plain LR (`v06_lr`) to empirical order $\alpha = 1.011$ (base) and $1.001$ (high-div), albeit with a `3x` smaller leading constant than CRR. Pairing odd $N$ with canonical odd half-step $N_{\text{half}} = \lfloor(N-2)/2\rfloor \mid 1$ and computing the exact weighted Richardson combination:
  $$V_{\text{LR+R}}(N) = \frac{N \cdot V_{\text{LR}}(N) - N_{\text{half}} \cdot V_{\text{LR}}(N_{\text{half}})}{N - N_{\text{half}}}$$
  cancels the leading $1/N$ free-boundary term. On our SPY chains, empirical convergence rises to **$\alpha = 1.189$ (base)** and **$\alpha = 1.251$ (high-div)** for `v06b` (and `1.124` / `1.261` across the wider `N` grid in `v09b`). Reaching `RMS <= $0.01` now requires only **`N = 31`** (`N_half = 15`), evaluating `528 + 136 = 664` total nodes versus `125,751` nodes for CRR `N = 500` (**`189x` fewer lattice nodes**).
* **Deep-OTM/ITM Numerical Stabilization:** When $|z| = |d_1|$ or $|d_2|$ is extreme (e.g., deep-OTM/ITM options or tiny $T$), the Peizer-Pratt exponent underflows so $p \to 0$ or $p \to 1$, causing $p'/p$ to saturate (`0/0` or `Inf`). Our stabilized LR detects Peizer-Pratt saturation and falls back cleanly to a Tian 3-moment lattice (or log-space induction for extreme $\sigma\sqrt{T}$), guaranteeing zero NaNs across all 53.4M real-market contracts.

#### Stage 7: Monotone 3-Zone Early-Exercise Boundary Pruning (`v07_lr_rich_pruned` -> **12,507x**)
* **Math:** For an American put, the exercise region at any time step $n$ is a contiguous lower prefix $j \in [0, j^*(n)]$ where $S_{n, j} \le S^*(t_n)$; for an American call, it is a contiguous upper suffix $j \in [j^*(n), n]$. Because the continuation value is convex and strictly below intrinsic inside the exercise region (and above it outside), we track the boundary index $j^*(n)$ across time steps.
* **CS Benefit:** At step $n$, nodes strictly in the continuation zone skip `S = S * u_over_d`, intrinsic subtraction, and `fmax`, reducing per-node work to a pure linear stencil `w_u * v[j+1] + w_d * v[j]` that compilers auto-vectorize cleanly. Across $N = 31..1001$, pruning delivers **`1.14x to 1.53x`** speedup with zero approximation error (`0.0` diff vs. unpruned).

#### Stage 8: Per-Option OpenMP Multi-Core Parallelism (`v09_parallel_lr_rich` -> **42,758x**)
* **CS Mechanism:** Because each contract's Leisen-Reimer tree is self-contained and fits inside private L1 cache (`< 16 KB` even at `N = 1001`), parallelizing *across* contracts with OpenMP (`#pragma omp parallel for schedule(guided)` / `dynamic`) requires zero inter-thread synchronization or shared-memory atomics. On 8 threads, throughput jumps from `1.04M` to **`4.05M options/sec`** at `N = 31` (`2.02 ms`).

#### Stage 9: Adaptive Odd-$N$ Doubling, $L^2$ Lagrange Stopping, and Tier-0 Analytic Short-Circuits (`v10_lr_adaptive_n` -> **30,281x** standalone 8t)
* **Why Fixed-$N$ Wastes >80% of Compute:** On a real option chain, deep-OTM and deep-ITM contracts converge to $10^{-4}$ at `N = 7..15`, while a handful of near-ATM, long-dated puts need `N = 511..2047`. Running every contract at `N = 2001` wastes $O(N^2)$ work on easy contracts.
* **Zero-Waste Odd-$N$ Doubling Ladder:** We step each contract up the odd-step ladder $N_k \in \{7, 15, 31, 63, 127, 255, 511, 1023, 2047\}$, where $N_{k-1} = (N_k - 1)/2$. Every rung reuses the previous rung's price $V(N_{k-1})$ as the exact Richardson half-step, wasting zero work! Stopping monitors both the Richardson increment $|\Delta R_k| = |R_k - R_{k-1}|$ and raw tree increment $\kappa_{dv} |V(N_k) - V(N_{k-1})|$ (with an unclamped root-continuation guard so immediate-exercise knots never falsely stop early).
* **Generalized Lagrange-Optimal $L^2$ Stopping (`tol_mode = "l2"`):** Suppose contract $i$ has discretization error $e_i \approx c_i N_i^{-\alpha}$ for any convergence order $\alpha > 0$ (whether $\alpha = 2$ for European LR or $\alpha \approx 1.2$ for American LR+Richardson) and tree cost $W_i \propto N_i^2$. Minimizing total work $\sum_i N_i^2$ subject to a fixed portfolio MSE budget $\frac{1}{M} \sum_i e_i^2 \le \varepsilon_{\text{RMS}}^2$ gives the Lagrangian:
  $$\mathcal{L}(N_1, \dots, N_M, \lambda) = \sum_{i=1}^M N_i^2 + \lambda \sum_{i=1}^M c_i^2 N_i^{-2\alpha}$$
  Setting $\frac{\partial \mathcal{L}}{\partial N_i} = 0$ yields:
  $$2 N_i - 2\alpha \lambda c_i^2 N_i^{-2\alpha - 1} = 0 \implies \frac{c_i^2 N_i^{-2\alpha}}{N_i^2} = \frac{1}{\alpha \lambda} \implies e_i^* \propto N_i$$
  **Remarkably, the optimal per-contract stopping threshold scales linearly with $N_i$ regardless of $\alpha$!** Easy contracts (small $N_i$) stop at tighter error thresholds, while expensive contracts (large $N_i$) stop earlier with threshold $\tau(N_k) = \mu \cdot (N_k / N_{\text{ref}})$, achieving the same portfolio RMS with **`3.5x to 6x` less total compute** than uniform stopping (`tol_mode = "uniform"`, which enforces $e_i \le \varepsilon$ on every individual contract).
* **Tier-0 $O(1)$ Analytic Short-Circuits:** Before building any tree, exact financial theorems resolve 45% to 55% of real-market contracts in nanoseconds (detailed in Section 4, Layer 2).

#### Stage 10, 11, & 12: Chen-Joshi OTM Pruning (`v11`), Hybrid-Core LPT + FTZ/DAZ + FMA (`v12`), and $K=4$ Register Fusion (`v13` / `v14`)
* **Chen-Joshi OTM Pruning + Permanent Cone Exit (`v11`):** Terminal nodes whose discounted probability-weighted contribution to the root is strictly bounded below $\epsilon_{\text{OTM}}$ are pruned from the start. Even more importantly, once a backward sweep crosses above the time step where *no* remaining node can ever trigger early exercise (the **Permanent Cone Exit**), the exercise region is provably empty for all remaining steps $n \to 0$, unlocking unguarded linear stencil fusion.
* **Hybrid-Core LPT Scheduling + FTZ/DAZ + FMA (`v12`):** On hybrid CPUs like the Intel Core Ultra 7 155H (6 P-cores / 12 threads + 8 E-cores + 2 LP-E cores), static OpenMP scheduling stalls on E-core stragglers. Sorting/bucketing heavy contracts first (**Longest Processing Time, LPT**), tuning thread count to `14` (avoiding LP-E cores), enabling hardware `FTZ/DAZ` (flush-to-zero / denormals-are-zero to avoid 100-cycle subnormal microcode traps in deep-OTM backward passes), and enabling IEEE-compliant FMA (`-ffp-contract=fast`, strictly without `-ffast-math`) yields **`1.2x to 1.4x`** net speedup.
* **$K=4$ Multi-Step Temporal Register Fusion (`v13` -> `v14`):** Inside the pure-continuation zone (and after Permanent Cone Exit), 4 backward steps are fused into a single 5-point Pascal stencil:
  $$V_{n-4, j} = c_4 V_{n, j+4} + c_3 V_{n, j+3} + c_2 V_{n, j+2} + c_1 V_{n, j+1} + c_0 V_{n, j}$$
  where $c_k = \binom{4}{k} w_u^k w_d^{4-k}$. This cuts L1 memory reads/writes by **4x** and raises arithmetic intensity from `0.1875` to **`~0.56 FLOP/byte`**, delivering **`1.15x to 1.35x`** additional speedup at medium-to-high $N$.

#### Stage 13: Rust LLVM + 4-Wide Cross-Option AVX2+FMA (`v10_rust_simd_lr` -> `v14r_rust_stacked_lr`)
* **Prototype Lineage (`v10_rust_simd_lr.rs`):** We first prototyped a fixed-$N$ Rust engine that packs **4 independent options** into each 256-bit `ymm` AVX2 FP64 register, executing `w_u * v[j+1] + w_d * v[j]` in lockstep across 4 contracts with zero cross-lane shuffles. Against Cython `v09b` at 8 threads, `v10_rust_simd` delivered **`1.58x to 3.06x`** speedups (`1.24 ms` vs `1.97 ms` at `N=51`, `17.7 ms` vs `41.1 ms` at `N=501`).
* **Full Stacked Engine (`v14r_rust_stacked_lr.rs`):** Combining 4-wide cross-option AVX2+FMA with all `v14` enhancements (Tier-0 short-circuits, adaptive doubling, OTM truncation, boundary pruning, $K=4$ fusion, custom zero-overhead `std::thread` work-stealing pool) produced our fastest adaptive CPU engine: **`1.23 ms`** (`tol=1e-2`), **`2.29 ms`** (`tol=1e-3`), and **`7.49 ms`** (`tol=1e-4`) on 14 threads (`1.15x to 1.24x` faster than Cython `v14` on base adaptive, `1.10x to 1.18x` on high-div adaptive, and `1.10x to 1.49x` on 1-thread adaptive).
* **Where `v14r` Loses to Cython `v14` (Honest Limitation):** On **deep Fixed-$N$** runs (`N = 501` and `N = 1001`), `v14r` is actually **`3% to 22% slower`** than GCC Cython `v14` (`0.97x` at 14t base, `0.88x to 0.90x` at 14t high-div, `0.78x to 0.80x` at 8t high-div). Why? Packing 4 options at `N = 1001` quadruples the working buffer from `8 KB` to `32 KB` (plus boundary/spot arrays), pushing each core near the `48 KB` L1d eviction cliff while LLVM's register allocator handles the fused 4-wide `K=4` stencil slightly less tightly than GCC's scalar-tiled loop.

#### Stage 14: Multi-Tier FP64 CUDA (`v15_cuda_lr_gpu` -> `v16_cuda_stacked_lr_gpu`)
* **First-Gen Prototype (`v15_cuda_lr_gpu.cu`):** Built a 3-tier warp/block register-tiled FP64 CUDA engine for NVIDIA H100 (`sm_90`), proving zero register spills via warp shuffle halos (`__shfl_down_sync`). However, `v15` lacked `v14r`'s cross-option small-$N$ SIMT tier (wasting 24 of 32 warp lanes at `N=7` and 16 of 32 at `N=15`) and lacked exact `v14r` adaptive/short-circuit parity.
* **Winning Stacked Engine (`v16_cuda_stacked_lr_gpu.cu`):** Replaced `v15` by porting every `v14r` algorithmic layer onto GPU and introducing **Tier 0.5** (32-wide cross-option SIMT fusing rungs `N = 7 -> 15 -> 31` in one kernel launch with 100% lane utilization). Detailed in Sections 4 and 5.

---

### 3.3 Enhancements That Failed (and Why Theory Diverged from Practice)

Reporting what *did not* work is as important as reporting what did. Four textbook ideas failed empirical validation:

| Failed Idea | Theoretical Promise | Actual Measured Outcome | Mathematical / CS Root Cause |
| :--- | :--- | :--- | :--- |
| **F1: Tian 3-Moment Tree (`v05`, `v05b`)** | Matches 3rd moment (skewness) of log-returns in addition to mean and variance; expected to beat CRR. | **Worse than CRR+BBS** at every $N$: at `N=500`, `v05` gets `RMS = $0.00753` (`326.8 ms`) vs. `v04` CRR+BBS `RMS = $0.00343` (`260.2 ms`). | Matching the 3rd moment does **not** align terminal lattice nodes with the strike kink $K$. The dominant $O(1/N)$ error comes from strike misalignment, which Tian leaves unresolved while adding asymmetric $(u, d)$ math overhead. |
| **F2: Leisen-Reimer + Terminal Black-Scholes (`v06_lr_bbs`)** | Combining the best smooth tree (LR) with the best terminal smoother (BBS) should multiply their accuracy gains. | **Degraded RMS error by `2.2x to 3.8x`** across all $N$ (`RMS = $0.00753` vs. plain LR `$0.00243` at `N=501`). | **Variance-deficit cancellation mismatch.** Peizer-Pratt Method 2 deliberately sets per-step log-variance to $\approx (1 - \frac{1}{2N})\sigma^2 \Delta t$ so that the slight variance deficit cancels the $O(1/N)$ discrete hockey-stick error at step $N$. Replacing step $N$ with exact continuous Black-Scholes at step $N-1$ removes the hockey-stick error while leaving the $-\frac{1}{2N}$ variance deficit *uncancelled*, injecting a systematic negative price bias! |
| **F3: Shared-Lattice Batching (`v08_shared_lattice`)** | Options sharing $(T, \sigma)$ can share one forward price grid $S_{n,j}$, amortizing `exp()` and spot construction across strikes. | **15x slower than parallel LR+Richardson** at equal accuracy (`29.7 ms` Tian+BBS `N=500` vs. `2.02 ms` `v09b` `N=31` on 8 threads). | Shared lattices require a strike-independent tree (CRR or Tian), forfeiting Leisen-Reimer's strike centering. Saving ~10% on spot-grid setup while forcing `16x` more time steps (`189x` more total lattice nodes, `125,751` vs. `664`) is a massive net loss. |
| **F4: Intra-Tree Horizontal AVX2/AVX-512 & Software Prefetch (`v12` ablations)** | Vectorizing the inner `j = 0..n` loop of a *single* option across 4 or 8 SIMD lanes should speed up each tree by 4x to 8x. | **No net speedup on small/medium $N$; slight regression on `N <= 51`.** | At `N = 7..63`, inner loops are short (7 to 32 nodes), masked tail cleanups dominate, and `v[j]` vs. `v[j+1]` forces unaligned loads plus AVX-512 downclocking on Intel mobile/hybrid silicon. **Cross-option** SIMD (`v14r` 4-wide CPU / `v16` 32-wide GPU) keeps 100% of lanes busy with zero tail masking and zero horizontal shuffles. |

---

## 4. The Winning Stacked Architecture (`v14r` CPU and `v16` GPU)

Both `v14r_rust_stacked_lr` (CPU) and `v16_cuda_stacked_lr_gpu` (GPU) execute the exact same 4-layer mathematical pipeline, verified to agree within FP64 FMA rounding (`max |diff| <= 1.5e-7` on adaptive runs and `<= 5e-10` on fixed-$N$ runs):

### Layer 1: Validation and Degenerate Guards ($O(1)$)
Non-finite inputs propagate IEEE-754 `NaN` strictly (never silently clamped to zero). Zero-maturity ($T \le 0$) or zero-volatility ($\sigma \le 0$) contracts return exact deterministic discounted/intrinsic values in $O(1)$.

### Layer 2: Exact 3-Stage $O(1)$ Analytic Short-Circuits (Tier 0)
Before touching a binomial lattice, every contract passes three mathematically proven filters:
1. **European / Merton No-Early-Exercise Theorem:** Any European option, or any American call with $q \le 0$ (and $r \ge 0$), is never optimally exercised early and resolves directly to exact Black-Scholes-Merton.
2. **Perpetual American Immediate-Exercise Certificate:** For an American put, if $S \le K \cdot \frac{\gamma_-}{\gamma_- - 1}$ (where $\gamma_-$ is the negative root of the perpetual American ODE $\frac{1}{2}\sigma^2 \gamma(\gamma - 1) + (r - q)\gamma - r = 0$), then the perpetual put is already in the immediate-exercise region; since a finite-maturity put is worth *at most* the perpetual put, immediate exercise $K - S$ is provably optimal. The symmetric upper root $\gamma_+ > 1$ certifies immediate exercise $S - K$ for high-dividend American calls when $q > 0$.
3. **Hoisted Kim-Jacka + Merton-Sandwich EEP Upper Bound:** The Early Exercise Premium (EEP) satisfies $V_{\text{AM}} - V_{\text{EU}} \le B_{\text{EEP}}$, where we take the minimum of the Merton-sandwich bound (discounted dividend/interest carry) and the sharp **Kim-Jacka integral upper bound**:
   * **American Calls ($r \ge q > 0$):** With effective strike $K_{\text{eff}} = \frac{r}{q} K$,
     $$B_{\text{Kim}}^{\text{call}} = (q T) \cdot V_{\text{BS,call}}\bigl(S,\; K_{\text{eff}},\; r,\; q=0,\; \sigma,\; T\bigr)$$
   * **American Puts ($q \ge r > 0$):** With effective strike $K_{\text{eff}} = \frac{r}{q} K$,
     $$B_{\text{Kim}}^{\text{put}} = (q T) \cdot V_{\text{BS,put}}\bigl(S,\; K_{\text{eff}},\; r=0,\; q,\; \sigma,\; T\bigr)$$
   Whenever $B_{\text{EEP}} \le \tau_{\text{contract}}$ (the contract's adaptive tolerance), returning $\max(V_{\text{EU}}, \text{Intrinsic})$ (`clamp_lower(v_eu, intr)`) is provably within tolerance of $V_{\text{AM}}$ (since $0 \le V_{\text{AM}} - V_{\text{EU}} \le B_{\text{EEP}}$) without constructing a lattice! On real 18-year SPY/QQQ/IWM chains, **47% to 53% of all quotes** resolve in Layer 2 in nanoseconds.

### Layer 3: Multi-Rung Adaptive Odd-$N$ LR + Richardson with OTM Pruning & Permanent Cone Exit
Contracts surviving Layer 2 climb the zero-waste doubling ladder $N_k \in \{7, 15, 31, 63, \dots, 2047\}$ using Peizer-Pratt Method 2 (with rung-0 Tian latch on Peizer-Pratt saturation), Chen-Joshi OTM truncation, 3-zone boundary tracking, Permanent Cone Exit, and $K=4$ multi-step stencil fusion.

### Layer 4: Hardware-Specific Parallelism & Memory Hierarchy
* **On CPU (`v14r`):** LPT-sorted dynamic work-stealing across 14 threads, 4-wide cross-option AVX2+FMA kernels, `FTZ/DAZ` enabled per worker thread (and cleanly restored on exit).
* **On GPU (`v16`):** Coalesced Structure-of-Arrays (SoA) queue compaction separating Calls, Puts, European, and Log-Space contracts into homogeneous queues, dispatched across five specialized CUDA tiers (Tier-0 pre-pass plus four compute tiers, Section 5).

---

## 5. GPU Hardware Engineering and Serverless Cloud Deployment

### 5.1 Five-Tier FP64 CUDA Kernel Architecture (`v16_cuda_stacked_lr_gpu.cu`)

Option chains have highly non-uniform workloads: half resolve in $O(1)$, most remaining contracts stop at $N \le 31$, some need $N \in [63, 511]$, and a tiny tail needs $N \in [1023, 2047]$. A single GPU kernel shape cannot keep all 132 Streaming Multiprocessors (SMs) on an H100 saturated across a 300x dynamic range of $N$. `v16` solves this with five specialized, **strict IEEE-754 FP64** (`--fmad=true --ftz=false --prec-div=true --prec-sqrt=true`, zero `--use_fast_math`) execution tiers (a Tier-0 classification pre-pass plus four compute tiers):

| Tier | Workload Range | Parallel Mapping | Synchronization & Memory | Key Optimization |
| :--- | :--- | :--- | :--- | :--- |
| **Tier 0** | All $M$ contracts | 1 thread = 1 contract | Global SoA read; atomic queue compaction | 3-stage $O(1)$ short-circuits; splits Calls/Puts/Log-space to eliminate warp divergence |
| **Tier 0.5** | $N \le 31$ (rungs `7 -> 15 -> 31`) | **1 thread = 1 contract** (32 contracts/warp) | **0 shared mem, 0 barriers**, local rung array | Fuses 3 adaptive rungs into **one kernel launch**; 100% warp lane utilization; in-kernel compaction of survivors to Tier 1 |
| **Tier 1** | $31 < N \le 511$ | **1 warp (32 lanes) = 1 contract** | **0 shared mem, 0 `__syncthreads()`** | Register-tiled (`VT` $\in \{2,4,8,16\}$ doubles/lane); warp-shuffle halo (`__shfl_down_sync`); `__ballot_sync` Permanent Cone Exit into 4-step fusion |
| **Tier 2** | $511 < N \le 4095$ | **1 block (4 to 8 warps) = 1 contract** | 368 to 624 B SMEM inter-warp halo, 1 barrier | Fused `__syncthreads_or` early-exercise detection; drops to 1 barrier per 4 steps after Permanent Cone Exit |
| **Tier 3** | $N > 4095$ & extreme log-space | 1 block = 1 contract | Dynamic SMEM (H100 supports up to 228 KiB/SM) | Overflow-proof log-space induction for extreme volatility/maturity tail contracts |

**Verified Register Allocation (`sm_90`):** Compiling `v16_cuda_stacked_lr_gpu.cu` with `nvcc -Xptxas -v` on H100 confirms **`0 bytes spill stores, 0 bytes spill loads`** across every single kernel in all tiers (Tier 1 uses `84-127` registers and `0 barriers`; Tier 2 uses `80-115` registers and `368-624 B` shared memory; Tier 0.5 uses `92-122` registers and `0 barriers`). The full verbatim compiler output is saved in `results/v16-ptxas-sm90-build.log` (captured via `scripts/build/compile_v16_cuda_stacked.py --ptxas-verbose`).

### 5.2 Multi-GPU Sharding and Serverless Modal Stack

* **Multi-GPU Engine:** `v16` pre-allocates persistent per-GPU pinned host staging buffers and reusable device workspaces, sharding large batches evenly across 1 to 8 GPUs via `std::thread` with zero inter-GPU communication. Because every contract's pricing math is strictly deterministic and isolated, **1-GPU and 8-GPU outputs are bit-identical (`0.0` max absolute difference)** across all 53.4M quotes.
* **Serverless Cloud Deployment (Modal):** All GPU builds and benchmarks run ephemerally on [Modal](https://modal.com) using `nvidia/cuda:12.6.2-devel-ubuntu22.04` containers with pinned `numpy==1.26.4`, `pandas==2.3.2`, and `pyarrow==22.0.0`.
* **Verification Gate Scope:** `scripts/cloud/modal_v16_benchmark.py` runs `tests/test_v16_cuda_stacked_gpu.py` before timing (enforcing finiteness, no-arbitrage, edge-case NaN propagation, and frozen Step 2 PDE oracle RMS checks on the CUDA-only container, plus direct CPU-vs-GPU `v14r` parity whenever prebuilt CPU `.so` binaries are present). The 18-year scaling runners (`scripts/cloud/modal_v16_18yr_spy_8x_h100.py` and `scripts/cloud/modal_v16_all_3etfs_8x_h100.py`) verify `0` NaNs and exact `0.0` bit-equality between 1 GPU and 8 GPUs.

---

## 6. Benchmark Results: Single-Chain Accuracy, Tail Errors, and Hardware Comparison

### 6.1 Pareto Frontier and Speedup Attribution Visualizations

![Base SPY Pareto Frontier (RMS Error vs Wall-Clock Time)](assets/pareto_rms_base.png)

![Cumulative Speedup Waterfall at Equal Accuracy (RMS <= $0.01)](assets/speedup_waterfall.png)

![Max Absolute Error Frontier Across Base and High-Dividend SPY Chains](assets/pareto_max_err_panel.png)

### 6.2 Equal-Accuracy Progression with Tail-Error Audit (8,169 Contracts)

Reporting portfolio RMS alone can hide isolated single-contract outliers. Tables 6.2A and 6.2B report **RMS, 99th-percentile (`P99 |Err|`), and worst-case (`Max |Err|`)** errors against the Step 2 PDE oracle alongside the timing basis for every stage.

#### Table 6.2A: Equal-Accuracy Progression at Portfolio `RMS <= $0.01` (SPY Base Chain, $q = 1.3\%$)

| Variant | $N^*$ or Mode | Hardware | Timing Basis | Wall Time | Throughput (opts/s) | Portfolio RMS | `P99 \|Err\|` | `Max \|Err\|` | Speedup vs `v01` |
| :--- | :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `v01_crr_pure_python` | Fixed `N=500` | 1 CPU core | `stratified_100_scaled`* | 86.30 s | 95 | `$0.00696` | `$0.02537` | `$0.04679` | **1.0x** |
| `v02_crr_numpy_batch` | Fixed `N=500` | 1 CPU core | `full_chain` | 1.49 s | 5,476 | `$0.00696` | `$0.02537` | `$0.04679` | **57.9x** |
| `v03_crr_compiled` | Fixed `N=500` | 1 CPU core | `full_chain` | 240.1 ms | 34,017 | `$0.00696` | `$0.02537` | `$0.04679` | **359x** |
| `v04_crr_bbs` | Fixed `N=200` | 1 CPU core | `full_chain` | 50.6 ms | 161,556 | `$0.00824` | `$0.02598` | `$0.04062` | **1,707x** |
| `v04b_crr_bbsr` | Fixed `N=50` | 1 CPU core | `full_chain` | 19.0 ms | 429,309 | `$0.00690` | `$0.03102` | `$0.09143` | **4,535x** |
| `v06_lr` | Fixed `N=151` | 1 CPU core | `full_chain` | 25.2 ms | 323,617 | `$0.00818` | `$0.03125` | `$0.29607` | **3,419x** |
| `v06b_lr_richardson` | Fixed `N=31` | 1 CPU core | `full_chain` | 7.84 ms | 1,042,024 | `$0.00984` | `$0.04730` | `$0.15808` | **11,009x** |
| `v09_parallel_lr_rich` | Fixed `N=31` | 8 CPU threads | `full_chain` | 2.02 ms | 4,047,269 | `$0.00984` | `$0.04730` | `$0.15808` | **42,758x** |
| `v14r_rust_stacked_lr` | Adaptive `tol=1e-2` | 14 CPU threads | `full_chain` | 1.23 ms | 6,635,000 | `$0.00146` | `$0.00713` | `$0.01979` | **70,093x** |
| `v16_cuda_stacked_gpu` | Fixed `N=51` | 1x H100 GPU | `full_chain` | **0.238 ms** | **34,386,500** | `$0.00778` | `$0.02081` | `$0.22472` | **362,605x** |
| `v16_cuda_stacked_gpu` | Fixed `N=201` | 1x H100 GPU | `full_chain` | **0.795 ms** | **10,278,900** | `$0.00092` | `$0.00267` | `$0.02496` | **108,592x** |
| `v16_cuda_stacked_gpu` | Adaptive `tol=1e-2` | 1x H100 GPU | `full_chain` | **1.157 ms** | **7,062,200** | `$0.00146` | `$0.00713` | `$0.01979` | **74,590x** |

*\*`v01_crr_pure_python` at `N=500` was timed on a 100-contract stratified subset scaled by `81.69x`; full-chain accuracy was verified bit-identically via `v03`. Full-chain `v01` at `N=100` took `3.68 s` (`RMS = $0.03411`, `P99 = $0.12434`, `Max |Err| = $0.18954`).*

> **Important Tail-Error Nuance:** Comparing headline portfolio RMS alone can be misleading. Although `v16` Fixed `N=51` (`0.238 ms`, `362,605x` faster) matches `v01 N=500`'s portfolio RMS (`$0.00778` vs. `$0.00696`) and improves `P99 |Err|` (`$0.0208` vs. `$0.0254`), its worst-case single-contract error (`Max |Err| = $0.2247`) is **4.8x worse** than `v01 N=500` (`$0.0468`) due to low-step Richardson outliers near steep early-exercise boundaries. Achieving *strictly better* accuracy across all three metrics (RMS, P99, *and* Max) takes **`0.795 ms`** on 1x H100 at Fixed `N=201` (`108,592x` speedup) or **`1.157 ms`** via Adaptive `tol=1e-2` (`74,590x` speedup, `Max |Err| = $0.0198`).

#### Table 6.2B: High-Precision Adaptive Tier (`RMS <= $0.0001`, 8,169 Contracts)

| Dataset | Engine & Mode | Hardware | Wall Time | Mean $N$ | Portfolio RMS | Put RMS | `P99 \|Err\|` | `Max \|Err\|` | `hit_nmax` ($N=2047$) |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Base ($q=1.3\%$)** | `v14_lr_stacked_all` (`tol=1e-4`, `l2`) | 14 CPU threads | 8.90 ms | 254.3 | `$0.000100` | `$0.000137` | `$0.00035` | `$0.00333` | 15 (0.18%) |
| **Base ($q=1.3\%$)** | `v14r_rust_stacked_lr` (`tol=1e-4`, `l2`) | 14 CPU threads | 7.49 ms | 254.3 | `$0.000100` | `$0.000137` | `$0.00035` | `$0.00333` | 15 (0.18%) |
| **Base ($q=1.3\%$)** | `v16_cuda_stacked_gpu` (`tol=1e-4`, `l2`) | 1x H100 GPU | **5.71 ms** | 254.3 | `$0.000100` | `$0.000137` | `$0.00035` | `$0.00333` | 15 (0.18%) |
| **High-Div ($q=5.0\%$)** | `v14_lr_stacked_all` (`tol=1e-4`, `l2`) | 14 CPU threads | 9.14 ms | 271.3 | `$0.000064` | `$0.000047` | `$0.00026` | `$0.00113` | 7 (0.09%) |
| **High-Div ($q=5.0\%$)** | `v14r_rust_stacked_lr` (`tol=1e-4`, `l2`) | 14 CPU threads | 7.77 ms | 271.3 | `$0.000064` | `$0.000047` | `$0.00026` | `$0.00113` | 7 (0.09%) |
| **High-Div ($q=5.0\%$)** | `v16_cuda_stacked_gpu` (`tol=1e-4`, `l2`) | 1x H100 GPU | **7.42 ms** | 271.3 | `$0.000064` | `$0.000047` | `$0.00026` | `$0.00113` | 7 (0.09%) |

*Note on RMS dilution:* On the Base chain at `tol=1e-4`, 3,730 contracts resolve via Tier-0 exact short-circuits (nearly all calls) with near-zero error, so active Put RMS (`$0.000137`, Call RMS `$0.000007`) is slightly above the portfolio RMS (`$0.000100`). On the High-Div chain (`q=5.0%`), both calls and puts exercise early (`Call RMS = $0.000079`, `Put RMS = $0.000047`). Fifteen Base contracts (`0.18%`) and seven High-Div contracts (`0.09%`) reach the `N_max = 2047` cap.

---

### 6.3 Paired Head-to-Head: Cython `v14` vs. Rust `v14r` (14t CPU) vs. CUDA `v16` (1x H100)

All CPU timings below come from the single paired benchmark `results/v14r-rust-stacked-vs-v14-cython.json` (14 threads on Intel Core Ultra 7 155H); GPU timings come from `results/v16-cuda-stacked-h100.json` (1x NVIDIA H100 80GB HBM3, full wall-clock time including PCIe H2D/D2H transfers).

#### SPY Base Chain ($q = 1.3\%$, 8,169 Contracts)

| Workload Mode | Cython `v14` (14t) | Rust `v14r` (14t) | `v14r / v14` | CUDA `v16` Wall (1x H100) | `v16` Kernel Only | H100 vs. Fastest 14t CPU | Portfolio RMS | `P99 \|Err\|` | `Max \|Err\|` |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Fixed `N=51` | 1.235 ms | 1.278 ms | 0.97x | **0.238 ms** | 0.138 ms | **5.19x**\* | `$0.00778` | `$0.02081` | `$0.22472` |
| Fixed `N=101` | 1.639 ms | 1.188 ms | 1.38x | **0.361 ms** | 0.259 ms | **3.29x** | `$0.00268` | `$0.01000` | `$0.06666` |
| Fixed `N=201` | 3.542 ms | 2.836 ms | 1.25x | **0.795 ms** | 0.691 ms | **3.57x** | `$0.00092` | `$0.00267` | `$0.02496` |
| Fixed `N=501` | 11.874 ms | 12.234 ms | 0.97x | **3.122 ms** | 3.018 ms | **3.80x** | `$0.00043` | `$0.00102` | `$0.01588` |
| Fixed `N=1001` | 31.086 ms | 31.915 ms | 0.97x | **7.424 ms** | 7.320 ms | **4.19x** | `$0.00025` | `$0.00033` | `$0.01352` |
| Adaptive `tol=1e-2` | 1.526 ms | 1.231 ms | 1.24x | **1.157 ms** | 0.959 ms | **1.06x** | `$0.00146` | `$0.00713` | `$0.01979` |
| Adaptive `tol=1e-3` | 2.639 ms | **2.287 ms** | 1.15x | 3.808 ms | 3.609 ms | **0.60x** *(CPU wins)* | `$0.00039` | `$0.00184` | `$0.00430` |
| Adaptive `tol=1e-4` | 8.897 ms | 7.492 ms | 1.19x | **5.713 ms** | 5.525 ms | **1.31x** | `$0.00010` | `$0.00035` | `$0.00333` |

*\*Note: In the same paired JSON (`fixed.base.14t.51`), non-stacked `v09b_cython` at 14 threads measured `1.059 ms`, against which 1x H100 (`0.238 ms`) is `4.46x` faster.*

#### SPY High-Dividend Chain ($q = 5.0\%$, 8,169 Contracts)

| Workload Mode | Cython `v14` (14t) | Rust `v14r` (14t) | `v14r / v14` | CUDA `v16` Wall (1x H100) | `v16` Kernel Only | H100 vs. Fastest 14t CPU | Portfolio RMS | `P99 \|Err\|` | `Max \|Err\|` |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Fixed `N=51` | 1.175 ms | 1.126 ms | 1.04x | **0.245 ms** | 0.146 ms | **4.60x** | `$0.00338` | `$0.01186` | `$0.08444` |
| Fixed `N=101` | 1.971 ms | 1.448 ms | 1.36x | **0.385 ms** | 0.283 ms | **3.76x** | `$0.00159` | `$0.00504` | `$0.04297` |
| Fixed `N=201` | 5.983 ms | 3.866 ms | 1.55x | **0.875 ms** | 0.774 ms | **4.42x** | `$0.00075` | `$0.00225` | `$0.02161` |
| Fixed `N=501` | 13.274 ms | 14.795 ms | 0.90x | **3.399 ms** | 3.302 ms | **3.91x** | `$0.00022` | `$0.00061` | `$0.00840` |
| Fixed `N=1001` | 30.434 ms | 34.769 ms | 0.88x | **9.404 ms** | 9.289 ms | **3.24x** | `$0.00010` | `$0.00025` | `$0.00458` |
| Adaptive `tol=1e-2` | 1.598 ms | **1.455 ms** | 1.10x | 1.763 ms | 1.579 ms | **0.83x** *(CPU wins)* | `$0.00098` | `$0.00408` | `$0.01876` |
| Adaptive `tol=1e-3` | 3.384 ms | **2.865 ms** | 1.18x | 3.067 ms | 2.876 ms | **0.93x** *(CPU wins)* | `$0.00026` | `$0.00104` | `$0.00534` |
| Adaptive `tol=1e-4` | 9.140 ms | 7.774 ms | 1.18x | **7.423 ms** | 7.228 ms | **1.05x** | `$0.00006` | `$0.00026` | `$0.00113` |

### 6.4 Key Insight: Why CPU Wins Small Adaptive Batches While GPU Dominates Scale

Table 6.3 reveals a textbook systems architecture lesson:

1. **At `M = 8,169` contracts (single ticker), Rust `v14r` on a laptop CPU beats an H100 GPU on adaptive `tol=1e-3` (`2.29 ms` vs. `3.81 ms`).** Why? After Tier 0 resolves ~3,800 contracts and Tier 0.5 resolves ~3,500 more, only a few hundred contracts reach rungs `N=255..1023`. Launching separate rung-synchronous GPU kernels + device-to-host count readbacks (`cudaMemcpyAsync` + sync) across 6 rungs for a few hundred contracts leaves 90%+ of the H100's 132 SMs idle, while PCIe H2D/D2H overhead adds `~0.19 ms`.
2. **On Fixed-$N$ (`8,169` contracts), 1x H100 beats the fastest 14t CPU by `3.24x to 5.19x`** because all 8,169 options execute in one synchronized launch with zero rung-barrier syncs.
3. **Once batch size scales past ~100,000 contracts, the H100 saturates and pulls ahead by an order of magnitude:** on 1x H100 (`tol=1e-3`), throughput climbs **`9.2x`** from `2.21M opts/sec` (`8,169` contracts) to `14.94M` (`130K`), `19.50M` (`523K`), and **`20.26M opts/sec`** (`1.05M` contracts) as every adaptive rung fills all 132 SMs.

---

## 7. Real-World Market Scale: 18 Years of SPY, QQQ, and IWM on 8x GPUs

To test the engine under realistic historical market distributions (2008 GFC, 2020 COVID volatility spike, 2022 rate hikes, 0DTE/1DTE expirations, deep-OTM wings), we ran `v16` across **18 years of real U.S. ETF option history** from [`lambdaclass/options_portfolio_backtester`](https://github.com/lambdaclass/options_portfolio_backtester/releases/tag/data-v1) on Modal 8-GPU nodes.

*Hardware Note:* The SPY 18-year benchmark ran on **8x NVIDIA H100 80GB HBM3** (`$3.95/GPU-hr`, `$31.60/node-hr` on Modal; `results/v16-18yr-spy-8x-h100.json`). On the subsequent 3-ETF benchmark, Modal auto-upgraded our `H100:8` request to **8x NVIDIA H200 141GB HBM3e** (`$4.54/GPU-hr`, `$36.32/node-hr` on Modal; `results/v16-all-3etfs-8x-h100.json`). Both GPU models are labeled explicitly below.

### 7.1 Measured 18-Year Real-Market Results

| Dataset (2008-2025) | Hardware | Mode | 1 GPU Wall | 8 GPU Wall | 8 GPU Kernel | 8 GPU Scaling | Wall Throughput | Mean $N$ | `hit_nmax` | 1-vs-8 Diff |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **SPY `vol > 0`** (10,551,756) | **8x H100** | Adaptive `tol=1e-3` | 353.3 ms | **55.55 ms** | 41.19 ms | **6.36x** | **189.97M / s** | 63.18 | 0 | `0.0` |
| **SPY `vol > 0`** (10,551,756) | **8x H100** | Fixed `N=201` | 652.3 ms | **89.89 ms** | 70.60 ms | **7.26x** | **117.38M / s** | 201.00 | - | `0.0` |
| **SPY `vol > 0`** (10,551,756) | **8x H100** | Adaptive `tol=1e-4` | 1,548.9 ms | **259.49 ms** | 243.63 ms | **5.97x** | **40.66M / s** | 174.73 | 5,155 (0.049%) | `0.0` |
| **SPY+QQQ+IWM `vol > 0`** (20,700,054) | **8x H200** | Adaptive `tol=1e-3` | 590.0 ms | **101.36 ms** | 74.41 ms | **5.82x** | **204.22M / s** | 57.98 | 0 | `0.0` |
| **SPY+QQQ+IWM `vol > 0`** (20,700,054) | **8x H200** | Fixed `N=201` | 1,198.8 ms | **163.63 ms** | 135.79 ms | **7.33x** | **126.51M / s** | 201.00 | - | `0.0` |
| **SPY+QQQ+IWM `vol > 0`** (20,700,054) | **8x H200** | Adaptive `tol=1e-4` | 2,661.5 ms | **469.67 ms** | 445.40 ms | **5.67x** | **44.07M / s** | 159.71 | 7,230 (0.035%) | `0.0` |
| **SPY+QQQ+IWM ALL** (53,407,063) | **8x H200** | Adaptive `tol=1e-3` | 2,723.0 ms | **516.18 ms** | 440.86 ms | **5.28x** | **103.47M / s** | 76.12 | 4 (0.00001%) | `0.0` |
| **SPY+QQQ+IWM ALL** (53,407,063) | **8x H200** | Fixed `N=201` | 3,208.8 ms | **441.03 ms** | 374.82 ms | **7.28x** | **121.10M / s** | 201.00 | - | `0.0` |
| **SPY+QQQ+IWM ALL** (53,407,063) | **8x H200** | Adaptive `tol=1e-4` | 14,191.6 ms | **2,646.45 ms** | 2,588.23 ms | **5.36x** | **20.18M / s** | 211.04 | 133,102 (0.249%) | `0.0` |

### 7.2 Telemetry Breakdown and Tail Audit on 53.4 Million Real Quotes

* **Tier-0 Short-Circuit Efficiency (`53,407,063` quotes at `tol=1e-3`):**
  * `25,920,094` (`48.5%`) resolved in $O(1)$ via Kim-Jacka / Merton-sandwich EEP bounds (`eep_bound`).
  * `1,202,004` (`2.3%`) resolved in $O(1)$ via the perpetual American immediate-exercise certificate (`perpetual_ex`).
  * `1,052,056` (`2.0%`) resolved in $O(1)$ via degenerate guards (zero-T/zero-vol).
  * `25,232,905` (`47.2%`) converged through the adaptive LR+Richardson ladder, and `4` (`0.00001%`) hit `N_max = 2047` (disjoint from the `25,232,905` converged count; sum = `53,407,063` exact).
* **Why `ALL Quotes` Runs Slower Per Option Than `vol > 0`:** Including `32.7M` zero-volume far-wing / long-dated illiquid quotes raises `mean_N` from `57.98` to `76.12` (at `tol=1e-3`) and `159.71` to `211.04` (at `tol=1e-4`). It also pushes `hit_nmax` from `7,230` (`0.035%`) to `133,102` (`0.249%`) at `tol=1e-4`, and triggers `29,642` (`tol=1e-3`) to `34,491` (`tol=1e-4`) Peizer-Pratt saturation Tian fallbacks (`0.06%`). Because no Step 2 PDE oracle was computed on the 53.4M historical set, we verify stability (`0` NaNs and `0.0` 1-vs-8 diff) rather than claiming oracle-verified accuracy on those extreme zero-volume contracts.
* **Scaling Efficiency:** Fixed `N=201` scales at **`7.26x to 7.33x` on 8 GPUs** (`91%` parallel efficiency), whereas adaptive modes scale at `5.28x to 6.36x` because `v16` distributes work across GPUs via **contiguous block slicing** (`base_chunk = n / eff_gpus`). Since the 18-year Parquet datasets are ordered by ticker (`SPY`, `QQQ`, `IWM`) and chronologically (`2008..2025`), contiguous slices assign different tickers and volatility regimes (e.g., 2008 GFC and 2020 COVID spikes vs. low-volatility periods) to different GPUs, creating moderate tail imbalance on the deepest rungs (`N=1023, 2047`). Round-robin or striped sharding would narrow this gap further.
* **CPU Comparison Context:** Extrapolating `v14r`'s measured 14-thread throughput on SPY (`8,169 / 2.287 ms = 3.57M opts/s`) implies **`~3.0 s`** for the 10.55M SPY dataset, **`~15 s`** for 53.41M contracts at SPY `vol > 0` throughput (`53.41M / 3.57M`), and roughly **`~20 to 30 s`** once adjusted for the heavier `mean_N = 76.1` all-quotes mix (versus `0.52 s` on 8x H200, a ~40x to 55x speedup).

### 7.3 Cloud Compute Cost and Full U.S. Market Projections

Using Modal on-demand pricing (**H100:** `$3.95/GPU-hr` = `$31.60/hr` for 8x H100; **H200:** `$4.54/GPU-hr` = `$36.32/hr` for 8x H200), pure pricing compute costs are fractions of a cent:

| Workload | Contracts | Precision Target | Measured/Projected Wall Time | Pure Compute Cost | Hardware Basis |
| :--- | ---: | :--- | ---: | ---: | :--- |
| **18-Year SPY (`vol > 0`)** | 10.55M | `tol=1e-3` | **55.55 ms** *(measured)* | **`$0.00049`** | 8x H100 (`$31.60/hr`) |
| **18-Year SPY (`vol > 0`)** | 10.55M | `tol=1e-4` | **259.49 ms** *(measured)* | **`$0.00228`** | 8x H100 (`$31.60/hr`) |
| **18-Year SPY+QQQ+IWM (`vol > 0`)** | 20.70M | `tol=1e-3` | **101.36 ms** *(measured)* | **`$0.00102`** | 8x H200 (`$36.32/hr`) |
| **18-Year SPY+QQQ+IWM (ALL)** | 53.41M | `tol=1e-3` | **516.18 ms** *(measured)* | **`$0.00521`** | 8x H200 (`$36.32/hr`) |
| **18-Year SPY+QQQ+IWM (ALL)** | 53.41M | `tol=1e-4` | **2.65 s** *(measured)* | **`$0.02670`** | 8x H200 (`$36.32/hr`) |
| **Entire U.S. Options Market Snapshot** *(~5,500 tickers, ~1.5M contracts)* | 1.5M | `tol=1e-3` | **~8 to 15 ms** *(projected, excl. I/O)* | **`~$0.0001`** | 8x H100 / 8x H200 |
| **Entire U.S. Market, 18-Year Daily History** *(projected, active `vol > 0`)* | ~3.0B | `tol=1e-3` | **~15 to 16 s** *(projected)* | **`~$0.14 to $0.15`** | 8x H100 (`190M/s`) / H200 (`204M/s`) |
| **Entire U.S. Market, 18-Year Daily History** *(projected, ALL quotes)* | ~10.0B | `tol=1e-3` | **~97 s** *(projected)* | **`~$0.98`** | 8x H200 (`103.5M/s`) |
| **Entire U.S. Market, 18-Year Daily History** *(projected, ALL quotes)* | ~10.0B | `tol=1e-4` | **~8.3 min** *(projected)* | **`~$5.00`** | 8x H200 (`20.2M/s`) |

> **Operational Caveats on Cost & Latency:** The figures above reflect **warm steady-state GPU pricing time** (`wall_median_ms`, including PCIe H2D/D2H transfers for resident arrays). In production, serverless GPU jobs also incur container cold-start (~3 to 5 s), Parquet disk/network I/O (`538 ms` for 10.55M SPY; `2,045 ms` for 53.4M 3-ETF from local NVMe), and cloud minimum billing increments. Thus, an actual one-off Modal job invocation for 53.4M quotes bills roughly **`$0.03 to $0.06`** end-to-end (still pennies), while persistent warm GPUs for live trading amortize cold-start to zero.

---

## 8. Economic and Practical Implications

### 8.1 What Does `RMS = $0.0001` Mean in Real Trading?

On a `$689` SPY underlying, `$0.0001` equals **0.00145 basis points of spot** and **1% of a `$0.01` penny tick**. Pricing error at this scale is orders of magnitude smaller than real-world market friction (minimum bid-ask spreads of `$0.01` to `$0.05`, dividend-timing uncertainty, borrow-rate drift, and discrete volatility smile interpolation error).

### 8.2 Practical Precision Tiers and Market-Maker Requirements

Different workflows require different error norms ($L^2$ portfolio RMS vs. $L^\infty$ worst-case per-contract guarantees):

* **Retail & Quantitative Backtesting (`tol=1e-3`, `l2` mode):** `RMS = $0.00039`, `P99 = $0.00184`, `Max |Err| = $0.00430` (still less than half a penny on every contract). Ideal for implied-volatility surface fitting, multi-decade backtesting, and portfolio stress testing at `190M to 204M opts/sec`.
* **Risk Management & Portfolio Greeks (`tol=1e-4`, `l2` mode):** `RMS = $0.00010`, `P99 = $0.00035` (`Max |Err| = $0.00333` on 15 `hit_nmax` contracts). Sufficient for smooth finite-difference Delta/Gamma/Vega across portfolios of tens of thousands of positions.
* **Electronic Market Making (Strict Per-Contract Quoting):** Professional market makers quoting penny-wide markets and computing second-order Greeks (Gamma, Vanna, Volga) typically demand **strict per-contract precision (`<= $0.0001` worst-case)** so numerical noise never destabilizes finite-difference hedging or triggers adverse selection. Because `tol_mode="l2"` optimizes *portfolio* RMS rather than every single contract, strict market-making quoting should run our engine in **`tol_mode="uniform"` ($L^\infty$ mode)** with an elevated `n_max` (e.g., `4095`), trading roughly `2x to 3x` higher wall time for uniform per-contract error bounds.

### 8.3 Measured WRDS Market Day: Speed, Cost, and More GPUs

The August 28, 2025 IvyDB US American stock/ETF/ADR chain (`225,870` contracts; see [experiments/wrds_august_2025](experiments/wrds_august_2025/README.md)) is small enough that **warm pricing is already in the millisecond regime on 8x H100**. Pure GPU compute cost below uses Modal's current H100 SXM5 list price of **`$0.001192` per GPU-second** and excludes container cold-start, data I/O, and reference-oracle generation.

| Workload (both dividend scenarios) | Setting | Summed warm wall | GPU-seconds | Pure H100 compute |
| :--- | :--- | ---: | ---: | ---: |
| Fastest tested at `RMS ≤ $0.01` | Fixed `N=51` | **2.17 ms** | 0.0174 | **`$0.000021`** |
| Fastest tested at `P99 |Err| ≤ $0.001` | Fixed `N=201` | **5.59 ms** | 0.0447 | **`$0.000053`** |
| Adaptive engine `tol=0.001` | Adaptive | **16.60 ms** | 0.133 | **`$0.000158`** |

**Would more than 8 GPUs help?** Modal currently attaches at most **8 H100s to one container**, and `v16` shards one process across those attached devices. Going past 8 requires multi-node / multi-container sharding. Ideal linear scaling of the measured 8-GPU wall times would cut the one-tenth-cent (`P99 ≤ $0.001`) job from **5.59 ms** toward ~**2.8 ms** on 16 GPUs or ~**1.4 ms** on 32 GPUs, but fixed launch and shard overhead already dominate this ~226k-contract batch, so real gains would be smaller. **GPU-seconds (and therefore pure compute cost) stay about the same under ideal linear scaling**; with imperfect efficiency, more GPUs typically cost the same or more for this one-day batch. Larger historical panels (Section 7) are where additional GPUs buy near-linear wall-time reductions.

### 8.4 QuantLib Comparison on the August WRDS Day

We re-priced the same August 28, 2025 contracts with **QuantLib 1.44** on an Apple M5 Max CPU and scored every price against the same independent American PDE references used for the H100 runs. QuantLib wall times include per-contract process/option construction (realistic library usage). GPU numbers below are Modal warm medians for `v16`.

#### Binomial engines (`BinomialVanillaEngine`)

QuantLib's plain CRR / Leisen–Reimer trees have **no Richardson extrapolation**, so at equal step count they are both slower and less accurate than `v16` (LR + Richardson).

| Chain | QuantLib setting | Warm wall | RMS / P99 | GPU reference | GPU wall | GPU RMS / P99 | GPU speedup |
| :--- | :--- | ---: | :--- | :--- | ---: | :--- | ---: |
| SPY (3,486) | CRR `N=51`, 1 core | 108 ms | $0.080 / $0.367 | 1x H100 `N=51` | **0.168 ms** | $0.0064 / $0.0133 | **~640x** |
| Market (225,870) | CRR `N=51`, 1 core | 6.97 s | $0.059 / $0.240 | 8x H100 `N=51` | **1.098 ms** | $0.0023 / $0.0057 | **~6,350x** |
| Market | CRR `N=51`, 8 cores | 4.80 s | $0.059 / $0.240 | 8x H100 `N=51` | **1.098 ms** | $0.0023 / $0.0057 | **~4,370x** |
| Market | LR `N=201`, 8 cores | 25.4 s | $0.0049 / $0.0067 | 8x H100 `N=201` | **2.742 ms** | $0.00044 / $0.00073 | **~9,300x** |

#### Non-binomial American engines

We also timed QuantLib's analytic / fixed-point / FD American engines: Barone–Adesi–Whaley, Bjerksund–Stensland, Ju–Zhong, **QD+** (`QdPlusAmericanEngine`), **QD-FP** (`QdFpAmericanEngine` fast and accurate schemes), and coarse `FdBlackScholesVanillaEngine` grids.

| Chain | QuantLib engine | Warm wall | RMS / P99 | vs GPU | Outcome |
| :--- | :--- | ---: | :--- | :--- | :--- |
| SPY | `QdFp` fast, 1 core | 86.2 ms | **$0.00019 / $0.00047** | 1x H100 `N=51` (**0.168 ms**, RMS $0.0064) | **~512x slower**; ~34x tighter RMS |
| SPY | `QdFp` accurate, 1 core | 298 ms | **$5.9e-6 / $3.3e-5** | 1x H100 `N=51` | ~1,770x slower; near-oracle |
| SPY | QD+ / Ju / BAW / BS, 1 core | 61–89 ms | $0.016–$0.129 | 1x H100 `N=51` | slower and less accurate than GPU |
| SPY | FD 100×100, 1 core | 995 ms | $0.041 / $0.185 | 1x H100 `N=51` | ~5,900x slower |
| Market | `QdFp` fast, 8 cores | **4.31 s** | **$7.7e-5 / $1.3e-4** | 8x H100 `N=51` (**1.10 ms**) / `N=201` (**2.74 ms**) | **~3,900x / ~1,600x slower**; tighter than GPU `N=201` |
| Market | `QdFp` accurate, 8 cores | 9.31 s | **$3.5e-6 / $6.2e-6** | 8x H100 `N=201` | ~3,400x slower; best QuantLib accuracy |
| Market | QD+ / Ju / BAW / BS, 8 cores | 3.5–4.3 s | $0.010–$0.105 | 8x H100 `N=51` | lose on both speed and accuracy |

**Takeaway:** No QuantLib American engine tested here matches multi-GPU `v16` wall time on this WRDS day. The only CPU engines that beat fixed-`N` GPU error norms are **`QdFpAmericanEngine`** (Andersen–Lake–Offengenden fixed-point), and they remain three orders of magnitude slower than eight H100s.

#### Same-hardware CPU head-to-head: `v14r` vs QD+ / QdFp (SPY only)

To remove the GPU-vs-laptop confounder, we also timed QuantLib **QD+** and **QdFp** against our best non-GPU engine (`v14r` stacked LR + Richardson) on the **same Apple M5 Max** host, August 28 SPY base chain (`3,486` contracts), scored to the same PDE reference. On this ARM machine `v14r` runs its scalar path (`AVX2 unavailable`); QuantLib engines are serial per-contract C++.

| Engine | Setting | Warm wall | RMS | P99 |
| :--- | :--- | ---: | ---: | ---: |
| **`v14r`** | fixed `N=51`, 18 threads | **0.690 ms** | $0.00644 | $0.0133 |
| **`v14r`** | adaptive `tol=1e-3`, 18 threads | **0.958 ms** | $0.00034 | $0.00145 |
| **`v14r`** | adaptive `tol=1e-4`, 18 threads | **1.940 ms** | $0.00010 | $0.00032 |
| **`v14r`** | fixed `N=51`, 1 thread | **1.636 ms** | $0.00644 | $0.0133 |
| **`v14r`** | adaptive `tol=1e-3`, 1 thread | **5.264 ms** | $0.00034 | $0.00145 |
| QuantLib **QD+** | serial | 94.0 ms | $0.0161 | $0.0837 |
| QuantLib **QdFp-fast** | serial | 93.7 ms | $0.00019 | $0.00047 |
| QuantLib **QdFp-accurate** | serial | 307 ms | $5.9e-6 | $3.3e-5 |

**Same-host takeaway:** `v14r` is about **~100x to 135x** faster than QD+ / QdFp-fast at 18 threads, and still **~18x to 57x** faster when locked to one thread. QdFp is tighter than fixed-`N` `v14r`; at adaptive `tol=1e-4`, `v14r` reaches a similar accuracy band to QdFp-fast while remaining **~48x** faster. QD+ loses on both speed and accuracy.

### 8.5 Democratization of Institutional Derivatives Compute

Historically, pricing tens of millions of American options — or running full-market implied-volatility and stress-test sweeps — required an on-premise quantitative compute cluster. Demonstrating that:

1. A single consumer laptop (`v14r`) prices an entire 8,169-contract SPY chain to `$0.00039` RMS in **`2.29 ms`**, and
2. An on-demand serverless GPU node (`v16`, Modal) prices **18 years of SPY, QQQ, and IWM options (53.4M contracts) in `0.52 seconds` for under a penny of GPU compute**

shifts the scarce resource away from numerical pricing cycles toward **data quality, volatility-surface modeling (local/stochastic vol, discrete dividends, term-structure borrow rates), and execution alpha**.

**Who benefits.** Individual investors, students, and small research teams can run binomial trees at chain- and history-scale without a desk cluster. Cloud GPUs make the same stack available by the second instead of by the capital budget.

**Honest limits.** Our pedagogical baseline is textbook pure-Python CRR — deliberately slow — so headline “× faster than v01” figures are partly relative to that starting point, not to every institutional American engine. Even so, the absolute wall times (sub-millisecond CPU chains; ~1 ms for a full-market WRDS day on 8x H100) and the QuantLib head-to-heads show that open algorithms plus rented accelerators meaningfully widen who can price, backtest, and analyze American option order flow.

---

## 9. Quickstart, Data Pipeline, and Reproducibility

All commands below are executed from the code repository root (`faster-binomial-trees/`).

### 9.1 Installation and Building Native Engines

```bash
# 1. Install pinned Python dependencies (NumPy 1.26.4, Pandas 2.3.2, PyArrow 22, Cython, DuckDB)
pip install -r requirements.txt

# 2. Build all Cython/C extensions (v03..v14 + Step 2 PDE oracle) and Rust v14r CPU engine
make build
# (Or run individually:)
#   python3 scripts/build/build_cython.py --target all
#   python3 scripts/build/compile_v14r_rust_stacked.py

# 3. (Optional, requires local NVIDIA GPU + nvcc) Build the CUDA FP64 stacked engine
make build-gpu
# (Or: python3 scripts/build/compile_v16_cuda_stacked.py)

# 4. Run the full unit test suite (CPU tests; GPU tests auto-skip if no CUDA library is built)
make test
# (Or: python3 -m unittest discover -s tests)
```

### 9.2 Self-Contained Python API Quickstart (No Parquet Data Needed)

Price any custom NumPy batch of American or European options immediately after building `v14r`:

```python
import numpy as np
from engines import price_cpu

# Example: 4 American options (2 calls, 2 puts) on SPY-like underlyings
callput = np.array([1, 1, -1, -1], dtype=np.int8)      # +1 = Call, -1 = Put
S       = np.array([689.0, 689.0, 689.0, 689.0])       # Spot price
K       = np.array([650.0, 700.0, 650.0, 700.0])       # Strike price
r       = np.full(4, 0.045)                            # Risk-free rate
T       = np.array([0.25, 0.50, 0.25, 0.50])           # Time to expiry (years)
sigma   = np.array([0.18, 0.16, 0.20, 0.17])           # Implied volatility
q       = np.full(4, 0.013)                            # Continuous dividend yield

# Adaptive L2 mode (RMS <= 1e-4) or strict per-contract L-infinity mode (tol_mode="uniform")
prices, stats = price_cpu(
    callput, S, K, r, T, sigma, q,
    tol=1e-4,
    tol_mode="l2",          # Use "uniform" for strict per-contract tolerance
    use_adaptive=True,
    return_stats=True,
)
print("American Prices:", np.round(prices, 6))
print("Mean N:", stats["n_used"].mean(), "Reasons:", stats["reason_counts"])
```

The GPU wrapper (`engines.price_gpu`, backed by `engines/v16_cuda_stacked_lr_gpu.py`) exposes the exact same array signature plus `num_gpus=0` (auto-detect all available GPUs).

### 9.3 Acquiring Raw Data and Building Benchmark Parquet Datasets

Raw historical U.S. ETF option datasets (2008 to 2025) are publicly hosted in the [`lambdaclass/options_portfolio_backtester` `data-v1` release](https://github.com/lambdaclass/options_portfolio_backtester/releases/tag/data-v1).

```bash
# 1. Download SPY/QQQ/IWM raw Parquet files and build the 18-year scaling datasets
#    Writes ../data/processed/spy_18yr_vol_gt_0.parquet (10.55M rows, 12.42 MiB)
#    and    ../data/processed/spy_qqq_iwm_18yr.parquet  (53.41M rows, 38.60 MiB)
python3 scripts/data/prepare_18yr_datasets.py --download --raw-dir ../data/raw --out-dir ../data/processed

# 2. Build the 8,169-contract SPY Base and High-Div benchmark chains
python3 scripts/data/prepare_benchmark.py

# 3. Compute the frozen Step 2 PDE reference oracle (ref_price) on both 8,169-contract chains
python3 scripts/data/compute_reference_prices.py
```

### 9.4 Reproducing All Benchmarks

```bash
# Paired CPU benchmark: Rust v14r vs Cython v14 (1t, 8t, 14t; adaptive & fixed-N)
make bench-cpu
# (Or: python3 scripts/benchmarks/benchmark_v14r_rust_stacked.py --data-dir ../data/processed --out ../results/v14r-rust-stacked-vs-v14-cython.json)

# Full Cython v14 ablation waterfall & interference audit
python3 scripts/benchmarks/benchmark_v14_stacked_all.py

# Cloud GPU benchmarks on Modal (requires `uv tool install modal && modal setup`)
modal run scripts/cloud/modal_v16_benchmark.py
modal run scripts/cloud/modal_v16_18yr_spy_8x_h100.py
modal run scripts/cloud/modal_v16_all_3etfs_8x_h100.py
```

### 9.5 Repository Layout

```text
faster-binomial-trees/
├── LICENSE                # MIT License
├── Makefile               # Build, test, benchmark, data, and clean targets
├── README.md              # Full documentation, derivations, and benchmark results
├── pyproject.toml         # Package metadata and test configuration
├── requirements.txt       # Pinned Python dependencies
├── assets/                # Rendered Pareto frontier and speedup waterfall charts
├── engines/               # One file per model variation (v01..v16 + baselines)
│   ├── __init__.py        # Public API: price_cpu (v14r), price_gpu (v16)
│   ├── v01..v09           # Pure Python, NumPy, Cython, BBS/BBSR, Tian, LR, pruning, OpenMP
│   ├── v10..v14r          # Adaptive odd-N, OTM truncation, LPT/FTZ/FMA, K=4 fusion, Rust AVX2
│   └── v15..v16           # Multi-tier FP64 CUDA GPU engines
├── scripts/
│   ├── build/             # Unified Cython, Rust, and CUDA build scripts
│   ├── data/              # Raw data download, DuckDB ETL, PDE oracle, accuracy metrics
│   ├── benchmarks/        # Step-by-step, Pareto frontier, and paired CPU benchmarks
│   └── cloud/             # Modal 1x / 8x H100 & H200 GPU runners
└── tests/                 # 19 unit, accuracy, parity, and regression test suites
```

---

## License

This project is released under the [MIT License](LICENSE).
