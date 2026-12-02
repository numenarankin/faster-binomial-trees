"""Step 14 benchmark: Combined Stacked Engine (v14 vs v09).

Evaluates `v14_lr_stacked_all` (combining v10 adaptive odd-N + v11 Chen-Joshi
OTM truncation + v12 hybrid-core LPT/FTZ/FMA + v13 K-step register fusion)
against the Step 8/9 baseline (`v09_batch_parallel_lr`) across both full
8,169-contract SPY benchmark chains:
  - data/processed/benchmark_chain.parquet (q = 0.013)
  - data/processed/benchmark_chain_high_div.parquet (q = 0.050)

Five benchmark experiments:
  1. Wall-Clock Time vs. RMSE Pareto Frontier (v14 Full Stack vs. v09 default
     22T guided and v09 thread-tuned 14T dynamic) plus Time-to-Tolerance
     crossings at RMSE <= 1e-2, 1e-3, 1e-4, 5e-5.
  2. Progressive Stacked Ablation Waterfall (Fixed-N at N = 201, 511, 1023;
     num_threads = 14 and 1): B0, B1, A1 (+FMA), A2 (+FTZ/DAZ), A3 (+LPT),
     A4 (+OTM), A5 (+K=4 Fusion).
  3. Adaptive Leave-One-Out Interference Audit (tol = 1e-3 and 1e-4;
     num_threads = 14 and 1): Full v14 vs. -OTM, -K=4 Fusion, -LPT, -FTZ/DAZ,
     -PP Plateau Fallback, -Analytic Short-Circuits.
  4. Meteor Lake WSL2 Thread-Count, Schedule, and Chunk-Size Sweep at
     tol = 1e-4 (adaptive) and N = 201 (fixed-N).
  5. Stacked Telemetry & Codegen Audit (objdump -d vfmadd* counts,
     v14_runtime_info, probe_mxcsr_lifecycle, inspect_lpt_buckets,
     count_lr_fallbacks, and batch_stacked_telemetry).

Measurement hygiene:
  - Pins OPENBLAS/MKL/NUMEXPR threads to 1 and MPLCONFIGDIR=/tmp/mplconfig
    before importing NumPy, Pandas, or Matplotlib.
  - Pre-extracts contiguous int8/float64 arrays outside timed loops.
  - 1 untimed warmup call per configuration followed by median of 7 timed runs
    via time.perf_counter() with GC paused, plus IQR/median stability.
  - Enforces that --out-dir resolves strictly outside faster-binomial-trees/.
"""

import os

# Pin BLAS/numexpr threads and matplotlib config BEFORE importing numpy/pandas
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")
os.environ.setdefault("MPLCONFIGDIR", "/tmp/mplconfig")

import argparse
import csv
import gc
import json
from pathlib import Path
import re
import shutil
import statistics
import subprocess
import sys
import time
from typing import Callable

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent.parent
PROJECT_ROOT = ROOT.parent
PROC_DIR = PROJECT_ROOT / "data" / "processed"
DEFAULT_OUT_DIR = PROJECT_ROOT / "results" / "step-14-stacked"

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'engines'))

from scripts.data.accuracy_metrics import compute_error_metrics  # noqa: E402
import v09_batch_parallel_lr as v09  # noqa: E402
import v14_lr_stacked_all as v14  # noqa: E402

V09_N_LADDER = (15, 31, 51, 63, 101, 127, 201, 255, 501, 511, 1001, 1023, 2001, 2047)
V14_TOL_LADDER = (5e-2, 2e-2, 1e-2, 5e-3, 2e-3, 1e-3, 5e-4, 2e-4, 1e-4, 5e-5, 2e-5)
TARGET_TOLS = (1e-2, 1e-3, 1e-4, 5e-5)
WATERFALL_N_LIST = (201, 511, 1023)
LOO_TOL_LIST = (1e-3, 1e-4)
THREAD_SWEEP_LIST = (1, 6, 8, 10, 12, 14, 16, 22)
SCHEDULE_LIST = ("dynamic", "guided", "static")
CHUNK_SIZE_LIST = (1, 4, 8, 16)


def validate_out_dir_outside_repo(out_dir: Path) -> Path:
    """Reject any output path inside the code-only faster-binomial-trees repo."""
    resolved_out = out_dir.resolve()
    resolved_repo = ROOT.resolve()
    if resolved_out == resolved_repo or resolved_repo in resolved_out.parents:
        raise ValueError(
            f"--out-dir must resolve strictly outside {resolved_repo}, got {resolved_out}"
        )
    resolved_out.mkdir(parents=True, exist_ok=True)
    return resolved_out


def prepare_arrays(df: pd.DataFrame) -> tuple:
    """Extract contiguous (callput, S, K, r, T, sigma, q) arrays outside timed loops."""
    callput = np.ascontiguousarray(
        np.where(df["option_type"].to_numpy() == "call", 1, -1), dtype=np.int8
    )
    S = np.ascontiguousarray(df["S"].to_numpy(dtype=np.float64))
    K = np.ascontiguousarray(df["K"].to_numpy(dtype=np.float64))
    r = np.ascontiguousarray(df["r"].to_numpy(dtype=np.float64))
    T = np.ascontiguousarray(df["T"].to_numpy(dtype=np.float64))
    sigma = np.ascontiguousarray(df["sigma"].to_numpy(dtype=np.float64))
    q = np.ascontiguousarray(df["q"].to_numpy(dtype=np.float64))
    return callput, S, K, r, T, sigma, q


def time_median_with_stability(
    fn: Callable[[], object],
    repeats: int = 7,
) -> tuple[float, float, list[float], object]:
    """Run 1 untimed warmup, then return (median_s, iqr_over_median, raw_times_s, last_out)."""
    _ = fn()
    times: list[float] = []
    out = None
    was_gc = gc.isenabled()
    gc.disable()
    try:
        for _ in range(repeats):
            t0 = time.perf_counter()
            out = fn()
            times.append(time.perf_counter() - t0)
    finally:
        if was_gc:
            gc.enable()
    med = statistics.median(times)
    q1 = float(np.percentile(times, 25.0))
    q3 = float(np.percentile(times, 75.0))
    iqr_ratio = (q3 - q1) / med if med > 0.0 else 0.0
    return med, iqr_ratio, times, out


def format_timing_record(
    label: str,
    n_opts: int,
    elapsed_s: float,
    iqr_ratio: float,
    pred: np.ndarray,
    ref: np.ndarray,
    cp: np.ndarray,
    extra: dict | None = None,
) -> dict:
    """Combine wall-clock throughput/latency stats with standardized accuracy metrics."""
    metrics = compute_error_metrics(pred, ref, callput=cp)
    elapsed_ms = elapsed_s * 1000.0
    rec = {
        "label": label,
        "n_opts": int(n_opts),
        "elapsed_s": float(elapsed_s),
        "elapsed_ms": float(elapsed_ms),
        "iqr_over_median": float(iqr_ratio),
        "us_per_opt": float((elapsed_s * 1e6) / n_opts) if n_opts > 0 else 0.0,
        "opts_per_s": float(n_opts / elapsed_s) if elapsed_s > 0.0 else 0.0,
        "rms_error": metrics["rms_error"],
        "max_abs_error": metrics["max_abs_error"],
        "mae": metrics["mae"],
        "p99_abs_error": metrics["p99_abs_error"],
        "mean_signed_error": metrics["mean_signed_error"],
        "filtered_mape": metrics["filtered_mape"],
        "n_nan_or_inf": int(metrics["n_nan_or_inf"]),
        "calls_rms_error": metrics["calls"]["rms_error"],
        "puts_rms_error": metrics["puts"]["rms_error"],
    }
    if extra:
        rec.update(extra)
    return rec


def score_time_to_tolerance(
    records: list[dict],
    param_key: str,
    descending_param: bool,
    tolerances: tuple[float, ...] = TARGET_TOLS,
) -> dict[str, dict]:
    """Score exact unextrapolated fastest point whose monotone tail-max RMSE <= tol."""
    ordered = sorted(
        records,
        key=lambda r: float(r[param_key]),
        reverse=descending_param,
    )
    if not ordered:
        return {}

    # Tail-max envelope from finest (end of ordered) back to coarsest (start)
    n = len(ordered)
    env = [0.0] * n
    running = -1.0
    for j in range(n - 1, -1, -1):
        v = float(ordered[j]["rms_error"])
        if not np.isfinite(v):
            running = float("inf")
        elif v > running:
            running = v
        env[j] = running

    finest = ordered[-1]
    out: dict[str, dict] = {}
    for tol in tolerances:
        tol_key = f"{tol:.0e}"
        crossed = None
        for idx, rec in enumerate(ordered):
            if env[idx] <= tol:
                crossed = {
                    "status": "reached",
                    param_key: rec[param_key],
                    "elapsed_ms": float(rec["elapsed_ms"]),
                    "us_per_opt": float(rec["us_per_opt"]),
                    "opts_per_s": float(rec["opts_per_s"]),
                    "rms_error": float(rec["rms_error"]),
                    "tail_max_rms": float(env[idx]),
                }
                break
        if crossed is None:
            crossed = {
                "status": "not_reached_in_grid",
                param_key: None,
                "elapsed_ms": None,
                "finest_param": finest[param_key],
                "finest_elapsed_ms": float(finest["elapsed_ms"]),
                "finest_rms_error": float(finest["rms_error"]),
                "tail_max_rms_at_finest": float(env[-1]),
            }
        out[tol_key] = crossed
    return out


def compute_pareto_frontier(records: list[dict]) -> list[dict]:
    """Return non-dominated (elapsed_ms, rms_error) points sorted by elapsed_ms."""
    ordered = sorted(records, key=lambda r: (float(r["elapsed_ms"]), float(r["rms_error"])))
    frontier: list[dict] = []
    best_err = float("inf")
    for rec in ordered:
        err = float(rec["rms_error"])
        if np.isfinite(err) and err < best_err:
            best_err = err
            frontier.append(
                {
                    "label": rec["label"],
                    "elapsed_ms": float(rec["elapsed_ms"]),
                    "rms_error": err,
                }
            )
    return frontier


def run_pareto_experiment(
    arrays: tuple,
    ref: np.ndarray,
    repeats: int,
) -> dict:
    """Experiment 1: Wall-Clock Time vs. RMSE Pareto Frontier (v14 vs v09)."""
    cp, S, K, r, T, sig, q = arrays
    n = len(S)

    v09_default_recs: list[dict] = []
    v09_tuned_recs: list[dict] = []
    for nsteps in V09_N_LADDER:
        med, iqr, _, pred = time_median_with_stability(
            lambda ns=nsteps: v09.price_batch_parallel_lr_richardson(
                cp, S, K, r, T, sig, q,
                nsteps=ns, exercise="american", parallel=True,
                num_threads=0, schedule="guided",
            ),
            repeats=repeats,
        )
        v09_default_recs.append(
            format_timing_record(
                f"v09_default_N{nsteps}", n, med, iqr, pred, ref, cp,
                extra={"engine": "v09_default_22T_guided", "nsteps": int(nsteps)},
            )
        )

        med_t, iqr_t, _, pred_t = time_median_with_stability(
            lambda ns=nsteps: v09.price_batch_parallel_lr_richardson(
                cp, S, K, r, T, sig, q,
                nsteps=ns, exercise="american", parallel=True,
                num_threads=14, schedule="dynamic",
            ),
            repeats=repeats,
        )
        v09_tuned_recs.append(
            format_timing_record(
                f"v09_14T_N{nsteps}", n, med_t, iqr_t, pred_t, ref, cp,
                extra={"engine": "v09_tuned_14T_dynamic", "nsteps": int(nsteps)},
            )
        )

    v14_l2_recs: list[dict] = []
    v14_uniform_recs: list[dict] = []
    for tol in V14_TOL_LADDER:
        for tol_mode, target_list in (("l2", v14_l2_recs), ("uniform", v14_uniform_recs)):
            med, iqr, _, pred = time_median_with_stability(
                lambda tl=tol, tm=tol_mode: v14.price_batch_stacked_lr_richardson(
                    cp, S, K, r, T, sig, q,
                    tol=tl, tol_mode=tm, exercise="american",
                    use_adaptive=True, use_truncation=True,
                    use_lpt=True, use_ftz_daz=True, fuse_k=4,
                    parallel=True, num_threads=0, schedule="dynamic",
                    chunk_size=0, return_stats=False,
                ),
                repeats=repeats,
            )
            _, st = v14.price_batch_stacked_lr_richardson(
                cp, S, K, r, T, sig, q,
                tol=tol, tol_mode=tol_mode, exercise="american",
                use_adaptive=True, use_truncation=True,
                use_lpt=True, use_ftz_daz=True, fuse_k=4,
                parallel=True, num_threads=0, schedule="dynamic",
                chunk_size=0, return_stats=True,
            )
            target_list.append(
                format_timing_record(
                    f"v14_{tol_mode}_tol{tol:.0e}", n, med, iqr, pred, ref, cp,
                    extra={
                        "engine": f"v14_stacked_{tol_mode}",
                        "tol": float(tol),
                        "tol_mode": tol_mode,
                        "mean_n_used": float(st["mean_n_used"]),
                        "mean_n_tree": float(st["mean_n_tree"]),
                        "effective_n": float(st["effective_n"]),
                        "n_hit_nmax": int(st["n_hit_nmax"]),
                        "n_pp_plateau_fallbacks": int(st["n_pp_plateau_fallbacks"]),
                        "otm_c_eff": float(st["otm_c_eff"]),
                        "effective_threads": int(st["effective_threads"]),
                        "effective_chunk_size": int(st["effective_chunk_size"]),
                    },
                )
            )

    # Pure-LR adaptive check (pp_plateau_fallback=False) at tol=1e-4 for apples-to-apples base parity
    med_plr, iqr_plr, _, pred_plr = time_median_with_stability(
        lambda: v14.price_batch_stacked_lr_richardson(
            cp, S, K, r, T, sig, q,
            tol=1e-4, tol_mode="l2", exercise="american",
            use_adaptive=True, use_truncation=True,
            use_lpt=True, use_ftz_daz=True, fuse_k=4,
            pp_plateau_fallback=False,
            parallel=True, num_threads=0, schedule="dynamic",
            chunk_size=0, return_stats=False,
        ),
        repeats=repeats,
    )
    v14_pure_lr_1e4 = format_timing_record(
        "v14_l2_pure_lr_tol1e-04", n, med_plr, iqr_plr, pred_plr, ref, cp,
        extra={"engine": "v14_stacked_l2_no_pp_fb", "tol": 1e-4},
    )

    return {
        "v09_default": v09_default_recs,
        "v09_tuned_14T": v09_tuned_recs,
        "v14_l2": v14_l2_recs,
        "v14_uniform": v14_uniform_recs,
        "v14_pure_lr_tol_1e4": v14_pure_lr_1e4,
        "crossings": {
            "v09_default": score_time_to_tolerance(v09_default_recs, "nsteps", False),
            "v09_tuned_14T": score_time_to_tolerance(v09_tuned_recs, "nsteps", False),
            "v14_l2": score_time_to_tolerance(v14_l2_recs, "tol", True),
            "v14_uniform": score_time_to_tolerance(v14_uniform_recs, "tol", True),
        },
        "pareto_frontiers": {
            "v09_default": compute_pareto_frontier(v09_default_recs),
            "v09_tuned_14T": compute_pareto_frontier(v09_tuned_recs),
            "v14_l2": compute_pareto_frontier(v14_l2_recs),
            "v14_uniform": compute_pareto_frontier(v14_uniform_recs),
        },
    }


def run_fixed_n_waterfall(
    arrays: tuple,
    ref: np.ndarray,
    repeats: int,
) -> dict:
    """Experiment 2: Progressive Fixed-N Stacked Ablation Waterfall (B0..A5)."""
    cp, S, K, r, T, sig, q = arrays
    n = len(S)
    results: dict[str, list[dict]] = {}

    for nt in (14, 1):
        par = nt > 1
        key = f"threads_{nt}"
        recs: list[dict] = []
        for nsteps in WATERFALL_N_LIST:
            stages: list[tuple[str, Callable[[], np.ndarray]]] = []
            if nt == 14:
                stages.append(
                    (
                        "B0_v09_default_22T_guided",
                        lambda ns=nsteps: v09.price_batch_parallel_lr_richardson(
                            cp, S, K, r, T, sig, q,
                            nsteps=ns, exercise="american", parallel=True,
                            num_threads=0, schedule="guided",
                        ),
                    )
                )
            stages.extend(
                [
                    (
                        f"B1_v09_tuned_{nt}T_dynamic",
                        lambda ns=nsteps, p=par, t=nt: v09.price_batch_parallel_lr_richardson(
                            cp, S, K, r, T, sig, q,
                            nsteps=ns, exercise="american", parallel=p,
                            num_threads=t, schedule="dynamic",
                        ),
                    ),
                    (
                        "A1_plus_FMA",
                        lambda ns=nsteps, p=par, t=nt: v14.price_batch_stacked_lr_richardson(
                            cp, S, K, r, T, sig, q,
                            nsteps=ns, exercise="american",
                            use_adaptive=False, use_truncation=False,
                            use_lpt=False, use_ftz_daz=False, fuse_k=1,
                            parallel=p, num_threads=t, schedule="dynamic", chunk_size=16,
                        ),
                    ),
                    (
                        "A2_plus_FTZ_DAZ",
                        lambda ns=nsteps, p=par, t=nt: v14.price_batch_stacked_lr_richardson(
                            cp, S, K, r, T, sig, q,
                            nsteps=ns, exercise="american",
                            use_adaptive=False, use_truncation=False,
                            use_lpt=False, use_ftz_daz=True, fuse_k=1,
                            parallel=p, num_threads=t, schedule="dynamic", chunk_size=16,
                        ),
                    ),
                    (
                        "A3_plus_LPT",
                        lambda ns=nsteps, p=par, t=nt: v14.price_batch_stacked_lr_richardson(
                            cp, S, K, r, T, sig, q,
                            nsteps=ns, exercise="american",
                            use_adaptive=False, use_truncation=False,
                            use_lpt=True, use_ftz_daz=True, fuse_k=1,
                            parallel=p, num_threads=t, schedule="dynamic", chunk_size=16,
                        ),
                    ),
                    (
                        "A4_plus_OTM",
                        lambda ns=nsteps, p=par, t=nt: v14.price_batch_stacked_lr_richardson(
                            cp, S, K, r, T, sig, q,
                            nsteps=ns, exercise="american",
                            use_adaptive=False, use_truncation=True,
                            use_lpt=True, use_ftz_daz=True, fuse_k=1,
                            parallel=p, num_threads=t, schedule="dynamic", chunk_size=16,
                        ),
                    ),
                    (
                        "A5_plus_K4_Fusion",
                        lambda ns=nsteps, p=par, t=nt: v14.price_batch_stacked_lr_richardson(
                            cp, S, K, r, T, sig, q,
                            nsteps=ns, exercise="american",
                            use_adaptive=False, use_truncation=True,
                            use_lpt=True, use_ftz_daz=True, fuse_k=4,
                            parallel=p, num_threads=t, schedule="dynamic", chunk_size=16,
                        ),
                    ),
                    (
                        "A5_alt_K4_no_OTM",
                        lambda ns=nsteps, p=par, t=nt: v14.price_batch_stacked_lr_richardson(
                            cp, S, K, r, T, sig, q,
                            nsteps=ns, exercise="american",
                            use_adaptive=False, use_truncation=False,
                            use_lpt=True, use_ftz_daz=True, fuse_k=4,
                            parallel=p, num_threads=t, schedule="dynamic", chunk_size=16,
                        ),
                    ),
                ]
            )

            b1_ms = None
            for stage_name, fn in stages:
                med, iqr, _, pred = time_median_with_stability(fn, repeats=repeats)
                rec = format_timing_record(
                    stage_name, n, med, iqr, pred, ref, cp,
                    extra={"nsteps": int(nsteps), "num_threads": int(nt), "stage": stage_name},
                )
                if stage_name.startswith("B1_"):
                    b1_ms = rec["elapsed_ms"]
                if b1_ms is not None and rec["elapsed_ms"] > 0.0:
                    rec["speedup_vs_B1"] = float(b1_ms / rec["elapsed_ms"])
                else:
                    rec["speedup_vs_B1"] = None
                recs.append(rec)
        results[key] = recs
    return results


def run_adaptive_leave_one_out(
    arrays: tuple,
    ref: np.ndarray,
    repeats: int,
) -> dict:
    """Experiment 3: Adaptive Leave-One-Out Interference Audit."""
    cp, S, K, r, T, sig, q = arrays
    n = len(S)
    results: dict[str, list[dict]] = {}

    variants = [
        ("full_v14", dict()),
        ("minus_OTM", dict(use_truncation=False)),
        ("minus_K4_fusion", dict(fuse_k=1)),
        ("minus_LPT", dict(use_lpt=False)),
        ("minus_FTZ_DAZ", dict(use_ftz_daz=False)),
        ("minus_PP_plateau_fb", dict(pp_plateau_fallback=False)),
        ("minus_analytic_sc", dict(use_analytic_short_circuit=False)),
    ]

    for nt in (14, 1):
        par = nt > 1
        key = f"threads_{nt}"
        recs: list[dict] = []
        for tol in LOO_TOL_LIST:
            full_ms = None
            for name, overrides in variants:
                kw = dict(
                    tol=tol,
                    tol_mode="l2",
                    exercise="american",
                    use_adaptive=True,
                    use_truncation=True,
                    use_lpt=True,
                    use_ftz_daz=True,
                    fuse_k=4,
                    pp_plateau_fallback=True,
                    use_analytic_short_circuit=True,
                    parallel=par,
                    num_threads=nt,
                    schedule="dynamic",
                    chunk_size=0,
                )
                kw.update(overrides)
                med, iqr, _, pred = time_median_with_stability(
                    lambda k=kw: v14.price_batch_stacked_lr_richardson(
                        cp, S, K, r, T, sig, q, **k
                    ),
                    repeats=repeats,
                )
                rec = format_timing_record(
                    name, n, med, iqr, pred, ref, cp,
                    extra={"tol": float(tol), "num_threads": int(nt), "variant": name},
                )
                if name == "full_v14":
                    full_ms = rec["elapsed_ms"]
                rec["slowdown_vs_full_v14"] = (
                    float(rec["elapsed_ms"] / full_ms)
                    if full_ms is not None and full_ms > 0.0
                    else 1.0
                )
                recs.append(rec)
        results[key] = recs
    return results


def run_thread_and_schedule_sweep(
    arrays: tuple,
    ref: np.ndarray,
    repeats: int,
) -> dict:
    """Experiment 4: Meteor Lake WSL2 Thread-Count, Schedule, and Chunk-Size Sweep."""
    cp, S, K, r, T, sig, q = arrays
    n = len(S)

    thread_sweep_adaptive: list[dict] = []
    thread_sweep_fixed: list[dict] = []
    for nt in THREAD_SWEEP_LIST:
        par = nt > 1
        med_a, iqr_a, _, pred_a = time_median_with_stability(
            lambda t=nt, p=par: v14.price_batch_stacked_lr_richardson(
                cp, S, K, r, T, sig, q,
                tol=1e-4, exercise="american", use_adaptive=True,
                parallel=p, num_threads=t, schedule="dynamic", chunk_size=0,
            ),
            repeats=repeats,
        )
        thread_sweep_adaptive.append(
            format_timing_record(
                f"adaptive_T{nt}", n, med_a, iqr_a, pred_a, ref, cp,
                extra={"num_threads": int(nt), "mode": "adaptive_tol1e-4"},
            )
        )

        med_f, iqr_f, _, pred_f = time_median_with_stability(
            lambda t=nt, p=par: v14.price_batch_stacked_lr_richardson(
                cp, S, K, r, T, sig, q,
                nsteps=201, exercise="american", use_adaptive=False,
                parallel=p, num_threads=t, schedule="dynamic", chunk_size=0,
            ),
            repeats=repeats,
        )
        thread_sweep_fixed.append(
            format_timing_record(
                f"fixed_N201_T{nt}", n, med_f, iqr_f, pred_f, ref, cp,
                extra={"num_threads": int(nt), "mode": "fixed_N201"},
            )
        )

    schedule_grid_adaptive: list[dict] = []
    schedule_grid_fixed: list[dict] = []
    for sched in SCHEDULE_LIST:
        for csz in CHUNK_SIZE_LIST:
            med_a, iqr_a, _, pred_a = time_median_with_stability(
                lambda sc=sched, cs=csz: v14.price_batch_stacked_lr_richardson(
                    cp, S, K, r, T, sig, q,
                    tol=1e-4, exercise="american", use_adaptive=True,
                    parallel=True, num_threads=14, schedule=sc, chunk_size=cs,
                ),
                repeats=repeats,
            )
            schedule_grid_adaptive.append(
                format_timing_record(
                    f"adaptive_{sched}_c{csz}", n, med_a, iqr_a, pred_a, ref, cp,
                    extra={"schedule": sched, "chunk_size": int(csz), "num_threads": 14},
                )
            )

            med_f, iqr_f, _, pred_f = time_median_with_stability(
                lambda sc=sched, cs=csz: v14.price_batch_stacked_lr_richardson(
                    cp, S, K, r, T, sig, q,
                    nsteps=201, exercise="american", use_adaptive=False,
                    parallel=True, num_threads=14, schedule=sc, chunk_size=cs,
                ),
                repeats=repeats,
            )
            schedule_grid_fixed.append(
                format_timing_record(
                    f"fixed_N201_{sched}_c{csz}", n, med_f, iqr_f, pred_f, ref, cp,
                    extra={"schedule": sched, "chunk_size": int(csz), "num_threads": 14},
                )
            )

    return {
        "thread_sweep_adaptive": thread_sweep_adaptive,
        "thread_sweep_fixed_N201": thread_sweep_fixed,
        "schedule_grid_adaptive_14T": schedule_grid_adaptive,
        "schedule_grid_fixed_N201_14T": schedule_grid_fixed,
    }


def count_fma_instructions(so_pattern: str) -> dict:
    """Inspect compiled shared object with objdump -d and count FMA instructions."""
    objdump_bin = shutil.which("objdump")
    matches = sorted(ROOT.glob(so_pattern))
    if objdump_bin is None or not matches:
        return {"so_file": None, "all_fma": None, "packed_pd_fma": None, "scalar_sd_fma": None}
    so_path = matches[0]
    proc = subprocess.run(
        [objdump_bin, "-d", str(so_path)],
        capture_output=True,
        text=True,
        check=True,
    )
    all_fma = re.findall(r"\b(?:vfmadd|vfmsub|vfnmadd|vfnmsub)\w*\b", proc.stdout)
    pd_fma = re.findall(r"\b(?:vfmadd|vfmsub|vfnmadd|vfnmsub)\w*pd\b", proc.stdout)
    sd_fma = re.findall(r"\b(?:vfmadd|vfmsub|vfnmadd|vfnmsub)\w*sd\b", proc.stdout)
    return {
        "so_file": so_path.name,
        "all_fma": len(all_fma),
        "packed_pd_fma": len(pd_fma),
        "scalar_sd_fma": len(sd_fma),
    }


def run_telemetry_and_codegen_audit(
    base_arrays: tuple,
    hdiv_arrays: tuple,
) -> dict:
    """Experiment 5: Codegen FMA counts, MXCSR lifecycle, LPT buckets, and stacked telemetry."""
    runtime_info = v14.v14_runtime_info()
    v14_fma = count_fma_instructions("v14_lr_stacked_all*.so")
    v09_fma = count_fma_instructions("v09_batch_parallel_lr*.so")

    mxcsr_probes: dict[str, dict] = {}
    has_mxcsr = bool(runtime_info["has_mxcsr"])
    all_mxcsr_ok = True
    for nt in (0, 1, 4, 12, 14):
        probe = v14.probe_mxcsr_lifecycle(num_threads=nt, use_ftz_daz=True)
        actual = int(probe["actual_threads"])
        host_ok = probe["host_before"] == probe["host_after"]
        during_ok = (
            all((val & 0x8040) == 0x8040 for val in probe["worker_during"])
            if has_mxcsr
            else True
        )
        restore_ok = all(
            probe["worker_after"][t] == probe["worker_before"][t] for t in range(actual)
        )
        ok = host_ok and during_ok and restore_ok and actual >= 1
        if not ok:
            all_mxcsr_ok = False
        mxcsr_probes[f"nt_{nt}"] = {
            "requested_threads": int(probe["requested_threads"]),
            "actual_threads": actual,
            "host_preserved": host_ok,
            "all_workers_ftz_daz_active": during_ok,
            "all_workers_restored": restore_ok,
            "passed": ok,
        }

    host_subnormal_intact = float(np.ldexp(np.float64(1.0), -1074)) > 0.0

    chains_audit: dict[str, dict] = {}
    for chain_name, arrays in (("base", base_arrays), ("high_div", hdiv_arrays)):
        lpt_ad = v14.inspect_lpt_buckets(*arrays, use_adaptive=True)
        lpt_fx = v14.inspect_lpt_buckets(*arrays, nsteps=201, use_adaptive=False)
        tel_ad = v14.batch_stacked_telemetry(
            *arrays, tol=1e-4, use_adaptive=True, use_truncation=True, fuse_k=4
        )
        tel_fx = v14.batch_stacked_telemetry(
            *arrays, nsteps=201, use_adaptive=False, use_truncation=True, fuse_k=4
        )
        fb = v14.count_lr_fallbacks(*arrays, nsteps=51)
        chains_audit[chain_name] = {
            "lpt_adaptive_16_counts": lpt_ad["bucket_counts"],
            "lpt_fixed_8_counts": lpt_fx["bucket_counts"],
            "telemetry_adaptive_tol_1e4": tel_ad,
            "telemetry_fixed_N201": tel_fx,
            "lr_fallbacks_N51": fb,
        }

    return {
        "runtime_info": runtime_info,
        "codegen_fma": {"v14": v14_fma, "v09": v09_fma},
        "mxcsr_lifecycle": {
            "all_passed": all_mxcsr_ok,
            "host_subnormal_intact": host_subnormal_intact,
            "probes": mxcsr_probes,
        },
        "chains": chains_audit,
    }


def write_summary_csvs(payload: dict, out_dir: Path) -> None:
    """Save clean CSV summaries for Pareto frontier and ablation waterfall."""
    pareto_rows: list[dict] = []
    for chain_name in ("base", "high_div"):
        p_data = payload["experiments"]["pareto"][chain_name]
        for series_key in ("v09_default", "v09_tuned_14T", "v14_l2", "v14_uniform"):
            for rec in p_data[series_key]:
                pareto_rows.append(
                    {
                        "chain": chain_name,
                        "series": series_key,
                        "label": rec["label"],
                        "nsteps": rec.get("nsteps", ""),
                        "tol": rec.get("tol", ""),
                        "elapsed_ms": rec["elapsed_ms"],
                        "iqr_over_median": rec["iqr_over_median"],
                        "us_per_opt": rec["us_per_opt"],
                        "opts_per_s": rec["opts_per_s"],
                        "rms_error": rec["rms_error"],
                        "max_abs_error": rec["max_abs_error"],
                        "effective_n": rec.get("effective_n", ""),
                    }
                )
    if pareto_rows:
        with (out_dir / "step14_pareto_summary.csv").open("w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=list(pareto_rows[0].keys()))
            writer.writeheader()
            writer.writerows(pareto_rows)

    wf_rows: list[dict] = []
    for chain_name in ("base", "high_div"):
        wf_data = payload["experiments"]["fixed_n_waterfall"][chain_name]
        for thread_key, recs in wf_data.items():
            for rec in recs:
                wf_rows.append(
                    {
                        "chain": chain_name,
                        "thread_group": thread_key,
                        "nsteps": rec["nsteps"],
                        "stage": rec["stage"],
                        "elapsed_ms": rec["elapsed_ms"],
                        "speedup_vs_B1": rec["speedup_vs_B1"],
                        "rms_error": rec["rms_error"],
                        "max_abs_error": rec["max_abs_error"],
                    }
                )
    if wf_rows:
        with (out_dir / "step14_waterfall_summary.csv").open(
            "w", newline="", encoding="utf-8"
        ) as fh:
            writer = csv.DictWriter(fh, fieldnames=list(wf_rows[0].keys()))
            writer.writeheader()
            writer.writerows(wf_rows)


def render_pareto_plot(payload: dict, out_dir: Path) -> None:
    """Render Wall-Clock Time vs. RMSE Pareto chart strictly inside out_dir."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2), sharey=True)
    for ax, (chain_name, title) in zip(
        axes,
        (("base", "SPY Base Chain (q = 0.013, n = 8,169)"), ("high_div", "SPY High-Div Chain (q = 0.050, n = 8,169)")),
    ):
        p_data = payload["experiments"]["pareto"][chain_name]
        series_styles = [
            ("v09_default", "v09 Default (22T guided)", "o--", "#8c8c8c"),
            ("v09_tuned_14T", "v09 Tuned (14T dynamic)", "s-", "#1f77b4"),
            ("v14_uniform", "v14 Stacked (uniform)", "^-", "#ff7f0e"),
            ("v14_l2", "v14 Stacked (L2 optimal)", "D-", "#2ca02c"),
        ]
        for key, label, fmt, color in series_styles:
            recs = p_data[key]
            xs = [r["elapsed_ms"] for r in recs]
            ys = [r["rms_error"] for r in recs]
            ax.loglog(xs, ys, fmt, color=color, label=label, linewidth=2.0, markersize=5.5)

        for tol_line in (1e-3, 1e-4):
            ax.axhline(tol_line, color="#cc0000", linestyle=":", linewidth=1.0, alpha=0.6)
        ax.set_title(title)
        ax.set_xlabel("Wall-Clock Time (ms, median of 7 runs)")
        ax.grid(True, which="both", alpha=0.3)
        ax.legend(fontsize=8.5, loc="upper right")

    axes[0].set_ylabel("Chain RMSE vs. Frozen PDE Reference ($)")
    fig.suptitle("Step 14 Combined Stacked Engine (v14) vs. v09 Pareto Frontier", fontsize=12.5)
    fig.tight_layout()
    fig.savefig(out_dir / "step14_pareto_frontier.png", dpi=160)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=DEFAULT_OUT_DIR,
        help="Output directory strictly outside faster-binomial-trees/",
    )
    parser.add_argument(
        "--repeats",
        type=int,
        default=7,
        help="Number of timed repetitions per configuration (default: 7)",
    )
    parser.add_argument(
        "--no-plots",
        action="store_true",
        help="Skip rendering matplotlib PNG plots",
    )
    args = parser.parse_args()

    if args.repeats < 1:
        raise ValueError(f"--repeats must be >= 1, got {args.repeats}")

    out_dir = validate_out_dir_outside_repo(args.out_dir)

    base_df = pd.read_parquet(PROC_DIR / "benchmark_chain.parquet")
    hdiv_df = pd.read_parquet(PROC_DIR / "benchmark_chain_high_div.parquet")
    base_arrays = prepare_arrays(base_df)
    hdiv_arrays = prepare_arrays(hdiv_df)
    base_ref = np.ascontiguousarray(base_df["ref_price"].to_numpy(dtype=np.float64))
    hdiv_ref = np.ascontiguousarray(hdiv_df["ref_price"].to_numpy(dtype=np.float64))

    payload = {
        "metadata": {
            "step": "step14",
            "module": "v14_lr_stacked_all",
            "repeats": int(args.repeats),
            "n_base": int(len(base_ref)),
            "n_high_div": int(len(hdiv_ref)),
            "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        },
        "experiments": {
            "pareto": {
                "base": run_pareto_experiment(base_arrays, base_ref, args.repeats),
                "high_div": run_pareto_experiment(hdiv_arrays, hdiv_ref, args.repeats),
            },
            "fixed_n_waterfall": {
                "base": run_fixed_n_waterfall(base_arrays, base_ref, args.repeats),
                "high_div": run_fixed_n_waterfall(hdiv_arrays, hdiv_ref, args.repeats),
            },
            "adaptive_leave_one_out": {
                "base": run_adaptive_leave_one_out(base_arrays, base_ref, args.repeats),
                "high_div": run_adaptive_leave_one_out(hdiv_arrays, hdiv_ref, args.repeats),
            },
            "thread_and_schedule_sweep": {
                "base": run_thread_and_schedule_sweep(base_arrays, base_ref, args.repeats),
                "high_div": run_thread_and_schedule_sweep(hdiv_arrays, hdiv_ref, args.repeats),
            },
            "telemetry_and_codegen": run_telemetry_and_codegen_audit(base_arrays, hdiv_arrays),
        },
    }

    json_path = out_dir / "step14_stacked_benchmark.json"
    json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    write_summary_csvs(payload, out_dir)
    if not args.no_plots:
        render_pareto_plot(payload, out_dir)

    print(f"Saved Step 14 benchmark results to {json_path}")


if __name__ == "__main__":
    main()
