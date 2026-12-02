"""Step 10 benchmark: Per-Contract Adaptive N on Parallel Leisen-Reimer + Richardson (v10).

Evaluates v10_lr_adaptive_n against the Step 8/9 Pareto champion v09_batch_parallel_lr
(price_batch_parallel_lr_richardson) across both 8,169-contract SPY datasets:
  - data/processed/benchmark_chain.parquet (q = 0.013)
  - data/processed/benchmark_chain_high_div.parquet (q = 0.050)

Four structured benchmark experiments:
  1. Wall-Clock Time vs. RMSE Pareto Sweep (v10 vs. v09_parallel_lr_richardson)
     at matched num_threads=12 (plus num_threads=8 for Step 9 continuity), with
     exact unextrapolated Time-to-Tolerance tables at RMSE <= 1e-2, 1e-3, 1e-4, 5e-5.
  2. Component Ablation Matrix (A through G) at tol = 1e-3 and tol = 1e-4.
  3. OpenMP Thread-Count & Schedule Sweep across [1, 6, 8, 10, 12, 14, 16, 22] threads,
     schedules in ("dynamic", "guided", "static"), and sort_by_cost in (False, True).
  4. Work Telemetry & n_used Distribution Report (per-rung contract counts, compute share,
     mean vs. effective N, short-circuit and PP-plateau fallback counts).

Measurement hygiene:
  - Contiguous float64/int8 arrays prepared strictly outside timed loops
  - 1 untimed warmup call per configuration
  - Median of 5 timed repetitions via time.perf_counter() with GC paused during timing
  - Reports median ms, IQR/median stability ratio, throughput (opts/sec), latency (us/opt)
  - Output JSON saved outside faster-binomial-trees/ under results/step10/
"""

import argparse
import gc
import json
import math
import os
from pathlib import Path
import statistics
import sys
import time
from typing import Callable

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent.parent
PROJECT_ROOT = ROOT.parent
PROC_DIR = PROJECT_ROOT / "data" / "processed"
DEFAULT_OUT_JSON = PROJECT_ROOT / "results" / "step10" / "step10_adaptive_n_benchmark.json"

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'engines'))

from scripts.data.accuracy_metrics import compute_error_metrics  # noqa: E402
import v09_batch_parallel_lr as v09  # noqa: E402
import v10_lr_adaptive_n as v10  # noqa: E402

V09_N_GRID = (15, 31, 63, 101, 127, 201, 255, 501, 511, 1001, 1023, 2001, 2047)
V10_TOL_GRID = (5e-2, 2e-2, 1e-2, 5e-3, 2e-3, 1e-3, 5e-4, 2e-4, 1e-4, 5e-5, 2e-5)
RMSE_TARGETS = (1e-2, 1e-3, 1e-4, 5e-5)
THREAD_SWEEP = (1, 6, 8, 10, 12, 14, 16, 22)
SCHEDULES = ("dynamic", "guided", "static")
ABLATION_TOLS = (1e-3, 1e-4)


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


def time_with_stats(
    fn: Callable[[], np.ndarray],
    repeats: int = 5,
    warmup: int = 1,
) -> tuple[float, float, list[float], np.ndarray]:
    """Run warmup calls, then return (median_s, iqr_over_median, raw_times_s, last_result)."""
    res = None
    for _ in range(warmup):
        res = fn()

    times: list[float] = []
    was_gc = gc.isenabled()
    gc.disable()
    try:
        for _ in range(repeats):
            t0 = time.perf_counter()
            res = fn()
            times.append(time.perf_counter() - t0)
    finally:
        if was_gc:
            gc.enable()

    med_s = float(statistics.median(times))
    q25, q75 = np.percentile(times, [25.0, 75.0])
    iqr_ratio = float((q75 - q25) / med_s) if med_s > 0.0 else 0.0
    return med_s, iqr_ratio, times, np.asarray(res, dtype=np.float64)


def compute_rung_work_share(n_used_hist: dict[int, int], n_min: int = 7, n_max: int = 2047) -> dict:
    """Compute per-rung contract counts and exact share of total cumulative ladder work."""
    rung_rows: list[dict] = []
    total_work = 0.0
    total_contracts = sum(int(v) for v in n_used_hist.values())

    per_rung_work: dict[int, float] = {}
    for n_u, cnt in sorted(n_used_hist.items()):
        n_u_int = int(n_u)
        cnt_int = int(cnt)
        if n_u_int <= 0:
            w_opt = 0.0
        else:
            w_opt = 0.0
            n_step = n_min
            while True:
                w_opt += float(n_step * n_step)
                if n_step >= n_u_int:
                    break
                n_next = 2 * n_step + 1
                n_step = n_max if n_next > n_max else n_next
        w_rung = w_opt * float(cnt_int)
        per_rung_work[n_u_int] = w_rung
        total_work += w_rung

    for n_u_int, w_rung in sorted(per_rung_work.items()):
        cnt_int = int(n_used_hist[n_u_int])
        rung_rows.append(
            {
                "n_used": n_u_int,
                "count": cnt_int,
                "contract_share_pct": (100.0 * cnt_int / total_contracts) if total_contracts > 0 else 0.0,
                "work_units": w_rung,
                "work_share_pct": (100.0 * w_rung / total_work) if total_work > 0.0 else 0.0,
            }
        )

    return {
        "total_contracts": total_contracts,
        "total_work_units": total_work,
        "rungs": rung_rows,
    }


def extract_time_to_tolerance(
    records: list[dict],
    targets: tuple[float, ...] = RMSE_TARGETS,
    param_key: str = "tol",
) -> dict[str, dict]:
    """Extract fastest unextrapolated configuration achieving rms_error <= target."""
    out: dict[str, dict] = {}
    for target in targets:
        t_key = f"{target:.0e}"
        eligible = [
            rec for rec in records
            if rec.get("rms_error") is not None
            and math.isfinite(float(rec["rms_error"]))
            and float(rec["rms_error"]) <= target
        ]
        if eligible:
            best = min(eligible, key=lambda r: float(r["elapsed_ms"]))
            out[t_key] = {
                "status": "reached",
                param_key: best[param_key],
                "elapsed_ms": float(best["elapsed_ms"]),
                "us_per_opt": float(best["us_per_opt"]),
                "opts_per_s": float(best["opts_per_s"]),
                "rms_error": float(best["rms_error"]),
                "max_abs_error": float(best["max_abs_error"]),
                "p99_abs_error": float(best["p99_abs_error"]),
                "effective_n": float(best["effective_n"]) if "effective_n" in best else None,
            }
        else:
            best_err = min(
                records,
                key=lambda r: float(r["rms_error"]) if math.isfinite(float(r["rms_error"])) else float("inf"),
            )
            out[t_key] = {
                "status": "not_reached_in_grid",
                param_key: None,
                "elapsed_ms": None,
                "best_param": best_err[param_key],
                "best_rms_error": float(best_err["rms_error"]),
                "best_elapsed_ms": float(best_err["elapsed_ms"]),
            }
    return out


def _serialize_stats_summary(stats: dict, n_min: int = 7, n_max: int = 2047) -> dict:
    """Convert v10 return_stats dict to JSON-serializable summary (omitting raw per-row arrays)."""
    hist = {str(int(k)): int(v) for k, v in sorted(stats["n_used_histogram"].items())}
    hist_int = {int(k): int(v) for k, v in stats["n_used_histogram"].items()}
    return {
        "n_used_histogram": hist,
        "reason_counts": {str(k): int(v) for k, v in stats["reason_counts"].items()},
        "mean_n_used": float(stats["mean_n_used"]),
        "mean_n_tree": float(stats["mean_n_tree"]),
        "total_work_units": float(stats["total_work_units"]),
        "effective_n": float(stats["effective_n"]),
        "n_hit_nmax": int(stats["n_hit_nmax"]),
        "n_pp_plateau_fallbacks": int(stats["n_pp_plateau_fallbacks"]),
        "rung_work_share": compute_rung_work_share(hist_int, n_min=n_min, n_max=n_max),
    }


def _eval_v10_config(
    arrays: tuple,
    ref_prices: np.ndarray,
    repeats: int,
    **kwargs,
) -> tuple[dict, dict]:
    """Time a v10 configuration (with return_stats=False), score accuracy, then collect stats."""
    n_opts = len(arrays[1])
    callput = arrays[0]

    hot_kwargs = dict(kwargs)
    hot_kwargs["return_stats"] = False

    med_s, iqr_ratio, _, prices = time_with_stats(
        lambda: v10.price_batch_adaptive_lr_richardson(*arrays, **hot_kwargs),
        repeats=repeats,
    )
    metrics = compute_error_metrics(prices, ref_prices, callput=callput)
    if metrics["n_nan_or_inf"] != 0:
        raise RuntimeError(f"v10 produced {metrics['n_nan_or_inf']} NaN/Inf values for kwargs={kwargs}")

    stat_kwargs = dict(kwargs)
    stat_kwargs["return_stats"] = True
    _, stats = v10.price_batch_adaptive_lr_richardson(*arrays, **stat_kwargs)
    stats_summary = _serialize_stats_summary(
        stats,
        n_min=int(kwargs.get("n_min", 7)),
        n_max=int(kwargs.get("n_max", 2047)),
    )

    rec = {
        "elapsed_ms": 1e3 * med_s,
        "iqr_over_median": iqr_ratio,
        "us_per_opt": 1e6 * med_s / n_opts,
        "opts_per_s": n_opts / med_s,
        "rms_error": float(metrics["rms_error"]),
        "max_abs_error": float(metrics["max_abs_error"]),
        "p99_abs_error": float(metrics["p99_abs_error"]),
        "mae": float(metrics["mae"]),
        "call_rms_error": float(metrics["calls"]["rms_error"]),
        "put_rms_error": float(metrics["puts"]["rms_error"]),
        "effective_n": stats_summary["effective_n"],
        "mean_n_used": stats_summary["mean_n_used"],
        "mean_n_tree": stats_summary["mean_n_tree"],
        "total_work_units": stats_summary["total_work_units"],
        "n_hit_nmax": stats_summary["n_hit_nmax"],
        "n_pp_plateau_fallbacks": stats_summary["n_pp_plateau_fallbacks"],
        "n_used_histogram": stats_summary["n_used_histogram"],
        "reason_counts": stats_summary["reason_counts"],
    }
    return rec, stats_summary


def run_pareto_sweep(
    ds_label: str,
    arrays: tuple,
    ref_prices: np.ndarray,
    num_threads: int,
    repeats: int,
) -> dict:
    """Experiment 1: Wall-Clock Time vs. RMSE Pareto sweep for v09 vs v10."""
    n_opts = len(arrays[1])
    callput = arrays[0]

    print(f"\n=== Experiment 1: Pareto Sweep on {ds_label} (n={n_opts:,}, threads={num_threads}) ===")

    # 1a. v09 fixed-N baseline
    v09_records: list[dict] = []
    print("\n  [v09_parallel_lr_richardson (schedule='guided')]")
    print(
        f"  {'N':>5s} | {'Time ms':>8s} | {'IQR/Med':>7s} | {'us/opt':>7s} | "
        f"{'Opts/sec':>11s} | {'RMS err':>10s} | {'Max|Err|':>10s} | {'P99|Err|':>10s}"
    )
    print("  " + "-" * 86)
    for nsteps in V09_N_GRID:
        med_s, iqr_ratio, _, prices = time_with_stats(
            lambda n=nsteps: v09.price_batch_parallel_lr_richardson(
                *arrays,
                nsteps=n,
                exercise="american",
                use_boundary=True,
                parallel=True,
                num_threads=num_threads,
                schedule="guided",
            ),
            repeats=repeats,
        )
        metrics = compute_error_metrics(prices, ref_prices, callput=callput)
        if metrics["n_nan_or_inf"] != 0:
            raise RuntimeError(f"v09 N={nsteps} produced NaN/Inf on {ds_label}")
        n_half = ((nsteps - 2) // 2) | 1
        work_per_opt = float(nsteps * nsteps + n_half * n_half)
        eff_n = math.sqrt(work_per_opt / 1.25)
        rec = {
            "nsteps": int(nsteps),
            "n_half": int(n_half),
            "elapsed_ms": 1e3 * med_s,
            "iqr_over_median": iqr_ratio,
            "us_per_opt": 1e6 * med_s / n_opts,
            "opts_per_s": n_opts / med_s,
            "rms_error": float(metrics["rms_error"]),
            "max_abs_error": float(metrics["max_abs_error"]),
            "p99_abs_error": float(metrics["p99_abs_error"]),
            "mae": float(metrics["mae"]),
            "call_rms_error": float(metrics["calls"]["rms_error"]),
            "put_rms_error": float(metrics["puts"]["rms_error"]),
            "total_work_units": work_per_opt * float(n_opts),
            "effective_n": eff_n,
        }
        v09_records.append(rec)
        print(
            f"  {nsteps:5d} | {rec['elapsed_ms']:8.2f} | {iqr_ratio:7.3f} | "
            f"{rec['us_per_opt']:7.2f} | {rec['opts_per_s']:11,.0f} | "
            f"{rec['rms_error']:10.3e} | {rec['max_abs_error']:10.3e} | "
            f"{rec['p99_abs_error']:10.3e}"
        )

    # 1b. v10 sweeps: default l2 (pp_plateau_fallback=True), pure LR l2 (pp_plateau_fallback=False),
    # and uniform (pp_plateau_fallback=True)
    v10_sweeps: dict[str, list[dict]] = {}
    sweep_specs = [
        ("v10_l2_default", dict(tol_mode="l2", pp_plateau_fallback=True)),
        ("v10_l2_pure_lr", dict(tol_mode="l2", pp_plateau_fallback=False)),
        ("v10_uniform_default", dict(tol_mode="uniform", pp_plateau_fallback=True)),
    ]

    for label, extra_kw in sweep_specs:
        print(f"\n  [{label} (schedule='dynamic', chunksize=4, sort_by_cost=True)]")
        print(
            f"  {'tol':>8s} | {'Time ms':>8s} | {'IQR/Med':>7s} | {'us/opt':>7s} | "
            f"{'Eff N':>6s} | {'RMS err':>10s} | {'Max|Err|':>10s} | {'P99|Err|':>10s} | {'HitMax':>6s}"
        )
        print("  " + "-" * 95)
        recs: list[dict] = []
        for tol in V10_TOL_GRID:
            rec, _ = _eval_v10_config(
                arrays,
                ref_prices,
                repeats=repeats,
                tol=tol,
                exercise="american",
                num_threads=num_threads,
                parallel=True,
                schedule="dynamic",
                chunksize=4,
                sort_by_cost=True,
                **extra_kw,
            )
            rec["tol"] = float(tol)
            recs.append(rec)
            print(
                f"  {tol:8.1e} | {rec['elapsed_ms']:8.2f} | {rec['iqr_over_median']:7.3f} | "
                f"{rec['us_per_opt']:7.2f} | {rec['effective_n']:6.1f} | "
                f"{rec['rms_error']:10.3e} | {rec['max_abs_error']:10.3e} | "
                f"{rec['p99_abs_error']:10.3e} | {rec['n_hit_nmax']:6d}"
            )
        v10_sweeps[label] = recs

    ttt = {
        "v09_parallel_lr_richardson": extract_time_to_tolerance(v09_records, param_key="nsteps"),
    }
    for label, recs in v10_sweeps.items():
        ttt[label] = extract_time_to_tolerance(recs, param_key="tol")

    return {
        "num_threads": int(num_threads),
        "v09_parallel_lr_richardson": v09_records,
        "v10_sweeps": v10_sweeps,
        "time_to_tolerance": ttt,
    }


def run_ablation_matrix(
    ds_label: str,
    arrays: tuple,
    ref_prices: np.ndarray,
    v09_records: list[dict],
    num_threads: int,
    repeats: int,
) -> dict:
    """Experiment 2: Component Ablation Matrix (A through G) at tol = 1e-3 and 1e-4."""
    print(f"\n=== Experiment 2: Component Ablation Matrix on {ds_label} (threads={num_threads}) ===")
    ablation_out: dict[str, dict] = {}

    for tol in ABLATION_TOLS:
        t_key = f"{tol:.0e}"
        print(f"\n  [Target tol = {t_key}]")
        print(
            f"  {'Variant':42s} | {'Time ms':>8s} | {'Eff N':>6s} | "
            f"{'RMS err':>10s} | {'Max|Err|':>10s} | {'PP FB':>5s}"
        )
        print("  " + "-" * 96)

        variants = [
            (
                "B_pure_adaptive_uniform_unsorted",
                dict(
                    tol=tol,
                    tol_mode="uniform",
                    use_analytic_short_circuit=False,
                    use_root_cont_guard=True,
                    pp_plateau_fallback=False,
                    sort_by_cost=False,
                    schedule="guided",
                ),
            ),
            (
                "C_plus_l2_allocation",
                dict(
                    tol=tol,
                    tol_mode="l2",
                    use_analytic_short_circuit=False,
                    use_root_cont_guard=True,
                    pp_plateau_fallback=False,
                    sort_by_cost=False,
                    schedule="guided",
                ),
            ),
            (
                "D_plus_analytic_short_circuits",
                dict(
                    tol=tol,
                    tol_mode="l2",
                    use_analytic_short_circuit=True,
                    use_root_cont_guard=True,
                    pp_plateau_fallback=False,
                    sort_by_cost=False,
                    schedule="guided",
                ),
            ),
            (
                "E1_plus_lpt_dynamic_c4",
                dict(
                    tol=tol,
                    tol_mode="l2",
                    use_analytic_short_circuit=True,
                    use_root_cont_guard=True,
                    pp_plateau_fallback=False,
                    sort_by_cost=True,
                    schedule="dynamic",
                    chunksize=4,
                ),
            ),
            (
                "E2_plus_lpt_guided",
                dict(
                    tol=tol,
                    tol_mode="l2",
                    use_analytic_short_circuit=True,
                    use_root_cont_guard=True,
                    pp_plateau_fallback=False,
                    sort_by_cost=True,
                    schedule="guided",
                ),
            ),
            (
                "E3_plus_lpt_static",
                dict(
                    tol=tol,
                    tol_mode="l2",
                    use_analytic_short_circuit=True,
                    use_root_cont_guard=True,
                    pp_plateau_fallback=False,
                    sort_by_cost=True,
                    schedule="static",
                ),
            ),
            (
                "F_full_v10_plus_pp_plateau_fallback",
                dict(
                    tol=tol,
                    tol_mode="l2",
                    use_analytic_short_circuit=True,
                    use_root_cont_guard=True,
                    pp_plateau_fallback=True,
                    sort_by_cost=True,
                    schedule="dynamic",
                    chunksize=4,
                ),
            ),
            (
                "G_root_cont_guard_disabled",
                dict(
                    tol=tol,
                    tol_mode="l2",
                    use_analytic_short_circuit=True,
                    use_root_cont_guard=False,
                    pp_plateau_fallback=True,
                    sort_by_cost=True,
                    schedule="dynamic",
                    chunksize=4,
                ),
            ),
        ]

        # Variant A: closest v09 fixed-N baseline meeting RMSE <= tol (or best in grid)
        eligible_v09 = [r for r in v09_records if r["rms_error"] <= tol]
        if eligible_v09:
            v09_match = min(eligible_v09, key=lambda r: r["elapsed_ms"])
            v09_label = f"A_v09_fixed_N{v09_match['nsteps']}_matched"
        else:
            v09_match = min(v09_records, key=lambda r: r["rms_error"])
            v09_label = f"A_v09_fixed_N{v09_match['nsteps']}_best_in_grid"

        tol_results: dict[str, dict] = {v09_label: dict(v09_match)}
        print(
            f"  {v09_label:42s} | {v09_match['elapsed_ms']:8.2f} | "
            f"{v09_match['effective_n']:6.1f} | {v09_match['rms_error']:10.3e} | "
            f"{v09_match['max_abs_error']:10.3e} | {'0':>5s}"
        )

        for name, kw in variants:
            rec, _ = _eval_v10_config(
                arrays,
                ref_prices,
                repeats=repeats,
                exercise="american",
                parallel=True,
                num_threads=num_threads,
                **kw,
            )
            tol_results[name] = rec
            print(
                f"  {name:42s} | {rec['elapsed_ms']:8.2f} | "
                f"{rec['effective_n']:6.1f} | {rec['rms_error']:10.3e} | "
                f"{rec['max_abs_error']:10.3e} | {rec['n_pp_plateau_fallbacks']:5d}"
            )

        ablation_out[t_key] = tol_results

    return ablation_out


def run_thread_and_schedule_sweep(
    ds_label: str,
    arrays: tuple,
    ref_prices: np.ndarray,
    repeats: int,
    tol: float = 1e-4,
) -> list[dict]:
    """Experiment 3: OpenMP thread-count, schedule, and LPT sort sweep at tol=1e-4."""
    print(f"\n=== Experiment 3: Thread & Schedule Sweep on {ds_label} (tol={tol:.0e}) ===")
    print(
        f"  {'Threads':>7s} | {'Schedule':>8s} | {'LPT Sort':>8s} | "
        f"{'Time ms':>8s} | {'IQR/Med':>7s} | {'us/opt':>7s} | {'Opts/sec':>11s}"
    )
    print("  " + "-" * 72)

    n_opts = len(arrays[1])
    rows: list[dict] = []
    for n_thr in THREAD_SWEEP:
        for sched in SCHEDULES:
            for sort_flag in (False, True):
                med_s, iqr_ratio, _, prices = time_with_stats(
                    lambda nt=n_thr, sc=sched, sf=sort_flag: v10.price_batch_adaptive_lr_richardson(
                        *arrays,
                        tol=tol,
                        exercise="american",
                        tol_mode="l2",
                        sort_by_cost=sf,
                        parallel=(nt > 1),
                        num_threads=nt,
                        schedule=sc,
                        chunksize=4,
                        return_stats=False,
                    ),
                    repeats=repeats,
                )
                if not np.all(np.isfinite(prices)):
                    raise RuntimeError(
                        f"Non-finite price in thread sweep: threads={n_thr}, sched={sched}, sort={sort_flag}"
                    )
                rec = {
                    "num_threads": int(n_thr),
                    "schedule": sched,
                    "sort_by_cost": bool(sort_flag),
                    "elapsed_ms": 1e3 * med_s,
                    "iqr_over_median": iqr_ratio,
                    "us_per_opt": 1e6 * med_s / n_opts,
                    "opts_per_s": n_opts / med_s,
                }
                rows.append(rec)
                print(
                    f"  {n_thr:7d} | {sched:>8s} | {str(sort_flag):>8s} | "
                    f"{rec['elapsed_ms']:8.2f} | {iqr_ratio:7.3f} | "
                    f"{rec['us_per_opt']:7.2f} | {rec['opts_per_s']:11,.0f}"
                )
    return rows


def run_work_telemetry_report(
    ds_label: str,
    arrays: tuple,
    ref_prices: np.ndarray,
    num_threads: int,
    tols: tuple[float, ...] = (1e-2, 1e-3, 1e-4, 5e-5),
) -> dict:
    """Experiment 4: Detailed n_used distribution and compute-share telemetry."""
    print(f"\n=== Experiment 4: Work Telemetry & n_used Distribution on {ds_label} ===")
    report: dict[str, dict] = {}
    for tol in tols:
        t_key = f"{tol:.0e}"
        prices, stats = v10.price_batch_adaptive_lr_richardson(
            *arrays,
            tol=tol,
            exercise="american",
            tol_mode="l2",
            parallel=True,
            num_threads=num_threads,
            return_stats=True,
        )
        metrics = compute_error_metrics(prices, ref_prices, callput=arrays[0])
        summary = _serialize_stats_summary(stats)
        summary["rms_error"] = float(metrics["rms_error"])
        summary["max_abs_error"] = float(metrics["max_abs_error"])
        summary["text_summary"] = v10.adaptive_n_summary(stats)
        report[t_key] = summary

        print(f"\n  [tol = {t_key}] RMSE={metrics['rms_error']:.3e}, {summary['text_summary']}")
        print(f"  {'N_used':>6s} | {'Count':>6s} | {'Rows %':>7s} | {'Work Units':>14s} | {'Work %':>7s}")
        print("  " + "-" * 52)
        for rrow in summary["rung_work_share"]["rungs"]:
            print(
                f"  {rrow['n_used']:6d} | {rrow['count']:6d} | {rrow['contract_share_pct']:6.2f}% | "
                f"{rrow['work_units']:14,.0f} | {rrow['work_share_pct']:6.2f}%"
            )
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--primary-threads",
        type=int,
        default=12,
        help="Primary matched OpenMP thread count for Pareto and ablation experiments (default: 12)",
    )
    parser.add_argument(
        "--secondary-threads",
        type=int,
        default=8,
        help="Secondary matched OpenMP thread count for Step 9 continuity (default: 8; 0 to skip)",
    )
    parser.add_argument(
        "--repeats",
        type=int,
        default=5,
        help="Number of timed repetitions per configuration (default: 5)",
    )
    parser.add_argument(
        "--skip-thread-sweep",
        action="store_true",
        help="Skip Experiment 3 (OpenMP thread & schedule sweep)",
    )
    parser.add_argument(
        "--output-json",
        type=Path,
        default=DEFAULT_OUT_JSON,
        help=f"Output JSON path outside faster-binomial-trees/ (default: {DEFAULT_OUT_JSON})",
    )
    args = parser.parse_args()

    # Safety check: never write results inside faster-binomial-trees/
    resolved_out = args.output_json.resolve()
    if ROOT.resolve() in resolved_out.parents:
        raise ValueError(
            f"Refusing to write benchmark output inside code-only repo {ROOT}: {resolved_out}"
        )

    datasets = [
        ("base_q013", PROC_DIR / "benchmark_chain.parquet"),
        ("high_div_q050", PROC_DIR / "benchmark_chain_high_div.parquet"),
    ]

    all_results: dict = {
        "meta": {
            "primary_threads": int(args.primary_threads),
            "secondary_threads": int(args.secondary_threads),
            "repeats": int(args.repeats),
            "cpu_count": os.cpu_count(),
            "v09_n_grid": list(V09_N_GRID),
            "v10_tol_grid": list(V10_TOL_GRID),
            "rmse_targets": list(RMSE_TARGETS),
        },
        "datasets": {},
    }

    for ds_label, parquet_path in datasets:
        if not parquet_path.exists():
            raise FileNotFoundError(f"Missing dataset: {parquet_path}")
        df = pd.read_parquet(parquet_path)
        arrays = prepare_arrays(df)
        ref_prices = np.ascontiguousarray(df["ref_price"].to_numpy(dtype=np.float64))

        pareto_primary = run_pareto_sweep(
            ds_label, arrays, ref_prices, num_threads=args.primary_threads, repeats=args.repeats
        )

        pareto_secondary = None
        if args.secondary_threads > 0 and args.secondary_threads != args.primary_threads:
            pareto_secondary = run_pareto_sweep(
                ds_label, arrays, ref_prices, num_threads=args.secondary_threads, repeats=args.repeats
            )

        ablation = run_ablation_matrix(
            ds_label,
            arrays,
            ref_prices,
            v09_records=pareto_primary["v09_parallel_lr_richardson"],
            num_threads=args.primary_threads,
            repeats=args.repeats,
        )

        thread_sweep = None
        if not args.skip_thread_sweep:
            thread_sweep = run_thread_and_schedule_sweep(
                ds_label, arrays, ref_prices, repeats=args.repeats, tol=1e-4
            )

        telemetry = run_work_telemetry_report(
            ds_label, arrays, ref_prices, num_threads=args.primary_threads
        )

        all_results["datasets"][ds_label] = {
            "parquet_path": str(parquet_path),
            "n_contracts": int(len(df)),
            "pareto_primary": pareto_primary,
            "pareto_secondary": pareto_secondary,
            "ablation": ablation,
            "thread_sweep": thread_sweep,
            "work_telemetry": telemetry,
        }

    resolved_out.parent.mkdir(parents=True, exist_ok=True)
    resolved_out.write_text(json.dumps(all_results, indent=2), encoding="utf-8")
    print(f"\nSaved Step 10 benchmark results to {resolved_out}")


if __name__ == "__main__":
    main()
