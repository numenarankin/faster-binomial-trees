"""Step 11 benchmark: Chen-Joshi OTM Tolerance Truncation (v11 vs v09).

Evaluates:
  1. Primary Pareto curves (Wall-Clock Time vs RMS Error & Max Abs Error vs
     frozen Step 2 ref_price) on both full 8,169-contract SPY chains:
       - benchmark_chain.parquet (q = 0.013)
       - benchmark_chain_high_div.parquet (q = 0.050)
     Comparing apples-to-apples (identical -O3 -march=native -fno-math-errno
     -ffp-contract=off -fopenmp flags):
       - v09_parallel_lr_richardson (baseline)
       - v11_lr_otm_richardson_zero (otm_eps_mode='zero')
       - v11_lr_otm_richardson_inv_n2 (default: otm_eps_mode='inv_n2', otm_eps=1e-4)
       - v11_lr_otm_richardson_inv_n2_aggr (otm_eps_mode='inv_n2', otm_eps=1e-3)
       - v11_lr_otm_richardson_inv_n3 (otm_eps_mode='inv_n3', otm_eps=1e-2)
       - v11_lr_otm_richardson_fixed_1e4 (negative control: fixed dollar eps=1e-4)
       - v11_lr_otm_richardson_disabled (use_otm=False structural overhead check)
  2. Single-core algorithmic isolation (parallel=False, num_threads=1) across
     N in (51, 201, 501, 1001).
  3. WSL2 Meteor Lake thread-count and OpenMP schedule sweep without guest CPU
     affinity pinning across num_threads in (1, 6, 8, 10, 12, 14, 16, 22) and
     schedule in ('guided', 'dynamic', 'static') at N in (201, 501, 1001).
  4. Telemetry correlation table pairing measured T(v09) / T(v11) with
     1 / node_ratio_vs_v09 from v11.batch_otm_truncation_stats.

Measurement hygiene:
  - Contiguous int8/float64 arrays pre-extracted outside timed loops
  - 1 untimed warmup call per (variant, N, threads) configuration
  - Median (plus min, max, IQR) over repeats=7 timed calls via perf_counter()
    with gc.disable() during timing
  - Strict output-directory guard: raises ValueError if --out-dir resolves
    inside faster-binomial-trees/
"""

import argparse
import csv
import gc
import json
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
DEFAULT_OUT_DIR = PROJECT_ROOT / "results" / "step-11-otm-truncation"

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'engines'))

from scripts.data.accuracy_metrics import compute_error_metrics  # noqa: E402
import v09_batch_parallel_lr as v09  # noqa: E402
import v11_lr_otm_truncated as v11  # noqa: E402

FULL_N_GRID = (11, 15, 21, 25, 31, 51, 101, 201, 501, 1001, 2001)
QUICK_N_GRID = (31, 101, 201, 501)
SINGLE_CORE_N_GRID = (51, 201, 501, 1001)
QUICK_SINGLE_CORE_N_GRID = (51, 201, 501)
SWEEP_N_GRID = (201, 501, 1001)
QUICK_SWEEP_N_GRID = (201, 501)
THREAD_SWEEP = (1, 6, 8, 10, 12, 14, 16, 22)
SCHEDULES = ("guided", "dynamic", "static")
DOLLAR_TOLS = (1e-2, 1e-3, 1e-4)

PARETO_VARIANTS = (
    ("v09_parallel_lr_richardson", "v09", {}),
    (
        "v11_lr_otm_richardson_zero",
        "v11",
        {"use_otm": True, "otm_eps_mode": "zero", "otm_eps": 0.0},
    ),
    (
        "v11_lr_otm_richardson_inv_n2",
        "v11",
        {"use_otm": True, "otm_eps_mode": "inv_n2", "otm_eps": 1e-4},
    ),
    (
        "v11_lr_otm_richardson_inv_n2_aggr",
        "v11",
        {"use_otm": True, "otm_eps_mode": "inv_n2", "otm_eps": 1e-3},
    ),
    (
        "v11_lr_otm_richardson_inv_n3",
        "v11",
        {"use_otm": True, "otm_eps_mode": "inv_n3", "otm_eps": 1e-2},
    ),
    (
        "v11_lr_otm_richardson_fixed_1e4",
        "v11",
        {"use_otm": True, "otm_eps_mode": "fixed", "otm_eps": 1e-4},
    ),
    (
        "v11_lr_otm_richardson_disabled",
        "v11",
        {"use_otm": False, "otm_eps_mode": "inv_n2", "otm_eps": 1e-4},
    ),
)


def validate_out_dir(out_dir: Path) -> Path:
    """Enforce that benchmark outputs are strictly written outside faster-binomial-trees/."""
    resolved = out_dir.resolve()
    repo_root = ROOT.resolve()
    if resolved == repo_root or repo_root in resolved.parents:
        raise ValueError(
            f"--out-dir must resolve strictly outside {repo_root}, got {resolved}"
        )
    return resolved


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


def time_stats(
    fn: Callable[[], np.ndarray],
    repeats: int = 7,
) -> tuple[dict[str, float], np.ndarray]:
    """Run 1 untimed warmup followed by repeats timed calls with gc disabled."""
    _ = fn()
    times_s: list[float] = []
    out = None
    was_gc = gc.isenabled()
    gc.disable()
    try:
        for _ in range(repeats):
            t0 = time.perf_counter()
            out = fn()
            times_s.append(time.perf_counter() - t0)
    finally:
        if was_gc:
            gc.enable()

    times_ms = [1e3 * t for t in times_s]
    q25, q75 = np.percentile(times_ms, [25.0, 75.0])
    stats = {
        "median_ms": float(statistics.median(times_ms)),
        "min_ms": float(min(times_ms)),
        "max_ms": float(max(times_ms)),
        "iqr_ms": float(q75 - q25),
    }
    return stats, np.asarray(out, dtype=np.float64)


def run_variant_call(
    engine: str,
    kwargs: dict,
    arrays: tuple,
    nsteps: int,
    parallel: bool,
    num_threads: int,
    schedule: str,
) -> np.ndarray:
    if engine == "v09":
        return v09.price_batch_parallel_lr_richardson(
            *arrays,
            nsteps=nsteps,
            exercise="american",
            use_boundary=True,
            parallel=parallel,
            num_threads=num_threads,
            schedule=schedule,
        )
    return v11.price_batch_lr_otm_richardson(
        *arrays,
        nsteps=nsteps,
        exercise="american",
        use_boundary=True,
        parallel=parallel,
        num_threads=num_threads,
        schedule=schedule,
        **kwargs,
    )


def compute_tail_max_envelope(records: list[dict], metric_key: str) -> list[float]:
    vals = [float(r[metric_key]) for r in records]
    n = len(vals)
    env = [0.0] * n
    running = -1.0
    for j in range(n - 1, -1, -1):
        v = vals[j]
        if not np.isfinite(v):
            running = float("inf")
        elif v > running:
            running = v
        env[j] = running
    return env


def score_crossings(
    records: list[dict],
    metric_key: str,
    tolerances: tuple[float, ...],
) -> dict[str, dict]:
    ordered = sorted(records, key=lambda r: int(r["nsteps"]))
    if not ordered:
        return {}
    env = compute_tail_max_envelope(ordered, metric_key)
    max_rec = ordered[-1]
    out: dict[str, dict] = {}
    for tol in tolerances:
        tol_key = f"{tol:.0e}"
        crossed = None
        for idx, rec in enumerate(ordered):
            if env[idx] <= tol:
                crossed = {
                    "status": "reached",
                    "n_star": int(rec["nsteps"]),
                    "t_star_ms": float(rec["median_ms"]),
                    "us_per_opt": float(rec["us_per_opt"]),
                    "opts_per_s": float(rec["opts_per_s"]),
                    "achieved_err": float(rec[metric_key]),
                    "tail_max_err": float(env[idx]),
                }
                break
        if crossed is None:
            crossed = {
                "status": "not_reached_in_grid",
                "n_star": None,
                "t_star_ms": None,
                "n_max": int(max_rec["nsteps"]),
                "t_max_ms": float(max_rec["median_ms"]),
                "achieved_err_at_n_max": float(max_rec[metric_key]),
                "tail_max_err_at_n_max": float(env[-1]),
            }
        out[tol_key] = crossed
    return out


def run_pareto_suite(
    ds_label: str,
    arrays: tuple,
    ref_prices: np.ndarray,
    n_grid: tuple[int, ...],
    num_threads: int,
    schedule: str,
    repeats: int,
) -> tuple[dict, list[dict]]:
    """Run all 7 Richardson variants across n_grid and collect telemetry correlation."""
    n_opts = len(arrays[1])
    callput = arrays[0]
    results: dict[str, dict] = {}
    v09_prices_by_n: dict[int, np.ndarray] = {}
    v09_time_by_n: dict[int, float] = {}

    print(
        f"\n  [Primary Pareto Suite: {ds_label} ({n_opts:,} contracts, "
        f"threads={num_threads}, schedule={schedule}, repeats={repeats})]"
    )
    print(
        f"  {'Variant':34s} | {'N':>4s} | {'Med ms':>8s} | {'IQR ms':>6s} | "
        f"{'Spdup':>6s} | {'RMS err':>9s} | {'Max|Err|':>9s} | {'Max|dv09|':>9s} | {'Nodes/09':>8s}"
    )
    print("  " + "-" * 116)

    for var_name, engine, kwargs in PARETO_VARIANTS:
        records: list[dict] = []
        for nsteps in n_grid:
            tstat, prices = time_stats(
                lambda eng=engine, kw=kwargs, n=nsteps: run_variant_call(
                    eng, kw, arrays, n, num_threads > 1, num_threads, schedule
                ),
                repeats=repeats,
            )
            metrics = compute_error_metrics(prices, ref_prices, callput=callput)
            if metrics["n_nan_or_inf"] != 0:
                raise RuntimeError(
                    f"{var_name} N={nsteps} produced NaN/Inf on {ds_label}"
                )

            if engine == "v09":
                v09_prices_by_n[nsteps] = prices
                v09_time_by_n[nsteps] = tstat["median_ms"]
                max_diff_v09 = 0.0
                speedup = 1.0
                node_ratio_v09 = 1.0
                otm_stats = None
            else:
                v09_ref = v09_prices_by_n[nsteps]
                max_diff_v09 = float(np.max(np.abs(prices - v09_ref)))
                t_v09 = v09_time_by_n[nsteps]
                speedup = t_v09 / tstat["median_ms"] if tstat["median_ms"] > 0.0 else float("nan")
                otm_stats = v11.batch_otm_truncation_stats(
                    *arrays,
                    nsteps=nsteps,
                    exercise="american",
                    richardson=True,
                    use_bbs=False,
                    use_boundary=True,
                    **kwargs,
                )
                node_ratio_v09 = float(otm_stats["node_ratio_vs_v09"])

            med_s = 1e-3 * tstat["median_ms"]
            rec = {
                "dataset": ds_label,
                "variant": var_name,
                "nsteps": int(nsteps),
                "num_threads": int(num_threads),
                "schedule": schedule,
                "median_ms": tstat["median_ms"],
                "min_ms": tstat["min_ms"],
                "max_ms": tstat["max_ms"],
                "iqr_ms": tstat["iqr_ms"],
                "us_per_opt": 1e6 * med_s / n_opts,
                "opts_per_s": n_opts / med_s if med_s > 0.0 else float("nan"),
                "speedup_vs_v09": speedup,
                "rms_error": float(metrics["rms_error"]),
                "max_abs_error": float(metrics["max_abs_error"]),
                "mae": float(metrics["mae"]),
                "call_rms_error": float(metrics["calls"]["rms_error"]),
                "put_rms_error": float(metrics["puts"]["rms_error"]),
                "max_abs_diff_vs_v09": max_diff_v09,
                "node_ratio_vs_v09": node_ratio_v09,
                "theoretical_node_speedup": (1.0 / node_ratio_v09) if node_ratio_v09 > 0.0 else None,
            }
            if otm_stats is not None:
                rec["otm_stats"] = otm_stats

            print(
                f"  {var_name:34s} | {nsteps:4d} | {rec['median_ms']:8.3f} | "
                f"{rec['iqr_ms']:6.3f} | {speedup:5.2f}x | {rec['rms_error']:9.2e} | "
                f"{rec['max_abs_error']:9.2e} | {max_diff_v09:9.2e} | {node_ratio_v09:8.3f}"
            )
            records.append(rec)

        results[var_name] = {
            "records": records,
            "dollar_crossings": score_crossings(records, "rms_error", DOLLAR_TOLS),
        }

    # Build telemetry correlation table for default v11_lr_otm_richardson_inv_n2 vs v09
    telemetry_rows: list[dict] = []
    v09_by_n = {r["nsteps"]: r for r in results["v09_parallel_lr_richardson"]["records"]}
    v11_by_n = {r["nsteps"]: r for r in results["v11_lr_otm_richardson_inv_n2"]["records"]}
    for nsteps in n_grid:
        r09 = v09_by_n[nsteps]
        r11 = v11_by_n[nsteps]
        st = r11["otm_stats"]
        inv_node_ratio = (1.0 / st["node_ratio_vs_v09"]) if st["node_ratio_vs_v09"] > 0.0 else float("nan")
        wall_speedup = r11["speedup_vs_v09"]
        realization = wall_speedup / inv_node_ratio if inv_node_ratio > 0.0 else float("nan")
        telemetry_rows.append(
            {
                "dataset": ds_label,
                "nsteps": int(nsteps),
                "v09_ms": float(r09["median_ms"]),
                "v11_ms": float(r11["median_ms"]),
                "wall_speedup": float(wall_speedup),
                "node_ratio_vs_v09": float(st["node_ratio_vs_v09"]),
                "node_ratio_vs_full": float(st["node_ratio_vs_full"]),
                "inv_node_ratio_vs_v09": float(inv_node_ratio),
                "amdahl_realization": float(realization),
                "calls_node_ratio_vs_v09": st["calls_node_ratio_vs_v09"],
                "puts_node_ratio_vs_v09": st["puts_node_ratio_vs_v09"],
                "n_otm_active": int(st["n_otm_active"]),
                "n_otm_bypassed_non_prune": int(st["n_otm_bypassed_non_prune"]),
                "max_abs_diff_vs_v09": float(r11["max_abs_diff_vs_v09"]),
            }
        )

    return results, telemetry_rows


def run_single_core_isolation(
    ds_label: str,
    arrays: tuple,
    n_grid: tuple[int, ...],
    repeats: int,
) -> list[dict]:
    """Isolate pure single-core CPU-cycle speedup (parallel=False, num_threads=1)."""
    print(f"\n  [Single-Core Algorithmic Isolation: {ds_label} (parallel=False, 1T)]")
    print(
        f"  {'N':>4s} | {'v09 ms':>9s} | {'v11 off ms':>10s} | {'v11 zero ms':>11s} | "
        f"{'v11 inv_n2 ms':>13s} | {'Spdup zero':>10s} | {'Spdup inv_n2':>12s} | {'Nodes/09':>8s}"
    )
    print("  " + "-" * 96)

    rows: list[dict] = []
    for nsteps in n_grid:
        t09, _ = time_stats(
            lambda n=nsteps: v09.price_batch_parallel_lr_richardson(
                *arrays, nsteps=n, exercise="american", parallel=False, num_threads=1
            ),
            repeats=repeats,
        )
        t_off, _ = time_stats(
            lambda n=nsteps: v11.price_batch_lr_otm_richardson(
                *arrays, nsteps=n, exercise="american", use_otm=False,
                parallel=False, num_threads=1
            ),
            repeats=repeats,
        )
        t_zero, _ = time_stats(
            lambda n=nsteps: v11.price_batch_lr_otm_richardson(
                *arrays, nsteps=n, exercise="american", use_otm=True,
                otm_eps_mode="zero", otm_eps=0.0, parallel=False, num_threads=1
            ),
            repeats=repeats,
        )
        t_def, _ = time_stats(
            lambda n=nsteps: v11.price_batch_lr_otm_richardson(
                *arrays, nsteps=n, exercise="american", use_otm=True,
                otm_eps_mode="inv_n2", otm_eps=1e-4, parallel=False, num_threads=1
            ),
            repeats=repeats,
        )
        st = v11.batch_otm_truncation_stats(
            *arrays, nsteps=nsteps, exercise="american", richardson=True,
            use_otm=True, otm_eps_mode="inv_n2", otm_eps=1e-4,
        )
        sp_off = t09["median_ms"] / t_off["median_ms"]
        sp_zero = t09["median_ms"] / t_zero["median_ms"]
        sp_def = t09["median_ms"] / t_def["median_ms"]
        row = {
            "dataset": ds_label,
            "nsteps": int(nsteps),
            "v09_1t_ms": t09["median_ms"],
            "v11_disabled_1t_ms": t_off["median_ms"],
            "v11_zero_1t_ms": t_zero["median_ms"],
            "v11_inv_n2_1t_ms": t_def["median_ms"],
            "ratio_disabled_vs_v09": sp_off,
            "speedup_zero_1t": sp_zero,
            "speedup_inv_n2_1t": sp_def,
            "node_ratio_vs_v09": float(st["node_ratio_vs_v09"]),
        }
        rows.append(row)
        print(
            f"  {nsteps:4d} | {t09['median_ms']:9.3f} | {t_off['median_ms']:10.3f} | "
            f"{t_zero['median_ms']:11.3f} | {t_def['median_ms']:13.3f} | "
            f"{sp_zero:9.2f}x | {sp_def:11.2f}x | {st['node_ratio_vs_v09']:8.3f}"
        )
    return rows


def run_thread_and_schedule_sweep(
    ds_label: str,
    arrays: tuple,
    n_grid: tuple[int, ...],
    max_threads: int,
    repeats: int,
) -> dict:
    """Sweep OpenMP thread counts and schedules without guest CPU affinity pinning."""
    threads = [t for t in THREAD_SWEEP if t <= max_threads]
    if max_threads not in threads:
        threads.append(max_threads)

    print(f"\n  [Thread-Count & Schedule Sweep: {ds_label} (threads={threads})]")
    thread_rows: list[dict] = []
    schedule_rows: list[dict] = []
    best_summary: dict[str, dict] = {}

    for nsteps in n_grid:
        best_v09 = None
        best_v11 = None
        for nt in threads:
            t09, _ = time_stats(
                lambda n=nsteps, t=nt: v09.price_batch_parallel_lr_richardson(
                    *arrays, nsteps=n, exercise="american",
                    parallel=(t > 1), num_threads=t, schedule="guided",
                ),
                repeats=repeats,
            )
            t11, _ = time_stats(
                lambda n=nsteps, t=nt: v11.price_batch_lr_otm_richardson(
                    *arrays, nsteps=n, exercise="american",
                    use_otm=True, otm_eps_mode="inv_n2", otm_eps=1e-4,
                    parallel=(t > 1), num_threads=t, schedule="guided",
                ),
                repeats=repeats,
            )
            sp = t09["median_ms"] / t11["median_ms"] if t11["median_ms"] > 0.0 else float("nan")
            rec = {
                "dataset": ds_label,
                "nsteps": int(nsteps),
                "num_threads": int(nt),
                "schedule": "guided",
                "v09_ms": t09["median_ms"],
                "v11_ms": t11["median_ms"],
                "speedup_v11_vs_v09": sp,
            }
            thread_rows.append(rec)
            if best_v09 is None or t09["median_ms"] < best_v09["v09_ms"]:
                best_v09 = rec
            if best_v11 is None or t11["median_ms"] < best_v11["v11_ms"]:
                best_v11 = rec
            print(
                f"  N={nsteps:4d} | threads={nt:2d} | guided  | "
                f"v09={t09['median_ms']:8.3f} ms | v11={t11['median_ms']:8.3f} ms | "
                f"speedup={sp:5.2f}x"
            )

        best_nt = best_v11["num_threads"] if best_v11 is not None else min(8, max_threads)
        for sched in SCHEDULES:
            t09_s, _ = time_stats(
                lambda n=nsteps, sc=sched, t=best_nt: v09.price_batch_parallel_lr_richardson(
                    *arrays, nsteps=n, exercise="american",
                    parallel=(t > 1), num_threads=t, schedule=sc,
                ),
                repeats=repeats,
            )
            t11_s, _ = time_stats(
                lambda n=nsteps, sc=sched, t=best_nt: v11.price_batch_lr_otm_richardson(
                    *arrays, nsteps=n, exercise="american",
                    use_otm=True, otm_eps_mode="inv_n2", otm_eps=1e-4,
                    parallel=(t > 1), num_threads=t, schedule=sc,
                ),
                repeats=repeats,
            )
            sp_s = t09_s["median_ms"] / t11_s["median_ms"] if t11_s["median_ms"] > 0.0 else float("nan")
            schedule_rows.append(
                {
                    "dataset": ds_label,
                    "nsteps": int(nsteps),
                    "num_threads": int(best_nt),
                    "schedule": sched,
                    "v09_ms": t09_s["median_ms"],
                    "v11_ms": t11_s["median_ms"],
                    "speedup_v11_vs_v09": sp_s,
                }
            )
            print(
                f"  N={nsteps:4d} | threads={best_nt:2d} | {sched:7s} | "
                f"v09={t09_s['median_ms']:8.3f} ms | v11={t11_s['median_ms']:8.3f} ms | "
                f"speedup={sp_s:5.2f}x"
            )

        at_8t = next((r for r in thread_rows if r["nsteps"] == nsteps and r["num_threads"] == 8), None)
        best_summary[f"N{nsteps}"] = {
            "at_8t": at_8t,
            "best_v09": best_v09,
            "best_v11": best_v11,
            "best_v11_vs_best_v09_speedup": (
                best_v09["v09_ms"] / best_v11["v11_ms"]
                if (best_v09 is not None and best_v11 is not None and best_v11["v11_ms"] > 0.0)
                else None
            ),
        }

    return {
        "thread_rows": thread_rows,
        "schedule_rows": schedule_rows,
        "best_summary": best_summary,
    }


def write_csv_rows(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    fieldnames = [k for k in rows[0].keys() if k != "otm_stats"]
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: row.get(k) for k in fieldnames})


def render_pareto_plots(payload: dict, out_dir: Path) -> list[str]:
    """Render Wall-Clock Time vs RMS Error Pareto plots using MPLCONFIGDIR=/tmp/mplconfig."""
    os.environ.setdefault("MPLCONFIGDIR", "/tmp/mplconfig")
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plot_files: list[str] = []
    plot_variants = (
        ("v09_parallel_lr_richardson", "v09 baseline (LR + Rich)", "o-"),
        ("v11_lr_otm_richardson_zero", "v11 exact zero cone (eps=0)", "s--"),
        ("v11_lr_otm_richardson_inv_n2", "v11 inv_n2 (1e-4 / N^2, default)", "D-"),
        ("v11_lr_otm_richardson_inv_n3", "v11 inv_n3 (1e-2 / N^3)", "^:"),
        ("v11_lr_otm_richardson_fixed_1e4", "v11 fixed (1e-4, error floor)", "x-."),
    )

    for ds_label, ds_data in payload["pareto"].items():
        fig, ax = plt.subplots(figsize=(8.5, 5.5), dpi=150)
        for var_name, label, style in plot_variants:
            recs = ds_data[var_name]["records"]
            xs = [r["median_ms"] for r in recs]
            ys = [r["rms_error"] for r in recs]
            ax.loglog(xs, ys, style, label=label, linewidth=1.8, markersize=5)
        for tol in DOLLAR_TOLS:
            ax.axhline(tol, color="gray", linestyle=":", linewidth=0.9, alpha=0.7)
        ax.set_xlabel("Median Wall-Clock Time for 8,169 Contracts (ms)")
        ax.set_ylabel("RMS Error vs Frozen Reference Price ($)")
        ax.set_title(
            f"Step 11 Pareto Frontier: {ds_label} ({payload['primary_threads']}T, "
            f"{payload['schedule']})"
        )
        ax.grid(True, which="both", linestyle="--", alpha=0.35)
        ax.legend(fontsize=8.5, loc="best")
        fig.tight_layout()
        out_path = out_dir / f"pareto_{ds_label}.png"
        fig.savefig(out_path)
        plt.close(fig)
        plot_files.append(str(out_path))

    return plot_files


def write_markdown_summary(payload: dict, out_dir: Path) -> Path:
    """Write concise Markdown benchmark report strictly inside out_dir."""
    lines: list[str] = [
        "# Step 11 Benchmark Summary (v11: Chen-Joshi OTM Tolerance Truncation)",
        "",
        f"- Logical CPUs: `{payload['cpu_count']}`",
        f"- Primary Pareto threads: `{payload['primary_threads']}` (`schedule={payload['schedule']}`)",
        f"- Timed repetitions: `{payload['repeats']}` (after 1 untimed warmup, GC disabled)",
        f"- Quick mode: `{payload['quick']}`",
        "",
    ]

    for ds_label in ("benchmark_chain", "benchmark_chain_high_div"):
        lines.append(f"## Telemetry Correlation: `{ds_label}`")
        lines.append("")
        lines.append(
            "| N | v09 (ms) | v11 inv_n2 (ms) | Wall Speedup | Nodes/v09 | "
            "1/(Nodes/v09) | Amdahl Realization | Max |v11 - v09| ($) |"
        )
        lines.append("| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
        for row in payload["telemetry_correlation"][ds_label]:
            lines.append(
                f"| {row['nsteps']} | {row['v09_ms']:.3f} | {row['v11_ms']:.3f} | "
                f"{row['wall_speedup']:.2f}x | {row['node_ratio_vs_v09']:.3f} | "
                f"{row['inv_node_ratio_vs_v09']:.2f}x | {100.0 * row['amdahl_realization']:.1f}% | "
                f"{row['max_abs_diff_vs_v09']:.2e} |"
            )
        lines.append("")

        lines.append(f"## Single-Core Isolation (1T): `{ds_label}`")
        lines.append("")
        lines.append(
            "| N | v09 1T (ms) | v11 off 1T (ms) | v11 zero 1T (ms) | "
            "v11 inv_n2 1T (ms) | Speedup (zero) | Speedup (inv_n2) | Nodes/v09 |"
        )
        lines.append("| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
        for row in payload["single_core"][ds_label]:
            lines.append(
                f"| {row['nsteps']} | {row['v09_1t_ms']:.3f} | {row['v11_disabled_1t_ms']:.3f} | "
                f"{row['v11_zero_1t_ms']:.3f} | {row['v11_inv_n2_1t_ms']:.3f} | "
                f"{row['speedup_zero_1t']:.2f}x | {row['speedup_inv_n2_1t']:.2f}x | "
                f"{row['node_ratio_vs_v09']:.3f} |"
            )
        lines.append("")

    md_path = out_dir / "step11_benchmark_summary.md"
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return md_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--repeats",
        type=int,
        default=7,
        help="Number of timed repetitions per configuration (default: 7)",
    )
    parser.add_argument(
        "--threads",
        type=int,
        default=8,
        help="Primary thread count for Pareto curves (default: 8, matching Step 9)",
    )
    parser.add_argument(
        "--max-threads",
        type=int,
        default=os.cpu_count() or 1,
        help="Maximum thread count for thread-sweep study (default: logical CPU count)",
    )
    parser.add_argument(
        "--schedule",
        type=str,
        default="guided",
        choices=SCHEDULES,
        help="Primary OpenMP schedule for Pareto curves (default: guided)",
    )
    parser.add_argument(
        "--quick",
        action="store_true",
        help="Run reduced smoke grid N in (31, 101, 201, 501)",
    )
    parser.add_argument(
        "--no-plots",
        action="store_true",
        help="Skip rendering matplotlib Pareto PNG plots",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=DEFAULT_OUT_DIR,
        help="Output directory strictly outside faster-binomial-trees/",
    )
    args = parser.parse_args()

    out_dir = validate_out_dir(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    n_grid = QUICK_N_GRID if args.quick else FULL_N_GRID
    sc_grid = QUICK_SINGLE_CORE_N_GRID if args.quick else SINGLE_CORE_N_GRID
    sweep_grid = QUICK_SWEEP_N_GRID if args.quick else SWEEP_N_GRID

    datasets = {}
    for ds_label, fname in (
        ("benchmark_chain", "benchmark_chain.parquet"),
        ("benchmark_chain_high_div", "benchmark_chain_high_div.parquet"),
    ):
        df = pd.read_parquet(PROC_DIR / fname)
        datasets[ds_label] = (
            prepare_arrays(df),
            df["ref_price"].to_numpy(dtype=np.float64),
        )

    pareto_results: dict[str, dict] = {}
    telemetry_corr: dict[str, list[dict]] = {}
    single_core_res: dict[str, list[dict]] = {}
    sweep_res: dict[str, dict] = {}
    all_pareto_rows: list[dict] = []

    for ds_label, (arrays, ref_prices) in datasets.items():
        p_res, t_rows = run_pareto_suite(
            ds_label, arrays, ref_prices, n_grid, args.threads, args.schedule, args.repeats
        )
        pareto_results[ds_label] = p_res
        telemetry_corr[ds_label] = t_rows
        for var_data in p_res.values():
            all_pareto_rows.extend(var_data["records"])

        single_core_res[ds_label] = run_single_core_isolation(
            ds_label, arrays, sc_grid, args.repeats
        )
        sweep_res[ds_label] = run_thread_and_schedule_sweep(
            ds_label, arrays, sweep_grid, args.max_threads, args.repeats
        )

    payload = {
        "cpu_count": os.cpu_count(),
        "primary_threads": args.threads,
        "max_threads": args.max_threads,
        "schedule": args.schedule,
        "repeats": args.repeats,
        "quick": args.quick,
        "n_grid": list(n_grid),
        "pareto": pareto_results,
        "telemetry_correlation": telemetry_corr,
        "single_core": single_core_res,
        "thread_and_schedule_sweep": sweep_res,
    }

    json_path = out_dir / "step11_benchmark_results.json"
    json_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    write_csv_rows(out_dir / "step11_pareto_records.csv", all_pareto_rows)
    write_csv_rows(
        out_dir / "step11_telemetry_correlation.csv",
        telemetry_corr["benchmark_chain"] + telemetry_corr["benchmark_chain_high_div"],
    )
    write_csv_rows(
        out_dir / "step11_single_core.csv",
        single_core_res["benchmark_chain"] + single_core_res["benchmark_chain_high_div"],
    )
    md_path = write_markdown_summary(payload, out_dir)

    plot_files = []
    if not args.no_plots:
        plot_files = render_pareto_plots(payload, out_dir)

    print(f"\nSaved JSON results to {json_path}")
    print(f"Saved Markdown summary to {md_path}")
    if plot_files:
        print(f"Saved Pareto plots: {', '.join(plot_files)}")


if __name__ == "__main__":
    main()
