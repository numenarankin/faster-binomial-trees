"""Step 8 benchmark: Multi-Option Batching & Multi-Core Parallelism (v08, v09).

Evaluates:
  1. Step-ladder throughput and accuracy vs frozen Step 2 ref_price across:
       - benchmark_chain.parquet (q = 0.013, 8,169 contracts, 2,102 exact groups)
       - benchmark_chain_high_div.parquet (q = 0.050, 8,169 contracts)
       - Synthetic flat-vol chain (in-memory copy collapsing each expiry slice
         to its median ATM sigma: 55 exact groups, mean 148.5 strikes/group)
     Covers v08 (CRR+BBS, Tian+BBS) and v09 (plain LR default, LR+Richardson
     with canonical N_half = ((N - 2) // 2) | 1, and LR+BBS ablation), plus
     count_lr_fallbacks telemetry.
  2. Multi-core scaling curve across num_threads in {1, 2, 4, 8, 16, 22}.
  3. Ablation study:
       - v08 breakdown: ungrouped v07 baseline vs shared lattice only (1 thread)
         vs shared lattice + cross-strike (1 thread) vs 22-core parallel, on both
         real SPY smile and synthetic flat-vol chain, plus C qsort grouping timing.
       - v09 OpenMP schedule comparison (static vs dynamic vs guided) at 22 threads.
       - v09 serial-vs-parallel crossover sweep verifying PARALLEL_WORK_THRESHOLD.

Measurement hygiene:
  - 1 untimed warmup call per configuration (warms OpenMP thread pool)
  - Median of 5 timed runs via time.perf_counter() with GC paused during timing
  - Zero output files written inside faster-binomial-trees/
"""

import argparse
import gc
import importlib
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

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'engines'))

from scripts.data.accuracy_metrics import compute_error_metrics  # noqa: E402
import v08_batch_shared_lattice as v08  # noqa: E402
import v09_batch_parallel_lr as v09  # noqa: E402

V08_N_LADDER = (50, 100, 200, 500)
V09_N_LADDER = (21, 31, 51, 71, 101, 201)
THREAD_LADDER = (1, 2, 4, 8, 16, 22)
CROSSOVER_SIZES = (1, 4, 8, 16, 32, 64, 128, 512, 8169)
DOLLAR_TOLS = (1e-2, 1e-3, 1e-4)


def _try_import(mod_name: str):
    try:
        return importlib.import_module(mod_name)
    except Exception:
        return None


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


def make_flat_vol_df(df: pd.DataFrame) -> pd.DataFrame:
    """Create in-memory flat-vol copy collapsing each expiry slice to median ATM sigma."""
    flat = df.copy()
    group_cols = ["quote_date", "S", "T", "r", "q"]
    for _, idx in flat.groupby(group_cols, sort=False).groups.items():
        sub = flat.loc[idx]
        atm_dist = np.abs(sub["K"].to_numpy() - sub["S"].to_numpy())
        min_dist = np.min(atm_dist)
        atm_sigmas = sub.loc[atm_dist <= min_dist + 5.0, "sigma"].to_numpy()
        flat.loc[idx, "sigma"] = float(np.median(atm_sigmas))
    return flat


def time_median(
    fn: Callable[[], object],
    repeats: int = 5,
) -> tuple[float, object]:
    """Perform 1 untimed warmup call followed by median over timed repetitions."""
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
    return statistics.median(times), out


def compute_tail_max_envelope(records: list[dict], metric_key: str) -> list[float]:
    """Compute monotone tail-max envelope E_tail(j) = max_{m >= j} E(N_m)."""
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
    """Score first N* where monotone tail-max error stays <= tolerance."""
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
                    "t_star_ms": float(rec["elapsed_ms"]),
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
                "t_max_ms": float(max_rec["elapsed_ms"]),
                "achieved_err_at_n_max": float(max_rec[metric_key]),
                "tail_max_err_at_n_max": float(env[-1]),
            }
        out[tol_key] = crossed
    return out


def run_step_ladder(
    ds_label: str,
    arrays: tuple,
    ref_prices: np.ndarray | None,
    num_threads: int,
    repeats: int,
) -> dict:
    """Benchmark v08 (CRR+BBS, Tian+BBS) and v09 (LR, LR+Richardson, LR+BBS)."""
    n_opts = len(arrays[1])
    callput = arrays[0]
    results: dict[str, dict] = {}

    configs = [
        (
            "v08_crr_bbs",
            V08_N_LADDER,
            lambda n: v08.price_batch_shared_lattice(
                *arrays, nsteps=n, exercise="american", tree="crr",
                use_bbs=True, parallel=True, num_threads=num_threads,
            ),
        ),
        (
            "v08_tian_bbs",
            V08_N_LADDER,
            lambda n: v08.price_batch_shared_lattice(
                *arrays, nsteps=n, exercise="american", tree="tian",
                use_bbs=True, parallel=True, num_threads=num_threads,
            ),
        ),
        (
            "v09_lr_plain",
            V09_N_LADDER,
            lambda n: v09.price_batch_parallel_lr(
                *arrays, nsteps=n, exercise="american", use_bbs=False,
                parallel=True, num_threads=num_threads, schedule="guided",
            ),
        ),
        (
            "v09_lr_richardson",
            V09_N_LADDER,
            lambda n: v09.price_batch_parallel_lr_richardson(
                *arrays, nsteps=n, exercise="american",
                parallel=True, num_threads=num_threads, schedule="guided",
            ),
        ),
        (
            "v09_lr_bbs_ablation",
            V09_N_LADDER,
            lambda n: v09.price_batch_parallel_lr(
                *arrays, nsteps=n, exercise="american", use_bbs=True,
                parallel=True, num_threads=num_threads, schedule="guided",
            ),
        ),
    ]

    print(f"\n  [Step-Ladder Benchmark on {ds_label} ({n_opts:,} contracts, threads={num_threads})]")
    print(
        f"  {'Model':20s} | {'N':>4s} | {'Time ms':>8s} | {'us/opt':>7s} | "
        f"{'Opts/sec':>11s} | {'RMS err':>9s} | {'Max|Err|':>9s} | {'CallRMS':>9s} | {'PutRMS':>9s}"
    )
    print("  " + "-" * 105)

    for model_name, ladder, runner in configs:
        records: list[dict] = []
        for nsteps in ladder:
            elapsed_s, prices_obj = time_median(lambda n=nsteps: runner(n), repeats=repeats)
            prices = np.asarray(prices_obj, dtype=np.float64)
            rec = {
                "nsteps": int(nsteps),
                "elapsed_ms": 1e3 * elapsed_s,
                "us_per_opt": 1e6 * elapsed_s / n_opts,
                "opts_per_s": n_opts / elapsed_s,
            }
            if model_name.startswith("v09_"):
                rec["lr_telemetry"] = v09.count_lr_fallbacks(*arrays, nsteps=nsteps)
            if ref_prices is not None:
                metrics = compute_error_metrics(prices, ref_prices, callput=callput)
                if metrics["n_nan_or_inf"] != 0:
                    raise RuntimeError(f"{model_name} N={nsteps} produced NaN/Inf on {ds_label}")
                rec["rms_error"] = float(metrics["rms_error"])
                rec["max_abs_error"] = float(metrics["max_abs_error"])
                rec["mae"] = float(metrics["mae"])
                rec["call_rms_error"] = float(metrics.get("call_rms_error", float("nan")))
                rec["put_rms_error"] = float(metrics.get("put_rms_error", float("nan")))
                print(
                    f"  {model_name:20s} | {nsteps:4d} | {rec['elapsed_ms']:8.3f} | "
                    f"{rec['us_per_opt']:7.2f} | {rec['opts_per_s']:11,.0f} | "
                    f"{rec['rms_error']:9.2e} | {rec['max_abs_error']:9.2e} | "
                    f"{rec['call_rms_error']:9.2e} | {rec['put_rms_error']:9.2e}"
                )
            else:
                print(
                    f"  {model_name:20s} | {nsteps:4d} | {rec['elapsed_ms']:8.3f} | "
                    f"{rec['us_per_opt']:7.2f} | {rec['opts_per_s']:11,.0f} | "
                    f"{'N/A':>9s} | {'N/A':>9s} | {'N/A':>9s} | {'N/A':>9s}"
                )
            records.append(rec)

        crossings = (
            score_crossings(records, "rms_error", DOLLAR_TOLS)
            if ref_prices is not None
            else None
        )
        results[model_name] = {
            "records": records,
            "dollar_crossings": crossings,
        }

    return results


def run_scaling_sweep(
    ds_label: str,
    arrays: tuple,
    max_threads: int,
    repeats: int,
) -> dict:
    """Measure multi-core scaling across num_threads in {1, 2, 4, 8, 16, 22}."""
    n_opts = len(arrays[1])
    threads = [t for t in THREAD_LADDER if t <= max_threads]
    if max_threads not in threads:
        threads.append(max_threads)

    configs = [
        (
            "v08_tian_bbs_N200",
            lambda nt: v08.price_batch_shared_lattice(
                *arrays, nsteps=200, exercise="american", tree="tian",
                use_bbs=True, parallel=(nt > 1), num_threads=nt,
            ),
        ),
        (
            "v09_lr_plain_N51",
            lambda nt: v09.price_batch_parallel_lr(
                *arrays, nsteps=51, exercise="american", use_bbs=False,
                parallel=(nt > 1), num_threads=nt, schedule="guided",
            ),
        ),
        (
            "v09_lr_plain_N101",
            lambda nt: v09.price_batch_parallel_lr(
                *arrays, nsteps=101, exercise="american", use_bbs=False,
                parallel=(nt > 1), num_threads=nt, schedule="guided",
            ),
        ),
        (
            "v09_lr_richardson_N51",
            lambda nt: v09.price_batch_parallel_lr_richardson(
                *arrays, nsteps=51, exercise="american",
                parallel=(nt > 1), num_threads=nt, schedule="guided",
            ),
        ),
    ]

    print(f"\n  [Multi-Core Scaling Curve on {ds_label} ({n_opts:,} contracts)]")
    out: dict[str, list[dict]] = {}
    for label, runner in configs:
        rows: list[dict] = []
        t1 = None
        for nt in threads:
            elapsed_s, _ = time_median(lambda t=nt: runner(t), repeats=repeats)
            if t1 is None:
                t1 = elapsed_s
            speedup = t1 / elapsed_s if elapsed_s > 0.0 else float("nan")
            eff = speedup / nt
            rows.append(
                {
                    "num_threads": int(nt),
                    "elapsed_ms": 1e3 * elapsed_s,
                    "us_per_opt": 1e6 * elapsed_s / n_opts,
                    "opts_per_s": n_opts / elapsed_s,
                    "speedup": speedup,
                    "efficiency": eff,
                }
            )
            print(
                f"  {label:24s} | threads={nt:2d} | {1e3 * elapsed_s:8.3f} ms | "
                f"speedup={speedup:5.2f}x | eff={100.0 * eff:5.1f}%"
            )
        out[label] = rows
    return out


def run_ablations(
    base_arrays: tuple,
    flat_arrays: tuple,
    max_threads: int,
    repeats: int,
) -> dict:
    """Run v08 grouping/cross-strike ablations, v09 schedule comparison, and crossover sweep."""
    v07 = _try_import("v07_boundary_pruning")
    ablation: dict[str, object] = {}

    # 1. v08 breakdown on SPY smile and flat-vol chain at N=200
    v08_breakdown: dict[str, dict] = {}
    print("\n  [Ablation 1: v08 Shared-Lattice & Cross-Strike Breakdown (Tian+BBS, N=200)]")
    for label, arrays in (("spy_smile", base_arrays), ("flat_vol", flat_arrays)):
        group_info = v08.analyze_lattice_groups(*arrays, max_chunk_size=32)
        t_group, _ = time_median(
            lambda a=arrays: v08.analyze_lattice_groups(*a, max_chunk_size=32),
            repeats=repeats,
        )
        t_v07 = None
        if v07 is not None and hasattr(v07, "price_batch_tian_pruned"):
            t_v07, _ = time_median(
                lambda a=arrays: v07.price_batch_tian_pruned(
                    *a, nsteps=200, exercise="american", use_bbs=True
                ),
                repeats=repeats,
            )
        t_shared_1t, _ = time_median(
            lambda a=arrays: v08.price_batch_shared_lattice(
                *a, nsteps=200, exercise="american", tree="tian",
                use_bbs=True, use_cross_strike=False, use_boundary=True, parallel=False,
            ),
            repeats=repeats,
        )
        t_cross_1t, _ = time_median(
            lambda a=arrays: v08.price_batch_shared_lattice(
                *a, nsteps=200, exercise="american", tree="tian",
                use_bbs=True, use_cross_strike=True, use_boundary=True, parallel=False,
            ),
            repeats=repeats,
        )
        t_par, _ = time_median(
            lambda a=arrays: v08.price_batch_shared_lattice(
                *a, nsteps=200, exercise="american", tree="tian",
                use_bbs=True, use_cross_strike=True, use_boundary=True,
                parallel=True, num_threads=max_threads,
            ),
            repeats=repeats,
        )
        entry = {
            "group_info": group_info,
            "grouping_overhead_ms": 1e3 * t_group,
            "v07_ungrouped_1t_ms": 1e3 * t_v07 if t_v07 is not None else None,
            "v08_shared_only_1t_ms": 1e3 * t_shared_1t,
            "v08_shared_cross_1t_ms": 1e3 * t_cross_1t,
            "v08_parallel_ms": 1e3 * t_par,
            "parallel_speedup_vs_1t": t_cross_1t / t_par if t_par > 0.0 else float("nan"),
            "single_thread_speedup_vs_v07": (
                t_v07 / t_cross_1t if (t_v07 is not None and t_cross_1t > 0.0) else None
            ),
        }
        v08_breakdown[label] = entry
        v07_str = f"{1e3 * t_v07:7.2f} ms" if t_v07 is not None else "    N/A"
        print(
            f"  {label:10s} | groups={group_info['n_groups']:4d} | qsort={1e3 * t_group:5.2f} ms | "
            f"v07={v07_str} | 1t_shared={1e3 * t_shared_1t:7.2f} ms | "
            f"1t_cross={1e3 * t_cross_1t:7.2f} ms | {max_threads}t={1e3 * t_par:6.2f} ms"
        )
    ablation["v08_breakdown"] = v08_breakdown

    # 2. v09 OpenMP schedule comparison at max_threads
    print(f"\n  [Ablation 2: v09 OpenMP Schedule Comparison (N=51 and N=101, threads={max_threads})]")
    sched_out: dict[str, dict] = {}
    for nsteps in (51, 101):
        row_map: dict[str, float] = {}
        for sched in ("static", "dynamic", "guided"):
            t_s, _ = time_median(
                lambda n=nsteps, sc=sched: v09.price_batch_parallel_lr(
                    *base_arrays, nsteps=n, exercise="american", use_bbs=False,
                    parallel=True, num_threads=max_threads, schedule=sc,
                ),
                repeats=repeats,
            )
            row_map[sched] = 1e3 * t_s
        sched_out[f"N{nsteps}"] = row_map
        print(
            f"  N={nsteps:3d} | static={row_map['static']:7.3f} ms | "
            f"dynamic={row_map['dynamic']:7.3f} ms | guided={row_map['guided']:7.3f} ms"
        )
    ablation["v09_schedule_comparison"] = sched_out

    # 3. v09 serial-vs-parallel crossover sweep (N=51)
    print(f"\n  [Ablation 3: v09 Serial vs Parallel Crossover Sweep (N=51, threads={max_threads})]")
    crossover_rows: list[dict] = []
    n_total = len(base_arrays[1])
    for sz in CROSSOVER_SIZES:
        k_sz = min(sz, n_total)
        sub = tuple(a[:k_sz] for a in base_arrays)
        t_ser, _ = time_median(
            lambda s=sub: v09.price_batch_parallel_lr(
                *s, nsteps=51, exercise="american", use_bbs=False, parallel=False
            ),
            repeats=repeats,
        )
        t_par, _ = time_median(
            lambda s=sub: v09.price_batch_parallel_lr(
                *s, nsteps=51, exercise="american", use_bbs=False,
                parallel=True, num_threads=max_threads, schedule="guided",
            ),
            repeats=repeats,
        )
        ratio = t_ser / t_par if t_par > 0.0 else float("nan")
        crossover_rows.append(
            {
                "n_opts": int(k_sz),
                "serial_ms": 1e3 * t_ser,
                "parallel_ms": 1e3 * t_par,
                "speedup": ratio,
            }
        )
        print(
            f"  n_opts={k_sz:4d} | serial={1e3 * t_ser:7.3f} ms | "
            f"parallel={1e3 * t_par:7.3f} ms | ratio={ratio:5.2f}x"
        )
    ablation["v09_crossover_sweep"] = crossover_rows
    return ablation


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--repeats",
        type=int,
        default=5,
        help="Number of timed repetitions per configuration (default: 5)",
    )
    parser.add_argument(
        "--threads",
        type=int,
        default=os.cpu_count() or 1,
        help="Maximum OpenMP thread count (default: logical CPU count)",
    )
    parser.add_argument(
        "--json-out",
        type=Path,
        default=None,
        help="Optional output path to save raw JSON results (must be outside faster-binomial-trees/)",
    )
    args = parser.parse_args()

    base_path = PROC_DIR / "benchmark_chain.parquet"
    hdiv_path = PROC_DIR / "benchmark_chain_high_div.parquet"
    base_df = pd.read_parquet(base_path)
    hdiv_df = pd.read_parquet(hdiv_path)
    flat_df = make_flat_vol_df(base_df)

    base_arrays = prepare_arrays(base_df)
    hdiv_arrays = prepare_arrays(hdiv_df)
    flat_arrays = prepare_arrays(flat_df)

    base_ref = base_df["ref_price"].to_numpy(dtype=np.float64) if "ref_price" in base_df.columns else None
    hdiv_ref = hdiv_df["ref_price"].to_numpy(dtype=np.float64) if "ref_price" in hdiv_df.columns else None

    payload = {
        "cpu_count": os.cpu_count(),
        "max_threads": args.threads,
        "repeats": args.repeats,
        "step_ladders": {
            "benchmark_chain": run_step_ladder(
                "benchmark_chain", base_arrays, base_ref, args.threads, args.repeats
            ),
            "benchmark_chain_high_div": run_step_ladder(
                "benchmark_chain_high_div", hdiv_arrays, hdiv_ref, args.threads, args.repeats
            ),
            "synthetic_flat_vol": run_step_ladder(
                "synthetic_flat_vol", flat_arrays, None, args.threads, args.repeats
            ),
        },
        "scaling": {
            "benchmark_chain": run_scaling_sweep(
                "benchmark_chain", base_arrays, args.threads, args.repeats
            ),
        },
        "ablations": run_ablations(base_arrays, flat_arrays, args.threads, args.repeats),
    }

    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        print(f"\nSaved Step 8 benchmark JSON to {args.json_out}")


if __name__ == "__main__":
    main()
