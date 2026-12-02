"""Step 13 benchmark: Multi-Step Register Fusion in Continuation Zone (v13 vs v09).

Evaluates `v13_lr_multistep_fused` against `v09_batch_parallel_lr` on both full
8,169-contract SPY chains (`benchmark_chain.parquet` at q = 0.013 and
`benchmark_chain_high_div.parquet` at q = 0.050):
  1. Primary Pareto sweep (N in [21, 31, 51, 71, 101, 151, 201, 301, 501, 1001, 2001])
     across v09_parallel_lr_richardson, v09_parallel_lr, v13_lr_richardson_k2,
     v13_lr_richardson_k3, v13_lr_richardson_k4, and v13_lr_plain_k4 at matched
     thread counts (1, 8, and configurable multi-core default 12), reporting
     wall-clock ms, us/opt, opts/s, speedup vs matched v09, RMSE, Max|Err|,
     P99|Err|, max |v13 - v09|, and exact time-to-tolerance crossings.
  2. Focused ablations:
       - K-width sweep (k_fuse in {1, 2, 3, 4}) across N in {51, 101, 201, 501, 1001, 2001}
       - Zone 3 fusion ablation (fuse_zone3 in {False, True}) with fusion telemetry
       - min_fuse_len sensitivity ({4, 8, 16, 32}) at N in {51, 101, 501}
       - European-option zero-boundary-triangle hardware ceiling check
  3. OpenMP thread scaling sweep across num_threads in [1, 6, 8, 10, 12, 14, 16, 22]
     under schedule="guided" and schedule="dynamic" at matched thread counts
     (no guest CPU affinity pinning under WSL2 Hyper-V).

Measurement hygiene:
  - Contiguous int8 / float64 arrays pre-extracted outside timed loops
  - 1 untimed warmup call per configuration (warms OpenMP pool and caches)
  - Median of 7 timed runs via time.perf_counter() with GC paused
  - Zero output files written inside faster-binomial-trees/
"""

import argparse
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

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'engines'))

from scripts.data.accuracy_metrics import compute_error_metrics  # noqa: E402
import v09_batch_parallel_lr as v09  # noqa: E402
import v13_lr_multistep_fused as v13  # noqa: E402

PARETO_N_LADDER = (21, 31, 51, 71, 101, 151, 201, 301, 501, 1001, 2001)
ABLATION_N_LADDER = (51, 101, 201, 501, 1001, 2001)
MIN_FUSE_N_LADDER = (51, 101, 501)
MIN_FUSE_LEN_VALUES = (4, 8, 16, 32)
EURO_N_LADDER = (51, 201, 501, 2001)
THREAD_LADDER = (1, 6, 8, 10, 12, 14, 16, 22)
SCALING_N_LADDER = (51, 201, 501, 2001)
DOLLAR_TOLS = (1e-2, 1e-3, 1e-4)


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


def time_median(
    fn: Callable[[], object],
    repeats: int = 7,
) -> tuple[float, np.ndarray]:
    """Run 1 untimed warmup call followed by median over timed repetitions with GC paused."""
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
    return statistics.median(times), np.asarray(out, dtype=np.float64)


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


def _diff_stats(pred: np.ndarray, base: np.ndarray) -> tuple[float, float]:
    abs_diff = np.abs(pred - base)
    max_abs = float(np.max(abs_diff))
    ge_penny = np.abs(base) >= 1e-2
    if np.any(ge_penny):
        max_rel = float(np.max(abs_diff[ge_penny] / np.abs(base[ge_penny])))
    else:
        max_rel = 0.0
    return max_abs, max_rel


def run_pareto_sweep(
    ds_label: str,
    arrays: tuple,
    ref_prices: np.ndarray,
    num_threads: int,
    schedule: str,
    repeats: int,
) -> dict:
    """Run primary Pareto sweep comparing v13 variants against matched v09 baselines."""
    n_opts = len(arrays[1])
    callput = arrays[0]
    par = num_threads > 1

    configs = [
        (
            "v09_parallel_lr_richardson",
            None,
            lambda n: v09.price_batch_parallel_lr_richardson(
                *arrays, nsteps=n, exercise="american",
                parallel=par, num_threads=num_threads, schedule=schedule,
            ),
        ),
        (
            "v09_parallel_lr",
            None,
            lambda n: v09.price_batch_parallel_lr(
                *arrays, nsteps=n, exercise="american", use_bbs=False,
                parallel=par, num_threads=num_threads, schedule=schedule,
            ),
        ),
        (
            "v13_lr_richardson_k2",
            "v09_parallel_lr_richardson",
            lambda n: v13.price_batch_lr_richardson_multistep_fused(
                *arrays, nsteps=n, exercise="american", k_fuse=2,
                parallel=par, num_threads=num_threads, schedule=schedule,
            ),
        ),
        (
            "v13_lr_richardson_k3",
            "v09_parallel_lr_richardson",
            lambda n: v13.price_batch_lr_richardson_multistep_fused(
                *arrays, nsteps=n, exercise="american", k_fuse=3,
                parallel=par, num_threads=num_threads, schedule=schedule,
            ),
        ),
        (
            "v13_lr_richardson_k4",
            "v09_parallel_lr_richardson",
            lambda n: v13.price_batch_lr_richardson_multistep_fused(
                *arrays, nsteps=n, exercise="american", k_fuse=4,
                parallel=par, num_threads=num_threads, schedule=schedule,
            ),
        ),
        (
            "v13_lr_plain_k4",
            "v09_parallel_lr",
            lambda n: v13.price_batch_lr_multistep_fused(
                *arrays, nsteps=n, exercise="american", use_bbs=False, k_fuse=4,
                parallel=par, num_threads=num_threads, schedule=schedule,
            ),
        ),
    ]

    print(
        f"\n  [Pareto Sweep on {ds_label} ({n_opts:,} contracts, "
        f"threads={num_threads}, schedule={schedule})]"
    )
    print(
        f"  {'Variant':28s} | {'N':>4s} | {'Time ms':>8s} | {'us/opt':>7s} | "
        f"{'Speedup':>7s} | {'RMS err':>9s} | {'Max|Err|':>9s} | {'P99|Err|':>9s} | {'|v13-v09|':>9s}"
    )
    print("  " + "-" * 116)

    baseline_cache: dict[tuple[str, int], tuple[float, np.ndarray]] = {}
    results: dict[str, dict] = {}

    for variant_name, base_name, runner in configs:
        records: list[dict] = []
        for nsteps in PARETO_N_LADDER:
            elapsed_s, prices = time_median(lambda n=nsteps: runner(n), repeats=repeats)
            metrics = compute_error_metrics(prices, ref_prices, callput=callput)
            if metrics["n_nan_or_inf"] != 0:
                raise RuntimeError(
                    f"{variant_name} N={nsteps} produced NaN/Inf on {ds_label}"
                )

            if base_name is None:
                baseline_cache[(variant_name, nsteps)] = (elapsed_s, prices)
                speedup = 1.0
                max_diff = 0.0
                max_rel = 0.0
            else:
                base_s, base_prices = baseline_cache[(base_name, nsteps)]
                speedup = base_s / elapsed_s if elapsed_s > 0.0 else float("nan")
                max_diff, max_rel = _diff_stats(prices, base_prices)

            rec = {
                "nsteps": int(nsteps),
                "elapsed_ms": 1e3 * elapsed_s,
                "us_per_opt": 1e6 * elapsed_s / n_opts,
                "opts_per_s": n_opts / elapsed_s,
                "speedup_vs_v09": float(speedup),
                "rms_error": float(metrics["rms_error"]),
                "max_abs_error": float(metrics["max_abs_error"]),
                "p99_abs_error": float(metrics["p99_abs_error"]),
                "mae": float(metrics["mae"]),
                "max_diff_vs_v09": float(max_diff),
                "max_rel_diff_vs_v09_ge_penny": float(max_rel),
            }
            records.append(rec)
            print(
                f"  {variant_name:28s} | {nsteps:4d} | {rec['elapsed_ms']:8.3f} | "
                f"{rec['us_per_opt']:7.2f} | {speedup:6.2f}x | {rec['rms_error']:9.2e} | "
                f"{rec['max_abs_error']:9.2e} | {rec['p99_abs_error']:9.2e} | {max_diff:9.2e}"
            )

        results[variant_name] = {
            "records": records,
            "dollar_crossings": score_crossings(records, "rms_error", DOLLAR_TOLS),
        }

    return results


def run_k_width_ablation(
    ds_label: str,
    arrays: tuple,
    thread_counts: list[int],
    schedule: str,
    repeats: int,
) -> dict:
    """Sweep k_fuse in {1, 2, 3, 4} vs v09 across N in {51, 101, 201, 501, 1001, 2001}."""
    n_opts = len(arrays[1])
    out: dict[str, list[dict]] = {}

    for nt in thread_counts:
        par = nt > 1
        rows: list[dict] = []
        print(f"\n  [Ablation 1: K-Width Sweep on {ds_label} (Richardson, threads={nt})]")
        for nsteps in ABLATION_N_LADDER:
            t_v09, p_v09 = time_median(
                lambda n=nsteps: v09.price_batch_parallel_lr_richardson(
                    *arrays, nsteps=n, exercise="american",
                    parallel=par, num_threads=nt, schedule=schedule,
                ),
                repeats=repeats,
            )
            entry: dict[str, object] = {
                "nsteps": int(nsteps),
                "v09_ms": 1e3 * t_v09,
                "k_results": {},
            }
            k_res: dict[str, dict] = {}
            summary_parts = [f"v09={1e3 * t_v09:7.2f} ms"]
            for k_fuse in (1, 2, 3, 4):
                t_k, p_k = time_median(
                    lambda n=nsteps, kf=k_fuse: v13.price_batch_lr_richardson_multistep_fused(
                        *arrays, nsteps=n, exercise="american", k_fuse=kf,
                        parallel=par, num_threads=nt, schedule=schedule,
                    ),
                    repeats=repeats,
                )
                max_diff, max_rel = _diff_stats(p_k, p_v09)
                sp = t_v09 / t_k if t_k > 0.0 else float("nan")
                k_res[f"k{k_fuse}"] = {
                    "elapsed_ms": 1e3 * t_k,
                    "us_per_opt": 1e6 * t_k / n_opts,
                    "speedup_vs_v09": float(sp),
                    "max_diff_vs_v09": float(max_diff),
                    "max_rel_diff_vs_v09_ge_penny": float(max_rel),
                }
                summary_parts.append(f"K={k_fuse}:{1e3 * t_k:7.2f} ms ({sp:.2f}x)")
            entry["k_results"] = k_res
            rows.append(entry)
            print(f"  N={nsteps:4d} | " + " | ".join(summary_parts))
        out[f"threads_{nt}"] = rows

    return out


def run_zone3_ablation(
    ds_label: str,
    arrays: tuple,
    thread_counts: list[int],
    schedule: str,
    repeats: int,
) -> dict:
    """Isolate Zone 3 fusion lift (fuse_zone3=False vs True) with telemetry."""
    out: dict[str, object] = {"telemetry": {}, "timings": {}}
    tel_map: dict[str, dict] = {}
    for nsteps in (51, 201, 501, 2001):
        tel_map[f"N{nsteps}_zone3_off"] = v13.collect_fusion_telemetry(
            *arrays, nsteps=nsteps, exercise="american", k_fuse=4, fuse_zone3=False
        )
        tel_map[f"N{nsteps}_zone3_on"] = v13.collect_fusion_telemetry(
            *arrays, nsteps=nsteps, exercise="american", k_fuse=4, fuse_zone3=True
        )
    out["telemetry"] = tel_map

    timings: dict[str, list[dict]] = {}
    for nt in thread_counts:
        par = nt > 1
        rows: list[dict] = []
        print(f"\n  [Ablation 2: Zone 3 Fusion Lift on {ds_label} (Richardson K=4, threads={nt})]")
        for nsteps in (51, 201, 501, 2001):
            t_v09, _ = time_median(
                lambda n=nsteps: v09.price_batch_parallel_lr_richardson(
                    *arrays, nsteps=n, exercise="american",
                    parallel=par, num_threads=nt, schedule=schedule,
                ),
                repeats=repeats,
            )
            t_off, _ = time_median(
                lambda n=nsteps: v13.price_batch_lr_richardson_multistep_fused(
                    *arrays, nsteps=n, exercise="american", k_fuse=4, fuse_zone3=False,
                    parallel=par, num_threads=nt, schedule=schedule,
                ),
                repeats=repeats,
            )
            t_on, _ = time_median(
                lambda n=nsteps: v13.price_batch_lr_richardson_multistep_fused(
                    *arrays, nsteps=n, exercise="american", k_fuse=4, fuse_zone3=True,
                    parallel=par, num_threads=nt, schedule=schedule,
                ),
                repeats=repeats,
            )
            sp_off = t_v09 / t_off if t_off > 0.0 else float("nan")
            sp_on = t_v09 / t_on if t_on > 0.0 else float("nan")
            frac_off = tel_map[f"N{nsteps}_zone3_off"]["fused_node_fraction"]
            frac_on = tel_map[f"N{nsteps}_zone3_on"]["fused_node_fraction"]
            rows.append(
                {
                    "nsteps": int(nsteps),
                    "v09_ms": 1e3 * t_v09,
                    "zone3_off_ms": 1e3 * t_off,
                    "zone3_on_ms": 1e3 * t_on,
                    "speedup_zone3_off": float(sp_off),
                    "speedup_zone3_on": float(sp_on),
                    "zone3_marginal_lift": float(t_off / t_on) if t_on > 0.0 else float("nan"),
                    "fused_frac_off": float(frac_off),
                    "fused_frac_on": float(frac_on),
                }
            )
            print(
                f"  N={nsteps:4d} | v09={1e3 * t_v09:7.2f} ms | "
                f"z3_off={1e3 * t_off:7.2f} ms ({sp_off:.2f}x, frac={100.0 * frac_off:4.1f}%) | "
                f"z3_on={1e3 * t_on:7.2f} ms ({sp_on:.2f}x, frac={100.0 * frac_on:4.1f}%)"
            )
        timings[f"threads_{nt}"] = rows
    out["timings"] = timings
    return out


def run_min_fuse_len_ablation(
    ds_label: str,
    arrays: tuple,
    num_threads: int,
    schedule: str,
    repeats: int,
) -> list[dict]:
    """Check min_fuse_len sensitivity in {4, 8, 16, 32} at N in {51, 101, 501}."""
    par = num_threads > 1
    rows: list[dict] = []
    print(f"\n  [Ablation 3: min_fuse_len Sensitivity on {ds_label} (K=4, threads={num_threads})]")
    for nsteps in MIN_FUSE_N_LADDER:
        entry: dict[str, object] = {"nsteps": int(nsteps), "timings_ms": {}}
        tmap: dict[str, float] = {}
        parts = []
        for mlen in MIN_FUSE_LEN_VALUES:
            t_s, _ = time_median(
                lambda n=nsteps, ml=mlen: v13.price_batch_lr_richardson_multistep_fused(
                    *arrays, nsteps=n, exercise="american", k_fuse=4, min_fuse_len=ml,
                    parallel=par, num_threads=num_threads, schedule=schedule,
                ),
                repeats=repeats,
            )
            tmap[str(mlen)] = 1e3 * t_s
            parts.append(f"len={mlen:2d}:{1e3 * t_s:7.2f} ms")
        entry["timings_ms"] = tmap
        rows.append(entry)
        print(f"  N={nsteps:4d} | " + " | ".join(parts))
    return rows


def run_european_ceiling(
    ds_label: str,
    arrays: tuple,
    thread_counts: list[int],
    schedule: str,
    repeats: int,
) -> dict:
    """Measure zero-boundary-triangle European fusion speedup ceiling."""
    out: dict[str, list[dict]] = {}
    for nt in thread_counts:
        par = nt > 1
        rows: list[dict] = []
        print(f"\n  [Ablation 4: European Hardware Ceiling on {ds_label} (K=4, threads={nt})]")
        for nsteps in EURO_N_LADDER:
            t_v09, p_v09 = time_median(
                lambda n=nsteps: v09.price_batch_parallel_lr_richardson(
                    *arrays, nsteps=n, exercise="european",
                    parallel=par, num_threads=nt, schedule=schedule,
                ),
                repeats=repeats,
            )
            t_v13, p_v13 = time_median(
                lambda n=nsteps: v13.price_batch_lr_richardson_multistep_fused(
                    *arrays, nsteps=n, exercise="european", k_fuse=4,
                    parallel=par, num_threads=nt, schedule=schedule,
                ),
                repeats=repeats,
            )
            max_diff, max_rel = _diff_stats(p_v13, p_v09)
            sp = t_v09 / t_v13 if t_v13 > 0.0 else float("nan")
            rows.append(
                {
                    "nsteps": int(nsteps),
                    "v09_ms": 1e3 * t_v09,
                    "v13_ms": 1e3 * t_v13,
                    "speedup_vs_v09": float(sp),
                    "max_diff_vs_v09": float(max_diff),
                    "max_rel_diff_vs_v09_ge_penny": float(max_rel),
                }
            )
            print(
                f"  N={nsteps:4d} | v09={1e3 * t_v09:7.2f} ms | "
                f"v13={1e3 * t_v13:7.2f} ms | speedup={sp:5.2f}x | |diff|={max_diff:.2e}"
            )
        out[f"threads_{nt}"] = rows
    return out


def run_thread_scaling_sweep(
    ds_label: str,
    arrays: tuple,
    max_threads: int,
    repeats: int,
) -> dict:
    """Sweep num_threads in [1, 6, 8, 10, 12, 14, 16, 22] under guided and dynamic."""
    threads = [t for t in THREAD_LADDER if t <= max_threads]
    if max_threads not in threads:
        threads.append(max_threads)

    out: dict[str, dict] = {}
    for sched in ("guided", "dynamic"):
        sched_map: dict[str, list[dict]] = {}
        print(f"\n  [Thread Scaling Sweep on {ds_label} (Richardson K=4 vs v09, schedule={sched})]")
        for nsteps in SCALING_N_LADDER:
            rows: list[dict] = []
            t1_v13 = None
            for nt in threads:
                par = nt > 1
                t_v09, _ = time_median(
                    lambda n=nsteps, t=nt, sc=sched, p=par: v09.price_batch_parallel_lr_richardson(
                        *arrays, nsteps=n, exercise="american",
                        parallel=p, num_threads=t, schedule=sc,
                    ),
                    repeats=repeats,
                )
                t_v13, _ = time_median(
                    lambda n=nsteps, t=nt, sc=sched, p=par: v13.price_batch_lr_richardson_multistep_fused(
                        *arrays, nsteps=n, exercise="american", k_fuse=4,
                        parallel=p, num_threads=t, schedule=sc,
                    ),
                    repeats=repeats,
                )
                if t1_v13 is None:
                    t1_v13 = t_v13
                sp_vs_v09 = t_v09 / t_v13 if t_v13 > 0.0 else float("nan")
                par_scale = t1_v13 / t_v13 if t_v13 > 0.0 else float("nan")
                rows.append(
                    {
                        "num_threads": int(nt),
                        "v09_ms": 1e3 * t_v09,
                        "v13_ms": 1e3 * t_v13,
                        "speedup_vs_matched_v09": float(sp_vs_v09),
                        "v13_parallel_scaling": float(par_scale),
                    }
                )
                print(
                    f"  N={nsteps:4d} | T={nt:2d} | v09={1e3 * t_v09:7.2f} ms | "
                    f"v13={1e3 * t_v13:7.2f} ms | vs_v09={sp_vs_v09:5.2f}x | scale={par_scale:5.2f}x"
                )
            sched_map[f"N{nsteps}"] = rows
        out[sched] = sched_map
    return out


def _validate_json_out(json_out: Path | None) -> None:
    if json_out is None:
        return
    resolved = json_out.resolve()
    root_resolved = ROOT.resolve()
    if resolved == root_resolved or root_resolved in resolved.parents:
        raise ValueError(
            f"--json-out must be outside faster-binomial-trees/ (got {resolved})"
        )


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
        default=12,
        help="Primary multi-core thread count for Pareto and ablations (default: 12)",
    )
    parser.add_argument(
        "--max-threads",
        type=int,
        default=os.cpu_count() or 1,
        help="Maximum OpenMP thread count for thread-scaling sweep (default: logical CPUs)",
    )
    parser.add_argument(
        "--schedule",
        type=str,
        default="guided",
        choices=("guided", "dynamic", "static"),
        help="OpenMP schedule for primary Pareto and ablation sweeps (default: guided)",
    )
    parser.add_argument(
        "--skip-scaling",
        action="store_true",
        help="Skip full multi-schedule thread-scaling sweep for faster runs",
    )
    parser.add_argument(
        "--json-out",
        type=Path,
        default=None,
        help="Optional output path to save raw JSON results (must be outside faster-binomial-trees/)",
    )
    args = parser.parse_args()
    _validate_json_out(args.json_out)

    base_df = pd.read_parquet(PROC_DIR / "benchmark_chain.parquet")
    hdiv_df = pd.read_parquet(PROC_DIR / "benchmark_chain_high_div.parquet")
    base_arrays = prepare_arrays(base_df)
    hdiv_arrays = prepare_arrays(hdiv_df)
    base_ref = np.ascontiguousarray(base_df["ref_price"].to_numpy(dtype=np.float64))
    hdiv_ref = np.ascontiguousarray(hdiv_df["ref_price"].to_numpy(dtype=np.float64))

    pareto_threads = []
    for t in (1, 8, args.threads):
        if t <= args.max_threads and t not in pareto_threads:
            pareto_threads.append(t)
    ablation_threads = [1]
    if args.threads > 1 and args.threads <= args.max_threads:
        ablation_threads.append(args.threads)

    pareto_payload: dict[str, dict] = {}
    for nt in pareto_threads:
        pareto_payload[f"threads_{nt}"] = {
            "benchmark_chain": run_pareto_sweep(
                "benchmark_chain", base_arrays, base_ref, nt, args.schedule, args.repeats
            ),
            "benchmark_chain_high_div": run_pareto_sweep(
                "benchmark_chain_high_div", hdiv_arrays, hdiv_ref, nt, args.schedule, args.repeats
            ),
        }

    ablations_payload = {
        "k_width": {
            "benchmark_chain": run_k_width_ablation(
                "benchmark_chain", base_arrays, ablation_threads, args.schedule, args.repeats
            ),
            "benchmark_chain_high_div": run_k_width_ablation(
                "benchmark_chain_high_div", hdiv_arrays, ablation_threads, args.schedule, args.repeats
            ),
        },
        "zone3_fusion": {
            "benchmark_chain": run_zone3_ablation(
                "benchmark_chain", base_arrays, ablation_threads, args.schedule, args.repeats
            ),
            "benchmark_chain_high_div": run_zone3_ablation(
                "benchmark_chain_high_div", hdiv_arrays, ablation_threads, args.schedule, args.repeats
            ),
        },
        "min_fuse_len": {
            "benchmark_chain": run_min_fuse_len_ablation(
                "benchmark_chain", base_arrays, args.threads, args.schedule, args.repeats
            ),
            "benchmark_chain_high_div": run_min_fuse_len_ablation(
                "benchmark_chain_high_div", hdiv_arrays, args.threads, args.schedule, args.repeats
            ),
        },
        "european_ceiling": {
            "benchmark_chain": run_european_ceiling(
                "benchmark_chain", base_arrays, ablation_threads, args.schedule, args.repeats
            ),
        },
    }

    scaling_payload = None
    if not args.skip_scaling:
        scaling_payload = {
            "benchmark_chain": run_thread_scaling_sweep(
                "benchmark_chain", base_arrays, args.max_threads, args.repeats
            ),
            "benchmark_chain_high_div": run_thread_scaling_sweep(
                "benchmark_chain_high_div", hdiv_arrays, args.max_threads, args.repeats
            ),
        }

    payload = {
        "cpu_count": os.cpu_count(),
        "primary_threads": args.threads,
        "max_threads": args.max_threads,
        "schedule": args.schedule,
        "repeats": args.repeats,
        "pareto": pareto_payload,
        "ablations": ablations_payload,
        "scaling": scaling_payload,
    }

    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        print(f"\nSaved Step 13 benchmark JSON to {args.json_out}")


if __name__ == "__main__":
    main()
