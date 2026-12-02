"""Step 12 benchmark: Hybrid-Core LPT Scheduling + MXCSR FTZ/DAZ + FMA (v12 vs v09).

Evaluates `v12_lr_hybrid_ftz_fma` against the Step 8 baseline (`v09_batch_parallel_lr`)
across both full 8,169-contract SPY benchmark chains:
  - data/processed/benchmark_chain.parquet (q = 0.013)
  - data/processed/benchmark_chain_high_div.parquet (q = 0.050)

Benchmark matrix:
  1. Pareto step-ladder comparison (N in 21, 31, 51, 71, 101, 201; auto-extending
     to 301, 401 if needed for RMSE <= 1e-4) comparing v12 against both v09 default
     (num_threads=0, guided) and v09 thread-tuned (num_threads=14, dynamic), plus
     plain LR baselines and time-to-tolerance crossings at 1e-2, 1e-3, 1e-4.
  2. Thread-count sweep over [1, 6, 10, 12, 14, 16, 22] and schedule/chunk-size
     sweep over (dynamic, guided, static) x (4, 8, 16, 32, 64).
  3. Full factorized ablation matrix (Rows S0..S2 at t=1 and Rows A..F at t=14/22)
     separating thread-cap, FMA, FTZ/DAZ, and LPT contributions, plus pure LPT
     counting-sort overhead timing.
  4. Dedicated LPT stress benchmark (high-div SPY chain with 2% = 163 tail rows
     replaced by verified finite Bucket 7 log-space contracts) and dedicated
     FTZ/DAZ subnormal stress benchmark (deep-OTM subnormal-heavy synthetic slice).
  5. Codegen and runtime telemetry verification (objdump -d vfmadd* counts for
     v09 vs v12, v12_runtime_info, inspect_lpt_buckets, count_lr_fallbacks, and
     probe_mxcsr_lifecycle + host NumPy subnormal preservation).

Measurement hygiene:
  - Pins BLAS threads (OPENBLAS/MKL/NUMEXPR=1) and MPLCONFIGDIR=/tmp/mplconfig
    before importing NumPy/Pandas.
  - Extracts contiguous int8/float64 arrays outside timed loops.
  - 1 untimed warmup call per configuration followed by median of 7 timed runs
    via time.perf_counter() with GC paused.
  - Saves JSON strictly outside faster-binomial-trees/ (default:
    ../results/step-12-hybrid-ftz-fma-benchmark.json).
"""

import os

# Pin BLAS/numexpr threads and matplotlib config BEFORE importing numpy/pandas
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")
os.environ.setdefault("MPLCONFIGDIR", "/tmp/mplconfig")

import argparse
import gc
import json
from pathlib import Path
import re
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
DEFAULT_JSON_OUT = PROJECT_ROOT / "results" / "step-12-hybrid-ftz-fma-benchmark.json"

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'engines'))

from scripts.data.accuracy_metrics import compute_error_metrics  # noqa: E402
import v09_batch_parallel_lr as v09  # noqa: E402
import v12_lr_hybrid_ftz_fma as v12  # noqa: E402

BASE_N_LADDER = (21, 31, 51, 71, 101, 201)
EXTENDED_N_LADDER = (301, 401)
THREAD_SWEEP_LIST = (1, 6, 10, 12, 14, 16, 22)
SCHEDULE_LIST = ("dynamic", "guided", "static")
CHUNK_SIZE_LIST = (4, 8, 16, 32, 64)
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


def compute_pareto_frontier(records: list[dict], metric_key: str = "rms_error") -> list[dict]:
    """Return non-dominated (elapsed_ms, metric_key) points sorted by elapsed_ms."""
    ordered = sorted(records, key=lambda r: (float(r["elapsed_ms"]), float(r[metric_key])))
    frontier: list[dict] = []
    best_err = float("inf")
    for rec in ordered:
        err = float(rec[metric_key])
        if err < best_err:
            best_err = err
            frontier.append(
                {
                    "nsteps": int(rec["nsteps"]),
                    "elapsed_ms": float(rec["elapsed_ms"]),
                    metric_key: err,
                }
            )
    return frontier


def count_fma_instructions(so_pattern: str) -> dict:
    """Inspect compiled shared object with objdump -d and count FMA instructions."""
    matches = sorted(ROOT.glob(so_pattern))
    if not matches:
        return {"so_file": None, "all_fma": None, "packed_pd_fma": None, "scalar_sd_fma": None}
    so_path = matches[0]
    proc = subprocess.run(
        ["objdump", "-d", str(so_path)],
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


def collect_codegen_and_telemetry(
    base_arrays: tuple,
    hdiv_arrays: tuple,
) -> dict:
    """Verify FMA assembly counts, runtime info, LPT buckets, fallbacks, and MXCSR."""
    runtime_info = v12.v12_runtime_info()
    v12_fma = count_fma_instructions("v12_lr_hybrid_ftz_fma*.so")
    v09_fma = count_fma_instructions("v09_batch_parallel_lr*.so")

    mxcsr_probes = {}
    all_mxcsr_ok = True
    has_mxcsr = bool(runtime_info["has_mxcsr"])
    for nt in (0, 1, 4, 12, 14):
        probe = v12.probe_mxcsr_lifecycle(num_threads=nt, use_ftz_daz=True)
        actual = probe["actual_threads"]
        host_ok = probe["host_before"] == probe["host_after"]
        during_ok = (
            all((v & 0x8040) == 0x8040 for v in probe["worker_during"])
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
            "requested_threads": probe["requested_threads"],
            "actual_threads": actual,
            "host_preserved": host_ok,
            "all_workers_ftz_daz_active": during_ok,
            "all_workers_restored": restore_ok,
            "passed": ok,
        }

    sub_min = float(np.ldexp(np.float64(1.0), -1074))
    host_subnormal_intact = sub_min > 0.0

    lpt_buckets: dict[str, dict] = {}
    lr_fallbacks: dict[str, dict] = {}
    for label, arrays in (("benchmark_chain", base_arrays), ("benchmark_chain_high_div", hdiv_arrays)):
        lpt_buckets[label] = {}
        lr_fallbacks[label] = {}
        for nsteps in (51, 101, 201):
            binfo = v12.inspect_lpt_buckets(*arrays, nsteps=nsteps, exercise="american")
            lpt_buckets[label][f"N{nsteps}"] = {
                "n_total": int(binfo["n_total"]),
                "counts": [int(c) for c in binfo["counts"]],
            }
            lr_fallbacks[label][f"N{nsteps}"] = v12.count_lr_fallbacks(*arrays, nsteps=nsteps)

    print("\n  [Codegen & Telemetry Verification]")
    print(
        f"  runtime_info: fp_contract_fast={runtime_info['fp_contract_fast']}, "
        f"has_mxcsr={runtime_info['has_mxcsr']}, omp_max={runtime_info['omp_max_threads']}, "
        f"default_hybrid_threads={runtime_info['default_hybrid_threads']}"
    )
    print(
        f"  objdump FMA : v12={v12_fma['all_fma']} total ({v12_fma['packed_pd_fma']} pd, "
        f"{v12_fma['scalar_sd_fma']} sd) | v09={v09_fma['all_fma']} total"
    )
    print(
        f"  MXCSR safety: all_probes_passed={all_mxcsr_ok}, "
        f"host_subnormal_intact={host_subnormal_intact}"
    )

    return {
        "runtime_info": runtime_info,
        "objdump_fma": {"v12": v12_fma, "v09": v09_fma},
        "mxcsr_probes": mxcsr_probes,
        "all_mxcsr_probes_passed": all_mxcsr_ok,
        "host_subnormal_intact": host_subnormal_intact,
        "lpt_buckets": lpt_buckets,
        "lr_fallbacks": lr_fallbacks,
    }


def run_pareto_step_ladder(
    ds_label: str,
    arrays: tuple,
    ref_prices: np.ndarray,
    tuned_threads: int,
    repeats: int,
) -> dict:
    """Benchmark v12 vs v09 (default and tuned-thread) across the step ladder."""
    n_opts = len(arrays[1])
    callput = arrays[0]

    # Check if we need extended N=(301, 401) to reach RMSE <= 1e-4
    probe_201 = v12.price_batch_hybrid_lr_richardson(
        *arrays, nsteps=201, exercise="american", num_threads=0
    )
    m_201 = compute_error_metrics(probe_201, ref_prices, callput=callput)
    ladder = BASE_N_LADDER + EXTENDED_N_LADDER if m_201["rms_error"] > 1e-4 else BASE_N_LADDER

    configs = [
        (
            "v09_lr_richardson_default",
            lambda n: v09.price_batch_parallel_lr_richardson(
                *arrays, nsteps=n, exercise="american",
                parallel=True, num_threads=0, schedule="guided",
            ),
        ),
        (
            "v09_lr_richardson_tuned",
            lambda n: v09.price_batch_parallel_lr_richardson(
                *arrays, nsteps=n, exercise="american",
                parallel=True, num_threads=tuned_threads, schedule="dynamic",
            ),
        ),
        (
            "v12_lr_richardson",
            lambda n: v12.price_batch_hybrid_lr_richardson(
                *arrays, nsteps=n, exercise="american",
                parallel=True, num_threads=0, schedule="dynamic",
                chunk_size=16, use_lpt=True, use_ftz_daz=True,
            ),
        ),
        (
            "v09_lr_plain_default",
            lambda n: v09.price_batch_parallel_lr(
                *arrays, nsteps=n, exercise="american", use_bbs=False,
                parallel=True, num_threads=0, schedule="guided",
            ),
        ),
        (
            "v09_lr_plain_tuned",
            lambda n: v09.price_batch_parallel_lr(
                *arrays, nsteps=n, exercise="american", use_bbs=False,
                parallel=True, num_threads=tuned_threads, schedule="dynamic",
            ),
        ),
        (
            "v12_lr_plain",
            lambda n: v12.price_batch_hybrid_lr(
                *arrays, nsteps=n, exercise="american", use_bbs=False,
                parallel=True, num_threads=0, schedule="dynamic",
                chunk_size=16, use_lpt=True, use_ftz_daz=True,
            ),
        ),
    ]

    print(
        f"\n  [Pareto Step-Ladder on {ds_label} ({n_opts:,} contracts, "
        f"ladder={ladder}, tuned_threads={tuned_threads})]"
    )
    print(
        f"  {'Model':26s} | {'N':>4s} | {'Time ms':>8s} | {'us/opt':>7s} | "
        f"{'Opts/sec':>11s} | {'RMS err':>9s} | {'Max|Err|':>9s} | {'P99 err':>9s}"
    )
    print("  " + "-" * 105)

    results: dict[str, dict] = {}
    cached_v09_prices: dict[tuple[str, int], np.ndarray] = {}

    for model_name, runner in configs:
        records: list[dict] = []
        is_plain = "plain" in model_name
        ref_key_family = "plain" if is_plain else "richardson"

        for nsteps in ladder:
            elapsed_s, prices_obj = time_median(lambda n=nsteps: runner(n), repeats=repeats)
            prices = np.asarray(prices_obj, dtype=np.float64)
            metrics = compute_error_metrics(prices, ref_prices, callput=callput)
            if metrics["n_nan_or_inf"] != 0:
                raise RuntimeError(f"{model_name} N={nsteps} produced NaN/Inf on {ds_label}")

            if model_name.startswith("v09_") and "tuned" in model_name:
                cached_v09_prices[(ref_key_family, nsteps)] = prices

            rec = {
                "nsteps": int(nsteps),
                "elapsed_ms": 1e3 * elapsed_s,
                "us_per_opt": 1e6 * elapsed_s / n_opts,
                "opts_per_s": n_opts / elapsed_s,
                "rms_error": float(metrics["rms_error"]),
                "max_abs_error": float(metrics["max_abs_error"]),
                "mae": float(metrics["mae"]),
                "p99_abs_error": float(metrics["p99_abs_error"]),
                "filtered_mape": float(metrics["filtered_mape"]),
                "n_nan_or_inf": int(metrics["n_nan_or_inf"]),
            }
            if model_name.startswith("v12_") and (ref_key_family, nsteps) in cached_v09_prices:
                ref_v09 = cached_v09_prices[(ref_key_family, nsteps)]
                rec["max_abs_diff_vs_v09"] = float(np.max(np.abs(prices - ref_v09)))

            print(
                f"  {model_name:26s} | {nsteps:4d} | {rec['elapsed_ms']:8.3f} | "
                f"{rec['us_per_opt']:7.2f} | {rec['opts_per_s']:11,.0f} | "
                f"{rec['rms_error']:9.2e} | {rec['max_abs_error']:9.2e} | "
                f"{rec['p99_abs_error']:9.2e}"
            )
            records.append(rec)

        results[model_name] = {
            "records": records,
            "dollar_crossings": score_crossings(records, "rms_error", DOLLAR_TOLS),
            "pareto_frontier": compute_pareto_frontier(records, "rms_error"),
        }

    # Summarize direct speedups for Richardson at each N
    speedup_summary = {}
    v12_recs = {r["nsteps"]: r for r in results["v12_lr_richardson"]["records"]}
    v09_def_recs = {r["nsteps"]: r for r in results["v09_lr_richardson_default"]["records"]}
    v09_tun_recs = {r["nsteps"]: r for r in results["v09_lr_richardson_tuned"]["records"]}
    for nsteps in ladder:
        t_v12 = v12_recs[nsteps]["elapsed_ms"]
        t_def = v09_def_recs[nsteps]["elapsed_ms"]
        t_tun = v09_tun_recs[nsteps]["elapsed_ms"]
        speedup_summary[f"N{nsteps}"] = {
            "v12_ms": t_v12,
            "v09_default_ms": t_def,
            "v09_tuned_ms": t_tun,
            "speedup_vs_v09_default": t_def / t_v12 if t_v12 > 0.0 else float("nan"),
            "speedup_vs_v09_tuned": t_tun / t_v12 if t_v12 > 0.0 else float("nan"),
        }
    results["richardson_speedup_summary"] = speedup_summary
    return results


def run_thread_and_schedule_sweep(
    ds_label: str,
    arrays: tuple,
    tuned_threads: int,
    max_threads: int,
    repeats: int,
) -> dict:
    """Measure v09 and v12 across thread counts, schedules, and chunk sizes."""
    n_opts = len(arrays[1])
    threads = [t for t in THREAD_SWEEP_LIST if t <= max_threads]
    if max_threads not in threads:
        threads.append(max_threads)

    print(f"\n  [Thread-Count & Schedule Sweep on {ds_label} ({n_opts:,} contracts)]")
    thread_sweep: dict[str, dict] = {}
    for nsteps in (51, 101, 201):
        n_key = f"N{nsteps}"
        thread_sweep[n_key] = {}
        for sched in SCHEDULE_LIST:
            v09_rows = []
            v12_rows = []
            for nt in threads:
                t_v09, _ = time_median(
                    lambda n=nsteps, sc=sched, t=nt: v09.price_batch_parallel_lr_richardson(
                        *arrays, nsteps=n, exercise="american",
                        parallel=(t > 1), num_threads=t, schedule=sc,
                    ),
                    repeats=repeats,
                )
                t_v12, _ = time_median(
                    lambda n=nsteps, sc=sched, t=nt: v12.price_batch_hybrid_lr_richardson(
                        *arrays, nsteps=n, exercise="american",
                        parallel=(t > 1), num_threads=t, schedule=sc,
                        chunk_size=16, use_lpt=True, use_ftz_daz=True,
                    ),
                    repeats=repeats,
                )
                v09_rows.append({"num_threads": int(nt), "elapsed_ms": 1e3 * t_v09})
                v12_rows.append({"num_threads": int(nt), "elapsed_ms": 1e3 * t_v12})
            thread_sweep[n_key][sched] = {"v09": v09_rows, "v12": v12_rows}
            v12_str = ", ".join(f"t{r['num_threads']}={r['elapsed_ms']:.2f}" for r in v12_rows)
            print(f"  {n_key:4s} {sched:7s} v12 (ms): {v12_str}")

    print(f"\n  [Chunk-Size Sweep on {ds_label} (v12 Richardson, num_threads={tuned_threads})]")
    chunk_sweep: dict[str, dict] = {}
    for nsteps in (101, 201):
        n_key = f"N{nsteps}"
        chunk_sweep[n_key] = {}
        for sched in SCHEDULE_LIST:
            rows = []
            for cs in CHUNK_SIZE_LIST:
                t_s, _ = time_median(
                    lambda n=nsteps, sc=sched, c=cs: v12.price_batch_hybrid_lr_richardson(
                        *arrays, nsteps=n, exercise="american",
                        parallel=True, num_threads=tuned_threads,
                        schedule=sc, chunk_size=c, use_lpt=True, use_ftz_daz=True,
                    ),
                    repeats=repeats,
                )
                rows.append({"chunk_size": int(cs), "elapsed_ms": 1e3 * t_s})
            chunk_sweep[n_key][sched] = rows
            row_str = ", ".join(f"cs{r['chunk_size']}={r['elapsed_ms']:.2f}" for r in rows)
            print(f"  {n_key:4s} {sched:7s} chunk (ms): {row_str}")

    return {"thread_sweep": thread_sweep, "chunk_sweep": chunk_sweep}


def run_factorized_ablation(
    ds_label: str,
    arrays: tuple,
    tuned_threads: int,
    repeats: int,
) -> dict:
    """Run Rows S0..S2 (serial) and Rows A..F (parallel) factorized ablation table."""
    n_opts = len(arrays[1])
    print(f"\n  [Factorized Ablation Table on {ds_label} ({n_opts:,} contracts)]")
    out: dict[str, dict] = {}

    for nsteps in (101, 201):
        # Measure pure LPT counting-sort overhead
        t_lpt_sort, _ = time_median(
            lambda n=nsteps: v12.inspect_lpt_buckets(*arrays, nsteps=n, exercise="american"),
            repeats=repeats,
        )

        rows_spec = [
            (
                "S0_v09_serial_off",
                "t=1",
                lambda n=nsteps: v09.price_batch_parallel_lr_richardson(
                    *arrays, nsteps=n, exercise="american", parallel=False,
                ),
            ),
            (
                "S1_v12_serial_fma_only",
                "t=1",
                lambda n=nsteps: v12.price_batch_hybrid_lr_richardson(
                    *arrays, nsteps=n, exercise="american",
                    parallel=False, use_lpt=False, use_ftz_daz=False,
                ),
            ),
            (
                "S2_v12_serial_fma_ftz",
                "t=1",
                lambda n=nsteps: v12.price_batch_hybrid_lr_richardson(
                    *arrays, nsteps=n, exercise="american",
                    parallel=False, use_lpt=False, use_ftz_daz=True,
                ),
            ),
            (
                "A_v09_default_guided",
                "t=auto(v09)",
                lambda n=nsteps: v09.price_batch_parallel_lr_richardson(
                    *arrays, nsteps=n, exercise="american",
                    parallel=True, num_threads=0, schedule="guided",
                ),
            ),
            (
                "B_v09_tuned_dynamic",
                f"t={tuned_threads}",
                lambda n=nsteps: v09.price_batch_parallel_lr_richardson(
                    *arrays, nsteps=n, exercise="american",
                    parallel=True, num_threads=tuned_threads, schedule="dynamic",
                ),
            ),
            (
                "C_v12_fma_only",
                f"t={tuned_threads}",
                lambda n=nsteps: v12.price_batch_hybrid_lr_richardson(
                    *arrays, nsteps=n, exercise="american",
                    parallel=True, num_threads=tuned_threads,
                    schedule="dynamic", chunk_size=16,
                    use_lpt=False, use_ftz_daz=False,
                ),
            ),
            (
                "D_v12_fma_ftz",
                f"t={tuned_threads}",
                lambda n=nsteps: v12.price_batch_hybrid_lr_richardson(
                    *arrays, nsteps=n, exercise="american",
                    parallel=True, num_threads=tuned_threads,
                    schedule="dynamic", chunk_size=16,
                    use_lpt=False, use_ftz_daz=True,
                ),
            ),
            (
                "E_v12_fma_lpt",
                f"t={tuned_threads}",
                lambda n=nsteps: v12.price_batch_hybrid_lr_richardson(
                    *arrays, nsteps=n, exercise="american",
                    parallel=True, num_threads=tuned_threads,
                    schedule="dynamic", chunk_size=16,
                    use_lpt=True, use_ftz_daz=False,
                ),
            ),
            (
                "F_v12_full_stack_auto",
                "t=auto(v12)",
                lambda n=nsteps: v12.price_batch_hybrid_lr_richardson(
                    *arrays, nsteps=n, exercise="american",
                    parallel=True, num_threads=0,
                    schedule="dynamic", chunk_size=16,
                    use_lpt=True, use_ftz_daz=True,
                ),
            ),
        ]

        rows_res: dict[str, dict] = {}
        print(f"  N={nsteps} (LPT counting-sort overhead: {1e3 * t_lpt_sort:.4f} ms)")
        for row_id, t_desc, runner in rows_spec:
            elapsed_s, _ = time_median(runner, repeats=repeats)
            rows_res[row_id] = {
                "threads_label": t_desc,
                "elapsed_ms": 1e3 * elapsed_s,
                "us_per_opt": 1e6 * elapsed_s / n_opts,
                "opts_per_s": n_opts / elapsed_s,
            }
            print(
                f"    {row_id:24s} ({t_desc:11s}) | {1e3 * elapsed_s:8.3f} ms | "
                f"{1e6 * elapsed_s / n_opts:6.2f} us/opt"
            )

        s0 = rows_res["S0_v09_serial_off"]["elapsed_ms"]
        s1 = rows_res["S1_v12_serial_fma_only"]["elapsed_ms"]
        s2 = rows_res["S2_v12_serial_fma_ftz"]["elapsed_ms"]
        ra = rows_res["A_v09_default_guided"]["elapsed_ms"]
        rb = rows_res["B_v09_tuned_dynamic"]["elapsed_ms"]
        rf = rows_res["F_v12_full_stack_auto"]["elapsed_ms"]

        out[f"N{nsteps}"] = {
            "lpt_sort_overhead_ms": 1e3 * t_lpt_sort,
            "rows": rows_res,
            "derived_speedups": {
                "serial_fma_vs_v09": s0 / s1 if s1 > 0.0 else float("nan"),
                "serial_fma_ftz_vs_v09": s0 / s2 if s2 > 0.0 else float("nan"),
                "parallel_full_vs_v09_default": ra / rf if rf > 0.0 else float("nan"),
                "parallel_full_vs_v09_tuned": rb / rf if rf > 0.0 else float("nan"),
            },
        }
    return out


def run_stress_benchmarks(
    hdiv_arrays: tuple,
    tuned_threads: int,
    repeats: int,
) -> dict:
    """Run dedicated LPT Bucket 7 tail stress and FTZ/DAZ subnormal stress benchmarks."""
    # 1. LPT stress: replace last 2% (163 rows) of high-div SPY chain with Bucket 7 log-space puts
    cp, S, K, r, T, sig, q = (arr.copy() for arr in hdiv_arrays)
    n = len(cp)
    n_heavy = max(1, int(round(0.02 * n)))
    cp[-n_heavy:] = -1
    S[-n_heavy:] = 100.0
    K[-n_heavy:] = 100.0
    r[-n_heavy:] = 0.05
    T[-n_heavy:] = 5.0
    sig[-n_heavy:] = 18.0
    q[-n_heavy:] = 0.0
    stress_arrays = (cp, S, K, r, T, sig, q)

    binfo = v12.inspect_lpt_buckets(*stress_arrays, nsteps=101, exercise="american")
    print(
        f"\n  [LPT Stress Benchmark: {n_heavy}/{n} tail Bucket-7 log-space rows, "
        f"N=101, threads={tuned_threads}]"
    )
    lpt_stress: dict[str, object] = {
        "n_total": int(n),
        "n_tail_bucket7": int(n_heavy),
        "bucket_counts": [int(c) for c in binfo["counts"]],
        "schedules": {},
    }
    for sched in SCHEDULE_LIST:
        t_on, p_on = time_median(
            lambda sc=sched: v12.price_batch_hybrid_lr_richardson(
                *stress_arrays, nsteps=101, exercise="american",
                parallel=True, num_threads=tuned_threads,
                schedule=sc, chunk_size=16, use_lpt=True, use_ftz_daz=True,
            ),
            repeats=repeats,
        )
        t_off, p_off = time_median(
            lambda sc=sched: v12.price_batch_hybrid_lr_richardson(
                *stress_arrays, nsteps=101, exercise="american",
                parallel=True, num_threads=tuned_threads,
                schedule=sc, chunk_size=16, use_lpt=False, use_ftz_daz=True,
            ),
            repeats=repeats,
        )
        p_on_arr = np.asarray(p_on, dtype=np.float64)
        p_off_arr = np.asarray(p_off, dtype=np.float64)
        if not (np.all(np.isfinite(p_on_arr)) and np.all(np.isfinite(p_off_arr))):
            raise RuntimeError(f"Non-finite price in LPT stress test ({sched})")
        max_diff = float(np.max(np.abs(p_on_arr - p_off_arr)))
        speedup = t_off / t_on if t_on > 0.0 else float("nan")
        lpt_stress["schedules"][sched] = {
            "use_lpt_true_ms": 1e3 * t_on,
            "use_lpt_false_ms": 1e3 * t_off,
            "lpt_speedup": speedup,
            "max_abs_diff": max_diff,
        }
        print(
            f"    sched={sched:7s} | lpt=False: {1e3 * t_off:7.3f} ms | "
            f"lpt=True: {1e3 * t_on:7.3f} ms | speedup={speedup:5.2f}x | max_diff={max_diff:.1e}"
        )

    # 2. FTZ/DAZ stress: deep-OTM subnormal-heavy synthetic slice
    n_sub = 4096
    cp_sub = np.tile(np.array([1, -1, 1, -1], dtype=np.int8), n_sub // 4)
    S_sub = np.tile(np.array([100.0, 400.0, 100.0, 500.0], dtype=np.float64), n_sub // 4)
    K_sub = np.tile(np.array([400.0, 100.0, 500.0, 100.0], dtype=np.float64), n_sub // 4)
    r_sub = np.full(n_sub, 0.045, dtype=np.float64)
    T_sub = np.tile(np.array([0.05, 0.05, 0.02, 0.02], dtype=np.float64), n_sub // 4)
    sig_sub = np.tile(np.array([0.05, 0.05, 0.04, 0.04], dtype=np.float64), n_sub // 4)
    q_sub = np.tile(np.array([0.013, 0.013, 0.05, 0.05], dtype=np.float64), n_sub // 4)
    sub_arrays = (cp_sub, S_sub, K_sub, r_sub, T_sub, sig_sub, q_sub)

    print(f"\n  [FTZ/DAZ Subnormal Stress Benchmark ({n_sub:,} deep-OTM contracts)]")
    ftz_stress: dict[str, dict] = {}
    for nsteps in (101, 201):
        ftz_stress[f"N{nsteps}"] = {}
        for mode_label, is_par, nt in (("serial_t1", False, 1), (f"parallel_t{tuned_threads}", True, tuned_threads)):
            t_on, p_on = time_median(
                lambda n=nsteps, p=is_par, t=nt: v12.price_batch_hybrid_lr_richardson(
                    *sub_arrays, nsteps=n, exercise="american",
                    parallel=p, num_threads=t, schedule="dynamic",
                    chunk_size=16, use_lpt=False, use_ftz_daz=True,
                ),
                repeats=repeats,
            )
            t_off, p_off = time_median(
                lambda n=nsteps, p=is_par, t=nt: v12.price_batch_hybrid_lr_richardson(
                    *sub_arrays, nsteps=n, exercise="american",
                    parallel=p, num_threads=t, schedule="dynamic",
                    chunk_size=16, use_lpt=False, use_ftz_daz=False,
                ),
                repeats=repeats,
            )
            p_on_arr = np.asarray(p_on, dtype=np.float64)
            p_off_arr = np.asarray(p_off, dtype=np.float64)
            max_diff = float(np.max(np.abs(p_on_arr - p_off_arr)))
            speedup = t_off / t_on if t_on > 0.0 else float("nan")
            ftz_stress[f"N{nsteps}"][mode_label] = {
                "use_ftz_daz_true_ms": 1e3 * t_on,
                "use_ftz_daz_false_ms": 1e3 * t_off,
                "ftz_speedup": speedup,
                "max_abs_diff": max_diff,
            }
            print(
                f"    N={nsteps:3d} {mode_label:12s} | ftz=False: {1e3 * t_off:7.3f} ms | "
                f"ftz=True: {1e3 * t_on:7.3f} ms | speedup={speedup:5.2f}x | max_diff={max_diff:.1e}"
            )

    return {"lpt_stress": lpt_stress, "ftz_daz_stress": ftz_stress}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--repeats",
        type=int,
        default=7,
        help="Number of timed repetitions per configuration (default: 7)",
    )
    parser.add_argument(
        "--tuned-threads",
        type=int,
        default=0,
        help="Thread count for tuned baseline/ablations (default: 0 -> v12 default_hybrid_threads)",
    )
    parser.add_argument(
        "--json-out",
        type=Path,
        default=DEFAULT_JSON_OUT,
        help="Output JSON path (must be outside faster-binomial-trees/)",
    )
    args = parser.parse_args()

    json_out_resolved = args.json_out.resolve()
    try:
        json_out_resolved.relative_to(ROOT.resolve())
        raise SystemExit(
            f"Refusing to write benchmark output inside code-only repo: {json_out_resolved}"
        )
    except ValueError:
        pass

    runtime_info = v12.v12_runtime_info()
    max_threads = int(runtime_info["omp_max_threads"])
    tuned_threads = (
        int(args.tuned_threads)
        if args.tuned_threads > 0
        else int(runtime_info["default_hybrid_threads"])
    )

    base_df = pd.read_parquet(PROC_DIR / "benchmark_chain.parquet")
    hdiv_df = pd.read_parquet(PROC_DIR / "benchmark_chain_high_div.parquet")
    base_arrays = prepare_arrays(base_df)
    hdiv_arrays = prepare_arrays(hdiv_df)
    base_ref = np.ascontiguousarray(base_df["ref_price"].to_numpy(dtype=np.float64))
    hdiv_ref = np.ascontiguousarray(hdiv_df["ref_price"].to_numpy(dtype=np.float64))

    telemetry = collect_codegen_and_telemetry(base_arrays, hdiv_arrays)

    payload = {
        "step": "step12_v12_hybrid_ftz_fma",
        "cpu_count": os.cpu_count(),
        "omp_max_threads": max_threads,
        "tuned_threads": tuned_threads,
        "repeats": args.repeats,
        "telemetry": telemetry,
        "pareto_step_ladder": {
            "benchmark_chain": run_pareto_step_ladder(
                "benchmark_chain", base_arrays, base_ref, tuned_threads, args.repeats
            ),
            "benchmark_chain_high_div": run_pareto_step_ladder(
                "benchmark_chain_high_div", hdiv_arrays, hdiv_ref, tuned_threads, args.repeats
            ),
        },
        "thread_and_schedule_sweep": {
            "benchmark_chain": run_thread_and_schedule_sweep(
                "benchmark_chain", base_arrays, tuned_threads, max_threads, args.repeats
            ),
            "benchmark_chain_high_div": run_thread_and_schedule_sweep(
                "benchmark_chain_high_div", hdiv_arrays, tuned_threads, max_threads, args.repeats
            ),
        },
        "factorized_ablation": {
            "benchmark_chain": run_factorized_ablation(
                "benchmark_chain", base_arrays, tuned_threads, args.repeats
            ),
            "benchmark_chain_high_div": run_factorized_ablation(
                "benchmark_chain_high_div", hdiv_arrays, tuned_threads, args.repeats
            ),
        },
        "stress_benchmarks": run_stress_benchmarks(
            hdiv_arrays, tuned_threads, args.repeats
        ),
    }

    json_out_resolved.parent.mkdir(parents=True, exist_ok=True)
    json_out_resolved.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"\nSaved Step 12 benchmark JSON to {json_out_resolved}")


if __name__ == "__main__":
    main()
