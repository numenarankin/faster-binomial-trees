"""Step 4 benchmark: Compiled naive single-core CRR (v03_crr_compiled.pyx).

Compares v01_crr_pure_python, optional v02_crr_numpy_batch, v03 scalar loop
(crr_compiled), and v03 single-call nogil batch (price_batch_compiled) across:
  - Suite A: 100-option stratified step ladder (q=0.013 and q=0.050)
  - Suite B: Full 8,169-contract chain throughput (q=0.013 and q=0.050)
  - Suite C: Accuracy vs. wall-clock time checkpoint against frozen ref_price

Usage:
  python3 scripts/benchmark_v03_crr_compiled.py
  python3 scripts/benchmark_v03_crr_compiled.py --repeats 5 --json-out ../results/v03_crr_compiled_bench.json
  python3 scripts/benchmark_v03_crr_compiled.py --skip-v01-full
"""

import os

# Enforce single-core execution for fair single-thread baseline comparisons.
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import argparse
import gc
import importlib
import json
import math
from pathlib import Path
import statistics
import sys
import time
from typing import Callable

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent.parent
PROC_DIR = ROOT.parent / "data" / "processed"
BASE_PATH = PROC_DIR / "benchmark_chain.parquet"
HIGH_DIV_PATH = PROC_DIR / "benchmark_chain_high_div.parquet"
SUBSET_BASE_PATH = PROC_DIR / "stratified_100_chain.parquet"
SUBSET_HIGH_DIV_PATH = PROC_DIR / "stratified_100_high_div.parquet"

# Recorded Step 1 full-chain N=100 baselines used when --skip-v01-full is set.
RECORDED_V01_FULL_N100_S = {
    "benchmark_chain (q=0.013)": 3.089,
    "benchmark_chain_high_div (q=0.050)": 3.051,
}

sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'engines'))
from scripts.data.accuracy_metrics import compute_error_metrics  # noqa: E402
from v01_crr_pure_python import crr_pure_python, price_batch_pure_python  # noqa: E402
import v03_crr_compiled  # noqa: E402
from v03_crr_compiled import crr_compiled, price_batch_compiled  # noqa: E402


def load_v02_batch_fn():
    """Optionally load Step 3 NumPy batch pricer if present in the repo."""
    try:
        mod = importlib.import_module("v02_crr_numpy_batch")
    except ModuleNotFoundError:
        return None
    for attr in ("price_batch_numpy", "price_batch_crr_numpy", "crr_numpy_batch"):
        fn = getattr(mod, attr, None)
        if callable(fn):
            return fn
    return None


def df_to_arrays(df: pd.DataFrame):
    """Extract contiguous typed NumPy arrays outside the timed pricing region."""
    callput = np.ascontiguousarray(
        np.where(df["option_type"].to_numpy() == "call", 1, -1),
        dtype=np.int8,
    )
    S = np.ascontiguousarray(df["S"].to_numpy(dtype=np.float64))
    K = np.ascontiguousarray(df["K"].to_numpy(dtype=np.float64))
    r = np.ascontiguousarray(df["r"].to_numpy(dtype=np.float64))
    T = np.ascontiguousarray(df["T"].to_numpy(dtype=np.float64))
    sigma = np.ascontiguousarray(df["sigma"].to_numpy(dtype=np.float64))
    q = np.ascontiguousarray(df["q"].to_numpy(dtype=np.float64))
    return callput, S, K, r, T, sigma, q


def run_v03_scalar_loop(arrays, nsteps: int, exercise: str = "american") -> np.ndarray:
    """Invoke v03_crr_compiled.crr_compiled in a Python loop to isolate dispatch cost."""
    callput, S, K, r, T, sigma, q = arrays
    n = len(S)
    out = np.empty(n, dtype=np.float64)
    for i in range(n):
        out[i] = crr_compiled(
            int(callput[i]),
            float(S[i]),
            float(K[i]),
            float(r[i]),
            float(T[i]),
            float(sigma[i]),
            divrate=float(q[i]),
            nsteps=nsteps,
            exercise=exercise,
        )
    return out


def time_adaptive_median(
    fn: Callable[[], object],
    repeats: int = 5,
    min_sample_s: float = 0.02,
    disable_gc: bool = True,
) -> tuple[float, np.ndarray, int]:
    """Run 1 untimed warmup, calibrate n_iter for >=20ms/sample, return median."""
    if repeats < 1:
        raise ValueError(f"repeats must be >= 1, got {repeats}")

    # Untimed warmup call (also measures single-call duration for calibration).
    t0 = time.perf_counter()
    res = fn()
    t_warm = time.perf_counter() - t0

    n_iter = max(1, int(math.ceil(min_sample_s / max(t_warm, 1e-6))))
    times: list[float] = []

    was_gc = gc.isenabled()
    if disable_gc:
        gc.disable()
    try:
        for _ in range(repeats):
            t_start = time.perf_counter()
            for _ in range(n_iter):
                res = fn()
            elapsed = time.perf_counter() - t_start
            times.append(elapsed / n_iter)
    finally:
        if disable_gc and was_gc:
            gc.enable()

    return statistics.median(times), np.asarray(res, dtype=np.float64), n_iter


def verify_parity(
    p_v03: np.ndarray,
    p_v01: np.ndarray,
    label: str,
    nsteps: int,
    strict_abs_ceiling: float | None = 1e-11,
) -> float:
    """Assert finiteness and parity vs v01 before reporting benchmark timings."""
    if not np.all(np.isfinite(p_v03)):
        raise AssertionError(f"Non-finite v03 prices in {label} at N={nsteps}")
    max_diff = float(np.max(np.abs(p_v03 - p_v01)))
    if not np.allclose(p_v03, p_v01, atol=1e-11, rtol=5e-13):
        raise AssertionError(
            f"Parity mismatch in {label} at N={nsteps}: max_diff={max_diff:.3e}"
        )
    if strict_abs_ceiling is not None and max_diff > strict_abs_ceiling:
        raise AssertionError(
            f"Strict parity exceeded in {label} at N={nsteps}: "
            f"max_diff={max_diff:.3e} > {strict_abs_ceiling:.1e}"
        )
    return max_diff


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--ladder",
        type=int,
        nargs="+",
        default=[50, 100, 200, 500],
        help="Step counts N for Suite A (100-option stratified subset)",
    )
    parser.add_argument(
        "--full-ladder",
        type=int,
        nargs="+",
        default=[50, 100, 200, 500, 1000],
        help="Step counts N for Suite B (full 8,169-contract throughput)",
    )
    parser.add_argument(
        "--accuracy-ladder",
        type=int,
        nargs="+",
        default=[50, 100, 200, 500, 1000, 2000],
        help="Step counts N for Suite C (accuracy vs wall-clock time)",
    )
    parser.add_argument(
        "--repeats",
        type=int,
        default=5,
        help="Number of adaptive timed samples per point (median reported)",
    )
    parser.add_argument(
        "--skip-v01-full",
        action="store_true",
        help="Use Step 1 recorded full-chain N=100 timings instead of running live v01",
    )
    parser.add_argument(
        "--json-out",
        type=Path,
        default=None,
        help="Optional path to save raw JSON results (outside faster-binomial-trees/)",
    )
    args = parser.parse_args()

    module_file = getattr(v03_crr_compiled, "__file__", "")
    if not module_file.endswith(".so"):
        raise RuntimeError(f"v03_crr_compiled must be a compiled .so, got {module_file!r}")

    v02_batch_fn = load_v02_batch_fn()

    sub_base = pd.read_parquet(SUBSET_BASE_PATH)
    sub_high = pd.read_parquet(SUBSET_HIGH_DIV_PATH)
    df_base = pd.read_parquet(BASE_PATH)
    df_high = pd.read_parquet(HIGH_DIV_PATH)

    print(f"Loaded v03 compiled module: {module_file}")
    print(f"Loaded v02 NumPy batch:     {v02_batch_fn.__module__ if v02_batch_fn else 'not present'}")
    print(f"Timing protocol:            adaptive >=20ms/sample, median of {args.repeats} samples")

    results = {
        "metadata": {
            "v03_module_file": module_file,
            "v02_available": v02_batch_fn is not None,
            "repeats": args.repeats,
            "skip_v01_full": args.skip_v01_full,
        },
        "suite_a_stratified_100": [],
        "suite_b_full_chain": [],
        "suite_c_accuracy_vs_time": [],
    }

    # ------------------------------------------------------------------
    # Suite A: 100-Option Stratified Step Ladder
    # ------------------------------------------------------------------
    for ds_label, sub_df in [
        ("stratified_100_base (q=0.013)", sub_base),
        ("stratified_100_high_div (q=0.050)", sub_high),
    ]:
        arrays = df_to_arrays(sub_df)
        n_opts = len(sub_df)
        print(f"\n=== Suite A: {ds_label} ({n_opts} opts, median of {args.repeats}) ===")
        print(
            f"{'N':>5s} | {'v01 (ms/opt)':>12s} | {'v02 (ms/opt)':>12s} | "
            f"{'v03 sc (ms/opt)':>15s} | {'v03 bt (ms/opt)':>15s} | "
            f"{'v03/v01':>8s} | {'bt/sc':>6s} | {'Max |diff|':>10s}"
        )
        print("-" * 102)

        for N in args.ladder:
            t_v01, p_v01, _ = time_adaptive_median(
                lambda: price_batch_pure_python(*arrays, nsteps=N, exercise="american"),
                repeats=args.repeats,
            )

            if v02_batch_fn is not None:
                t_v02, p_v02, _ = time_adaptive_median(
                    lambda: v02_batch_fn(*arrays, nsteps=N, exercise="american"),
                    repeats=args.repeats,
                )
                verify_parity(p_v02, p_v01, f"v02 {ds_label}", N, strict_abs_ceiling=1e-10)
                v02_ms = 1e3 * t_v02 / n_opts
                v02_str = f"{v02_ms:12.5f}"
            else:
                t_v02 = None
                v02_ms = None
                v02_str = f"{'N/A':>12s}"

            t_v03_sc, p_v03_sc, n_iter_sc = time_adaptive_median(
                lambda: run_v03_scalar_loop(arrays, nsteps=N, exercise="american"),
                repeats=args.repeats,
            )
            t_v03_bt, p_v03_bt, n_iter_bt = time_adaptive_median(
                lambda: price_batch_compiled(*arrays, nsteps=N, exercise="american"),
                repeats=args.repeats,
            )

            strict_lim = 1e-11 if N <= 500 else None
            max_diff = verify_parity(p_v03_bt, p_v01, ds_label, N, strict_abs_ceiling=strict_lim)
            if not np.array_equal(p_v03_bt, p_v03_sc):
                raise AssertionError(f"v03 batch != scalar loop in {ds_label} at N={N}")

            v01_ms = 1e3 * t_v01 / n_opts
            v03_sc_ms = 1e3 * t_v03_sc / n_opts
            v03_bt_ms = 1e3 * t_v03_bt / n_opts
            speedup_v01 = t_v01 / t_v03_bt
            speedup_bt_sc = t_v03_sc / t_v03_bt

            print(
                f"{N:5d} | {v01_ms:12.5f} | {v02_str} | "
                f"{v03_sc_ms:15.5f} | {v03_bt_ms:15.5f} | "
                f"{speedup_v01:7.1f}x | {speedup_bt_sc:5.2f}x | {max_diff:10.2e}"
            )
            results["suite_a_stratified_100"].append(
                {
                    "dataset": ds_label,
                    "nsteps": N,
                    "n_opts": n_opts,
                    "v01_s": t_v01,
                    "v01_ms_per_opt": v01_ms,
                    "v02_s": t_v02,
                    "v02_ms_per_opt": v02_ms,
                    "v03_scalar_s": t_v03_sc,
                    "v03_scalar_ms_per_opt": v03_sc_ms,
                    "v03_scalar_n_iter": n_iter_sc,
                    "v03_batch_s": t_v03_bt,
                    "v03_batch_ms_per_opt": v03_bt_ms,
                    "v03_batch_n_iter": n_iter_bt,
                    "speedup_batch_vs_v01": speedup_v01,
                    "speedup_batch_vs_scalar": speedup_bt_sc,
                    "max_abs_diff_vs_v01": max_diff,
                }
            )

    # ------------------------------------------------------------------
    # Suite B: Full 8,169-Contract Chain Throughput
    # ------------------------------------------------------------------
    for ds_label, full_df in [
        ("benchmark_chain (q=0.013)", df_base),
        ("benchmark_chain_high_div (q=0.050)", df_high),
    ]:
        arrays = df_to_arrays(full_df)
        n_opts = len(full_df)
        print(f"\n=== Suite B: Full Chain Throughput - {ds_label} ({n_opts} opts) ===")

        v01_n100_s: float | None = None
        v01_n100_source = "none"
        p_v01_n100: np.ndarray | None = None

        if 100 in args.full_ladder:
            if args.skip_v01_full:
                v01_n100_s = RECORDED_V01_FULL_N100_S[ds_label]
                v01_n100_source = "step01_recorded_baseline"
            else:
                # Single warmup contract then 1 full timed run of v01 at N=100.
                crr_pure_python(
                    int(arrays[0][0]),
                    float(arrays[1][0]),
                    float(arrays[2][0]),
                    float(arrays[3][0]),
                    float(arrays[4][0]),
                    float(arrays[5][0]),
                    divrate=float(arrays[6][0]),
                    nsteps=100,
                    exercise="american",
                )
                t0 = time.perf_counter()
                p_v01_n100 = np.asarray(
                    price_batch_pure_python(*arrays, nsteps=100, exercise="american"),
                    dtype=np.float64,
                )
                v01_n100_s = time.perf_counter() - t0
                v01_n100_source = "live_same_session"

        print(
            f"{'N':>5s} | {'Elapsed (ms)':>12s} | {'Opts/sec':>12s} | "
            f"{'us/opt':>9s} | {'vs v01 (N=100)':>14s} | {'Max |diff|':>10s}"
        )
        print("-" * 78)

        for N in args.full_ladder:
            t_bt, p_bt, n_iter = time_adaptive_median(
                lambda: price_batch_compiled(*arrays, nsteps=N, exercise="american"),
                repeats=args.repeats,
            )
            if not np.all(np.isfinite(p_bt)):
                raise AssertionError(f"Non-finite full-chain prices in {ds_label} at N={N}")

            elapsed_ms = 1e3 * t_bt
            opts_per_sec = n_opts / t_bt
            us_per_opt = 1e6 * t_bt / n_opts

            speedup_vs_v01 = None
            max_diff_full = None
            speedup_str = f"{'-':>14s}"
            diff_str = f"{'-':>10s}"

            if N == 100 and v01_n100_s is not None:
                speedup_vs_v01 = v01_n100_s / t_bt
                speedup_str = f"{speedup_vs_v01:13.1f}x"
                if p_v01_n100 is not None:
                    max_diff_full = verify_parity(
                        p_bt, p_v01_n100, ds_label, 100, strict_abs_ceiling=1e-11
                    )
                    diff_str = f"{max_diff_full:10.2e}"

            print(
                f"{N:5d} | {elapsed_ms:12.3f} | {opts_per_sec:12.1f} | "
                f"{us_per_opt:9.3f} | {speedup_str} | {diff_str}"
            )
            results["suite_b_full_chain"].append(
                {
                    "dataset": ds_label,
                    "nsteps": N,
                    "n_opts": n_opts,
                    "elapsed_s": t_bt,
                    "elapsed_ms": elapsed_ms,
                    "opts_per_sec": opts_per_sec,
                    "us_per_opt": us_per_opt,
                    "n_iter": n_iter,
                    "v01_n100_s": v01_n100_s if N == 100 else None,
                    "v01_n100_source": v01_n100_source if N == 100 else None,
                    "speedup_vs_v01": speedup_vs_v01,
                    "max_abs_diff_vs_v01": max_diff_full,
                }
            )

    # ------------------------------------------------------------------
    # Suite C: Accuracy vs. Wall-Clock Time Checkpoint (Full 8,169 Contracts)
    # ------------------------------------------------------------------
    print("\n=== Suite C: Accuracy vs. Wall-Clock Time Checkpoint ===")
    for ds_label, full_df, sub_df in [
        ("benchmark_chain (q=0.013)", df_base, sub_base),
        ("benchmark_chain_high_div (q=0.050)", df_high, sub_high),
    ]:
        if "ref_price" in full_df.columns:
            eval_df = full_df
            ref_prices = full_df["ref_price"].to_numpy(dtype=np.float64)
            ref_source = "frozen_ref_price"
        else:
            print(
                f"  WARNING: 'ref_price' column missing in {ds_label}; "
                "falling back to 100-option stratified subset with CRR N=2000/2001 proxy."
            )
            eval_df = sub_df
            sub_arrays = df_to_arrays(sub_df)
            p2000 = price_batch_compiled(*sub_arrays, nsteps=2000, exercise="american")
            p2001 = price_batch_compiled(*sub_arrays, nsteps=2001, exercise="american")
            ref_prices = 0.5 * (p2000 + p2001)
            ref_source = "stratified_100_crr_2000_2001_proxy"

        arrays = df_to_arrays(eval_df)
        cp_arr = arrays[0]
        n_opts = len(eval_df)
        print(f"\n  {ds_label} ({n_opts} opts, ref={ref_source}):")
        print(
            f"  {'N':>5s} | {'Elapsed (ms)':>12s} | {'RMS Error':>12s} | "
            f"{'Max |Err|':>12s} | {'MAE':>12s} | {'P99 |Err|':>12s}"
        )
        print("  " + "-" * 78)

        for N in args.accuracy_ladder:
            t_bt, p_bt, n_iter = time_adaptive_median(
                lambda: price_batch_compiled(*arrays, nsteps=N, exercise="american"),
                repeats=args.repeats,
            )
            metrics = compute_error_metrics(p_bt, ref_prices, callput=cp_arr)
            elapsed_ms = 1e3 * t_bt
            print(
                f"  {N:5d} | {elapsed_ms:12.3f} | {metrics['rms_error']:12.6e} | "
                f"{metrics['max_abs_error']:12.6e} | {metrics['mae']:12.6e} | "
                f"{metrics['p99_abs_error']:12.6e}"
            )
            results["suite_c_accuracy_vs_time"].append(
                {
                    "dataset": ds_label,
                    "ref_source": ref_source,
                    "n_opts": n_opts,
                    "nsteps": N,
                    "elapsed_s": t_bt,
                    "elapsed_ms": elapsed_ms,
                    "n_iter": n_iter,
                    "metrics": metrics,
                }
            )

    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
        print(f"\nSaved JSON benchmark results to {args.json_out}")


if __name__ == "__main__":
    main()
