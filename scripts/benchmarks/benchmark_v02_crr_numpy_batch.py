"""Step 3 benchmark: Vectorized 2D batch NumPy CRR (v02_crr_numpy_batch.py).

Benchmarks:
  Part A: Stratified 100-option step ladder (N in {50, 100, 200, 500}) comparing
          v01_crr_pure_python, uncompiled crr_binomial.py, v02 1D, and v02 2D.
  Part B: Full 8,169-contract SPY chain sweep (N in {50, 100, 200, 500, 1000})
          on base (q=0.013) and high-dividend (q=0.050) chains, with N=100 parity
          and speedup vs v01_crr_pure_python plus accuracy vs frozen ref_price.
  Part C: L2/L3 chunk-size and cache sensitivity sweep on 8,169 contracts at
          N in {200, 500} across explicit chunk sizes 32..8169.
  Part D: High-N memory ceiling stress check at N=2000 on 8,169 contracts
          verifying bounded tracemalloc peak RAM under max_memory_mb=2.0.
"""

from __future__ import annotations

import argparse
import gc
import importlib.util
import json
from pathlib import Path
import sys
import time
import tracemalloc
from typing import Callable

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent.parent
SCRIPTS_DIR = Path(__file__).resolve().parent
PROC_DIR = ROOT.parent / "data" / "processed"
BASE_PATH = PROC_DIR / "benchmark_chain.parquet"
HIGH_DIV_PATH = PROC_DIR / "benchmark_chain_high_div.parquet"
SUBSET_BASE_PATH = PROC_DIR / "stratified_100_chain.parquet"
SUBSET_HIGH_DIV_PATH = PROC_DIR / "stratified_100_high_div.parquet"

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'engines'))
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from accuracy_metrics import compute_error_metrics, time_batch_median  # noqa: E402
from v01_crr_pure_python import price_batch_pure_python  # noqa: E402
from v02_crr_numpy_batch import (  # noqa: E402
    _compute_chunk_size,
    price_batch_numpy,
    price_batch_numpy_1d,
)


def load_crr_numpy_uncompiled():
    """Explicitly load crr_binomial.py from source so any .so cannot shadow it."""
    spec = importlib.util.spec_from_file_location(
        "crr_binomial_uncompiled", ROOT / "crr_binomial.py"
    )
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def df_to_arrays(df: pd.DataFrame):
    """Extract contiguous 1D numpy arrays from a processed benchmark DataFrame."""
    callput = np.where(df["option_type"].to_numpy() == "call", 1, -1).astype(np.int64)
    S = np.ascontiguousarray(df["S"].to_numpy(dtype=np.float64))
    K = np.ascontiguousarray(df["K"].to_numpy(dtype=np.float64))
    r = np.ascontiguousarray(df["r"].to_numpy(dtype=np.float64))
    T = np.ascontiguousarray(df["T"].to_numpy(dtype=np.float64))
    sigma = np.ascontiguousarray(df["sigma"].to_numpy(dtype=np.float64))
    q = np.ascontiguousarray(df["q"].to_numpy(dtype=np.float64))
    return callput, S, K, r, T, sigma, q


def run_crr_binomial_batch(fn: Callable, arrays, nsteps: int) -> np.ndarray:
    """Run original scalar crr_binomial.py sequentially across a batch."""
    callput, S, K, r, T, sigma, q = arrays
    n = len(S)
    out = np.empty(n, dtype=np.float64)
    for i in range(n):
        out[i] = fn(
            int(callput[i]),
            float(S[i]),
            float(K[i]),
            float(r[i]),
            float(T[i]),
            float(sigma[i]),
            divrate=float(q[i]),
            nsteps=nsteps,
            exercise="american",
        )
    return out


def measure_peak_mib(fn: Callable[[], np.ndarray]) -> float:
    """Measure peak Python/NumPy traced memory allocation in binary MiB."""
    gc.collect()
    tracemalloc.start()
    try:
        _ = fn()
        _, peak_bytes = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    return float(peak_bytes) / (1024.0 * 1024.0)


def assert_parity(
    got: np.ndarray,
    ref: np.ndarray,
    context: str,
    atol: float = 1e-11,
    rtol: float = 1e-12,
) -> float:
    """Verify numerical parity using Audit Fix A.6 tolerance (atol=1e-11, rtol=1e-12)."""
    max_diff = float(np.max(np.abs(got - ref)))
    if not np.allclose(got, ref, atol=atol, rtol=rtol):
        raise AssertionError(
            f"Parity mismatch in {context}: max |diff|={max_diff:.3e} "
            f"(atol={atol}, rtol={rtol})"
        )
    return max_diff


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--repeats",
        type=int,
        default=5,
        help="Timing repetitions for Part A 100-option ladder (default: 5)",
    )
    parser.add_argument(
        "--chain-repeats",
        type=int,
        default=3,
        help="Timing repetitions for Parts B and C full-chain sweeps (default: 3)",
    )
    parser.add_argument(
        "--quick",
        action="store_true",
        help="Skip N=1000 in Part B and N=2000 in Part D for fast dev runs",
    )
    parser.add_argument(
        "--skip-high-n",
        action="store_true",
        help="Alias for --quick: skip N=1000 in Part B and N=2000 in Part D",
    )
    parser.add_argument(
        "--max-memory-mb",
        type=float,
        default=2.0,
        help="Default L2-calibrated chunk memory cap in MiB (default: 2.0)",
    )
    parser.add_argument(
        "--json-out",
        type=Path,
        default=None,
        help="Optional path to save raw benchmark results as JSON",
    )
    args = parser.parse_args()
    skip_high_n = bool(args.quick or args.skip_high_n)

    df_base = pd.read_parquet(BASE_PATH)
    df_high = pd.read_parquet(HIGH_DIV_PATH)
    sub_base = pd.read_parquet(SUBSET_BASE_PATH)
    sub_high = pd.read_parquet(SUBSET_HIGH_DIV_PATH)
    crr_np_py = load_crr_numpy_uncompiled()

    print("Step 3 Benchmark: v02_crr_numpy_batch.py (2D Vectorized NumPy CRR)")
    print(f"Loaded uncompiled crr_binomial.py: {crr_np_py.__file__}")
    print(
        f"Config: ladder repeats={args.repeats}, chain repeats={args.chain_repeats}, "
        f"max_memory_mb={args.max_memory_mb:.2f}, skip_high_n={skip_high_n}"
    )

    results: dict = {
        "config": {
            "repeats": args.repeats,
            "chain_repeats": args.chain_repeats,
            "max_memory_mb": args.max_memory_mb,
            "skip_high_n": skip_high_n,
        },
        "part_a_ladder_100": [],
        "part_b_full_chain": [],
        "part_b_full_chain_n100_vs_v01": [],
        "part_c_chunk_sweep": [],
        "part_d_high_n_stress": None,
    }

    # ------------------------------------------------------------------
    # Part A: Stratified 100-Option Step Ladder (N in {50, 100, 200, 500})
    # ------------------------------------------------------------------
    ladder_steps = [50, 100, 200, 500]
    for ds_label, sub_df in [
        ("stratified_100_base (q=0.013)", sub_base),
        ("stratified_100_high_div (q=0.050)", sub_high),
    ]:
        arrays = df_to_arrays(sub_df)
        n_opts = len(sub_df)
        print(
            f"\n=== Part A: Stratified 100-Option Ladder: {ds_label} "
            f"(median of {args.repeats} runs) ==="
        )
        print(
            f"{'N':>5s} | {'v01 Py':>10s} | {'crr.py':>10s} | {'v02 1D':>10s} | "
            f"{'v02 2D':>10s} | {'2D/v01':>8s} | {'2D/crr.py':>9s} | {'Max|diff|':>10s}"
        )
        print(
            f"{'':>5s} | {'(ms/opt)':>10s} | {'(ms/opt)':>10s} | {'(ms/opt)':>10s} | "
            f"{'(ms/opt)':>10s} | {'speedup':>8s} | {'speedup':>9s} | {'vs v01':>10s}"
        )
        print("-" * 92)

        for N in ladder_steps:
            t_v01, p_v01 = time_batch_median(
                lambda N=N: price_batch_pure_python(
                    *arrays, nsteps=N, exercise="american"
                ),
                repeats=args.repeats,
                warmup=1,
                disable_gc=True,
            )
            t_orig, p_orig = time_batch_median(
                lambda N=N: run_crr_binomial_batch(
                    crr_np_py.crr_binomial, arrays, N
                ),
                repeats=args.repeats,
                warmup=1,
                disable_gc=True,
            )
            t_v02_1d, p_v02_1d = time_batch_median(
                lambda N=N: price_batch_numpy_1d(
                    *arrays, nsteps=N, exercise="american"
                ),
                repeats=args.repeats,
                warmup=1,
                disable_gc=True,
            )
            t_v02_2d, p_v02_2d = time_batch_median(
                lambda N=N: price_batch_numpy(
                    *arrays,
                    nsteps=N,
                    exercise="american",
                    max_memory_mb=args.max_memory_mb,
                ),
                repeats=args.repeats,
                warmup=1,
                disable_gc=True,
            )

            max_diff_2d = assert_parity(
                p_v02_2d, p_v01, f"Part A 2D {ds_label} N={N}"
            )
            max_diff_1d = assert_parity(
                p_v02_1d, p_v01, f"Part A 1D {ds_label} N={N}"
            )
            assert_parity(p_orig, p_v01, f"Part A crr.py {ds_label} N={N}")

            v01_ms = 1e3 * t_v01 / n_opts
            orig_ms = 1e3 * t_orig / n_opts
            v02_1d_ms = 1e3 * t_v02_1d / n_opts
            v02_2d_ms = 1e3 * t_v02_2d / n_opts
            sp_v01 = t_v01 / t_v02_2d
            sp_orig = t_orig / t_v02_2d

            print(
                f"{N:5d} | {v01_ms:10.4f} | {orig_ms:10.4f} | {v02_1d_ms:10.4f} | "
                f"{v02_2d_ms:10.4f} | {sp_v01:7.2f}x | {sp_orig:8.2f}x | {max_diff_2d:10.2e}"
            )

            results["part_a_ladder_100"].append(
                {
                    "dataset": ds_label,
                    "nsteps": N,
                    "n_opts": n_opts,
                    "v01_s": t_v01,
                    "v01_ms_per_opt": v01_ms,
                    "crr_py_s": t_orig,
                    "crr_py_ms_per_opt": orig_ms,
                    "v02_1d_s": t_v02_1d,
                    "v02_1d_ms_per_opt": v02_1d_ms,
                    "v02_2d_s": t_v02_2d,
                    "v02_2d_ms_per_opt": v02_2d_ms,
                    "speedup_2d_vs_v01": sp_v01,
                    "speedup_2d_vs_crr_py": sp_orig,
                    "speedup_2d_vs_1d": t_v02_1d / t_v02_2d,
                    "max_abs_diff_2d_vs_v01": max_diff_2d,
                    "max_abs_diff_1d_vs_v01": max_diff_1d,
                }
            )

    # ------------------------------------------------------------------
    # Part B: Full 8,169-Contract Chain Sweep
    # ------------------------------------------------------------------
    full_steps = [50, 100, 200, 500] if skip_high_n else [50, 100, 200, 500, 1000]
    for ds_label, full_df in [
        ("benchmark_chain (q=0.013)", df_base),
        ("benchmark_chain_high_div (q=0.050)", df_high),
    ]:
        arrays = df_to_arrays(full_df)
        n_opts = len(full_df)
        has_ref = "ref_price" in full_df.columns
        ref_prices = (
            full_df["ref_price"].to_numpy(dtype=np.float64) if has_ref else None
        )

        print(
            f"\n=== Part B: Full Chain Sweep ({n_opts} contracts): {ds_label} "
            f"(median of {args.chain_repeats} runs) ==="
        )
        if not has_ref:
            print("  Note: frozen ref_price column not present yet (pending Step 2).")
        print(
            f"{'N':>5s} | {'Elapsed(s)':>10s} | {'Throughput':>12s} | {'us/opt':>9s} | "
            f"{'Chunk B':>7s} | {'Peak MiB':>8s} | {'RMS Err':>10s} | {'Max|Err|':>10s}"
        )
        print("-" * 92)

        for N in full_steps:
            auto_b = _compute_chunk_size(
                n_opts, N, "american", max_memory_mb=args.max_memory_mb
            )
            t_2d, p_2d = time_batch_median(
                lambda N=N: price_batch_numpy(
                    *arrays,
                    nsteps=N,
                    exercise="american",
                    max_memory_mb=args.max_memory_mb,
                ),
                repeats=args.chain_repeats,
                warmup=1,
                disable_gc=True,
            )
            peak_mib = measure_peak_mib(
                lambda N=N: price_batch_numpy(
                    *arrays,
                    nsteps=N,
                    exercise="american",
                    max_memory_mb=args.max_memory_mb,
                )
            )
            throughput = n_opts / t_2d
            us_per_opt = 1e6 * t_2d / n_opts

            err_metrics = None
            rms_str = f"{'N/A':>10s}"
            max_err_str = f"{'N/A':>10s}"
            if ref_prices is not None:
                err_metrics = compute_error_metrics(
                    p_2d, ref_prices, callput=arrays[0]
                )
                rms_str = f"{err_metrics['rms_error']:10.6f}"
                max_err_str = f"{err_metrics['max_abs_error']:10.6f}"

            print(
                f"{N:5d} | {t_2d:10.4f} | {throughput:10.1f}/s | {us_per_opt:9.2f} | "
                f"{auto_b:7d} | {peak_mib:8.2f} | {rms_str} | {max_err_str}"
            )

            entry = {
                "dataset": ds_label,
                "n_opts": n_opts,
                "nsteps": N,
                "elapsed_s": t_2d,
                "throughput_opts_per_s": throughput,
                "us_per_opt": us_per_opt,
                "auto_chunk_size": auto_b,
                "peak_mib": peak_mib,
                "error_metrics": err_metrics,
            }
            results["part_b_full_chain"].append(entry)

            if N == 100:
                # Direct full-chain parity and speedup vs v01_crr_pure_python
                t_v01_full, p_v01_full = time_batch_median(
                    lambda: price_batch_pure_python(
                        *arrays, nsteps=100, exercise="american"
                    ),
                    repeats=1,
                    warmup=0,
                    disable_gc=True,
                )
                max_diff_full = assert_parity(
                    p_2d, p_v01_full, f"Part B full chain {ds_label} N=100"
                )
                full_speedup = t_v01_full / t_2d
                print(
                    f"  -> N=100 vs v01 full chain: v01={t_v01_full:.3f}s, "
                    f"v02={t_2d:.4f}s, speedup={full_speedup:.2f}x, "
                    f"max |v02 - v01|={max_diff_full:.2e}"
                )
                results["part_b_full_chain_n100_vs_v01"].append(
                    {
                        "dataset": ds_label,
                        "n_opts": n_opts,
                        "nsteps": 100,
                        "v01_s": t_v01_full,
                        "v02_2d_s": t_2d,
                        "speedup_vs_v01": full_speedup,
                        "max_abs_diff": max_diff_full,
                    }
                )

    # ------------------------------------------------------------------
    # Part C: L2/L3 Chunk-Size and Cache Sensitivity Sweep
    # ------------------------------------------------------------------
    chunk_grid = [32, 64, 128, 256, 512, 1024, 2048, 4096, len(df_base)]
    base_arrays = df_to_arrays(df_base)
    n_base = len(df_base)

    for N in (200, 500):
        print(
            f"\n=== Part C: L2/L3 Chunk-Size Sweep (8,169 contracts, base chain, N={N}, "
            f"median of {args.chain_repeats} runs) ==="
        )
        print(
            f"{'Chunk B':>8s} | {'Elapsed(s)':>10s} | {'Throughput':>12s} | "
            f"{'us/opt':>9s} | {'Peak MiB':>8s}"
        )
        print("-" * 60)

        for B in chunk_grid:
            t_b, _ = time_batch_median(
                lambda N=N, B=B: price_batch_numpy(
                    *base_arrays, nsteps=N, exercise="american", chunk_size=B
                ),
                repeats=args.chain_repeats,
                warmup=1,
                disable_gc=True,
            )
            peak_mib = measure_peak_mib(
                lambda N=N, B=B: price_batch_numpy(
                    *base_arrays, nsteps=N, exercise="american", chunk_size=B
                )
            )
            throughput = n_base / t_b
            us_per_opt = 1e6 * t_b / n_base
            print(
                f"{B:8d} | {t_b:10.4f} | {throughput:10.1f}/s | "
                f"{us_per_opt:9.2f} | {peak_mib:8.2f}"
            )
            results["part_c_chunk_sweep"].append(
                {
                    "dataset": "benchmark_chain (q=0.013)",
                    "n_opts": n_base,
                    "nsteps": N,
                    "chunk_size": B,
                    "elapsed_s": t_b,
                    "throughput_opts_per_s": throughput,
                    "us_per_opt": us_per_opt,
                    "peak_mib": peak_mib,
                }
            )

    # ------------------------------------------------------------------
    # Part D: High-N Memory Ceiling Stress Check (N = 2000, 8,169 contracts)
    # ------------------------------------------------------------------
    if not skip_high_n:
        N_stress = 2000
        auto_b = _compute_chunk_size(
            n_base, N_stress, "american", max_memory_mb=args.max_memory_mb
        )
        print(
            f"\n=== Part D: High-N Memory Stress Check (8,169 contracts, N={N_stress}, "
            f"auto chunk B={auto_b}) ==="
        )
        # Small warmup on 16 contracts
        warm_arrays = tuple(arr[:16] for arr in base_arrays)
        _ = price_batch_numpy(
            *warm_arrays,
            nsteps=N_stress,
            exercise="american",
            max_memory_mb=args.max_memory_mb,
        )

        was_gc = gc.isenabled()
        gc.disable()
        try:
            t0 = time.perf_counter()
            p_stress = price_batch_numpy(
                *base_arrays,
                nsteps=N_stress,
                exercise="american",
                max_memory_mb=args.max_memory_mb,
            )
            t_stress = time.perf_counter() - t0
        finally:
            if was_gc:
                gc.enable()

        peak_mib = measure_peak_mib(
            lambda: price_batch_numpy(
                *base_arrays,
                nsteps=N_stress,
                exercise="american",
                max_memory_mb=args.max_memory_mb,
            )
        )
        assert np.all(np.isfinite(p_stress)), "Non-finite output in Part D stress test"

        err_metrics = None
        if "ref_price" in df_base.columns:
            err_metrics = compute_error_metrics(
                p_stress,
                df_base["ref_price"].to_numpy(dtype=np.float64),
                callput=base_arrays[0],
            )

        print(
            f"  N={N_stress}: elapsed={t_stress:.3f}s, "
            f"throughput={n_base / t_stress:.1f} opts/s, "
            f"us/opt={1e6 * t_stress / n_base:.1f}, "
            f"auto_chunk_B={auto_b}, peak_mib={peak_mib:.2f} MiB "
            f"(unchunked working set = {n_base * 8 * (4 * N_stress + 3) / (1024 ** 2):.2f} MiB)"
        )
        if err_metrics is not None:
            print(
                f"  Accuracy vs ref_price: RMS={err_metrics['rms_error']:.6f}, "
                f"Max|Err|={err_metrics['max_abs_error']:.6f}"
            )

        results["part_d_high_n_stress"] = {
            "dataset": "benchmark_chain (q=0.013)",
            "n_opts": n_base,
            "nsteps": N_stress,
            "auto_chunk_size": auto_b,
            "elapsed_s": t_stress,
            "throughput_opts_per_s": n_base / t_stress,
            "us_per_opt": 1e6 * t_stress / n_base,
            "peak_mib": peak_mib,
            "unchunked_working_set_mib": n_base
            * 8
            * (4 * N_stress + 3)
            / (1024.0 * 1024.0),
            "error_metrics": err_metrics,
        }

    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(results, indent=2) + "\n")
        print(f"\nSaved JSON benchmark results to {args.json_out}")


if __name__ == "__main__":
    main()
