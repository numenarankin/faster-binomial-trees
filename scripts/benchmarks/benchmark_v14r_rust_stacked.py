"""Paired CPU benchmark for Step 14R (`v14r_rust_stacked_lr`) vs Step 14 (`v14_lr_stacked_all`).

Benchmarks both stacked CPU engines on identical pre-extracted contiguous arrays from
`benchmark_chain.parquet` (q=0.013) and `benchmark_chain_high_div.parquet` (q=0.050)
across adaptive tolerances (`1e-2`, `1e-3`, `1e-4`) and fixed step counts (`51`, `101`,
`201`, `501`, `1001`) at 1, 8, and 14 threads.

Usage (from `faster-binomial-trees/`):
    python3 scripts/benchmark_v14r_rust_stacked.py --data-dir ../data/processed --out ../results/v14r-rust-stacked-vs-v14-cython.json
"""

from __future__ import annotations

import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

import argparse
import gc
import json
from pathlib import Path
import statistics
import sys
import time

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'engines'))

from v14_lr_stacked_all import price_batch_stacked_lr_richardson
from v14r_rust_stacked_lr import price_batch_rust_stacked_lr_richardson


def load_chain(path: Path):
    df = pd.read_parquet(path)
    cp = np.where(df["option_type"].to_numpy() == "C", 1, -1).astype(np.int8)
    S = np.ascontiguousarray(df["S"].to_numpy(dtype=np.float64))
    K = np.ascontiguousarray(df["K"].to_numpy(dtype=np.float64))
    r = np.ascontiguousarray(df["r"].to_numpy(dtype=np.float64))
    T = np.ascontiguousarray(df["T"].to_numpy(dtype=np.float64))
    sigma = np.ascontiguousarray(df["sigma"].to_numpy(dtype=np.float64))
    q = np.ascontiguousarray(df["q"].to_numpy(dtype=np.float64))
    ref = (
        np.ascontiguousarray(df["ref_price"].to_numpy(dtype=np.float64))
        if "ref_price" in df.columns
        else None
    )
    return cp, S, K, r, T, sigma, q, ref


def time_fn(fn, repeats: int = 7) -> tuple[float, float, np.ndarray]:
    out = fn()  # untimed warmup
    times_ms = []
    gc.disable()
    try:
        for _ in range(repeats):
            t0 = time.perf_counter()
            out = fn()
            times_ms.append((time.perf_counter() - t0) * 1000.0)
    finally:
        gc.enable()
    return float(statistics.median(times_ms)), float(min(times_ms)), out


def error_stats(prices: np.ndarray, ref: np.ndarray | None) -> dict:
    if ref is None:
        return {}
    err = np.abs(prices - ref)
    return {
        "rms": float(np.sqrt(np.mean(err * err))),
        "max_err": float(np.max(err)),
        "p99_err": float(np.percentile(err, 99)),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Paired v14r Rust vs v14 Cython benchmark")
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=ROOT.parent / "data" / "processed",
        help="Directory containing benchmark_chain*.parquet",
    )
    parser.add_argument(
        "--threads",
        type=int,
        nargs="+",
        default=[1, 8, 14],
        help="Thread counts to sweep",
    )
    parser.add_argument("--repeats", type=int, default=7)
    parser.add_argument("--out", type=Path, default=None, help="Optional JSON output path")
    args = parser.parse_args()

    datasets = {
        "base": args.data_dir / "benchmark_chain.parquet",
        "high_div": args.data_dir / "benchmark_chain_high_div.parquet",
    }
    tols = [1e-2, 1e-3, 1e-4]
    fixed_ns = [51, 101, 201, 501, 1001]

    results: dict = {"adaptive": {}, "fixed": {}}

    for ds_name, ds_path in datasets.items():
        if not ds_path.exists():
            raise FileNotFoundError(
                f"Missing benchmark dataset: {ds_path}. "
                "Run scripts/prepare_benchmark.py and scripts/compute_reference_prices.py first."
            )
        cp, S, K, r, T, sigma, q, ref = load_chain(ds_path)
        results["adaptive"][ds_name] = {}
        results["fixed"][ds_name] = {}

        for th in args.threads:
            th_key = f"{th}t"
            results["adaptive"][ds_name][th_key] = {}
            results["fixed"][ds_name][th_key] = {}

            for tol in tols:
                tol_key = f"{tol:.0e}"
                cy_med, cy_min, cy_p = time_fn(
                    lambda: price_batch_stacked_lr_richardson(
                        cp, S, K, r, T, sigma, q,
                        tol=tol, use_adaptive=True, parallel=(th > 1), num_threads=th,
                    ),
                    repeats=args.repeats,
                )
                rs_med, rs_min, rs_p = time_fn(
                    lambda: price_batch_rust_stacked_lr_richardson(
                        cp, S, K, r, T, sigma, q,
                        tol=tol, use_adaptive=True, parallel=(th > 1), num_threads=th,
                    ),
                    repeats=args.repeats,
                )
                max_diff = float(np.max(np.abs(cy_p - rs_p)))
                speedup = cy_med / rs_med
                row = {
                    "v14_ms": round(cy_med, 4),
                    "v14r_ms": round(rs_med, 4),
                    "v14_min_ms": round(cy_min, 4),
                    "v14r_min_ms": round(rs_min, 4),
                    "v14r_vs_v14": round(speedup, 3),
                    "max_abs_diff": max_diff,
                    **error_stats(rs_p, ref),
                }
                results["adaptive"][ds_name][th_key][tol_key] = row
                print(
                    f"[ADAPT {ds_name:8s} {th_key:3s} tol={tol_key}] "
                    f"v14={cy_med:6.3f}ms  v14r={rs_med:6.3f}ms  "
                    f"speedup={speedup:.2f}x  max_diff={max_diff:.2e}"
                )

            for N in fixed_ns:
                cy_med, cy_min, cy_p = time_fn(
                    lambda: price_batch_stacked_lr_richardson(
                        cp, S, K, r, T, sigma, q,
                        nsteps=N, use_adaptive=False, parallel=(th > 1), num_threads=th,
                    ),
                    repeats=args.repeats,
                )
                rs_med, rs_min, rs_p = time_fn(
                    lambda: price_batch_rust_stacked_lr_richardson(
                        cp, S, K, r, T, sigma, q,
                        nsteps=N, use_adaptive=False, parallel=(th > 1), num_threads=th,
                    ),
                    repeats=args.repeats,
                )
                max_diff = float(np.max(np.abs(cy_p - rs_p)))
                speedup = cy_med / rs_med
                row = {
                    "v14_ms": round(cy_med, 4),
                    "v14r_ms": round(rs_med, 4),
                    "v14_min_ms": round(cy_min, 4),
                    "v14r_min_ms": round(rs_min, 4),
                    "v14r_vs_v14": round(speedup, 3),
                    "max_abs_diff": max_diff,
                    **error_stats(rs_p, ref),
                }
                results["fixed"][ds_name][th_key][str(N)] = row
                print(
                    f"[FIXED {ds_name:8s} {th_key:3s} N={N:4d}    ] "
                    f"v14={cy_med:6.3f}ms  v14r={rs_med:6.3f}ms  "
                    f"speedup={speedup:.2f}x  max_diff={max_diff:.2e}"
                )

    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(results, indent=2) + "\n")
        print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()
