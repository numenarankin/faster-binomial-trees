"""Modal 8x H100 benchmark for full 18-year SPY option history (volume > 0).

Loads all 10,551,756 clean volume > 0 SPY option quotes from 2008-01-02 through
2025-12-12 (4,513 trading days) and benchmarks v16_cuda_stacked_lr_gpu across
1, 2, 4, and 8 NVIDIA H100 GPUs (Adaptive tol=1e-3, tol=1e-4, and Fixed N=201),
verifying exact 1-GPU vs 8-GPU price invariance across every contract.

Usage:
    modal run security-pricing/final-project/faster-binomial-trees/scripts/modal_v16_18yr_spy_8x_h100.py
"""

from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys
import time

import modal

PROJECT_DIR = Path(__file__).resolve().parent.parent.parent.parent
CODE_DIR = PROJECT_DIR / "faster-binomial-trees"
PARQUET_PATH = PROJECT_DIR / "data" / "processed" / "spy_18yr_vol_gt_0.parquet"
OUT_PATH = PROJECT_DIR / "results" / "v16-18yr-spy-8x-h100.json"

app = modal.App("v16-18yr-spy-8x-h100-benchmark")

cuda_image = (
    modal.Image.from_registry(
        "nvidia/cuda:12.6.2-devel-ubuntu22.04",
        add_python="3.12",
    )
    .pip_install("numpy==1.26.4", "pandas==2.3.2", "pyarrow==22.0.0")
    .add_local_dir(
        str(CODE_DIR),
        remote_path="/workspace/faster-binomial-trees",
        ignore=[".git", "build", "__pycache__"],
    )
    .add_local_file(
        str(PARQUET_PATH),
        remote_path="/workspace/data/spy_18yr_vol_gt_0.parquet",
    )
)


@app.function(image=cuda_image, gpu="H100:8", timeout=600)
def run_18yr_spy_8x_h100() -> dict:
    import numpy as np
    import pyarrow.parquet as pq

    code_root = Path("/workspace/faster-binomial-trees")
    sys.path.insert(0, str(code_root))
    sys.path.insert(0, str(code_root / "engines"))

    t_comp0 = time.perf_counter()
    subprocess.run(
        [sys.executable, str(code_root / "scripts" / "build" / "compile_v16_cuda_stacked.py"), "--arch", "sm_90"],
        check=True,
    )
    compile_s = time.perf_counter() - t_comp0

    import v16_cuda_stacked_lr_gpu as v16

    dev_count = v16.cuda_device_count()
    devices = [v16.cuda_device_info(i) for i in range(dev_count)]
    print(f"Detected {dev_count} CUDA GPU(s): {devices[0]['name']} x{dev_count} (compile={compile_s:.2f}s)", flush=True)

    # Time Parquet read + contiguous array preparation
    t_io0 = time.perf_counter()
    table = pq.read_table("/workspace/data/spy_18yr_vol_gt_0.parquet")
    cp = np.ascontiguousarray(table["cp"].to_numpy(zero_copy_only=False), dtype=np.int8)
    s = np.ascontiguousarray(table["S"].to_numpy(zero_copy_only=False), dtype=np.float64)
    k = np.ascontiguousarray(table["K"].to_numpy(zero_copy_only=False), dtype=np.float64)
    t = np.ascontiguousarray(table["T"].to_numpy(zero_copy_only=False), dtype=np.float64)
    sigma = np.ascontiguousarray(table["sigma"].to_numpy(zero_copy_only=False), dtype=np.float64)
    n_contracts = len(cp)
    r = np.full(n_contracts, 0.045, dtype=np.float64)
    q = np.full(n_contracts, 0.013, dtype=np.float64)
    io_ms = (time.perf_counter() - t_io0) * 1000.0
    print(f"Loaded {n_contracts:,} real 18-year SPY volume>0 quotes in {io_ms:.1f} ms", flush=True)

    results: dict = {
        "n_contracts": n_contracts,
        "date_range": "2008-01-02 to 2025-12-12",
        "r": 0.045,
        "q": 0.013,
        "num_gpus_available": dev_count,
        "gpu_name": devices[0]["name"],
        "parquet_load_ms": round(io_ms, 2),
        "compile_s": round(compile_s, 2),
        "benchmarks": {},
        "invariance_1gpu_vs_8gpu": {},
    }

    configs = [
        ("adaptive_tol_1e-3", {"tol": 1e-3, "use_adaptive": True}, 7),
        ("adaptive_tol_1e-4", {"tol": 1e-4, "use_adaptive": True}, 5),
        ("fixed_n_201", {"nsteps": 201, "use_adaptive": False}, 5),
    ]

    for label, kwargs, repeats in configs:
        print(f"\n=== {label} ({n_contracts:,} contracts) ===", flush=True)
        print(
            f"{'GPUs':>4s} | {'Wall(ms)':>10s} | {'Kern(ms)':>10s} | "
            f"{'Wall Mopt/s':>12s} | {'Kern Mopt/s':>12s} | {'Scale':>7s} | {'NaNs':>5s}",
            flush=True,
        )
        print("-" * 78, flush=True)

        rows = []
        ref_out_1gpu = None
        ref_out_8gpu = None
        wall_1gpu = None
        stats_8gpu = None

        for ng in (1, 2, 4, 8):
            if ng > dev_count:
                continue

            # Warmup (also allocates persistent pinned & device buffers per GPU)
            v16.price_batch_cuda_stacked_lr_richardson(
                cp, s, k, r, t, sigma, q, num_gpus=ng, **kwargs
            )

            wall_times = []
            kern_times = []
            out = None
            for _ in range(repeats):
                t0 = time.perf_counter()
                out, kms = v16.price_batch_cuda_stacked_lr_richardson(
                    cp, s, k, r, t, sigma, q,
                    num_gpus=ng, return_kernel_ms=True, **kwargs
                )
                wall_times.append((time.perf_counter() - t0) * 1000.0)
                kern_times.append(kms)

            wall_times.sort()
            kern_times.sort()
            med_w = wall_times[len(wall_times) // 2]
            min_w = wall_times[0]
            med_k = kern_times[len(kern_times) // 2]
            min_k = kern_times[0]
            w_mops = (n_contracts / (med_w / 1000.0)) / 1e6
            k_mops = (n_contracts / (med_k / 1000.0)) / 1e6
            nan_cnt = int(np.isnan(out).sum())

            if ng == 1:
                wall_1gpu = med_w
                ref_out_1gpu = out.copy()
            if ng == 8:
                ref_out_8gpu = out.copy()
                if kwargs.get("use_adaptive"):
                    _, stats_8gpu = v16.price_batch_cuda_stacked_lr_richardson(
                        cp, s, k, r, t, sigma, q,
                        num_gpus=ng, return_stats=True, **kwargs
                    )

            scaling = (wall_1gpu / med_w) if wall_1gpu else 1.0
            print(
                f"{ng:4d} | {med_w:10.2f} | {med_k:10.2f} | "
                f"{w_mops:12.2f} | {k_mops:12.2f} | {scaling:6.2f}x | {nan_cnt:5d}",
                flush=True,
            )

            row = {
                "num_gpus": ng,
                "wall_median_ms": round(med_w, 3),
                "wall_min_ms": round(min_w, 3),
                "kernel_median_ms": round(med_k, 3),
                "kernel_min_ms": round(min_k, 3),
                "wall_mopt_per_sec": round(w_mops, 3),
                "kernel_mopt_per_sec": round(k_mops, 3),
                "scaling_vs_1gpu": round(scaling, 3),
                "nan_count": nan_cnt,
            }
            if ng == 8 and stats_8gpu is not None:
                row["mean_n"] = round(float(stats_8gpu["mean_n"]), 2)
                row["reason_counts"] = stats_8gpu["reason_counts"]
                row["pp_plateau_fallbacks"] = int(stats_8gpu.get("pp_plateau_fallbacks", 0))
            rows.append(row)

        results["benchmarks"][label] = rows

        if ref_out_1gpu is not None and ref_out_8gpu is not None:
            exact = bool(np.array_equal(ref_out_1gpu, ref_out_8gpu, equal_nan=True))
            max_abs_diff = float(np.nanmax(np.abs(ref_out_1gpu - ref_out_8gpu)))
            results["invariance_1gpu_vs_8gpu"][label] = {
                "exact_bit_equal": exact,
                "max_abs_diff": max_abs_diff,
            }
            print(f"  1-GPU vs 8-GPU invariance: exact={exact}, max_abs_diff={max_abs_diff:.3e}", flush=True)

    return results


@app.local_entrypoint()
def main():
    res = run_18yr_spy_8x_h100.remote()
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"\nSaved 18-year SPY 8x H100 results to {OUT_PATH}")
