"""Modal cloud benchmark runner for Step 16 (`v16_cuda_stacked_lr_gpu`) on 1x and 8x H100.

Compiles `v16_cuda_stacked_lr_gpu.cu` with strict IEEE-754 FP64 flags on NVIDIA H100,
verifies parity against frozen Step 2 `ref_price` (and Rust `v14r` if compiled), and
benchmarks both SPY chains (8,169 contracts) plus scaled 100k/1M-contract throughput
runs on 1x H100 and 8x H100.

Usage:
    modal run faster-binomial-trees/scripts/modal_v16_benchmark.py
    modal run faster-binomial-trees/scripts/modal_v16_benchmark.py --run-8x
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
DATA_DIR = PROJECT_DIR / "data" / "processed"
OUT_PATH = PROJECT_DIR / "results" / "v16-cuda-stacked-h100.json"

app = modal.App("v16-cuda-stacked-lr-benchmark")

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
    .add_local_dir(str(DATA_DIR), remote_path="/workspace/data/processed")
)


def _load_chain(path: Path):
    import numpy as np
    import pandas as pd

    df = pd.read_parquet(path)
    cp = np.where(df["option_type"].astype(str).str.lower().str.startswith("c"), 1, -1).astype(np.int8)
    s = np.ascontiguousarray(df["S"].to_numpy(dtype=np.float64))
    k = np.ascontiguousarray(df["K"].to_numpy(dtype=np.float64))
    r = np.ascontiguousarray(df["r"].to_numpy(dtype=np.float64))
    t = np.ascontiguousarray(df["T"].to_numpy(dtype=np.float64))
    sigma = np.ascontiguousarray(df["sigma"].to_numpy(dtype=np.float64))
    q = np.ascontiguousarray(df["q"].to_numpy(dtype=np.float64))
    ref = np.ascontiguousarray(df["ref_price"].to_numpy(dtype=np.float64))
    return cp, s, k, r, t, sigma, q, ref


def _run_suite(num_gpus: int, scale_factors: list[int]) -> dict:
    import numpy as np

    code_root = Path("/workspace/faster-binomial-trees")
    data_root = Path("/workspace/data/processed")
    sys.path.insert(0, str(code_root))
    sys.path.insert(0, str(code_root / "engines"))

    subprocess.run(
        [sys.executable, str(code_root / "scripts" / "build" / "compile_v16_cuda_stacked.py"), "--ptxas-verbose"],
        check=True,
    )
    subprocess.run(
        [sys.executable, str(code_root / "tests" / "test_v16_cuda_stacked_gpu.py")],
        check=True,
    )

    import v16_cuda_stacked_lr_gpu as v16

    dev_count = v16.cuda_device_count()
    devices = [v16.cuda_device_info(i) for i in range(dev_count)]
    print(f"Detected {dev_count} CUDA GPU(s): {devices}", flush=True)

    results: dict = {
        "num_gpus": num_gpus,
        "devices": devices,
        "adaptive": {},
        "fixed": {},
        "throughput_scaling": {},
    }

    for ds_name, fname in (
        ("base", "benchmark_chain.parquet"),
        ("high_div", "benchmark_chain_high_div.parquet"),
    ):
        cp, s, k, r, t, sigma, q, ref = _load_chain(data_root / fname)
        results["adaptive"][ds_name] = {}
        results["fixed"][ds_name] = {}

        for tol in (1e-2, 1e-3, 1e-4):
            for _ in range(3):
                v16.price_batch_cuda_stacked_lr_richardson(
                    cp, s, k, r, t, sigma, q, tol=tol, use_adaptive=True, num_gpus=num_gpus
                )
            wall_times = []
            kern_times = []
            out = None
            stats = None
            for _ in range(15):
                t0 = time.perf_counter()
                out, stats, kms = v16.price_batch_cuda_stacked_lr_richardson(
                    cp, s, k, r, t, sigma, q,
                    tol=tol, use_adaptive=True, num_gpus=num_gpus,
                    return_stats=True, return_kernel_ms=True,
                )
                wall_times.append((time.perf_counter() - t0) * 1000.0)
                kern_times.append(kms)
            wall_times.sort()
            kern_times.sort()
            diff = out - ref
            rms = float(np.sqrt(np.mean(diff * diff)))
            max_err = float(np.max(np.abs(diff)))
            tkey = f"{tol:.0e}"
            results["adaptive"][ds_name][tkey] = {
                "wall_median_ms": wall_times[len(wall_times) // 2],
                "wall_min_ms": wall_times[0],
                "kernel_median_ms": kern_times[len(kern_times) // 2],
                "kernel_min_ms": kern_times[0],
                "rms": rms,
                "max_err": max_err,
                "mean_n": stats["mean_n"],
                "reason_counts": stats["reason_counts"],
            }
            print(
                f"[v16 ADAPT {num_gpus}xGPU {ds_name:8s} tol={tkey}] "
                f"wall={wall_times[len(wall_times)//2]:.3f}ms "
                f"kernel={kern_times[len(kern_times)//2]:.3f}ms "
                f"rms={rms:.6f} mean_n={stats['mean_n']:.1f}",
                flush=True,
            )

        for nsteps in (51, 101, 201, 501, 1001):
            for _ in range(3):
                v16.price_batch_cuda_stacked_lr_richardson(
                    cp, s, k, r, t, sigma, q, nsteps=nsteps, use_adaptive=False, num_gpus=num_gpus
                )
            wall_times = []
            kern_times = []
            out = None
            for _ in range(11):
                t0 = time.perf_counter()
                out, kms = v16.price_batch_cuda_stacked_lr_richardson(
                    cp, s, k, r, t, sigma, q,
                    nsteps=nsteps, use_adaptive=False, num_gpus=num_gpus,
                    return_kernel_ms=True,
                )
                wall_times.append((time.perf_counter() - t0) * 1000.0)
                kern_times.append(kms)
            wall_times.sort()
            kern_times.sort()
            diff = out - ref
            rms = float(np.sqrt(np.mean(diff * diff)))
            results["fixed"][ds_name][str(nsteps)] = {
                "wall_median_ms": wall_times[len(wall_times) // 2],
                "wall_min_ms": wall_times[0],
                "kernel_median_ms": kern_times[len(kern_times) // 2],
                "kernel_min_ms": kern_times[0],
                "rms": rms,
            }
            print(
                f"[v16 FIXED {num_gpus}xGPU {ds_name:8s} N={nsteps:4d}] "
                f"wall={wall_times[len(wall_times)//2]:.3f}ms "
                f"kernel={kern_times[len(kern_times)//2]:.3f}ms rms={rms:.6f}",
                flush=True,
            )

    # Throughput scaling (tiled SPY base chain at tol=1e-3)
    cp, s, k, r, t, sigma, q, _ = _load_chain(data_root / "benchmark_chain.parquet")
    for mult in scale_factors:
        n_tot = len(s) * mult
        cp_t = np.ascontiguousarray(np.tile(cp, mult))
        s_t = np.ascontiguousarray(np.tile(s, mult))
        k_t = np.ascontiguousarray(np.tile(k, mult))
        r_t = np.ascontiguousarray(np.tile(r, mult))
        t_t = np.ascontiguousarray(np.tile(t, mult))
        sig_t = np.ascontiguousarray(np.tile(sigma, mult))
        q_t = np.ascontiguousarray(np.tile(q, mult))
        for _ in range(2):
            v16.price_batch_cuda_stacked_lr_richardson(
                cp_t, s_t, k_t, r_t, t_t, sig_t, q_t, tol=1e-3, use_adaptive=True, num_gpus=num_gpus
            )
        wall_times = []
        kern_times = []
        for _ in range(9):
            t0 = time.perf_counter()
            _, kms = v16.price_batch_cuda_stacked_lr_richardson(
                cp_t, s_t, k_t, r_t, t_t, sig_t, q_t,
                tol=1e-3, use_adaptive=True, num_gpus=num_gpus, return_kernel_ms=True,
            )
            wall_times.append((time.perf_counter() - t0) * 1000.0)
            kern_times.append(kms)
        wall_times.sort()
        kern_times.sort()
        med_w = wall_times[len(wall_times) // 2]
        med_k = kern_times[len(kern_times) // 2]
        results["throughput_scaling"][str(n_tot)] = {
            "contracts": n_tot,
            "wall_median_ms": med_w,
            "kernel_median_ms": med_k,
            "wall_mopt_per_sec": round((n_tot / (med_w / 1000.0)) / 1e6, 3),
            "kernel_mopt_per_sec": round((n_tot / (med_k / 1000.0)) / 1e6, 3),
        }
        print(
            f"[v16 SCALE {num_gpus}xGPU N_contracts={n_tot:7d}] "
            f"wall={med_w:.3f}ms ({results['throughput_scaling'][str(n_tot)]['wall_mopt_per_sec']:.2f} Mopt/s) "
            f"kernel={med_k:.3f}ms ({results['throughput_scaling'][str(n_tot)]['kernel_mopt_per_sec']:.2f} Mopt/s)",
            flush=True,
        )

    return results


@app.function(image=cuda_image, gpu="H100", timeout=600)
def benchmark_1x_h100() -> dict:
    return _run_suite(num_gpus=1, scale_factors=[1, 16, 64, 128])


@app.function(image=cuda_image, gpu="H100:8", timeout=600)
def benchmark_8x_h100() -> dict:
    return _run_suite(num_gpus=8, scale_factors=[16, 64, 128, 256])


@app.local_entrypoint()
def main(run_8x: bool = False):
    out = {"1x_h100": benchmark_1x_h100.remote()}
    if run_8x:
        out["8x_h100"] = benchmark_8x_h100.remote()
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Saved results to {OUT_PATH}")
