"""Modal cloud deployment and benchmark runner for Step 15 (v15_cuda_lr_gpu).

Builds a CUDA 12.4 container image with strict IEEE-754 FP64 nvcc compilation
(sm_80 / sm_89 / sm_90, zero register spills verified at build time), runs full
parity verification against frozen Step 2 PDE reference prices, and benchmarks:
  1. 1x H100: SPY 8,169-contract N-ladder (31..2001), Adaptive-N GPU mode, and
     throughput saturation from 8,169 up to 10,000,000 contracts.
  2. 8x H100: Multi-GPU scaling (1, 2, 4, 8 GPUs) on 10M and 36M contracts
     (18 years of SPY option chains).

Usage (requires `pip install modal` and `modal setup`):
    # 1x H100 parity + full ladder + 10M saturation benchmark
    modal run scripts/modal_gpu_benchmark.py --mode single

    # 8x H100 multi-GPU 10M / 36M scaling benchmark
    modal run scripts/modal_gpu_benchmark.py --mode multi8

    # Both 1x and 8x H100 suites, saving JSON under ../results/step-15-cuda-gpu/
    modal run scripts/modal_gpu_benchmark.py --mode all
"""

import gc
import json
from pathlib import Path
import statistics
import sys
import time

import modal

ROOT = Path(__file__).resolve().parent.parent.parent
PROC_DIR = ROOT.parent / "data" / "processed"
RESULTS_DIR = ROOT.parent / "results" / "step-15-cuda-gpu"

app = modal.App("faster-binomial-trees-v15-cuda")

cuda_image = (
    modal.Image.from_registry(
        "nvidia/cuda:12.4.1-devel-ubuntu22.04",
        add_python="3.12",
    )
    .pip_install("numpy==1.26.4", "pandas==2.3.2", "pyarrow==22.0.0")
    .add_local_dir(
        str(ROOT),
        remote_path="/app/faster-binomial-trees",
        copy=True,
        ignore=[".git", "build", "__pycache__"],
    )
    .add_local_dir(str(PROC_DIR), remote_path="/app/data/processed", copy=True)
    .run_commands(
        "python3 /app/faster-binomial-trees/scripts/build/compile_v15_cuda.py "
        "--arch sm_80,sm_89,sm_90 --check-zero-spills"
    )
)


def _load_chain(proc_dir: Path, name: str):
    import numpy as np
    import pandas as pd

    df = pd.read_parquet(proc_dir / f"{name}.parquet")
    cp = np.where(df["option_type"].to_numpy() == "call", 1, -1).astype(np.int8)
    arrs = (
        np.ascontiguousarray(cp),
        np.ascontiguousarray(df["S"].to_numpy(dtype=np.float64)),
        np.ascontiguousarray(df["K"].to_numpy(dtype=np.float64)),
        np.ascontiguousarray(df["r"].to_numpy(dtype=np.float64)),
        np.ascontiguousarray(df["T"].to_numpy(dtype=np.float64)),
        np.ascontiguousarray(df["sigma"].to_numpy(dtype=np.float64)),
        np.ascontiguousarray(df["q"].to_numpy(dtype=np.float64)),
    )
    ref = df["ref_price"].to_numpy(dtype=np.float64)
    return arrs, ref


def _tile_batch(arrs: tuple, target_n: int) -> tuple:
    import numpy as np

    base_n = len(arrs[0])
    reps = (target_n + base_n - 1) // base_n
    return tuple(np.ascontiguousarray(np.tile(a, reps)[:target_n]) for a in arrs)


def _bench_gpu_call(fn, repeats: int = 7, min_sample_s: float = 0.05):
    t0 = time.perf_counter()
    prices, k_ms = fn()
    tw = time.perf_counter() - t0
    iters = 1 if tw >= min_sample_s else max(1, min(200, int(min_sample_s / max(tw, 1e-9))))

    wall_samples = []
    kern_samples = []
    gc.disable()
    try:
        for _ in range(repeats):
            t_start = time.perf_counter()
            k_acc = 0.0
            for _ in range(iters):
                prices, k_ms = fn()
                k_acc += k_ms
            wall_samples.append((time.perf_counter() - t_start) / iters)
            kern_samples.append(k_acc / iters)
    finally:
        gc.enable()

    return (
        1e3 * statistics.median(wall_samples),
        statistics.median(kern_samples),
        prices,
    )


@app.function(gpu="H100", image=cuda_image, timeout=1800)
def run_single_h100_suite() -> dict:
    import unittest
    import numpy as np

    sys.path.insert(0, "/app/faster-binomial-trees")
    sys.path.insert(0, "/app/faster-binomial-trees/engines")
    import v15_cuda_lr_gpu as v15

    proc = Path("/app/data/processed")
    dev_info = v15.cuda_device_info(0)
    print(f"=== Single-GPU Host: {dev_info} ===")

    # 1. Run full unittest parity gate first.
    loader = unittest.TestLoader()
    suite = loader.discover("/app/faster-binomial-trees/tests", pattern="test_v15_cuda_lr_gpu.py")
    test_res = unittest.TextTestRunner(verbosity=2).run(suite)
    if not test_res.wasSuccessful():
        raise RuntimeError("v15 CUDA parity unittest suite failed!")

    report = {
        "device": dev_info,
        "spy_ladder": {},
        "spy_adaptive": {},
        "saturation": [],
    }

    # 2. Full N-ladder on both 8,169-contract SPY chains.
    for ds_name in ("benchmark_chain", "benchmark_chain_high_div"):
        arrs, ref = _load_chain(proc, ds_name)
        n_opts = len(arrs[0])
        rows = []
        print(f"\n=== 1x H100 SPY Ladder: {ds_name} ({n_opts:,} contracts) ===")
        print(
            f"{'N':>5s} | {'Wall(ms)':>9s} | {'Kern(ms)':>9s} | "
            f"{'Wall Opts/s':>13s} | {'Kern Opts/s':>13s} | {'RMS Err':>10s}"
        )
        print("-" * 74)
        for N in (31, 51, 101, 201, 501, 1001, 2001):
            wall_ms, kern_ms, prices = _bench_gpu_call(
                lambda N=N: v15.price_batch_cuda_lr_richardson(
                    *arrs,
                    nsteps=N,
                    exercise="american",
                    use_boundary=True,
                    use_analytic_short_circuit=False,
                    num_gpus=1,
                    return_kernel_ms=True,
                )
            )
            rms = float(np.sqrt(np.mean((prices - ref) ** 2)))
            wall_ops = n_opts / (wall_ms * 1e-3)
            kern_ops = n_opts / (kern_ms * 1e-3) if kern_ms > 0 else 0.0
            print(
                f"{N:5d} | {wall_ms:8.3f}  | {kern_ms:8.3f}  | "
                f"{wall_ops:13,.0f} | {kern_ops:13,.0f} | {rms:10.6f}"
            )
            rows.append(
                {
                    "N": N,
                    "wall_ms": round(wall_ms, 4),
                    "kernel_ms": round(kern_ms, 4),
                    "wall_opts_per_s": round(wall_ops, 1),
                    "kernel_opts_per_s": round(kern_ops, 1),
                    "rms_err": rms,
                }
            )
        report["spy_ladder"][ds_name] = rows

        # Adaptive-N GPU sweep on the same dataset.
        adapt_rows = []
        print(f"\n=== 1x H100 Adaptive-N GPU: {ds_name} ===")
        for tol in (1e-2, 1e-3, 1e-4):
            def _run_adapt(t=tol):
                p, st = v15.price_batch_cuda_adaptive_lr_richardson(
                    *arrs, tol=t, n_min=15, n_max=2047,
                    use_analytic_short_circuit=True, num_gpus=1, return_stats=True,
                )
                return p, st["kernel_ms"]

            wall_ms, kern_ms, prices = _bench_gpu_call(_run_adapt)
            _, st = v15.price_batch_cuda_adaptive_lr_richardson(
                *arrs, tol=tol, n_min=15, n_max=2047,
                use_analytic_short_circuit=True, num_gpus=1, return_stats=True,
            )
            rms = float(np.sqrt(np.mean((prices - ref) ** 2)))
            print(
                f"  tol={tol:7.0e} | wall={wall_ms:7.3f} ms | kern={kern_ms:7.3f} ms | "
                f"mean_N={st['mean_n']:6.1f} | sc={st['short_circuited']:4d} | RMS={rms:.6f}"
            )
            adapt_rows.append(
                {
                    "tol": tol,
                    "wall_ms": round(wall_ms, 4),
                    "kernel_ms": round(kern_ms, 4),
                    "mean_n": round(st["mean_n"], 2),
                    "short_circuited": st["short_circuited"],
                    "rms_err": rms,
                }
            )
        report["spy_adaptive"][ds_name] = adapt_rows

    # 3. Throughput saturation curve on 1x H100 (8k -> 10M contracts).
    base_arrs, _ = _load_chain(proc, "benchmark_chain")
    print("\n=== 1x H100 Throughput Saturation (base SPY distribution) ===")
    print(
        f"{'Batch M':>10s} | {'N':>5s} | {'Wall(ms)':>9s} | {'Kern(ms)':>9s} | "
        f"{'Wall Opts/s':>14s} | {'Kern Opts/s':>14s}"
    )
    print("-" * 78)
    for N in (31, 201, 2001):
        batch_sizes = (8169, 65536, 262144, 1048576, 10000000) if N <= 201 else (8169, 65536, 262144)
        for M in batch_sizes:
            tiled = _tile_batch(base_arrs, M)
            wall_ms, kern_ms, _ = _bench_gpu_call(
                lambda tiled=tiled, N=N: v15.price_batch_cuda_lr_richardson(
                    *tiled, nsteps=N, use_boundary=True,
                    use_analytic_short_circuit=False, num_gpus=1, return_kernel_ms=True,
                ),
                repeats=5,
            )
            w_ops = M / (wall_ms * 1e-3)
            k_ops = M / (kern_ms * 1e-3) if kern_ms > 0 else 0.0
            print(
                f"{M:10,d} | {N:5d} | {wall_ms:8.2f}  | {kern_ms:8.2f}  | "
                f"{w_ops:14,.0f} | {k_ops:14,.0f}"
            )
            report["saturation"].append(
                {
                    "batch_size": M,
                    "N": N,
                    "wall_ms": round(wall_ms, 3),
                    "kernel_ms": round(kern_ms, 3),
                    "wall_opts_per_s": round(w_ops, 1),
                    "kernel_opts_per_s": round(k_ops, 1),
                }
            )

    return report


@app.function(gpu="H100:8", image=cuda_image, timeout=1800)
def run_multi8_h100_suite() -> dict:
    sys.path.insert(0, "/app/faster-binomial-trees")
    sys.path.insert(0, "/app/faster-binomial-trees/engines")
    import v15_cuda_lr_gpu as v15

    proc = Path("/app/data/processed")
    n_gpus = v15.cuda_device_count()
    devices = [v15.cuda_device_info(g) for g in range(n_gpus)]
    print(f"=== Multi-GPU Node: {n_gpus} GPUs ({devices[0]['name']}) ===")

    base_arrs, _ = _load_chain(proc, "benchmark_chain")
    scaling_rows = []

    # 10M contracts (strong scaling 1 -> 2 -> 4 -> 8 GPUs) and 36M contracts (18 yrs SPY).
    configs = [
        (10_000_000, 31, (1, 2, 4, 8)),
        (10_000_000, 201, (1, 2, 4, 8)),
        (36_000_000, 201, (1, 8)),
    ]

    print(
        f"{'Batch M':>10s} | {'N':>4s} | {'GPUs':>4s} | {'Wall(ms)':>9s} | "
        f"{'Kern(ms)':>9s} | {'Wall Opts/s':>15s} | {'Kern Opts/s':>15s}"
    )
    print("-" * 82)

    for M, N, gpu_counts in configs:
        tiled = _tile_batch(base_arrs, M)
        for ng in gpu_counts:
            if ng > n_gpus:
                continue
            wall_ms, kern_ms, _ = _bench_gpu_call(
                lambda tiled=tiled, N=N, ng=ng: v15.price_batch_cuda_lr_richardson(
                    *tiled,
                    nsteps=N,
                    exercise="american",
                    use_boundary=True,
                    use_analytic_short_circuit=False,
                    num_gpus=ng,
                    return_kernel_ms=True,
                ),
                repeats=5,
            )
            w_ops = M / (wall_ms * 1e-3)
            k_ops = M / (kern_ms * 1e-3) if kern_ms > 0 else 0.0
            print(
                f"{M:10,d} | {N:4d} | {ng:4d} | {wall_ms:8.2f}  | "
                f"{kern_ms:8.2f}  | {w_ops:15,.0f} | {k_ops:15,.0f}"
            )
            scaling_rows.append(
                {
                    "batch_size": M,
                    "N": N,
                    "num_gpus": ng,
                    "wall_ms": round(wall_ms, 3),
                    "kernel_ms": round(kern_ms, 3),
                    "wall_opts_per_s": round(w_ops, 1),
                    "kernel_opts_per_s": round(k_ops, 1),
                }
            )

    return {
        "num_gpus": n_gpus,
        "devices": devices,
        "multi_gpu_scaling": scaling_rows,
    }


@app.local_entrypoint()
def main(mode: str = "single"):
    if mode not in ("single", "multi8", "all"):
        raise ValueError(f"mode must be 'single', 'multi8', or 'all', got {mode!r}")

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    payload = {}

    if mode in ("single", "all"):
        payload["single_h100"] = run_single_h100_suite.remote()
    if mode in ("multi8", "all"):
        payload["multi8_h100"] = run_multi8_h100_suite.remote()

    out_path = RESULTS_DIR / f"v15-cuda-h100-{mode}.json"
    out_path.write_text(json.dumps(payload, indent=2))
    print(f"\nSaved Modal GPU benchmark results to {out_path}")
