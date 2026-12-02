"""Plug-and-play apples-to-apples benchmark backend for all binomial tree variations.

Auto-discovers every implemented/compiled model variation (v00 baselines through
v09 multi-core batch pricers), plus any custom algorithm plugged in via
--plugin path/to/module.py:func_name[:parity], and evaluates them on the exact
same SPY benchmark datasets using scripts/accuracy_metrics.py against Step 2's
frozen ref_price column.

Usage examples (run from faster-binomial-trees/ or final-project/):
  # List discovered vs. unbuilt algorithms
  python3 scripts/benchmark_all_algos.py --list

  # Apples-to-apples N=100 run on full 8,169-contract chains (both q=0.013 & q=0.050)
  python3 scripts/benchmark_all_algos.py --nsteps 100 --repeats 3

  # Run only selected variants across a step ladder and save JSON/CSV/Markdown
  python3 scripts/benchmark_all_algos.py --only v02 v03 v05 v06 --ladder 50 100 200 500 \\
      --json-out ../results/bench.json --csv-out ../results/bench.csv --md-out ../results/bench.md

  # Plug in any arbitrary batch function (signature: (callput, S, K, r, T, sigma, q, nsteps=..., exercise=...))
  python3 scripts/benchmark_all_algos.py --only custom --plugin my_algo.py:price_batch_custom:odd --nsteps 100
"""

import os

# Pin BLAS threads to 1 before importing NumPy (leave OMP_NUM_THREADS unset so
# multi-core OpenMP/Numba variants v03c/v08/v09 can use all available cores).
for _env_var in (
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "BLIS_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
):
    os.environ.setdefault(_env_var, "1")

import argparse
from dataclasses import dataclass
import gc
import importlib
import importlib.util
import inspect
import json
from pathlib import Path
import statistics
import sys
import time
from typing import Callable

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent.parent
SCRIPTS_DIR = ROOT / "scripts" / "data"
PROC_DIR = ROOT.parent / "data" / "processed"

FULL_DATASETS = {
    "base": ("benchmark_chain", PROC_DIR / "benchmark_chain.parquet"),
    "high_div": ("benchmark_chain_high_div", PROC_DIR / "benchmark_chain_high_div.parquet"),
}
SUBSET_DATASETS = {
    "base": ("stratified_100_chain", PROC_DIR / "stratified_100_chain.parquet"),
    "high_div": ("stratified_100_high_div", PROC_DIR / "stratified_100_high_div.parquet"),
}

sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'engines'))
sys.path.insert(0, str(SCRIPTS_DIR))
from accuracy_metrics import (  # noqa: E402
    TOLERANCE_LADDER,
    compute_error_metrics,
    find_min_steps_for_tolerance,
)


@dataclass
class AlgoSpec:
    """Descriptor for one registered pricing algorithm variant."""

    algo_id: str
    label: str
    step: str
    runner: Callable[[tuple, int], np.ndarray]
    source: str
    parity_mode: str = "any"  # "any", "odd", "even_ge4", "ge2", or "adaptive"
    crr_exact: bool = False  # True if algorithm matches CRR at same N
    oscillating: bool = False  # True for plain CRR (consecutive-pair tolerance rule)
    adaptive: bool = False  # True for tolerance-driven adaptive-N variants (v10, v14, v15c)
    stats_runner: Callable[[tuple, float], dict] | None = None  # Optional adaptive stats probe


def effective_nsteps(nsteps: int, parity_mode: str) -> int:
    if parity_mode == "odd":
        n = max(3, nsteps)
        return n if n % 2 == 1 else n + 1
    if parity_mode == "even_ge4":
        n = max(4, nsteps)
        return n if n % 2 == 0 else n + 1
    if parity_mode == "ge2":
        return max(2, nsteps)
    return max(1, nsteps)


def prepare_arrays(df: pd.DataFrame) -> tuple:
    callput = np.where(df["option_type"].to_numpy() == "call", 1, -1).astype(np.int64)
    S = np.ascontiguousarray(df["S"].to_numpy(dtype=np.float64))
    K = np.ascontiguousarray(df["K"].to_numpy(dtype=np.float64))
    r = np.ascontiguousarray(df["r"].to_numpy(dtype=np.float64))
    T = np.ascontiguousarray(df["T"].to_numpy(dtype=np.float64))
    sigma = np.ascontiguousarray(df["sigma"].to_numpy(dtype=np.float64))
    q = np.ascontiguousarray(df["q"].to_numpy(dtype=np.float64))
    return callput, S, K, r, T, sigma, q


def _load_py_from_source(mod_name: str, py_path: Path):
    if not py_path.exists():
        return None
    spec = importlib.util.spec_from_file_location(mod_name, py_path)
    if spec is None or spec.loader is None:
        return None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _try_import(mod_name: str):
    try:
        return importlib.import_module(mod_name)
    except Exception:
        return None


def _run_scalar_crr(fn, arrays: tuple, nsteps: int) -> np.ndarray:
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


def _run_scalar_crr_tree(fn, arrays: tuple, nsteps: int) -> np.ndarray:
    callput, S, K, r, T, sigma, q = arrays
    n = len(S)
    out = np.empty(n, dtype=np.float64)
    for i in range(n):
        res = fn(
            int(callput[i]),
            float(S[i]),
            float(K[i]),
            float(r[i]),
            float(T[i]),
            float(sigma[i]),
            divrate=float(q[i]),
            nsteps=nsteps,
        )
        out[i] = float(res["am_value"])
    return out


def _make_batch_runner(fn, **extra_kwargs) -> Callable[[tuple, int], np.ndarray]:
    try:
        params = inspect.signature(fn).parameters
        has_sig = True
    except (ValueError, TypeError):
        params = {}
        has_sig = False

    if has_sig:
        filtered_kwargs = {k: v for k, v in extra_kwargs.items() if k in params}
    else:
        filtered_kwargs = dict(extra_kwargs)

    def _run(arrays: tuple, nsteps: int) -> np.ndarray:
        callput, S, K, r, T, sigma, q = arrays
        kwargs = dict(filtered_kwargs)
        kwargs["nsteps"] = nsteps
        if (not has_sig or "exercise" in params) and "exercise" not in kwargs:
            kwargs["exercise"] = "american"
        res = fn(callput, S, K, r, T, sigma, q, **kwargs)
        if isinstance(res, tuple):
            res = res[0]
        return np.asarray(res, dtype=np.float64)

    return _run


def _make_adaptive_runner(fn, **extra_kwargs):
    """Build (timed_runner(arrays, tol), stats_runner(arrays, tol)) for adaptive-N algos."""
    try:
        params = inspect.signature(fn).parameters
        has_sig = True
    except (ValueError, TypeError):
        params = {}
        has_sig = False

    if has_sig:
        filtered_kwargs = {k: v for k, v in extra_kwargs.items() if k in params}
    else:
        filtered_kwargs = dict(extra_kwargs)

    def _run(arrays: tuple, tol: float) -> np.ndarray:
        callput, S, K, r, T, sigma, q = arrays
        kwargs = dict(filtered_kwargs)
        kwargs["tol"] = float(tol)
        if (not has_sig or "exercise" in params) and "exercise" not in kwargs:
            kwargs["exercise"] = "american"
        if not has_sig or "return_stats" in params:
            kwargs["return_stats"] = False
        res = fn(callput, S, K, r, T, sigma, q, **kwargs)
        if isinstance(res, tuple):
            res = res[0]
        return np.asarray(res, dtype=np.float64)

    def _stats(arrays: tuple, tol: float) -> dict:
        if has_sig and "return_stats" not in params:
            return {}
        callput, S, K, r, T, sigma, q = arrays
        kwargs = dict(filtered_kwargs)
        kwargs["tol"] = float(tol)
        if (not has_sig or "exercise" in params) and "exercise" not in kwargs:
            kwargs["exercise"] = "american"
        kwargs["return_stats"] = True
        res = fn(callput, S, K, r, T, sigma, q, **kwargs)
        if isinstance(res, tuple) and len(res) >= 2 and isinstance(res[1], dict):
            return res[1]
        return {}

    return _run, _stats


def load_plugin_spec(plugin_str: str, idx: int) -> AlgoSpec:
    """Load a user plugin formatted as path_or_module:func_name[:parity_mode]."""
    parts = plugin_str.split(":")
    if len(parts) < 2 or len(parts) > 3:
        raise ValueError(
            f"Invalid --plugin {plugin_str!r}; expected path_or_module:func_name[:any|odd|even_ge4|ge2]"
        )
    target, fn_name = parts[0], parts[1]
    parity_mode = parts[2] if len(parts) == 3 else "any"
    if parity_mode not in ("any", "odd", "even_ge4", "ge2"):
        raise ValueError(f"Unsupported parity mode {parity_mode!r} in --plugin")

    p = Path(target)
    if p.suffix == ".py" or p.exists():
        resolved = p if p.is_absolute() else (Path.cwd() / p)
        if not resolved.exists():
            resolved = ROOT / p
        mod = _load_py_from_source(f"_user_plugin_{idx}_{resolved.stem}", resolved)
        if mod is None:
            raise FileNotFoundError(f"Could not load plugin module from {target}")
        source = str(resolved)
    else:
        mod = importlib.import_module(target)
        source = getattr(mod, "__file__", target)

    fn = getattr(mod, fn_name, None)
    if fn is None or not callable(fn):
        raise AttributeError(f"Function {fn_name!r} not found in {target}")

    algo_id = f"custom_{Path(target).stem}_{fn_name}"
    return AlgoSpec(
        algo_id=algo_id,
        label=f"{Path(target).stem}.{fn_name}",
        step="Plugin",
        runner=_make_batch_runner(fn),
        source=source,
        parity_mode=parity_mode,
        crr_exact=False,
    )


def discover_algorithms(
    plugins: list[str] | None = None,
    num_threads: int = 8,
) -> tuple[list[AlgoSpec], list[tuple[str, str]]]:
    """Discover all implemented algorithms (v00 through v09 + plugins) and list skipped ones."""
    specs: list[AlgoSpec] = []
    skipped: list[tuple[str, str]] = []

    # v00 baselines (uncompiled NumPy, compiled NumPy .so, compiled 3-node CV .so)
    crr_py = _load_py_from_source("crr_binomial_uncompiled", ROOT / "crr_binomial.py")
    if crr_py is not None and hasattr(crr_py, "crr_binomial"):
        specs.append(
            AlgoSpec(
                algo_id="v00_crr_numpy_py",
                label="v00 crr_binomial (.py)",
                step="Base",
                runner=lambda a, n, f=crr_py.crr_binomial: _run_scalar_crr(f, a, n),
                source=str(ROOT / "crr_binomial.py"),
                crr_exact=True,
                oscillating=True,
            )
        )
    else:
        skipped.append(("v00_crr_numpy_py", "crr_binomial.py not found"))

    crr_so = _try_import("crr_binomial")
    if crr_so is not None and getattr(crr_so, "__file__", "").endswith(".so"):
        specs.append(
            AlgoSpec(
                algo_id="v00_crr_numpy_so",
                label="v00 crr_binomial (.so)",
                step="Base",
                runner=lambda a, n, f=crr_so.crr_binomial: _run_scalar_crr(f, a, n),
                source=crr_so.__file__,
                crr_exact=True,
                oscillating=True,
            )
        )
    else:
        skipped.append(("v00_crr_numpy_so", "crr_binomial .so not compiled"))

    enh_so = _try_import("enhanced_binomial_tree")
    if enh_so is not None and getattr(enh_so, "__file__", "").endswith(".so"):
        specs.append(
            AlgoSpec(
                algo_id="v00_crr_tree_so",
                label="v00 crr_tree (.so 3-node)",
                step="Base",
                runner=lambda a, n, f=enh_so.crr_tree: _run_scalar_crr_tree(f, a, n),
                source=enh_so.__file__,
                crr_exact=True,
                oscillating=True,
            )
        )
    else:
        skipped.append(("v00_crr_tree_so", "enhanced_binomial_tree .so not compiled"))

    # Planned variations v01 through v09
    planned = [
        ("v01_crr_pure_python", "v01_crr_pure_python", "price_batch_pure_python", "v01 CRR vanilla Python", "Step 1", "any", True, True, {}),
        ("v02_crr_numpy_batch", "v02_crr_numpy_batch", "price_batch_numpy", "v02 CRR 2D NumPy batch", "Step 3", "any", True, True, {}),
        ("v03_crr_compiled", "v03_crr_compiled", "price_batch_compiled", "v03 CRR Cython (1 core)", "Step 4", "any", True, True, {}),
        ("v03b_crr_numba", "v03b_crr_numba", "price_batch_numba", "v03b CRR Numba (1 core)", "Step 4", "any", True, True, {}),
        ("v03c_crr_numba_parallel", "v03b_crr_numba", "price_batch_numba_parallel", "v03c CRR Numba (multi-core)", "Step 4", "any", True, True, {}),
        ("v04_crr_bbs", "v04_crr_bbs", "price_batch_crr_bbs", "v04 CRR + Terminal BS", "Step 5", "ge2", False, False, {}),
        ("v04b_crr_bbsr", "v04b_crr_bbsr", "price_batch_crr_bbsr", "v04b CRR + BBSR", "Step 5", "even_ge4", False, False, {}),
        ("v05_tian", "v05_tian", "price_batch_tian", "v05 Tian", "Step 6", "any", False, False, {"use_bbs": False}),
        ("v05b_tian_bbs", "v05_tian", "price_batch_tian_bbs", "v05b Tian + BBS", "Step 6", "ge2", False, False, {}),
        ("v06_lr", "v06_leisen_reimer_bbs", "price_batch_lr", "v06 Leisen-Reimer", "Step 6", "odd", False, False, {"use_bbs": False}),
        ("v06b_lr_richardson", "v06_leisen_reimer_bbs", "price_batch_lr_richardson", "v06b LR + Richardson", "Step 6", "odd", False, False, {}),
        ("v06c_lr_bbs", "v06_leisen_reimer_bbs", "price_batch_lr_bbs", "v06c LR + BBS", "Step 6", "odd", False, False, {}),
        ("v07_crr_pruned", "v07_boundary_pruning", "price_batch_crr_pruned", "v07 CRR pruned", "Step 7", "any", True, True, {}),
        ("v07b_crr_bbs_pruned", "v07_boundary_pruning", "price_batch_crr_bbs_pruned", "v07b CRR+BBS pruned", "Step 7", "ge2", False, False, {}),
        ("v07c_tian_pruned", "v07_boundary_pruning", "price_batch_tian_pruned", "v07c Tian pruned", "Step 7", "any", False, False, {}),
        ("v07d_lr_pruned", "v07_boundary_pruning", "price_batch_lr_pruned", "v07d LR pruned", "Step 7", "odd", False, False, {"use_bbs": False}),
        ("v07e_lr_richardson_pruned", "v07_boundary_pruning", "price_batch_lr_richardson_pruned", "v07e LR+Rich pruned", "Step 7", "odd", False, False, {}),
        ("v07f_lr_bbs_pruned", "v07_boundary_pruning", "price_batch_lr_bbs_pruned", "v07f LR+BBS pruned", "Step 7", "odd", False, False, {}),
        ("v08_shared_lattice_crr", "v08_batch_shared_lattice", "price_batch_shared_lattice", f"v08 Shared-lat CRR ({num_threads}t)", "Step 8", "any", True, True, {"tree": "crr", "use_bbs": False, "fallback_to_tian": False, "parallel": True, "num_threads": num_threads}),
        ("v08b_shared_lattice_tian_bbs", "v08_batch_shared_lattice", "price_batch_shared_lattice", f"v08b Shared-lat Tian+BBS ({num_threads}t)", "Step 8", "ge2", False, False, {"tree": "tian", "use_bbs": True, "parallel": True, "num_threads": num_threads}),
        ("v09_parallel_lr", "v09_batch_parallel_lr", "price_batch_parallel_lr", f"v09 Parallel LR ({num_threads}t)", "Step 8", "odd", False, False, {"use_bbs": False, "parallel": True, "num_threads": num_threads}),
        ("v09b_parallel_lr_richardson", "v09_batch_parallel_lr", "price_batch_parallel_lr_richardson", f"v09b Parallel LR+Rich ({num_threads}t)", "Step 8", "odd", False, False, {"parallel": True, "num_threads": num_threads}),
        ("v10_rust_simd_lr", "v10_rust_simd_lr", "price_batch_rust_simd_lr", f"v10r Rust SIMD LR ({num_threads}t)", "Rust", "odd", False, False, {"parallel": True, "num_threads": num_threads}),
        ("v10b_rust_simd_lr_richardson", "v10_rust_simd_lr", "price_batch_rust_simd_lr_richardson", f"v10rb Rust SIMD LR+R ({num_threads}t)", "Rust", "odd", False, False, {"parallel": True, "num_threads": num_threads}),
        ("v11_lr_otm", "v11_lr_otm_truncated", "price_batch_lr_otm", f"v11 OTM-Trunc LR ({num_threads}t)", "Step 11", "odd", False, False, {"use_bbs": False, "parallel": True, "num_threads": num_threads}),
        ("v11b_lr_otm_richardson", "v11_lr_otm_truncated", "price_batch_lr_otm_richardson", f"v11b OTM-Trunc LR+R ({num_threads}t)", "Step 11", "odd", False, False, {"parallel": True, "num_threads": num_threads}),
        ("v12_lr_hybrid_ftz_fma", "v12_lr_hybrid_ftz_fma", "price_batch_hybrid_lr", f"v12 Hybrid FTZ/FMA ({num_threads}t)", "Step 12", "odd", False, False, {"use_bbs": False, "parallel": True, "num_threads": num_threads}),
        ("v12b_lr_hybrid_ftz_fma_richardson", "v12_lr_hybrid_ftz_fma", "price_batch_hybrid_lr_richardson", f"v12b Hybrid+Rich ({num_threads}t)", "Step 12", "odd", False, False, {"parallel": True, "num_threads": num_threads}),
        ("v13_lr_multistep_fused", "v13_lr_multistep_fused", "price_batch_lr_multistep_fused", f"v13 Fused-4 LR ({num_threads}t)", "Step 13", "odd", False, False, {"use_bbs": False, "parallel": True, "num_threads": num_threads}),
        ("v13b_lr_multistep_fused_richardson", "v13_lr_multistep_fused", "price_batch_lr_richardson_multistep_fused", f"v13b Fused-4 LR+R ({num_threads}t)", "Step 13", "odd", False, False, {"parallel": True, "num_threads": num_threads}),
        ("v14_lr_stacked_fixed", "v14_lr_stacked_all", "price_batch_stacked_lr_richardson", f"v14 Stacked Fixed-N ({num_threads}t)", "Step 14", "odd", False, False, {"use_adaptive": False, "parallel": True, "num_threads": num_threads}),
        ("v15_cuda_lr", "v15_cuda_lr_gpu", "price_batch_cuda_lr", "v15 CUDA GPU LR", "Step 15", "odd", False, False, {"use_analytic_short_circuit": False}),
        ("v15b_cuda_lr_richardson", "v15_cuda_lr_gpu", "price_batch_cuda_lr_richardson", "v15b CUDA GPU LR+Rich", "Step 15", "odd", False, False, {"use_analytic_short_circuit": False}),
    ]

    for (
        algo_id,
        mod_name,
        fn_name,
        label,
        step,
        parity_mode,
        crr_exact,
        oscillating,
        extra_kwargs,
    ) in planned:
        mod = _try_import(mod_name)
        if mod is None:
            skipped.append((algo_id, f"{mod_name} not implemented/built"))
            continue
        if mod_name == "v15_cuda_lr_gpu" and hasattr(mod, "cuda_device_count"):
            if mod.cuda_device_count() <= 0:
                skipped.append((algo_id, "no CUDA GPU visible"))
                continue
        fn = getattr(mod, fn_name, None)
        if fn is None:
            skipped.append((algo_id, f"{mod_name}.{fn_name} not found"))
            continue
        specs.append(
            AlgoSpec(
                algo_id=algo_id,
                label=label,
                step=step,
                runner=_make_batch_runner(fn, **extra_kwargs),
                source=getattr(mod, "__file__", mod_name),
                parity_mode=parity_mode,
                crr_exact=crr_exact,
                oscillating=oscillating,
            )
        )

    # Tolerance-driven adaptive-N variations (Steps 10, 14, 15)
    planned_adaptive = [
        ("v10_lr_adaptive_n", "v10_lr_adaptive_n", "price_batch_adaptive_lr_richardson", f"v10 Adaptive-N LR+R ({num_threads}t)", "Step 10", {"parallel": True, "num_threads": num_threads}),
        ("v14b_lr_stacked_adaptive", "v14_lr_stacked_all", "price_batch_stacked_lr_richardson", f"v14b Stacked Adapt ({num_threads}t)", "Step 14", {"use_adaptive": True, "parallel": True, "num_threads": num_threads}),
        ("v15c_cuda_adaptive", "v15_cuda_lr_gpu", "price_batch_cuda_adaptive_lr_richardson", "v15c CUDA Adaptive-N", "Step 15", {"use_analytic_short_circuit": True}),
    ]

    for algo_id, mod_name, fn_name, label, step, extra_kwargs in planned_adaptive:
        mod = _try_import(mod_name)
        if mod is None:
            skipped.append((algo_id, f"{mod_name} not implemented/built"))
            continue
        if mod_name == "v15_cuda_lr_gpu" and hasattr(mod, "cuda_device_count"):
            if mod.cuda_device_count() <= 0:
                skipped.append((algo_id, "no CUDA GPU visible"))
                continue
        fn = getattr(mod, fn_name, None)
        if fn is None:
            skipped.append((algo_id, f"{mod_name}.{fn_name} not found"))
            continue
        timed_runner, stats_runner = _make_adaptive_runner(fn, **extra_kwargs)
        specs.append(
            AlgoSpec(
                algo_id=algo_id,
                label=label,
                step=step,
                runner=timed_runner,
                source=getattr(mod, "__file__", mod_name),
                parity_mode="adaptive",
                crr_exact=False,
                oscillating=False,
                adaptive=True,
                stats_runner=stats_runner,
            )
        )

    for idx, plugin_str in enumerate(plugins or []):
        specs.append(load_plugin_spec(plugin_str, idx))

    return specs, skipped


def time_algo(
    runner: Callable[[tuple, int], np.ndarray],
    arrays: tuple,
    nsteps: int,
    repeats: int,
    min_sample_s: float = 0.05,
) -> tuple[float, np.ndarray, int]:
    """Warmup once, then measure median elapsed seconds per batch call.

    For sub-50ms compiled runs, automatically batches inner iterations so each
    timed sample stays well above timer/scheduling jitter.
    """
    t0 = time.perf_counter()
    warmup_out = runner(arrays, nsteps)
    t_warm = time.perf_counter() - t0

    inner_iters = 1
    if t_warm > 0.0 and t_warm < min_sample_s:
        inner_iters = max(1, min(200, int(min_sample_s / t_warm)))

    samples: list[float] = []
    last_out = warmup_out
    was_gc = gc.isenabled()
    gc.disable()
    try:
        for _ in range(repeats):
            t0 = time.perf_counter()
            for _ in range(inner_iters):
                last_out = runner(arrays, nsteps)
            samples.append((time.perf_counter() - t0) / inner_iters)
    finally:
        if was_gc:
            gc.enable()

    return statistics.median(samples), last_out, inner_iters


def benchmark_dataset_at_n(
    ds_label: str,
    df: pd.DataFrame,
    arrays: tuple,
    specs: list[AlgoSpec],
    nsteps: int,
    repeats: int,
    max_seconds: float | None = None,
) -> list[dict]:
    n_opts = len(df)
    callput = arrays[0]
    has_ref = "ref_price" in df.columns
    ref_prices = df["ref_price"].to_numpy(dtype=np.float64) if has_ref else None
    q_val = float(df["q"].iloc[0])

    print(
        f"\n=== {ds_label} (N={nsteps}, contracts={n_opts:,}, q={q_val:.3f}, "
        f"ref_price={'yes' if has_ref else 'no'}) ==="
    )

    header = (
        f"{'Algo':28s} | {'N':>4s} | {'Time(ms)':>9s} | {'Opts/s':>11s} | "
        f"{'us/opt':>8s} | {'vs v01':>8s} | {'Max|dCRR|':>9s}"
    )
    if has_ref:
        header += f" | {'RMS Err':>10s} | {'Max|Err|':>10s} | {'P99|Err|':>10s} | {'Bias':>10s} | {'Call RMS':>10s} | {'Put RMS':>10s}"
    print(header)
    print("-" * len(header))

    records: list[dict] = []
    crr_anchor_prices: np.ndarray | None = None
    v01_elapsed: float | None = None
    raw_runs: list[tuple[AlgoSpec, int, float, np.ndarray, int]] = []

    for spec in specs:
        eff_n = effective_nsteps(nsteps, spec.parity_mode)
        if max_seconds is not None:
            t_check0 = time.perf_counter()
            prices_warm = spec.runner(arrays, eff_n)
            t_check = time.perf_counter() - t_check0
            if t_check > max_seconds:
                print(
                    f"{spec.label:28s} | {eff_n:4d} |  SKIPPED (warmup {t_check:.2f}s > {max_seconds:.1f}s)"
                )
                continue
            # Reuse warmup knowledge: run repeats
            inner_iters = 1 if t_check >= 0.05 else max(1, min(200, int(0.05 / max(t_check, 1e-9))))
            samples = []
            prices = prices_warm
            was_gc = gc.isenabled()
            gc.disable()
            try:
                for _ in range(repeats):
                    t0 = time.perf_counter()
                    for _ in range(inner_iters):
                        prices = spec.runner(arrays, eff_n)
                    samples.append((time.perf_counter() - t0) / inner_iters)
            finally:
                if was_gc:
                    gc.enable()
            elapsed = statistics.median(samples)
        else:
            elapsed, prices, inner_iters = time_algo(spec.runner, arrays, eff_n, repeats)

        assert prices.shape == (n_opts,), f"{spec.algo_id}: bad shape {prices.shape}"
        assert np.all(np.isfinite(prices)), f"{spec.algo_id}: non-finite values"
        assert float(np.min(prices)) >= -1e-10, f"{spec.algo_id}: negative price {np.min(prices)}"

        if spec.algo_id == "v01_crr_pure_python":
            v01_elapsed = elapsed
            crr_anchor_prices = prices
        elif crr_anchor_prices is None and spec.crr_exact and eff_n == nsteps:
            crr_anchor_prices = prices

        raw_runs.append((spec, eff_n, elapsed, prices, inner_iters))

    for spec, eff_n, elapsed, prices, inner_iters in raw_runs:
        time_ms = 1e3 * elapsed
        opts_per_s = n_opts / elapsed
        us_per_opt = 1e6 * elapsed / n_opts
        if v01_elapsed is not None and elapsed > 0:
            speedup: float | None = v01_elapsed / elapsed
            speedup_str = f"{speedup:7.2f}x"
        else:
            speedup = None
            speedup_str = f"{'---':>8s}"

        if spec.crr_exact and crr_anchor_prices is not None and eff_n == nsteps:
            max_dcrr = float(np.max(np.abs(prices - crr_anchor_prices)))
            dcrr_str = f"{max_dcrr:9.2e}"
        else:
            max_dcrr = None
            dcrr_str = f"{'---':>9s}"

        metrics = None
        ref_str = ""
        if has_ref and ref_prices is not None:
            metrics = compute_error_metrics(prices, ref_prices, callput=callput)
            ref_str = (
                f" | {metrics['rms_error']:10.6f} | {metrics['max_abs_error']:10.6f} | "
                f"{metrics['p99_abs_error']:10.6f} | {metrics['mean_signed_error']:+10.6f} | "
                f"{metrics['calls']['rms_error']:10.6f} | {metrics['puts']['rms_error']:10.6f}"
            )

        print(
            f"{spec.label:28s} | {eff_n:4d} | {time_ms:9.2f} | {opts_per_s:11.1f} | "
            f"{us_per_opt:8.2f} | {speedup_str} | {dcrr_str}{ref_str}"
        )

        rec = {
            "dataset": ds_label,
            "contracts": n_opts,
            "q": q_val,
            "requested_nsteps": nsteps,
            "effective_nsteps": eff_n,
            "algo_id": spec.algo_id,
            "label": spec.label,
            "step": spec.step,
            "source": spec.source,
            "oscillating": spec.oscillating,
            "elapsed_s": elapsed,
            "median_time_ms": time_ms,
            "opts_per_s": opts_per_s,
            "us_per_opt": us_per_opt,
            "speedup_vs_v01": speedup,
            "inner_iters": inner_iters,
            "max_diff_vs_crr": max_dcrr,
        }
        if metrics is not None:
            rec.update(
                {
                    "rms_error": metrics["rms_error"],
                    "max_abs_error": metrics["max_abs_error"],
                    "mae": metrics["mae"],
                    "p99_abs_error": metrics["p99_abs_error"],
                    "mean_signed_error": metrics["mean_signed_error"],
                    "filtered_mape": metrics["filtered_mape"],
                    "call_rms_error": metrics["calls"]["rms_error"],
                    "put_rms_error": metrics["puts"]["rms_error"],
                }
            )
        records.append(rec)

    return records


def benchmark_adaptive_dataset(
    ds_label: str,
    df: pd.DataFrame,
    arrays: tuple,
    adaptive_specs: list[AlgoSpec],
    tol_list: list[float],
    repeats: int,
) -> list[dict]:
    """Benchmark tolerance-driven adaptive-N algorithms (v10, v14b, v15c)."""
    if not adaptive_specs or not tol_list:
        return []

    n_opts = len(df)
    callput = arrays[0]
    has_ref = "ref_price" in df.columns
    ref_prices = df["ref_price"].to_numpy(dtype=np.float64) if has_ref else None
    q_val = float(df["q"].iloc[0])

    print(
        f"\n=== {ds_label} Adaptive-N Sweep (contracts={n_opts:,}, q={q_val:.3f}, "
        f"ref_price={'yes' if has_ref else 'no'}) ==="
    )
    header = (
        f"{'Algo':28s} | {'tol':>7s} | {'MeanN':>6s} | {'Time(ms)':>9s} | "
        f"{'Opts/s':>11s} | {'us/opt':>8s}"
    )
    if has_ref:
        header += f" | {'RMS Err':>10s} | {'Max|Err|':>10s} | {'P99|Err|':>10s} | {'Bias':>10s} | {'Call RMS':>10s} | {'Put RMS':>10s}"
    print(header)
    print("-" * len(header))

    records: list[dict] = []
    for spec in adaptive_specs:
        for tol in tol_list:
            elapsed, prices, inner_iters = time_algo(spec.runner, arrays, tol, repeats)
            assert prices.shape == (n_opts,), f"{spec.algo_id}: bad shape {prices.shape}"
            assert np.all(np.isfinite(prices)), f"{spec.algo_id}: non-finite values"
            assert float(np.min(prices)) >= -1e-10, f"{spec.algo_id}: negative price {np.min(prices)}"

            mean_n = None
            stats = {}
            if spec.stats_runner is not None:
                try:
                    stats = spec.stats_runner(arrays, tol)
                except Exception:
                    stats = {}
            if "mean_n" in stats:
                mean_n = float(stats["mean_n"])
            elif "n_used" in stats:
                mean_n = float(np.mean(stats["n_used"]))

            time_ms = 1e3 * elapsed
            opts_per_s = n_opts / elapsed
            us_per_opt = 1e6 * elapsed / n_opts
            mean_n_str = f"{mean_n:6.1f}" if mean_n is not None else f"{'---':>6s}"

            metrics = None
            ref_str = ""
            if has_ref and ref_prices is not None:
                metrics = compute_error_metrics(prices, ref_prices, callput=callput)
                ref_str = (
                    f" | {metrics['rms_error']:10.6f} | {metrics['max_abs_error']:10.6f} | "
                    f"{metrics['p99_abs_error']:10.6f} | {metrics['mean_signed_error']:+10.6f} | "
                    f"{metrics['calls']['rms_error']:10.6f} | {metrics['puts']['rms_error']:10.6f}"
                )

            print(
                f"{spec.label:28s} | {tol:7.0e} | {mean_n_str} | {time_ms:9.2f} | "
                f"{opts_per_s:11.1f} | {us_per_opt:8.2f}{ref_str}"
            )

            rec = {
                "dataset": ds_label,
                "contracts": n_opts,
                "q": q_val,
                "requested_nsteps": 0,
                "effective_nsteps": int(round(mean_n)) if mean_n is not None else 0,
                "target_tol": float(tol),
                "mean_n_used": mean_n,
                "adaptive": True,
                "algo_id": spec.algo_id,
                "label": spec.label,
                "step": spec.step,
                "source": spec.source,
                "oscillating": False,
                "elapsed_s": elapsed,
                "median_time_ms": time_ms,
                "opts_per_s": opts_per_s,
                "us_per_opt": us_per_opt,
                "speedup_vs_v01": None,
                "inner_iters": inner_iters,
                "max_diff_vs_crr": None,
            }
            if metrics is not None:
                rec.update(
                    {
                        "rms_error": metrics["rms_error"],
                        "max_abs_error": metrics["max_abs_error"],
                        "mae": metrics["mae"],
                        "p99_abs_error": metrics["p99_abs_error"],
                        "mean_signed_error": metrics["mean_signed_error"],
                        "filtered_mape": metrics["filtered_mape"],
                        "call_rms_error": metrics["calls"]["rms_error"],
                        "put_rms_error": metrics["puts"]["rms_error"],
                    }
                )
            records.append(rec)

    return records


def print_tolerance_summary(records: list[dict]) -> None:
    """Print time-to-tolerance summary whenever multiple step counts or adaptive tols are run."""
    df = pd.DataFrame(records)
    if df.empty or "rms_error" not in df.columns:
        return
    is_adapt_col = df["adaptive"].eq(True) if "adaptive" in df.columns else pd.Series(False, index=df.index)
    has_adaptive = bool(is_adapt_col.any())
    fixed_df = df[~is_adapt_col]
    if not has_adaptive and fixed_df["effective_nsteps"].nunique() < 2:
        return

    print("\n=== Time-to-Tolerance Summary (Fastest Point Hitting RMS <= tol) ===")
    for ds, ds_df in df.groupby("dataset", sort=False):
        print(f"\n  Dataset: {ds}")
        hdr = f"  {'Algo':28s}" + "".join(f" | {'tol=' + f'{tol:.0e}':>20s}" for tol in TOLERANCE_LADDER)
        print(hdr)
        print("  " + "-" * (len(hdr) - 2))
        for algo_id, adf in ds_df.groupby("algo_id", sort=False):
            label = adf["label"].iloc[0]
            algo_is_adapt = bool(adf["adaptive"].eq(True).iloc[0]) if "adaptive" in adf.columns else False
            cells = []
            if algo_is_adapt:
                for tol in TOLERANCE_LADDER:
                    ok = adf[adf["rms_error"] <= tol]
                    if ok.empty:
                        cells.append(f"{'---':>20s}")
                    else:
                        best = ok.loc[ok["median_time_ms"].idxmin()]
                        t_tag = f"{float(best['target_tol']):.0e}"
                        cells.append(f"{f't={t_tag} ({float(best.median_time_ms):.2f}ms)':>20s}")
            else:
                pairs = list(zip(adf["effective_nsteps"].tolist(), adf["rms_error"].tolist()))
                by_n = {int(r.effective_nsteps): float(r.median_time_ms) for r in adf.itertuples()}
                for tol in TOLERANCE_LADDER:
                    n_star = find_min_steps_for_tolerance(pairs, tol=tol, require_consecutive_pair=False)
                    if n_star is None:
                        cells.append(f"{'---':>20s}")
                    else:
                        cells.append(f"{f'N={n_star} ({by_n[n_star]:.2f}ms)':>20s}")
            print(f"  {label:28s}" + "".join(f" | {c}" for c in cells))


def render_markdown_table(records: list[dict]) -> str:
    df = pd.DataFrame(records)
    lines = ["# Unified Algorithm Benchmark Results\n"]
    has_ref = "rms_error" in df.columns
    is_adapt_col = df["adaptive"].eq(True) if "adaptive" in df.columns else pd.Series(False, index=df.index)
    fixed_df = df[~is_adapt_col]
    adapt_df = df[is_adapt_col]

    for (ds, req_n), gdf in fixed_df.groupby(["dataset", "requested_nsteps"], sort=False):
        q_val = gdf["q"].iloc[0]
        contracts = int(gdf["contracts"].iloc[0])
        lines.append(f"## {ds} (`N={req_n}`, {contracts:,} contracts, `q={q_val:.3f}`)\n")
        if has_ref:
            lines.append(
                "| Variant | Step | `N` | Median Time (ms) | Throughput (opts/s) | Latency (us/opt) | vs. `v01` | RMS Error | Max `\\|Err\\|` | P99 `\\|Err\\|` | Mean Signed Bias | Call RMS | Put RMS |"
            )
            lines.append("| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
        else:
            lines.append(
                "| Variant | Step | `N` | Median Time (ms) | Throughput (opts/s) | Latency (us/opt) | vs. `v01` |"
            )
            lines.append("| :--- | :--- | ---: | ---: | ---: | ---: | ---: |")

        for r in gdf.itertuples(index=False):
            sp_str = f"{r.speedup_vs_v01:.2f}x" if pd.notna(r.speedup_vs_v01) else "---"
            base_cols = (
                f"| `{r.label}` | {r.step} | {r.effective_nsteps} | {r.median_time_ms:.2f} | "
                f"{r.opts_per_s:,.1f} | {r.us_per_opt:.2f} | {sp_str} |"
            )
            if has_ref:
                base_cols += (
                    f" {r.rms_error:.6f} | {r.max_abs_error:.6f} | {r.p99_abs_error:.6f} | "
                    f"{r.mean_signed_error:+.6f} | {r.call_rms_error:.6f} | {r.put_rms_error:.6f} |"
                )
            lines.append(base_cols)
        lines.append("")

    for ds, gdf in adapt_df.groupby("dataset", sort=False):
        q_val = gdf["q"].iloc[0]
        contracts = int(gdf["contracts"].iloc[0])
        lines.append(f"## {ds} (Adaptive-N Sweep, {contracts:,} contracts, `q={q_val:.3f}`)\n")
        if has_ref:
            lines.append(
                "| Variant | Step | `tol` | Mean `N` | Median Time (ms) | Throughput (opts/s) | Latency (us/opt) | RMS Error | Max `\\|Err\\|` | P99 `\\|Err\\|` | Mean Signed Bias | Call RMS | Put RMS |"
            )
            lines.append("| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
        else:
            lines.append(
                "| Variant | Step | `tol` | Mean `N` | Median Time (ms) | Throughput (opts/s) | Latency (us/opt) |"
            )
            lines.append("| :--- | :--- | ---: | ---: | ---: | ---: | ---: |")

        for r in gdf.itertuples(index=False):
            mn = f"{r.mean_n_used:.1f}" if pd.notna(r.mean_n_used) else "---"
            base_cols = (
                f"| `{r.label}` | {r.step} | `{r.target_tol:.0e}` | {mn} | {r.median_time_ms:.2f} | "
                f"{r.opts_per_s:,.1f} | {r.us_per_opt:.2f} |"
            )
            if has_ref:
                base_cols += (
                    f" {r.rms_error:.6f} | {r.max_abs_error:.6f} | {r.p99_abs_error:.6f} | "
                    f"{r.mean_signed_error:+.6f} | {r.call_rms_error:.6f} | {r.put_rms_error:.6f} |"
                )
            lines.append(base_cols)
        lines.append("")

    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--nsteps", type=int, default=100, help="Target binomial tree steps N (ignored if --ladder is set)")
    parser.add_argument("--ladder", type=int, nargs="+", default=None, help="Optional step-count ladder (e.g. --ladder 50 100 200 500)")
    parser.add_argument("--repeats", type=int, default=3, help="Timed repetitions per algorithm (median reported)")
    parser.add_argument("--subset", action="store_true", help="Run on 100-option stratified subsets instead of full 8,169-contract chains")
    parser.add_argument(
        "--datasets",
        nargs="+",
        choices=("base", "high_div"),
        default=["base", "high_div"],
        help="Which benchmark slices to evaluate",
    )
    parser.add_argument("--only", nargs="+", default=None, help="Include only algo_ids matching any substring (e.g. --only v02 v03 v06)")
    parser.add_argument("--exclude", nargs="+", default=None, help="Exclude algo_ids matching any substring (e.g. --exclude v00 v01)")
    parser.add_argument(
        "--plugin",
        action="append",
        default=[],
        help="Plug in custom batch function: path_or_module:func_name[:any|odd|even_ge4|ge2]",
    )
    parser.add_argument(
        "--max-seconds",
        type=float,
        default=None,
        help="Optional per-point warmup timeout in seconds (skips slower algos at high N)",
    )
    parser.add_argument(
        "--threads",
        type=int,
        default=8,
        help="Thread count for multi-core variants (v03c..v14; default 8 for hybrid CPUs)",
    )
    parser.add_argument(
        "--adaptive-tols",
        type=float,
        nargs="+",
        default=[1e-2, 1e-3, 1e-4],
        help="Tolerance ladder for adaptive-N variants (v10, v14b, v15c; default: 1e-2 1e-3 1e-4)",
    )
    parser.add_argument("--list", action="store_true", help="List discovered and skipped algorithms, then exit")
    parser.add_argument("--json-out", type=Path, default=None, help="Save raw JSON results (outside faster-binomial-trees/)")
    parser.add_argument("--csv-out", type=Path, default=None, help="Save flat CSV results (outside faster-binomial-trees/)")
    parser.add_argument("--md-out", type=Path, default=None, help="Save Markdown summary table (outside faster-binomial-trees/)")
    args = parser.parse_args()

    if args.threads > 0:
        try:
            import numba
            numba.set_num_threads(min(args.threads, numba.config.NUMBA_DEFAULT_NUM_THREADS))
        except Exception:
            pass

    specs, skipped = discover_algorithms(args.plugin, num_threads=args.threads)
    if args.only:
        specs = [s for s in specs if any(tok in s.algo_id for tok in args.only)]
    if args.exclude:
        specs = [s for s in specs if not any(tok in s.algo_id for tok in args.exclude)]

    print(f"Discovered {len(specs)} active algorithm(s):")
    for s in specs:
        print(f"  [{s.step:6s}] {s.algo_id:30s} ({s.parity_mode:8s}) <- {s.source}")
    if skipped and not args.only:
        print(f"Skipped {len(skipped)} unimplemented/unbuilt algorithm(s):")
        for algo_id, reason in skipped:
            print(f"  [skip  ] {algo_id:30s} ({reason})")

    if args.list:
        return
    if not specs:
        raise SystemExit("No matching algorithms discovered.")

    ds_map = SUBSET_DATASETS if args.subset else FULL_DATASETS
    step_list = args.ladder if args.ladder else [args.nsteps]
    fixed_specs = [s for s in specs if not s.adaptive]
    adaptive_specs = [s for s in specs if s.adaptive]
    all_records: list[dict] = []

    for ds_key in args.datasets:
        ds_label, path = ds_map[ds_key]
        if not path.exists():
            print(f"\nWARNING: missing dataset {path}; skipping.")
            continue
        df = pd.read_parquet(path)
        arrays = prepare_arrays(df)
        if fixed_specs:
            for n_val in step_list:
                all_records.extend(
                    benchmark_dataset_at_n(
                        ds_label,
                        df,
                        arrays,
                        fixed_specs,
                        n_val,
                        args.repeats,
                        max_seconds=args.max_seconds,
                    )
                )
        if adaptive_specs:
            all_records.extend(
                benchmark_adaptive_dataset(
                    ds_label,
                    df,
                    arrays,
                    adaptive_specs,
                    args.adaptive_tols,
                    args.repeats,
                )
            )

    print_tolerance_summary(all_records)

    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(all_records, indent=2) + "\n")
        print(f"\nSaved JSON results to {args.json_out}")
    if args.csv_out is not None:
        args.csv_out.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(all_records).to_csv(args.csv_out, index=False)
        print(f"Saved CSV results to {args.csv_out}")
    if args.md_out is not None:
        args.md_out.parent.mkdir(parents=True, exist_ok=True)
        args.md_out.write_text(render_markdown_table(all_records))
        print(f"Saved Markdown table to {args.md_out}")


if __name__ == "__main__":
    main()
