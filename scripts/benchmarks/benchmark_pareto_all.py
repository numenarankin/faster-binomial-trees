"""Step 9: Final Pareto Benchmark Harness (Wall-Clock Time vs. Error).

Benchmarks every binomial pricing variation (v01 through v09, plus optional v00
homework baselines and ablations) across both full SPY option chains
(benchmark_chain.parquet with q=0.013 and benchmark_chain_high_div.parquet with
q=0.050) against Step 2's frozen ref_price column produced by the lattice-
independent Quadratic-Graded Rannacher Crank-Nicolson + Brennan-Schwartz PDE +
Richardson primary oracle (certified accuracy RMS <= 2e-6).

Generates machine-readable telemetry (JSON, CSV), a publication-ready Markdown
report, and four log-log / waterfall figure pairs (PNG + SVG) strictly outside
faster-binomial-trees/.
"""

from __future__ import annotations

import os

# Pin BLAS / numerical library threads and headless Matplotlib cache BEFORE
# importing numpy, scipy, or matplotlib so single-core variants stay strictly
# single-threaded and plotting never fails in headless environments.
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("BLIS_NUM_THREADS", "1")
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")
os.environ.setdefault("MPLCONFIGDIR", "/tmp/mplconfig")

import argparse
import copy
import csv
from dataclasses import dataclass, field
from datetime import datetime, timezone
import gc
import hashlib
import importlib
import importlib.util
import inspect
import json
import math
from pathlib import Path
import platform
import statistics
import subprocess
import sys
import time
from typing import Any, Callable, Sequence

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent.parent
SCRIPTS_DIR = ROOT / "scripts" / "data"
DEFAULT_DATA_DIR = ROOT.parent / "data" / "processed"
DEFAULT_RESULTS_DIR = ROOT.parent / "results"

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'engines'))
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

try:
    import accuracy_metrics as _step2_metrics
except ImportError:  # pragma: no cover
    _step2_metrics = None


# ---------------------------------------------------------------------------
# Constants, Grids, and Domain Rules
# ---------------------------------------------------------------------------

# Safely above Step 2's lattice-independent Quadratic-Graded Rannacher CN +
# Brennan-Schwartz PDE + Richardson primary oracle accuracy (RMS <= 2e-6).
CONVERGENCE_EPSILON_FLOOR: float = 1e-5
TOLERANCE_LADDER: tuple[float, ...] = (1e-2, 1e-3, 1e-4, 1e-5)
MAX_ERR_TOLERANCE_LADDER: tuple[float, ...] = (1e-1, 1e-2, 1e-3, 1e-4)
PLOT_ERROR_FLOOR: float = 1e-10
MAPE_PRICE_FLOOR: float = 0.05

LR_VARIANTS: frozenset[str] = frozenset(
    {
        "v06_lr",
        "v06_lr_bbs",
        "v06b_lr_richardson",
        "v07_lr_pruned",
        "v07_lr_richardson_pruned",
        "v07_lr_bbs_pruned",
        "v09_parallel_lr_1t",
        "v09_parallel_lr",
        "v09_parallel_lr_richardson",
        "v09_parallel_lr_bbs",
    }
)

CRR_OSCILLATING_VARIANTS: frozenset[str] = frozenset(
    {
        "v00_crr_orig_py",
        "v00_crr_orig_so",
        "v01_crr_pure_python",
        "v02a_crr_numpy_1d",
        "v02_crr_numpy_batch",
        "v03_crr_compiled",
        "v07_crr_pruned",
        "v08_shared_lattice_crr",
    }
)

# Serial single-core variants are trimmed to N <= 1000 / 1001 so full sweeps
# complete in ~3 to 6 minutes without tripping the 15 s warmup cutoff;
# multi-core v08 / v09 retain N = 2000 / 2001.
DEFAULT_STEP_GRIDS: dict[str, list[int]] = {
    "v00_crr_orig_py": [15, 25, 50, 51, 100, 101],
    "v00_crr_orig_so": [15, 25, 50, 51, 100, 101, 200, 201, 500, 501],
    "v01_crr_pure_python": [15, 25, 50, 51, 100, 101, 200, 201, 500, 501],
    "v02a_crr_numpy_1d": [15, 25, 50, 51, 100, 101, 200, 201, 500, 501],
    "v02_crr_numpy_batch": [15, 25, 50, 51, 100, 101, 200, 201, 500, 501, 1000],
    "v03_crr_compiled": [15, 25, 50, 51, 100, 101, 200, 201, 500, 501, 1000, 1001],
    "v04_crr_bbs": [15, 25, 50, 51, 100, 101, 200, 201, 500, 501, 1000],
    "v04b_crr_bbsr": [30, 50, 100, 200, 500, 1000, 1600],
    "v05_tian": [15, 25, 50, 100, 200, 500, 1000],
    "v05b_tian_bbs": [15, 25, 50, 100, 200, 500, 1000],
    "v06_lr": [11, 15, 21, 25, 31, 41, 51, 75, 101, 151, 201, 301, 501, 1001],
    "v06_lr_bbs": [11, 15, 21, 25, 31, 51, 101, 201, 501, 1001],
    "v06b_lr_richardson": [11, 15, 21, 25, 31, 51, 101, 201, 501, 1001],
    "v07_crr_pruned": [15, 25, 50, 51, 100, 101, 200, 201, 500, 501, 1000, 1001],
    "v07_lr_pruned": [11, 15, 21, 25, 31, 41, 51, 75, 101, 151, 201, 301, 501, 1001],
    "v07_lr_richardson_pruned": [11, 15, 21, 25, 31, 51, 101, 201, 501, 1001],
    "v07_lr_bbs_pruned": [11, 15, 21, 25, 31, 51, 101, 201, 501, 1001],
    "v08_shared_lattice_crr": [
        15, 25, 50, 51, 100, 101, 200, 201, 500, 501, 1000, 1001, 2000, 2001,
    ],
    "v08_shared_lattice_tian_bbs": [15, 25, 50, 100, 200, 500, 1000, 2000],
    "v09_parallel_lr_1t": [11, 15, 21, 25, 31, 41, 51, 75, 101, 151, 201, 301, 501, 1001],
    "v09_parallel_lr": [
        11, 15, 21, 25, 31, 41, 51, 75, 101, 151, 201, 301, 501, 1001, 2001,
    ],
    "v09_parallel_lr_richardson": [11, 15, 21, 25, 31, 51, 101, 201, 501, 1001, 2001],
    "v09_parallel_lr_bbs": [11, 15, 21, 25, 31, 51, 101, 201, 501, 1001, 2001],
}

QUICK_STEP_GRIDS: dict[str, list[int]] = {
    "v00_crr_orig_py": [15, 50, 100],
    "v00_crr_orig_so": [15, 50, 100],
    "v01_crr_pure_python": [15, 50, 100],
    "v02a_crr_numpy_1d": [15, 50, 100],
    "v02_crr_numpy_batch": [15, 50, 100],
    "v03_crr_compiled": [15, 50, 51, 100],
    "v04_crr_bbs": [15, 50, 100],
    "v04b_crr_bbsr": [30, 50, 100],
    "v05_tian": [15, 50, 100],
    "v05b_tian_bbs": [15, 50, 100],
    "v06_lr": [11, 25, 51, 101],
    "v06_lr_bbs": [11, 25, 51, 101],
    "v06b_lr_richardson": [11, 25, 51, 101],
    "v07_crr_pruned": [15, 50, 100],
    "v07_lr_pruned": [11, 25, 51, 101],
    "v07_lr_richardson_pruned": [11, 25, 51, 101],
    "v07_lr_bbs_pruned": [11, 25, 51, 101],
    "v08_shared_lattice_crr": [15, 50, 100],
    "v08_shared_lattice_tian_bbs": [15, 50, 100],
    "v09_parallel_lr_1t": [11, 25, 51, 101],
    "v09_parallel_lr": [11, 25, 51, 101],
    "v09_parallel_lr_richardson": [11, 25, 51, 101],
    "v09_parallel_lr_bbs": [11, 25, 51, 101],
}

VARIANT_ORDER: tuple[str, ...] = (
    "v00_crr_orig_py",
    "v00_crr_orig_so",
    "v01_crr_pure_python",
    "v02a_crr_numpy_1d",
    "v02_crr_numpy_batch",
    "v03_crr_compiled",
    "v04_crr_bbs",
    "v04b_crr_bbsr",
    "v05_tian",
    "v05b_tian_bbs",
    "v06_lr",
    "v06_lr_bbs",
    "v06b_lr_richardson",
    "v07_crr_pruned",
    "v07_lr_pruned",
    "v07_lr_richardson_pruned",
    "v07_lr_bbs_pruned",
    "v08_shared_lattice_crr",
    "v08_shared_lattice_tian_bbs",
    "v09_parallel_lr_1t",
    "v09_parallel_lr",
    "v09_parallel_lr_richardson",
    "v09_parallel_lr_bbs",
)

# Colorblind-safe palette (Okabe-Ito + Paul Tol muted extensions) and markers.
VARIANT_STYLES: dict[str, dict[str, Any]] = {
    "v00_crr_orig_py": {"color": "#777777", "marker": "x", "ls": ":"},
    "v00_crr_orig_so": {"color": "#999999", "marker": "+", "ls": ":"},
    "v01_crr_pure_python": {"color": "#444444", "marker": "s", "ls": "-"},
    "v02a_crr_numpy_1d": {"color": "#88CCEE", "marker": "d", "ls": "--"},
    "v02_crr_numpy_batch": {"color": "#56B4E9", "marker": "o", "ls": "-"},
    "v03_crr_compiled": {"color": "#0072B2", "marker": "^", "ls": "-"},
    "v04_crr_bbs": {"color": "#009E73", "marker": "v", "ls": "-"},
    "v04b_crr_bbsr": {"color": "#117733", "marker": "D", "ls": "-"},
    "v05_tian": {"color": "#E69F00", "marker": "<", "ls": "--"},
    "v05b_tian_bbs": {"color": "#CC79A7", "marker": ">", "ls": "-"},
    "v06_lr": {"color": "#D55E00", "marker": "p", "ls": "-"},
    "v06_lr_bbs": {"color": "#AA4499", "marker": "p", "ls": ":"},
    "v06b_lr_richardson": {"color": "#882255", "marker": "*", "ls": "-"},
    "v07_crr_pruned": {"color": "#332288", "marker": "^", "ls": "--"},
    "v07_lr_pruned": {"color": "#999933", "marker": "h", "ls": "--"},
    "v07_lr_richardson_pruned": {"color": "#661100", "marker": "H", "ls": "--"},
    "v07_lr_bbs_pruned": {"color": "#BB5566", "marker": "h", "ls": ":"},
    "v08_shared_lattice_crr": {"color": "#44AA99", "marker": "s", "ls": "-."},
    "v08_shared_lattice_tian_bbs": {"color": "#004488", "marker": "D", "ls": "-."},
    "v09_parallel_lr_1t": {"color": "#DDAA33", "marker": "o", "ls": "--"},
    "v09_parallel_lr": {"color": "#CC3311", "marker": "o", "ls": "-"},
    "v09_parallel_lr_richardson": {"color": "#EE3377", "marker": "*", "ls": "-"},
    "v09_parallel_lr_bbs": {"color": "#EE7733", "marker": "X", "ls": ":"},
}

DATASET_FILES: dict[str, dict[str, str]] = {
    "base": {
        "full": "benchmark_chain.parquet",
        "quick": "stratified_100_chain.parquet",
        "title": "SPY Base Chain (q = 0.013)",
        "short": "q=0.013",
    },
    "high_div": {
        "full": "benchmark_chain_high_div.parquet",
        "quick": "stratified_100_high_div.parquet",
        "title": "SPY High-Dividend Chain (q = 0.050)",
        "short": "q=0.050",
    },
}

WATERFALL_PROGRESSION: tuple[str, ...] = (
    "v01_crr_pure_python",
    "v02_crr_numpy_batch",
    "v03_crr_compiled",
    "v04_crr_bbs",
    "v04b_crr_bbsr",
    "v05b_tian_bbs",
    "v06_lr",
    "v06b_lr_richardson",
    "v07_lr_pruned",
    "v08_shared_lattice_tian_bbs",
    "v09_parallel_lr_1t",
    "v09_parallel_lr",
    "v09_parallel_lr_richardson",
)

# Cache for analytical Peizer-Pratt degeneracy counts keyed by
# (dataset_name, n_contracts, sha256, nsteps).
_LR_DEGEN_CACHE: dict[tuple[str, int, str, int], tuple[int, int]] = {}


# ---------------------------------------------------------------------------
# Data Structures
# ---------------------------------------------------------------------------


@dataclass
class DatasetBundle:
    """Validated, contiguous array bundle for a benchmark option chain."""

    name: str
    path: Path
    n_contracts: int
    orig_row_idx: np.ndarray
    callput_i64: np.ndarray
    callput_i8: np.ndarray
    S: np.ndarray
    K: np.ndarray
    r: np.ndarray
    T: np.ndarray
    sigma: np.ndarray
    q: np.ndarray
    option_type: np.ndarray
    ref_price: np.ndarray
    intrinsic: np.ndarray
    call_mask: np.ndarray
    put_mask: np.ndarray
    median_spot: float
    sha256: str

    @property
    def arrays(self) -> dict[str, np.ndarray]:
        return {
            "callput_i64": self.callput_i64,
            "callput_i8": self.callput_i8,
            "S": self.S,
            "K": self.K,
            "r": self.r,
            "T": self.T,
            "sigma": self.sigma,
            "q": self.q,
        }


@dataclass
class TimingStats:
    """Summary of warmup and adaptive median wall-clock timing."""

    median_s: float
    min_s: float
    max_s: float
    iqr_s: float
    warmup_s: float
    reps: int
    retried: bool
    budget_exceeded: bool
    samples_s: list[float] = field(default_factory=list)
    last_result: Any = None


@dataclass
class VariantSpec:
    """Normalized adapter descriptor for a single pricing variation."""

    variant_id: str
    label: str
    stage: str
    module_name: str
    is_lr: bool
    is_crr_oscillating: bool
    is_parallel: bool
    is_ablation: bool
    default_grid: list[int]
    quick_grid: list[int]
    run: Callable[[dict[str, np.ndarray], int], tuple[np.ndarray, int | None]]
    fallback_stats_fn: Callable[[dict[str, np.ndarray], int], int | None] | None = None
    extra_stats_fn: Callable[[dict[str, np.ndarray], int], dict[str, Any] | None] | None = None


# ---------------------------------------------------------------------------
# Core Validation, Path Safety, and Canonical Formulas
# ---------------------------------------------------------------------------


def lr_richardson_n_half(nsteps: int) -> int:
    """Return canonical odd half-step count N_half = ((N - 2) // 2) | 1.

    Examples: 11 -> 5, 15 -> 7, 21 -> 9, 51 -> 25, 101 -> 49, 2001 -> 999.
    """
    if isinstance(nsteps, (bool, np.bool_)) or not isinstance(nsteps, (int, np.integer)):
        raise ValueError(f"nsteps must be an odd integer >= 3, got {nsteps!r}")
    n = int(nsteps)
    if n < 3 or (n % 2) == 0:
        raise ValueError(f"LR+Richardson requires odd nsteps >= 3, got {n}")
    return ((n - 2) // 2) | 1


def validate_variant_nsteps(variant_id: str, nsteps: int) -> None:
    """Validate parity and SPY no-arbitrage step floor for a variant."""
    if isinstance(nsteps, (bool, np.bool_)) or not isinstance(nsteps, (int, np.integer)):
        raise ValueError(f"nsteps must be an integer, got {nsteps!r}")
    n = int(nsteps)
    if variant_id == "v04b_crr_bbsr":
        if n < 24 or (n % 2) != 0:
            raise ValueError(
                f"v04b_crr_bbsr requires even nsteps >= 24 so N/2 >= 12 satisfies "
                f"CRR no-arbitrage on all SPY contracts; got {n}"
            )
        return
    if variant_id in LR_VARIANTS:
        if n < 11 or (n % 2) == 0:
            raise ValueError(
                f"{variant_id} requires odd nsteps >= 11; got {n}"
            )
        return
    if variant_id in DEFAULT_STEP_GRIDS:
        if n < 15:
            raise ValueError(
                f"{variant_id} requires nsteps >= 15 for SPY CRR/Tian no-arbitrage; got {n}"
            )
        return
    if n < 1:
        raise ValueError(f"nsteps must be >= 1, got {n}")


def resolve_safe_out_dir(out_dir: Path | str | None) -> Path:
    """Resolve output directory and forbid writing inside faster-binomial-trees/."""
    resolved = DEFAULT_RESULTS_DIR.resolve() if out_dir is None else Path(out_dir).resolve()
    repo_root = ROOT.resolve()
    if resolved == repo_root or resolved.is_relative_to(repo_root):
        raise ValueError(
            f"Refusing to write benchmark outputs inside code repo {repo_root}: got {resolved}"
        )
    return resolved


def _file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 16), b""):
            h.update(chunk)
    return h.hexdigest()


def load_dataset_bundle(parquet_path: Path, name: str) -> DatasetBundle:
    """Load and validate an option-chain Parquet file into contiguous arrays."""
    path = Path(parquet_path)
    if not path.exists():
        raise FileNotFoundError(f"Benchmark dataset not found: {path}")

    df = pd.read_parquet(path)
    required = ("S", "K", "T", "sigma", "r", "q", "option_type", "ref_price")
    missing = [col for col in required if col not in df.columns]
    if missing:
        raise ValueError(
            f"Dataset {path} is missing required columns {missing}; "
            f"run Step 2 compute_reference_prices.py first."
        )
    if len(df) == 0:
        raise ValueError(f"Dataset {path} is empty.")

    ref_price = np.ascontiguousarray(df["ref_price"].to_numpy(dtype=np.float64))
    if not np.all(np.isfinite(ref_price)):
        n_bad = int(np.sum(~np.isfinite(ref_price)))
        raise ValueError(f"Dataset {path} has {n_bad} non-finite ref_price entries.")

    opt_types = df["option_type"].astype(str).str.lower().to_numpy()
    if not np.all(np.isin(opt_types, ["call", "put"])):
        raise ValueError(f"Dataset {path} has unrecognized option_type values.")

    callput_i64 = np.ascontiguousarray(np.where(opt_types == "call", 1, -1), dtype=np.int64)
    callput_i8 = np.ascontiguousarray(callput_i64, dtype=np.int8)

    S = np.ascontiguousarray(df["S"].to_numpy(dtype=np.float64))
    K = np.ascontiguousarray(df["K"].to_numpy(dtype=np.float64))
    r = np.ascontiguousarray(df["r"].to_numpy(dtype=np.float64))
    T = np.ascontiguousarray(df["T"].to_numpy(dtype=np.float64))
    sigma = np.ascontiguousarray(df["sigma"].to_numpy(dtype=np.float64))
    q = np.ascontiguousarray(df["q"].to_numpy(dtype=np.float64))

    for arr_name, arr in (("S", S), ("K", K), ("r", r), ("T", T), ("sigma", sigma), ("q", q)):
        if not np.all(np.isfinite(arr)):
            raise ValueError(f"Dataset {path} contains non-finite values in column {arr_name}.")

    if "orig_row_idx" in df.columns:
        orig_row_idx = np.ascontiguousarray(df["orig_row_idx"].to_numpy(dtype=np.int64))
    else:
        orig_row_idx = np.ascontiguousarray(np.arange(len(df), dtype=np.int64))

    intrinsic = np.ascontiguousarray(
        np.maximum(0.0, callput_i64.astype(np.float64) * (S - K)), dtype=np.float64
    )
    call_mask = callput_i64 >= 0
    put_mask = callput_i64 < 0

    return DatasetBundle(
        name=name,
        path=path.resolve(),
        n_contracts=int(len(df)),
        orig_row_idx=orig_row_idx,
        callput_i64=callput_i64,
        callput_i8=callput_i8,
        S=S,
        K=K,
        r=r,
        T=T,
        sigma=sigma,
        q=q,
        option_type=opt_types,
        ref_price=ref_price,
        intrinsic=intrinsic,
        call_mask=call_mask,
        put_mask=put_mask,
        median_spot=float(np.median(S)),
        sha256=_file_sha256(path),
    )


def _unpack_price_result(res: Any) -> tuple[np.ndarray, int | None]:
    """Normalize list, ndarray, or (ndarray, fallback_count) variant outputs."""
    if isinstance(res, tuple) and len(res) == 2:
        prices = np.ascontiguousarray(res[0], dtype=np.float64)
        fb = None if res[1] is None else int(res[1])
        return prices, fb
    return np.ascontiguousarray(res, dtype=np.float64), None


# ---------------------------------------------------------------------------
# Adaptive Median Timing
# ---------------------------------------------------------------------------


def time_median_adaptive(
    fn: Callable[[], Any],
    *,
    min_repeats: int = 5,
    max_repeats: int = 50,
    min_total_s: float = 0.05,
    slow_threshold_s: float = 2.0,
    max_point_seconds: float = 15.0,
) -> TimingStats:
    """Run one full-batch warmup call, enforce budget cutoff, and collect median time."""
    if min_repeats < 1:
        raise ValueError(f"min_repeats must be >= 1, got {min_repeats}")

    gc.collect()
    t0 = time.perf_counter()
    last_res = fn()
    warmup_s = time.perf_counter() - t0

    if warmup_s > max_point_seconds:
        return TimingStats(
            median_s=float(warmup_s),
            min_s=float(warmup_s),
            max_s=float(warmup_s),
            iqr_s=0.0,
            warmup_s=float(warmup_s),
            reps=0,
            retried=False,
            budget_exceeded=True,
            samples_s=[],
            last_result=last_res,
        )

    if warmup_s >= slow_threshold_s:
        reps = min(min_repeats, 3) if min_repeats >= 3 else min_repeats
    else:
        target = math.ceil(min_total_s / max(warmup_s, 1e-6))
        reps = min(max_repeats, max(min_repeats, target))

    def _run_samples(n_reps: int) -> tuple[list[float], Any]:
        samples: list[float] = []
        res_local = last_res
        gc.collect()
        was_gc = gc.isenabled()
        gc.disable()
        try:
            for _ in range(n_reps):
                s0 = time.perf_counter()
                res_local = fn()
                samples.append(time.perf_counter() - s0)
        finally:
            if was_gc:
                gc.enable()
        return samples, res_local

    def _summarize(samples: list[float]) -> tuple[float, float, float, float]:
        med = float(statistics.median(samples))
        lo = float(min(samples))
        hi = float(max(samples))
        q25, q75 = np.percentile(samples, [25.0, 75.0])
        return med, lo, hi, float(q75 - q25)

    samples, last_res = _run_samples(reps)
    med, lo, hi, iqr = _summarize(samples)

    retried = False
    if med >= 5e-3 and med > 0.0 and (iqr / med) > 0.10:
        if med * reps <= max_point_seconds:
            retried = True
            samples_2, last_res_2 = _run_samples(reps)
            med_2, lo_2, hi_2, iqr_2 = _summarize(samples_2)
            if (iqr_2 / max(med_2, 1e-12)) <= (iqr / max(med, 1e-12)):
                samples, last_res = samples_2, last_res_2
                med, lo, hi, iqr = med_2, lo_2, hi_2, iqr_2

    return TimingStats(
        median_s=med,
        min_s=lo,
        max_s=hi,
        iqr_s=iqr,
        warmup_s=float(warmup_s),
        reps=len(samples),
        retried=retried,
        budget_exceeded=False,
        samples_s=samples,
        last_result=last_res,
    )


# ---------------------------------------------------------------------------
# Accuracy Metrics, Arbitrage Guards, and Analytical LR Diagnostics
# ---------------------------------------------------------------------------


def _fallback_compute_error_metrics(
    pred: np.ndarray,
    ref: np.ndarray,
    callput: np.ndarray | None = None,
    mape_price_floor: float = MAPE_PRICE_FLOOR,
) -> dict[str, Any]:
    """Built-in mirror of Step 2 scripts/accuracy_metrics.compute_error_metrics."""

    def _core(p_arr: np.ndarray, r_arr: np.ndarray) -> dict[str, Any]:
        n_total = int(len(r_arr))
        if n_total == 0:
            return {
                "n_total": 0,
                "n_nan_or_inf": 0,
                "rms_error": None,
                "max_abs_error": None,
                "mae": None,
                "p99_abs_error": None,
                "mean_signed_error": None,
                "filtered_mape": None,
                "mape_count": 0,
            }
        finite = np.isfinite(p_arr) & np.isfinite(r_arr)
        n_bad = int(n_total - int(np.sum(finite)))
        if n_bad == n_total:
            return {
                "n_total": n_total,
                "n_nan_or_inf": n_bad,
                "rms_error": float("nan"),
                "max_abs_error": float("nan"),
                "mae": float("nan"),
                "p99_abs_error": float("nan"),
                "mean_signed_error": float("nan"),
                "filtered_mape": None,
                "mape_count": 0,
            }
        p = p_arr[finite]
        r = r_arr[finite]
        err = p - r
        abs_err = np.abs(err)
        mape_mask = r >= mape_price_floor
        mape_count = int(np.sum(mape_mask))
        filtered_mape = (
            float(np.mean(abs_err[mape_mask] / r[mape_mask])) if mape_count > 0 else None
        )
        return {
            "n_total": n_total,
            "n_nan_or_inf": n_bad,
            "rms_error": float(np.sqrt(np.mean(err * err))),
            "max_abs_error": float(np.max(abs_err)),
            "mae": float(np.mean(abs_err)),
            "p99_abs_error": float(np.percentile(abs_err, 99.0)),
            "mean_signed_error": float(np.mean(err)),
            "filtered_mape": filtered_mape,
            "mape_count": mape_count,
        }

    p_vec = np.asarray(pred, dtype=np.float64)
    r_vec = np.asarray(ref, dtype=np.float64)
    out = _core(p_vec, r_vec)
    if callput is not None:
        cp = np.asarray(callput)
        out["calls"] = _core(p_vec[cp >= 0], r_vec[cp >= 0])
        out["puts"] = _core(p_vec[cp < 0], r_vec[cp < 0])
    return out


def _compute_lr_degeneracy_counts(bundle: DatasetBundle, nsteps: int) -> tuple[int, int]:
    """Compute (naive_count, stabilized_count) of Peizer-Pratt degeneracy analytically."""
    cache_key = (bundle.name, bundle.n_contracts, bundle.sha256, int(nsteps))
    if cache_key in _LR_DEGEN_CACHE:
        return _LR_DEGEN_CACHE[cache_key]

    n = float(nsteps)
    v = bundle.sigma * np.sqrt(bundle.T)
    d1 = (np.log(bundle.S / bundle.K) + (bundle.r - bundle.q + 0.5 * bundle.sigma**2) * bundle.T) / v
    d2 = d1 - v
    denom = n + (1.0 / 3.0) + 0.1 / (n + 1.0)
    scale = n + (1.0 / 6.0)

    def _pp2_pair(z: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        c = z / denom
        x = c * c * scale
        exp_neg_x = np.exp(-x)
        # Naive formula suffers catastrophic cancellation in 1 - exp(-x) -> 1.0 for x > 36.7
        naive_h = 0.5 + 0.5 * np.where(z >= 0.0, 1.0, -1.0) * np.sqrt(
            np.maximum(0.0, 1.0 - exp_neg_x)
        )
        # Stabilized pair via -expm1(-x)
        s = np.sqrt(np.maximum(0.0, -np.expm1(-x)))
        t_large = 0.5 * (1.0 + s)
        t_small = 0.5 * exp_neg_x / (1.0 + s)
        h = np.where(z >= 0.0, t_large, t_small)
        hb = np.where(z >= 0.0, t_small, t_large)
        return naive_h, h, hb

    p_naive, p, pb = _pp2_pair(d2)
    p1_naive, p1, p1b = _pp2_pair(d1)

    naive_bad = (p_naive <= 0.0) | (p_naive >= 1.0) | (p1_naive <= 0.0) | (p1_naive >= 1.0)
    min_p = np.minimum(np.minimum(p, pb), np.minimum(p1, p1b))
    R = np.exp((bundle.r - bundle.q) * bundle.T / n)
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        u = R * p1 / p
        d = R * p1b / pb
    stab_bad = (
        (min_p <= 1e-12)
        | (~np.isfinite(u))
        | (~np.isfinite(d))
        | (d <= 0.0)
        | (d >= 1.0)
        | (u <= 1.0)
    )

    counts = (int(np.sum(naive_bad)), int(np.sum(stab_bad)))
    _LR_DEGEN_CACHE[cache_key] = counts
    return counts


def evaluate_batch_accuracy(
    prices: np.ndarray,
    bundle: DatasetBundle,
    *,
    nsteps: int,
    is_lr: bool,
    runtime_fallback_count: int | None = None,
) -> dict[str, Any]:
    """Validate arbitrage bounds and compute canonical Step 2 + Step 9 error metrics."""
    pred = np.ascontiguousarray(prices, dtype=np.float64)
    if pred.shape != bundle.ref_price.shape or pred.ndim != 1:
        raise ValueError(
            f"Prediction shape {pred.shape} does not match dataset shape {bundle.ref_price.shape}"
        )

    if not np.all(np.isfinite(pred)):
        n_bad = int(np.sum(~np.isfinite(pred)))
        raise ValueError(f"Found {n_bad} non-finite (NaN/Inf) option prices at N={nsteps}")

    min_price = float(np.min(pred))
    if min_price < -1e-12:
        raise ValueError(f"Negative option price violation: min={min_price:.6e} < -1e-12")

    intr_deficit = bundle.intrinsic - pred
    max_intr_deficit = float(np.max(intr_deficit))
    if max_intr_deficit > 1e-9:
        worst_i = int(np.argmax(intr_deficit))
        raise ValueError(
            f"Lower no-arbitrage bound violated at row {worst_i}: "
            f"price={pred[worst_i]:.6f} < intrinsic={bundle.intrinsic[worst_i]:.6f}"
        )

    if np.any(bundle.call_mask):
        call_excess = pred[bundle.call_mask] - bundle.S[bundle.call_mask]
        max_call_excess = float(np.max(call_excess))
        if max_call_excess > 1e-9:
            raise ValueError(
                f"Call upper no-arbitrage bound violated: max(price - S) = {max_call_excess:.6e}"
            )

    if np.any(bundle.put_mask):
        put_excess = pred[bundle.put_mask] - bundle.K[bundle.put_mask]
        max_put_excess = float(np.max(put_excess))
        if max_put_excess > 1e-9:
            raise ValueError(
                f"Put upper no-arbitrage bound violated: max(price - K) = {max_put_excess:.6e}"
            )

    if _step2_metrics is not None:
        metrics = _step2_metrics.compute_error_metrics(
            pred,
            bundle.ref_price,
            callput=bundle.callput_i64,
            mape_price_floor=MAPE_PRICE_FLOOR,
        )
    else:
        metrics = _fallback_compute_error_metrics(
            pred,
            bundle.ref_price,
            callput=bundle.callput_i64,
            mape_price_floor=MAPE_PRICE_FLOOR,
        )

    abs_err = np.abs(pred - bundle.ref_price)
    rms_err = float(metrics["rms_error"])
    rms_bps = float(1e4 * rms_err / bundle.median_spot)
    mape_all_pct = float(100.0 * np.mean(abs_err / np.maximum(bundle.ref_price, 1e-8)))
    ref_sum = float(np.sum(bundle.ref_price))
    wape_pct = float(100.0 * float(np.sum(abs_err)) / max(ref_sum, 1e-12))

    # Top-5 worst contracts sorted deterministically by (-abs_err, orig_row_idx).
    order = sorted(
        range(bundle.n_contracts),
        key=lambda i: (-float(abs_err[i]), int(bundle.orig_row_idx[i])),
    )[:5]
    top5_rows = [
        {
            "orig_row_idx": int(bundle.orig_row_idx[i]),
            "S": float(bundle.S[i]),
            "K": float(bundle.K[i]),
            "T": float(bundle.T[i]),
            "sigma": float(bundle.sigma[i]),
            "option_type": str(bundle.option_type[i]),
            "ref_price": float(bundle.ref_price[i]),
            "pred_price": float(pred[i]),
            "abs_error": float(abs_err[i]),
        }
        for i in order
    ]

    if is_lr:
        naive_cnt, stab_cnt = _compute_lr_degeneracy_counts(bundle, nsteps)
    else:
        naive_cnt, stab_cnt = None, None

    metrics["rms_bps_of_spot"] = rms_bps
    metrics["mape_all_pct"] = mape_all_pct
    metrics["wape_pct"] = wape_pct
    metrics["top5_worst_rows"] = top5_rows
    metrics["lr_fallback_count_runtime"] = (
        None if runtime_fallback_count is None else int(runtime_fallback_count)
    )
    metrics["lr_degenerate_naive_count"] = naive_cnt
    metrics["lr_degenerate_stabilized_count"] = stab_cnt
    return metrics


# ---------------------------------------------------------------------------
# Post-Sweep Reconciliation, Pareto Frontier, Tolerance & Convergence Analysis
# ---------------------------------------------------------------------------


def reconcile_v01_scaled_errors(
    results: dict[str, Any],
    subset_bundles: dict[str, DatasetBundle],
) -> None:
    """Attach exact full-chain errors from v03 to v01 scaled points after parity check."""
    datasets = results.get("datasets", {})
    for ds_name, ds_obj in datasets.items():
        measurements = ds_obj.get("measurements", [])
        v03_by_n: dict[int, dict[str, Any]] = {}
        for pt in measurements:
            if (
                pt.get("variant_id") == "v03_crr_compiled"
                and pt.get("status") == "ok"
                and pt.get("timing_scope") == "full_chain"
                and "_prices" in pt
                and pt["_prices"] is not None
            ):
                v03_by_n[int(pt["nsteps"])] = pt

        subset_bundle = subset_bundles.get(ds_name)
        for pt in measurements:
            if (
                pt.get("variant_id") != "v01_crr_pure_python"
                or pt.get("status") != "ok"
                or pt.get("timing_scope") != "stratified_100_scaled"
            ):
                continue

            n = int(pt["nsteps"])
            v03_pt = v03_by_n.get(n)
            v01_prices = pt.get("_prices")
            if v03_pt is None or subset_bundle is None or v01_prices is None:
                pt["error_scope"] = "stratified_100"
                continue

            v03_prices = np.asarray(v03_pt["_prices"], dtype=np.float64)
            v01_arr = np.asarray(v01_prices, dtype=np.float64)
            idx = subset_bundle.orig_row_idx
            if int(np.max(idx)) >= len(v03_prices) or len(idx) != len(v01_arr):
                raise ValueError(
                    f"orig_row_idx mismatch during v01/v03 reconciliation for {ds_name} N={n}"
                )

            max_diff = float(np.max(np.abs(v01_arr - v03_prices[idx])))
            if not math.isfinite(max_diff) or max_diff >= 1e-11:
                raise ValueError(
                    f"v01 vs v03 parity violation on {ds_name} N={n}: max_diff={max_diff:.3e}"
                )

            if "subset_metrics" not in pt and "metrics" in pt:
                pt["subset_metrics"] = copy.deepcopy(pt["metrics"])

            v03_metrics = copy.deepcopy(v03_pt.get("metrics", {}))
            pt["metrics"] = v03_metrics
            for key in (
                "rms_error",
                "max_abs_error",
                "mae",
                "p99_abs_error",
                "mean_signed_error",
                "filtered_mape",
                "mape_count",
                "n_total",
                "n_nan_or_inf",
                "rms_bps_of_spot",
                "mape_all_pct",
                "wape_pct",
            ):
                if key in v03_pt:
                    pt[key] = v03_pt[key]
                elif key in v03_metrics:
                    pt[key] = v03_metrics[key]

            pt["error_scope"] = "full_chain_verified_via_v03"
            pt["v01_v03_parity_max_diff"] = max_diff


def compute_pareto_frontier(
    points: Sequence[dict[str, Any]],
    x_key: str,
    y_key: str,
) -> list[dict[str, Any]]:
    """Deterministic O(K log K) lower-left Pareto dominance filter."""
    valid: list[dict[str, Any]] = []
    for p in points:
        if p.get("status") == "failed" or p.get("budget_exceeded"):
            continue
        if p.get("n_nan_or_inf", 0) != 0:
            continue
        x = p.get(x_key)
        y = p.get(y_key)
        if x is None or y is None:
            continue
        fx = float(x)
        fy = float(y)
        if not (math.isfinite(fx) and math.isfinite(fy)):
            continue
        if fx <= 0.0 or fy < 0.0:
            continue
        valid.append(p)

    valid.sort(
        key=lambda p: (
            float(p[x_key]),
            float(p[y_key]),
            str(p.get("variant_id", "")),
            int(p.get("nsteps", 0)),
        )
    )

    frontier: list[dict[str, Any]] = []
    best_y = math.inf
    for p in valid:
        fy = float(p[y_key])
        if fy < best_y:
            frontier.append(p)
            best_y = fy
    return frontier


def extract_time_to_tolerances(
    points: Sequence[dict[str, Any]],
    tolerances: Sequence[float],
    error_key: str = "rms_error",
) -> list[dict[str, Any]]:
    """Extract monotone tail-max minimum wall-clock time to each error tolerance."""
    by_variant: dict[str, list[dict[str, Any]]] = {}
    for p in points:
        if p.get("status") == "failed" or p.get("budget_exceeded"):
            continue
        if p.get("n_nan_or_inf", 0) != 0:
            continue
        t = p.get("median_s")
        e = p.get(error_key)
        if t is None or e is None:
            continue
        ft = float(t)
        fe = float(e)
        if not (math.isfinite(ft) and math.isfinite(fe) and ft > 0.0 and fe >= 0.0):
            continue
        vid = str(p["variant_id"])
        by_variant.setdefault(vid, []).append(p)

    rows: list[dict[str, Any]] = []
    for vid, v_pts in by_variant.items():
        v_pts_sorted = sorted(v_pts, key=lambda p: int(p["nsteps"]))
        errs = np.array([float(p[error_key]) for p in v_pts_sorted], dtype=np.float64)
        tail_max = np.maximum.accumulate(errs[::-1])[::-1]

        for tau_raw in tolerances:
            tau = float(tau_raw)
            j_star: int | None = None
            for j in range(len(v_pts_sorted)):
                if float(tail_max[j]) <= tau:
                    j_star = j
                    break

            if j_star is None:
                rows.append(
                    {
                        "variant_id": vid,
                        "tolerance": tau,
                        "error_key": error_key,
                        "nsteps": None,
                        "median_s": None,
                        "latency_us": None,
                        "throughput": None,
                        "achieved_error": None,
                        "tail_max_error": None,
                        "interp_s": None,
                        "status": "not_reached_in_grid",
                        "timing_scope": None,
                    }
                )
                continue

            pt = v_pts_sorted[j_star]
            t_star = float(pt["median_s"])
            n_contracts = max(1, int(pt.get("n_contracts", 1)))
            timing_scope = str(pt.get("timing_scope", "full_chain"))

            if j_star == 0:
                status = "achieved_at_min_n"
            elif "scaled" in timing_scope:
                status = "achieved_scaled_from_100"
            else:
                status = "achieved_exact"

            interp_s: float | None = None
            if j_star > 0:
                e_prev = float(tail_max[j_star - 1])
                e_curr = float(tail_max[j_star])
                t_prev = float(v_pts_sorted[j_star - 1]["median_s"])
                t_curr = t_star
                if (
                    e_prev > tau >= e_curr > 0.0
                    and e_prev > e_curr
                    and t_prev > 0.0
                    and t_curr > 0.0
                ):
                    frac = (math.log(tau) - math.log(e_prev)) / (
                        math.log(e_curr) - math.log(e_prev)
                    )
                    log_t = math.log(t_prev) + frac * (math.log(t_curr) - math.log(t_prev))
                    interp_s = float(math.exp(log_t))

            rows.append(
                {
                    "variant_id": vid,
                    "tolerance": tau,
                    "error_key": error_key,
                    "nsteps": int(pt["nsteps"]),
                    "median_s": t_star,
                    "latency_us": float(1e6 * t_star / n_contracts),
                    "throughput": float(n_contracts / t_star),
                    "achieved_error": float(pt[error_key]),
                    "tail_max_error": float(tail_max[j_star]),
                    "interp_s": interp_s,
                    "status": status,
                    "timing_scope": timing_scope,
                }
            )

    return rows


def fit_convergence_orders(
    points: Sequence[dict[str, Any]],
    error_key: str = "rms_error",
    epsilon_floor: float = CONVERGENCE_EPSILON_FLOOR,
) -> dict[str, dict[str, Any]]:
    """Estimate empirical log-log convergence rate alpha and timing polynomial."""
    by_variant: dict[str, list[dict[str, Any]]] = {}
    for p in points:
        if p.get("status") == "failed" or p.get("budget_exceeded"):
            continue
        if p.get("n_nan_or_inf", 0) != 0:
            continue
        n = p.get("nsteps")
        e = p.get(error_key)
        if n is None or e is None:
            continue
        if int(n) <= 0 or not math.isfinite(float(e)):
            continue
        by_variant.setdefault(str(p["variant_id"]), []).append(p)

    fits: dict[str, dict[str, Any]] = {}
    for vid, v_pts in by_variant.items():
        ordered = sorted(v_pts, key=lambda p: int(p["nsteps"]))
        ns = np.array([float(p["nsteps"]) for p in ordered], dtype=np.float64)
        errs = np.array([float(p[error_key]) for p in ordered], dtype=np.float64)
        used_env = vid in CRR_OSCILLATING_VARIANTS
        errs_fit = np.maximum.accumulate(errs[::-1])[::-1] if used_env else errs

        mask = np.isfinite(errs_fit) & (errs_fit > float(epsilon_floor))
        n_used = int(np.sum(mask))

        # Fit quadratic timing law t(N) = a*N^2 + b*N + c for optional extrapolation.
        t_pairs = [
            (float(p["nsteps"]), float(p["median_s"]))
            for p in ordered
            if p.get("median_s") is not None
            and math.isfinite(float(p["median_s"]))
            and float(p["median_s"]) > 0.0
        ]
        timing_coeffs: list[float] | None = None
        if len(t_pairs) >= 3:
            tn = np.array([x[0] for x in t_pairs], dtype=np.float64)
            tt = np.array([x[1] for x in t_pairs], dtype=np.float64)
            coeffs = np.polyfit(tn, tt, 2)
            a, b, c = float(coeffs[0]), float(coeffs[1]), float(coeffs[2])
            if a <= 0.0:
                # Fall back to non-negative linear / quadratic power law if noisy.
                lin = np.polyfit(tn, tt, 1)
                a, b, c = 0.0, max(float(lin[0]), 0.0), max(float(lin[1]), 0.0)
            timing_coeffs = [a, b, c]
        elif len(t_pairs) == 2:
            tn = np.array([x[0] for x in t_pairs], dtype=np.float64)
            tt = np.array([x[1] for x in t_pairs], dtype=np.float64)
            lin = np.polyfit(tn, tt, 1)
            timing_coeffs = [0.0, max(float(lin[0]), 0.0), max(float(lin[1]), 0.0)]

        if n_used < 2:
            fits[vid] = {
                "alpha": float("nan"),
                "C": float("nan"),
                "r2": float("nan"),
                "n_points": n_used,
                "used_envelope": used_env,
                "epsilon_floor": float(epsilon_floor),
                "timing_coeffs": timing_coeffs,
            }
            continue

        x = np.log(ns[mask])
        y = np.log(errs_fit[mask])
        slope, intercept = np.polyfit(x, y, 1)
        y_hat = slope * x + intercept
        ss_res = float(np.sum((y - y_hat) ** 2))
        ss_tot = float(np.sum((y - np.mean(y)) ** 2))
        r2 = 1.0 - (ss_res / ss_tot) if ss_tot > 0.0 else 1.0

        fits[vid] = {
            "alpha": float(-slope),
            "C": float(math.exp(float(intercept))),
            "r2": float(r2),
            "n_points": n_used,
            "used_envelope": used_env,
            "epsilon_floor": float(epsilon_floor),
            "timing_coeffs": timing_coeffs,
        }
    return fits


def extrapolate_time_to_tolerance(
    fit: dict[str, Any] | None,
    tau: float,
) -> tuple[float | None, float | None]:
    """Project (N_proj, t_proj_s) from a variant's own convergence and timing fits."""
    if not fit:
        return None, None
    alpha = fit.get("alpha")
    C = fit.get("C")
    coeffs = fit.get("timing_coeffs")
    if (
        alpha is None
        or C is None
        or coeffs is None
        or not (math.isfinite(float(alpha)) and math.isfinite(float(C)))
        or float(alpha) <= 0.1
        or float(C) <= 0.0
        or tau <= 0.0
    ):
        return None, None

    ratio = float(C) / float(tau)
    if ratio <= 1.0:
        return None, None
    n_proj = ratio ** (1.0 / float(alpha))
    if not math.isfinite(n_proj) or n_proj > 1e9:
        return None, None
    a, b, c = float(coeffs[0]), float(coeffs[1]), float(coeffs[2])
    t_proj = a * n_proj * n_proj + b * n_proj + c
    if not math.isfinite(t_proj) or t_proj <= 0.0:
        return None, None
    return float(n_proj), float(t_proj)


# ---------------------------------------------------------------------------
# Variant Discovery and Adapter Registry
# ---------------------------------------------------------------------------


def _thread_kwarg(fn: Callable[..., Any], n_threads: int) -> dict[str, int]:
    """Inspect callable signature for num_threads vs n_threads."""
    try:
        params = inspect.signature(fn).parameters
    except (TypeError, ValueError):
        return {"num_threads": int(n_threads)}
    if "num_threads" in params:
        return {"num_threads": int(n_threads)}
    if "n_threads" in params:
        return {"n_threads": int(n_threads)}
    return {}


def _import_compiled_module(mod_name: str, *, quiet: bool = False) -> Any | None:
    """Import a compiled Cython module and verify it resolves to a .so binary."""
    try:
        mod = importlib.import_module(mod_name)
    except Exception as exc:
        if not quiet:
            print(f"[SKIP] {mod_name}: {exc}")
        return None
    mod_file = str(getattr(mod, "__file__", "") or "")
    if not mod_file.endswith(".so"):
        if not quiet:
            print(f"[SKIP] {mod_name}: expected compiled .so, found {mod_file!r}")
        return None
    return mod


def _load_crr_orig_py_module() -> Any | None:
    py_path = ROOT / "crr_binomial.py"
    if not py_path.exists():
        return None
    spec = importlib.util.spec_from_file_location("_crr_binomial_orig_py", str(py_path))
    if spec is None or spec.loader is None:
        return None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _make_scalar_crr_orig_runner(fn: Callable[..., float]) -> Callable[[dict[str, np.ndarray], int], tuple[np.ndarray, int | None]]:
    def _run(arrays: dict[str, np.ndarray], nsteps: int) -> tuple[np.ndarray, int | None]:
        cp = arrays["callput_i64"]
        S = arrays["S"]
        K = arrays["K"]
        r = arrays["r"]
        T = arrays["T"]
        sigma = arrays["sigma"]
        q = arrays["q"]
        m = len(S)
        out = np.empty(m, dtype=np.float64)
        for i in range(m):
            out[i] = fn(
                int(cp[i]),
                float(S[i]),
                float(K[i]),
                float(r[i]),
                float(T[i]),
                float(sigma[i]),
                divrate=float(q[i]),
                nsteps=int(nsteps),
                exercise="american",
            )
        return out, None

    return _run


def discover_variants(
    *,
    threads: int | None = None,
    include_orig: bool = False,
    include_1d_numpy: bool = False,
    include_lr_bbs_ablation: bool = False,
    quiet: bool = True,
) -> dict[str, VariantSpec]:
    """Dynamically discover and normalize all available pricing variants."""
    n_threads = int(threads) if threads is not None else min(22, os.cpu_count() or 1)
    variants: dict[str, VariantSpec] = {}

    def _register(spec: VariantSpec) -> None:
        variants[spec.variant_id] = spec

    # v00: optional original homework baselines
    if include_orig:
        mod_orig_py = _load_crr_orig_py_module()
        if mod_orig_py is not None and hasattr(mod_orig_py, "crr_binomial"):
            _register(
                VariantSpec(
                    variant_id="v00_crr_orig_py",
                    label="v00 Orig CRR (.py)",
                    stage="Baseline",
                    module_name="crr_binomial.py",
                    is_lr=False,
                    is_crr_oscillating=True,
                    is_parallel=False,
                    is_ablation=True,
                    default_grid=list(DEFAULT_STEP_GRIDS["v00_crr_orig_py"]),
                    quick_grid=list(QUICK_STEP_GRIDS["v00_crr_orig_py"]),
                    run=_make_scalar_crr_orig_runner(mod_orig_py.crr_binomial),
                )
            )
        mod_orig_so = _import_compiled_module("crr_binomial", quiet=quiet)
        if mod_orig_so is not None and hasattr(mod_orig_so, "crr_binomial"):
            _register(
                VariantSpec(
                    variant_id="v00_crr_orig_so",
                    label="v00 Orig CRR (.so)",
                    stage="Baseline",
                    module_name="crr_binomial",
                    is_lr=False,
                    is_crr_oscillating=True,
                    is_parallel=False,
                    is_ablation=True,
                    default_grid=list(DEFAULT_STEP_GRIDS["v00_crr_orig_so"]),
                    quick_grid=list(QUICK_STEP_GRIDS["v00_crr_orig_so"]),
                    run=_make_scalar_crr_orig_runner(mod_orig_so.crr_binomial),
                )
            )

    # v01: Step 1 pure Python CRR
    try:
        mod_v01 = importlib.import_module("v01_crr_pure_python")

        def _run_v01(arrays: dict[str, np.ndarray], nsteps: int) -> tuple[np.ndarray, int | None]:
            validate_variant_nsteps("v01_crr_pure_python", nsteps)
            res = mod_v01.price_batch_pure_python(
                arrays["callput_i64"],
                arrays["S"],
                arrays["K"],
                arrays["r"],
                arrays["T"],
                arrays["sigma"],
                arrays["q"],
                nsteps=int(nsteps),
                exercise="american",
            )
            return _unpack_price_result(res)

        _register(
            VariantSpec(
                variant_id="v01_crr_pure_python",
                label="v01 Pure-Python CRR",
                stage="Step 1",
                module_name="v01_crr_pure_python",
                is_lr=False,
                is_crr_oscillating=True,
                is_parallel=False,
                is_ablation=False,
                default_grid=list(DEFAULT_STEP_GRIDS["v01_crr_pure_python"]),
                quick_grid=list(QUICK_STEP_GRIDS["v01_crr_pure_python"]),
                run=_run_v01,
            )
        )
    except Exception as exc:
        if not quiet:
            print(f"[SKIP] v01_crr_pure_python: {exc}")

    # v02: Step 3 NumPy vectorized CRR
    try:
        mod_v02 = importlib.import_module("v02_crr_numpy_batch")

        if include_1d_numpy and hasattr(mod_v02, "price_batch_numpy_1d"):
            def _run_v02a(arrays: dict[str, np.ndarray], nsteps: int) -> tuple[np.ndarray, int | None]:
                validate_variant_nsteps("v02a_crr_numpy_1d", nsteps)
                res = mod_v02.price_batch_numpy_1d(
                    arrays["callput_i64"],
                    arrays["S"],
                    arrays["K"],
                    arrays["r"],
                    arrays["T"],
                    arrays["sigma"],
                    arrays["q"],
                    nsteps=int(nsteps),
                    exercise="american",
                )
                return _unpack_price_result(res)

            _register(
                VariantSpec(
                    variant_id="v02a_crr_numpy_1d",
                    label="v02a NumPy 1D CRR",
                    stage="Step 3",
                    module_name="v02_crr_numpy_batch",
                    is_lr=False,
                    is_crr_oscillating=True,
                    is_parallel=False,
                    is_ablation=True,
                    default_grid=list(DEFAULT_STEP_GRIDS["v02a_crr_numpy_1d"]),
                    quick_grid=list(QUICK_STEP_GRIDS["v02a_crr_numpy_1d"]),
                    run=_run_v02a,
                )
            )

        def _run_v02(arrays: dict[str, np.ndarray], nsteps: int) -> tuple[np.ndarray, int | None]:
            validate_variant_nsteps("v02_crr_numpy_batch", nsteps)
            res = mod_v02.price_batch_numpy(
                arrays["callput_i64"],
                arrays["S"],
                arrays["K"],
                arrays["r"],
                arrays["T"],
                arrays["sigma"],
                arrays["q"],
                nsteps=int(nsteps),
                exercise="american",
            )
            return _unpack_price_result(res)

        _register(
            VariantSpec(
                variant_id="v02_crr_numpy_batch",
                label="v02 NumPy 2D Batch CRR",
                stage="Step 3",
                module_name="v02_crr_numpy_batch",
                is_lr=False,
                is_crr_oscillating=True,
                is_parallel=False,
                is_ablation=False,
                default_grid=list(DEFAULT_STEP_GRIDS["v02_crr_numpy_batch"]),
                quick_grid=list(QUICK_STEP_GRIDS["v02_crr_numpy_batch"]),
                run=_run_v02,
            )
        )
    except Exception as exc:
        if not quiet:
            print(f"[SKIP] v02_crr_numpy_batch: {exc}")

    # v03: Step 4 compiled Cython CRR
    mod_v03 = _import_compiled_module("v03_crr_compiled", quiet=quiet)
    if mod_v03 is not None and hasattr(mod_v03, "price_batch_compiled"):
        def _run_v03(arrays: dict[str, np.ndarray], nsteps: int) -> tuple[np.ndarray, int | None]:
            validate_variant_nsteps("v03_crr_compiled", nsteps)
            res = mod_v03.price_batch_compiled(
                arrays["callput_i64"],
                arrays["S"],
                arrays["K"],
                arrays["r"],
                arrays["T"],
                arrays["sigma"],
                arrays["q"],
                nsteps=int(nsteps),
                exercise="american",
            )
            return _unpack_price_result(res)

        _register(
            VariantSpec(
                variant_id="v03_crr_compiled",
                label="v03 Compiled CRR",
                stage="Step 4",
                module_name="v03_crr_compiled",
                is_lr=False,
                is_crr_oscillating=True,
                is_parallel=False,
                is_ablation=False,
                default_grid=list(DEFAULT_STEP_GRIDS["v03_crr_compiled"]),
                quick_grid=list(QUICK_STEP_GRIDS["v03_crr_compiled"]),
                run=_run_v03,
            )
        )

    # v04: Step 5 CRR + BBS
    mod_v04 = _import_compiled_module("v04_crr_bbs", quiet=quiet)
    if mod_v04 is not None and hasattr(mod_v04, "price_batch_crr_bbs"):
        def _run_v04(arrays: dict[str, np.ndarray], nsteps: int) -> tuple[np.ndarray, int | None]:
            validate_variant_nsteps("v04_crr_bbs", nsteps)
            res = mod_v04.price_batch_crr_bbs(
                arrays["callput_i64"],
                arrays["S"],
                arrays["K"],
                arrays["r"],
                arrays["T"],
                arrays["sigma"],
                arrays["q"],
                nsteps=int(nsteps),
                exercise="american",
            )
            return _unpack_price_result(res)

        _register(
            VariantSpec(
                variant_id="v04_crr_bbs",
                label="v04 CRR + BBS",
                stage="Step 5",
                module_name="v04_crr_bbs",
                is_lr=False,
                is_crr_oscillating=False,
                is_parallel=False,
                is_ablation=False,
                default_grid=list(DEFAULT_STEP_GRIDS["v04_crr_bbs"]),
                quick_grid=list(QUICK_STEP_GRIDS["v04_crr_bbs"]),
                run=_run_v04,
            )
        )

    # v04b: Step 5 CRR + BBSR
    mod_v04b = _import_compiled_module("v04b_crr_bbsr", quiet=quiet)
    if mod_v04b is not None and hasattr(mod_v04b, "price_batch_crr_bbsr"):
        def _run_v04b(arrays: dict[str, np.ndarray], nsteps: int) -> tuple[np.ndarray, int | None]:
            validate_variant_nsteps("v04b_crr_bbsr", nsteps)
            res = mod_v04b.price_batch_crr_bbsr(
                arrays["callput_i64"],
                arrays["S"],
                arrays["K"],
                arrays["r"],
                arrays["T"],
                arrays["sigma"],
                arrays["q"],
                nsteps=int(nsteps),
                exercise="american",
            )
            return _unpack_price_result(res)

        _register(
            VariantSpec(
                variant_id="v04b_crr_bbsr",
                label="v04b CRR + BBSR",
                stage="Step 5",
                module_name="v04b_crr_bbsr",
                is_lr=False,
                is_crr_oscillating=False,
                is_parallel=False,
                is_ablation=False,
                default_grid=list(DEFAULT_STEP_GRIDS["v04b_crr_bbsr"]),
                quick_grid=list(QUICK_STEP_GRIDS["v04b_crr_bbsr"]),
                run=_run_v04b,
            )
        )

    # v05: Step 6 Tian 3-moment (plain + BBS)
    mod_v05 = _import_compiled_module("v05_tian", quiet=quiet)
    if mod_v05 is not None:
        if hasattr(mod_v05, "price_batch_tian"):
            def _run_v05(arrays: dict[str, np.ndarray], nsteps: int) -> tuple[np.ndarray, int | None]:
                validate_variant_nsteps("v05_tian", nsteps)
                res = mod_v05.price_batch_tian(
                    arrays["callput_i64"],
                    arrays["S"],
                    arrays["K"],
                    arrays["r"],
                    arrays["T"],
                    arrays["sigma"],
                    arrays["q"],
                    nsteps=int(nsteps),
                    exercise="american",
                    use_bbs=False,
                )
                return _unpack_price_result(res)

            _register(
                VariantSpec(
                    variant_id="v05_tian",
                    label="v05 Tian 3-Moment",
                    stage="Step 6",
                    module_name="v05_tian",
                    is_lr=False,
                    is_crr_oscillating=False,
                    is_parallel=False,
                    is_ablation=False,
                    default_grid=list(DEFAULT_STEP_GRIDS["v05_tian"]),
                    quick_grid=list(QUICK_STEP_GRIDS["v05_tian"]),
                    run=_run_v05,
                )
            )
        if hasattr(mod_v05, "price_batch_tian_bbs"):
            def _run_v05b(arrays: dict[str, np.ndarray], nsteps: int) -> tuple[np.ndarray, int | None]:
                validate_variant_nsteps("v05b_tian_bbs", nsteps)
                res = mod_v05.price_batch_tian_bbs(
                    arrays["callput_i64"],
                    arrays["S"],
                    arrays["K"],
                    arrays["r"],
                    arrays["T"],
                    arrays["sigma"],
                    arrays["q"],
                    nsteps=int(nsteps),
                    exercise="american",
                )
                return _unpack_price_result(res)

            _register(
                VariantSpec(
                    variant_id="v05b_tian_bbs",
                    label="v05b Tian + BBS",
                    stage="Step 6",
                    module_name="v05_tian",
                    is_lr=False,
                    is_crr_oscillating=False,
                    is_parallel=False,
                    is_ablation=False,
                    default_grid=list(DEFAULT_STEP_GRIDS["v05b_tian_bbs"]),
                    quick_grid=list(QUICK_STEP_GRIDS["v05b_tian_bbs"]),
                    run=_run_v05b,
                )
            )

    # v06: Step 6 Leisen-Reimer (plain, BBS ablation, Richardson)
    mod_v06 = _import_compiled_module("v06_leisen_reimer_bbs", quiet=quiet)
    if mod_v06 is not None:
        if hasattr(mod_v06, "price_batch_lr"):
            def _run_v06_lr(arrays: dict[str, np.ndarray], nsteps: int) -> tuple[np.ndarray, int | None]:
                validate_variant_nsteps("v06_lr", nsteps)
                res = mod_v06.price_batch_lr(
                    arrays["callput_i64"],
                    arrays["S"],
                    arrays["K"],
                    arrays["r"],
                    arrays["T"],
                    arrays["sigma"],
                    arrays["q"],
                    nsteps=int(nsteps),
                    exercise="american",
                    use_bbs=False,
                    force_odd=False,
                )
                return _unpack_price_result(res)

            _register(
                VariantSpec(
                    variant_id="v06_lr",
                    label="v06 Leisen-Reimer (Plain)",
                    stage="Step 6",
                    module_name="v06_leisen_reimer_bbs",
                    is_lr=True,
                    is_crr_oscillating=False,
                    is_parallel=False,
                    is_ablation=False,
                    default_grid=list(DEFAULT_STEP_GRIDS["v06_lr"]),
                    quick_grid=list(QUICK_STEP_GRIDS["v06_lr"]),
                    run=_run_v06_lr,
                )
            )

        if hasattr(mod_v06, "price_batch_lr_bbs"):
            def _run_v06_lr_bbs(arrays: dict[str, np.ndarray], nsteps: int) -> tuple[np.ndarray, int | None]:
                validate_variant_nsteps("v06_lr_bbs", nsteps)
                res = mod_v06.price_batch_lr_bbs(
                    arrays["callput_i64"],
                    arrays["S"],
                    arrays["K"],
                    arrays["r"],
                    arrays["T"],
                    arrays["sigma"],
                    arrays["q"],
                    nsteps=int(nsteps),
                    exercise="american",
                    force_odd=False,
                )
                return _unpack_price_result(res)

            _register(
                VariantSpec(
                    variant_id="v06_lr_bbs",
                    label="v06 LR + BBS (Ablation)",
                    stage="Step 6",
                    module_name="v06_leisen_reimer_bbs",
                    is_lr=True,
                    is_crr_oscillating=False,
                    is_parallel=False,
                    is_ablation=True,
                    default_grid=list(DEFAULT_STEP_GRIDS["v06_lr_bbs"]),
                    quick_grid=list(QUICK_STEP_GRIDS["v06_lr_bbs"]),
                    run=_run_v06_lr_bbs,
                )
            )

        if hasattr(mod_v06, "price_batch_lr_richardson"):
            def _run_v06b_rich(arrays: dict[str, np.ndarray], nsteps: int) -> tuple[np.ndarray, int | None]:
                validate_variant_nsteps("v06b_lr_richardson", nsteps)
                res = mod_v06.price_batch_lr_richardson(
                    arrays["callput_i64"],
                    arrays["S"],
                    arrays["K"],
                    arrays["r"],
                    arrays["T"],
                    arrays["sigma"],
                    arrays["q"],
                    nsteps=int(nsteps),
                    exercise="american",
                    force_odd=False,
                )
                return _unpack_price_result(res)

            _register(
                VariantSpec(
                    variant_id="v06b_lr_richardson",
                    label="v06b LR + Richardson",
                    stage="Step 6",
                    module_name="v06_leisen_reimer_bbs",
                    is_lr=True,
                    is_crr_oscillating=False,
                    is_parallel=False,
                    is_ablation=False,
                    default_grid=list(DEFAULT_STEP_GRIDS["v06b_lr_richardson"]),
                    quick_grid=list(QUICK_STEP_GRIDS["v06b_lr_richardson"]),
                    run=_run_v06b_rich,
                )
            )

    # v07: Step 7 boundary pruning (CRR, plain LR, LR+Richardson, LR+BBS ablation)
    # Note: v07 uses exact unpruned fallback within its own tree model and reports
    # unpruned_fallback_count via batch_pruning_stats.
    mod_v07 = _import_compiled_module("v07_boundary_pruning", quiet=quiet)
    if mod_v07 is not None:
        has_v07_stats = hasattr(mod_v07, "batch_pruning_stats")

        def _make_v07_fallback_fn(model_name: str, use_bbs_flag: bool) -> Callable[[dict[str, np.ndarray], int], int | None] | None:
            if not has_v07_stats:
                return None

            def _get_fb(arrays: dict[str, np.ndarray], nsteps: int) -> int | None:
                stats = mod_v07.batch_pruning_stats(
                    arrays["callput_i64"],
                    arrays["S"],
                    arrays["K"],
                    arrays["r"],
                    arrays["T"],
                    arrays["sigma"],
                    arrays["q"],
                    nsteps=int(nsteps),
                    model=model_name,
                    use_bbs=use_bbs_flag,
                )
                if isinstance(stats, dict) and "unpruned_fallback_count" in stats:
                    return int(stats["unpruned_fallback_count"])
                return None

            return _get_fb

        if hasattr(mod_v07, "price_batch_crr_pruned"):
            def _run_v07_crr(arrays: dict[str, np.ndarray], nsteps: int) -> tuple[np.ndarray, int | None]:
                validate_variant_nsteps("v07_crr_pruned", nsteps)
                res = mod_v07.price_batch_crr_pruned(
                    arrays["callput_i64"],
                    arrays["S"],
                    arrays["K"],
                    arrays["r"],
                    arrays["T"],
                    arrays["sigma"],
                    arrays["q"],
                    nsteps=int(nsteps),
                    exercise="american",
                    use_pruning=True,
                )
                return _unpack_price_result(res)

            _register(
                VariantSpec(
                    variant_id="v07_crr_pruned",
                    label="v07 CRR Pruned",
                    stage="Step 7",
                    module_name="v07_boundary_pruning",
                    is_lr=False,
                    is_crr_oscillating=True,
                    is_parallel=False,
                    is_ablation=False,
                    default_grid=list(DEFAULT_STEP_GRIDS["v07_crr_pruned"]),
                    quick_grid=list(QUICK_STEP_GRIDS["v07_crr_pruned"]),
                    run=_run_v07_crr,
                    fallback_stats_fn=_make_v07_fallback_fn("crr", False),
                )
            )

        if hasattr(mod_v07, "price_batch_lr_pruned"):
            def _run_v07_lr(arrays: dict[str, np.ndarray], nsteps: int) -> tuple[np.ndarray, int | None]:
                validate_variant_nsteps("v07_lr_pruned", nsteps)
                res = mod_v07.price_batch_lr_pruned(
                    arrays["callput_i64"],
                    arrays["S"],
                    arrays["K"],
                    arrays["r"],
                    arrays["T"],
                    arrays["sigma"],
                    arrays["q"],
                    nsteps=int(nsteps),
                    exercise="american",
                    use_bbs=False,
                    force_odd=False,
                    use_pruning=True,
                )
                return _unpack_price_result(res)

            _register(
                VariantSpec(
                    variant_id="v07_lr_pruned",
                    label="v07 LR Pruned (Plain)",
                    stage="Step 7",
                    module_name="v07_boundary_pruning",
                    is_lr=True,
                    is_crr_oscillating=False,
                    is_parallel=False,
                    is_ablation=False,
                    default_grid=list(DEFAULT_STEP_GRIDS["v07_lr_pruned"]),
                    quick_grid=list(QUICK_STEP_GRIDS["v07_lr_pruned"]),
                    run=_run_v07_lr,
                    fallback_stats_fn=_make_v07_fallback_fn("lr", False),
                )
            )

        if hasattr(mod_v07, "price_batch_lr_richardson_pruned"):
            def _run_v07_lr_rich(arrays: dict[str, np.ndarray], nsteps: int) -> tuple[np.ndarray, int | None]:
                validate_variant_nsteps("v07_lr_richardson_pruned", nsteps)
                res = mod_v07.price_batch_lr_richardson_pruned(
                    arrays["callput_i64"],
                    arrays["S"],
                    arrays["K"],
                    arrays["r"],
                    arrays["T"],
                    arrays["sigma"],
                    arrays["q"],
                    nsteps=int(nsteps),
                    exercise="american",
                    force_odd=False,
                    use_pruning=True,
                )
                return _unpack_price_result(res)

            _register(
                VariantSpec(
                    variant_id="v07_lr_richardson_pruned",
                    label="v07 LR+Rich Pruned",
                    stage="Step 7",
                    module_name="v07_boundary_pruning",
                    is_lr=True,
                    is_crr_oscillating=False,
                    is_parallel=False,
                    is_ablation=False,
                    default_grid=list(DEFAULT_STEP_GRIDS["v07_lr_richardson_pruned"]),
                    quick_grid=list(QUICK_STEP_GRIDS["v07_lr_richardson_pruned"]),
                    run=_run_v07_lr_rich,
                    fallback_stats_fn=_make_v07_fallback_fn("lr", False),
                )
            )

        if hasattr(mod_v07, "price_batch_lr_bbs_pruned"):
            def _run_v07_lr_bbs(arrays: dict[str, np.ndarray], nsteps: int) -> tuple[np.ndarray, int | None]:
                validate_variant_nsteps("v07_lr_bbs_pruned", nsteps)
                res = mod_v07.price_batch_lr_bbs_pruned(
                    arrays["callput_i64"],
                    arrays["S"],
                    arrays["K"],
                    arrays["r"],
                    arrays["T"],
                    arrays["sigma"],
                    arrays["q"],
                    nsteps=int(nsteps),
                    exercise="american",
                    force_odd=False,
                    use_pruning=True,
                )
                return _unpack_price_result(res)

            _register(
                VariantSpec(
                    variant_id="v07_lr_bbs_pruned",
                    label="v07 LR+BBS Pruned (Ablation)",
                    stage="Step 7",
                    module_name="v07_boundary_pruning",
                    is_lr=True,
                    is_crr_oscillating=False,
                    is_parallel=False,
                    is_ablation=True,
                    default_grid=list(DEFAULT_STEP_GRIDS["v07_lr_bbs_pruned"]),
                    quick_grid=list(QUICK_STEP_GRIDS["v07_lr_bbs_pruned"]),
                    run=_run_v07_lr_bbs,
                    fallback_stats_fn=_make_v07_fallback_fn("lr", True),
                )
            )

    # v08: Step 8 shared-lattice batching (CRR and Tian+BBS)
    mod_v08 = _import_compiled_module("v08_batch_shared_lattice", quiet=quiet)
    if mod_v08 is not None and hasattr(mod_v08, "price_batch_shared_lattice"):
        v08_fn = mod_v08.price_batch_shared_lattice
        v08_tkw = _thread_kwarg(v08_fn, n_threads)

        def _run_v08_crr(arrays: dict[str, np.ndarray], nsteps: int) -> tuple[np.ndarray, int | None]:
            validate_variant_nsteps("v08_shared_lattice_crr", nsteps)
            res = v08_fn(
                arrays["callput_i8"],
                arrays["S"],
                arrays["K"],
                arrays["r"],
                arrays["T"],
                arrays["sigma"],
                arrays["q"],
                nsteps=int(nsteps),
                exercise="american",
                tree="crr",
                use_bbs=False,
                parallel=True,
                **v08_tkw,
            )
            return _unpack_price_result(res)

        _register(
            VariantSpec(
                variant_id="v08_shared_lattice_crr",
                label=f"v08 Shared-Lattice CRR ({n_threads}T)",
                stage="Step 8",
                module_name="v08_batch_shared_lattice",
                is_lr=False,
                is_crr_oscillating=True,
                is_parallel=True,
                is_ablation=False,
                default_grid=list(DEFAULT_STEP_GRIDS["v08_shared_lattice_crr"]),
                quick_grid=list(QUICK_STEP_GRIDS["v08_shared_lattice_crr"]),
                run=_run_v08_crr,
            )
        )

        def _run_v08_tian_bbs(arrays: dict[str, np.ndarray], nsteps: int) -> tuple[np.ndarray, int | None]:
            validate_variant_nsteps("v08_shared_lattice_tian_bbs", nsteps)
            res = v08_fn(
                arrays["callput_i8"],
                arrays["S"],
                arrays["K"],
                arrays["r"],
                arrays["T"],
                arrays["sigma"],
                arrays["q"],
                nsteps=int(nsteps),
                exercise="american",
                tree="tian",
                use_bbs=True,
                parallel=True,
                **v08_tkw,
            )
            return _unpack_price_result(res)

        _register(
            VariantSpec(
                variant_id="v08_shared_lattice_tian_bbs",
                label=f"v08 Shared-Lattice Tian+BBS ({n_threads}T)",
                stage="Step 8",
                module_name="v08_batch_shared_lattice",
                is_lr=False,
                is_crr_oscillating=False,
                is_parallel=True,
                is_ablation=False,
                default_grid=list(DEFAULT_STEP_GRIDS["v08_shared_lattice_tian_bbs"]),
                quick_grid=list(QUICK_STEP_GRIDS["v08_shared_lattice_tian_bbs"]),
                run=_run_v08_tian_bbs,
            )
        )

    # v09: Step 8 parallel OpenMP Leisen-Reimer (1T plain, MT plain, MT Richardson, opt. MT BBS)
    mod_v09 = _import_compiled_module("v09_batch_parallel_lr", quiet=quiet)
    if mod_v09 is not None:
        has_v09_fb = hasattr(mod_v09, "count_lr_fallbacks")

        def _v09_fb_fn(arrays: dict[str, np.ndarray], nsteps: int) -> int | None:
            if not has_v09_fb:
                return None
            out = mod_v09.count_lr_fallbacks(
                arrays["callput_i8"],
                arrays["S"],
                arrays["K"],
                arrays["r"],
                arrays["T"],
                arrays["sigma"],
                arrays["q"],
                nsteps=int(nsteps),
            )
            if isinstance(out, dict):
                if "n_lr_fallbacks" in out:
                    return int(out["n_lr_fallbacks"])
                return None
            return int(out)

        if hasattr(mod_v09, "price_batch_parallel_lr"):
            v09_fn = mod_v09.price_batch_parallel_lr
            v09_1t_kw = _thread_kwarg(v09_fn, 1)
            v09_mt_kw = _thread_kwarg(v09_fn, n_threads)

            def _run_v09_1t(arrays: dict[str, np.ndarray], nsteps: int) -> tuple[np.ndarray, int | None]:
                validate_variant_nsteps("v09_parallel_lr_1t", nsteps)
                res = v09_fn(
                    arrays["callput_i8"],
                    arrays["S"],
                    arrays["K"],
                    arrays["r"],
                    arrays["T"],
                    arrays["sigma"],
                    arrays["q"],
                    nsteps=int(nsteps),
                    exercise="american",
                    use_bbs=False,
                    use_boundary=True,
                    parallel=False,
                    **v09_1t_kw,
                )
                return _unpack_price_result(res)

            _register(
                VariantSpec(
                    variant_id="v09_parallel_lr_1t",
                    label="v09 LR+Pruning (1T)",
                    stage="Step 8",
                    module_name="v09_batch_parallel_lr",
                    is_lr=True,
                    is_crr_oscillating=False,
                    is_parallel=False,
                    is_ablation=False,
                    default_grid=list(DEFAULT_STEP_GRIDS["v09_parallel_lr_1t"]),
                    quick_grid=list(QUICK_STEP_GRIDS["v09_parallel_lr_1t"]),
                    run=_run_v09_1t,
                    fallback_stats_fn=_v09_fb_fn if has_v09_fb else None,
                )
            )

            def _run_v09_mt(arrays: dict[str, np.ndarray], nsteps: int) -> tuple[np.ndarray, int | None]:
                validate_variant_nsteps("v09_parallel_lr", nsteps)
                res = v09_fn(
                    arrays["callput_i8"],
                    arrays["S"],
                    arrays["K"],
                    arrays["r"],
                    arrays["T"],
                    arrays["sigma"],
                    arrays["q"],
                    nsteps=int(nsteps),
                    exercise="american",
                    use_bbs=False,
                    use_boundary=True,
                    parallel=True,
                    **v09_mt_kw,
                )
                return _unpack_price_result(res)

            _register(
                VariantSpec(
                    variant_id="v09_parallel_lr",
                    label=f"v09 Parallel LR ({n_threads}T)",
                    stage="Step 8",
                    module_name="v09_batch_parallel_lr",
                    is_lr=True,
                    is_crr_oscillating=False,
                    is_parallel=True,
                    is_ablation=False,
                    default_grid=list(DEFAULT_STEP_GRIDS["v09_parallel_lr"]),
                    quick_grid=list(QUICK_STEP_GRIDS["v09_parallel_lr"]),
                    run=_run_v09_mt,
                    fallback_stats_fn=_v09_fb_fn if has_v09_fb else None,
                )
            )

            if include_lr_bbs_ablation:
                def _run_v09_bbs(arrays: dict[str, np.ndarray], nsteps: int) -> tuple[np.ndarray, int | None]:
                    validate_variant_nsteps("v09_parallel_lr_bbs", nsteps)
                    res = v09_fn(
                        arrays["callput_i8"],
                        arrays["S"],
                        arrays["K"],
                        arrays["r"],
                        arrays["T"],
                        arrays["sigma"],
                        arrays["q"],
                        nsteps=int(nsteps),
                        exercise="american",
                        use_bbs=True,
                        use_boundary=True,
                        parallel=True,
                        **v09_mt_kw,
                    )
                    return _unpack_price_result(res)

                _register(
                    VariantSpec(
                        variant_id="v09_parallel_lr_bbs",
                        label=f"v09 Parallel LR+BBS ({n_threads}T, Ablation)",
                        stage="Step 8",
                        module_name="v09_batch_parallel_lr",
                        is_lr=True,
                        is_crr_oscillating=False,
                        is_parallel=True,
                        is_ablation=True,
                        default_grid=list(DEFAULT_STEP_GRIDS["v09_parallel_lr_bbs"]),
                        quick_grid=list(QUICK_STEP_GRIDS["v09_parallel_lr_bbs"]),
                        run=_run_v09_bbs,
                        fallback_stats_fn=_v09_fb_fn if has_v09_fb else None,
                    )
                )

        if hasattr(mod_v09, "price_batch_parallel_lr_richardson"):
            v09_rich_fn = mod_v09.price_batch_parallel_lr_richardson
            v09_rich_kw = _thread_kwarg(v09_rich_fn, n_threads)

            def _run_v09_rich(arrays: dict[str, np.ndarray], nsteps: int) -> tuple[np.ndarray, int | None]:
                validate_variant_nsteps("v09_parallel_lr_richardson", nsteps)
                res = v09_rich_fn(
                    arrays["callput_i8"],
                    arrays["S"],
                    arrays["K"],
                    arrays["r"],
                    arrays["T"],
                    arrays["sigma"],
                    arrays["q"],
                    nsteps=int(nsteps),
                    exercise="american",
                    use_boundary=True,
                    parallel=True,
                    **v09_rich_kw,
                )
                return _unpack_price_result(res)

            _register(
                VariantSpec(
                    variant_id="v09_parallel_lr_richardson",
                    label=f"v09 Parallel LR+Rich ({n_threads}T)",
                    stage="Step 8",
                    module_name="v09_batch_parallel_lr",
                    is_lr=True,
                    is_crr_oscillating=False,
                    is_parallel=True,
                    is_ablation=False,
                    default_grid=list(DEFAULT_STEP_GRIDS["v09_parallel_lr_richardson"]),
                    quick_grid=list(QUICK_STEP_GRIDS["v09_parallel_lr_richardson"]),
                    run=_run_v09_rich,
                    fallback_stats_fn=_v09_fb_fn if has_v09_fb else None,
                )
            )

    return variants


# ---------------------------------------------------------------------------
# Hardware Metadata, Serialization, and Sweep Execution
# ---------------------------------------------------------------------------


def collect_hardware_metadata(threads: int, *, quick: bool) -> dict[str, Any]:
    """Collect CPU, OS, toolchain, and thread-pinning provenance metadata."""
    cpu_model = platform.processor() or "unknown"
    cpuinfo_path = Path("/proc/cpuinfo")
    if cpuinfo_path.exists():
        try:
            for line in cpuinfo_path.read_text(encoding="utf-8", errors="ignore").splitlines():
                if line.lower().startswith("model name"):
                    cpu_model = line.split(":", 1)[1].strip()
                    break
        except OSError:
            pass

    gcc_version = "unknown"
    try:
        proc = subprocess.run(
            ["gcc", "--version"], capture_output=True, text=True, check=False, timeout=5
        )
        if proc.returncode == 0 and proc.stdout:
            gcc_version = proc.stdout.splitlines()[0].strip()
    except Exception:
        pass

    cython_version = "not_installed"
    try:
        import Cython  # type: ignore[import-not-found]

        cython_version = str(Cython.__version__)
    except Exception:
        pass

    git_sha = None
    try:
        proc = subprocess.run(
            ["git", "-C", str(ROOT), "rev-parse", "--short", "HEAD"],
            capture_output=True,
            text=True,
            check=False,
            timeout=5,
        )
        if proc.returncode == 0:
            git_sha = proc.stdout.strip() or None
    except Exception:
        pass

    return {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "quick_mode": bool(quick),
        "cpu_model": cpu_model,
        "logical_cores": int(os.cpu_count() or 1),
        "openmp_threads_requested": int(threads),
        "platform": platform.platform(),
        "python_version": platform.python_version(),
        "numpy_version": str(np.__version__),
        "pandas_version": str(pd.__version__),
        "cython_version": cython_version,
        "gcc_version": gcc_version,
        "git_sha": git_sha,
        "blas_env": {
            k: os.environ.get(k)
            for k in (
                "OPENBLAS_NUM_THREADS",
                "MKL_NUM_THREADS",
                "BLIS_NUM_THREADS",
                "VECLIB_MAXIMUM_THREADS",
                "NUMEXPR_NUM_THREADS",
            )
        },
        "reference_oracle": (
            "Step 2 lattice-independent Quadratic-Graded Rannacher Crank-Nicolson + "
            "Brennan-Schwartz PDE + Richardson primary oracle (RMS <= 2e-6)"
        ),
        "convergence_epsilon_floor": CONVERGENCE_EPSILON_FLOOR,
        "canonical_lr_richardson_n_half": "((N - 2) // 2) | 1",
    }


def _strip_private_keys(obj: Any) -> Any:
    """Recursively remove underscore-prefixed transient keys (e.g., _prices) for JSON."""
    if isinstance(obj, dict):
        return {
            k: _strip_private_keys(v)
            for k, v in obj.items()
            if not str(k).startswith("_")
        }
    if isinstance(obj, list):
        return [_strip_private_keys(v) for v in obj]
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        val = float(obj)
        return None if not math.isfinite(val) else val
    if isinstance(obj, float):
        return None if not math.isfinite(obj) else obj
    if isinstance(obj, Path):
        return str(obj)
    return obj


def save_results_json(results: dict[str, Any], out_path: Path) -> None:
    """Atomically write pareto_raw_results.json without transient _prices arrays."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    clean = _strip_private_keys(results)
    tmp_path = out_path.with_suffix(".json.tmp")
    with tmp_path.open("w", encoding="utf-8") as fh:
        json.dump(clean, fh, indent=2)
    tmp_path.replace(out_path)


def write_sweep_csv(results: dict[str, Any], out_path: Path) -> None:
    """Write flat tidy pareto_sweep_table.csv with one row per (dataset, variant, N)."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "dataset",
        "variant_id",
        "label",
        "stage",
        "nsteps",
        "n_contracts",
        "status",
        "timing_scope",
        "error_scope",
        "median_s",
        "min_s",
        "max_s",
        "iqr_s",
        "warmup_s",
        "reps",
        "retried",
        "budget_exceeded",
        "latency_us",
        "throughput",
        "rms_error",
        "rms_bps_of_spot",
        "max_abs_error",
        "mae",
        "p99_abs_error",
        "mean_signed_error",
        "filtered_mape",
        "mape_count",
        "mape_all_pct",
        "wape_pct",
        "n_nan_or_inf",
        "lr_fallback_count_runtime",
        "lr_degenerate_naive_count",
        "lr_degenerate_stabilized_count",
        "call_rms_error",
        "put_rms_error",
        "error_message",
    ]
    with out_path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for ds_name, ds_obj in results.get("datasets", {}).items():
            for rec in ds_obj.get("measurements", []):
                metrics = rec.get("metrics") or {}
                calls = metrics.get("calls") or {}
                puts = metrics.get("puts") or {}
                row = {k: rec.get(k) for k in fieldnames}
                row["dataset"] = ds_name
                row["call_rms_error"] = calls.get("rms_error")
                row["put_rms_error"] = puts.get("rms_error")
                writer.writerow(row)


def _run_thread_scaling_diagnostic(
    bundle: DatasetBundle,
    max_threads: int,
    *,
    quick: bool,
    min_repeats: int,
    max_point_seconds: float,
) -> list[dict[str, Any]]:
    """Measure v09_parallel_lr OpenMP scaling across thread counts."""
    mod_v09 = _import_compiled_module("v09_batch_parallel_lr", quiet=True)
    if mod_v09 is None or not hasattr(mod_v09, "price_batch_parallel_lr"):
        return []
    fn = mod_v09.price_batch_parallel_lr
    if quick:
        thread_list = sorted({1, min(2, max_threads), max_threads})
        n_list = [51]
    else:
        thread_list = sorted({t for t in (1, 2, 4, 8, 16, max_threads) if 1 <= t <= max_threads})
        n_list = [51, 101]

    arrays = bundle.arrays
    rows: list[dict[str, Any]] = []
    for nsteps in n_list:
        t1_ref: float | None = None
        for nt in thread_list:
            tkw = _thread_kwarg(fn, nt)
            use_par = nt > 1

            def _call() -> Any:
                return fn(
                    arrays["callput_i8"],
                    arrays["S"],
                    arrays["K"],
                    arrays["r"],
                    arrays["T"],
                    arrays["sigma"],
                    arrays["q"],
                    nsteps=int(nsteps),
                    exercise="american",
                    use_bbs=False,
                    use_boundary=True,
                    parallel=use_par,
                    **tkw,
                )

            stats = time_median_adaptive(
                _call,
                min_repeats=min_repeats,
                max_repeats=25 if quick else 50,
                min_total_s=0.01 if quick else 0.05,
                max_point_seconds=max_point_seconds,
            )
            if nt == 1:
                t1_ref = stats.median_s
            speedup = (t1_ref / stats.median_s) if (t1_ref and stats.median_s > 0.0) else 1.0
            rows.append(
                {
                    "dataset": bundle.name,
                    "n_contracts": bundle.n_contracts,
                    "nsteps": int(nsteps),
                    "threads": int(nt),
                    "median_s": stats.median_s,
                    "iqr_s": stats.iqr_s,
                    "reps": stats.reps,
                    "throughput": float(bundle.n_contracts / stats.median_s)
                    if stats.median_s > 0.0
                    else None,
                    "speedup_vs_1t": float(speedup),
                    "efficiency_pct": float(100.0 * speedup / nt),
                }
            )
    return rows


def run_benchmark_sweep(
    *,
    datasets: Sequence[str],
    variant_filter: Sequence[str],
    quick: bool,
    repeats: int,
    threads: int,
    max_point_seconds: float,
    data_dir: Path,
    out_dir: Path,
    include_orig: bool,
    include_1d_numpy: bool,
    include_lr_bbs_ablation: bool,
    include_extrapolated_waterfall: bool,
) -> dict[str, Any]:
    """Execute the full or --quick Pareto benchmark sweep and persist JSON/CSV."""
    variants = discover_variants(
        threads=threads,
        include_orig=include_orig,
        include_1d_numpy=include_1d_numpy,
        include_lr_bbs_ablation=include_lr_bbs_ablation,
        quiet=False,
    )
    if not variants:
        raise RuntimeError("No pricing variants were discovered.")

    if len(variant_filter) == 1 and variant_filter[0] == "all":
        selected_ids = [vid for vid in VARIANT_ORDER if vid in variants]
    else:
        selected_ids = [vid for vid in variant_filter if vid in variants]
        missing = [vid for vid in variant_filter if vid not in variants]
        if missing:
            print(f"[WARN] Requested variants unavailable/skipped: {missing}")
    if not selected_ids:
        raise RuntimeError(f"None of the requested variants {variant_filter} are available.")

    bundles: dict[str, DatasetBundle] = {}
    subset_bundles: dict[str, DatasetBundle] = {}
    for ds_name in datasets:
        if ds_name not in DATASET_FILES:
            raise ValueError(f"Unknown dataset {ds_name!r}; expected one of {list(DATASET_FILES)}")
        fname = DATASET_FILES[ds_name]["quick" if quick else "full"]
        bundles[ds_name] = load_dataset_bundle(data_dir / fname, ds_name)
        if not quick:
            sub_path = data_dir / DATASET_FILES[ds_name]["quick"]
            if sub_path.exists():
                subset_bundles[ds_name] = load_dataset_bundle(sub_path, ds_name)

    results: dict[str, Any] = {
        "metadata": collect_hardware_metadata(threads, quick=quick),
        "config": {
            "datasets": list(datasets),
            "variants": selected_ids,
            "quick": bool(quick),
            "repeats": int(repeats),
            "threads": int(threads),
            "max_point_seconds": float(max_point_seconds),
            "include_orig": bool(include_orig),
            "include_1d_numpy": bool(include_1d_numpy),
            "include_lr_bbs_ablation": bool(include_lr_bbs_ablation),
            "include_extrapolated_waterfall": bool(include_extrapolated_waterfall),
        },
        "datasets": {},
        "thread_scaling": [],
    }

    for ds_name, bundle in bundles.items():
        results["datasets"][ds_name] = {
            "name": ds_name,
            "title": DATASET_FILES[ds_name]["title"],
            "short_label": DATASET_FILES[ds_name]["short"],
            "path": str(bundle.path),
            "sha256": bundle.sha256,
            "n_contracts": bundle.n_contracts,
            "n_calls": int(np.sum(bundle.call_mask)),
            "n_puts": int(np.sum(bundle.put_mask)),
            "median_spot": bundle.median_spot,
            "measurements": [],
            "v01_scaling_checks": [],
        }

    json_path = out_dir / "pareto_raw_results.json"
    csv_path = out_dir / "pareto_sweep_table.csv"

    for ds_name, bundle in bundles.items():
        ds_obj = results["datasets"][ds_name]
        sub_bundle = subset_bundles.get(ds_name)
        full_arrays = bundle.arrays

        for vid in selected_ids:
            spec = variants[vid]
            grid = spec.quick_grid if quick else spec.default_grid
            print(f"[BENCH] dataset={ds_name} (M={bundle.n_contracts}) variant={vid} grid={grid}")

            for nsteps in grid:
                use_v01_scaled = (
                    (not quick)
                    and vid == "v01_crr_pure_python"
                    and nsteps > 101
                    and sub_bundle is not None
                    and bundle.n_contracts > sub_bundle.n_contracts
                )

                active_bundle = sub_bundle if use_v01_scaled else bundle
                assert active_bundle is not None
                active_arrays = active_bundle.arrays
                scale_factor = (
                    float(bundle.n_contracts) / float(active_bundle.n_contracts)
                    if use_v01_scaled
                    else 1.0
                )
                timing_scope = "stratified_100_scaled" if use_v01_scaled else "full_chain"
                error_scope = "stratified_100" if use_v01_scaled else "full_chain"

                try:
                    validate_variant_nsteps(vid, nsteps)

                    def _call_variant() -> tuple[np.ndarray, int | None]:
                        return spec.run(active_arrays, nsteps)

                    tstats = time_median_adaptive(
                        _call_variant,
                        min_repeats=min(repeats, 3) if use_v01_scaled else repeats,
                        max_repeats=20 if quick else 50,
                        min_total_s=0.01 if quick else 0.05,
                        slow_threshold_s=2.0,
                        max_point_seconds=max_point_seconds,
                    )

                    # If a non-scaled v01 point exceeded warmup budget, retry scaled on stratified_100.
                    if (
                        tstats.budget_exceeded
                        and (not quick)
                        and vid == "v01_crr_pure_python"
                        and (not use_v01_scaled)
                        and sub_bundle is not None
                    ):
                        use_v01_scaled = True
                        active_bundle = sub_bundle
                        active_arrays = sub_bundle.arrays
                        scale_factor = float(bundle.n_contracts) / float(sub_bundle.n_contracts)
                        timing_scope = "stratified_100_scaled"
                        error_scope = "stratified_100"

                        def _call_scaled() -> tuple[np.ndarray, int | None]:
                            return spec.run(active_arrays, nsteps)

                        tstats = time_median_adaptive(
                            _call_scaled,
                            min_repeats=min(repeats, 3),
                            max_repeats=10,
                            min_total_s=0.05,
                            slow_threshold_s=2.0,
                            max_point_seconds=max_point_seconds,
                        )

                    prices, runtime_fb = tstats.last_result
                    if runtime_fb is None and spec.fallback_stats_fn is not None:
                        try:
                            runtime_fb = spec.fallback_stats_fn(active_arrays, nsteps)
                        except Exception:
                            runtime_fb = None

                    metrics = evaluate_batch_accuracy(
                        prices,
                        active_bundle,
                        nsteps=nsteps,
                        is_lr=spec.is_lr,
                        runtime_fallback_count=runtime_fb,
                    )

                    med_s = tstats.median_s * scale_factor
                    min_s = tstats.min_s * scale_factor
                    max_s = tstats.max_s * scale_factor
                    iqr_s = tstats.iqr_s * scale_factor
                    warm_s = tstats.warmup_s * scale_factor
                    status = "budget_exceeded" if tstats.budget_exceeded else "ok"

                    rec: dict[str, Any] = {
                        "dataset": ds_name,
                        "variant_id": vid,
                        "label": spec.label,
                        "stage": spec.stage,
                        "nsteps": int(nsteps),
                        "n_contracts": int(bundle.n_contracts),
                        "status": status,
                        "timing_scope": timing_scope,
                        "error_scope": error_scope,
                        "median_s": float(med_s),
                        "min_s": float(min_s),
                        "max_s": float(max_s),
                        "iqr_s": float(iqr_s),
                        "warmup_s": float(warm_s),
                        "reps": int(tstats.reps),
                        "retried": bool(tstats.retried),
                        "budget_exceeded": bool(tstats.budget_exceeded),
                        "latency_us": float(1e6 * med_s / bundle.n_contracts) if med_s > 0.0 else None,
                        "throughput": float(bundle.n_contracts / med_s) if med_s > 0.0 else None,
                        "rms_error": metrics["rms_error"],
                        "rms_bps_of_spot": metrics["rms_bps_of_spot"],
                        "max_abs_error": metrics["max_abs_error"],
                        "mae": metrics["mae"],
                        "p99_abs_error": metrics["p99_abs_error"],
                        "mean_signed_error": metrics["mean_signed_error"],
                        "filtered_mape": metrics["filtered_mape"],
                        "mape_count": metrics["mape_count"],
                        "n_total": metrics["n_total"],
                        "n_nan_or_inf": metrics["n_nan_or_inf"],
                        "mape_all_pct": metrics["mape_all_pct"],
                        "wape_pct": metrics["wape_pct"],
                        "lr_fallback_count_runtime": metrics["lr_fallback_count_runtime"],
                        "lr_degenerate_naive_count": metrics["lr_degenerate_naive_count"],
                        "lr_degenerate_stabilized_count": metrics["lr_degenerate_stabilized_count"],
                        "metrics": metrics,
                        "error_message": None,
                    }

                    # Keep transient prices only for v01 scaled and v03 full-chain reconciliation.
                    if (
                        (vid == "v01_crr_pure_python" and timing_scope == "stratified_100_scaled")
                        or (vid == "v03_crr_compiled" and timing_scope == "full_chain")
                    ):
                        rec["_prices"] = prices

                    ds_obj["measurements"].append(rec)

                    # Cross-check v01 linear scaling at N in (50, 100) on full runs.
                    if (
                        (not quick)
                        and vid == "v01_crr_pure_python"
                        and timing_scope == "full_chain"
                        and nsteps in (50, 100)
                        and sub_bundle is not None
                    ):
                        sub_arr = sub_bundle.arrays
                        sub_stats = time_median_adaptive(
                            lambda: spec.run(sub_arr, nsteps),
                            min_repeats=3,
                            max_repeats=5,
                            min_total_s=0.05,
                            max_point_seconds=max_point_seconds,
                        )
                        est_full = sub_stats.median_s * (
                            float(bundle.n_contracts) / float(sub_bundle.n_contracts)
                        )
                        rel_err = abs(est_full - med_s) / max(med_s, 1e-12)
                        ds_obj["v01_scaling_checks"].append(
                            {
                                "nsteps": int(nsteps),
                                "full_median_s": float(med_s),
                                "scaled_100_est_s": float(est_full),
                                "rel_error": float(rel_err),
                            }
                        )

                    # Stop advancing larger N for this variant if warmup budget exceeded.
                    if tstats.budget_exceeded:
                        print(
                            f"[BUDGET] {ds_name}/{vid} N={nsteps}: warmup={tstats.warmup_s:.2f}s > "
                            f"{max_point_seconds:.1f}s; skipping larger N for this variant."
                        )
                        break

                except Exception as exc:
                    print(f"[FAIL] {ds_name}/{vid} N={nsteps}: {exc}")
                    ds_obj["measurements"].append(
                        {
                            "dataset": ds_name,
                            "variant_id": vid,
                            "label": spec.label,
                            "stage": spec.stage,
                            "nsteps": int(nsteps),
                            "n_contracts": int(bundle.n_contracts),
                            "status": "failed",
                            "timing_scope": timing_scope,
                            "error_scope": error_scope,
                            "median_s": None,
                            "min_s": None,
                            "max_s": None,
                            "iqr_s": None,
                            "warmup_s": None,
                            "reps": 0,
                            "retried": False,
                            "budget_exceeded": False,
                            "latency_us": None,
                            "throughput": None,
                            "rms_error": None,
                            "max_abs_error": None,
                            "n_nan_or_inf": None,
                            "metrics": None,
                            "error_message": str(exc),
                        }
                    )

            # Persist incrementally after each variant finishes.
            save_results_json(results, json_path)

    # Post-sweep reconciliation independent of variant execution order.
    reconcile_v01_scaled_errors(results, subset_bundles)

    # Precompute derived analytics per dataset.
    for ds_name, ds_obj in results["datasets"].items():
        pts = ds_obj["measurements"]
        ds_obj["pareto_rms"] = [
            {
                "variant_id": p["variant_id"],
                "nsteps": p["nsteps"],
                "median_s": p["median_s"],
                "rms_error": p["rms_error"],
            }
            for p in compute_pareto_frontier(pts, "median_s", "rms_error")
        ]
        ds_obj["pareto_max_abs"] = [
            {
                "variant_id": p["variant_id"],
                "nsteps": p["nsteps"],
                "median_s": p["median_s"],
                "max_abs_error": p["max_abs_error"],
            }
            for p in compute_pareto_frontier(pts, "median_s", "max_abs_error")
        ]
        ds_obj["time_to_tolerance_rms"] = extract_time_to_tolerances(
            pts, TOLERANCE_LADDER, error_key="rms_error"
        )
        ds_obj["time_to_tolerance_max_abs"] = extract_time_to_tolerances(
            pts, MAX_ERR_TOLERANCE_LADDER, error_key="max_abs_error"
        )
        ds_obj["convergence_orders_rms"] = fit_convergence_orders(
            pts, error_key="rms_error", epsilon_floor=CONVERGENCE_EPSILON_FLOOR
        )

    # Thread scaling diagnostic on the primary dataset.
    first_ds = bundles[datasets[0]]
    results["thread_scaling"] = _run_thread_scaling_diagnostic(
        first_ds,
        max_threads=threads,
        quick=quick,
        min_repeats=repeats,
        max_point_seconds=max_point_seconds,
    )

    save_results_json(results, json_path)
    write_sweep_csv(results, csv_path)
    return results


# ---------------------------------------------------------------------------
# Publication-Quality Plotting (Matplotlib Agg, PNG + SVG)
# ---------------------------------------------------------------------------


def _ensure_derived_analytics(results: dict[str, Any]) -> None:
    """Recompute frontier, tolerance, and convergence summaries if missing in loaded JSON."""
    for ds_obj in results.get("datasets", {}).values():
        pts = ds_obj.get("measurements", [])
        if "pareto_rms" not in ds_obj:
            ds_obj["pareto_rms"] = compute_pareto_frontier(pts, "median_s", "rms_error")
        if "pareto_max_abs" not in ds_obj:
            ds_obj["pareto_max_abs"] = compute_pareto_frontier(pts, "median_s", "max_abs_error")
        if "time_to_tolerance_rms" not in ds_obj:
            ds_obj["time_to_tolerance_rms"] = extract_time_to_tolerances(
                pts, TOLERANCE_LADDER, error_key="rms_error"
            )
        if "time_to_tolerance_max_abs" not in ds_obj:
            ds_obj["time_to_tolerance_max_abs"] = extract_time_to_tolerances(
                pts, MAX_ERR_TOLERANCE_LADDER, error_key="max_abs_error"
            )
        if "convergence_orders_rms" not in ds_obj:
            ds_obj["convergence_orders_rms"] = fit_convergence_orders(
                pts, error_key="rms_error", epsilon_floor=CONVERGENCE_EPSILON_FLOOR
            )


def _variant_order_key(vid: str) -> tuple[int, str]:
    try:
        return (VARIANT_ORDER.index(vid), vid)
    except ValueError:
        return (len(VARIANT_ORDER), vid)


def _format_ms(sec: float | None) -> str:
    if sec is None or not math.isfinite(sec):
        return "--"
    ms = sec * 1000.0
    if ms >= 1000.0:
        return f"{ms / 1000.0:.2f} s"
    if ms >= 10.0:
        return f"{ms:.1f} ms"
    return f"{ms:.2f} ms"


def _format_err(val: float | None) -> str:
    if val is None or not math.isfinite(val):
        return "--"
    return f"{val:.2e}"


def _format_num(val: float | None, fmt: str = "{:.2f}") -> str:
    if val is None or not math.isfinite(val):
        return "--"
    return fmt.format(val)


def _plot_single_pareto_rms(
    ds_name: str,
    ds_obj: dict[str, Any],
    meta: dict[str, Any],
    out_dir: Path,
    plt: Any,
    patheffects: Any,
) -> list[Path]:
    pts = [
        p
        for p in ds_obj.get("measurements", [])
        if p.get("status") == "ok"
        and p.get("median_s") is not None
        and p.get("rms_error") is not None
        and float(p["median_s"]) > 0.0
        and math.isfinite(float(p["rms_error"]))
    ]
    m_contracts = max(1, int(ds_obj.get("n_contracts", 1)))
    median_spot = float(ds_obj.get("median_spot", 689.0))

    fig, ax = plt.subplots(figsize=(11.5, 7.0))
    by_var: dict[str, list[dict[str, Any]]] = {}
    for p in pts:
        by_var.setdefault(str(p["variant_id"]), []).append(p)

    for vid in sorted(by_var.keys(), key=_variant_order_key):
        v_pts = sorted(by_var[vid], key=lambda r: int(r["nsteps"]))
        xs = np.array([float(r["median_s"]) * 1000.0 for r in v_pts], dtype=np.float64)
        ys = np.array(
            [max(float(r["rms_error"]), PLOT_ERROR_FLOOR) for r in v_pts], dtype=np.float64
        )
        style = VARIANT_STYLES.get(vid, {"color": "#333333", "marker": "o", "ls": "-"})
        label = v_pts[0].get("label", vid)
        ax.plot(
            xs,
            ys,
            color=style["color"],
            marker=style["marker"],
            linestyle=style["ls"],
            linewidth=1.6,
            markersize=5.0,
            alpha=0.88,
            label=label,
        )
        # Small N annotations on key points for primary curves.
        for r, x_val, y_val in zip(v_pts, xs, ys):
            if int(r["nsteps"]) in (51, 101, 501) and vid in (
                "v01_crr_pure_python",
                "v03_crr_compiled",
                "v04b_crr_bbsr",
                "v06_lr",
                "v09_parallel_lr",
                "v09_parallel_lr_richardson",
            ):
                ax.annotate(
                    f"N={int(r['nsteps'])}",
                    xy=(x_val, y_val),
                    xytext=(4, 4),
                    textcoords="offset points",
                    fontsize=7,
                    color=style["color"],
                    alpha=0.85,
                )

    frontier = compute_pareto_frontier(pts, "median_s", "rms_error")
    if len(frontier) >= 1:
        fx = np.array([float(r["median_s"]) * 1000.0 for r in frontier], dtype=np.float64)
        fy = np.array(
            [max(float(r["rms_error"]), PLOT_ERROR_FLOOR) for r in frontier], dtype=np.float64
        )
        ax.plot(
            fx,
            fy,
            color="#111111",
            linestyle="-",
            linewidth=2.8,
            zorder=10,
            label="Global Pareto Frontier",
            path_effects=[
                patheffects.Stroke(linewidth=5.2, foreground="white"),
                patheffects.Normal(),
            ],
        )

    ax.set_xscale("log")
    ax.set_yscale("log")

    # Tolerance guide lines with dollar and bps-of-spot labels.
    x_min, x_max = ax.get_xlim()
    for tau in TOLERANCE_LADDER:
        ax.axhline(tau, color="#666666", linestyle="--", linewidth=0.9, alpha=0.55)
        bps = 1e4 * tau / median_spot
        ax.text(
            x_max * 0.96,
            tau * 1.10,
            f"${tau:g} ({bps:.4g} bps)",
            ha="right",
            va="bottom",
            fontsize=8,
            color="#444444",
        )

    # Dynamic secondary top x-axis in us/opt = ms * 1000 / M.
    sec_ax = ax.secondary_xaxis(
        "top",
        functions=(
            lambda ms, m=float(m_contracts): ms * (1000.0 / m),
            lambda us, m=float(m_contracts): us * (m / 1000.0),
        ),
    )
    sec_ax.set_xlabel(f"Mean Latency per Option (us/opt, M = {m_contracts:,})", fontsize=10)

    # Callout box with exact unextrapolated speedups when available.
    tols = ds_obj.get("time_to_tolerance_rms") or extract_time_to_tolerances(
        pts, TOLERANCE_LADDER, error_key="rms_error"
    )
    tol_map = {(r["variant_id"], float(r["tolerance"])): r for r in tols}
    callout_lines: list[str] = []
    v01_e2 = tol_map.get(("v01_crr_pure_python", 1e-2))
    v09_e2 = tol_map.get(("v09_parallel_lr", 1e-2))
    if v01_e2 and v09_e2 and v01_e2.get("median_s") and v09_e2.get("median_s"):
        sp = float(v01_e2["median_s"]) / float(v09_e2["median_s"])
        callout_lines.append(f"Exact v01 -> v09_parallel_lr @ RMS<=1e-2: {sp:,.1f}x")
    v09r_e4 = tol_map.get(("v09_parallel_lr_richardson", 1e-4))
    if v09r_e4 and v09r_e4.get("median_s"):
        callout_lines.append(
            f"v09_parallel_lr_richardson @ RMS<=1e-4: {v09r_e4['median_s'] * 1000.0:.2f} ms "
            f"(N={v09r_e4['nsteps']})"
        )
    if callout_lines:
        ax.text(
            0.02,
            0.03,
            "\n".join(callout_lines),
            transform=ax.transAxes,
            fontsize=8.5,
            va="bottom",
            ha="left",
            bbox={"boxstyle": "round,pad=0.4", "facecolor": "#F8F9FA", "edgecolor": "#CCCCCC"},
        )

    ax.set_xlabel(f"Wall-Clock Time for Full Chain (ms, M = {m_contracts:,} contracts)", fontsize=11)
    ax.set_ylabel("RMS Pricing Error ($) vs. Step 2 PDE+Richardson Oracle", fontsize=11)
    ax.set_title(
        f"Pareto Frontier: Wall-Clock Time vs. RMS Error - {ds_obj.get('title', ds_name)}",
        fontsize=12.5,
        pad=26,
    )
    ax.grid(True, which="major", linestyle="--", alpha=0.35)
    ax.grid(True, which="minor", linestyle=":", alpha=0.15)
    ax.spines["right"].set_visible(False)

    ax.legend(
        loc="upper left",
        bbox_to_anchor=(1.02, 1.0),
        borderaxespad=0.0,
        fontsize=8.2,
        frameon=True,
        facecolor="white",
        edgecolor="#DDDDDD",
    )

    footer = (
        f"CPU: {meta.get('cpu_model', 'unknown')} ({meta.get('logical_cores', '?')} cores, "
        f"OMP={meta.get('openmp_threads_requested', '?')}T, BLAS=1T) | "
        f"Oracle: Step 2 QG-Rannacher CN + Brennan-Schwartz PDE + Richardson"
    )
    fig.text(0.01, 0.008, footer, fontsize=7.5, color="#555555")
    fig.tight_layout(rect=[0.0, 0.025, 0.78, 0.96])

    stem = f"pareto_rms_{ds_name}"
    saved: list[Path] = []
    for ext in ("png", "svg"):
        p = out_dir / f"{stem}.{ext}"
        fig.savefig(p, dpi=300 if ext == "png" else None)
        saved.append(p)
    plt.close(fig)
    return saved


def _plot_max_err_panel(
    results: dict[str, Any],
    out_dir: Path,
    plt: Any,
    patheffects: Any,
) -> list[Path]:
    datasets = results.get("datasets", {})
    ds_keys = [k for k in ("base", "high_div") if k in datasets] or list(datasets.keys())
    n_panels = max(1, len(ds_keys))

    fig, axes = plt.subplots(1, n_panels, figsize=(7.0 * n_panels, 6.2), squeeze=False)
    handles_by_label: dict[str, Any] = {}

    for idx, ds_name in enumerate(ds_keys):
        ax = axes[0, idx]
        ds_obj = datasets[ds_name]
        pts = [
            p
            for p in ds_obj.get("measurements", [])
            if p.get("status") == "ok"
            and p.get("median_s") is not None
            and p.get("max_abs_error") is not None
            and float(p["median_s"]) > 0.0
            and math.isfinite(float(p["max_abs_error"]))
        ]
        by_var: dict[str, list[dict[str, Any]]] = {}
        for p in pts:
            by_var.setdefault(str(p["variant_id"]), []).append(p)

        for vid in sorted(by_var.keys(), key=_variant_order_key):
            v_pts = sorted(by_var[vid], key=lambda r: int(r["nsteps"]))
            xs = np.array([float(r["median_s"]) * 1000.0 for r in v_pts], dtype=np.float64)
            ys = np.array(
                [max(float(r["max_abs_error"]), PLOT_ERROR_FLOOR) for r in v_pts], dtype=np.float64
            )
            style = VARIANT_STYLES.get(vid, {"color": "#333333", "marker": "o", "ls": "-"})
            label = v_pts[0].get("label", vid)
            (line,) = ax.plot(
                xs,
                ys,
                color=style["color"],
                marker=style["marker"],
                linestyle=style["ls"],
                linewidth=1.5,
                markersize=4.5,
                alpha=0.88,
                label=label,
            )
            handles_by_label.setdefault(label, line)

        frontier = compute_pareto_frontier(pts, "median_s", "max_abs_error")
        if frontier:
            fx = np.array([float(r["median_s"]) * 1000.0 for r in frontier], dtype=np.float64)
            fy = np.array(
                [max(float(r["max_abs_error"]), PLOT_ERROR_FLOOR) for r in frontier],
                dtype=np.float64,
            )
            (fline,) = ax.plot(
                fx,
                fy,
                color="#111111",
                linestyle="-",
                linewidth=2.6,
                zorder=10,
                label="Global Pareto Frontier",
                path_effects=[
                    patheffects.Stroke(linewidth=4.8, foreground="white"),
                    patheffects.Normal(),
                ],
            )
            handles_by_label["Global Pareto Frontier"] = fline

        ax.set_xscale("log")
        ax.set_yscale("log")
        for tau in MAX_ERR_TOLERANCE_LADDER:
            ax.axhline(tau, color="#777777", linestyle="--", linewidth=0.8, alpha=0.5)
        m_contracts = max(1, int(ds_obj.get("n_contracts", 1)))
        ax.set_xlabel(f"Wall-Clock Time (ms, M = {m_contracts:,})", fontsize=10.5)
        if idx == 0:
            ax.set_ylabel("Max Absolute Pricing Error ($)", fontsize=10.5)
        ax.set_title(ds_obj.get("title", ds_name), fontsize=11.5)
        ax.grid(True, which="major", linestyle="--", alpha=0.35)
        ax.grid(True, which="minor", linestyle=":", alpha=0.15)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    if handles_by_label:
        labels = list(handles_by_label.keys())
        handles = [handles_by_label[lbl] for lbl in labels]
        fig.legend(
            handles,
            labels,
            loc="lower center",
            ncol=min(4, len(labels)),
            fontsize=8.0,
            frameon=True,
            facecolor="white",
            edgecolor="#DDDDDD",
            bbox_to_anchor=(0.5, 0.01),
        )

    fig.suptitle("Worst-Case Accuracy Frontier: Wall-Clock Time vs. Max Absolute Error", fontsize=13)
    fig.tight_layout(rect=[0.0, 0.14, 1.0, 0.94])

    saved: list[Path] = []
    for ext in ("png", "svg"):
        p = out_dir / f"pareto_max_err_panel.{ext}"
        fig.savefig(p, dpi=300 if ext == "png" else None)
        saved.append(p)
    plt.close(fig)
    return saved


def _plot_speedup_waterfall(
    results: dict[str, Any],
    out_dir: Path,
    plt: Any,
) -> list[Path]:
    datasets = results.get("datasets", {})
    ds_name = "base" if "base" in datasets else next(iter(datasets.keys()))
    ds_obj = datasets[ds_name]
    pts = ds_obj.get("measurements", [])
    include_extrap = bool(results.get("config", {}).get("include_extrapolated_waterfall", False))

    tols = ds_obj.get("time_to_tolerance_rms") or extract_time_to_tolerances(
        pts, TOLERANCE_LADDER, error_key="rms_error"
    )
    fits = ds_obj.get("convergence_orders_rms") or fit_convergence_orders(
        pts, error_key="rms_error", epsilon_floor=CONVERGENCE_EPSILON_FLOOR
    )

    fig, (ax_l, ax_r) = plt.subplots(1, 2, figsize=(14.0, 6.2))

    # Left panel: exact unextrapolated wall-clock time at RMS <= 1e-2 across progression.
    tol_1e2 = {r["variant_id"]: r for r in tols if abs(float(r["tolerance"]) - 1e-2) < 1e-12}
    left_rows: list[tuple[str, float, str]] = []
    for vid in WATERFALL_PROGRESSION:
        rec = tol_1e2.get(vid)
        if rec and rec.get("median_s") is not None and float(rec["median_s"]) > 0.0:
            left_rows.append((vid, float(rec["median_s"]) * 1000.0, f"N={rec['nsteps']}"))

    if left_rows:
        y_pos = np.arange(len(left_rows))
        vals = [r[1] for r in left_rows]
        colors = [VARIANT_STYLES.get(r[0], {}).get("color", "#0072B2") for r in left_rows]
        ax_l.barh(y_pos, vals, color=colors, edgecolor="#222222", linewidth=0.6, alpha=0.9)
        ax_l.set_xscale("log")
        ax_l.set_yticks(y_pos)
        ax_l.set_yticklabels([r[0] for r in left_rows], fontsize=8.5)
        ax_l.invert_yaxis()
        base_ms = vals[0]
        for i, (_, ms_val, n_tag) in enumerate(left_rows):
            sp = base_ms / ms_val if ms_val > 0.0 else 1.0
            ax_l.text(
                ms_val * 1.08,
                i,
                f"{ms_val:.2f} ms ({sp:,.1f}x, {n_tag})",
                va="center",
                fontsize=7.8,
            )
        ax_l.set_xlim(right=max(vals) * 8.0)
    else:
        ax_l.text(0.5, 0.5, "No variants reached RMS <= 1e-2 in grid", ha="center", va="center")

    ax_l.set_xlabel("Wall-Clock Time (ms, log scale)", fontsize=10)
    ax_l.set_title(f"Exact Unextrapolated Progression at RMS <= $0.01 ({ds_name})", fontsize=11)
    ax_l.grid(True, axis="x", which="major", linestyle="--", alpha=0.35)
    ax_l.spines["top"].set_visible(False)
    ax_l.spines["right"].set_visible(False)

    # Right panel: fixed-N (N=100/101) computational speedup OR extrapolated RMS <= 1e-4 panel.
    right_rows: list[tuple[str, float, bool, str]] = []
    if include_extrap:
        tol_1e4 = {r["variant_id"]: r for r in tols if abs(float(r["tolerance"]) - 1e-4) < 1e-12}
        for vid in WATERFALL_PROGRESSION:
            rec = tol_1e4.get(vid)
            if rec and rec.get("median_s") is not None and float(rec["median_s"]) > 0.0:
                right_rows.append((vid, float(rec["median_s"]) * 1000.0, False, f"N={rec['nsteps']}"))
            else:
                n_proj, t_proj = extrapolate_time_to_tolerance(fits.get(vid), 1e-4)
                if n_proj is not None and t_proj is not None:
                    right_rows.append(
                        (vid, float(t_proj) * 1000.0, True, f"extrap N~{int(round(n_proj)):,}")
                    )
        right_title = f"Tight Tolerance Comparison at RMS <= 1e-4 ({ds_name}, hatched = extrapolated)"
    else:
        # Fixed-N computational speedup at N=100 or N=101.
        by_var_n: dict[tuple[str, int], dict[str, Any]] = {
            (str(p["variant_id"]), int(p["nsteps"])): p
            for p in pts
            if p.get("status") == "ok" and p.get("median_s") is not None
        }
        for vid in WATERFALL_PROGRESSION:
            pt = by_var_n.get((vid, 100)) or by_var_n.get((vid, 101))
            if pt and float(pt["median_s"]) > 0.0:
                right_rows.append((vid, float(pt["median_s"]) * 1000.0, False, f"N={pt['nsteps']}"))
        right_title = f"Fixed-N Computational Throughput at N=100/101 ({ds_name})"

    if right_rows:
        y_pos = np.arange(len(right_rows))
        vals = [r[1] for r in right_rows]
        base_ms = vals[0]
        for i, (vid, ms_val, is_ext, tag) in enumerate(right_rows):
            col = VARIANT_STYLES.get(vid, {}).get("color", "#0072B2")
            ax_r.barh(
                i,
                ms_val,
                color=col,
                edgecolor="#222222",
                linewidth=0.6,
                alpha=0.55 if is_ext else 0.9,
                hatch="///" if is_ext else None,
            )
            sp = base_ms / ms_val if ms_val > 0.0 else 1.0
            ax_r.text(
                ms_val * 1.08,
                i,
                f"{ms_val:.2f} ms ({sp:,.1f}x, {tag})",
                va="center",
                fontsize=7.8,
            )
        ax_r.set_xscale("log")
        ax_r.set_yticks(y_pos)
        ax_r.set_yticklabels([r[0] for r in right_rows], fontsize=8.5)
        ax_r.invert_yaxis()
        ax_r.set_xlim(right=max(vals) * 9.0)
    else:
        ax_r.text(0.5, 0.5, "No matching fixed-N measurements", ha="center", va="center")

    ax_r.set_xlabel("Wall-Clock Time (ms, log scale)", fontsize=10)
    ax_r.set_title(right_title, fontsize=11)
    ax_r.grid(True, axis="x", which="major", linestyle="--", alpha=0.35)
    ax_r.spines["top"].set_visible(False)
    ax_r.spines["right"].set_visible(False)

    fig.suptitle("Speedup Attribution Waterfall Across Optimization Stages (v01 to v09)", fontsize=13)
    fig.tight_layout(rect=[0.0, 0.02, 1.0, 0.94])

    saved: list[Path] = []
    for ext in ("png", "svg"):
        p = out_dir / f"speedup_waterfall.{ext}"
        fig.savefig(p, dpi=300 if ext == "png" else None)
        saved.append(p)
    plt.close(fig)
    return saved


def generate_pareto_plots(results: dict[str, Any], out_dir: Path) -> list[Path]:
    """Render all 4 publication-quality Pareto and waterfall figures (PNG + SVG)."""
    import matplotlib

    matplotlib.use("Agg")
    from matplotlib import patheffects
    import matplotlib.pyplot as plt

    out_dir.mkdir(parents=True, exist_ok=True)
    _ensure_derived_analytics(results)
    meta = results.get("metadata", {})
    datasets = results.get("datasets", {})

    saved: list[Path] = []
    for ds_name in ("base", "high_div"):
        if ds_name in datasets:
            saved.extend(
                _plot_single_pareto_rms(ds_name, datasets[ds_name], meta, out_dir, plt, patheffects)
            )
    if datasets:
        saved.extend(_plot_max_err_panel(results, out_dir, plt, patheffects))
        saved.extend(_plot_speedup_waterfall(results, out_dir, plt))
    return saved


# ---------------------------------------------------------------------------
# Publication Markdown Report Generation
# ---------------------------------------------------------------------------


def generate_markdown_report(results: dict[str, Any], out_path: Path) -> Path:
    """Emit pareto_summary.md with hardware metadata, tables, and numerical audit."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    _ensure_derived_analytics(results)

    meta = results.get("metadata", {})
    cfg = results.get("config", {})
    datasets = results.get("datasets", {})

    lines: list[str] = []
    lines.append("# Step 9 Final Pareto Benchmark Summary")
    lines.append("")
    lines.append("## 1. Environment, Provenance, and Reference Oracle")
    lines.append("")
    lines.append("| Field | Value |")
    lines.append("| :--- | :--- |")
    lines.append(f"| Timestamp (UTC) | {meta.get('timestamp_utc', 'unknown')} |")
    lines.append(f"| CPU Model | {meta.get('cpu_model', 'unknown')} |")
    lines.append(f"| Logical Cores | {meta.get('logical_cores', 'unknown')} |")
    lines.append(f"| OpenMP Threads (Parallel) | {meta.get('openmp_threads_requested', 'unknown')} |")
    lines.append(f"| Platform | {meta.get('platform', 'unknown')} |")
    lines.append(f"| Python / NumPy / Cython | {meta.get('python_version', '?')} / {meta.get('numpy_version', '?')} / {meta.get('cython_version', '?')} |")
    lines.append(f"| Compiler | {meta.get('gcc_version', 'unknown')} |")
    lines.append(
        "| Reference Oracle | Step 2 lattice-independent Quadratic-Graded Rannacher Crank-Nicolson + "
        "Brennan-Schwartz PDE + Richardson primary oracle (RMS <= 2e-6) |"
    )
    lines.append(f"| Convergence Noise Floor | `epsilon_floor = {CONVERGENCE_EPSILON_FLOOR:g}` |")
    lines.append("| Canonical LR+Richardson Half-Step | `N_half = ((N - 2) // 2) | 1` |")
    lines.append(f"| Quick Mode | {meta.get('quick_mode', False)} |")
    lines.append("")

    # Dataset checksums table
    lines.append("### Datasets")
    lines.append("")
    lines.append("| Dataset | Title | Contracts (M) | Calls | Puts | Median Spot | SHA256 (prefix) |")
    lines.append("| :--- | :--- | ---: | ---: | ---: | ---: | :--- |")
    for ds_name, ds_obj in datasets.items():
        sha = str(ds_obj.get("sha256", ""))[:16] or "--"
        lines.append(
            f"| `{ds_name}` | {ds_obj.get('title', ds_name)} | {ds_obj.get('n_contracts', 0):,} | "
            f"{ds_obj.get('n_calls', 0):,} | {ds_obj.get('n_puts', 0):,} | "
            f"${_format_num(ds_obj.get('median_spot'), '{:.2f}')} | `{sha}` |"
        )
    lines.append("")

    # Section 2: Exact Time-to-Tolerance Tables (RMS and Max Abs Error)
    lines.append("## 2. Exact Time-to-Tolerance Tables (Unextrapolated)")
    lines.append("")
    for ds_name, ds_obj in datasets.items():
        lines.append(f"### 2.{1 if ds_name == 'base' else 2} {ds_obj.get('title', ds_name)} (RMS Error)")
        lines.append("")
        tols = ds_obj.get("time_to_tolerance_rms", [])
        by_var: dict[str, dict[float, dict[str, Any]]] = {}
        for r in tols:
            by_var.setdefault(str(r["variant_id"]), {})[float(r["tolerance"])] = r
        lines.append("| Variant | RMS <= 1e-2 | RMS <= 1e-3 | RMS <= 1e-4 | RMS <= 1e-5 |")
        lines.append("| :--- | :--- | :--- | :--- | :--- |")
        for vid in sorted(by_var.keys(), key=_variant_order_key):
            cells = []
            for tau in TOLERANCE_LADDER:
                rec = by_var[vid].get(tau)
                if not rec or rec.get("status") == "not_reached_in_grid":
                    cells.append("not_reached_in_grid")
                else:
                    tag = " [min N]" if rec["status"] == "achieved_at_min_n" else (
                        " [scaled]" if rec["status"] == "achieved_scaled_from_100" else ""
                    )
                    cells.append(f"{_format_ms(rec['median_s'])} (N={rec['nsteps']}){tag}")
            lines.append(f"| `{vid}` | " + " | ".join(cells) + " |")
        lines.append("")

    # Section 3: Fixed-N Computational Speedup Table
    lines.append("## 3. Fixed-N Computational Speedup (N = 100/101 and N = 500/501)")
    lines.append("")
    for ds_name, ds_obj in datasets.items():
        lines.append(f"### {ds_obj.get('title', ds_name)}")
        lines.append("")
        pts = [p for p in ds_obj.get("measurements", []) if p.get("status") == "ok"]
        by_vn = {(str(p["variant_id"]), int(p["nsteps"])): p for p in pts}
        v01_100 = by_vn.get(("v01_crr_pure_python", 100))
        v01_500 = by_vn.get(("v01_crr_pure_python", 500))
        vids = sorted({str(p["variant_id"]) for p in pts}, key=_variant_order_key)
        lines.append("| Variant | N=100/101 Time | Speedup vs v01 | RMS @ 100/101 | N=500/501 Time | Speedup vs v01 | RMS @ 500/501 |")
        lines.append("| :--- | ---: | ---: | ---: | ---: | ---: | ---: |")
        for vid in vids:
            p100 = by_vn.get((vid, 100)) or by_vn.get((vid, 101))
            p500 = by_vn.get((vid, 500)) or by_vn.get((vid, 501))
            t100 = p100.get("median_s") if p100 else None
            t500 = p500.get("median_s") if p500 else None
            sp100 = (
                f"{float(v01_100['median_s']) / float(t100):,.1f}x"
                if (v01_100 and v01_100.get("median_s") and t100 and float(t100) > 0.0)
                else "--"
            )
            sp500 = (
                f"{float(v01_500['median_s']) / float(t500):,.1f}x"
                if (v01_500 and v01_500.get("median_s") and t500 and float(t500) > 0.0)
                else "--"
            )
            lines.append(
                f"| `{vid}` | {_format_ms(t100)} | {sp100} | {_format_err(p100.get('rms_error') if p100 else None)} | "
                f"{_format_ms(t500)} | {sp500} | {_format_err(p500.get('rms_error') if p500 else None)} |"
            )
        lines.append("")

    # Section 4: Exact RMS <= 1e-2 Waterfall + Optional Extrapolated Tight-Tolerance Comparison
    lines.append("## 4. Speedup Attribution Waterfall")
    lines.append("")
    if "base" in datasets:
        base_obj = datasets["base"]
        tols = base_obj.get("time_to_tolerance_rms", [])
        tol_1e2 = {r["variant_id"]: r for r in tols if abs(float(r["tolerance"]) - 1e-2) < 1e-12}
        v01_t = (tol_1e2.get("v01_crr_pure_python") or {}).get("median_s")
        lines.append("### Exact Unextrapolated Progression at RMS <= $0.01 (Base Chain)")
        lines.append("")
        lines.append("| Variant | N* | Wall-Clock Time | Latency (us/opt) | Throughput (opts/s) | Cumulative Speedup vs v01 | Status |")
        lines.append("| :--- | ---: | ---: | ---: | ---: | ---: | :--- |")
        for vid in WATERFALL_PROGRESSION:
            rec = tol_1e2.get(vid)
            if not rec:
                continue
            t = rec.get("median_s")
            sp = f"{float(v01_t) / float(t):,.1f}x" if (v01_t and t and float(t) > 0.0) else "--"
            lines.append(
                f"| `{vid}` | {rec['nsteps'] if rec['nsteps'] is not None else '--'} | "
                f"{_format_ms(t)} | {_format_num(rec.get('latency_us'), '{:.2f}')} | "
                f"{_format_num(rec.get('throughput'), '{:,.0f}')} | {sp} | {rec['status']} |"
            )
        lines.append("")

        if cfg.get("include_extrapolated_waterfall"):
            lines.append("### Optional Extrapolated Tight-Tolerance Comparison (RMS <= 1e-4, Base Chain)")
            lines.append("")
            lines.append("| Variant | N* or N_proj | Time (ms) | Basis |")
            lines.append("| :--- | ---: | ---: | :--- |")
            tol_1e4 = {r["variant_id"]: r for r in tols if abs(float(r["tolerance"]) - 1e-4) < 1e-12}
            fits = base_obj.get("convergence_orders_rms", {})
            for vid in WATERFALL_PROGRESSION:
                rec = tol_1e4.get(vid)
                if rec and rec.get("median_s") is not None:
                    lines.append(
                        f"| `{vid}` | {rec['nsteps']} | {float(rec['median_s']) * 1000.0:.2f} | exact_in_grid |"
                    )
                else:
                    n_proj, t_proj = extrapolate_time_to_tolerance(fits.get(vid), 1e-4)
                    if n_proj is not None and t_proj is not None:
                        lines.append(
                            f"| `{vid}` | ~{int(round(n_proj)):,} | {t_proj * 1000.0:.2f} | extrapolated |"
                        )
            lines.append("")

    # Section 5: Empirical Convergence Orders & Plain LR vs LR+BBS Variance-Deficit Finding
    lines.append("## 5. Empirical Convergence Orders and American Free-Boundary Analysis")
    lines.append("")
    lines.append(
        "American options exhibit a smooth O(1/N) discrete early-exercise free-boundary term that "
        "limits non-extrapolated trees (plain CRR, Tian, and plain Leisen-Reimer) to asymptotic "
        "order alpha around 1.0 to 1.5 at high N, even though smooth trees remove CRR sawtooth "
        "oscillation and carry a much smaller leading constant. Richardson extrapolation "
        "(`v04b_crr_bbsr`, `v06b_lr_richardson`, `v07_lr_richardson_pruned`, "
        "`v09_parallel_lr_richardson`, pairing odd N with canonical `N_half = ((N - 2) // 2) | 1`) "
        "cancels this leading O(1/N) term to reach alpha around 1.5 to 2.0."
    )
    lines.append("")
    lines.append(
        "**Plain LR vs. LR + BBS Variance-Deficit Finding:** Peizer-Pratt Method 2 sets per-step "
        "log-variance to approximately `(1 - 1/(2N)) * sigma^2 * dt` to cancel the terminal "
        "hockey-stick discretization error at step N. Replacing layer N with smooth Black-Scholes "
        "at step N-1 (`use_bbs=True` ablations: `v06_lr_bbs`, `v07_lr_bbs_pruned`, "
        "`v09_parallel_lr_bbs`) leaves that `-1/(2N)` variance deficit uncancelled, degrading SPY "
        "American RMS error by 2.2x to 3.8x relative to plain LR (`use_bbs=False`). Plain LR is "
        "therefore the primary Step 9 path (`v06_lr`, `v07_lr_pruned`, `v09_parallel_lr_1t`, "
        "`v09_parallel_lr`)."
    )
    lines.append("")

    for ds_name, ds_obj in datasets.items():
        lines.append(f"### Empirical Convergence Fit ({ds_obj.get('title', ds_name)})")
        lines.append("")
        fits = ds_obj.get("convergence_orders_rms", {})
        lines.append("| Variant | alpha | Leading Constant C | R^2 | Points > 1e-5 | CRR Upper Hull |")
        lines.append("| :--- | ---: | ---: | ---: | ---: | :--- |")
        for vid in sorted(fits.keys(), key=_variant_order_key):
            f = fits[vid]
            lines.append(
                f"| `{vid}` | {_format_num(f.get('alpha'), '{:.3f}')} | "
                f"{_format_err(f.get('C'))} | {_format_num(f.get('r2'), '{:.4f}')} | "
                f"{f.get('n_points', 0)} | {'yes' if f.get('used_envelope') else 'no'} |"
            )
        lines.append("")

    # Section 6: Multi-Core OpenMP Thread Scaling Diagnostic
    scaling = results.get("thread_scaling", [])
    if scaling:
        lines.append("## 6. Multi-Core OpenMP Scaling Diagnostic (`v09_parallel_lr`)")
        lines.append("")
        lines.append("| Dataset | N | Threads | Median Time | Throughput (opts/s) | Speedup vs 1T | Efficiency (%) |")
        lines.append("| :--- | ---: | ---: | ---: | ---: | ---: | ---: |")
        for row in scaling:
            lines.append(
                f"| `{row['dataset']}` | {row['nsteps']} | {row['threads']} | "
                f"{_format_ms(row.get('median_s'))} | {_format_num(row.get('throughput'), '{:,.0f}')} | "
                f"{_format_num(row.get('speedup_vs_1t'), '{:.2f}')}x | "
                f"{_format_num(row.get('efficiency_pct'), '{:.1f}')}% |"
            )
        lines.append("")

    # Section 7: Call vs. Put Early-Exercise Breakdown (especially q=0.050)
    lines.append("## 7. Call vs. Put Early-Exercise Breakdown")
    lines.append("")
    for ds_name, ds_obj in datasets.items():
        lines.append(f"### {ds_obj.get('title', ds_name)}")
        lines.append("")
        pts = [p for p in ds_obj.get("measurements", []) if p.get("status") == "ok"]
        by_v: dict[str, dict[str, Any]] = {}
        for p in pts:
            vid = str(p["variant_id"])
            if vid not in by_v or int(p["nsteps"]) > int(by_v[vid]["nsteps"]):
                by_v[vid] = p
        lines.append("| Variant | Max N Tested | Call RMS | Call Max Abs | Put RMS | Put Max Abs | Filtered MAPE |")
        lines.append("| :--- | ---: | ---: | ---: | ---: | ---: | ---: |")
        for vid in sorted(by_v.keys(), key=_variant_order_key):
            p = by_v[vid]
            m = p.get("metrics") or {}
            c = m.get("calls") or {}
            pu = m.get("puts") or {}
            fmape = m.get("filtered_mape")
            fmape_str = f"{float(fmape) * 100.0:.4f}%" if (fmape is not None and math.isfinite(float(fmape))) else "--"
            lines.append(
                f"| `{vid}` | {p['nsteps']} | {_format_err(c.get('rms_error'))} | "
                f"{_format_err(c.get('max_abs_error'))} | {_format_err(pu.get('rms_error'))} | "
                f"{_format_err(pu.get('max_abs_error'))} | {fmape_str} |"
            )
        lines.append("")

    # Section 8: Numerical Edge-Case & Fallback Audit
    lines.append("## 8. Numerical Edge-Case and Fallback Audit")
    lines.append("")
    lines.append(
        "Every evaluated batch enforces finiteness, non-negativity (`>= -1e-12`), lower "
        "no-arbitrage (`>= intrinsic - 1e-9`), and upper no-arbitrage (`call <= S + 1e-9`, "
        "`put <= K + 1e-9`). Boundary-pruned `v07` uses exact unpruned fallback within its own "
        "tree model (reporting `unpruned_fallback_count` via `batch_pruning_stats`), while `v09` "
        "uses Tian / Tian+BBS fallback on Peizer-Pratt-saturated extreme rows."
    )
    lines.append("")
    lines.append("| Dataset | Total Cells | OK | Failed | Budget Exceeded | Total NaN/Inf | IQR/Med < 10% (>=5ms) |")
    lines.append("| :--- | ---: | ---: | ---: | ---: | ---: | ---: |")
    for ds_name, ds_obj in datasets.items():
        pts = ds_obj.get("measurements", [])
        n_ok = sum(1 for p in pts if p.get("status") == "ok")
        n_fail = sum(1 for p in pts if p.get("status") == "failed")
        n_bgt = sum(1 for p in pts if p.get("status") == "budget_exceeded")
        n_nan = sum(int(p.get("n_nan_or_inf") or 0) for p in pts)
        ge_5ms = [p for p in pts if p.get("status") == "ok" and p.get("median_s") and float(p["median_s"]) >= 5e-3]
        stable = sum(
            1
            for p in ge_5ms
            if p.get("iqr_s") is not None and (float(p["iqr_s"]) / float(p["median_s"])) < 0.10
        )
        stab_str = f"{stable}/{len(ge_5ms)} ({100.0 * stable / len(ge_5ms):.1f}%)" if ge_5ms else "--"
        lines.append(
            f"| `{ds_name}` | {len(pts)} | {n_ok} | {n_fail} | {n_bgt} | {n_nan} | {stab_str} |"
        )
    lines.append("")

    report_text = "\n".join(lines)
    out_path.write_text(report_text, encoding="utf-8")
    return out_path


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Step 9: Final Pareto Benchmark Harness (Wall-Clock Time vs. Error)."
    )
    parser.add_argument(
        "command",
        choices=("bench", "report", "all"),
        help="Subcommand: 'bench' runs sweep, 'report' renders from JSON, 'all' runs both.",
    )
    parser.add_argument(
        "--datasets",
        nargs="+",
        choices=("base", "high_div"),
        default=["base", "high_div"],
        help="Datasets to benchmark (default: base high_div).",
    )
    parser.add_argument(
        "--variants",
        nargs="+",
        default=["all"],
        help="'all' or explicit list of variant IDs to benchmark.",
    )
    parser.add_argument(
        "--quick",
        action="store_true",
        help="Smoke mode on stratified_100 subsets with reduced step grids.",
    )
    parser.add_argument(
        "--repeats",
        type=int,
        default=5,
        help="Minimum timed repetitions per cell (default: 5).",
    )
    parser.add_argument(
        "--threads",
        type=int,
        default=min(22, os.cpu_count() or 1),
        help="Explicit OpenMP thread count for parallel v08/v09 variants.",
    )
    parser.add_argument(
        "--max-point-seconds",
        type=float,
        default=15.0,
        help="Warmup time budget cutoff per cell in seconds (default: 15.0).",
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=DEFAULT_DATA_DIR,
        help="Directory containing benchmark Parquet files.",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=None,
        help="Output directory (must resolve strictly outside faster-binomial-trees/).",
    )
    parser.add_argument(
        "--in-json",
        type=Path,
        default=None,
        help="Input JSON path for the 'report' subcommand.",
    )
    parser.add_argument(
        "--include-orig",
        action="store_true",
        help="Include v00_crr_orig_py and v00_crr_orig_so homework baselines.",
    )
    parser.add_argument(
        "--include-1d-numpy",
        action="store_true",
        help="Include v02a_crr_numpy_1d alongside 2D v02_crr_numpy_batch.",
    )
    parser.add_argument(
        "--include-lr-bbs-ablation",
        action="store_true",
        help="Also benchmark v09_parallel_lr_bbs (use_bbs=True) ablation.",
    )
    parser.add_argument(
        "--include-extrapolated-waterfall",
        action="store_true",
        help="Add hatched extrapolated tight-tolerance (1e-4) panel in waterfall chart/report.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    out_dir = resolve_safe_out_dir(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    results: dict[str, Any] | None = None
    if args.command in ("bench", "all"):
        results = run_benchmark_sweep(
            datasets=args.datasets,
            variant_filter=args.variants,
            quick=args.quick,
            repeats=args.repeats,
            threads=args.threads,
            max_point_seconds=args.max_point_seconds,
            data_dir=args.data_dir,
            out_dir=out_dir,
            include_orig=args.include_orig,
            include_1d_numpy=args.include_1d_numpy,
            include_lr_bbs_ablation=args.include_lr_bbs_ablation,
            include_extrapolated_waterfall=args.include_extrapolated_waterfall,
        )

    if args.command in ("report", "all"):
        if results is None:
            in_json = args.in_json if args.in_json is not None else (out_dir / "pareto_raw_results.json")
            with Path(in_json).open("r", encoding="utf-8") as fh:
                results = json.load(fh)
        if args.include_extrapolated_waterfall:
            results.setdefault("config", {})["include_extrapolated_waterfall"] = True
        md_path = generate_markdown_report(results, out_dir / "pareto_summary.md")
        plot_paths = generate_pareto_plots(results, out_dir)
        print(f"[REPORT] Wrote {md_path} and {len(plot_paths)} plot files in {out_dir}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
