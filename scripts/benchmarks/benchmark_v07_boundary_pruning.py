"""Step 7 benchmark: Early Exercise Boundary Tracking Inside Compiled Loop.

Measures the isolated constant-factor speedup of 3-zone boundary-tracked
backward induction (v07_boundary_pruning) on a single CPU core across both
full 8,169-option SPY chains (benchmark_chain.parquet with q=0.013 and
benchmark_chain_high_div.parquet with q=0.050), plus optional 100-option
stratified subsets (--subset):

  - Experiment 1: Fixed-N speedup ladder (N in {51, 101, 201, 501, 1001})
    comparing use_pruning=True vs use_pruning=False (and imported v03, v04,
    v05, v06 modules when available) across crr, crr_bbs, tian, tian_bbs,
    lr, lr_richardson, and lr_bbs, plus pruning telemetry and max |diff|.
  - Experiment 2: Time-to-target-accuracy (RMS <= 1e-4 vs frozen Step 2
    ref_price) across odd N in {25, 51, 75, 101, 151, 201, 301, 501, 1001}.
"""

import os

# Pin BLAS/OpenMP threads to 1 before importing NumPy (single-threaded Step 7).
for _env_var in (
    "OPENBLAS_NUM_THREADS",
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "BLIS_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
):
    os.environ.setdefault(_env_var, "1")

import argparse
import gc
import importlib
import json
from pathlib import Path
import statistics
import sys
import time
from typing import Callable

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent.parent
PROC_DIR = ROOT.parent / "data" / "processed"

FULL_DATASETS = [
    ("benchmark_chain", PROC_DIR / "benchmark_chain.parquet"),
    ("benchmark_chain_high_div", PROC_DIR / "benchmark_chain_high_div.parquet"),
]
SUBSET_DATASETS = [
    ("stratified_100_chain", PROC_DIR / "stratified_100_chain.parquet"),
    ("stratified_100_high_div", PROC_DIR / "stratified_100_high_div.parquet"),
]

ALL_MODELS = (
    "crr",
    "crr_bbs",
    "tian",
    "tian_bbs",
    "lr",
    "lr_richardson",
    "lr_bbs",
)
FIXED_N_LADDER = (51, 101, 201, 501, 1001)
ACCURACY_N_LADDER = (25, 51, 75, 101, 151, 201, 301, 501, 1001)
DOLLAR_TOLS = (1e-2, 1e-3, 1e-4)

sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'engines'))
from scripts.data.accuracy_metrics import compute_error_metrics  # noqa: E402
import v07_boundary_pruning as v07  # noqa: E402


def _try_import(mod_name: str):
    try:
        return importlib.import_module(mod_name)
    except Exception:
        return None


def prepare_arrays(df: pd.DataFrame) -> tuple:
    """Pre-coerce contiguous NumPy arrays (int8 / float64) outside timed loops."""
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


def discover_external_baselines() -> dict[str, tuple[str, Callable[[tuple, int], np.ndarray]]]:
    """Discover compiled upstream baselines (v03..v06) for side-by-side reference."""
    baselines: dict[str, tuple[str, Callable[[tuple, int], np.ndarray]]] = {}

    v03 = _try_import("v03_crr_compiled")
    if v03 is not None and hasattr(v03, "price_batch_compiled"):
        baselines["crr"] = (
            "v03_crr_compiled",
            lambda a, n, f=v03.price_batch_compiled: np.asarray(
                f(*a, nsteps=n, exercise="american"), dtype=np.float64
            ),
        )

    v04 = _try_import("v04_crr_bbs")
    if v04 is not None and hasattr(v04, "price_batch_crr_bbs"):
        baselines["crr_bbs"] = (
            "v04_crr_bbs",
            lambda a, n, f=v04.price_batch_crr_bbs: np.asarray(
                f(*a, nsteps=n, exercise="american"), dtype=np.float64
            ),
        )

    v05 = _try_import("v05_tian")
    if v05 is not None and hasattr(v05, "price_batch_tian"):
        baselines["tian"] = (
            "v05_tian",
            lambda a, n, f=v05.price_batch_tian: np.asarray(
                f(*a, nsteps=n, exercise="american", use_bbs=False), dtype=np.float64
            ),
        )
        baselines["tian_bbs"] = (
            "v05_tian_bbs",
            lambda a, n, f=v05.price_batch_tian: np.asarray(
                f(*a, nsteps=n, exercise="american", use_bbs=True), dtype=np.float64
            ),
        )

    v06 = _try_import("v06_leisen_reimer_bbs")
    if v06 is not None and hasattr(v06, "price_batch_lr"):
        baselines["lr"] = (
            "v06_lr",
            lambda a, n, f=v06.price_batch_lr: np.asarray(
                f(*a, nsteps=n, exercise="american", use_bbs=False), dtype=np.float64
            ),
        )
        baselines["lr_richardson"] = (
            "v06_lr_richardson",
            lambda a, n, f=v06.price_batch_lr_richardson: np.asarray(
                f(*a, nsteps=n, exercise="american"), dtype=np.float64
            ),
        )
        baselines["lr_bbs"] = (
            "v06_lr_bbs",
            lambda a, n, f=v06.price_batch_lr_bbs: np.asarray(
                f(*a, nsteps=n, exercise="american"), dtype=np.float64
            ),
        )

    return baselines


def make_v07_runner(model: str, use_pruning: bool) -> Callable[[tuple, int], np.ndarray]:
    """Return a batch callable for the requested v07 model and pruning mode."""
    return lambda a, n, m=model, p=use_pruning: v07.price_batch_pruned(
        *a, nsteps=n, model=m, exercise="american", use_pruning=p
    )


def time_median(
    runner: Callable[[tuple, int], np.ndarray],
    arrays: tuple,
    nsteps: int,
    repeats: int = 5,
) -> tuple[float, np.ndarray]:
    """Perform 1 untimed warmup call followed by median over timed repetitions."""
    _ = runner(arrays, nsteps)

    times: list[float] = []
    out = None
    was_gc = gc.isenabled()
    gc.disable()
    try:
        for _ in range(repeats):
            t0 = time.perf_counter()
            out = runner(arrays, nsteps)
            times.append(time.perf_counter() - t0)
    finally:
        if was_gc:
            gc.enable()

    assert out is not None
    return statistics.median(times), out


def compute_stats_for_model(model: str, arrays: tuple, nsteps: int) -> dict | None:
    """Compute exact pruning telemetry for the underlying lattice model."""
    mapping = {
        "crr": ("crr", False),
        "crr_bbs": ("crr", True),
        "tian": ("tian", False),
        "tian_bbs": ("tian", True),
        "lr": ("lr", False),
        "lr_bbs": ("lr", True),
    }
    if model in mapping:
        base_model, use_bbs = mapping[model]
        return v07.batch_pruning_stats(
            *arrays, nsteps=nsteps, model=base_model, use_bbs=use_bbs
        )
    if model == "lr_richardson":
        n_half = ((nsteps - 2) // 2) | 1
        s_hi = v07.batch_pruning_stats(*arrays, nsteps=nsteps, model="lr", use_bbs=False)
        s_lo = v07.batch_pruning_stats(*arrays, nsteps=n_half, model="lr", use_bbs=False)
        total_nodes = s_hi["total_nodes"] + s_lo["total_nodes"]
        cont_evals = s_hi["cont_evals"] + s_lo["cont_evals"]
        intr_evals = s_hi["intr_evals"] + s_lo["intr_evals"]
        deep_ex_skipped = s_hi["deep_ex_skipped"] + s_lo["deep_ex_skipped"]
        euro_tail_nodes = s_hi["euro_tail_nodes"] + s_lo["euro_tail_nodes"]
        return {
            "total_nodes": total_nodes,
            "cont_evals": cont_evals,
            "intr_evals": intr_evals,
            "deep_ex_skipped": deep_ex_skipped,
            "euro_tail_nodes": euro_tail_nodes,
            "cont_skip_pct": 100.0 * deep_ex_skipped / total_nodes if total_nodes > 0 else 0.0,
            "intr_skip_pct": (
                100.0 * (total_nodes - intr_evals) / total_nodes if total_nodes > 0 else 0.0
            ),
            "unpruned_fallback_count": (
                s_hi["unpruned_fallback_count"] + s_lo["unpruned_fallback_count"]
            ),
        }
    return None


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


def run_experiment_1(
    ds_label: str,
    arrays: tuple,
    models: list[str],
    n_ladder: list[int],
    repeats: int,
    ext_baselines: dict,
) -> list[dict]:
    """Experiment 1: Fixed-N speedup ladder (pruned vs unpruned + upstream baselines)."""
    n_opts = len(arrays[1])
    print(f"\n  [Experiment 1: Fixed-N Speedup Ladder on {ds_label} ({n_opts:,} contracts)]")
    print(
        f"  {'Model':14s} | {'N':>4s} | {'Unpruned ms':>11s} | {'Pruned ms':>10s} | "
        f"{'us/opt':>7s} | {'Speedup':>7s} | {'Max|Diff|':>9s} | "
        f"{'ContSkip%':>9s} | {'IntrSkip%':>9s} | {'FB':>4s}"
    )
    print("  " + "-" * 107)

    rows: list[dict] = []
    for model in models:
        run_unpruned = make_v07_runner(model, use_pruning=False)
        run_pruned = make_v07_runner(model, use_pruning=True)
        ext_entry = ext_baselines.get(model)

        for nsteps in n_ladder:
            t_unpruned, p_unpruned = time_median(run_unpruned, arrays, nsteps, repeats=repeats)
            t_pruned, p_pruned = time_median(run_pruned, arrays, nsteps, repeats=repeats)
            max_diff = float(np.max(np.abs(p_pruned - p_unpruned)))
            if max_diff != 0.0:
                raise RuntimeError(
                    f"Parity failure on {ds_label} {model} N={nsteps}: max_diff={max_diff:.3e}"
                )

            stats = compute_stats_for_model(model, arrays, nsteps)
            cont_skip_pct = stats["cont_skip_pct"] if stats else float("nan")
            intr_skip_pct = stats["intr_skip_pct"] if stats else float("nan")
            fb_count = stats["unpruned_fallback_count"] if stats else 0

            speedup = t_unpruned / t_pruned if t_pruned > 0.0 else float("nan")
            us_per_opt = 1e6 * t_pruned / n_opts
            opts_per_s = n_opts / t_pruned

            ext_info = None
            if ext_entry is not None:
                ext_label, ext_runner = ext_entry
                t_ext, p_ext = time_median(ext_runner, arrays, nsteps, repeats=repeats)
                ext_info = {
                    "module": ext_label,
                    "elapsed_ms": 1e3 * t_ext,
                    "speedup_vs_ext": t_ext / t_pruned if t_pruned > 0.0 else float("nan"),
                    "max_abs_diff_vs_ext": float(np.max(np.abs(p_pruned - p_ext))),
                }

            print(
                f"  {model:14s} | {nsteps:4d} | {1e3 * t_unpruned:11.3f} | "
                f"{1e3 * t_pruned:10.3f} | {us_per_opt:7.2f} | {speedup:6.2f}x | "
                f"{max_diff:9.2e} | {cont_skip_pct:8.2f}% | {intr_skip_pct:8.2f}% | "
                f"{fb_count:4d}"
            )

            rows.append(
                {
                    "model": model,
                    "nsteps": nsteps,
                    "unpruned_elapsed_ms": 1e3 * t_unpruned,
                    "pruned_elapsed_ms": 1e3 * t_pruned,
                    "us_per_opt": us_per_opt,
                    "opts_per_s": opts_per_s,
                    "speedup_vs_unpruned": speedup,
                    "max_abs_diff": max_diff,
                    "cont_skip_pct": cont_skip_pct,
                    "intr_skip_pct": intr_skip_pct,
                    "unpruned_fallback_count": fb_count,
                    "external_baseline": ext_info,
                }
            )
    return rows


def run_experiment_2(
    ds_label: str,
    arrays: tuple,
    ref_prices: np.ndarray,
    models: list[str],
    n_ladder: list[int],
    repeats: int,
) -> dict:
    """Experiment 2: Time-to-target-accuracy (RMS <= 1e-4 vs Step 2 ref_price)."""
    n_opts = len(arrays[1])
    callput = arrays[0]
    print(f"\n  [Experiment 2: Time-to-Target-Accuracy on {ds_label} ({n_opts:,} contracts)]")

    results: dict[str, dict] = {}
    for model in models:
        model_out: dict[str, dict] = {}
        for mode_label, use_pruning in (("unpruned", False), ("pruned", True)):
            runner = make_v07_runner(model, use_pruning=use_pruning)
            records: list[dict] = []
            for nsteps in n_ladder:
                elapsed_s, prices = time_median(runner, arrays, nsteps, repeats=repeats)
                metrics = compute_error_metrics(prices, ref_prices, callput=callput)
                if metrics["n_nan_or_inf"] != 0:
                    raise RuntimeError(
                        f"{model} ({mode_label}) N={nsteps} produced NaN/Inf prices"
                    )
                records.append(
                    {
                        "nsteps": nsteps,
                        "elapsed_ms": 1e3 * elapsed_s,
                        "us_per_opt": 1e6 * elapsed_s / n_opts,
                        "opts_per_s": n_opts / elapsed_s,
                        "rms_error": float(metrics["rms_error"]),
                        "max_abs_error": float(metrics["max_abs_error"]),
                        "mae": float(metrics["mae"]),
                    }
                )
            crossings = score_crossings(records, "rms_error", DOLLAR_TOLS)
            model_out[mode_label] = {
                "records": records,
                "dollar_crossings": crossings,
            }

        c_unp = model_out["unpruned"]["dollar_crossings"].get("1e-04", {})
        c_prn = model_out["pruned"]["dollar_crossings"].get("1e-04", {})
        if c_prn.get("status") == "reached":
            t_prn = c_prn["t_star_ms"]
            t_unp = c_unp.get("t_star_ms")
            sp = (t_unp / t_prn) if (t_unp and t_prn > 0) else float("nan")
            print(
                f"  {model:14s} (RMS <= 1e-4): N*={c_prn['n_star']:4d} | "
                f"unpruned={t_unp:8.3f} ms | pruned={t_prn:8.3f} ms "
                f"({c_prn['us_per_opt']:6.2f} us/opt) | speedup={sp:5.2f}x"
            )
        else:
            print(
                f"  {model:14s} (RMS <= 1e-4): not_reached_in_grid "
                f"(at N_max={c_prn.get('n_max')}, err={c_prn.get('achieved_err_at_n_max', float('nan')):.3e})"
            )

        results[model] = model_out
    return results


def benchmark_dataset(
    ds_label: str,
    parquet_path: Path,
    models: list[str],
    fixed_n_ladder: list[int],
    acc_n_ladder: list[int],
    repeats: int,
    run_exp2: bool,
    ext_baselines: dict,
) -> dict:
    df = pd.read_parquet(parquet_path)
    arrays = prepare_arrays(df)
    print(f"\n=== Dataset: {ds_label} ({len(df):,} contracts, q={float(df['q'].iloc[0]):.3f}) ===")

    exp1 = run_experiment_1(
        ds_label=ds_label,
        arrays=arrays,
        models=models,
        n_ladder=fixed_n_ladder,
        repeats=repeats,
        ext_baselines=ext_baselines,
    )

    exp2 = None
    if run_exp2:
        if "ref_price" not in df.columns:
            print(f"  WARNING: {parquet_path} has no 'ref_price' column; skipping Experiment 2.")
        else:
            ref_prices = df["ref_price"].to_numpy(dtype=np.float64)
            exp2 = run_experiment_2(
                ds_label=ds_label,
                arrays=arrays,
                ref_prices=ref_prices,
                models=models,
                n_ladder=acc_n_ladder,
                repeats=repeats,
            )

    return {
        "dataset": ds_label,
        "contracts": len(df),
        "q": float(df["q"].iloc[0]),
        "experiment_1_fixed_n": exp1,
        "experiment_2_accuracy": exp2,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--subset",
        action="store_true",
        help="Run on the 100-option stratified subsets instead of full 8,169-contract chains",
    )
    parser.add_argument(
        "--models",
        nargs="+",
        default=list(ALL_MODELS),
        choices=list(ALL_MODELS),
        help="Models to benchmark (default: all 7 models)",
    )
    parser.add_argument(
        "--repeats",
        type=int,
        default=5,
        help="Number of timed repetitions per (model, N) point (default: 5)",
    )
    parser.add_argument(
        "--max-n",
        type=int,
        default=1001,
        help="Maximum step count N to include in ladders (default: 1001)",
    )
    parser.add_argument(
        "--skip-exp2",
        action="store_true",
        help="Skip Experiment 2 (time-to-target-accuracy sweep)",
    )
    parser.add_argument(
        "--skip-external",
        action="store_true",
        help="Skip timing imported v03..v06 baseline modules",
    )
    parser.add_argument(
        "--json-out",
        type=Path,
        default=None,
        help="Optional output path to save raw JSON benchmark results (outside faster-binomial-trees/)",
    )
    args = parser.parse_args()

    fixed_n = [n for n in FIXED_N_LADDER if n <= args.max_n]
    acc_n = [n for n in ACCURACY_N_LADDER if n <= args.max_n]
    ext_baselines = {} if args.skip_external else discover_external_baselines()

    if ext_baselines:
        print("Discovered external compiled baselines:")
        for m, (lbl, _) in ext_baselines.items():
            print(f"  - {m:14s}: {lbl}")

    datasets = SUBSET_DATASETS if args.subset else FULL_DATASETS
    all_out = []
    for ds_label, path in datasets:
        if not path.exists():
            print(f"WARNING: missing dataset {path}; skipping.")
            continue
        all_out.append(
            benchmark_dataset(
                ds_label=ds_label,
                parquet_path=path,
                models=list(args.models),
                fixed_n_ladder=fixed_n,
                acc_n_ladder=acc_n,
                repeats=args.repeats,
                run_exp2=not args.skip_exp2,
                ext_baselines=ext_baselines,
            )
        )

    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(all_out, indent=2) + "\n", encoding="utf-8")
        print(f"\nSaved JSON benchmark results to {args.json_out}")


if __name__ == "__main__":
    main()
