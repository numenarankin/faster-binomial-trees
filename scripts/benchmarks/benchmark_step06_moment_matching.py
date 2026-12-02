"""Step 6 benchmark: Moment-matching trees (Tian and Leisen-Reimer) vs CRR baselines.

Compares single-threaded compiled Cython models side by side across valid
model-specific step ladders on both SPY option chain datasets
(benchmark_chain.parquet with q=0.013 and benchmark_chain_high_div.parquet with
q=0.050), plus optional 100-option stratified subsets (--subset):

  - Step 4 baseline: v03_crr_compiled (compiled CRR)
  - Step 5 baselines: v04_crr_bbs (CRR + BBS) and v04b_crr_bbsr (CRR + BBSR)
  - Step 6 variants:
      * v05_tian (plain Tian)
      * v05b_tian_bbs (Tian + BBS)
      * v06_lr (plain Leisen-Reimer)
      * v06c_lr_bbs (Leisen-Reimer + BBS ablation)
      * v06b_lr_richardson (Leisen-Reimer + two-point generalized Richardson)

Scores accuracy against Step 2's frozen ref_price column using a monotone
tail-max error envelope E_tail(j) = max_{m >= j} E(N_m) across dollar
tolerances (1e-2, 1e-3, 1e-4) and spot-normalized tolerances (1e-4, 1e-5).
"""

import os

# Pin BLAS/OpenMP threads to 1 before importing NumPy (single-threaded Step 6).
for _env_var in (
    "OPENBLAS_NUM_THREADS",
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "BLIS_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
):
    os.environ.setdefault(_env_var, "1")

import argparse
from dataclasses import dataclass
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
import pyarrow.parquet as pq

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

# Model-specific valid step ladders (Section 7.1).
STEP06_ODD_LADDER = [11, 21, 31, 51, 101, 201, 301, 501, 751, 1001, 1501, 2001]
CRR_ODD_LADDER = [15, 21, 31, 51, 101, 201, 301, 501, 751, 1001, 1501, 2001]
CRR_EVEN_PARITY_POINTS = [50, 100, 200, 500]
CRR_BBSR_EVEN_LADDER = [24, 32, 50, 100, 200, 300, 500, 750, 1000, 1500, 2000]

DOLLAR_TOLS = [1e-2, 1e-3, 1e-4]
SPOT_NORM_TOLS = [1e-4, 1e-5]

sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'engines'))
from scripts.data.accuracy_metrics import compute_error_metrics  # noqa: E402


@dataclass
class ModelSpec:
    """Descriptor for one Step 6 benchmark model variant."""

    model_id: str
    label: str
    runner: Callable[[tuple, int], np.ndarray]
    ladder: list[int]
    even_parity_points: list[int]


def prepare_arrays(df: pd.DataFrame) -> tuple:
    """Pre-coerce contiguous NumPy input arrays outside timed sections."""
    callput = np.ascontiguousarray(
        np.where(df["option_type"].to_numpy() == "call", 1, -1), dtype=np.int64
    )
    S = np.ascontiguousarray(df["S"].to_numpy(dtype=np.float64))
    K = np.ascontiguousarray(df["K"].to_numpy(dtype=np.float64))
    r = np.ascontiguousarray(df["r"].to_numpy(dtype=np.float64))
    T = np.ascontiguousarray(df["T"].to_numpy(dtype=np.float64))
    sigma = np.ascontiguousarray(df["sigma"].to_numpy(dtype=np.float64))
    q = np.ascontiguousarray(df["q"].to_numpy(dtype=np.float64))
    return callput, S, K, r, T, sigma, q


def _try_import(mod_name: str):
    try:
        return importlib.import_module(mod_name)
    except Exception:
        return None


def inspect_ref_price_metadata(parquet_path: Path) -> dict:
    """Read Step 2 ref_price provenance metadata from parquet schema or sidecar JSON."""
    meta: dict = {"method": None, "n_ref": None, "source": None}

    pf = pq.ParquetFile(parquet_path)
    schema_meta = pf.schema_arrow.metadata or {}
    for k_bytes, v_bytes in schema_meta.items():
        key = k_bytes.decode("utf-8", errors="ignore")
        if "ref_price" in key.lower() or "reference" in key.lower():
            val_str = v_bytes.decode("utf-8", errors="ignore")
            meta["source"] = f"parquet_metadata:{key}"
            try:
                parsed = json.loads(val_str)
                if isinstance(parsed, dict):
                    meta.update(parsed)
                else:
                    meta[key] = parsed
            except json.JSONDecodeError:
                meta[key] = val_str

    for cand in (
        PROC_DIR / "reference_price_metadata.json",
        PROC_DIR / "ref_price_metadata.json",
        parquet_path.with_suffix(".meta.json"),
    ):
        if cand.is_file():
            try:
                parsed = json.loads(cand.read_text(encoding="utf-8"))
                if isinstance(parsed, dict):
                    meta.update(parsed)
                    meta["source"] = str(cand)
                    break
            except Exception:
                pass

    return meta


def discover_models(include_even_crr: bool = True) -> tuple[list[ModelSpec], list[tuple[str, str]]]:
    """Discover Step 4, Step 5, and Step 6 compiled models."""
    models: list[ModelSpec] = []
    skipped: list[tuple[str, str]] = []

    v03 = _try_import("v03_crr_compiled")
    if v03 is not None and hasattr(v03, "price_batch_compiled"):
        models.append(
            ModelSpec(
                model_id="v03_crr_compiled",
                label="v03 CRR compiled",
                runner=lambda a, n, f=v03.price_batch_compiled: np.asarray(
                    f(*a, nsteps=n, exercise="american"), dtype=np.float64
                ),
                ladder=list(CRR_ODD_LADDER),
                even_parity_points=list(CRR_EVEN_PARITY_POINTS) if include_even_crr else [],
            )
        )
    else:
        skipped.append(("v03_crr_compiled", "not built/importable"))

    v04 = _try_import("v04_crr_bbs")
    if v04 is not None and hasattr(v04, "price_batch_crr_bbs"):
        models.append(
            ModelSpec(
                model_id="v04_crr_bbs",
                label="v04 CRR + BBS",
                runner=lambda a, n, f=v04.price_batch_crr_bbs: np.asarray(
                    f(*a, nsteps=n, exercise="american"), dtype=np.float64
                ),
                ladder=list(CRR_ODD_LADDER),
                even_parity_points=list(CRR_EVEN_PARITY_POINTS) if include_even_crr else [],
            )
        )
    else:
        skipped.append(("v04_crr_bbs", "not built/importable"))

    v04b = _try_import("v04b_crr_bbsr")
    if v04b is not None and hasattr(v04b, "price_batch_crr_bbsr"):
        models.append(
            ModelSpec(
                model_id="v04b_crr_bbsr",
                label="v04b CRR + BBSR",
                runner=lambda a, n, f=v04b.price_batch_crr_bbsr: np.asarray(
                    f(*a, nsteps=n, exercise="american"), dtype=np.float64
                ),
                ladder=list(CRR_BBSR_EVEN_LADDER),
                even_parity_points=[],
            )
        )
    else:
        skipped.append(("v04b_crr_bbsr", "not built/importable"))

    v05 = _try_import("v05_tian")
    if v05 is not None and hasattr(v05, "price_batch_tian"):
        models.append(
            ModelSpec(
                model_id="v05_tian",
                label="v05 Tian",
                runner=lambda a, n, f=v05.price_batch_tian: np.asarray(
                    f(*a, nsteps=n, exercise="american", use_bbs=False), dtype=np.float64
                ),
                ladder=list(STEP06_ODD_LADDER),
                even_parity_points=[],
            )
        )
        models.append(
            ModelSpec(
                model_id="v05b_tian_bbs",
                label="v05b Tian + BBS",
                runner=lambda a, n, f=v05.price_batch_tian_bbs: np.asarray(
                    f(*a, nsteps=n, exercise="american"), dtype=np.float64
                ),
                ladder=list(STEP06_ODD_LADDER),
                even_parity_points=[],
            )
        )
    else:
        skipped.append(("v05_tian", "not built/importable"))

    v06 = _try_import("v06_leisen_reimer_bbs")
    if v06 is not None and hasattr(v06, "price_batch_lr"):
        models.append(
            ModelSpec(
                model_id="v06_lr",
                label="v06 LR (plain)",
                runner=lambda a, n, f=v06.price_batch_lr: np.asarray(
                    f(*a, nsteps=n, exercise="american", use_bbs=False), dtype=np.float64
                ),
                ladder=list(STEP06_ODD_LADDER),
                even_parity_points=[],
            )
        )
        models.append(
            ModelSpec(
                model_id="v06c_lr_bbs",
                label="v06c LR + BBS (ablation)",
                runner=lambda a, n, f=v06.price_batch_lr_bbs: np.asarray(
                    f(*a, nsteps=n, exercise="american"), dtype=np.float64
                ),
                ladder=list(STEP06_ODD_LADDER),
                even_parity_points=[],
            )
        )
        models.append(
            ModelSpec(
                model_id="v06b_lr_richardson",
                label="v06b LR + Richardson",
                runner=lambda a, n, f=v06.price_batch_lr_richardson: np.asarray(
                    f(*a, nsteps=n, exercise="american"), dtype=np.float64
                ),
                ladder=list(STEP06_ODD_LADDER),
                even_parity_points=[],
            )
        )
    else:
        skipped.append(("v06_leisen_reimer_bbs", "not built/importable"))

    return models, skipped


def time_run_adaptive(
    runner: Callable[[tuple, int], np.ndarray],
    arrays: tuple,
    warmup_arrays: tuple,
    nsteps: int,
    repeats_high_n: int = 1,
    is_subset: bool = False,
) -> tuple[float, np.ndarray, int]:
    """Adaptive repeat schedule with gc.disable() matching Section 7.1."""
    if is_subset:
        repeats = 5 if nsteps <= 501 else max(3, repeats_high_n)
        _ = runner(arrays, nsteps)
    elif nsteps <= 201:
        repeats = 5
        _ = runner(arrays, nsteps)
    elif nsteps <= 501:
        repeats = 3
        _ = runner(arrays, nsteps)
    else:
        repeats = repeats_high_n
        _ = runner(warmup_arrays, nsteps)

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
    return statistics.median(times), out, repeats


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
    ladder_records: list[dict],
    metric_key: str,
    tolerances: list[float],
) -> dict[str, dict]:
    """Score crossing points (N*, t*) via the monotone tail-max error envelope."""
    ordered = sorted(ladder_records, key=lambda r: int(r["nsteps"]))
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


def benchmark_dataset(
    ds_label: str,
    parquet_path: Path,
    subset_path: Path,
    models: list[ModelSpec],
    max_n: int,
    repeats_high_n: int,
    is_subset: bool,
) -> dict:
    df = pd.read_parquet(parquet_path)
    if "ref_price" not in df.columns:
        raise RuntimeError(
            f"Dataset {parquet_path} is missing Step 2's frozen 'ref_price' column."
        )

    meta = inspect_ref_price_metadata(parquet_path)
    n_ref = meta.get("n_ref")
    method_str = str(meta.get("method") or meta.get("primary_method") or "")
    print(f"\n=== Dataset: {ds_label} ({len(df):,} contracts, q={float(df['q'].iloc[0]):.3f}) ===")
    print(f"  ref_price metadata: {meta}")
    if "lr_bbs" in method_str.lower() or "lr+bbs" in method_str.lower():
        print(
            "  WARNING: Step 2 ref_price appears to have been generated by naive LR + BBS, "
            "which introduces an O(1/N) variance-deficit bias floor."
        )

    effective_max_n = max_n
    if isinstance(n_ref, (int, float)) and n_ref > 0:
        cap = int(n_ref // 2) - 1
        if cap < effective_max_n:
            print(
                f"  Capping sweep N <= {cap} to avoid self-reference bias (N < N_ref / 2, N_ref={n_ref})."
            )
            effective_max_n = cap

    arrays = prepare_arrays(df)
    if subset_path.exists() and not is_subset:
        warmup_arrays = prepare_arrays(pd.read_parquet(subset_path))
    else:
        warmup_arrays = tuple(a[: min(100, len(df))] for a in arrays)

    ref_prices = df["ref_price"].to_numpy(dtype=np.float64)
    mean_spot = float(np.mean(arrays[1]))
    n_opts = len(df)
    callput = arrays[0]

    model_results: dict[str, dict] = {}

    for spec in models:
        main_ladder = [n for n in spec.ladder if n <= effective_max_n]
        even_pts = [n for n in spec.even_parity_points if n <= effective_max_n]
        print(f"\n  -- {spec.label} ({spec.model_id}) --")
        print(
            f"  {'N':>5s} | {'Time (ms)':>10s} | {'us/opt':>9s} | {'Opts/s':>11s} | "
            f"{'RMS Err':>10s} | {'Max|Err|':>10s} | {'RMS/S':>10s} | {'Rep':>3s}"
        )
        print("  " + "-" * 86)

        ladder_records: list[dict] = []
        even_records: list[dict] = []

        for is_even_parity, n_list in ((False, main_ladder), (True, even_pts)):
            for nsteps in n_list:
                elapsed_s, prices, reps = time_run_adaptive(
                    spec.runner,
                    arrays,
                    warmup_arrays,
                    nsteps,
                    repeats_high_n=repeats_high_n,
                    is_subset=is_subset,
                )
                metrics = compute_error_metrics(prices, ref_prices, callput=callput)
                if metrics["n_nan_or_inf"] != 0:
                    raise RuntimeError(
                        f"{spec.model_id} at N={nsteps} produced {metrics['n_nan_or_inf']} NaN/inf prices"
                    )
                elapsed_ms = 1e3 * elapsed_s
                us_per_opt = 1e6 * elapsed_s / n_opts
                opts_per_s = n_opts / elapsed_s
                rms = float(metrics["rms_error"])
                max_err = float(metrics["max_abs_error"])
                rms_spot_norm = rms / mean_spot

                tag = " (even)" if is_even_parity else ""
                print(
                    f"  {nsteps:5d} | {elapsed_ms:10.3f} | {us_per_opt:9.2f} | "
                    f"{opts_per_s:11.1f} | {rms:10.6f} | {max_err:10.6f} | "
                    f"{rms_spot_norm:10.3e} | {reps:3d}{tag}"
                )

                rec = {
                    "nsteps": nsteps,
                    "is_even_parity": is_even_parity,
                    "repeats": reps,
                    "elapsed_s": elapsed_s,
                    "elapsed_ms": elapsed_ms,
                    "us_per_opt": us_per_opt,
                    "opts_per_s": opts_per_s,
                    "rms_error": rms,
                    "max_abs_error": max_err,
                    "rms_spot_norm": rms_spot_norm,
                    "mae": float(metrics["mae"]),
                    "p99_abs_error": float(metrics["p99_abs_error"]),
                    "calls_rms_error": float(metrics["calls"]["rms_error"]),
                    "puts_rms_error": float(metrics["puts"]["rms_error"]),
                }
                if is_even_parity:
                    even_records.append(rec)
                else:
                    ladder_records.append(rec)

        dollar_crossings = score_crossings(ladder_records, "rms_error", DOLLAR_TOLS)
        spot_crossings = score_crossings(ladder_records, "rms_spot_norm", SPOT_NORM_TOLS)

        model_results[spec.model_id] = {
            "label": spec.label,
            "ladder_records": ladder_records,
            "even_parity_records": even_records,
            "dollar_crossings": dollar_crossings,
            "spot_norm_crossings": spot_crossings,
        }

    # Compute direct and lower-bound speedup ratios vs v03_crr_compiled.
    crr_res = model_results.get("v03_crr_compiled")
    print(f"\n  === Time-to-Target-Accuracy Summary ({ds_label}) ===")
    for group_name, tol_list, key_name in (
        ("Dollar RMS", DOLLAR_TOLS, "dollar_crossings"),
        ("Spot-Normalized RMS/mean(S)", SPOT_NORM_TOLS, "spot_norm_crossings"),
    ):
        print(f"\n  [{group_name}]")
        for tol in tol_list:
            tol_key = f"{tol:.0e}"
            print(f"    Tolerance <= {tol_key}:")
            crr_entry = crr_res[key_name].get(tol_key) if crr_res else None
            for model_id, mdata in model_results.items():
                entry = mdata[key_name].get(tol_key, {})
                speedup_str = "---"
                if entry.get("status") == "reached":
                    t_var = entry["t_star_ms"]
                    if crr_entry is not None:
                        if crr_entry.get("status") == "reached" and t_var > 0:
                            ratio = crr_entry["t_star_ms"] / t_var
                            entry["speedup_vs_crr"] = ratio
                            speedup_str = f"{ratio:.2f}x"
                        elif crr_entry.get("status") == "not_reached_in_grid" and t_var > 0:
                            lb_ratio = crr_entry["t_max_ms"] / t_var
                            entry["lower_bound_speedup_vs_crr"] = lb_ratio
                            speedup_str = f">{lb_ratio:.2f}x (CRR N_max={crr_entry['n_max']})"
                    print(
                        f"      {mdata['label']:26s}: N*={entry['n_star']:4d}, "
                        f"t*={t_var:9.3f} ms ({entry['us_per_opt']:7.2f} us/opt), "
                        f"err={entry['achieved_err']:.3e}, vs CRR={speedup_str}"
                    )
                else:
                    print(
                        f"      {mdata['label']:26s}: not_reached_in_grid "
                        f"(at N_max={entry.get('n_max')}, err={entry.get('achieved_err_at_n_max', float('nan')):.3e})"
                    )

    return {
        "dataset": ds_label,
        "contracts": n_opts,
        "q": float(df["q"].iloc[0]),
        "mean_spot": mean_spot,
        "ref_price_metadata": meta,
        "models": model_results,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--subset",
        action="store_true",
        help="Run on the 100-option stratified subsets instead of full 8,169-contract chains",
    )
    parser.add_argument(
        "--max-n",
        type=int,
        default=2001,
        help="Maximum step count N in the ladder (default: 2001)",
    )
    parser.add_argument(
        "--repeats-high-n",
        type=int,
        default=1,
        help="Number of timed full-chain runs for N >= 751 (default: 1)",
    )
    parser.add_argument(
        "--models",
        nargs="+",
        default=None,
        help="Optional list of model_id substrings to run (e.g. v03 v05 v06)",
    )
    parser.add_argument(
        "--skip-even-crr",
        action="store_true",
        help="Skip extra even-step parity points (50, 100, 200, 500) on CRR baselines",
    )
    parser.add_argument(
        "--json-out",
        type=Path,
        default=None,
        help="Optional output path to save raw JSON benchmark results (outside faster-binomial-trees/)",
    )
    args = parser.parse_args()

    models, skipped = discover_models(include_even_crr=not args.skip_even_crr)
    if args.models:
        models = [m for m in models if any(tok in m.model_id for tok in args.models)]

    print(f"Active Step 6 benchmark models ({len(models)}):")
    for m in models:
        print(f"  - {m.model_id:22s}: {m.label}")
    if skipped and not args.models:
        print(f"Skipped unavailable baselines ({len(skipped)}):")
        for mid, reason in skipped:
            print(f"  - {mid:22s}: {reason}")

    datasets = SUBSET_DATASETS if args.subset else FULL_DATASETS
    all_out = []
    for (ds_label, path), (_, sub_path) in zip(datasets, SUBSET_DATASETS):
        if not path.exists():
            print(f"WARNING: missing dataset {path}; skipping.")
            continue
        all_out.append(
            benchmark_dataset(
                ds_label=ds_label,
                parquet_path=path,
                subset_path=sub_path,
                models=models,
                max_n=args.max_n,
                repeats_high_n=args.repeats_high_n,
                is_subset=args.subset,
            )
        )

    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(all_out, indent=2) + "\n", encoding="utf-8")
        print(f"\nSaved JSON benchmark results to {args.json_out}")


if __name__ == "__main__":
    main()
