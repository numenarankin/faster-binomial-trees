"""Step 5 benchmark: Terminal Black-Scholes CRR-BBS (v04) and CRR-BBSR (v04b).

Compares single-core compiled v03_crr_compiled, v04_crr_bbs, and v04b_crr_bbsr
on the full 8,169-contract SPY chains (q=0.013 and q=0.050) and optional
100-option stratified subsets against frozen Step 2 ref_price:
  - Table A: Fixed-N overhead check (N in {50, 100, 200, 400})
  - Table B: Sawtooth diagnostic (N = 49..60) on ATM American Put & Call
  - Table C: Accuracy ladder, monotone tail-max RMS hull, convergence order
  - Table D: Headline Pareto Time-to-Target-Accuracy (RMS <= 1e-2, 1e-3, 1e-4)

By default, v03_crr_compiled is capped at N <= 1601 to keep runtime practical;
pass --include-3600 to extend v03 to N in {3200, 3201, 3600, 3601}.

Usage:
  python3 scripts/benchmark_v04_crr_bbs.py
  python3 scripts/benchmark_v04_crr_bbs.py --include-3600
  python3 scripts/benchmark_v04_crr_bbs.py --subset-only
  python3 scripts/benchmark_v04_crr_bbs.py --json-out ../results/v04_crr_bbs_bench.json
"""

import os

# Pin BLAS/OpenMP threads to 1 before importing NumPy for single-core isolation.
for _env_var in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "BLIS_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
):
    os.environ.setdefault(_env_var, "1")

import argparse
import gc
import json
from pathlib import Path
import sys
from typing import Callable

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent.parent
PROC_DIR = ROOT.parent / "data" / "processed"
BASE_PATH = PROC_DIR / "benchmark_chain.parquet"
HIGH_DIV_PATH = PROC_DIR / "benchmark_chain_high_div.parquet"
SUBSET_BASE_PATH = PROC_DIR / "stratified_100_chain.parquet"
SUBSET_HIGH_DIV_PATH = PROC_DIR / "stratified_100_high_div.parquet"

sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'engines'))
from scripts.data.accuracy_metrics import compute_error_metrics, time_batch_median  # noqa: E402
import v03_crr_compiled  # noqa: E402
from v03_crr_compiled import crr_compiled, price_batch_compiled  # noqa: E402
import v04_crr_bbs  # noqa: E402
from v04_crr_bbs import crr_bbs, price_batch_crr_bbs  # noqa: E402
import v04b_crr_bbsr  # noqa: E402
from v04b_crr_bbsr import crr_bbsr, price_batch_crr_bbsr  # noqa: E402

FIXED_N_OVERHEAD = [50, 100, 200, 400]
SAWTOOTH_NS = list(range(49, 61))
V03_DEFAULT_LADDER = [12, 24, 50, 51, 100, 101, 200, 201, 400, 401, 800, 801, 1600, 1601]
V03_EXTENDED_TAIL = [3200, 3201, 3600, 3601]
V04_BBS_LADDER = [12, 24, 25, 50, 51, 100, 101, 200, 400, 800, 1600, 2000]
V04B_BBSR_LADDER = [24, 50, 100, 200, 300, 400, 800, 1200, 1600]
TARGET_TOLS = (1e-2, 1e-3, 1e-4)


def df_to_arrays(df: pd.DataFrame) -> tuple:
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


def load_ref_prices(df: pd.DataFrame, arrays: tuple, ds_label: str) -> tuple[np.ndarray, str]:
    """Load frozen ref_price from Parquet, or fall back to high-N BBSR with a warning."""
    if "ref_price" in df.columns and df["ref_price"].notna().all():
        return df["ref_price"].to_numpy(dtype=np.float64), "frozen_ref_price"
    print(
        f"  WARNING: 'ref_price' column missing/incomplete in {ds_label}; "
        "falling back to v04b_crr_bbsr(N=2000) proxy."
    )
    proxy = price_batch_crr_bbsr(*arrays, nsteps=2000, exercise="american")
    return proxy, "v04b_crr_bbsr_2000_proxy"


def order_estimate(errors: list[float], ns: list[int]) -> float | None:
    """Estimate empirical convergence order (-slope of log|err| vs log(N))."""
    e = np.abs(np.asarray(errors, dtype=np.float64))
    ln = np.log(np.asarray(ns, dtype=np.float64))
    mask = np.isfinite(e) & (e > 0.0)
    if int(mask.sum()) < 2:
        return None
    le = np.log(e[mask])
    ln = ln[mask]
    design = np.vstack([ln, np.ones_like(ln)]).T
    slope, _ = np.linalg.lstsq(design, le, rcond=None)[0]
    return float(-slope)


def compute_tail_max_hull(rows: list[dict]) -> list[dict]:
    """Attach right-to-left running-max RMS hull over ascending N."""
    ordered = sorted(rows, key=lambda rec: rec["nsteps"])
    rms_vals = np.array([rec["rms_error"] for rec in ordered], dtype=np.float64)
    tail_hull = np.maximum.accumulate(rms_vals[::-1])[::-1]
    for rec, hull_val in zip(ordered, tail_hull):
        rec["tail_max_rms"] = float(hull_val)
    return ordered


def find_monotone_attainment(ordered_rows: list[dict], tol: float) -> dict:
    """Find minimum N* where right-to-left running-max RMS hull <= tol."""
    for rec in ordered_rows:
        if np.isfinite(rec["tail_max_rms"]) and rec["tail_max_rms"] <= tol:
            return {
                "status": "achieved_exact",
                "nsteps": rec["nsteps"],
                "elapsed_ms": rec["elapsed_ms"],
                "us_per_opt": rec["us_per_opt"],
                "rms_error": rec["rms_error"],
                "tail_max_rms": rec["tail_max_rms"],
            }
    max_n = ordered_rows[-1]["nsteps"] if ordered_rows else 0
    best_tail = ordered_rows[-1]["tail_max_rms"] if ordered_rows else None
    return {
        "status": "not_reached_in_grid",
        "nsteps": None,
        "elapsed_ms": None,
        "us_per_opt": None,
        "rms_error": ordered_rows[-1]["rms_error"] if ordered_rows else None,
        "tail_max_rms": best_tail,
        "max_grid_n": max_n,
        "scaling_note": (
            f"Not reached within N <= {max_n}; tree cost scales O(N^2) as N grows."
        ),
    }


def timed_batch_call(
    fn: Callable[[], np.ndarray],
    nsteps: int,
    repeats_small: int,
    repeats_large: int,
) -> tuple[float, np.ndarray, int]:
    """Run GC collect + warmup + GC-disabled median timing."""
    repeats = repeats_small if nsteps <= 800 else repeats_large
    gc.collect()
    elapsed_s, preds = time_batch_median(
        fn,
        repeats=repeats,
        warmup=1,
        disable_gc=True,
    )
    return elapsed_s, preds, repeats


def select_atm_contract(df: pd.DataFrame, option_type: str) -> dict:
    """Select the near-ATM medium-maturity contract for sawtooth diagnostics."""
    sub = df[df["option_type"] == option_type].copy()
    sub["dist"] = np.abs(sub["K"] - sub["S"]) + 200.0 * np.abs(sub["T"] - 0.55)
    row = sub.loc[sub["dist"].idxmin()]
    return {
        "option_type": option_type,
        "callput": 1 if option_type == "call" else -1,
        "S": float(row["S"]),
        "K": float(row["K"]),
        "r": float(row["r"]),
        "T": float(row["T"]),
        "sigma": float(row["sigma"]),
        "q": float(row["q"]),
        "ref_price": (
            float(row["ref_price"])
            if "ref_price" in row.index and pd.notna(row["ref_price"])
            else None
        ),
    }


def run_sawtooth_diagnostic(contract: dict, label: str) -> dict:
    """Evaluate v03 CRR vs v04 BBS over N = 49..60 on one ATM American contract."""
    cp = contract["callput"]
    S = contract["S"]
    K = contract["K"]
    r = contract["r"]
    T = contract["T"]
    sigma = contract["sigma"]
    q = contract["q"]
    ref = contract["ref_price"]
    if ref is None:
        ref = crr_bbsr(cp, S, K, r, T, sigma, divrate=q, nsteps=2000, exercise="american")

    rows = []
    prev_crr = None
    prev_bbs = None
    crr_jumps = []
    bbs_jumps = []
    for N in SAWTOOTH_NS:
        v_crr = crr_compiled(cp, S, K, r, T, sigma, divrate=q, nsteps=N, exercise="american")
        v_bbs = crr_bbs(cp, S, K, r, T, sigma, divrate=q, nsteps=N, exercise="american")
        j_crr = None if prev_crr is None else (v_crr - prev_crr)
        j_bbs = None if prev_bbs is None else (v_bbs - prev_bbs)
        if j_crr is not None:
            crr_jumps.append(abs(j_crr))
        if j_bbs is not None:
            bbs_jumps.append(abs(j_bbs))
        rows.append(
            {
                "nsteps": N,
                "crr_price": v_crr,
                "crr_err": v_crr - ref,
                "crr_jump": j_crr,
                "bbs_price": v_bbs,
                "bbs_err": v_bbs - ref,
                "bbs_jump": j_bbs,
            }
        )
        prev_crr = v_crr
        prev_bbs = v_bbs

    max_crr_jump = max(crr_jumps) if crr_jumps else 0.0
    max_bbs_jump = max(bbs_jumps) if bbs_jumps else 0.0
    reduction = (max_crr_jump / max_bbs_jump) if max_bbs_jump > 0.0 else float("inf")
    return {
        "label": label,
        "contract": contract,
        "ref_price": ref,
        "max_crr_jump": max_crr_jump,
        "max_bbs_jump": max_bbs_jump,
        "sawtooth_reduction_x": reduction,
        "rows": rows,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--include-3600",
        action="store_true",
        help="Extend v03_crr_compiled ladder to N in {3200, 3201, 3600, 3601}",
    )
    parser.add_argument(
        "--subset-only",
        action="store_true",
        help="Run on the 100-option stratified subsets instead of full 8,169-contract chains",
    )
    parser.add_argument(
        "--repeats-small",
        type=int,
        default=5,
        help="Median repeats for N <= 800 (default: 5)",
    )
    parser.add_argument(
        "--repeats-large",
        type=int,
        default=3,
        help="Median repeats for N >= 1600 (default: 3)",
    )
    parser.add_argument(
        "--json-out",
        type=Path,
        default=None,
        help="Optional path to write raw JSON results (outside faster-binomial-trees/)",
    )
    args = parser.parse_args()

    for mod_name, mod in (
        ("v03_crr_compiled", v03_crr_compiled),
        ("v04_crr_bbs", v04_crr_bbs),
        ("v04b_crr_bbsr", v04b_crr_bbsr),
    ):
        mod_file = getattr(mod, "__file__", "")
        if not mod_file.endswith(".so"):
            raise RuntimeError(f"{mod_name} must be a compiled .so, got {mod_file!r}")

    v03_ladder = list(V03_DEFAULT_LADDER)
    if args.include_3600:
        v03_ladder.extend(V03_EXTENDED_TAIL)

    datasets = (
        [
            ("stratified_100_chain (q=0.013)", pd.read_parquet(SUBSET_BASE_PATH)),
            ("stratified_100_high_div (q=0.050)", pd.read_parquet(SUBSET_HIGH_DIV_PATH)),
        ]
        if args.subset_only
        else [
            ("benchmark_chain (q=0.013)", pd.read_parquet(BASE_PATH)),
            ("benchmark_chain_high_div (q=0.050)", pd.read_parquet(HIGH_DIV_PATH)),
        ]
    )

    print("Step 5 Benchmark: v03_crr_compiled vs v04_crr_bbs vs v04b_crr_bbsr")
    print(f"  v03_crr_compiled: {v03_crr_compiled.__file__}")
    print(f"  v04_crr_bbs:      {v04_crr_bbs.__file__}")
    print(f"  v04b_crr_bbsr:    {v04b_crr_bbsr.__file__}")
    print(f"  v03 ladder:       {v03_ladder}")
    print(f"  v04 ladder:       {V04_BBS_LADDER}")
    print(f"  v04b ladder:      {V04B_BBSR_LADDER}")

    results = {
        "metadata": {
            "v03_file": v03_crr_compiled.__file__,
            "v04_file": v04_crr_bbs.__file__,
            "v04b_file": v04b_crr_bbsr.__file__,
            "include_3600": args.include_3600,
            "subset_only": args.subset_only,
            "repeats_small": args.repeats_small,
            "repeats_large": args.repeats_large,
            "v03_ladder": v03_ladder,
            "v04_ladder": V04_BBS_LADDER,
            "v04b_ladder": V04B_BBSR_LADDER,
        },
        "table_a_fixed_n_overhead": [],
        "table_b_sawtooth": [],
        "table_c_accuracy_ladder": {},
        "table_d_time_to_target": {},
    }

    # ------------------------------------------------------------------
    # Table B: Sawtooth Diagnostic (ATM Put q=0.013 and ATM Call q=0.050)
    # ------------------------------------------------------------------
    print("\n=== Table B: Sawtooth Diagnostic (N = 49..60) ===")
    sawtooth_specs = [
        ("ATM American Put (q=0.013)", datasets[0][1], "put"),
        ("ATM American Call (q=0.050)", datasets[1][1], "call"),
    ]
    for label, df_src, opt_type in sawtooth_specs:
        contract = select_atm_contract(df_src, opt_type)
        diag = run_sawtooth_diagnostic(contract, label)
        results["table_b_sawtooth"].append(diag)
        print(
            f"\n  {label}: S={contract['S']:.2f}, K={contract['K']:.2f}, "
            f"T={contract['T']:.4f}, sigma={contract['sigma']:.4f}, "
            f"q={contract['q']:.3f}, ref={diag['ref_price']:.6f}"
        )
        print(
            f"  {'N':>4s} | {'CRR Err':>12s} | {'CRR Jump':>12s} | "
            f"{'BBS Err':>12s} | {'BBS Jump':>12s}"
        )
        print("  " + "-" * 64)
        for row in diag["rows"]:
            cj = f"{row['crr_jump']:+12.6f}" if row["crr_jump"] is not None else f"{'-':>12s}"
            bj = f"{row['bbs_jump']:+12.6f}" if row["bbs_jump"] is not None else f"{'-':>12s}"
            print(
                f"  {row['nsteps']:4d} | {row['crr_err']:+12.6f} | {cj} | "
                f"{row['bbs_err']:+12.6f} | {bj}"
            )
        print(
            f"  Max |jump|: CRR={diag['max_crr_jump']:.6f}, BBS={diag['max_bbs_jump']:.6f}, "
            f"reduction={diag['sawtooth_reduction_x']:.1f}x"
        )

    # ------------------------------------------------------------------
    # Tables A, C, D across both datasets
    # ------------------------------------------------------------------
    variant_specs = [
        ("v03_crr_compiled", price_batch_compiled, v03_ladder),
        ("v04_crr_bbs", price_batch_crr_bbs, V04_BBS_LADDER),
        ("v04b_crr_bbsr", price_batch_crr_bbsr, V04B_BBSR_LADDER),
    ]

    for ds_label, df in datasets:
        arrays = df_to_arrays(df)
        cp_arr = arrays[0]
        n_opts = len(df)
        ref_prices, ref_source = load_ref_prices(df, arrays, ds_label)

        print(f"\n=== Dataset: {ds_label} ({n_opts} contracts, ref={ref_source}) ===")
        ds_ladder_results: dict[str, list[dict]] = {}
        ds_orders: dict[str, float | None] = {}

        for v_name, batch_fn, ladder in variant_specs:
            print(f"\n--- Table C: {v_name} accuracy & latency ladder ({ds_label}) ---")
            print(
                f"  {'N':>5s} | {'Time (ms)':>10s} | {'us/opt':>8s} | {'RMS Err':>12s} | "
                f"{'Tail-Max RMS':>12s} | {'Max |Err|':>12s} | {'Mean Bias':>12s}"
            )
            print("  " + "-" * 86)

            v_rows = []
            for N in ladder:
                t_s, preds, reps = timed_batch_call(
                    lambda fn=batch_fn, n=N: fn(*arrays, nsteps=n, exercise="american"),
                    nsteps=N,
                    repeats_small=args.repeats_small,
                    repeats_large=args.repeats_large,
                )
                metrics = compute_error_metrics(preds, ref_prices, callput=cp_arr)
                if metrics["n_nan_or_inf"] != 0:
                    raise AssertionError(
                        f"Non-finite output in {v_name} ({ds_label}) at N={N}: "
                        f"n_nan_or_inf={metrics['n_nan_or_inf']}"
                    )
                v_rows.append(
                    {
                        "nsteps": N,
                        "repeats": reps,
                        "elapsed_s": t_s,
                        "elapsed_ms": 1e3 * t_s,
                        "us_per_opt": 1e6 * t_s / n_opts,
                        "rms_error": metrics["rms_error"],
                        "max_abs_error": metrics["max_abs_error"],
                        "mae": metrics["mae"],
                        "p99_abs_error": metrics["p99_abs_error"],
                        "mean_signed_error": metrics["mean_signed_error"],
                        "filtered_mape": metrics["filtered_mape"],
                    }
                )

            ordered_rows = compute_tail_max_hull(v_rows)
            emp_order = order_estimate(
                [r["rms_error"] for r in ordered_rows],
                [r["nsteps"] for r in ordered_rows],
            )
            ds_ladder_results[v_name] = ordered_rows
            ds_orders[v_name] = emp_order

            for rec in ordered_rows:
                print(
                    f"  {rec['nsteps']:5d} | {rec['elapsed_ms']:10.3f} | "
                    f"{rec['us_per_opt']:8.3f} | {rec['rms_error']:12.6e} | "
                    f"{rec['tail_max_rms']:12.6e} | {rec['max_abs_error']:12.6e} | "
                    f"{rec['mean_signed_error']:+12.6e}"
                )
            order_str = f"{emp_order:.3f}" if emp_order is not None else "N/A"
            print(f"  Empirical RMS convergence order: {order_str}")

        results["table_c_accuracy_ladder"][ds_label] = {
            "ref_source": ref_source,
            "n_opts": n_opts,
            "variants": ds_ladder_results,
            "empirical_orders": ds_orders,
        }

        # Table A: Fixed-N overhead check extracted from Table C rows
        print(f"\n--- Table A: Fixed-N Overhead Check ({ds_label}) ---")
        print(
            f"  {'N':>5s} | {'v03 (us/opt)':>13s} | {'v04 BBS (us/opt)':>16s} | "
            f"{'v04/v03':>8s} | {'v04b BBSR (us/opt)':>18s} | {'v04b/v04':>9s}"
        )
        print("  " + "-" * 82)
        by_v_n = {
            v_name: {rec["nsteps"]: rec for rec in rows}
            for v_name, rows in ds_ladder_results.items()
        }
        for N in FIXED_N_OVERHEAD:
            r3 = by_v_n["v03_crr_compiled"][N]
            r4 = by_v_n["v04_crr_bbs"][N]
            r4b = by_v_n["v04b_crr_bbsr"][N]
            ratio_4_3 = r4["us_per_opt"] / r3["us_per_opt"]
            ratio_4b_4 = r4b["us_per_opt"] / r4["us_per_opt"]
            print(
                f"  {N:5d} | {r3['us_per_opt']:13.3f} | {r4['us_per_opt']:16.3f} | "
                f"{ratio_4_3:7.2f}x | {r4b['us_per_opt']:18.3f} | {ratio_4b_4:8.2f}x"
            )
            results["table_a_fixed_n_overhead"].append(
                {
                    "dataset": ds_label,
                    "nsteps": N,
                    "v03_us_per_opt": r3["us_per_opt"],
                    "v04_us_per_opt": r4["us_per_opt"],
                    "v04b_us_per_opt": r4b["us_per_opt"],
                    "ratio_v04_to_v03": ratio_4_3,
                    "ratio_v04b_to_v04": ratio_4b_4,
                }
            )

        # Table D: Time-to-Target-Accuracy (monotone tail-max hull)
        print(f"\n--- Table D: Time-to-Target-Accuracy (Monotone Tail-Max Hull, {ds_label}) ---")
        print(
            f"  {'Target RMS':>10s} | {'Variant':>18s} | {'Status':>19s} | "
            f"{'N*':>6s} | {'Time (ms)':>10s} | {'us/opt':>8s} | {'vs v03':>9s}"
        )
        print("  " + "-" * 96)
        ds_targets: dict[str, dict] = {}
        for tol in TARGET_TOLS:
            tol_key = f"{tol:.0e}"
            att_map = {
                v_name: find_monotone_attainment(ds_ladder_results[v_name], tol)
                for v_name, _, _ in variant_specs
            }
            v03_ms = att_map["v03_crr_compiled"]["elapsed_ms"]
            for v_name, _, _ in variant_specs:
                att = att_map[v_name]
                if v03_ms is not None and att["elapsed_ms"] is not None:
                    speedup = v03_ms / att["elapsed_ms"]
                    att["speedup_vs_v03"] = speedup
                    sp_str = f"{speedup:8.2f}x"
                else:
                    att["speedup_vs_v03"] = None
                    sp_str = f"{'-':>9s}"
                n_str = f"{att['nsteps']:6d}" if att["nsteps"] is not None else f"{'-':>6s}"
                ms_str = f"{att['elapsed_ms']:10.3f}" if att["elapsed_ms"] is not None else f"{'-':>10s}"
                us_str = f"{att['us_per_opt']:8.3f}" if att["us_per_opt"] is not None else f"{'-':>8s}"
                print(
                    f"  {tol_key:>10s} | {v_name:>18s} | {att['status']:>19s} | "
                    f"{n_str} | {ms_str} | {us_str} | {sp_str}"
                )
            ds_targets[tol_key] = att_map
        results["table_d_time_to_target"][ds_label] = ds_targets

    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
        print(f"\nSaved JSON benchmark results to {args.json_out}")


if __name__ == "__main__":
    main()
