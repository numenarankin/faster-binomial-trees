"""Step 1 benchmark: Pure-Python CRR baseline across a step ladder and sawtooth error check.

Features:
  1. Builds and saves a deterministic 100-option stratified subset (calls/puts x
     maturity terciles x moneyness terciles) into ../data/processed/ so every
     subsequent algorithm variation can reuse the exact same subset.
  2. Benchmarks three baseline variants across N in {50, 100, 200, 500} (median
     of repeated runs after warmup):
       - v01_crr_pure_python (plain Python 1D backward induction, no NumPy)
       - crr_binomial.py loaded uncompiled (interpreted Python + NumPy)
       - crr_binomial (.so) compiled baseline (if present)
  3. Measures CRR's even-odd sawtooth error across consecutive steps (N=49..60)
     on ATM American contracts and across even/odd ladder pairs on the 100-option
     subset, using ref_price if present or a temporary N=2000/2001 midpoint proxy.
"""

import argparse
import importlib.util
import json
from pathlib import Path
import statistics
import sys
import time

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
from v01_crr_pure_python import crr_pure_python, price_batch_pure_python  # noqa: E402


def load_crr_numpy_uncompiled():
    """Explicitly load crr_binomial.py from source so any .so cannot shadow it."""
    spec = importlib.util.spec_from_file_location(
        "crr_binomial_uncompiled", ROOT / "crr_binomial.py"
    )
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


def load_crr_compiled_if_available():
    """Load compiled crr_binomial .so if available in ROOT."""
    import crr_binomial as mod

    path = getattr(mod, "__file__", "")
    if path.endswith(".so"):
        return mod
    return None


def build_or_load_stratified_subset(
    df_base: pd.DataFrame,
    df_high: pd.DataFrame,
    n_total: int = 100,
    seed: int = 42,
    rebuild: bool = False,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Create a deterministic stratified 100-option subset across type, T, and K/S."""
    if not rebuild and SUBSET_BASE_PATH.exists() and SUBSET_HIGH_DIV_PATH.exists():
        sub_base = pd.read_parquet(SUBSET_BASE_PATH)
        sub_high = pd.read_parquet(SUBSET_HIGH_DIV_PATH)
        if len(sub_base) == n_total and len(sub_high) == n_total:
            return sub_base, sub_high

    rng = np.random.default_rng(seed)
    work = df_base.copy()
    work["orig_row_idx"] = np.arange(len(work), dtype=np.int64)
    work["moneyness"] = work["K"] / work["S"]

    selected_indices: list[int] = []
    per_type = n_total // 2  # 50 calls, 50 puts

    for opt_type in ("call", "put"):
        part = work[work["option_type"] == opt_type].copy()
        part["t_bin"] = pd.qcut(part["T"], q=3, labels=False, duplicates="drop")
        part["m_bin"] = pd.qcut(
            part["moneyness"], q=3, labels=False, duplicates="drop"
        )
        groups = list(part.groupby(["t_bin", "m_bin"], sort=True))
        n_groups = len(groups)
        base_quota = per_type // n_groups
        remainder = per_type - base_quota * n_groups

        type_picked: list[int] = []
        leftover_pool: list[int] = []

        for g_idx, (_, gdf) in enumerate(groups):
            quota = base_quota + (1 if g_idx < remainder else 0)
            idxs = gdf["orig_row_idx"].to_numpy()
            if len(idxs) <= quota:
                picked = idxs
            else:
                picked = rng.choice(idxs, size=quota, replace=False)
                leftover = np.setdiff1d(idxs, picked)
                leftover_pool.extend(leftover.tolist())
            type_picked.extend(picked.tolist())

        # Top up if any stratum had fewer rows than its quota
        if len(type_picked) < per_type:
            need = per_type - len(type_picked)
            extra = rng.choice(np.array(leftover_pool), size=need, replace=False)
            type_picked.extend(extra.tolist())

        selected_indices.extend(type_picked)

    selected_indices = sorted(selected_indices)
    sub_base = df_base.iloc[selected_indices].copy().reset_index(drop=True)
    sub_base.insert(0, "orig_row_idx", selected_indices)

    sub_high = df_high.iloc[selected_indices].copy().reset_index(drop=True)
    sub_high.insert(0, "orig_row_idx", selected_indices)

    sub_base.to_parquet(SUBSET_BASE_PATH, index=False)
    sub_high.to_parquet(SUBSET_HIGH_DIV_PATH, index=False)
    return sub_base, sub_high


def df_to_arrays(df: pd.DataFrame):
    callput = np.where(df["option_type"].to_numpy() == "call", 1, -1).astype(np.int64)
    S = df["S"].to_numpy(dtype=np.float64)
    K = df["K"].to_numpy(dtype=np.float64)
    r = df["r"].to_numpy(dtype=np.float64)
    T = df["T"].to_numpy(dtype=np.float64)
    sigma = df["sigma"].to_numpy(dtype=np.float64)
    q = df["q"].to_numpy(dtype=np.float64)
    return callput, S, K, r, T, sigma, q


def run_numpy_crr_batch(fn, arrays, nsteps: int) -> np.ndarray:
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


def time_median(fn, repeats: int) -> tuple[float, np.ndarray]:
    """Run one warmup call, then return median elapsed seconds and last result."""
    res = fn()
    times = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        res = fn()
        times.append(time.perf_counter() - t0)
    return statistics.median(times), np.asarray(res, dtype=np.float64)


def get_reference_prices(df: pd.DataFrame, crr_fast_fn) -> tuple[np.ndarray, str]:
    """Use frozen ref_price if present; otherwise compute an N=2000/2001 CRR midpoint proxy."""
    if "ref_price" in df.columns:
        return df["ref_price"].to_numpy(dtype=np.float64), "frozen ref_price"
    arrays = df_to_arrays(df)
    p_even = run_numpy_crr_batch(crr_fast_fn, arrays, 2000)
    p_odd = run_numpy_crr_batch(crr_fast_fn, arrays, 2001)
    return 0.5 * (p_even + p_odd), "temporary CRR midpoint proxy 0.5*(V(2000)+V(2001))"


def pick_atm_contract(df: pd.DataFrame, opt_type: str) -> pd.Series:
    """Pick a medium-maturity (~0.5 yr) near-ATM contract of the requested type."""
    part = df[df["option_type"] == opt_type].copy()
    score = (part["K"] / part["S"] - 1.0).abs() + 0.15 * (part["T"] - 0.5).abs()
    return part.loc[score.idxmin()]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--ladder",
        type=int,
        nargs="+",
        default=[50, 100, 200, 500],
        help="Step counts N for the latency ladder on the 100-option subset",
    )
    parser.add_argument(
        "--repeats",
        type=int,
        default=3,
        help="Timing repetitions per point (median reported)",
    )
    parser.add_argument(
        "--skip-full",
        action="store_true",
        help="Skip full 8,169-contract N=100 pure-Python timing",
    )
    parser.add_argument(
        "--rebuild-subset",
        action="store_true",
        help="Rebuild the deterministic 100-option stratified subset parquet files",
    )
    parser.add_argument(
        "--json-out",
        type=Path,
        default=None,
        help="Optional path to save raw benchmark results as JSON",
    )
    args = parser.parse_args()

    df_base = pd.read_parquet(BASE_PATH)
    df_high = pd.read_parquet(HIGH_DIV_PATH)
    sub_base, sub_high = build_or_load_stratified_subset(
        df_base, df_high, n_total=100, seed=42, rebuild=args.rebuild_subset
    )

    crr_np_py = load_crr_numpy_uncompiled()
    crr_np_so = load_crr_compiled_if_available()
    fast_ref_fn = crr_np_so.crr_binomial if crr_np_so is not None else crr_np_py.crr_binomial

    print(f"Loaded pure-Python baseline: v01_crr_pure_python.py")
    print(f"Loaded uncompiled NumPy CRR: {crr_np_py.__file__}")
    print(
        f"Loaded compiled NumPy CRR:   {crr_np_so.__file__ if crr_np_so else 'not built'}"
    )
    print(
        f"Stratified subset saved at:  {SUBSET_BASE_PATH.name} "
        f"({len(sub_base)} opts: {(sub_base['option_type']=='call').sum()} calls, "
        f"{(sub_base['option_type']=='put').sum()} puts)"
    )

    results = {
        "ladder_100": [],
        "full_chain_n100": [],
        "sawtooth_single_contracts": {},
        "sawtooth_subset_errors": [],
    }

    # 1. Step-ladder benchmark on fixed 100-option stratified subset
    for ds_label, sub_df in [
        ("stratified_100_base (q=0.013)", sub_base),
        ("stratified_100_high_div (q=0.050)", sub_high),
    ]:
        arrays = df_to_arrays(sub_df)
        n_opts = len(sub_df)
        print(f"\n=== Step Ladder: {ds_label} (median of {args.repeats} runs) ===")
        print(
            f"{'N':>5s} | {'Pure Py (ms/opt)':>16s} | {'NumPy .py (ms/opt)':>18s} | "
            f"{'NumPy .so (ms/opt)':>18s} | {'NumPy.py/Py':>11s} | {'Max |diff|':>10s}"
        )
        print("-" * 92)

        for N in args.ladder:
            t_py, p_py = time_median(
                lambda: price_batch_pure_python(*arrays, nsteps=N, exercise="american"),
                args.repeats,
            )
            t_np_py, p_np_py = time_median(
                lambda: run_numpy_crr_batch(crr_np_py.crr_binomial, arrays, N),
                args.repeats,
            )
            max_diff = float(np.max(np.abs(p_py - p_np_py)))
            assert max_diff < 1e-10, f"Parity mismatch at N={N}: {max_diff}"

            if crr_np_so is not None:
                t_np_so, p_np_so = time_median(
                    lambda: run_numpy_crr_batch(crr_np_so.crr_binomial, arrays, N),
                    args.repeats,
                )
                assert float(np.max(np.abs(p_py - p_np_so))) < 1e-10
                so_ms = 1e3 * t_np_so / n_opts
                so_str = f"{so_ms:18.4f}"
            else:
                t_np_so = None
                so_ms = None
                so_str = f"{'N/A':>18s}"

            py_ms = 1e3 * t_py / n_opts
            np_py_ms = 1e3 * t_np_py / n_opts
            speedup = t_py / t_np_py

            print(
                f"{N:5d} | {py_ms:16.4f} | {np_py_ms:18.4f} | "
                f"{so_str} | {speedup:10.2f}x | {max_diff:10.2e}"
            )
            results["ladder_100"].append(
                {
                    "dataset": ds_label,
                    "nsteps": N,
                    "n_opts": n_opts,
                    "pure_py_s": t_py,
                    "pure_py_ms_per_opt": py_ms,
                    "numpy_py_s": t_np_py,
                    "numpy_py_ms_per_opt": np_py_ms,
                    "numpy_so_s": t_np_so,
                    "numpy_so_ms_per_opt": so_ms,
                    "numpy_py_speedup_vs_pure_py": speedup,
                    "max_abs_diff": max_diff,
                }
            )

    # 2. Full 8,169-contract N=100 comparison (pure Python vs uncompiled NumPy vs .so)
    if not args.skip_full:
        print("\n=== Full Chain Comparison at N=100 (8,169 contracts, 1 timed run after warmup) ===")
        for ds_label, full_df in [
            ("benchmark_chain (q=0.013)", df_base),
            ("benchmark_chain_high_div (q=0.050)", df_high),
        ]:
            arrays = df_to_arrays(full_df)
            n_opts = len(full_df)

            # Warmup single option
            crr_pure_python(
                int(arrays[0][0]),
                float(arrays[1][0]),
                float(arrays[2][0]),
                float(arrays[3][0]),
                float(arrays[4][0]),
                float(arrays[5][0]),
                divrate=float(arrays[6][0]),
                nsteps=100,
                exercise="american",
            )
            t0 = time.perf_counter()
            p_py = np.asarray(
                price_batch_pure_python(*arrays, nsteps=100, exercise="american"),
                dtype=np.float64,
            )
            t_py = time.perf_counter() - t0

            crr_np_py.crr_binomial(
                int(arrays[0][0]),
                float(arrays[1][0]),
                float(arrays[2][0]),
                float(arrays[3][0]),
                float(arrays[4][0]),
                float(arrays[5][0]),
                divrate=float(arrays[6][0]),
                nsteps=100,
                exercise="american",
            )
            t0 = time.perf_counter()
            p_np_py = run_numpy_crr_batch(crr_np_py.crr_binomial, arrays, 100)
            t_np_py = time.perf_counter() - t0

            max_diff = float(np.max(np.abs(p_py - p_np_py)))
            assert max_diff < 1e-10

            print(f"\n  {ds_label}:")
            print(
                f"    v01_crr_pure_python (.py): {t_py:7.3f} s | "
                f"{n_opts / t_py:8.1f} opts/s | {1e6 * t_py / n_opts:8.1f} us/opt"
            )
            print(
                f"    crr_binomial        (.py): {t_np_py:7.3f} s | "
                f"{n_opts / t_np_py:8.1f} opts/s | {1e6 * t_np_py / n_opts:8.1f} us/opt "
                f"({t_py / t_np_py:.2f}x vs pure Py)"
            )
            results["full_chain_n100"].append(
                {
                    "dataset": ds_label,
                    "n_opts": n_opts,
                    "nsteps": 100,
                    "pure_py_s": t_py,
                    "pure_py_us_per_opt": 1e6 * t_py / n_opts,
                    "numpy_py_s": t_np_py,
                    "numpy_py_us_per_opt": 1e6 * t_np_py / n_opts,
                    "max_abs_diff": max_diff,
                }
            )

    # 3. CRR Even-Odd Sawtooth Error Diagnostic
    print("\n=== CRR Even-Odd Sawtooth Error Diagnostic ===")
    for label, row in [
        ("ATM American Put (q=0.013)", pick_atm_contract(sub_base, "put")),
        ("ATM American Call (q=0.050)", pick_atm_contract(sub_high, "call")),
    ]:
        cp = 1 if row["option_type"] == "call" else -1
        S0, K, r, T, sig, q = (
            float(row["S"]),
            float(row["K"]),
            float(row["r"]),
            float(row["T"]),
            float(row["sigma"]),
            float(row["q"]),
        )
        if "ref_price" in row.index:
            ref_val = float(row["ref_price"])
            ref_label = "frozen ref_price"
        else:
            ref_val = 0.5 * (
                fast_ref_fn(cp, S0, K, r, T, sig, divrate=q, nsteps=2000, exercise="american")
                + fast_ref_fn(cp, S0, K, r, T, sig, divrate=q, nsteps=2001, exercise="american")
            )
            ref_label = "0.5*(V(2000)+V(2001)) proxy"

        print(
            f"\n  {label}: S={S0:.2f}, K={K:.2f}, T={T:.4f}, sigma={sig:.4f}, "
            f"r={r:.3f}, q={q:.3f} | ref={ref_val:.6f} ({ref_label})"
        )
        print(f"  {'N':>4s} | {'Parity':>6s} | {'Price':>12s} | {'Signed Err':>12s} | {'Delta V(N)-V(N-1)':>17s}")
        print("  " + "-" * 62)

        prev_v = None
        rows_out = []
        for N in range(49, 61):
            val = crr_pure_python(cp, S0, K, r, T, sig, divrate=q, nsteps=N, exercise="american")
            err = val - ref_val
            dv = (val - prev_v) if prev_v is not None else float("nan")
            parity = "even" if N % 2 == 0 else "odd"
            dv_str = f"{dv:+17.6f}" if prev_v is not None else f"{'---':>17s}"
            print(f"  {N:4d} | {parity:>6s} | {val:12.6f} | {err:+12.6f} | {dv_str}")
            rows_out.append(
                {"N": N, "parity": parity, "price": val, "signed_error": err, "delta_prev": None if prev_v is None else dv}
            )
            prev_v = val
        results["sawtooth_single_contracts"][label] = {
            "S": S0,
            "K": K,
            "T": T,
            "sigma": sig,
            "r": r,
            "q": q,
            "ref_price": ref_val,
            "ref_source": ref_label,
            "steps": rows_out,
        }

    # 4. Subset RMS and Max Error across Even vs Odd ladder pairs
    print("\n=== Stratified 100-Option Subset Error vs Reference (Even vs Odd Ladder) ===")
    for ds_label, sub_df in [
        ("stratified_100_base (q=0.013)", sub_base),
        ("stratified_100_high_div (q=0.050)", sub_high),
    ]:
        ref_prices, ref_src = get_reference_prices(sub_df, fast_ref_fn)
        arrays = df_to_arrays(sub_df)
        print(f"\n  {ds_label} (ref: {ref_src}):")
        print(f"  {'N':>5s} | {'Parity':>6s} | {'RMS Error':>12s} | {'Max |Err|':>12s} | {'Mean Signed Err':>15s}")
        print("  " + "-" * 62)

        for N in [50, 51, 100, 101, 200, 201, 500, 501]:
            prices = np.asarray(
                price_batch_pure_python(*arrays, nsteps=N, exercise="american"),
                dtype=np.float64,
            )
            errs = prices - ref_prices
            rms = float(np.sqrt(np.mean(errs**2)))
            max_err = float(np.max(np.abs(errs)))
            mean_signed = float(np.mean(errs))
            parity = "even" if N % 2 == 0 else "odd"
            print(
                f"  {N:5d} | {parity:>6s} | {rms:12.6f} | {max_err:12.6f} | {mean_signed:+15.6f}"
            )
            results["sawtooth_subset_errors"].append(
                {
                    "dataset": ds_label,
                    "ref_source": ref_src,
                    "N": N,
                    "parity": parity,
                    "rms_error": rms,
                    "max_abs_error": max_err,
                    "mean_signed_error": mean_signed,
                }
            )

    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(results, indent=2) + "\n")
        print(f"\nSaved JSON benchmark results to {args.json_out}")


if __name__ == "__main__":
    main()
