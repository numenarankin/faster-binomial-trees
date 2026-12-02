"""Benchmark compiled baseline CRR binomial algorithms on N=100 across SPY benchmark chains."""

import argparse
from pathlib import Path
import sys
import time

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent.parent
PROC_DIR = ROOT.parent / "data" / "processed"
DATASETS = [
    ("benchmark_chain", PROC_DIR / "benchmark_chain.parquet"),
    ("benchmark_chain_high_div", PROC_DIR / "benchmark_chain_high_div.parquet"),
]

# Import from final-project root so compiled .so extensions are loaded.
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'engines'))
import crr_binomial as crr_binomial_mod  # noqa: E402
import enhanced_binomial_tree as enhanced_tree_mod  # noqa: E402


def verify_compiled() -> None:
    for name, mod in [
        ("crr_binomial", crr_binomial_mod),
        ("enhanced_binomial_tree", enhanced_tree_mod),
    ]:
        path = getattr(mod, "__file__", "")
        print(f"Loaded {name:24s} from {path}")
        if not path.endswith(".so"):
            raise RuntimeError(
                f"{name} is not compiled (loaded {path}). "
                f"Run scripts/compile_baselines.py first."
            )


def prepare_arrays(df: pd.DataFrame):
    callput = np.where(df["option_type"].to_numpy() == "call", 1, -1).astype(np.int64)
    S = df["S"].to_numpy(dtype=np.float64)
    K = df["K"].to_numpy(dtype=np.float64)
    r = df["r"].to_numpy(dtype=np.float64)
    T = df["T"].to_numpy(dtype=np.float64)
    sigma = df["sigma"].to_numpy(dtype=np.float64)
    q = df["q"].to_numpy(dtype=np.float64)
    return callput, S, K, r, T, sigma, q


def run_crr_binomial(arrays, nsteps: int) -> np.ndarray:
    callput, S, K, r, T, sigma, q = arrays
    n = len(S)
    out = np.empty(n, dtype=np.float64)
    fn = crr_binomial_mod.crr_binomial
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


def run_crr_tree(arrays, nsteps: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    callput, S, K, r, T, sigma, q = arrays
    n = len(S)
    am_vals = np.empty(n, dtype=np.float64)
    eu_vals = np.empty(n, dtype=np.float64)
    cv_vals = np.empty(n, dtype=np.float64)
    fn = enhanced_tree_mod.crr_tree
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
        am_vals[i] = float(res["am_value"])
        eu_vals[i] = float(res["eu_value"])
        cv_vals[i] = float(res["cv_value"])
    return am_vals, eu_vals, cv_vals


def benchmark_dataset(label: str, path: Path, nsteps: int) -> dict:
    df = pd.read_parquet(path)
    arrays = prepare_arrays(df)
    n = len(df)
    callput = arrays[0]

    # Warmup single option
    crr_binomial_mod.crr_binomial(
        int(callput[0]),
        float(arrays[1][0]),
        float(arrays[2][0]),
        float(arrays[3][0]),
        float(arrays[4][0]),
        float(arrays[5][0]),
        divrate=float(arrays[6][0]),
        nsteps=nsteps,
        exercise="american",
    )
    enhanced_tree_mod.crr_tree(
        int(callput[0]),
        float(arrays[1][0]),
        float(arrays[2][0]),
        float(arrays[3][0]),
        float(arrays[4][0]),
        float(arrays[5][0]),
        divrate=float(arrays[6][0]),
        nsteps=nsteps,
    )

    t0 = time.perf_counter()
    crr_am = run_crr_binomial(arrays, nsteps)
    t_crr = time.perf_counter() - t0

    t0 = time.perf_counter()
    tree_am, tree_eu, tree_cv = run_crr_tree(arrays, nsteps)
    t_tree = time.perf_counter() - t0

    # Verification checks
    assert np.all(np.isfinite(crr_am)), f"{label}: non-finite values in crr_binomial"
    assert np.all(np.isfinite(tree_am)), f"{label}: non-finite values in crr_tree"
    assert np.all(np.isfinite(tree_cv)), f"{label}: non-finite cv values in crr_tree"

    max_diff = float(np.max(np.abs(crr_am - tree_am)))
    assert max_diff < 1e-10, f"{label}: crr_binomial vs crr_tree mismatch {max_diff}"

    eep = tree_am - tree_eu
    min_eep = float(np.min(eep))
    assert min_eep >= -1e-11, f"{label}: American < European ({min_eep})"

    call_mask = callput == 1
    put_mask = callput == -1
    call_eep_pct = 100.0 * float(np.mean(eep[call_mask] > 1e-6))
    put_eep_pct = 100.0 * float(np.mean(eep[put_mask] > 1e-6))

    print(f"\n=== {label} (N={nsteps}, contracts={n:,}, q={df['q'].iloc[0]}) ===")
    print(
        f"  crr_binomial (compiled): {t_crr:7.3f} s | "
        f"{n / t_crr:9.1f} opts/s | {1e6 * t_crr / n:7.1f} us/opt"
    )
    print(
        f"  crr_tree     (compiled): {t_tree:7.3f} s | "
        f"{n / t_tree:9.1f} opts/s | {1e6 * t_tree / n:7.1f} us/opt"
    )
    print(f"  max |crr_binomial - crr_tree.am_value|: {max_diff:.2e}")
    print(
        f"  early exercise active (eep > 1e-6): "
        f"calls={call_eep_pct:.1f}%, puts={put_eep_pct:.1f}%"
    )

    return {
        "dataset": label,
        "contracts": n,
        "nsteps": nsteps,
        "crr_binomial_s": t_crr,
        "crr_binomial_opts_per_s": n / t_crr,
        "crr_tree_s": t_tree,
        "crr_tree_opts_per_s": n / t_tree,
        "max_diff": max_diff,
        "call_eep_pct": call_eep_pct,
        "put_eep_pct": put_eep_pct,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--nsteps", type=int, default=100, help="Binomial tree steps N")
    args = parser.parse_args()

    verify_compiled()
    for label, path in DATASETS:
        benchmark_dataset(label, path, args.nsteps)


if __name__ == "__main__":
    main()
