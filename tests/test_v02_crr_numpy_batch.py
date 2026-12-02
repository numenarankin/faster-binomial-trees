"""Unit tests for Step 3: v02_crr_numpy_batch.py."""

import importlib.util
from pathlib import Path
import sys
import unittest
import warnings

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
PROJECT_ROOT = ROOT.parent
DATA_DIR = PROJECT_ROOT / "data" / "processed"
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'engines'))

from v01_crr_pure_python import crr_pure_python, price_batch_pure_python
from v02_crr_numpy_batch import (
    _compute_chunk_size,
    crr_numpy_single,
    price_batch_numpy,
    price_batch_numpy_1d,
)


def _load_crr_binomial_py():
    """Load uncompiled crr_binomial.py explicitly (bypassing any compiled .so)."""
    spec = importlib.util.spec_from_file_location(
        "crr_binomial_py_uncompiled", ROOT / "engines" / "crr_binomial.py"
    )
    mod = importlib.util.module_from_spec(spec)
    assert spec is not None and spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


CRR_NUMPY_PY = _load_crr_binomial_py()


def _load_chain_arrays(filename: str):
    """Load a processed SPY Parquet file into 1D numpy arrays."""
    df = pd.read_parquet(DATA_DIR / filename)
    callput = np.where(df["option_type"].to_numpy() == "call", 1, -1).astype(np.int64)
    return (
        df,
        callput,
        df["S"].to_numpy(dtype=np.float64),
        df["K"].to_numpy(dtype=np.float64),
        df["r"].to_numpy(dtype=np.float64),
        df["T"].to_numpy(dtype=np.float64),
        df["sigma"].to_numpy(dtype=np.float64),
        df["q"].to_numpy(dtype=np.float64),
    )


def _extract_extreme_rows(df: pd.DataFrame) -> pd.DataFrame:
    """Extract verified extreme SPY contracts from a benchmark chain DataFrame."""
    p_crit = df["T"] * ((df["r"] - df["q"]) / df["sigma"]) ** 2
    vol_sqrt_t = df["sigma"] * np.sqrt(df["T"])
    indices = [
        int(df["sigma"].idxmin()),
        int(df["sigma"].idxmax()),
        int(df["K"].idxmin()),
        int(df["K"].idxmax()),
        int(p_crit.idxmax()),
        int(vol_sqrt_t.idxmax()),
    ]
    # Include deep-ITM SPY idx=5429 ($382 call, Audit Fix A.6) when present
    if len(df) > 5429:
        indices.append(5429)
    unique_indices = list(dict.fromkeys(indices))
    return df.iloc[unique_indices].reset_index(drop=True)


class TestV02CrrNumpyBatch(unittest.TestCase):
    def test_single_parity_with_v01_and_crr_binomial(self):
        """1D single-option parity against v01_crr_pure_python and uncompiled crr_binomial.py."""
        for callput in (1, -1, 0):
            for exercise in ("american", "european"):
                for q in (0.0, 0.013, 0.050):
                    for borrow_cost in (0.0, 0.005):
                        for nsteps in (1, 50, 100, 101):
                            S0 = 100.0
                            K = 95.0 if callput >= 0 else 105.0
                            r = 0.045
                            T = 0.5
                            vola = 0.25

                            p_v02 = crr_numpy_single(
                                callput,
                                S0,
                                K,
                                r,
                                T,
                                vola,
                                divrate=q,
                                borrow_cost=borrow_cost,
                                nsteps=nsteps,
                                exercise=exercise,
                            )
                            p_v01 = crr_pure_python(
                                callput,
                                S0,
                                K,
                                r,
                                T,
                                vola,
                                divrate=q,
                                borrow_cost=borrow_cost,
                                nsteps=nsteps,
                                exercise=exercise,
                            )
                            p_orig = CRR_NUMPY_PY.crr_binomial(
                                callput,
                                S0,
                                K,
                                r,
                                T,
                                vola,
                                divrate=q,
                                borrow_cost=borrow_cost,
                                nsteps=nsteps,
                                exercise=exercise,
                            )
                            self.assertIsInstance(p_v02, float)
                            self.assertLessEqual(abs(p_v02 - p_v01), 1e-11)
                            self.assertLessEqual(abs(p_v02 - p_orig), 1e-11)

    def test_batch_2d_parity_on_stratified_100(self):
        """2D and 1D batch parity against v01 on both stratified 100-option SPY subsets."""
        for filename in (
            "stratified_100_chain.parquet",
            "stratified_100_high_div.parquet",
        ):
            _, cp, S, K, r, T, sigma, q = _load_chain_arrays(filename)
            for nsteps in (50, 100, 200):
                for exercise in ("american", "european"):
                    v01 = np.asarray(
                        price_batch_pure_python(
                            cp, S, K, r, T, sigma, q, nsteps=nsteps, exercise=exercise
                        ),
                        dtype=np.float64,
                    )
                    v02_2d = price_batch_numpy(
                        cp, S, K, r, T, sigma, q, nsteps=nsteps, exercise=exercise
                    )
                    v02_1d = price_batch_numpy_1d(
                        cp, S, K, r, T, sigma, q, nsteps=nsteps, exercise=exercise
                    )

                    for arr in (v02_2d, v02_1d):
                        self.assertIsInstance(arr, np.ndarray)
                        self.assertEqual(arr.dtype, np.float64)
                        self.assertEqual(arr.shape, (100,))
                        self.assertTrue(arr.flags["C_CONTIGUOUS"])
                        self.assertTrue(np.all(np.isfinite(arr)))
                        self.assertTrue(
                            np.allclose(arr, v01, atol=1e-11, rtol=1e-12),
                            msg=(
                                f"Parity mismatch on {filename} N={nsteps} {exercise}: "
                                f"max abs diff={float(np.max(np.abs(arr - v01))):.3e}"
                            ),
                        )

    def test_chunk_size_invariance(self):
        """Outputs are invariant across explicit chunk_size and max_memory_mb settings."""
        _, cp, S, K, r, T, sigma, q = _load_chain_arrays("stratified_100_chain.parquet")
        for exercise in ("american", "european"):
            ref = price_batch_numpy(
                cp,
                S,
                K,
                r,
                T,
                sigma,
                q,
                nsteps=50,
                exercise=exercise,
                chunk_size=100,
            )
            for chunk_size in (1, 7, 16, 33, 64, 100, 500, None):
                got = price_batch_numpy(
                    cp,
                    S,
                    K,
                    r,
                    T,
                    sigma,
                    q,
                    nsteps=50,
                    exercise=exercise,
                    chunk_size=chunk_size,
                )
                self.assertLessEqual(float(np.max(np.abs(got - ref))), 1e-13)

            for max_memory_mb in (0.001, 0.1, 2.0, 16.0):
                got = price_batch_numpy(
                    cp,
                    S,
                    K,
                    r,
                    T,
                    sigma,
                    q,
                    nsteps=50,
                    exercise=exercise,
                    chunk_size=None,
                    max_memory_mb=max_memory_mb,
                )
                self.assertLessEqual(float(np.max(np.abs(got - ref))), 1e-13)

    def test_compute_chunk_size_formula(self):
        """_compute_chunk_size matches exact binary MiB formula for American and European."""
        expected_am_8169 = {
            50: 1291,
            100: 650,
            200: 326,
            500: 130,
            1000: 65,
            2000: 32,
            5000: 13,
        }
        for nsteps, expected_b in expected_am_8169.items():
            got = _compute_chunk_size(8169, nsteps, "american", max_memory_mb=2.0)
            self.assertEqual(got, expected_b)

        for nsteps in (50, 100, 200, 500, 2000, 5000):
            for exercise in ("american", "european"):
                bytes_per_opt = (
                    8 * (4 * nsteps + 3)
                    if exercise == "american"
                    else 16 * (nsteps + 1)
                )
                for n_opts in (1, 5, 100, 8169):
                    for max_memory_mb in (0.0001, 0.5, 2.0, 16.0):
                        budget_bytes = int(max_memory_mb * 1024 * 1024)
                        expected = max(1, min(n_opts, budget_bytes // bytes_per_opt))
                        B = _compute_chunk_size(
                            n_opts, nsteps, exercise, max_memory_mb=max_memory_mb
                        )
                        self.assertEqual(B, expected)
                        self.assertGreaterEqual(B, 1)
                        self.assertLessEqual(B, n_opts)
                        if B > 1:
                            self.assertLessEqual(B * bytes_per_opt, budget_bytes)

    def test_extreme_spy_rows(self):
        """Verified extreme SPY contracts price cleanly with parity and dominance."""
        for filename in (
            "benchmark_chain.parquet",
            "benchmark_chain_high_div.parquet",
        ):
            df = pd.read_parquet(DATA_DIR / filename)
            ext = _extract_extreme_rows(df)
            cp = np.where(ext["option_type"].to_numpy() == "call", 1, -1).astype(
                np.int64
            )
            S = ext["S"].to_numpy(dtype=np.float64)
            K = ext["K"].to_numpy(dtype=np.float64)
            r = ext["r"].to_numpy(dtype=np.float64)
            T = ext["T"].to_numpy(dtype=np.float64)
            sigma = ext["sigma"].to_numpy(dtype=np.float64)
            q = ext["q"].to_numpy(dtype=np.float64)
            xi = np.where(cp >= 0, 1.0, -1.0)
            intrinsic = np.maximum(xi * (S - K), 0.0)

            for nsteps in (100, 500):
                with warnings.catch_warnings(record=True) as caught:
                    warnings.simplefilter("always")
                    am = price_batch_numpy(
                        cp, S, K, r, T, sigma, q, nsteps=nsteps, exercise="american"
                    )
                    eu = price_batch_numpy(
                        cp, S, K, r, T, sigma, q, nsteps=nsteps, exercise="european"
                    )
                runtime_warns = [
                    w for w in caught if issubclass(w.category, RuntimeWarning)
                ]
                self.assertEqual(runtime_warns, [])

                v01_am = np.asarray(
                    price_batch_pure_python(
                        cp, S, K, r, T, sigma, q, nsteps=nsteps, exercise="american"
                    ),
                    dtype=np.float64,
                )
                v01_eu = np.asarray(
                    price_batch_pure_python(
                        cp, S, K, r, T, sigma, q, nsteps=nsteps, exercise="european"
                    ),
                    dtype=np.float64,
                )

                self.assertTrue(np.all(np.isfinite(am)))
                self.assertTrue(np.all(np.isfinite(eu)))
                self.assertTrue(
                    np.allclose(am, v01_am, atol=1e-11, rtol=1e-12),
                    msg=(
                        f"American extreme-row parity mismatch on {filename} N={nsteps}: "
                        f"max abs diff={float(np.max(np.abs(am - v01_am))):.3e}"
                    ),
                )
                self.assertTrue(
                    np.allclose(eu, v01_eu, atol=1e-11, rtol=1e-12),
                    msg=(
                        f"European extreme-row parity mismatch on {filename} N={nsteps}: "
                        f"max abs diff={float(np.max(np.abs(eu - v01_eu))):.3e}"
                    ),
                )
                self.assertTrue(np.all(am >= intrinsic - 1e-11))
                self.assertTrue(np.all(eu >= -1e-12))
                self.assertTrue(np.all(am >= eu - 1e-11))

    def test_small_log_u_expm1_sinh_branch(self):
        """Small log_u (< 1e-6, down to ~1e-17) uses expm1/sinh with zero warnings."""
        cp = np.array([1, -1, 1, -1, 1, -1], dtype=np.int64)
        S = np.array([100.0, 100.0, 100.0, 100.0, 100.0, 100.0], dtype=np.float64)
        K = np.array([95.0, 105.0, 95.0, 105.0, 110.0, 90.0], dtype=np.float64)
        r = np.full(6, 0.05, dtype=np.float64)
        q = np.full(6, 0.05, dtype=np.float64)
        T = np.ones(6, dtype=np.float64)
        # log_u = sigma / sqrt(100) -> 1e-7 and 1e-17 (where u == d == 1.0 in float64)
        sigma = np.array([1e-6, 1e-6, 1e-16, 1e-16, 1e-16, 1e-16], dtype=np.float64)
        nsteps = 100

        xi = np.where(cp >= 0, 1.0, -1.0)
        intrinsic = np.maximum(xi * (S - K), 0.0)
        disc_intrinsic = np.exp(-r * T) * intrinsic

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            eu_batch = price_batch_numpy(
                cp, S, K, r, T, sigma, q, nsteps=nsteps, exercise="european"
            )
            am_batch = price_batch_numpy(
                cp, S, K, r, T, sigma, q, nsteps=nsteps, exercise="american"
            )
            eu_1d = price_batch_numpy_1d(
                cp, S, K, r, T, sigma, q, nsteps=nsteps, exercise="european"
            )
            am_1d = price_batch_numpy_1d(
                cp, S, K, r, T, sigma, q, nsteps=nsteps, exercise="american"
            )
            eu_singles = np.array(
                [
                    crr_numpy_single(
                        int(cp[i]),
                        float(S[i]),
                        float(K[i]),
                        float(r[i]),
                        float(T[i]),
                        float(sigma[i]),
                        divrate=float(q[i]),
                        nsteps=nsteps,
                        exercise="european",
                    )
                    for i in range(len(S))
                ],
                dtype=np.float64,
            )
            am_singles = np.array(
                [
                    crr_numpy_single(
                        int(cp[i]),
                        float(S[i]),
                        float(K[i]),
                        float(r[i]),
                        float(T[i]),
                        float(sigma[i]),
                        divrate=float(q[i]),
                        nsteps=nsteps,
                        exercise="american",
                    )
                    for i in range(len(S))
                ],
                dtype=np.float64,
            )

        runtime_warns = [w for w in caught if issubclass(w.category, RuntimeWarning)]
        self.assertEqual(runtime_warns, [])

        for arr in (eu_batch, am_batch, eu_1d, am_1d, eu_singles, am_singles):
            self.assertTrue(np.all(np.isfinite(arr)))

        self.assertLessEqual(float(np.max(np.abs(eu_batch - disc_intrinsic))), 1e-9)
        self.assertLessEqual(float(np.max(np.abs(am_batch - intrinsic))), 1e-9)
        self.assertLessEqual(float(np.max(np.abs(eu_batch - eu_singles))), 1e-12)
        self.assertLessEqual(float(np.max(np.abs(am_batch - am_singles))), 1e-12)
        self.assertLessEqual(float(np.max(np.abs(eu_1d - eu_singles))), 1e-13)
        self.assertLessEqual(float(np.max(np.abs(am_1d - am_singles))), 1e-13)

        # Mixed batch combining normal (log_u >= 1e-6) and small (log_u < 1e-6) contracts
        mix_cp = np.array([1, -1, 1, -1], dtype=np.int64)
        mix_S = np.array([100.0, 100.0, 100.0, 100.0], dtype=np.float64)
        mix_K = np.array([95.0, 105.0, 95.0, 105.0], dtype=np.float64)
        mix_r = np.array([0.05, 0.05, 0.045, 0.045], dtype=np.float64)
        mix_q = np.array([0.05, 0.05, 0.013, 0.050], dtype=np.float64)
        mix_T = np.array([1.0, 1.0, 0.5, 0.75], dtype=np.float64)
        mix_sigma = np.array([1e-16, 1e-6, 0.20, 0.35], dtype=np.float64)

        for exercise in ("american", "european"):
            with warnings.catch_warnings(record=True) as caught_mix:
                warnings.simplefilter("always")
                got_mix = price_batch_numpy(
                    mix_cp,
                    mix_S,
                    mix_K,
                    mix_r,
                    mix_T,
                    mix_sigma,
                    mix_q,
                    nsteps=100,
                    exercise=exercise,
                )
            runtime_warns_mix = [
                w for w in caught_mix if issubclass(w.category, RuntimeWarning)
            ]
            self.assertEqual(runtime_warns_mix, [])
            indiv = np.array(
                [
                    crr_numpy_single(
                        int(mix_cp[i]),
                        float(mix_S[i]),
                        float(mix_K[i]),
                        float(mix_r[i]),
                        float(mix_T[i]),
                        float(mix_sigma[i]),
                        divrate=float(mix_q[i]),
                        nsteps=100,
                        exercise=exercise,
                    )
                    for i in range(4)
                ],
                dtype=np.float64,
            )
            self.assertLessEqual(float(np.max(np.abs(got_mix - indiv))), 1e-12)

    def test_put_call_parity(self):
        """Batch European put-call parity: C - P == S*exp(-q*T) - K*exp(-r*T)."""
        S = np.array([100.0, 100.0, 689.17, 50.0, 250.0], dtype=np.float64)
        K = np.array([95.0, 105.0, 690.0, 55.0, 200.0], dtype=np.float64)
        r = np.array([0.045, 0.05, 0.045, 0.03, 0.06], dtype=np.float64)
        q = np.array([0.0, 0.02, 0.013, 0.05, 0.08], dtype=np.float64)
        T = np.array([0.25, 0.75, 1.0, 0.5, 1.5], dtype=np.float64)
        sigma = np.array([0.20, 0.22, 0.18, 0.35, 0.25], dtype=np.float64)

        calls = price_batch_numpy(
            np.ones(len(S)), S, K, r, T, sigma, q, nsteps=150, exercise="european"
        )
        puts = price_batch_numpy(
            -np.ones(len(S)), S, K, r, T, sigma, q, nsteps=150, exercise="european"
        )
        rhs = S * np.exp(-q * T) - K * np.exp(-r * T)
        self.assertLessEqual(float(np.max(np.abs((calls - puts) - rhs))), 1e-10)

    def test_american_dominance(self):
        """American puts (r > 0) and high-dividend American calls (q > r) exceed European."""
        # American puts with r > 0
        S_p = np.array([100.0, 100.0, 100.0], dtype=np.float64)
        K_p = np.array([105.0, 115.0, 125.0], dtype=np.float64)
        r_p = np.array([0.05, 0.05, 0.06], dtype=np.float64)
        q_p = np.array([0.0, 0.01, 0.0], dtype=np.float64)
        T_p = np.array([1.0, 1.0, 0.75], dtype=np.float64)
        sig_p = np.array([0.20, 0.25, 0.20], dtype=np.float64)
        cp_p = np.full(3, -1, dtype=np.int64)

        am_puts = price_batch_numpy(
            cp_p, S_p, K_p, r_p, T_p, sig_p, q_p, nsteps=100, exercise="american"
        )
        eu_puts = price_batch_numpy(
            cp_p, S_p, K_p, r_p, T_p, sig_p, q_p, nsteps=100, exercise="european"
        )
        self.assertTrue(np.all(am_puts > eu_puts))

        # High-dividend American calls with q > r
        S_c = np.array([100.0, 120.0, 150.0], dtype=np.float64)
        K_c = np.array([95.0, 100.0, 120.0], dtype=np.float64)
        r_c = np.array([0.03, 0.04, 0.045], dtype=np.float64)
        q_c = np.array([0.07, 0.08, 0.09], dtype=np.float64)
        T_c = np.array([1.0, 1.0, 1.0], dtype=np.float64)
        sig_c = np.array([0.20, 0.25, 0.22], dtype=np.float64)
        cp_c = np.ones(3, dtype=np.int64)

        am_calls = price_batch_numpy(
            cp_c, S_c, K_c, r_c, T_c, sig_c, q_c, nsteps=100, exercise="american"
        )
        eu_calls = price_batch_numpy(
            cp_c, S_c, K_c, r_c, T_c, sig_c, q_c, nsteps=100, exercise="european"
        )
        self.assertTrue(np.all(am_calls > eu_calls))

    def test_no_div_call_equals_european(self):
        """Non-dividend American calls (q = 0, r >= 0) match European calls within 1e-12."""
        S = np.array([100.0, 100.0, 150.0, 689.17], dtype=np.float64)
        K = np.array([95.0, 105.0, 120.0, 690.0], dtype=np.float64)
        r = np.array([0.05, 0.045, 0.03, 0.045], dtype=np.float64)
        T = np.array([1.0, 0.5, 0.75, 0.25], dtype=np.float64)
        sigma = np.array([0.25, 0.20, 0.30, 0.18], dtype=np.float64)
        q = np.zeros(4, dtype=np.float64)
        cp = np.ones(4, dtype=np.int64)

        am = price_batch_numpy(
            cp, S, K, r, T, sigma, q, nsteps=100, exercise="american"
        )
        eu = price_batch_numpy(
            cp, S, K, r, T, sigma, q, nsteps=100, exercise="european"
        )
        self.assertLessEqual(float(np.max(np.abs(am - eu))), 1e-12)

    def test_empty_batch_and_nsteps_one(self):
        """Empty batches return shape (0,) float64; nsteps=1 matches v01."""
        empty = np.array([], dtype=np.float64)
        for fn in (price_batch_numpy, price_batch_numpy_1d):
            for exercise in ("american", "european"):
                out = fn(
                    empty, empty, empty, empty, empty, empty, empty, nsteps=100, exercise=exercise
                )
                self.assertIsInstance(out, np.ndarray)
                self.assertEqual(out.dtype, np.float64)
                self.assertEqual(out.shape, (0,))

        # Empty batch must still validate scalar arguments
        with self.assertRaises(ValueError):
            price_batch_numpy(empty, empty, empty, empty, empty, empty, empty, nsteps=0)
        with self.assertRaises(ValueError):
            price_batch_numpy(
                empty, empty, empty, empty, empty, empty, empty, exercise="bermudan"
            )
        with self.assertRaises(ValueError):
            price_batch_numpy(
                empty, empty, empty, empty, empty, empty, empty, chunk_size=0
            )
        with self.assertRaises(ValueError):
            price_batch_numpy(
                empty, empty, empty, empty, empty, empty, empty, max_memory_mb=0.0
            )

        # nsteps=1 parity
        cp = [1, -1]
        S = [100.0, 100.0]
        K = [95.0, 105.0]
        r = [0.05, 0.05]
        T = [0.5, 0.5]
        sigma = [0.25, 0.25]
        q = [0.01, 0.02]
        for exercise in ("american", "european"):
            v01 = np.asarray(
                price_batch_pure_python(cp, S, K, r, T, sigma, q, nsteps=1, exercise=exercise),
                dtype=np.float64,
            )
            v02 = price_batch_numpy(cp, S, K, r, T, sigma, q, nsteps=1, exercise=exercise)
            v02_1d = price_batch_numpy_1d(cp, S, K, r, T, sigma, q, nsteps=1, exercise=exercise)
            self.assertLessEqual(float(np.max(np.abs(v02 - v01))), 1e-12)
            self.assertLessEqual(float(np.max(np.abs(v02_1d - v01))), 1e-12)

    def test_non_contiguous_lists_and_int8_callput(self):
        """Non-contiguous slices, Python lists, and int8 callput arrays succeed cleanly."""
        base_cp = np.array([1, -1, 0, -1, 1, -1], dtype=np.int8)
        base_S = np.array([100.0, 102.0, 105.0, 98.0, 110.0, 95.0], dtype=np.float64)
        base_K = np.array([95.0, 105.0, 100.0, 100.0, 105.0, 100.0], dtype=np.float64)
        base_r = np.array([0.045] * 6, dtype=np.float64)
        base_T = np.array([0.5, 0.75, 1.0, 0.25, 0.5, 0.8], dtype=np.float64)
        base_sig = np.array([0.2, 0.22, 0.18, 0.25, 0.3, 0.19], dtype=np.float64)
        base_q = np.array([0.013, 0.05, 0.0, 0.02, 0.05, 0.013], dtype=np.float64)

        # Strided non-contiguous views
        cp_s = base_cp[::2]
        S_s = base_S[::2]
        K_s = base_K[::2]
        r_s = base_r[::2]
        T_s = base_T[::2]
        sig_s = base_sig[::2]
        q_s = base_q[::2]
        self.assertFalse(S_s.flags["C_CONTIGUOUS"])

        ref = price_batch_numpy(
            cp_s.copy(),
            S_s.copy(),
            K_s.copy(),
            r_s.copy(),
            T_s.copy(),
            sig_s.copy(),
            q_s.copy(),
            nsteps=50,
            exercise="american",
        )
        got_strided = price_batch_numpy(
            cp_s, S_s, K_s, r_s, T_s, sig_s, q_s, nsteps=50, exercise="american"
        )
        got_lists = price_batch_numpy(
            cp_s.tolist(),
            S_s.tolist(),
            K_s.tolist(),
            r_s.tolist(),
            T_s.tolist(),
            sig_s.tolist(),
            q_s.tolist(),
            nsteps=50,
            exercise="american",
        )
        got_1d = price_batch_numpy_1d(
            cp_s, S_s, K_s, r_s, T_s, sig_s, q_s, nsteps=50, exercise="american"
        )

        for arr in (got_strided, got_lists, got_1d):
            self.assertEqual(arr.dtype, np.float64)
            self.assertTrue(arr.flags["C_CONTIGUOUS"])
            self.assertLessEqual(float(np.max(np.abs(arr - ref))), 1e-13)

    def test_batch_validation_errors(self):
        """Batch APIs raise ValueError on invalid shapes, types, domains, and p bounds."""
        cp = [1, -1]
        S = [100.0, 100.0]
        K = [95.0, 105.0]
        r = [0.05, 0.05]
        T = [1.0, 1.0]
        sig = [0.2, 0.2]
        q = [0.01, 0.01]

        # Invalid nsteps and exercise (both batch functions)
        for fn in (price_batch_numpy, price_batch_numpy_1d):
            for bad_nsteps in (0, -10, True, False, 1.5):
                with self.assertRaises(ValueError):
                    fn(cp, S, K, r, T, sig, q, nsteps=bad_nsteps)
            for bad_ex in ("bermudan", "AMERICAN", ""):
                with self.assertRaises(ValueError):
                    fn(cp, S, K, r, T, sig, q, exercise=bad_ex)

        # Invalid chunk_size and max_memory_mb
        for bad_chunk in (0, -5, True, False, 2.5):
            with self.assertRaises(ValueError):
                price_batch_numpy(cp, S, K, r, T, sig, q, chunk_size=bad_chunk)
        for bad_mem in (0.0, -1.0, float("nan"), float("inf"), True, False, "2.0"):
            with self.assertRaises(ValueError):
                price_batch_numpy(cp, S, K, r, T, sig, q, max_memory_mb=bad_mem)

        # 0D scalar and 2D matrix inputs
        with self.assertRaises(ValueError):
            price_batch_numpy(1, 100.0, 100.0, 0.05, 1.0, 0.2, 0.01)
        with self.assertRaises(ValueError):
            price_batch_numpy(
                np.ones((2, 1)),
                np.full((2, 1), 100.0),
                np.full((2, 1), 100.0),
                np.full((2, 1), 0.05),
                np.full((2, 1), 1.0),
                np.full((2, 1), 0.2),
                np.full((2, 1), 0.01),
            )

        # Mismatched array lengths
        with self.assertRaises(ValueError):
            price_batch_numpy([1], S, K, r, T, sig, q)
        with self.assertRaises(ValueError):
            price_batch_numpy_1d(cp, [100.0], K, r, T, sig, q)

        # Non-numeric or bool callput and float arrays (must raise ValueError, never TypeError)
        for bad_cp in (["call", "put"], [None, 1], [True, False], [object(), 1]):
            with self.assertRaises(ValueError):
                price_batch_numpy(bad_cp, S, K, r, T, sig, q)
            with self.assertRaises(ValueError):
                price_batch_numpy_1d(bad_cp, S, K, r, T, sig, q)

        with self.assertRaises(ValueError):
            price_batch_numpy(cp, np.array([True, True]), K, r, T, sig, q)
        with self.assertRaises(ValueError):
            price_batch_numpy(cp, S, [None, 100.0], r, T, sig, q)
        with self.assertRaises(ValueError):
            price_batch_numpy(cp, S, K, r, T, ["bad", "0.2"], q)

        # Non-positive S, K, T, sigma (global index 1)
        for idx, kwargs_patch in enumerate(
            [
                ([100.0, 0.0], K, T, sig),
                ([100.0, -5.0], K, T, sig),
                (S, [95.0, 0.0], T, sig),
                (S, K, [1.0, -0.1], sig),
                (S, K, T, [0.2, 0.0]),
            ]
        ):
            S_b, K_b, T_b, sig_b = kwargs_patch
            with self.assertRaises(ValueError) as ctx:
                price_batch_numpy(cp, S_b, K_b, r, T_b, sig_b, q)
            self.assertIn("1", str(ctx.exception))

        # NaN / Inf in every array parameter
        for bad_val in (float("nan"), float("inf"), float("-inf")):
            with self.assertRaises(ValueError):
                price_batch_numpy([1.0, bad_val], S, K, r, T, sig, q)
            with self.assertRaises(ValueError):
                price_batch_numpy(cp, [100.0, bad_val], K, r, T, sig, q)
            with self.assertRaises(ValueError):
                price_batch_numpy(cp, S, K, [0.05, bad_val], T, sig, q)
            with self.assertRaises(ValueError):
                price_batch_numpy(cp, S, K, r, T, sig, [0.01, bad_val])

        # Risk-neutral probability p outside (0, 1): worst SPY row at global index 2, nsteps=10
        bad_p_cp = [1, -1, 1, -1]
        bad_p_S = [100.0, 100.0, 689.17, 100.0]
        bad_p_K = [100.0, 100.0, 385.0, 100.0]
        bad_p_r = [0.045, 0.045, 0.045, 0.045]
        bad_p_T = [0.5, 0.5, 2.515068, 0.5]
        bad_p_sig = [0.2, 0.2, 0.014880, 0.2]
        bad_p_q = [0.013, 0.013, 0.013, 0.013]

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            with self.assertRaises(ValueError) as ctx:
                price_batch_numpy(
                    bad_p_cp,
                    bad_p_S,
                    bad_p_K,
                    bad_p_r,
                    bad_p_T,
                    bad_p_sig,
                    bad_p_q,
                    nsteps=10,
                )
        runtime_warns = [w for w in caught if issubclass(w.category, RuntimeWarning)]
        self.assertEqual(runtime_warns, [])
        self.assertIn("2", str(ctx.exception))

        # Degenerate small log_u where 2 * sinh(log_u) underflows to 0.0
        with warnings.catch_warnings(record=True) as caught_deg:
            warnings.simplefilter("always")
            with self.assertRaises(ValueError):
                price_batch_numpy(
                    [1], [100.0], [100.0], [0.05], [1.0], [1e-323], [0.05], nsteps=100
                )
        runtime_warns_deg = [
            w for w in caught_deg if issubclass(w.category, RuntimeWarning)
        ]
        self.assertEqual(runtime_warns_deg, [])

    def test_scalar_validation_errors(self):
        """crr_numpy_single enforces strict domain, bool, type, finiteness, and p checks."""
        for bad_nsteps in (0, -1, True, False, 1.5):
            with self.assertRaises(ValueError):
                crr_numpy_single(1, 100.0, 100.0, 0.05, 1.0, 0.2, nsteps=bad_nsteps)

        with self.assertRaises(ValueError):
            crr_numpy_single(1, 100.0, 100.0, 0.05, 1.0, 0.2, exercise="bermudan")

        for bad_cp in ("call", None, True, False, float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                crr_numpy_single(bad_cp, 100.0, 100.0, 0.05, 1.0, 0.2)

        # Bool rejected on every numeric parameter
        with self.assertRaises(ValueError):
            crr_numpy_single(1, True, 100.0, 0.05, 1.0, 0.2)
        with self.assertRaises(ValueError):
            crr_numpy_single(1, 100.0, True, 0.05, 1.0, 0.2)
        with self.assertRaises(ValueError):
            crr_numpy_single(1, 100.0, 100.0, False, 1.0, 0.2)
        with self.assertRaises(ValueError):
            crr_numpy_single(1, 100.0, 100.0, 0.05, True, 0.2)
        with self.assertRaises(ValueError):
            crr_numpy_single(1, 100.0, 100.0, 0.05, 1.0, True)
        with self.assertRaises(ValueError):
            crr_numpy_single(1, 100.0, 100.0, 0.05, 1.0, 0.2, divrate=False)
        with self.assertRaises(ValueError):
            crr_numpy_single(1, 100.0, 100.0, 0.05, 1.0, 0.2, borrow_cost=True)

        # Non-numeric raises ValueError, never TypeError
        with self.assertRaises(ValueError):
            crr_numpy_single(1, None, 100.0, 0.05, 1.0, 0.2)
        with self.assertRaises(ValueError):
            crr_numpy_single(1, 100.0, "bad", 0.05, 1.0, 0.2)

        # Non-positive S0, K, time, vola
        for args in (
            (1, 0.0, 100.0, 0.05, 1.0, 0.2),
            (1, -10.0, 100.0, 0.05, 1.0, 0.2),
            (1, 100.0, 0.0, 0.05, 1.0, 0.2),
            (1, 100.0, 100.0, 0.05, 0.0, 0.2),
            (1, 100.0, 100.0, 0.05, 1.0, -0.2),
        ):
            with self.assertRaises(ValueError):
                crr_numpy_single(*args)

        # NaN / Inf in r, divrate, borrow_cost
        for bad_val in (float("nan"), float("inf"), float("-inf")):
            with self.assertRaises(ValueError):
                crr_numpy_single(1, 100.0, 100.0, bad_val, 1.0, 0.2)
            with self.assertRaises(ValueError):
                crr_numpy_single(1, 100.0, 100.0, 0.05, 1.0, 0.2, divrate=bad_val)
            with self.assertRaises(ValueError):
                crr_numpy_single(1, 100.0, 100.0, 0.05, 1.0, 0.2, borrow_cost=bad_val)

        # p outside (0, 1)
        with self.assertRaises(ValueError):
            crr_numpy_single(
                1, 689.17, 385.0, 0.045, 2.515068, 0.014880, divrate=0.013, nsteps=10
            )

    def test_pre_exp_overflow_guards(self):
        """Pre-exp overflow guards catch large log_u, S < 1.0 bypass, and extreme rates with zero warnings."""
        cases = [
            # (label, S, K, r, T, sigma, q, nsteps)
            ("large_log_u_n1", 100.0, 100.0, 0.05, 1.0, 1000.0, 0.01, 1),
            # S < 1.0 bypass: nsteps * log_u = 711.0 > 700, log(S) + 711.0 = 697.18 < 700
            ("s_lt_1_bypass", 1e-6, 1e-6, 0.05, 1.0, 71.1, 0.01, 100),
            # Extreme discount / drift
            ("extreme_r", 100.0, 100.0, 1000.0, 1.0, 0.2, 0.0, 1),
            ("extreme_drift_q", 100.0, 100.0, 0.0, 1.0, 0.2, 1000.0, 1),
            # log(S) + nsteps * log_u > 700 while nsteps * log_u <= 700
            ("large_S_plus_nlogu", 1e300, 1e300, 0.05, 1.0, 2.0, 0.01, 100),
        ]

        for label, S_bad, K_bad, r_bad, T_bad, sig_bad, q_bad, nsteps in cases:
            with self.subTest(case=label):
                # Place overflowing contract at global index 1 in a 3-contract batch
                cp = [1, 1, -1]
                S = [100.0, S_bad, 100.0]
                K = [100.0, K_bad, 100.0]
                r = [0.05, r_bad, 0.05]
                T = [1.0, T_bad, 1.0]
                sig = [0.2, sig_bad, 0.2]
                q = [0.01, q_bad, 0.01]

                with warnings.catch_warnings(record=True) as caught:
                    warnings.simplefilter("always")
                    with self.assertRaises(OverflowError) as ctx_2d:
                        price_batch_numpy(cp, S, K, r, T, sig, q, nsteps=nsteps)
                    with self.assertRaises(OverflowError):
                        price_batch_numpy_1d(cp, S, K, r, T, sig, q, nsteps=nsteps)
                    with self.assertRaises(OverflowError):
                        crr_numpy_single(
                            1,
                            S_bad,
                            K_bad,
                            r_bad,
                            T_bad,
                            sig_bad,
                            divrate=q_bad,
                            nsteps=nsteps,
                        )

                runtime_warns = [
                    w for w in caught if issubclass(w.category, RuntimeWarning)
                ]
                self.assertEqual(runtime_warns, [])
                self.assertIn("1", str(ctx_2d.exception))


if __name__ == "__main__":
    unittest.main()
