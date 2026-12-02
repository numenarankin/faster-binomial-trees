"""Step 2 unit test suite: PDE oracle, cross-validators, metrics, and atomic Parquet tests."""

from decimal import Decimal, getcontext
import inspect
import io
import math
from pathlib import Path
import sys
import tempfile
import tokenize
import unittest

import numpy as np
import pandas as pd
from scipy.special import erfc as scipy_erfc

ROOT = Path(__file__).resolve().parent.parent
SCRIPTS_DIR = ROOT / "scripts" / "data"
PROC_DIR = ROOT.parent / "data" / "processed"

BASE_PATH = PROC_DIR / "benchmark_chain.parquet"
HIGH_DIV_PATH = PROC_DIR / "benchmark_chain_high_div.parquet"
SUBSET_BASE_PATH = PROC_DIR / "stratified_100_chain.parquet"
SUBSET_HIGH_DIV_PATH = PROC_DIR / "stratified_100_high_div.parquet"

sys.path.insert(0, str(SCRIPTS_DIR))
import _reference_oracle as oracle  # noqa: E402
from accuracy_metrics import (  # noqa: E402
    compute_error_metrics,
    find_min_steps_for_tolerance,
    time_batch_median,
)
from compute_reference_prices import (  # noqa: E402
    EXTREME_SPY_INDICES,
    atomic_write_parquet,
    cn_howard_scipy,
    df_to_arrays,
    rannacher_time_grid,
)


def _exact_tian_decimal(r: float, q: float, sigma: float, dt: float) -> tuple[float, float, float]:
    """50-digit reference Tian (1993) parameters independent of float64 algebra."""
    getcontext().prec = 50
    d_r = Decimal(str(r))
    d_q = Decimal(str(q))
    d_sig = Decimal(str(sigma))
    d_dt = Decimal(str(dt))
    M = ((d_r - d_q) * d_dt).exp()
    V = (d_sig * d_sig * d_dt).exp()
    eps = V - Decimal(1)
    w = (eps * (eps + Decimal(4))).sqrt()
    u = Decimal("0.5") * M * V * (V + Decimal(1) + w)
    d = Decimal("2") * M * V / (V + Decimal(1) + w)
    p = (M - d) / (u - d)
    return float(u), float(d), float(p)


class TestReferenceOracleAndMetrics(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.df_base = pd.read_parquet(BASE_PATH)
        cls.df_high = pd.read_parquet(HIGH_DIV_PATH)
        cls.sub_base = pd.read_parquet(SUBSET_BASE_PATH)
        cls.sub_high = pd.read_parquet(SUBSET_HIGH_DIV_PATH)

    # 1. Rannacher Time Exactness, Brennan-Schwartz vs SciPy Howard, and 2nd-order ratio
    def test_rannacher_time_grid_sums_to_exact_T(self) -> None:
        for T in (0.021917808219178082, 0.5, 2.515068493150685):
            for m_steps in (4, 100, 400, 800):
                steps = rannacher_time_grid(T, m_steps)
                self.assertEqual(len(steps), m_steps + 2)
                total_dt = sum(dt for dt, _, _ in steps)
                self.assertLess(abs(total_dt - T), 1e-15)
                self.assertLess(abs(steps[-1][2] - T), 1e-15)
                self.assertEqual([th for _, th, _ in steps[:4]], [1.0, 1.0, 1.0, 1.0])
                self.assertTrue(all(th == 0.5 for _, th, _ in steps[4:]))

    def test_brennan_schwartz_matches_scipy_howard_lcp(self) -> None:
        test_indices = [0, 51, 3974, 5429, 8167]
        for df in (self.df_base, self.df_high):
            sub = df.iloc[test_indices]
            cp, S, K, r, T, sig, q = df_to_arrays(sub)
            bs_prices = oracle.pde_cn_bs_batch(
                cp, S, K, r, T, sig, q,
                nx=2000, m_steps=400, exercise="american", n_threads=1,
            )
            for k_i in range(len(test_indices)):
                howard = cn_howard_scipy(
                    int(cp[k_i]), float(S[k_i]), float(K[k_i]), float(r[k_i]),
                    float(q[k_i]), float(sig[k_i]), float(T[k_i]),
                    nx=2000, m_steps=400, exercise="american",
                )
                self.assertLess(
                    abs(float(bs_prices[k_i]) - howard),
                    1e-10,
                    f"Howard vs BS mismatch on idx={test_indices[k_i]} q={q[k_i]}",
                )

        # Synthetic early-exercise boundary and European stress cases (Audit Fix 4a)
        stress_cases = [
            (-1, 50.0, 100.0, 0.05, 0.0, 0.20, 1.0, "american"),
            (1, 150.0, 100.0, 0.01, 0.08, 0.20, 1.0, "american"),
            (-1, 90.0, 100.0, 0.05, 0.0, 0.02, 0.25, "american"),
            (-1, 80.0, 100.0, 0.06, 0.01, 0.15, 0.75, "european"),
            (1, 120.0, 100.0, 0.02, 0.07, 0.15, 0.75, "european"),
        ]
        for cp_i, S0, K0, r0, q0, sig0, T0, ex in stress_cases:
            bs_val = float(
                oracle.pde_cn_bs_batch(
                    np.array([cp_i], dtype=np.int8),
                    np.array([S0]), np.array([K0]), np.array([r0]),
                    np.array([T0]), np.array([sig0]), np.array([q0]),
                    nx=400, m_steps=80, exercise=ex, n_threads=1,
                )[0]
            )
            howard_val = cn_howard_scipy(
                cp_i, S0, K0, r0, q0, sig0, T0,
                nx=400, m_steps=80, exercise=ex,
            )
            self.assertTrue(math.isfinite(howard_val))
            self.assertLess(abs(bs_val - howard_val), 1e-10)

    def test_pde_cubic_interp_clamp_and_dirichlet_boundary_update(self) -> None:
        """Verify i_lo clamping to [1, Nx-2] and per-step Dirichlet updates V[0], V[Nx] (Audit Fix 4b)."""
        # Case 1: Deep-ITM European put on coarse grid (nx=20) so x0 sits in [x_0, x_1] -> i_lo=0 clamps to 1
        cp_p = np.array([-1], dtype=np.int8)
        S_p, K_p, r_p, q_p, sig_p, T_p = 10.0, 100.0, 0.10, 0.0, 0.005, 1.0
        bs_p = float(
            oracle.pde_cn_bs_batch(
                cp_p, np.array([S_p]), np.array([K_p]), np.array([r_p]),
                np.array([T_p]), np.array([sig_p]), np.array([q_p]),
                nx=20, m_steps=10, exercise="european", n_threads=1,
            )[0]
        )
        hw_p = cn_howard_scipy(-1, S_p, K_p, r_p, q_p, sig_p, T_p, nx=20, m_steps=10, exercise="european")
        bsm_p = float(
            oracle.bsm_european_batch(
                cp_p, np.array([S_p]), np.array([K_p]), np.array([r_p]),
                np.array([T_p]), np.array([sig_p]), np.array([q_p]),
            )[0]
        )
        self.assertTrue(math.isfinite(bs_p))
        self.assertLess(abs(bs_p - hw_p), 1e-10)
        # True BSM is ~80.48; stale V[0] stuck at initial payoff would sit near ~90.0
        self.assertLess(bs_p, 82.5)
        self.assertLess(abs(bs_p - bsm_p), 1.0)

        # Case 2: Deep-ITM European call on coarse grid (nx=20) so x0 sits in [x_{Nx-1}, x_Nx] -> i_lo=19 clamps to 18
        cp_c = np.array([1], dtype=np.int8)
        S_c, K_c, r_c, q_c, sig_c, T_c = 1000.0, 100.0, 0.01, 0.20, 0.02, 0.25
        bs_c = float(
            oracle.pde_cn_bs_batch(
                cp_c, np.array([S_c]), np.array([K_c]), np.array([r_c]),
                np.array([T_c]), np.array([sig_c]), np.array([q_c]),
                nx=20, m_steps=10, exercise="european", n_threads=1,
            )[0]
        )
        hw_c = cn_howard_scipy(1, S_c, K_c, r_c, q_c, sig_c, T_c, nx=20, m_steps=10, exercise="european")
        bsm_c = float(
            oracle.bsm_european_batch(
                cp_c, np.array([S_c]), np.array([K_c]), np.array([r_c]),
                np.array([T_c]), np.array([sig_c]), np.array([q_c]),
            )[0]
        )
        self.assertTrue(math.isfinite(bs_c))
        self.assertLess(abs(bs_c - hw_c), 1e-10)
        # True BSM is ~851.48; stale V[Nx] stuck at initial payoff would sit near ~900.0
        self.assertLess(bs_c, 875.0)
        self.assertLess(abs(bs_c - bsm_c), 15.0)

        # Case 3: American mode on both edge-bracket contracts remains finite and matches Howard
        for cp_i, S0, K0, r0, q0, sig0, T0 in (
            (-1, S_p, K_p, r_p, q_p, sig_p, T_p),
            (1, S_c, K_c, r_c, q_c, sig_c, T_c),
        ):
            bs_am = float(
                oracle.pde_cn_bs_batch(
                    np.array([cp_i], dtype=np.int8),
                    np.array([S0]), np.array([K0]), np.array([r0]),
                    np.array([T0]), np.array([sig0]), np.array([q0]),
                    nx=20, m_steps=10, exercise="american", n_threads=1,
                )[0]
            )
            hw_am = cn_howard_scipy(cp_i, S0, K0, r0, q0, sig0, T0, nx=20, m_steps=10, exercise="american")
            self.assertTrue(math.isfinite(bs_am))
            self.assertLess(abs(bs_am - hw_am), 1e-10)
            intr = max(cp_i * (S0 - K0), 0.0)
            self.assertGreaterEqual(bs_am, intr - 1e-10)

    def test_european_never_arbitrage_clamped(self) -> None:
        """Verify arbitrage clamping applies ONLY to American options, never European (Audit Fix 4c)."""
        # Both contracts have true European BSM far below intrinsic (50.0):
        # Put: BSM ~ 35.21 < 50.0; High-div Call: BSM ~ 24.79 < 50.0
        cp = np.array([-1, 1], dtype=np.int8)
        S = np.array([50.0, 150.0])
        K = np.array([100.0, 100.0])
        r = np.array([0.08, 0.01])
        T = np.array([2.0, 2.0])
        sig = np.array([0.20, 0.20])
        q = np.array([0.0, 0.10])

        bsm = oracle.bsm_european_batch(cp, S, K, r, T, sig, q)
        intr = np.maximum(cp.astype(np.float64) * (S - K), 0.0)
        self.assertTrue(np.all(bsm < intr - 10.0))

        pde_eu, clamp_count = oracle.pde_cn_bs_richardson_batch(
            cp, S, K, r, T, sig, q,
            nx_coarse=400, m_coarse=80, exercise="european", n_threads=1,
        )
        self.assertEqual(clamp_count, 0)
        self.assertTrue(np.all(pde_eu < intr - 10.0))
        self.assertLess(float(np.max(np.abs(pde_eu - bsm))), 1e-5)

        for idx in range(2):
            sc_eu = oracle.pde_cn_bs_richardson_scalar(
                int(cp[idx]), float(S[idx]), float(K[idx]), float(r[idx]),
                float(T[idx]), float(sig[idx]), float(q[idx]),
                nx_coarse=400, m_coarse=80, exercise="european",
            )
            self.assertLess(sc_eu, float(intr[idx]) - 10.0)
            self.assertLess(abs(sc_eu - float(bsm[idx])), 1e-5)

        lr_eu, fb = oracle.lr_plain_richardson_batch(
            cp, S, K, r, T, sig, q, exercise="european", n_threads=1,
        )
        self.assertEqual(fb, 0)
        self.assertTrue(np.all(lr_eu < intr - 10.0))
        self.assertLess(float(np.max(np.abs(lr_eu - bsm))), 1e-5)

        tian_eu = oracle.tian_bbsr_batch(
            cp, S, K, r, T, sig, q, n_coarse=250, exercise="european", n_threads=1,
        )
        self.assertTrue(np.all(tian_eu < intr - 10.0))
        self.assertLess(float(np.max(np.abs(tian_eu - bsm))), 1e-4)

        # Contrast: American prices MUST be >= max(intrinsic, BSM)
        pde_am, _ = oracle.pde_cn_bs_richardson_batch(
            cp, S, K, r, T, sig, q,
            nx_coarse=400, m_coarse=80, exercise="american", n_threads=1,
        )
        self.assertTrue(np.all(pde_am >= np.maximum(intr, bsm) - 1e-12))

    def test_pde_second_order_convergence_ratio(self) -> None:
        # idx=8167 (deep-ITM put) + near-ATM put (q=0.013) + near-ATM call (q=0.050)
        cases = [
            self.df_base.iloc[8167],
            self.df_base[self.df_base["option_type"] == "put"].iloc[1500],
            self.df_high[self.df_high["option_type"] == "call"].iloc[1500],
        ]
        for row in cases:
            cp = np.array([1 if row["option_type"] == "call" else -1], dtype=np.int8)
            S = np.array([float(row["S"])])
            K = np.array([float(row["K"])])
            r = np.array([float(row["r"])])
            T = np.array([float(row["T"])])
            sig = np.array([float(row["sigma"])])
            q = np.array([float(row["q"])])
            v1 = float(oracle.pde_cn_bs_batch(cp, S, K, r, T, sig, q, nx=1000, m_steps=200, n_threads=1)[0])
            v2 = float(oracle.pde_cn_bs_batch(cp, S, K, r, T, sig, q, nx=2000, m_steps=400, n_threads=1)[0])
            v3 = float(oracle.pde_cn_bs_batch(cp, S, K, r, T, sig, q, nx=4000, m_steps=800, n_threads=1)[0])
            if abs(v3 - v2) > 1e-8:
                ratio = (v2 - v1) / (v3 - v2)
                self.assertGreaterEqual(ratio, 3.7)
                self.assertLessEqual(ratio, 4.3)

    # 2. European Analytical BSM Exactness Tests
    def test_bsm_put_call_parity_and_left_tail(self) -> None:
        sub = self.sub_base
        _, S, K, r, T, sig, q = df_to_arrays(sub)
        ones = np.ones(len(sub), dtype=np.int8)
        calls = oracle.bsm_european_batch(ones, S, K, r, T, sig, q)
        puts = oracle.bsm_european_batch(-ones, S, K, r, T, sig, q)
        parity_err = np.max(np.abs((calls - puts) - (S * np.exp(-q * T) - K * np.exp(-r * T))))
        self.assertLess(float(parity_err), 1e-12)

        # Left-tail check against scipy.special.erfc on deep-OTM call
        S0, K0, r0, q0, sig0, T0 = 100.0, 200.0, 0.05, 0.01, 0.15, 0.5
        v = sig0 * math.sqrt(T0)
        d1 = (math.log(S0 / K0) + (r0 - q0 + 0.5 * sig0 * sig0) * T0) / v
        d2 = d1 - v
        expected = (
            S0 * math.exp(-q0 * T0) * 0.5 * float(scipy_erfc(-d1 / math.sqrt(2.0)))
            - K0 * math.exp(-r0 * T0) * 0.5 * float(scipy_erfc(-d2 / math.sqrt(2.0)))
        )
        got = float(
            oracle.bsm_european_batch(
                np.array([1], dtype=np.int8),
                np.array([S0]), np.array([K0]), np.array([r0]),
                np.array([T0]), np.array([sig0]), np.array([q0]),
            )[0]
        )
        self.assertLess(abs(got - expected), 1e-15)

        # Tiny sigma * sqrt(T) < 1e-12 forward-limit guard
        tiny_c = float(
            oracle.bsm_european_batch(
                np.array([1], dtype=np.int8),
                np.array([110.0]), np.array([100.0]), np.array([0.05]),
                np.array([1.0]), np.array([1e-14]), np.array([0.01]),
            )[0]
        )
        expected_tiny = math.exp(-0.05) * max(110.0 * math.exp(0.04) - 100.0, 0.0)
        self.assertTrue(math.isfinite(tiny_c))
        self.assertLess(abs(tiny_c - expected_tiny), 1e-12)

    def test_pde_and_lr_european_exactness(self) -> None:
        for sub in (self.sub_base, self.sub_high):
            cp, S, K, r, T, sig, q = df_to_arrays(sub)
            bsm = oracle.bsm_european_batch(cp, S, K, r, T, sig, q)

            pde_eu, clamp_count = oracle.pde_cn_bs_richardson_batch(
                cp, S, K, r, T, sig, q,
                nx_coarse=2000, m_coarse=400, exercise="european", n_threads=0,
            )
            self.assertEqual(clamp_count, 0)
            m_pde = compute_error_metrics(pde_eu, bsm)
            self.assertLessEqual(m_pde["rms_error"], 1e-7)
            self.assertLessEqual(m_pde["max_abs_error"], 1e-6)

            lr_eu, fb = oracle.lr_plain_batch(
                cp, S, K, r, T, sig, q,
                nsteps=5001, exercise="european", n_threads=0,
            )
            self.assertEqual(fb, 0)
            m_lr = compute_error_metrics(lr_eu, bsm)
            self.assertLessEqual(m_lr["rms_error"], 1e-7)
            self.assertLessEqual(m_lr["max_abs_error"], 1e-6)

    # 3. American Put-Call Symmetry Tests (McDonald-Schroder 1998)
    def test_american_put_call_symmetry(self) -> None:
        sample_idx = sorted(set(EXTREME_SPY_INDICES) | set(range(100, 1400, 100)))[:20]
        for df in (self.df_base, self.df_high):
            sub = df.iloc[sample_idx]
            cp, S, K, r, T, sig, q = df_to_arrays(sub)

            # PDE R23: non-trivial check (< 5e-6)
            p_orig, _ = oracle.pde_cn_bs_richardson_batch(
                cp, S, K, r, T, sig, q, nx_coarse=2000, m_coarse=400, n_threads=0
            )
            p_dual, _ = oracle.pde_cn_bs_richardson_batch(
                -cp, K, S, q, T, sig, r, nx_coarse=2000, m_coarse=400, n_threads=0
            )
            self.assertLess(float(np.max(np.abs(p_orig - p_dual))), 5e-6)

            # Tian BBSR: non-trivial check (< 2e-4)
            t_orig = oracle.tian_bbsr_batch(cp, S, K, r, T, sig, q, n_coarse=2500, n_threads=0)
            t_dual = oracle.tian_bbsr_batch(-cp, K, S, q, T, sig, r, n_coarse=2500, n_threads=0)
            self.assertLess(float(np.max(np.abs(t_orig - t_dual))), 2e-4)

            # Plain LR at N=5001 (fb==0 on all 20 rows incl. idx=5429): relative algebraic symmetry < 1e-11
            l_orig, fb_orig = oracle.lr_plain_batch(cp, S, K, r, T, sig, q, nsteps=5001, n_threads=0)
            l_dual, fb_dual = oracle.lr_plain_batch(-cp, K, S, q, T, sig, r, nsteps=5001, n_threads=0)
            self.assertEqual(fb_orig, 0)
            self.assertEqual(fb_dual, 0)
            rel_sym = np.abs(l_orig - l_dual) / np.maximum(1.0, np.abs(l_orig))
            self.assertLess(float(np.max(rel_sym)), 1e-11)

    # 4. Stabilized Peizer-Pratt, Cancellation-Free Tian, LR Richardson Weights & Fallback Guards
    def test_peizer_pratt_stability_and_symmetry(self) -> None:
        for z in (0.0, 1e-8, 0.5, 5.0, 50.0, 178.823, 200.0):
            hp, hbp = oracle.pp2_pair_scalar(z, 5001)
            hm, hbm = oracle.pp2_pair_scalar(-z, 5001)
            self.assertLess(abs((hp + hbp) - 1.0), 1e-15)
            self.assertLess(abs(hp - hbm), 1e-15)
            self.assertLess(abs(hbp - hm), 1e-15)

        # Martingale check on SPY idx=5429
        row = self.df_base.iloc[5429]
        S0, K0, r0, q0, sig0, T0 = (
            float(row["S"]), float(row["K"]), float(row["r"]),
            float(row["q"]), float(row["sigma"]), float(row["T"]),
        )
        N = 5001
        v_tot = sig0 * math.sqrt(T0)
        d1 = (math.log(S0 / K0) + (r0 - q0 + 0.5 * sig0 * sig0) * T0) / v_tot
        d2 = d1 - v_tot
        p, pbar = oracle.pp2_pair_scalar(d2, N)
        pp, ppbar = oracle.pp2_pair_scalar(d1, N)
        R = math.exp((r0 - q0) * (T0 / N))
        u = R * pp / p
        d = R * ppbar / pbar
        self.assertLess(abs(p * u + pbar * d - R), 1e-14)

    def test_tian_cancellation_free_moments_and_precision(self) -> None:
        """Verify Audit Fix A.2: exact zero-cancellation p and d against 50-digit Decimal."""
        cases = (
            (0.045, 0.013, 0.01488, 0.0219178082 / 5000.0),
            (0.045, 0.013, 1e-4, 0.01 / 5000.0),
            (0.045, 0.013, 1e-5, 1e-4),
            (0.045, 0.013, 1e-6, 1e-4),
        )
        for r0, q0, sig0, dt in cases:
            u, d, p = oracle.tian_params_scalar(r0, q0, sig0, dt)
            u_ex, d_ex, p_ex = _exact_tian_decimal(r0, q0, sig0, dt)

            self.assertGreater(p, 0.0)
            self.assertLess(p, 0.5)
            self.assertGreater(u, d)
            self.assertGreater(d, 0.0)

            # Naive p = (1 - 0.5*V*(V+1-w)) / (V*w) loses 7-8 digits here (~1e-9 to 1e-8 error)
            self.assertLess(
                abs(p - p_ex), 1e-15,
                f"Tian p cancellation error at sigma={sig0}, dt={dt}: got={p!r}, exact={p_ex!r}",
            )
            self.assertLess(abs(u - u_ex), 1e-14)
            self.assertLess(abs(d - d_ex), 1e-14)

            M = math.exp((r0 - q0) * dt)
            V = math.exp(sig0 * sig0 * dt)
            m1 = p * u + (1.0 - p) * d
            m2 = p * u * u + (1.0 - p) * d * d
            m3 = p * u**3 + (1.0 - p) * d**3
            self.assertLess(abs(m1 - M), 1e-14)
            self.assertLess(abs(m2 - M * M * V), 1e-14)
            self.assertLess(abs(m3 - M**3 * V**3), 1e-13)

    def test_lr_richardson_generalized_weights_and_n_half(self) -> None:
        """Verify Audit Fix B.3: canonical N_half = ((N - 2) // 2) | 1 and exact generalized weights."""
        expected_pairs = [(11, 5), (51, 25), (101, 49), (2001, 999), (5001, 2499)]
        for n_fine, n_half in expected_pairs:
            self.assertEqual(((n_fine - 2) // 2) | 1, n_half)

        # ATM put well away from intrinsic/BSM floor so American arbitrage clamp does not fire
        cp = np.array([-1], dtype=np.int8)
        S = np.array([100.0])
        K = np.array([100.0])
        r = np.array([0.05])
        T = np.array([1.0])
        sig = np.array([0.25])
        q = np.array([0.01])

        sig_params = inspect.signature(oracle.lr_plain_richardson_batch).parameters

        for exercise in ("american", "european"):
            if "n_fine" in sig_params and (
                "n_coarse" not in sig_params or sig_params["n_coarse"].default is None
            ):
                n_fine = 11
                n_coarse = ((n_fine - 2) // 2) | 1
                got_arr, fb = oracle.lr_plain_richardson_batch(
                    cp, S, K, r, T, sig, q,
                    n_fine=n_fine, exercise=exercise, n_threads=1,
                )
            elif "n_fine" in sig_params and "n_coarse" in sig_params:
                n_fine = 11
                n_coarse = ((n_fine - 2) // 2) | 1
                got_arr, fb = oracle.lr_plain_richardson_batch(
                    cp, S, K, r, T, sig, q,
                    n_coarse=n_coarse, n_fine=n_fine, exercise=exercise, n_threads=1,
                )
            else:
                # Signature takes n_coarse only; call with n_coarse=5 and detect odd n_fine pair
                n_coarse = 5
                got_arr, fb = oracle.lr_plain_richardson_batch(
                    cp, S, K, r, T, sig, q,
                    n_coarse=n_coarse, exercise=exercise, n_threads=1,
                )
                # Identify which odd n_fine in {9, 11, 13} corresponds to this call
                v_c_tmp, _ = oracle.lr_plain_batch(
                    cp, S, K, r, T, sig, q, nsteps=n_coarse, exercise=exercise, n_threads=1
                )
                best_nf = None
                best_err = float("inf")
                for cand_nf in (11, 9, 13):
                    v_f_tmp, _ = oracle.lr_plain_batch(
                        cp, S, K, r, T, sig, q, nsteps=cand_nf, exercise=exercise, n_threads=1
                    )
                    if exercise == "american":
                        pred_tmp = (cand_nf * float(v_f_tmp[0]) - n_coarse * float(v_c_tmp[0])) / (cand_nf - n_coarse)
                    else:
                        pred_tmp = (
                            cand_nf * cand_nf * float(v_f_tmp[0])
                            - n_coarse * n_coarse * float(v_c_tmp[0])
                        ) / (cand_nf * cand_nf - n_coarse * n_coarse)
                    err_tmp = abs(float(got_arr[0]) - pred_tmp)
                    if err_tmp < best_err:
                        best_err = err_tmp
                        best_nf = cand_nf
                n_fine = best_nf

            self.assertEqual(fb, 0)
            v_coarse_arr, _ = oracle.lr_plain_batch(
                cp, S, K, r, T, sig, q, nsteps=n_coarse, exercise=exercise, n_threads=1
            )
            v_fine_arr, _ = oracle.lr_plain_batch(
                cp, S, K, r, T, sig, q, nsteps=n_fine, exercise=exercise, n_threads=1
            )
            vc = float(v_coarse_arr[0])
            vf = float(v_fine_arr[0])
            got = float(got_arr[0])

            if exercise == "american":
                expected = (n_fine * vf - n_coarse * vc) / (n_fine - n_coarse)
            else:
                expected = (n_fine * n_fine * vf - n_coarse * n_coarse * vc) / (
                    n_fine * n_fine - n_coarse * n_coarse
                )
            naive = 2.0 * vf - vc

            self.assertLess(
                abs(got - expected),
                1e-12,
                f"LR Richardson ({exercise}) did not use exact generalized weights for ({n_coarse}, {n_fine})",
            )
            self.assertGreater(
                abs(got - naive),
                1e-5,
                f"LR Richardson ({exercise}) appears to use naive 2*V_fine - V_coarse weights",
            )

    def test_lr_fallback_and_logspace_overflow_guards(self) -> None:
        # Extreme OTM at nsteps=5 triggers Tian fallback cleanly
        prices, fb = oracle.lr_plain_batch(
            np.array([1], dtype=np.int8),
            np.array([100.0]), np.array([1000.0]), np.array([0.05]),
            np.array([0.05]), np.array([0.10]), np.array([0.0]),
            nsteps=5, exercise="american", n_threads=1,
        )
        self.assertEqual(fb, 1)
        self.assertTrue(np.isfinite(prices[0]))
        self.assertGreaterEqual(prices[0], 0.0)

        # Extreme sigma & large N exceeding N*(log_u - log_d) >= 600 takes direct log-space path
        prices_hi, _ = oracle.lr_plain_batch(
            np.array([-1], dtype=np.int8),
            np.array([100.0]), np.array([100.0]), np.array([0.05]),
            np.array([25.0]), np.array([3.5]), np.array([0.01]),
            nsteps=2001, exercise="american", n_threads=1,
        )
        self.assertTrue(np.isfinite(prices_hi[0]))
        self.assertGreater(prices_hi[0], 0.0)

    # 5. Multi-Engine Cross-Validation on Extreme SPY Rows
    def test_extreme_spy_rows_cross_validation(self) -> None:
        idx_list = list(EXTREME_SPY_INDICES)
        for df in (self.df_base, self.df_high):
            sub = df.iloc[idx_list]
            cp, S, K, r, T, sig, q = df_to_arrays(sub)
            pde, _ = oracle.pde_cn_bs_richardson_batch(cp, S, K, r, T, sig, q, n_threads=0)
            lr_r, fb = oracle.lr_plain_richardson_batch(cp, S, K, r, T, sig, q, n_threads=0)
            tian_r = oracle.tian_bbsr_batch(cp, S, K, r, T, sig, q, n_threads=0)
            bsm = oracle.bsm_european_batch(cp, S, K, r, T, sig, q)

            self.assertEqual(fb, 0)
            self.assertTrue(np.all(np.isfinite(pde)))
            self.assertTrue(np.all(np.isfinite(lr_r)))
            self.assertTrue(np.all(np.isfinite(tian_r)))

            for k_i, row_idx in enumerate(idx_list):
                tol = 3e-4 if row_idx == 8167 else 5e-5
                self.assertLessEqual(abs(float(pde[k_i] - lr_r[k_i])), tol)
                self.assertLessEqual(abs(float(pde[k_i] - tian_r[k_i])), tol)
                intr = max(float(cp[k_i]) * (float(S[k_i]) - float(K[k_i])), 0.0)
                self.assertGreaterEqual(float(pde[k_i]), max(intr, float(bsm[k_i])) - 1e-12)

    # 6. Audit Fix A.3 (No fmax), Audit Fix B.4 (Unified Build & Hygiene), Style Rules
    def test_no_c99_fmax_and_packaging_hygiene(self) -> None:
        pyx_path = ROOT / "scripts" / "data" / "_reference_oracle.pyx"
        pyx_src = pyx_path.read_text(encoding="utf-8")

        # Tokenize .pyx to verify zero C99 fmax identifiers in code (ignoring comments/strings)
        fmax_tokens = [
            tok
            for tok in tokenize.generate_tokens(io.StringIO(pyx_src).readline)
            if tok.type == tokenize.NAME and tok.string == "fmax"
        ]
        self.assertEqual(
            fmax_tokens, [],
            f"C99 fmax is forbidden (Audit Fix A.3); found at lines {[t.start[0] for t in fmax_tokens]}",
        )

        # Unified build & packaging hygiene (Audit Fix B.4)
        self.assertTrue((ROOT / "scripts" / "build" / "build_cython.py").is_file())
        self.assertEqual(
            Path(oracle.__file__).resolve().parent,
            SCRIPTS_DIR.resolve(),
            "Compiled _reference_oracle extension must live inside scripts/",
        )
        self.assertEqual(
            list(ROOT.glob("_reference_oracle*.so")),
            [],
            "No duplicate _reference_oracle*.so allowed in repo root",
        )
        self.assertEqual(
            [p for p in ROOT.rglob("*.md") if p != ROOT / "README.md"],
            [],
            "No .md files allowed inside faster-binomial-trees/",
        )
        self.assertEqual(
            list(SCRIPTS_DIR.glob("*.html")),
            [],
            "No stray Cython .html annotations allowed in scripts/",
        )

        # Strict zero em-dash check across Step 2 files
        for path in (
            pyx_path,
            ROOT / "scripts" / "data" / "accuracy_metrics.py",
            SCRIPTS_DIR / "compute_reference_prices.py",
            Path(__file__).resolve(),
        ):
            text = path.read_text(encoding="utf-8")
            self.assertNotIn("\u2014", text, f"Em dash found in {path.name}")

    # 7. Input Validation, OpenMP Determinism, Metrics & Tempdir Atomic Parquet Integrity
    def test_input_validation_and_dtype_compatibility(self) -> None:
        arr1 = np.array([100.0])
        with self.assertRaises(ValueError):
            oracle.pde_cn_bs_batch(np.array([0]), arr1, arr1, np.array([0.05]), np.array([1.0]), np.array([0.2]), np.array([0.0]))
        with self.assertRaises(ValueError):
            oracle.pde_cn_bs_batch(np.array([2]), arr1, arr1, np.array([0.05]), np.array([1.0]), np.array([0.2]), np.array([0.0]))
        with self.assertRaises(ValueError):
            oracle.pde_cn_bs_batch(np.array([1]), arr1, arr1, np.array([0.05]), np.array([1.0]), np.array([0.2]), np.array([0.0]), nx=101)
        with self.assertRaises(ValueError):
            oracle.lr_plain_batch(np.array([1]), arr1, arr1, np.array([0.05]), np.array([1.0]), np.array([0.2]), np.array([0.0]), nsteps=100)
        with self.assertRaises(ValueError):
            oracle.pde_cn_bs_batch(np.array([1]), np.array([-100.0]), arr1, np.array([0.05]), np.array([1.0]), np.array([0.2]), np.array([0.0]))
        with self.assertRaises(ValueError):
            oracle.pde_cn_bs_batch(np.array([1]), np.array([np.nan]), arr1, np.array([0.05]), np.array([1.0]), np.array([0.2]), np.array([0.0]))
        with self.assertRaises(ValueError):
            oracle.pde_cn_bs_batch(np.array([1]), arr1, arr1, np.array([0.05]), np.array([1.0]), np.array([np.inf]), np.array([0.0]))
        with self.assertRaises(ValueError):
            oracle.pde_cn_bs_batch(np.array([1]), arr1, arr1, np.array([0.05]), np.array([1.0]), np.array([0.2]), np.array([0.0]), n_threads=-1)
        with self.assertRaises(ValueError):
            oracle.pde_cn_bs_batch(np.array([1]), arr1, arr1, np.array([0.05]), np.array([1.0]), np.array([0.2]), np.array([0.0]), exercise="bermudan")

        # int8 vs int64 callput identical
        cp, S, K, r, T, sig, q = df_to_arrays(self.sub_base.iloc[:10])
        p_i8 = oracle.pde_cn_bs_batch(cp.astype(np.int8), S, K, r, T, sig, q, nx=200, m_steps=40, n_threads=1)
        p_i64 = oracle.pde_cn_bs_batch(cp.astype(np.int64), S, K, r, T, sig, q, nx=200, m_steps=40, n_threads=1)
        np.testing.assert_array_equal(p_i8, p_i64)

    def test_openmp_determinism(self) -> None:
        cp, S, K, r, T, sig, q = df_to_arrays(self.sub_base)
        p1, c1 = oracle.pde_cn_bs_richardson_batch(cp, S, K, r, T, sig, q, nx_coarse=400, m_coarse=80, n_threads=1)
        p0, c0 = oracle.pde_cn_bs_richardson_batch(cp, S, K, r, T, sig, q, nx_coarse=400, m_coarse=80, n_threads=0)
        self.assertEqual(c1, c0)
        self.assertEqual(float(np.max(np.abs(p1 - p0))), 0.0)

    def test_accuracy_metrics_helpers(self) -> None:
        # Non-adjacent pair rejected; adjacent pair accepted
        self.assertIsNone(
            find_min_steps_for_tolerance([(100, 9e-5), (200, 8e-5)], tol=1e-4, require_consecutive_pair=True)
        )
        self.assertEqual(
            find_min_steps_for_tolerance([(200, 8e-5), (101, 8e-5), (100, 9e-5)], tol=1e-4, require_consecutive_pair=True),
            100,
        )
        self.assertEqual(
            find_min_steps_for_tolerance([(200, 8e-5), (100, 9e-5)], tol=1e-4, require_consecutive_pair=False),
            100,
        )
        m = compute_error_metrics(
            np.array([1.0, 0.01]),
            np.array([1.0, 0.02]),
            callput=np.array([1, -1]),
            mape_price_floor=0.05,
        )
        self.assertEqual(m["mape_count"], 1)
        self.assertAlmostEqual(m["filtered_mape"], 0.0)
        self.assertIsNone(m["puts"]["filtered_mape"])
        self.assertEqual(m["n_total"], 2)
        self.assertEqual(m["n_nan_or_inf"], 0)

        elapsed, arr = time_batch_median(lambda: np.array([1.0, 2.0]), repeats=3, warmup=1)
        self.assertGreaterEqual(elapsed, 0.0)
        np.testing.assert_array_equal(arr, np.array([1.0, 2.0]))

    def test_atomic_parquet_freeze_in_tempdir(self) -> None:
        """Verify atomic Parquet freezing, idempotency, bounds, and subset parity strictly in tempdir."""
        with tempfile.TemporaryDirectory() as tmpdir_str:
            tmpdir = Path(tmpdir_str)
            for tag, src_df in (("base", self.df_base), ("high", self.df_high)):
                sample_idx = sorted(set(EXTREME_SPY_INDICES) | set(range(0, 500, 25)))[:25]
                df_full = src_df.iloc[sample_idx].reset_index(drop=True).copy()
                if "ref_price" in df_full.columns:
                    df_full = df_full.drop(columns=["ref_price"])
                orig_cols = list(df_full.columns)

                sub_positions = [0, 3, 7, 12, 18, 24]
                df_sub = df_full.iloc[sub_positions].reset_index(drop=True).copy()
                df_sub["orig_row_idx"] = np.array(sub_positions, dtype=np.int64)

                full_target = tmpdir / f"benchmark_chain_{tag}.parquet"
                sub_target = tmpdir / f"stratified_subset_{tag}.parquet"

                cp, S, K, r, T, sig, q = df_to_arrays(df_full)
                ref_prices, _ = oracle.pde_cn_bs_richardson_batch(
                    cp, S, K, r, T, sig, q,
                    nx_coarse=400, m_coarse=80, exercise="american", n_threads=0,
                )

                # Write twice to verify idempotency (replaces ref_price without duplicating columns)
                for _ in range(2):
                    df_full["ref_price"] = ref_prices.astype(np.float64)
                    df_sub["ref_price"] = df_full["ref_price"].to_numpy()[
                        df_sub["orig_row_idx"].to_numpy(dtype=np.int64)
                    ]
                    atomic_write_parquet(df_full, full_target)
                    atomic_write_parquet(df_sub, sub_target)

                # Zero stray .tmp.parquet files
                self.assertEqual(list(tmpdir.glob("*.tmp.parquet")), [])

                re_full = pd.read_parquet(full_target)
                re_sub = pd.read_parquet(sub_target)

                self.assertEqual(list(re_full.columns), orig_cols + ["ref_price"])
                self.assertEqual(len(re_full), len(df_full))
                self.assertEqual(re_full["ref_price"].dtype, np.float64)
                self.assertEqual(re_sub["ref_price"].dtype, np.float64)

                ref = re_full["ref_price"].to_numpy()
                self.assertTrue(np.all(np.isfinite(ref)))

                bsm = oracle.bsm_european_batch(cp, S, K, r, T, sig, q)
                intr = np.maximum(cp.astype(np.float64) * (S - K), 0.0)
                ub = np.where(cp >= 0, S, K)
                self.assertGreaterEqual(float(np.min(ref - intr)), -1e-12)
                self.assertGreaterEqual(float(np.min(ref - bsm)), -1e-12)
                self.assertLessEqual(float(np.max(ref - ub)), 1e-12)

                orig_idx = re_sub["orig_row_idx"].to_numpy(dtype=np.int64)
                self.assertEqual(
                    float(np.max(np.abs(re_sub["ref_price"].to_numpy() - ref[orig_idx]))),
                    0.0,
                )


if __name__ == "__main__":
    unittest.main()
