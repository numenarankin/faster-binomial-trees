"""Unit tests for Step 11: v11_lr_otm_truncated (Chen-Joshi OTM tolerance truncation)."""

import math
from pathlib import Path
import re
import sys
import unittest

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
PROJECT_ROOT = ROOT.parent
DATA_DIR = PROJECT_ROOT / "data" / "processed"

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'engines'))

import v09_batch_parallel_lr as v09
import v11_lr_otm_truncated as v11


def _bs_price(
    callput: int, S: float, K: float, r: float, T: float, sigma: float, q: float
) -> float:
    """Analytical Black-Scholes European option price via math.erfc."""
    xi = 1.0 if callput > 0 else -1.0
    if T <= 0.0:
        return max(xi * (S - K), 0.0)
    if sigma <= 0.0:
        return max(xi * (S * math.exp(-q * T) - K * math.exp(-r * T)), 0.0)
    vol_sqrt_t = sigma * math.sqrt(T)
    d1 = (math.log(S / K) + (r - q + 0.5 * sigma * sigma) * T) / vol_sqrt_t
    d2 = d1 - vol_sqrt_t
    inv_sqrt2 = 1.0 / math.sqrt(2.0)
    if callput > 0:
        nd1 = 0.5 * math.erfc(-d1 * inv_sqrt2)
        nd2 = 0.5 * math.erfc(-d2 * inv_sqrt2)
        return max(0.0, S * math.exp(-q * T) * nd1 - K * math.exp(-r * T) * nd2)
    nmd1 = 0.5 * math.erfc(d1 * inv_sqrt2)
    nmd2 = 0.5 * math.erfc(d2 * inv_sqrt2)
    return max(0.0, K * math.exp(-r * T) * nmd2 - S * math.exp(-q * T) * nmd1)


def _df_to_arrays(df: pd.DataFrame):
    """Extract contiguous (callput, S, K, r, T, sigma, q) arrays from a chain DataFrame."""
    callput = np.where(df["option_type"].to_numpy() == "call", 1, -1).astype(np.int8)
    S = np.ascontiguousarray(df["S"].to_numpy(dtype=np.float64))
    K = np.ascontiguousarray(df["K"].to_numpy(dtype=np.float64))
    r = np.ascontiguousarray(df["r"].to_numpy(dtype=np.float64))
    T = np.ascontiguousarray(df["T"].to_numpy(dtype=np.float64))
    sigma = np.ascontiguousarray(df["sigma"].to_numpy(dtype=np.float64))
    q = np.ascontiguousarray(df["q"].to_numpy(dtype=np.float64))
    return callput, S, K, r, T, sigma, q


def _n_half(nsteps: int) -> int:
    """Canonical odd LR Richardson half-step."""
    return ((nsteps - 2) // 2) | 1


def _eps_raw(mode: str, otm_eps: float, nsteps: int) -> float:
    """Unscaled per-step OTM tolerance eps_raw(N)."""
    if mode == "zero" or otm_eps <= 0.0:
        return 0.0
    if mode == "fixed":
        return float(otm_eps)
    if mode == "inv_n2":
        return float(otm_eps) / float(nsteps * nsteps)
    if mode == "inv_n3":
        return float(otm_eps) / float(nsteps * nsteps * nsteps)
    raise ValueError(f"Unsupported mode: {mode!r}")


def _richardson_bound(mode: str, otm_eps: float, nsteps: int, exercise: str) -> float:
    """Theorem 5 worst-case one-sided Richardson truncation error bound."""
    nh = _n_half(nsteps)
    b_n = float(nsteps) * _eps_raw(mode, otm_eps, nsteps)
    b_h = float(nh) * _eps_raw(mode, otm_eps, nh)
    if exercise == "american":
        w1 = float(nsteps) / float(nsteps - nh)
        w2 = float(nh) / float(nsteps - nh)
    else:
        n2 = float(nsteps * nsteps)
        nh2 = float(nh * nh)
        w1 = n2 / (n2 - nh2)
        w2 = nh2 / (n2 - nh2)
    return max(w1 * b_n, w2 * b_h)


_CHAIN_CACHE = {}


def _load_chains():
    if not _CHAIN_CACHE:
        base_df = pd.read_parquet(DATA_DIR / "benchmark_chain.parquet")
        hdiv_df = pd.read_parquet(DATA_DIR / "benchmark_chain_high_div.parquet")
        strat_df = pd.read_parquet(DATA_DIR / "stratified_100_chain.parquet")
        strat_hdiv_df = pd.read_parquet(DATA_DIR / "stratified_100_high_div.parquet")
        _CHAIN_CACHE["base_df"] = base_df
        _CHAIN_CACHE["hdiv_df"] = hdiv_df
        _CHAIN_CACHE["strat_df"] = strat_df
        _CHAIN_CACHE["strat_hdiv_df"] = strat_hdiv_df
        _CHAIN_CACHE["base"] = _df_to_arrays(base_df)
        _CHAIN_CACHE["hdiv"] = _df_to_arrays(hdiv_df)
        _CHAIN_CACHE["strat"] = _df_to_arrays(strat_df)
        _CHAIN_CACHE["strat_hdiv"] = _df_to_arrays(strat_hdiv_df)
    return _CHAIN_CACHE


class TestExactParityAndAblations(unittest.TestCase):
    """Exact bit-for-bit parity against v09 under use_otm=False and otm_eps_mode='zero'."""

    @classmethod
    def setUpClass(cls):
        cls.chains = _load_chains()

    def test_use_otm_false_bit_for_bit_parity_stratified(self):
        for key in ("strat", "strat_hdiv"):
            cp, S, K, r, T, sig, q = self.chains[key]
            for exercise in ("american", "european"):
                for nsteps in (3, 11, 31, 51, 101, 201):
                    for use_bbs in (False, True):
                        p_v09 = v09.price_batch_parallel_lr(
                            cp, S, K, r, T, sig, q,
                            nsteps=nsteps, exercise=exercise, use_bbs=use_bbs,
                        )
                        p_v11 = v11.price_batch_lr_otm(
                            cp, S, K, r, T, sig, q,
                            nsteps=nsteps, exercise=exercise, use_bbs=use_bbs,
                            use_otm=False,
                        )
                        self.assertTrue(
                            np.array_equal(p_v11, p_v09),
                            f"use_otm=False mismatch on {key} {exercise} N={nsteps} bbs={use_bbs}",
                        )

                    p_v09_r = v09.price_batch_parallel_lr_richardson(
                        cp, S, K, r, T, sig, q,
                        nsteps=nsteps, exercise=exercise,
                    )
                    p_v11_r = v11.price_batch_lr_otm_richardson(
                        cp, S, K, r, T, sig, q,
                        nsteps=nsteps, exercise=exercise, use_otm=False,
                    )
                    self.assertTrue(
                        np.array_equal(p_v11_r, p_v09_r),
                        f"use_otm=False Richardson mismatch on {key} {exercise} N={nsteps}",
                    )

    def test_otm_eps_mode_zero_bit_for_bit_parity_full_chains(self):
        for key in ("base", "hdiv"):
            cp, S, K, r, T, sig, q = self.chains[key]
            for exercise in ("american", "european"):
                for use_bbs in (False, True):
                    p_v09_1 = v09.price_batch_parallel_lr(
                        cp, S, K, r, T, sig, q,
                        nsteps=1, exercise=exercise, use_bbs=use_bbs,
                    )
                    p_v11_1 = v11.price_batch_lr_otm(
                        cp, S, K, r, T, sig, q,
                        nsteps=1, exercise=exercise, use_bbs=use_bbs,
                        use_otm=True, otm_eps_mode="zero",
                    )
                    self.assertEqual(
                        float(np.max(np.abs(p_v11_1 - p_v09_1))),
                        0.0,
                        f"N=1 zero-cone mismatch on {key} {exercise} bbs={use_bbs}",
                    )

                for nsteps in (31, 101, 201):
                    p_v09 = v09.price_batch_parallel_lr(
                        cp, S, K, r, T, sig, q,
                        nsteps=nsteps, exercise=exercise, use_bbs=False,
                    )
                    p_v11 = v11.price_batch_lr_otm(
                        cp, S, K, r, T, sig, q,
                        nsteps=nsteps, exercise=exercise, use_bbs=False,
                        use_otm=True, otm_eps_mode="zero",
                    )
                    self.assertEqual(
                        float(np.max(np.abs(p_v11 - p_v09))),
                        0.0,
                        f"Zero-cone plain LR mismatch on {key} {exercise} N={nsteps}",
                    )

                    p_v09_r = v09.price_batch_parallel_lr_richardson(
                        cp, S, K, r, T, sig, q,
                        nsteps=nsteps, exercise=exercise,
                    )
                    p_v11_r = v11.price_batch_lr_otm_richardson(
                        cp, S, K, r, T, sig, q,
                        nsteps=nsteps, exercise=exercise,
                        use_otm=True, otm_eps_mode="zero",
                    )
                    self.assertEqual(
                        float(np.max(np.abs(p_v11_r - p_v09_r))),
                        0.0,
                        f"Zero-cone Richardson mismatch on {key} {exercise} N={nsteps}",
                    )

    def test_zero_eps_bbs_and_explicit_zero_value_parity(self):
        for key in ("strat", "strat_hdiv"):
            cp, S, K, r, T, sig, q = self.chains[key]
            for exercise in ("american", "european"):
                for nsteps in (3, 31, 101):
                    p_v09_bbs = v09.price_batch_parallel_lr(
                        cp, S, K, r, T, sig, q,
                        nsteps=nsteps, exercise=exercise, use_bbs=True,
                    )
                    p_v11_bbs = v11.price_batch_lr_otm(
                        cp, S, K, r, T, sig, q,
                        nsteps=nsteps, exercise=exercise, use_bbs=True,
                        use_otm=True, otm_eps_mode="zero",
                    )
                    self.assertEqual(float(np.max(np.abs(p_v11_bbs - p_v09_bbs))), 0.0)

                p_v09 = v09.price_batch_parallel_lr(
                    cp, S, K, r, T, sig, q,
                    nsteps=51, exercise=exercise, use_bbs=False,
                )
                for mode in ("inv_n2", "inv_n3", "fixed"):
                    p_v11 = v11.price_batch_lr_otm(
                        cp, S, K, r, T, sig, q,
                        nsteps=51, exercise=exercise, use_bbs=False,
                        use_otm=True, otm_eps_mode=mode, otm_eps=0.0,
                    )
                    self.assertEqual(float(np.max(np.abs(p_v11 - p_v09))), 0.0)

    def test_use_boundary_false_ablation(self):
        for key in ("strat", "strat_hdiv"):
            cp, S, K, r, T, sig, q = self.chains[key]
            p_v09_am = v09.price_batch_parallel_lr(
                cp, S, K, r, T, sig, q,
                nsteps=51, exercise="american", use_bbs=False, use_boundary=False,
            )
            p_v11_am = v11.price_batch_lr_otm(
                cp, S, K, r, T, sig, q,
                nsteps=51, exercise="american", use_bbs=False, use_boundary=False,
                use_otm=True, otm_eps_mode="inv_n2", otm_eps=1e-4,
            )
            self.assertTrue(np.array_equal(p_v11_am, p_v09_am))

            p_v09_eu = v09.price_batch_parallel_lr(
                cp, S, K, r, T, sig, q,
                nsteps=51, exercise="european", use_bbs=False, use_boundary=False,
            )
            p_v11_eu_zero = v11.price_batch_lr_otm(
                cp, S, K, r, T, sig, q,
                nsteps=51, exercise="european", use_bbs=False, use_boundary=False,
                use_otm=True, otm_eps_mode="zero",
            )
            self.assertTrue(np.array_equal(p_v11_eu_zero, p_v09_eu))

            p_v11_eu = v11.price_batch_lr_otm(
                cp, S, K, r, T, sig, q,
                nsteps=51, exercise="european", use_bbs=False, use_boundary=False,
                use_otm=True, otm_eps_mode="inv_n2", otm_eps=1e-4,
            )
            diff = p_v09_eu - p_v11_eu
            bound = 51.0 * _eps_raw("inv_n2", 1e-4, 51)
            self.assertTrue(np.all(diff >= -1e-12))
            self.assertTrue(np.all(diff <= bound + 1e-12))

    def test_scalar_vs_batch_parity(self):
        for key in ("strat", "strat_hdiv"):
            cp, S, K, r, T, sig, q = self.chains[key]
            sample_indices = [0, 15, 37, 62, 85, 99]
            for exercise in ("american", "european"):
                for use_otm in (False, True):
                    for use_bbs in (False, True):
                        full_batch = v11.price_batch_lr_otm(
                            cp, S, K, r, T, sig, q,
                            nsteps=51, exercise=exercise, use_bbs=use_bbs,
                            use_otm=use_otm, otm_eps_mode="inv_n2", otm_eps=1e-4,
                        )
                        for idx in sample_indices:
                            one_batch = v11.price_batch_lr_otm(
                                int(cp[idx]), float(S[idx]), float(K[idx]),
                                float(r[idx]), float(T[idx]), float(sig[idx]), float(q[idx]),
                                nsteps=51, exercise=exercise, use_bbs=use_bbs,
                                use_otm=use_otm, otm_eps_mode="inv_n2", otm_eps=1e-4,
                            )
                            scalar = v11.price_single_lr_otm(
                                int(cp[idx]), float(S[idx]), float(K[idx]),
                                float(r[idx]), float(T[idx]), float(sig[idx]),
                                q=float(q[idx]), nsteps=51, exercise=exercise,
                                use_bbs=use_bbs, use_otm=use_otm,
                                otm_eps_mode="inv_n2", otm_eps=1e-4,
                            )
                            self.assertIsInstance(scalar, float)
                            self.assertEqual(scalar, float(one_batch[0]))
                            self.assertEqual(scalar, float(full_batch[idx]))

                    full_r = v11.price_batch_lr_otm_richardson(
                        cp, S, K, r, T, sig, q,
                        nsteps=51, exercise=exercise, use_otm=use_otm,
                        otm_eps_mode="inv_n2", otm_eps=1e-4,
                    )
                    for idx in sample_indices:
                        one_r = v11.price_batch_lr_otm_richardson(
                            int(cp[idx]), float(S[idx]), float(K[idx]),
                            float(r[idx]), float(T[idx]), float(sig[idx]), float(q[idx]),
                            nsteps=51, exercise=exercise, use_otm=use_otm,
                            otm_eps_mode="inv_n2", otm_eps=1e-4,
                        )
                        scalar_r = v11.price_single_lr_otm_richardson(
                            int(cp[idx]), float(S[idx]), float(K[idx]),
                            float(r[idx]), float(T[idx]), float(sig[idx]),
                            q=float(q[idx]), nsteps=51, exercise=exercise,
                            use_otm=use_otm, otm_eps_mode="inv_n2", otm_eps=1e-4,
                        )
                        self.assertIsInstance(scalar_r, float)
                        self.assertEqual(scalar_r, float(one_r[0]))
                        self.assertEqual(scalar_r, float(full_r[idx]))

        # Verify default q=0.0 on scalar wrappers matches explicit q=0.0 batch call
        s_def = v11.price_single_lr_otm(1, 100.0, 105.0, 0.045, 0.5, 0.25)
        b_def = v11.price_batch_lr_otm(1, 100.0, 105.0, 0.045, 0.5, 0.25, 0.0)
        self.assertEqual(s_def, float(b_def[0]))

        sr_def = v11.price_single_lr_otm_richardson(-1, 100.0, 105.0, 0.045, 0.5, 0.25)
        br_def = v11.price_batch_lr_otm_richardson(-1, 100.0, 105.0, 0.045, 0.5, 0.25, 0.0)
        self.assertEqual(sr_def, float(br_def[0]))


class TestTheoreticalErrorBoundsAndConvergence(unittest.TestCase):
    """Verify Theorems 4 & 5 error bounds, American arbitrage clamp, and error-floor-free convergence."""

    @classmethod
    def setUpClass(cls):
        cls.chains = _load_chains()

    def test_single_grid_theorem4_one_sided_bound(self):
        configs = (
            ("inv_n2", 1e-4),
            ("inv_n3", 1e-2),
            ("fixed", 1e-5),
        )
        for key in ("strat", "strat_hdiv"):
            cp, S, K, r, T, sig, q = self.chains[key]
            for exercise in ("american", "european"):
                for use_bbs in (False, True):
                    for nsteps in (21, 51, 101, 201):
                        p_v09 = v09.price_batch_parallel_lr(
                            cp, S, K, r, T, sig, q,
                            nsteps=nsteps, exercise=exercise, use_bbs=use_bbs,
                        )
                        for mode, eps in configs:
                            p_v11 = v11.price_batch_lr_otm(
                                cp, S, K, r, T, sig, q,
                                nsteps=nsteps, exercise=exercise, use_bbs=use_bbs,
                                use_otm=True, otm_eps_mode=mode, otm_eps=eps,
                            )
                            self.assertTrue(np.all(np.isfinite(p_v11)))
                            diff = p_v09 - p_v11
                            bound = float(nsteps) * _eps_raw(mode, eps, nsteps)
                            self.assertTrue(
                                np.all(diff >= -1e-12),
                                f"One-sided lower violation: min={np.min(diff):.3e} "
                                f"on {key} {exercise} bbs={use_bbs} N={nsteps} {mode}",
                            )
                            self.assertTrue(
                                np.all(diff <= bound + 1e-12),
                                f"Theorem 4 upper violation: max={np.max(diff):.3e} > {bound:.3e} "
                                f"on {key} {exercise} bbs={use_bbs} N={nsteps} {mode}",
                            )

    def test_single_grid_american_arbitrage_lower_bound(self):
        # 1. Permanent Cone Exit counterexample from plan
        S0, K0 = 99.99, 100.0
        intr0 = max(K0 - S0, 0.0)
        p_v09 = v09.price_single_lr(
            -1, S0, K0, 0.045, 0.005, 0.01, q=0.050, nsteps=31, exercise="american",
        )
        p_v11 = v11.price_single_lr_otm(
            -1, S0, K0, 0.045, 0.005, 0.01, q=0.050, nsteps=31, exercise="american",
            use_otm=True, otm_eps_mode="fixed", otm_eps=0.01,
        )
        self.assertGreaterEqual(p_v11, intr0)
        self.assertGreaterEqual(p_v11, 0.01)
        self.assertGreaterEqual(p_v09 - p_v11, -1e-12)
        self.assertLessEqual(p_v09 - p_v11, 31.0 * 0.01 + 1e-12)

        # 2. Near-ATM O(1) terminal early-exit cases where 0 < intrinsic < eps_eff
        put_intr = 100.0 - 99.999
        p_early_put = v11.price_single_lr_otm(
            -1, 99.999, 100.0, 0.045, 0.001, 0.01, q=0.013, nsteps=31,
            exercise="american", use_otm=True, otm_eps_mode="fixed", otm_eps=1.0,
        )
        self.assertEqual(p_early_put, put_intr)
        st_put = v11.batch_otm_truncation_stats(
            -1, 99.999, 100.0, 0.045, 0.001, 0.01, 0.013, nsteps=31,
            exercise="american", richardson=False, use_otm=True,
            otm_eps_mode="fixed", otm_eps=1.0,
        )
        self.assertEqual(st_put["n_early_zero_exits"], 1)

        p_early_put_eu = v11.price_single_lr_otm(
            -1, 99.999, 100.0, 0.045, 0.001, 0.01, q=0.013, nsteps=31,
            exercise="european", use_otm=True, otm_eps_mode="fixed", otm_eps=1.0,
        )
        self.assertEqual(p_early_put_eu, 0.0)

        call_intr = 100.001 - 100.0
        p_early_call = v11.price_single_lr_otm(
            1, 100.001, 100.0, 0.045, 0.001, 0.01, q=0.050, nsteps=31,
            exercise="american", use_otm=True, otm_eps_mode="fixed", otm_eps=1.0,
        )
        self.assertEqual(p_early_call, call_intr)
        st_call = v11.batch_otm_truncation_stats(
            1, 100.001, 100.0, 0.045, 0.001, 0.01, 0.050, nsteps=31,
            exercise="american", richardson=False, use_otm=True,
            otm_eps_mode="fixed", otm_eps=1.0,
        )
        self.assertEqual(st_call["n_early_zero_exits"], 1)

        p_early_call_eu = v11.price_single_lr_otm(
            1, 100.001, 100.0, 0.045, 0.001, 0.01, q=0.050, nsteps=31,
            exercise="european", use_otm=True, otm_eps_mode="fixed", otm_eps=1.0,
        )
        self.assertEqual(p_early_call_eu, 0.0)

        # 3. Full 8,169-contract arbitrage lower-bound checks on both SPY chains
        for key in ("base", "hdiv"):
            cp, S, K, r, T, sig, q = self.chains[key]
            intrinsic = np.maximum(cp.astype(np.float64) * (S - K), 0.0)
            for mode, eps in (("inv_n2", 1e-4), ("fixed", 1e-2)):
                p_sg = v11.price_batch_lr_otm(
                    cp, S, K, r, T, sig, q,
                    nsteps=51, exercise="american", use_bbs=False,
                    use_otm=True, otm_eps_mode=mode, otm_eps=eps,
                )
                self.assertTrue(
                    np.all(p_sg >= intrinsic - 1e-12),
                    f"Single-grid intrinsic violation on {key} {mode} eps={eps}",
                )
                p_rich = v11.price_batch_lr_otm_richardson(
                    cp, S, K, r, T, sig, q,
                    nsteps=51, exercise="american",
                    use_otm=True, otm_eps_mode=mode, otm_eps=eps,
                )
                self.assertTrue(
                    np.all(p_rich >= intrinsic - 1e-12),
                    f"Richardson intrinsic violation on {key} {mode} eps={eps}",
                )

    def test_richardson_theorem5_bound_full_chains(self):
        for key, df_key in (("base", "base_df"), ("hdiv", "hdiv_df")):
            cp, S, K, r, T, sig, q = self.chains[key]
            ref = self.chains[df_key]["ref_price"].to_numpy(dtype=np.float64)
            for nsteps in (31, 101, 201, 501):
                p_v09 = v09.price_batch_parallel_lr_richardson(
                    cp, S, K, r, T, sig, q, nsteps=nsteps, exercise="american",
                )
                p_v11 = v11.price_batch_lr_otm_richardson(
                    cp, S, K, r, T, sig, q, nsteps=nsteps, exercise="american",
                    use_otm=True, otm_eps_mode="inv_n2", otm_eps=1e-4,
                )
                self.assertTrue(np.all(np.isfinite(p_v11)))
                max_diff = float(np.max(np.abs(p_v11 - p_v09)))
                bound = _richardson_bound("inv_n2", 1e-4, nsteps, "american")
                self.assertLessEqual(
                    max_diff,
                    bound + 1e-12,
                    f"Theorem 5 violation on {key} N={nsteps}: {max_diff:.3e} > {bound:.3e}",
                )
                self.assertLess(max_diff, 1e-6)
                if nsteps >= 201:
                    self.assertLess(max_diff, 1e-7)

                rmse_v09 = float(np.sqrt(np.mean((p_v09 - ref) ** 2)))
                rmse_v11 = float(np.sqrt(np.mean((p_v11 - ref) ** 2)))
                self.assertLess(abs(rmse_v11 - rmse_v09), 1e-7)

        # Also check European Richardson Theorem 5 bound on stratified chains
        for key in ("strat", "strat_hdiv"):
            cp, S, K, r, T, sig, q = self.chains[key]
            for nsteps in (31, 101, 201):
                p_v09 = v09.price_batch_parallel_lr_richardson(
                    cp, S, K, r, T, sig, q, nsteps=nsteps, exercise="european",
                )
                p_v11 = v11.price_batch_lr_otm_richardson(
                    cp, S, K, r, T, sig, q, nsteps=nsteps, exercise="european",
                    use_otm=True, otm_eps_mode="inv_n2", otm_eps=1e-4,
                )
                bound = _richardson_bound("inv_n2", 1e-4, nsteps, "european")
                self.assertLessEqual(float(np.max(np.abs(p_v11 - p_v09))), bound + 1e-12)

    def test_high_order_convergence_no_error_floor(self):
        # European convergence vs analytical Black-Scholes down to < 1e-8
        contracts = [
            (1, 100.0, 100.0, 0.045, 0.5, 0.25, 0.013),
            (-1, 100.0, 105.0, 0.045, 1.0, 0.20, 0.020),
            (1, 100.0, 85.0, 0.030, 0.75, 0.30, 0.050),
            (-1, 100.0, 120.0, 0.050, 0.5, 0.35, 0.010),
        ]
        cp = np.array([c[0] for c in contracts], dtype=np.int8)
        S = np.array([c[1] for c in contracts], dtype=np.float64)
        K = np.array([c[2] for c in contracts], dtype=np.float64)
        r = np.array([c[3] for c in contracts], dtype=np.float64)
        T = np.array([c[4] for c in contracts], dtype=np.float64)
        sig = np.array([c[5] for c in contracts], dtype=np.float64)
        q = np.array([c[6] for c in contracts], dtype=np.float64)
        exact = np.array([_bs_price(*c) for c in contracts], dtype=np.float64)

        for mode, eps in (("inv_n3", 1e-2), ("inv_n2", 1e-4)):
            prev_max_err = float("inf")
            for nsteps in (21, 51, 101, 201, 501):
                prices = v11.price_batch_lr_otm_richardson(
                    cp, S, K, r, T, sig, q,
                    nsteps=nsteps, exercise="european",
                    use_otm=True, otm_eps_mode=mode, otm_eps=eps,
                )
                max_err = float(np.max(np.abs(prices - exact)))
                self.assertLess(max_err, prev_max_err)
                prev_max_err = max_err
            self.assertLess(prev_max_err, 1e-8)

        # American convergence vs frozen Step 2 ref_price matches v09 identically
        for key, df_key in (("strat", "strat_df"), ("strat_hdiv", "strat_hdiv_df")):
            cp_c, S_c, K_c, r_c, T_c, sig_c, q_c = self.chains[key]
            ref = self.chains[df_key]["ref_price"].to_numpy(dtype=np.float64)
            rmses = []
            for nsteps in (21, 51, 101, 201, 501):
                p_v09 = v09.price_batch_parallel_lr_richardson(
                    cp_c, S_c, K_c, r_c, T_c, sig_c, q_c,
                    nsteps=nsteps, exercise="american",
                )
                p_v11 = v11.price_batch_lr_otm_richardson(
                    cp_c, S_c, K_c, r_c, T_c, sig_c, q_c,
                    nsteps=nsteps, exercise="american",
                    use_otm=True, otm_eps_mode="inv_n2", otm_eps=1e-4,
                )
                rmse_09 = float(np.sqrt(np.mean((p_v09 - ref) ** 2)))
                rmse_11 = float(np.sqrt(np.mean((p_v11 - ref) ** 2)))
                self.assertLess(abs(rmse_11 - rmse_09), 1e-7)
                rmses.append(rmse_11)
            self.assertLess(rmses[-1], rmses[0] * 0.1)

    def test_fixed_eps_error_floor_regression_on_hdiv_3844(self):
        cp, S, K, r, T, sig, q = self.chains["hdiv"]
        idx = 3844
        for nsteps in (201, 501):
            p_v09 = float(
                v09.price_batch_parallel_lr_richardson(
                    int(cp[idx]), float(S[idx]), float(K[idx]),
                    float(r[idx]), float(T[idx]), float(sig[idx]), float(q[idx]),
                    nsteps=nsteps, exercise="american",
                )[0]
            )
            p_inv_n2 = v11.price_single_lr_otm_richardson(
                int(cp[idx]), float(S[idx]), float(K[idx]),
                float(r[idx]), float(T[idx]), float(sig[idx]),
                q=float(q[idx]), nsteps=nsteps, exercise="american",
                use_otm=True, otm_eps_mode="inv_n2", otm_eps=1e-4,
            )
            p_fixed = v11.price_single_lr_otm_richardson(
                int(cp[idx]), float(S[idx]), float(K[idx]),
                float(r[idx]), float(T[idx]), float(sig[idx]),
                q=float(q[idx]), nsteps=nsteps, exercise="american",
                use_otm=True, otm_eps_mode="fixed", otm_eps=1e-4,
            )
            err_inv_n2 = abs(p_inv_n2 - p_v09)
            err_fixed = abs(p_fixed - p_v09)
            self.assertGreater(p_inv_n2, 0.0)
            self.assertLess(err_inv_n2, 1e-7)
            self.assertGreater(err_fixed, err_inv_n2 * 100.0)
            self.assertEqual(p_fixed, 0.0)


class TestSpyExtremeAndSubPennyContracts(unittest.TestCase):
    """Verify extreme SPY rows, sub-penny preservation, non-straddling guard, and BBS deep-OTM safety."""

    @classmethod
    def setUpClass(cls):
        cls.chains = _load_chains()

    def test_sub_penny_spy_contracts_preserved(self):
        hdiv_df = self.chains["hdiv_df"]
        hdiv_arr = self.chains["hdiv"]
        base_arr = self.chains["base"]

        sub_mask = hdiv_df["ref_price"].to_numpy(dtype=np.float64) < 0.001
        sub_indices = np.flatnonzero(sub_mask)
        self.assertEqual(len(sub_indices), 10)
        self.assertIn(3844, sub_indices)

        # Evaluate all 10 high_div sub-$0.001 rows + base row 655
        cp_h, S_h, K_h, r_h, T_h, sig_h, q_h = hdiv_arr
        cp_b, S_b, K_b, r_b, T_b, sig_b, q_b = base_arr

        cp_all = np.concatenate([cp_h[sub_indices], cp_b[655:656]])
        S_all = np.concatenate([S_h[sub_indices], S_b[655:656]])
        K_all = np.concatenate([K_h[sub_indices], K_b[655:656]])
        r_all = np.concatenate([r_h[sub_indices], r_b[655:656]])
        T_all = np.concatenate([T_h[sub_indices], T_b[655:656]])
        sig_all = np.concatenate([sig_h[sub_indices], sig_b[655:656]])
        q_all = np.concatenate([q_h[sub_indices], q_b[655:656]])

        for nsteps in (51, 201, 501):
            p_v09 = v09.price_batch_parallel_lr_richardson(
                cp_all, S_all, K_all, r_all, T_all, sig_all, q_all,
                nsteps=nsteps, exercise="american",
            )
            p_v11 = v11.price_batch_lr_otm_richardson(
                cp_all, S_all, K_all, r_all, T_all, sig_all, q_all,
                nsteps=nsteps, exercise="american",
                use_otm=True, otm_eps_mode="inv_n2", otm_eps=1e-4,
            )
            self.assertTrue(np.all(np.isfinite(p_v11)))
            self.assertTrue(np.all(p_v11 > 0.0))
            abs_err = np.abs(p_v11 - p_v09)
            bound = _richardson_bound("inv_n2", 1e-4, nsteps, "american")
            self.assertTrue(np.all(abs_err <= bound + 1e-12))
            if nsteps >= 201:
                self.assertTrue(np.all(abs_err < 1e-7))
                rel_err = abs_err / p_v09
                self.assertTrue(
                    np.all(rel_err < 1e-3),
                    f"Relative error >= 0.1% at N={nsteps}: max={np.max(rel_err):.4e}",
                )
            else:
                self.assertTrue(np.all(abs_err < 1e-6))

    def test_extreme_spy_rows_and_non_straddling_high_div(self):
        cp_b, S_b, K_b, r_b, T_b, sig_b, q_b = self.chains["base"]
        extreme_idx = np.array([0, 51, 4122, 8167], dtype=np.intp)
        cp_e = cp_b[extreme_idx]
        S_e = S_b[extreme_idx]
        K_e = K_b[extreme_idx]
        r_e = r_b[extreme_idx]
        T_e = T_b[extreme_idx]
        sig_e = sig_b[extreme_idx]
        q_e = q_b[extreme_idx]
        intr_e = np.maximum(cp_e.astype(np.float64) * (S_e - K_e), 0.0)
        upper_e = np.where(cp_e > 0, S_e, K_e)

        for nsteps in (31, 201):
            p_v09 = v09.price_batch_parallel_lr_richardson(
                cp_e, S_e, K_e, r_e, T_e, sig_e, q_e,
                nsteps=nsteps, exercise="american",
            )
            p_v11 = v11.price_batch_lr_otm_richardson(
                cp_e, S_e, K_e, r_e, T_e, sig_e, q_e,
                nsteps=nsteps, exercise="american",
                use_otm=True, otm_eps_mode="inv_n2", otm_eps=1e-4,
            )
            self.assertTrue(np.all(np.isfinite(p_v11)))
            self.assertTrue(np.all(p_v11 >= intr_e - 1e-9))
            self.assertTrue(np.all(p_v11 <= upper_e + 1e-9))
            bound = _richardson_bound("inv_n2", 1e-4, nsteps, "american")
            self.assertTrue(np.all(np.abs(p_v11 - p_v09) <= bound + 1e-12))

        # Verify all 283 non-straddling high_div rows at N=31
        cp_h, S_h, K_h, r_h, T_h, sig_h, q_h = self.chains["hdiv"]
        fb = v11.count_lr_fallbacks(cp_h, S_h, K_h, r_h, T_h, sig_h, q_h, nsteps=31)
        self.assertEqual(fb["n_lr_fallbacks"], 0)
        self.assertEqual(fb["n_non_straddling"], 283)

        intr_h = np.maximum(cp_h.astype(np.float64) * (S_h - K_h), 0.0)
        upper_h = np.where(cp_h > 0, S_h, K_h)

        p_v09_h = v09.price_batch_parallel_lr_richardson(
            cp_h, S_h, K_h, r_h, T_h, sig_h, q_h, nsteps=31, exercise="american",
        )
        p_v11_h = v11.price_batch_lr_otm_richardson(
            cp_h, S_h, K_h, r_h, T_h, sig_h, q_h, nsteps=31, exercise="american",
            use_otm=True, otm_eps_mode="inv_n2", otm_eps=1e-4,
        )
        self.assertTrue(np.all(np.isfinite(p_v11_h)))
        self.assertTrue(np.all(p_v11_h >= intr_h - 1e-9))
        self.assertTrue(np.all(p_v11_h <= upper_h + 1e-9))
        bound_31 = _richardson_bound("inv_n2", 1e-4, 31, "american")
        self.assertTrue(np.all(np.abs(p_v11_h - p_v09_h) <= bound_31 + 1e-12))

    def test_use_bbs_american_and_european_deep_otm_truncation(self):
        # 1. American Call use_bbs=True deep-OTM (no stale V_{N-1}[0] or V_1[0])
        p_v09_c3 = v09.price_single_lr(
            1, 100.0, 130.0, 0.045, 0.1, 0.15, q=0.05, nsteps=3,
            exercise="american", use_bbs=True,
        )
        p_v11_c3 = v11.price_single_lr_otm(
            1, 100.0, 130.0, 0.045, 0.1, 0.15, q=0.05, nsteps=3,
            exercise="american", use_bbs=True,
            use_otm=True, otm_eps_mode="fixed", otm_eps=1e-3,
        )
        self.assertEqual(p_v11_c3, 0.0)
        self.assertGreaterEqual(p_v09_c3 - p_v11_c3, -1e-12)
        self.assertLessEqual(p_v09_c3 - p_v11_c3, 3.0 * 1e-3 + 1e-12)

        cp_h, S_h, K_h, r_h, T_h, sig_h, q_h = self.chains["hdiv"]
        idx = 3844
        p_v09_3844 = v09.price_single_lr(
            int(cp_h[idx]), float(S_h[idx]), float(K_h[idx]),
            float(r_h[idx]), float(T_h[idx]), float(sig_h[idx]),
            q=float(q_h[idx]), nsteps=11, exercise="american", use_bbs=True,
        )
        p_v11_3844 = v11.price_single_lr_otm(
            int(cp_h[idx]), float(S_h[idx]), float(K_h[idx]),
            float(r_h[idx]), float(T_h[idx]), float(sig_h[idx]),
            q=float(q_h[idx]), nsteps=11, exercise="american", use_bbs=True,
            use_otm=True, otm_eps_mode="fixed", otm_eps=1e-2,
        )
        self.assertEqual(p_v11_3844, 0.0)
        self.assertGreaterEqual(p_v09_3844 - p_v11_3844, -1e-12)
        self.assertLessEqual(p_v09_3844 - p_v11_3844, 11.0 * 1e-2 + 1e-12)

        # 2. American Put use_bbs=True deep-OTM where kstar == -1 (zero V[-1] OOB read)
        for nsteps in (3, 11, 31):
            p_v09_p = v09.price_single_lr(
                -1, 130.0, 100.0, 0.045, 0.1, 0.15, q=0.05, nsteps=nsteps,
                exercise="american", use_bbs=True,
            )
            p_v11_p_zero = v11.price_single_lr_otm(
                -1, 130.0, 100.0, 0.045, 0.1, 0.15, q=0.05, nsteps=nsteps,
                exercise="american", use_bbs=True,
                use_otm=True, otm_eps_mode="zero",
            )
            self.assertEqual(p_v11_p_zero, p_v09_p)

            p_v11_p_fix = v11.price_single_lr_otm(
                -1, 130.0, 100.0, 0.045, 0.1, 0.15, q=0.05, nsteps=nsteps,
                exercise="american", use_bbs=True,
                use_otm=True, otm_eps_mode="fixed", otm_eps=1e-3,
            )
            self.assertEqual(p_v11_p_fix, 0.0)
            self.assertGreaterEqual(p_v09_p - p_v11_p_fix, -1e-12)
            self.assertLessEqual(p_v09_p - p_v11_p_fix, float(nsteps) * 1e-3 + 1e-12)

        # 3. European and Merton (use_bbs=False and True) deep-OTM calls and puts
        deep_cases = [
            # (cp, S, K, r, T, sigma, q, exercise)
            (1, 100.0, 130.0, 0.045, 0.1, 0.15, 0.0, "european"),
            (1, 100.0, 130.0, 0.045, 0.1, 0.15, 0.0, "american"),  # Merton call
            (-1, 130.0, 100.0, 0.0, 0.1, 0.15, 0.05, "european"),
            (-1, 130.0, 100.0, 0.0, 0.1, 0.15, 0.05, "american"),  # Merton put
        ]
        for cp_i, S_i, K_i, r_i, T_i, sig_i, q_i, ex_i in deep_cases:
            for use_bbs in (False, True):
                for nsteps in (3, 11, 31):
                    p09 = v09.price_single_lr(
                        cp_i, S_i, K_i, r_i, T_i, sig_i, q=q_i,
                        nsteps=nsteps, exercise=ex_i, use_bbs=use_bbs,
                    )
                    p11 = v11.price_single_lr_otm(
                        cp_i, S_i, K_i, r_i, T_i, sig_i, q=q_i,
                        nsteps=nsteps, exercise=ex_i, use_bbs=use_bbs,
                        use_otm=True, otm_eps_mode="fixed", otm_eps=1e-3,
                    )
                    self.assertEqual(p11, 0.0)
                    self.assertGreaterEqual(p09 - p11, -1e-12)
                    self.assertLessEqual(p09 - p11, float(nsteps) * 1e-3 + 1e-12)


class TestNumericalEdgeCasesAndValidation(unittest.TestCase):
    """Degenerate inputs, exotic carry regimes, scaling, overflow, broadcasting, NaN, and validation."""

    @classmethod
    def setUpClass(cls):
        cls.chains = _load_chains()

    def test_degenerate_T_zero_and_sigma_zero(self):
        # Includes interior American optimal exercise t* in (0, T) for r != q
        cases = [
            (1, 110.0, 100.0, 0.045, 0.0, 0.2, 0.013),
            (-1, 90.0, 100.0, 0.045, 0.0, 0.2, 0.013),
            (1, 90.0, 100.0, 0.045, 0.0, 0.2, 0.013),
            (-1, 100.0, 100.0, 0.08, 10.0, 0.0, 0.02),
            (1, 100.0, 100.0, 0.02, 10.0, 0.0, 0.08),
            (-1, 95.0, 100.0, 0.05, 1.0, 0.0, 0.0),
            (1, 105.0, 100.0, 0.05, 1.0, 0.0, 0.0),
        ]
        cp = np.array([c[0] for c in cases], dtype=np.int8)
        S = np.array([c[1] for c in cases], dtype=np.float64)
        K = np.array([c[2] for c in cases], dtype=np.float64)
        r = np.array([c[3] for c in cases], dtype=np.float64)
        T = np.array([c[4] for c in cases], dtype=np.float64)
        sig = np.array([c[5] for c in cases], dtype=np.float64)
        q = np.array([c[6] for c in cases], dtype=np.float64)

        for exercise in ("american", "european"):
            p09 = v09.price_batch_parallel_lr(cp, S, K, r, T, sig, q, nsteps=51, exercise=exercise)
            p11 = v11.price_batch_lr_otm(cp, S, K, r, T, sig, q, nsteps=51, exercise=exercise)
            self.assertTrue(np.array_equal(p11, p09))

            p09_r = v09.price_batch_parallel_lr_richardson(
                cp, S, K, r, T, sig, q, nsteps=51, exercise=exercise
            )
            p11_r = v11.price_batch_lr_otm_richardson(
                cp, S, K, r, T, sig, q, nsteps=51, exercise=exercise
            )
            self.assertTrue(np.array_equal(p11_r, p09_r))

    def test_exotic_carry_regimes_negative_r_and_q(self):
        # 1. Negative dividend yield q < 0
        cp = np.array([1, -1, 1, -1], dtype=np.int8)
        S = np.array([100.0, 100.0, 100.0, 100.0], dtype=np.float64)
        K = np.array([95.0, 105.0, 110.0, 90.0], dtype=np.float64)
        r = np.full(4, 0.045, dtype=np.float64)
        T = np.full(4, 1.0, dtype=np.float64)
        sig = np.full(4, 0.25, dtype=np.float64)
        q_neg = np.full(4, -0.02, dtype=np.float64)

        p09_am = v09.price_batch_parallel_lr(cp, S, K, r, T, sig, q_neg, nsteps=51, exercise="american")
        p11_am = v11.price_batch_lr_otm(
            cp, S, K, r, T, sig, q_neg, nsteps=51, exercise="american",
            use_otm=True, otm_eps_mode="fixed", otm_eps=1e-3,
        )
        self.assertTrue(np.array_equal(p11_am, p09_am))

        p09_eu = v09.price_batch_parallel_lr(cp, S, K, r, T, sig, q_neg, nsteps=51, exercise="european")
        p11_eu_z = v11.price_batch_lr_otm(
            cp, S, K, r, T, sig, q_neg, nsteps=51, exercise="european",
            use_otm=True, otm_eps_mode="zero",
        )
        self.assertTrue(np.array_equal(p11_eu_z, p09_eu))
        p11_eu = v11.price_batch_lr_otm(
            cp, S, K, r, T, sig, q_neg, nsteps=51, exercise="european",
            use_otm=True, otm_eps_mode="fixed", otm_eps=1e-4,
        )
        diff_eu = p09_eu - p11_eu
        self.assertTrue(np.all(diff_eu >= -1e-12))
        self.assertTrue(np.all(diff_eu <= 51.0 * 1e-4 + 1e-12))

        # 2. Zero and negative interest rate r <= 0 (large T=5.0 stresses exp(|r|*T) cancellation)
        for r_val in (0.0, -0.03, -0.08):
            r_arr = np.full(4, r_val, dtype=np.float64)
            T_long = np.full(4, 5.0, dtype=np.float64)
            q_pos = np.full(4, 0.02, dtype=np.float64)

            # European calls & puts: negative-rate exp(r * T) scaling enforces uniform N * eps bound
            p09_e = v09.price_batch_parallel_lr(
                cp, S, K, r_arr, T_long, sig, q_pos, nsteps=51, exercise="european",
            )
            p11_e = v11.price_batch_lr_otm(
                cp, S, K, r_arr, T_long, sig, q_pos, nsteps=51, exercise="european",
                use_otm=True, otm_eps_mode="fixed", otm_eps=1e-4,
            )
            diff_e = p09_e - p11_e
            self.assertTrue(np.all(diff_e >= -1e-12))
            self.assertTrue(np.all(diff_e <= 51.0 * 1e-4 + 1e-12))

            # American put with r <= 0, q >= 0 uses Merton shortcut -> European OTM path
            p09_ap = v09.price_single_lr(
                -1, 100.0, 90.0, r_val, 5.0, 0.25, q=0.02, nsteps=51, exercise="american",
            )
            p11_ap = v11.price_single_lr_otm(
                -1, 100.0, 90.0, r_val, 5.0, 0.25, q=0.02, nsteps=51, exercise="american",
                use_otm=True, otm_eps_mode="fixed", otm_eps=1e-4,
            )
            self.assertGreaterEqual(p09_ap - p11_ap, -1e-12)
            self.assertLessEqual(p09_ap - p11_ap, 51.0 * 1e-4 + 1e-12)

            if r_val < 0.0:
                # American call with r < 0 fails _can_prune_american -> exact unpruned fallback
                p09_ac = v09.price_single_lr(
                    1, 100.0, 105.0, r_val, 5.0, 0.25, q=0.02, nsteps=51, exercise="american",
                )
                p11_ac = v11.price_single_lr_otm(
                    1, 100.0, 105.0, r_val, 5.0, 0.25, q=0.02, nsteps=51, exercise="american",
                    use_otm=True, otm_eps_mode="fixed", otm_eps=1e-3,
                )
                self.assertEqual(p11_ac, p09_ac)

    def test_micro_and_mega_scale_underlyings(self):
        # Micro-scale: scale_cap = 1e-6 * min(S, K) protects sub-cent options under inv_n2 / inv_n3
        for cp_i, S_i, K_i in ((1, 1e-3, 1e-3), (-1, 1e-3, 1e-3), (1, 1e-3, 1.05e-3)):
            p09 = v09.price_single_lr(
                cp_i, S_i, K_i, 0.045, 0.5, 0.25, q=0.013, nsteps=51, exercise="american",
            )
            for mode in ("inv_n2", "inv_n3"):
                p11 = v11.price_single_lr_otm(
                    cp_i, S_i, K_i, 0.045, 0.5, 0.25, q=0.013, nsteps=51,
                    exercise="american", use_otm=True, otm_eps_mode=mode, otm_eps=1e-4,
                )
                self.assertGreater(p11, 0.0)
                cap_bound = 51.0 * (1e-6 * min(S_i, K_i))
                self.assertGreaterEqual(p09 - p11, -1e-15)
                self.assertLessEqual(p09 - p11, cap_bound + 1e-15)

        # Mega-scale
        for cp_i, S_i, K_i in ((1, 1e5, 1e5), (-1, 1e5, 1.05e5)):
            p09 = v09.price_single_lr(
                cp_i, S_i, K_i, 0.045, 1.0, 0.25, q=0.013, nsteps=51, exercise="american",
            )
            p11 = v11.price_single_lr_otm(
                cp_i, S_i, K_i, 0.045, 1.0, 0.25, q=0.013, nsteps=51,
                exercise="american", use_otm=True, otm_eps_mode="inv_n2", otm_eps=1e-4,
            )
            self.assertTrue(math.isfinite(p11))
            self.assertGreater(p11, 0.0)
            bound = 51.0 * _eps_raw("inv_n2", 1e-4, 51)
            self.assertGreaterEqual(p09 - p11, -1e-9)
            self.assertLessEqual(p09 - p11, bound + 1e-9)

    def test_ultra_far_otm_o1_early_exit(self):
        # Call: k_lo > nsteps; Put: k_hi < 0
        cases = [
            (1, 100.0, 5000.0, 0.045, 0.05, 0.15, 0.013),
            (-1, 5000.0, 100.0, 0.045, 0.05, 0.15, 0.013),
        ]
        for cp_i, S_i, K_i, r_i, T_i, sig_i, q_i in cases:
            for exercise in ("american", "european"):
                p09 = v09.price_single_lr(
                    cp_i, S_i, K_i, r_i, T_i, sig_i, q=q_i, nsteps=51, exercise=exercise,
                )
                p11 = v11.price_single_lr_otm(
                    cp_i, S_i, K_i, r_i, T_i, sig_i, q=q_i, nsteps=51, exercise=exercise,
                    use_otm=True, otm_eps_mode="inv_n2", otm_eps=1e-4,
                )
                self.assertEqual(p11, 0.0)
                self.assertEqual(p09, 0.0)
                st = v11.batch_otm_truncation_stats(
                    cp_i, S_i, K_i, r_i, T_i, sig_i, q_i, nsteps=51,
                    exercise=exercise, richardson=False, use_otm=True,
                    otm_eps_mode="inv_n2", otm_eps=1e-4,
                )
                self.assertEqual(st["n_early_zero_exits"], 1)

    def test_extreme_overflow_log_space_fallback(self):
        for cp_i in (1, -1):
            for exercise in ("american", "european"):
                for use_bbs in (False, True):
                    p09 = v09.price_single_lr(
                        cp_i, 100.0, 100.0, 0.045, 5.0, 10.0, q=0.013,
                        nsteps=501, exercise=exercise, use_bbs=use_bbs,
                    )
                    p11 = v11.price_single_lr_otm(
                        cp_i, 100.0, 100.0, 0.045, 5.0, 10.0, q=0.013,
                        nsteps=501, exercise=exercise, use_bbs=use_bbs,
                        use_otm=True, otm_eps_mode="inv_n2", otm_eps=1e-4,
                    )
                    self.assertTrue(math.isfinite(p11))
                    self.assertEqual(p11, p09)

        st = v11.batch_otm_truncation_stats(
            np.array([1, -1], dtype=np.int8),
            100.0, 100.0, 0.045, 5.0, 10.0, 0.013,
            nsteps=501, exercise="american", richardson=False, use_otm=True,
        )
        self.assertEqual(st["n_log_space_fallbacks"], 2)

    def test_empty_batch_broadcasting_and_row_order_invariance(self):
        # Empty batch
        empty_cp = np.empty(0, dtype=np.int8)
        empty_f = np.empty(0, dtype=np.float64)
        out_sg = v11.price_batch_lr_otm(
            empty_cp, empty_f, empty_f, empty_f, empty_f, empty_f, empty_f, nsteps=51,
        )
        self.assertEqual(out_sg.shape, (0,))
        self.assertEqual(out_sg.dtype, np.float64)

        out_r = v11.price_batch_lr_otm_richardson(
            empty_cp, empty_f, empty_f, empty_f, empty_f, empty_f, empty_f, nsteps=51,
        )
        self.assertEqual(out_r.shape, (0,))
        self.assertEqual(out_r.dtype, np.float64)

        st_empty = v11.batch_otm_truncation_stats(
            empty_cp, empty_f, empty_f, empty_f, empty_f, empty_f, empty_f, nsteps=51,
        )
        self.assertEqual(st_empty["n_total"], 0)
        self.assertEqual(st_empty["n_valid"], 0)
        self.assertEqual(st_empty["n_grid_evals"], 0)
        self.assertEqual(st_empty["total_v11_nodes"], 0)
        self.assertEqual(st_empty["otm_nodes_skipped"], 0)

        # Scalar + 1D broadcasting
        K_vec = np.array([90.0, 100.0, 110.0], dtype=np.float64)
        p_bcast = v11.price_batch_lr_otm_richardson(
            1, 100.0, K_vec, 0.045, 0.5, 0.25, 0.013, nsteps=51,
        )
        self.assertEqual(p_bcast.shape, (3,))
        for idx, k_val in enumerate(K_vec):
            p_sc = v11.price_single_lr_otm_richardson(
                1, 100.0, float(k_val), 0.045, 0.5, 0.25, q=0.013, nsteps=51,
            )
            self.assertEqual(float(p_bcast[idx]), p_sc)

        # Shuffled row-order invariance under OpenMP parallel execution
        cp, S, K, r, T, sig, q = self.chains["strat"]
        rng = np.random.default_rng(112358)
        perm = rng.permutation(len(cp))

        p_orig = v11.price_batch_lr_otm_richardson(
            cp, S, K, r, T, sig, q, nsteps=101, parallel=True, num_threads=4,
        )
        p_shuf = v11.price_batch_lr_otm_richardson(
            cp[perm], S[perm], K[perm], r[perm], T[perm], sig[perm], q[perm],
            nsteps=101, parallel=True, num_threads=4,
        )
        self.assertTrue(np.array_equal(p_shuf, p_orig[perm]))

    def test_row_level_invalid_inputs_and_nan_propagation(self):
        # Mix invalid rows with valid neighbors in a batch large enough to exercise parallel prange
        valid_rows = [
            (1, 100.0, 100.0, 0.045, 0.5, 0.25, 0.013),
            (-1, 100.0, 105.0, 0.045, 1.0, 0.20, 0.050),
        ]
        invalid_rows = [
            (1, 0.0, 100.0, 0.045, 0.5, 0.25, 0.013),
            (1, -10.0, 100.0, 0.045, 0.5, 0.25, 0.013),
            (-1, 100.0, 0.0, 0.045, 0.5, 0.25, 0.013),
            (-1, 100.0, -5.0, 0.045, 0.5, 0.25, 0.013),
            (1, 100.0, 100.0, 0.045, -0.1, 0.25, 0.013),
            (-1, 100.0, 100.0, 0.045, 0.5, -0.1, 0.013),
            (1, math.nan, 100.0, 0.045, 0.5, 0.25, 0.013),
            (1, 100.0, math.nan, 0.045, 0.5, 0.25, 0.013),
            (1, 100.0, 100.0, math.nan, 0.5, 0.25, 0.013),
            (1, 100.0, 100.0, 0.045, math.nan, 0.25, 0.013),
            (1, 100.0, 100.0, 0.045, 0.5, math.nan, 0.013),
            (1, 100.0, 100.0, 0.045, 0.5, 0.25, math.nan),
            (1, math.inf, 100.0, 0.045, 0.5, 0.25, 0.013),
            (-1, 100.0, 100.0, -math.inf, 0.5, 0.25, 0.013),
        ]
        # Repeat pattern so total_work exceeds _PARALLEL_WORK_THRESHOLD at N=51
        rows = []
        is_invalid = []
        for _ in range(4):
            for v in valid_rows:
                rows.append(v)
                is_invalid.append(False)
            for inv in invalid_rows:
                rows.append(inv)
                is_invalid.append(True)

        cp = np.array([x[0] for x in rows], dtype=np.int8)
        S = np.array([x[1] for x in rows], dtype=np.float64)
        K = np.array([x[2] for x in rows], dtype=np.float64)
        r = np.array([x[3] for x in rows], dtype=np.float64)
        T = np.array([x[4] for x in rows], dtype=np.float64)
        sig = np.array([x[5] for x in rows], dtype=np.float64)
        q = np.array([x[6] for x in rows], dtype=np.float64)
        inv_mask = np.array(is_invalid, dtype=bool)

        clean_ref_sg = [
            v11.price_single_lr_otm(
                v[0], v[1], v[2], v[3], v[4], v[5], q=v[6], nsteps=51,
            )
            for v in valid_rows
        ]
        clean_ref_r = [
            v11.price_single_lr_otm_richardson(
                v[0], v[1], v[2], v[3], v[4], v[5], q=v[6], nsteps=51,
            )
            for v in valid_rows
        ]

        for parallel in (False, True):
            out_sg = v11.price_batch_lr_otm(
                cp, S, K, r, T, sig, q, nsteps=51, parallel=parallel, num_threads=4,
            )
            out_r = v11.price_batch_lr_otm_richardson(
                cp, S, K, r, T, sig, q, nsteps=51, parallel=parallel, num_threads=4,
            )
            self.assertTrue(np.all(np.isnan(out_sg[inv_mask])))
            self.assertTrue(np.all(np.isnan(out_r[inv_mask])))

            valid_sg = out_sg[~inv_mask]
            valid_r = out_r[~inv_mask]
            expected_sg = np.tile(clean_ref_sg, 4)
            expected_r = np.tile(clean_ref_r, 4)
            self.assertTrue(np.array_equal(valid_sg, expected_sg))
            self.assertTrue(np.array_equal(valid_r, expected_r))

        # Scalar NaN propagation
        self.assertTrue(math.isnan(v11.price_single_lr_otm(1, math.nan, 100.0, 0.045, 0.5, 0.25)))
        self.assertTrue(
            math.isnan(v11.price_single_lr_otm_richardson(-1, -1.0, 100.0, 0.045, 0.5, 0.25))
        )

    def test_structural_validation_raises_value_error(self):
        # 1. Invalid callput values including strict bool rejection on batch AND scalar APIs
        bad_callputs = [0, 2, -2, 1.5, True, False, np.bool_(True), np.bool_(False)]
        for bad_cp in bad_callputs:
            with self.assertRaises(ValueError, msg=f"batch single-grid accepted callput={bad_cp!r}"):
                v11.price_batch_lr_otm(bad_cp, 100.0, 100.0, 0.045, 0.5, 0.25, 0.013)
            with self.assertRaises(ValueError, msg=f"batch richardson accepted callput={bad_cp!r}"):
                v11.price_batch_lr_otm_richardson(bad_cp, 100.0, 100.0, 0.045, 0.5, 0.25, 0.013)
            with self.assertRaises(ValueError, msg=f"stats accepted callput={bad_cp!r}"):
                v11.batch_otm_truncation_stats(bad_cp, 100.0, 100.0, 0.045, 0.5, 0.25, 0.013)
            with self.assertRaises(ValueError, msg=f"scalar single-grid accepted callput={bad_cp!r}"):
                v11.price_single_lr_otm(bad_cp, 100.0, 100.0, 0.045, 0.5, 0.25)
            with self.assertRaises(ValueError, msg=f"scalar richardson accepted callput={bad_cp!r}"):
                v11.price_single_lr_otm_richardson(bad_cp, 100.0, 100.0, 0.045, 0.5, 0.25)

        with self.assertRaises(ValueError):
            v11.price_batch_lr_otm(
                np.array([True, False], dtype=np.bool_), 100.0, 100.0, 0.045, 0.5, 0.25, 0.013,
            )

        # 2. Invalid nsteps
        for bad_n in (0, -3, 2, 50):
            with self.assertRaises(ValueError):
                v11.price_batch_lr_otm(1, 100.0, 100.0, 0.045, 0.5, 0.25, 0.013, nsteps=bad_n)
            with self.assertRaises(ValueError):
                v11.price_single_lr_otm(1, 100.0, 100.0, 0.045, 0.5, 0.25, nsteps=bad_n)
        for bad_n in (0, -3, 1, 2, 50):
            with self.assertRaises(ValueError):
                v11.price_batch_lr_otm_richardson(
                    1, 100.0, 100.0, 0.045, 0.5, 0.25, 0.013, nsteps=bad_n
                )
            with self.assertRaises(ValueError):
                v11.price_single_lr_otm_richardson(1, 100.0, 100.0, 0.045, 0.5, 0.25, nsteps=bad_n)
            with self.assertRaises(ValueError):
                v11.batch_otm_truncation_stats(
                    1, 100.0, 100.0, 0.045, 0.5, 0.25, 0.013, nsteps=bad_n, richardson=True
                )

        # 3. richardson=True with use_bbs=True in batch_otm_truncation_stats
        with self.assertRaises(ValueError):
            v11.batch_otm_truncation_stats(
                1, 100.0, 100.0, 0.045, 0.5, 0.25, 0.013,
                nsteps=51, richardson=True, use_bbs=True,
            )

        # 4. Invalid exercise, schedule, otm_eps_mode
        with self.assertRaises(ValueError):
            v11.price_batch_lr_otm(1, 100.0, 100.0, 0.045, 0.5, 0.25, 0.013, exercise="bermudan")
        with self.assertRaises(ValueError):
            v11.price_batch_lr_otm_richardson(
                1, 100.0, 100.0, 0.045, 0.5, 0.25, 0.013, exercise="bermudan"
            )
        with self.assertRaises(ValueError):
            v11.price_batch_lr_otm(1, 100.0, 100.0, 0.045, 0.5, 0.25, 0.013, schedule="auto")
        with self.assertRaises(ValueError):
            v11.price_batch_lr_otm_richardson(
                1, 100.0, 100.0, 0.045, 0.5, 0.25, 0.013, schedule="auto"
            )
        with self.assertRaises(ValueError):
            v11.price_batch_lr_otm(1, 100.0, 100.0, 0.045, 0.5, 0.25, 0.013, otm_eps_mode="linear")
        with self.assertRaises(ValueError):
            v11.price_single_lr_otm(1, 100.0, 100.0, 0.045, 0.5, 0.25, otm_eps_mode="linear")
        with self.assertRaises(ValueError):
            v11.batch_otm_truncation_stats(
                1, 100.0, 100.0, 0.045, 0.5, 0.25, 0.013, otm_eps_mode="linear"
            )

        # 5. Invalid otm_eps (< 0, NaN, +/-inf) and num_threads < 0
        for bad_eps in (-1e-6, float("nan"), float("inf"), float("-inf")):
            with self.assertRaises(ValueError):
                v11.price_batch_lr_otm(1, 100.0, 100.0, 0.045, 0.5, 0.25, 0.013, otm_eps=bad_eps)
            with self.assertRaises(ValueError):
                v11.price_batch_lr_otm_richardson(
                    1, 100.0, 100.0, 0.045, 0.5, 0.25, 0.013, otm_eps=bad_eps
                )
            with self.assertRaises(ValueError):
                v11.price_single_lr_otm(1, 100.0, 100.0, 0.045, 0.5, 0.25, otm_eps=bad_eps)
            with self.assertRaises(ValueError):
                v11.price_single_lr_otm_richardson(
                    1, 100.0, 100.0, 0.045, 0.5, 0.25, otm_eps=bad_eps
                )
            with self.assertRaises(ValueError):
                v11.batch_otm_truncation_stats(
                    1, 100.0, 100.0, 0.045, 0.5, 0.25, 0.013, otm_eps=bad_eps
                )

        with self.assertRaises(ValueError):
            v11.price_batch_lr_otm(1, 100.0, 100.0, 0.045, 0.5, 0.25, 0.013, num_threads=-1)
        with self.assertRaises(ValueError):
            v11.price_batch_lr_otm_richardson(
                1, 100.0, 100.0, 0.045, 0.5, 0.25, 0.013, num_threads=-1
            )

        # 6. 2D arrays and mismatched lengths
        with self.assertRaises(ValueError):
            v11.price_batch_lr_otm(
                1, np.ones((2, 2)), 100.0, 0.045, 0.5, 0.25, 0.013
            )
        with self.assertRaises(ValueError):
            v11.price_batch_lr_otm_richardson(
                1, np.array([100.0, 101.0]), np.array([100.0, 101.0, 102.0]),
                0.045, 0.5, 0.25, 0.013,
            )
        with self.assertRaises(ValueError):
            v11.price_batch_lr_otm(
                1, np.empty(0, dtype=np.float64), np.array([100.0, 101.0]),
                0.045, 0.5, 0.25, 0.013,
            )


class TestParallelDeterminismAndTelemetry(unittest.TestCase):
    """Bit-for-bit thread/schedule invariance, telemetry invariants, and static source audit."""

    @classmethod
    def setUpClass(cls):
        cls.chains = _load_chains()

    def test_thread_and_schedule_bit_for_bit_invariance(self):
        for key in ("base", "hdiv"):
            cp, S, K, r, T, sig, q = self.chains[key]

            ref_sg = v11.price_batch_lr_otm(
                cp, S, K, r, T, sig, q, nsteps=101, parallel=False,
            )
            ref_r = v11.price_batch_lr_otm_richardson(
                cp, S, K, r, T, sig, q, nsteps=101, parallel=False,
            )

            for n_threads in (1, 2, 6, 8, 12, 22):
                p_sg = v11.price_batch_lr_otm(
                    cp, S, K, r, T, sig, q, nsteps=101,
                    parallel=True, num_threads=n_threads, schedule="guided",
                )
                p_r = v11.price_batch_lr_otm_richardson(
                    cp, S, K, r, T, sig, q, nsteps=101,
                    parallel=True, num_threads=n_threads, schedule="guided",
                )
                self.assertTrue(
                    np.array_equal(p_sg, ref_sg),
                    f"Single-grid thread mismatch on {key} threads={n_threads}",
                )
                self.assertTrue(
                    np.array_equal(p_r, ref_r),
                    f"Richardson thread mismatch on {key} threads={n_threads}",
                )

            for sched in ("guided", "dynamic", "static"):
                p_sg = v11.price_batch_lr_otm(
                    cp, S, K, r, T, sig, q, nsteps=101,
                    parallel=True, num_threads=8, schedule=sched,
                )
                p_r = v11.price_batch_lr_otm_richardson(
                    cp, S, K, r, T, sig, q, nsteps=101,
                    parallel=True, num_threads=8, schedule=sched,
                )
                self.assertTrue(np.array_equal(p_sg, ref_sg))
                self.assertTrue(np.array_equal(p_r, ref_r))

    def test_telemetry_invariants_and_monotonicity(self):
        expected_keys = {
            "n_total",
            "n_valid",
            "n_degenerate_or_invalid",
            "n_grid_evals",
            "n_lr_fallbacks",
            "n_otm_active",
            "n_otm_bypassed_non_prune",
            "n_log_space_fallbacks",
            "n_early_zero_exits",
            "total_full_nodes",
            "total_v09_equiv_nodes",
            "total_v11_nodes",
            "otm_nodes_skipped",
            "node_ratio_vs_full",
            "node_ratio_vs_v09",
            "otm_skip_fraction_vs_v09",
            "calls_node_ratio_vs_v09",
            "puts_node_ratio_vs_v09",
            "otm_eps_mode",
            "otm_eps",
            "eps_N",
            "eps_N_half",
            "theoretical_max_trunc_err_bound",
        }

        cp_s, S_s, K_s, r_s, T_s, sig_s, q_s = self.chains["strat"]
        cp_h, S_h, K_h, r_h, T_h, sig_h, q_h = self.chains["strat_hdiv"]

        # 1. Check exact schema and identities for richardson=True and richardson=False
        for richardson in (False, True):
            st = v11.batch_otm_truncation_stats(
                cp_s, S_s, K_s, r_s, T_s, sig_s, q_s,
                nsteps=201, exercise="american", richardson=richardson,
                use_otm=True, otm_eps_mode="inv_n2", otm_eps=1e-4,
            )
            self.assertTrue(expected_keys.issubset(st.keys()))
            self.assertEqual(st["n_total"], 100)
            self.assertEqual(st["n_valid"], 100)
            self.assertEqual(st["n_degenerate_or_invalid"], 0)
            self.assertEqual(st["n_grid_evals"], 200 if richardson else 100)
            self.assertLessEqual(st["total_v11_nodes"], st["total_v09_equiv_nodes"])
            self.assertLessEqual(st["total_v09_equiv_nodes"], st["total_full_nodes"])
            self.assertEqual(
                st["otm_nodes_skipped"],
                st["total_v09_equiv_nodes"] - st["total_v11_nodes"],
            )
            self.assertAlmostEqual(
                st["node_ratio_vs_v09"] + st["otm_skip_fraction_vs_v09"], 1.0, places=12
            )
            self.assertEqual(st["otm_eps_mode"], "inv_n2")
            self.assertAlmostEqual(st["otm_eps"], 1e-4, places=15)
            self.assertAlmostEqual(st["eps_N"], _eps_raw("inv_n2", 1e-4, 201), places=15)
            if richardson:
                self.assertAlmostEqual(
                    st["eps_N_half"], _eps_raw("inv_n2", 1e-4, _n_half(201)), places=15
                )
                self.assertAlmostEqual(
                    st["theoretical_max_trunc_err_bound"],
                    _richardson_bound("inv_n2", 1e-4, 201, "american"),
                    places=15,
                )
            else:
                self.assertIsNone(st["eps_N_half"])
                self.assertAlmostEqual(
                    st["theoretical_max_trunc_err_bound"],
                    201.0 * _eps_raw("inv_n2", 1e-4, 201),
                    places=15,
                )

        # 2. Monotonicity in tolerance: nodes(1e-3/N^2) <= nodes(1e-4/N^2) <= nodes(0) <= nodes(off)
        st_aggr = v11.batch_otm_truncation_stats(
            cp_s, S_s, K_s, r_s, T_s, sig_s, q_s,
            nsteps=201, richardson=True, use_otm=True, otm_eps_mode="inv_n2", otm_eps=1e-3,
        )
        st_def = v11.batch_otm_truncation_stats(
            cp_s, S_s, K_s, r_s, T_s, sig_s, q_s,
            nsteps=201, richardson=True, use_otm=True, otm_eps_mode="inv_n2", otm_eps=1e-4,
        )
        st_zero = v11.batch_otm_truncation_stats(
            cp_s, S_s, K_s, r_s, T_s, sig_s, q_s,
            nsteps=201, richardson=True, use_otm=True, otm_eps_mode="zero",
        )
        st_off = v11.batch_otm_truncation_stats(
            cp_s, S_s, K_s, r_s, T_s, sig_s, q_s,
            nsteps=201, richardson=True, use_otm=False,
        )
        self.assertLessEqual(st_aggr["total_v11_nodes"], st_def["total_v11_nodes"])
        self.assertLessEqual(st_def["total_v11_nodes"], st_zero["total_v11_nodes"])
        self.assertLessEqual(st_zero["total_v11_nodes"], st_off["total_v11_nodes"])
        self.assertEqual(st_off["otm_nodes_skipped"], 0)
        self.assertEqual(st_off["node_ratio_vs_v09"], 1.0)

        # 3. Concrete node-reduction milestones at N = 501 on stratified_100 chains
        st_base_501 = v11.batch_otm_truncation_stats(
            cp_s, S_s, K_s, r_s, T_s, sig_s, q_s,
            nsteps=501, richardson=True, use_otm=True, otm_eps_mode="inv_n2", otm_eps=1e-4,
        )
        st_hdiv_501 = v11.batch_otm_truncation_stats(
            cp_h, S_h, K_h, r_h, T_h, sig_h, q_h,
            nsteps=501, richardson=True, use_otm=True, otm_eps_mode="inv_n2", otm_eps=1e-4,
        )
        self.assertLess(st_base_501["node_ratio_vs_v09"], 0.60)
        self.assertLess(st_hdiv_501["node_ratio_vs_v09"], 0.45)

        # 4. count_lr_fallbacks drop-in parity with v09
        for key in ("base", "hdiv"):
            arrs = self.chains[key]
            self.assertEqual(
                v11.count_lr_fallbacks(*arrs, nsteps=51),
                v09.count_lr_fallbacks(*arrs, nsteps=51),
            )

    def test_static_source_audit_no_fmax_no_em_dash(self):
        src_path = ROOT / "engines" / "v11_lr_otm_truncated.pyx"
        text = src_path.read_text(encoding="utf-8")
        self.assertIsNone(
            re.search(r"\bfmax\s*\(", text),
            "v11_lr_otm_truncated.pyx must not call C99 fmax()",
        )
        self.assertNotIn(
            "\u2014",
            text,
            "v11_lr_otm_truncated.pyx must not contain em dashes",
        )


if __name__ == "__main__":
    unittest.main()
