"""Unit tests for Step 5: Terminal Black-Scholes (v04_crr_bbs and v04b_crr_bbsr)."""

import ast
import math
from pathlib import Path
import re
import sys
import unittest

import numpy as np
import pandas as pd
from scipy.stats import norm

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT.parent / "data" / "processed"
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'engines'))

import v04_crr_bbs
import v04b_crr_bbsr
from v01_crr_pure_python import crr_pure_python
from v04_crr_bbs import bs_one_step, crr_bbs, price_batch_crr_bbs
from v04b_crr_bbsr import crr_bbsr, price_batch_crr_bbsr


def _order_estimate(errors, ns) -> float:
    """Return empirical convergence order (-slope of log|err| vs log(N))."""
    e = np.abs(np.asarray(errors, dtype=np.float64))
    ln = np.log(np.asarray(ns, dtype=np.float64))
    mask = np.isfinite(e) & (e > 0.0)
    if int(mask.sum()) < 2:
        raise ValueError("order_estimate requires at least 2 positive finite errors")
    le = np.log(e[mask])
    ln = ln[mask]
    design = np.vstack([ln, np.ones_like(ln)]).T
    slope, _ = np.linalg.lstsq(design, le, rcond=None)[0]
    return float(-slope)


def _bsm_reference(
    callput: int,
    S: float,
    K: float,
    r: float,
    q: float,
    sigma: float,
    dt: float,
) -> float:
    """Independent textbook 1-step BSM using math.erfc (no tail cutoff or shortcut)."""
    xi = 1.0 if callput >= 0 else -1.0
    if dt == 0.0:
        return max(0.0, xi * (S - K))
    S_q = S * math.exp(-q * dt)
    K_r = K * math.exp(-r * dt)
    if S <= 0.0:
        return 0.0 if xi > 0.0 else K_r
    vol_dt = sigma * math.sqrt(dt)
    if vol_dt <= 1e-12:
        return max(0.0, xi * (S_q - K_r))
    d1 = (math.log(S / K) + (r - q + 0.5 * sigma * sigma) * dt) / vol_dt
    d2 = d1 - vol_dt
    inv_sqrt2 = 1.0 / math.sqrt(2.0)
    if xi > 0.0:
        return S_q * 0.5 * math.erfc(-d1 * inv_sqrt2) - K_r * 0.5 * math.erfc(-d2 * inv_sqrt2)
    return K_r * 0.5 * math.erfc(d2 * inv_sqrt2) - S_q * 0.5 * math.erfc(d1 * inv_sqrt2)


def _bbs_pure_python_reference(
    callput: int,
    S0: float,
    K: float,
    r: float,
    T: float,
    sigma: float,
    divrate: float = 0.0,
    borrow_cost: float = 0.0,
    nsteps: int = 100,
    exercise: str = "american",
) -> float:
    """Independent pure-Python Broadie-Detemple BBS reference implementation."""
    if nsteps < 2:
        raise ValueError("BBS requires nsteps >= 2")
    q = divrate + borrow_cost
    dt = T / nsteps
    vol_dt = sigma * math.sqrt(dt)
    u = math.exp(vol_dt)
    d = 1.0 / u
    g = math.expm1((r - q) * dt) + 1.0
    p = (g - d) / (u - d)
    if not (0.0 < p < 1.0):
        raise ValueError(f"risk-neutral probability {p} outside (0, 1)")
    disc = math.exp(-r * dt)
    xi = 1.0 if callput >= 0 else -1.0
    is_american = exercise == "american"

    V = [0.0] * nsteps
    for k in range(nsteps):
        s_node = S0 * math.exp((2 * k - (nsteps - 1)) * vol_dt)
        v_bs = _bsm_reference(callput, s_node, K, r, q, sigma, dt)
        if is_american:
            intr = xi * (s_node - K)
            V[k] = intr if intr > v_bs else v_bs
        else:
            V[k] = v_bs

    for step in range(nsteps - 2, -1, -1):
        for k in range(step + 1):
            cont = disc * (p * V[k + 1] + (1.0 - p) * V[k])
            if is_american:
                s_node = S0 * math.exp((2 * k - step) * vol_dt)
                intr = xi * (s_node - K)
                V[k] = intr if intr > cont else cont
            else:
                V[k] = cont
    return V[0]


def _extract_chain_arrays(df: pd.DataFrame):
    """Extract contiguous typed arrays from a benchmark chain DataFrame."""
    cp = np.where(df["option_type"].to_numpy() == "call", 1, -1).astype(np.int8)
    S = np.ascontiguousarray(df["S"].to_numpy(dtype=np.float64))
    K = np.ascontiguousarray(df["K"].to_numpy(dtype=np.float64))
    r = np.ascontiguousarray(df["r"].to_numpy(dtype=np.float64))
    T = np.ascontiguousarray(df["T"].to_numpy(dtype=np.float64))
    sigma = np.ascontiguousarray(df["sigma"].to_numpy(dtype=np.float64))
    q = np.ascontiguousarray(df["q"].to_numpy(dtype=np.float64))
    return cp, S, K, r, T, sigma, q


class TestCrrBbsAndBbsr(unittest.TestCase):
    def test_modules_are_compiled_so(self):
        self.assertIsNotNone(v04_crr_bbs.__file__)
        self.assertIsNotNone(v04b_crr_bbsr.__file__)
        self.assertTrue(
            v04_crr_bbs.__file__.endswith(".so"),
            f"Expected compiled .so for v04_crr_bbs, got {v04_crr_bbs.__file__}",
        )
        self.assertTrue(
            v04b_crr_bbsr.__file__.endswith(".so"),
            f"Expected compiled .so for v04b_crr_bbsr, got {v04b_crr_bbsr.__file__}",
        )

    def test_bs_one_step_against_mpmath_goldens(self):
        # 50-digit mpmath goldens from refs/pyvolr/crates/core/src/bsm.rs
        active_goldens = [
            ("benign_call", 1, 100.0, 100.0, 0.05, 0.0, 0.2, 1.0, 10.450583572185568),
            ("benign_put", -1, 100.0, 105.0, 0.05, 0.02, 0.25, 0.5, 8.92305213750915),
            ("deep_itm_call", 1, 100.0, 50.0, 0.05, 0.0, 0.2, 0.5, 51.23450474417435),
            (
                "very_deep_otm_call",
                1,
                100.0,
                300.0,
                0.03,
                0.0,
                0.2,
                0.25,
                7.924761804025656e-28,
            ),
        ]
        for label, cp, S, K, r, q, sigma, dt, expected in active_goldens:
            got = bs_one_step(cp, S, K, r, q, sigma, dt)
            rel = abs(got - expected) / expected
            self.assertLess(
                rel,
                1e-12,
                f"{label}: got={got:.16e}, expected={expected:.16e}, rel={rel:.3e}",
            )

        # deep_otm_put has d2 = +30.15 > 12.0 and intentionally hits the tail fast-path -> 0.0
        deep_otm_put_expected = 1.743957269143156e-201
        got_deep_otm_put = bs_one_step(-1, 100.0, 60.0, 0.05, 0.0, 0.12, 0.02)
        self.assertEqual(got_deep_otm_put, 0.0)
        self.assertLess(abs(got_deep_otm_put - deep_otm_put_expected), 1e-14)

        # Sign normalization on callput (0 -> call, +/-200 -> call/put)
        self.assertEqual(
            bs_one_step(0, 100.0, 100.0, 0.05, 0.0, 0.2, 1.0),
            bs_one_step(1, 100.0, 100.0, 0.05, 0.0, 0.2, 1.0),
        )
        self.assertEqual(
            bs_one_step(200, 100.0, 100.0, 0.05, 0.0, 0.2, 1.0),
            bs_one_step(1, 100.0, 100.0, 0.05, 0.0, 0.2, 1.0),
        )
        self.assertEqual(
            bs_one_step(-200, 100.0, 105.0, 0.05, 0.02, 0.25, 0.5),
            bs_one_step(-1, 100.0, 105.0, 0.05, 0.02, 0.25, 0.5),
        )

        # Cross-check against scipy.stats.norm.cdf across ATM/ITM/OTM, q, and small dt
        S = 689.17
        r = 0.045
        sigma = 0.22
        for dt in (1e-4, 0.01):
            for q in (0.0, 0.013, 0.050):
                for K in (550.0, 689.17, 820.0):
                    vol_dt = sigma * math.sqrt(dt)
                    d1 = (math.log(S / K) + (r - q + 0.5 * sigma * sigma) * dt) / vol_dt
                    d2 = d1 - vol_dt
                    S_q = S * math.exp(-q * dt)
                    K_r = K * math.exp(-r * dt)
                    scipy_call = S_q * norm.cdf(d1) - K_r * norm.cdf(d2)
                    scipy_put = K_r * norm.cdf(-d2) - S_q * norm.cdf(-d1)

                    c_val = bs_one_step(1, S, K, r, q, sigma, dt)
                    p_val = bs_one_step(-1, S, K, r, q, sigma, dt)
                    scale = max(S, K)
                    self.assertLess(abs(c_val - scipy_call), 1e-11 * scale)
                    self.assertLess(abs(p_val - scipy_put), 1e-11 * scale)
                    parity_res = abs((c_val - p_val) - (S_q - K_r))
                    self.assertLess(parity_res, 1e-12 * scale)

    def test_bs_one_step_degenerate_and_validation(self):
        # dt == 0.0 returns immediate intrinsic
        self.assertEqual(bs_one_step(1, 110.0, 100.0, 0.05, 0.02, 0.2, 0.0), 10.0)
        self.assertEqual(bs_one_step(1, 90.0, 100.0, 0.05, 0.02, 0.2, 0.0), 0.0)
        self.assertEqual(bs_one_step(-1, 90.0, 100.0, 0.05, 0.02, 0.2, 0.0), 10.0)
        self.assertEqual(bs_one_step(-1, 110.0, 100.0, 0.05, 0.02, 0.2, 0.0), 0.0)
        self.assertEqual(bs_one_step(1, 105.0, 100.0, 0.05, 0.02, 0.0, 0.0), 5.0)

        # sigma == 0.0 returns split discounted forward intrinsic
        r, q, dt = 0.05, 0.013, 0.25
        for S, K in ((110.0, 100.0), (90.0, 100.0), (100.0, 100.0)):
            S_q = S * math.exp(-q * dt)
            K_r = K * math.exp(-r * dt)
            self.assertAlmostEqual(
                bs_one_step(1, S, K, r, q, 0.0, dt),
                max(0.0, S_q - K_r),
                places=13,
            )
            self.assertAlmostEqual(
                bs_one_step(-1, S, K, r, q, 0.0, dt),
                max(0.0, K_r - S_q),
                places=13,
            )

        # Very small sigma * sqrt(dt) in {1e-14, 1e-12, 1e-8} stays finite and matches limit
        dt_small = 1e-4
        sqrt_dt = math.sqrt(dt_small)
        for target_vol_dt in (1e-14, 1e-12, 1e-8):
            sigma_small = target_vol_dt / sqrt_dt
            for S, K in ((105.0, 100.0), (95.0, 100.0), (100.0, 100.0)):
                S_q = S * math.exp(-q * dt_small)
                K_r = K * math.exp(-r * dt_small)
                for cp, xi in ((1, 1.0), (-1, -1.0)):
                    val = bs_one_step(cp, S, K, r, q, sigma_small, dt_small)
                    self.assertTrue(math.isfinite(val))
                    self.assertGreaterEqual(val, 0.0)
                    expected_intr = max(0.0, xi * (S_q - K_r))
                    if target_vol_dt <= 1e-12:
                        self.assertAlmostEqual(val, expected_intr, places=13)
                    else:
                        # At 1e-8, ITM/OTM matches forward intrinsic; ATM has tiny O(S*vol_dt) time value
                        self.assertLess(abs(val - expected_intr), 1e-5)

        # Invalid numeric inputs raise ValueError
        invalid_value_cases = [
            (1, 0.0, 100.0, 0.05, 0.0, 0.2, 0.1),
            (1, -10.0, 100.0, 0.05, 0.0, 0.2, 0.1),
            (1, 100.0, 0.0, 0.05, 0.0, 0.2, 0.1),
            (1, 100.0, -5.0, 0.05, 0.0, 0.2, 0.1),
            (1, 100.0, 100.0, 0.05, 0.0, -0.1, 0.1),
            (1, 100.0, 100.0, 0.05, 0.0, 0.2, -0.01),
            (1, math.nan, 100.0, 0.05, 0.0, 0.2, 0.1),
            (1, 100.0, math.nan, 0.05, 0.0, 0.2, 0.1),
            (1, 100.0, 100.0, math.nan, 0.0, 0.2, 0.1),
            (1, 100.0, 100.0, 0.05, math.nan, 0.2, 0.1),
            (1, 100.0, 100.0, 0.05, 0.0, math.nan, 0.1),
            (1, 100.0, 100.0, 0.05, 0.0, 0.2, math.nan),
            (1, math.inf, 100.0, 0.05, 0.0, 0.2, 0.1),
            (1, 100.0, 100.0, math.inf, 0.0, 0.2, 0.1),
            (1, 100.0, 100.0, 0.05, 0.0, math.inf, 0.1),
            (1, 100.0, 100.0, 0.05, 0.0, 0.2, math.inf),
        ]
        for args in invalid_value_cases:
            with self.assertRaises(ValueError, msg=f"Expected ValueError for {args}"):
                bs_one_step(*args)

        # bool / float callput raise TypeError
        for bad_cp in (True, False, 1.0, -1.0, "call"):
            with self.assertRaises(TypeError, msg=f"Expected TypeError for callput={bad_cp!r}"):
                bs_one_step(bad_cp, 100.0, 100.0, 0.05, 0.0, 0.2, 0.1)

    def test_bbs_parity_with_independent_python_reference(self):
        configs = [
            (1, 100.0, 100.0, 0.05, 1.0, 0.20, 0.0, 0.0, "american"),
            (-1, 100.0, 100.0, 0.05, 1.0, 0.20, 0.0, 0.0, "american"),
            (1, 100.0, 95.0, 0.045, 0.5, 0.25, 0.013, 0.0, "european"),
            (-1, 100.0, 105.0, 0.045, 0.5, 0.25, 0.013, 0.0, "european"),
            (1, 689.17, 695.0, 0.045, 0.550685, 0.17097, 0.050, 0.0, "american"),
            (-1, 689.17, 695.0, 0.045, 0.550685, 0.17097, 0.013, 0.0, "american"),
            (1, 100.0, 102.0, 0.04, 0.75, 0.30, 0.015, 0.025, "american"),
            (-1, 100.0, 98.0, 0.04, 0.75, 0.30, 0.015, 0.025, "european"),
        ]
        max_diff = 0.0
        for cp, S0, K, r, T, sigma, divrate, borrow_cost, ex in configs:
            for nsteps in (2, 12, 25, 50, 100):
                got = crr_bbs(
                    cp,
                    S0,
                    K,
                    r,
                    T,
                    sigma,
                    divrate=divrate,
                    borrow_cost=borrow_cost,
                    nsteps=nsteps,
                    exercise=ex,
                )
                ref = _bbs_pure_python_reference(
                    cp,
                    S0,
                    K,
                    r,
                    T,
                    sigma,
                    divrate=divrate,
                    borrow_cost=borrow_cost,
                    nsteps=nsteps,
                    exercise=ex,
                )
                diff = abs(got - ref)
                max_diff = max(max_diff, diff)
                self.assertLess(
                    diff,
                    1e-11,
                    f"Mismatch for {(cp, S0, K, divrate, borrow_cost, ex, nsteps)}: "
                    f"got={got}, ref={ref}, diff={diff:.3e}",
                )
        self.assertLess(max_diff, 1e-11)

    def test_bbsr_algebraic_identity(self):
        cases = [
            (1, 100.0, 100.0, 0.05, 1.0, 0.20, 0.0, 0.0, "american"),
            (-1, 100.0, 100.0, 0.05, 1.0, 0.20, 0.0, 0.0, "american"),
            (1, 100.0, 105.0, 0.045, 0.5, 0.22, 0.05, 0.01, "european"),
            (-1, 689.17, 695.0, 0.045, 0.550685, 0.17097, 0.013, 0.0, "american"),
            # Deep ITM put near early-exercise boundary and deep OTM call
            (-1, 50.0, 100.0, 0.08, 0.5, 0.15, 0.0, 0.0, "american"),
            (1, 50.0, 150.0, 0.04, 0.25, 0.15, 0.01, 0.0, "european"),
        ]
        for cp, S0, K, r, T, sigma, divrate, borrow_cost, ex in cases:
            xi = 1.0 if cp >= 0 else -1.0
            lower = max(0.0, xi * (S0 - K)) if ex == "american" else 0.0
            for nsteps in (4, 24, 50, 100):
                v_bbsr = crr_bbsr(
                    cp,
                    S0,
                    K,
                    r,
                    T,
                    sigma,
                    divrate=divrate,
                    borrow_cost=borrow_cost,
                    nsteps=nsteps,
                    exercise=ex,
                )
                v_full = crr_bbs(
                    cp,
                    S0,
                    K,
                    r,
                    T,
                    sigma,
                    divrate=divrate,
                    borrow_cost=borrow_cost,
                    nsteps=nsteps,
                    exercise=ex,
                )
                v_half = crr_bbs(
                    cp,
                    S0,
                    K,
                    r,
                    T,
                    sigma,
                    divrate=divrate,
                    borrow_cost=borrow_cost,
                    nsteps=nsteps // 2,
                    exercise=ex,
                )
                expected = max(lower, 2.0 * v_full - v_half)
                self.assertLess(
                    abs(v_bbsr - expected),
                    1e-14,
                    f"Algebraic identity failed for nsteps={nsteps}, ex={ex}: "
                    f"got={v_bbsr}, expected={expected}",
                )

        # Exercise heap-allocated workspace path (nsteps > 1024) in both scalar APIs
        v_full_heap = crr_bbs(-1, 100.0, 100.0, 0.05, 1.0, 0.20, nsteps=1100, exercise="american")
        v_half_heap = crr_bbs(-1, 100.0, 100.0, 0.05, 1.0, 0.20, nsteps=550, exercise="american")
        v_bbsr_heap = crr_bbsr(-1, 100.0, 100.0, 0.05, 1.0, 0.20, nsteps=1100, exercise="american")
        self.assertLess(abs(v_bbsr_heap - max(0.0, 2.0 * v_full_heap - v_half_heap)), 1e-14)

    def test_european_put_call_parity_and_bsm_convergence(self):
        cases = [
            (100.0, 100.0, 0.05, 0.0, 1.0, 0.20),
            (100.0, 105.0, 0.045, 0.02, 0.75, 0.22),
            (689.17, 695.0, 0.045, 0.013, 0.550685, 0.17097),
            (689.17, 650.0, 0.045, 0.050, 0.50, 0.24),
        ]
        for S0, K, r, q, T, sigma in cases:
            rhs = S0 * math.exp(-q * T) - K * math.exp(-r * T)
            for nsteps in (24, 50, 100):
                c_bbs = crr_bbs(1, S0, K, r, T, sigma, divrate=q, nsteps=nsteps, exercise="european")
                p_bbs = crr_bbs(-1, S0, K, r, T, sigma, divrate=q, nsteps=nsteps, exercise="european")
                self.assertLess(abs((c_bbs - p_bbs) - rhs), 1e-10)

                c_bbsr = crr_bbsr(1, S0, K, r, T, sigma, divrate=q, nsteps=nsteps, exercise="european")
                p_bbsr = crr_bbsr(-1, S0, K, r, T, sigma, divrate=q, nsteps=nsteps, exercise="european")
                self.assertLess(abs((c_bbsr - p_bbsr) - rhs), 1e-10)

        # Confirm smooth convergence toward analytical BSM as N grows
        S0, K, r, q, T, sigma = 100.0, 100.0, 0.05, 0.0, 1.0, 0.20
        exact = bs_one_step(1, S0, K, r, q, sigma, T)
        ns = [24, 48, 96, 192]
        bbs_errs = [
            abs(crr_bbs(1, S0, K, r, T, sigma, divrate=q, nsteps=n, exercise="european") - exact)
            for n in ns
        ]
        bbsr_errs = [
            abs(crr_bbsr(1, S0, K, r, T, sigma, divrate=q, nsteps=n, exercise="european") - exact)
            for n in ns
        ]
        for i in range(len(ns) - 1):
            self.assertLess(bbs_errs[i + 1], bbs_errs[i])
            self.assertLess(bbsr_errs[i + 1], bbsr_errs[i])
        self.assertLess(bbsr_errs[-1], 1e-4)

    def test_american_financial_invariants(self):
        # American >= European everywhere; strictly greater on puts (r > 0) and high-div calls (q > r)
        for fn in (crr_bbs, crr_bbsr):
            am_put = fn(-1, 100.0, 105.0, 0.05, 1.0, 0.20, divrate=0.0, nsteps=100, exercise="american")
            eu_put = fn(-1, 100.0, 105.0, 0.05, 1.0, 0.20, divrate=0.0, nsteps=100, exercise="european")
            self.assertGreater(am_put, eu_put)

            am_call_hd = fn(1, 100.0, 95.0, 0.045, 1.0, 0.20, divrate=0.07, nsteps=100, exercise="american")
            eu_call_hd = fn(1, 100.0, 95.0, 0.045, 1.0, 0.20, divrate=0.07, nsteps=100, exercise="european")
            self.assertGreater(am_call_hd, eu_call_hd)

        # American Call == European Call when q = 0 (within 1e-11 for BBS, 1e-10 for BBSR)
        for S0, K, r, T, sigma in (
            (100.0, 95.0, 0.05, 1.0, 0.25),
            (100.0, 100.0, 0.045, 0.5, 0.20),
            (100.0, 110.0, 0.03, 0.75, 0.30),
        ):
            am_bbs = crr_bbs(1, S0, K, r, T, sigma, divrate=0.0, nsteps=100, exercise="american")
            eu_bbs = crr_bbs(1, S0, K, r, T, sigma, divrate=0.0, nsteps=100, exercise="european")
            self.assertLess(abs(am_bbs - eu_bbs), 1e-11)

            am_bbsr = crr_bbsr(1, S0, K, r, T, sigma, divrate=0.0, nsteps=100, exercise="american")
            eu_bbsr = crr_bbsr(1, S0, K, r, T, sigma, divrate=0.0, nsteps=100, exercise="european")
            self.assertLess(abs(am_bbsr - eu_bbsr), 1e-10)

        # Price >= max(0.0, xi * (S0 - K)) everywhere for both BBS and BBSR (verifies BBSR clamp)
        bound_cases = [
            (-1, 50.0, 100.0, 0.08, 0.5, 0.15, 0.0),
            (-1, 689.17, 900.0, 0.045, 0.25, 0.12, 0.013),
            (1, 120.0, 80.0, 0.02, 0.5, 0.15, 0.09),
            (1, 50.0, 150.0, 0.045, 0.25, 0.15, 0.013),
            (-1, 150.0, 50.0, 0.045, 0.25, 0.15, 0.013),
        ]
        for cp, S0, K, r, T, sigma, q in bound_cases:
            xi = 1.0 if cp >= 0 else -1.0
            intr = max(0.0, xi * (S0 - K))
            for nsteps in (4, 24, 50):
                v_bbs = crr_bbs(cp, S0, K, r, T, sigma, divrate=q, nsteps=nsteps, exercise="american")
                v_bbsr = crr_bbsr(cp, S0, K, r, T, sigma, divrate=q, nsteps=nsteps, exercise="american")
                self.assertGreaterEqual(v_bbs, intr - 1e-12)
                self.assertGreaterEqual(v_bbsr, intr)

                v_bbs_eu = crr_bbs(cp, S0, K, r, T, sigma, divrate=q, nsteps=nsteps, exercise="european")
                v_bbsr_eu = crr_bbsr(cp, S0, K, r, T, sigma, divrate=q, nsteps=nsteps, exercise="european")
                self.assertGreaterEqual(v_bbs_eu, 0.0)
                self.assertGreaterEqual(v_bbsr_eu, 0.0)
                self.assertGreaterEqual(v_bbs, v_bbs_eu - 1e-12)

    def test_sawtooth_damping_vs_crr(self):
        # SPY ATM American Put
        S0, K, r, T, sigma, q = 689.17, 695.0, 0.045, 0.550685, 0.17097, 0.013
        ns = list(range(49, 61))
        crr_vals = [
            crr_pure_python(-1, S0, K, r, T, sigma, divrate=q, nsteps=n, exercise="american")
            for n in ns
        ]
        bbs_vals = [
            crr_bbs(-1, S0, K, r, T, sigma, divrate=q, nsteps=n, exercise="american")
            for n in ns
        ]
        max_crr_jump = max(abs(crr_vals[i] - crr_vals[i - 1]) for i in range(1, len(ns)))
        max_bbs_jump = max(abs(bbs_vals[i] - bbs_vals[i - 1]) for i in range(1, len(ns)))
        self.assertGreater(max_crr_jump, 0.0)
        self.assertGreater(
            max_crr_jump / max_bbs_jump,
            10.0,
            f"Expected >= 10x sawtooth reduction, got {max_crr_jump / max_bbs_jump:.2f}x "
            f"(CRR max jump={max_crr_jump:.6f}, BBS max jump={max_bbs_jump:.6f})",
        )

    def test_bbsr_empirical_convergence_order(self):
        # (a) Exact-ATM European Call vs analytical BSM over N in {24, 48, 96, 192}
        S0, K, r, q, T, sigma = 100.0, 100.0, 0.05, 0.0, 1.0, 0.20
        exact_eu = bs_one_step(1, S0, K, r, q, sigma, T)
        ns_eu = [24, 48, 96, 192]
        bbs_eu_errs = [
            abs(crr_bbs(1, S0, K, r, T, sigma, divrate=q, nsteps=n, exercise="european") - exact_eu)
            for n in ns_eu
        ]
        bbsr_eu_errs = [
            abs(crr_bbsr(1, S0, K, r, T, sigma, divrate=q, nsteps=n, exercise="european") - exact_eu)
            for n in ns_eu
        ]
        order_bbs_eu = _order_estimate(bbs_eu_errs, ns_eu)
        order_bbsr_eu = _order_estimate(bbsr_eu_errs, ns_eu)
        self.assertGreaterEqual(order_bbs_eu, 0.85)
        self.assertLessEqual(order_bbs_eu, 1.15)
        self.assertGreaterEqual(order_bbsr_eu, 1.80)

        # (b) SPY ATM American Put against frozen ref_price if present, else BBSR(2000) fallback
        put_S, put_K, put_r, put_T, put_sigma, put_q = (
            689.17,
            695.0,
            0.045,
            0.550685,
            0.17097,
            0.013,
        )
        chain_path = DATA_DIR / "benchmark_chain.parquet"
        ref_put = None
        if chain_path.exists():
            chain_df = pd.read_parquet(chain_path)
            if "ref_price" in chain_df.columns:
                match = chain_df[
                    (chain_df["option_type"] == "put")
                    & (np.isclose(chain_df["S"], 689.17))
                    & (np.isclose(chain_df["K"], 695.0))
                    & (np.isclose(chain_df["T"], 0.550685, atol=1e-4))
                ]
                if len(match) >= 1 and pd.notna(match.iloc[0]["ref_price"]):
                    row = match.iloc[0]
                    put_S = float(row["S"])
                    put_K = float(row["K"])
                    put_r = float(row["r"])
                    put_T = float(row["T"])
                    put_sigma = float(row["sigma"])
                    put_q = float(row["q"])
                    ref_put = float(row["ref_price"])
        if ref_put is None:
            ref_put = crr_bbsr(
                -1,
                put_S,
                put_K,
                put_r,
                put_T,
                put_sigma,
                divrate=put_q,
                nsteps=2000,
                exercise="american",
            )

        ns_am = [24, 48, 96, 192]
        bbs_am_errs = [
            abs(
                crr_bbs(
                    -1,
                    put_S,
                    put_K,
                    put_r,
                    put_T,
                    put_sigma,
                    divrate=put_q,
                    nsteps=n,
                    exercise="american",
                )
                - ref_put
            )
            for n in ns_am
        ]
        order_bbs_am = _order_estimate(bbs_am_errs, ns_am)
        self.assertGreaterEqual(order_bbs_am, 0.80)
        self.assertLessEqual(order_bbs_am, 1.15)

        err_bbsr_100 = abs(
            crr_bbsr(
                -1,
                put_S,
                put_K,
                put_r,
                put_T,
                put_sigma,
                divrate=put_q,
                nsteps=100,
                exercise="american",
            )
            - ref_put
        )
        err_bbs_200 = abs(
            crr_bbs(
                -1,
                put_S,
                put_K,
                put_r,
                put_T,
                put_sigma,
                divrate=put_q,
                nsteps=200,
                exercise="american",
            )
            - ref_put
        )
        self.assertLess(err_bbsr_100, err_bbs_200)

        # Stratified 100-contract SPY chain RMS check when frozen ref_price is present
        strat_path = DATA_DIR / "stratified_100_chain.parquet"
        if strat_path.exists():
            strat_df = pd.read_parquet(strat_path)
            if "ref_price" in strat_df.columns and strat_df["ref_price"].notna().all():
                cp, S, K, r_arr, T_arr, sigma_arr, q_arr = _extract_chain_arrays(strat_df)
                ref_arr = strat_df["ref_price"].to_numpy(dtype=np.float64)

                bbs_200 = price_batch_crr_bbs(
                    cp, S, K, r_arr, T_arr, sigma_arr, q_arr, nsteps=200, exercise="american"
                )
                rms_bbs_200 = float(np.sqrt(np.mean((bbs_200 - ref_arr) ** 2)))

                ns_strat = [24, 50, 100, 200, 400]
                rms_bbsr_list = []
                for n in ns_strat:
                    preds = price_batch_crr_bbsr(
                        cp, S, K, r_arr, T_arr, sigma_arr, q_arr, nsteps=n, exercise="american"
                    )
                    rms_bbsr_list.append(float(np.sqrt(np.mean((preds - ref_arr) ** 2))))

                rms_bbsr_100 = rms_bbsr_list[ns_strat.index(100)]
                self.assertLess(rms_bbsr_100, rms_bbs_200)
                order_strat = _order_estimate(rms_bbsr_list, ns_strat)
                self.assertGreaterEqual(order_strat, 1.25)

    def test_full_spy_chain_and_extreme_rows(self):
        for fname in ("benchmark_chain.parquet", "benchmark_chain_high_div.parquet"):
            df = pd.read_parquet(DATA_DIR / fname)
            self.assertEqual(len(df), 8169)
            cp, S, K, r, T, sigma, q = _extract_chain_arrays(df)
            xi = cp.astype(np.float64)
            intrinsic = np.maximum(0.0, xi * (S - K))

            for nsteps in (12, 50, 100):
                out = price_batch_crr_bbs(cp, S, K, r, T, sigma, q, nsteps=nsteps, exercise="american")
                self.assertEqual(out.shape, (len(df),))
                self.assertEqual(out.dtype, np.float64)
                self.assertTrue(np.all(np.isfinite(out)), f"Non-finite BBS price in {fname} at N={nsteps}")
                self.assertTrue(
                    np.all(out >= intrinsic - 1e-12),
                    f"BBS price below intrinsic in {fname} at N={nsteps}",
                )

            for nsteps in (24, 50, 100):
                out = price_batch_crr_bbsr(cp, S, K, r, T, sigma, q, nsteps=nsteps, exercise="american")
                self.assertEqual(out.shape, (len(df),))
                self.assertEqual(out.dtype, np.float64)
                self.assertTrue(np.all(np.isfinite(out)), f"Non-finite BBSR price in {fname} at N={nsteps}")
                self.assertTrue(
                    np.all(out >= intrinsic - 1e-12),
                    f"BBSR price below intrinsic in {fname} at N={nsteps}",
                )

        # Batch-vs-scalar parity on stratified_100_chain plus explicit extreme rows
        base_df = pd.read_parquet(DATA_DIR / "benchmark_chain.parquet")
        strat_df = pd.read_parquet(DATA_DIR / "stratified_100_chain.parquet")
        extreme_indices = sorted(
            {
                int(base_df["sigma"].idxmin()),
                int(base_df["sigma"].idxmax()),
                int(base_df[base_df["K"] == 50.0]["sigma"].idxmax()),
                4122,
            }
        )
        extreme_df = base_df.iloc[extreme_indices][
            ["S", "K", "T", "sigma", "r", "q", "option_type"]
        ]
        subset_df = pd.concat(
            [strat_df[["S", "K", "T", "sigma", "r", "q", "option_type"]], extreme_df],
            ignore_index=True,
        )
        cp, S, K, r, T, sigma, q = _extract_chain_arrays(subset_df)

        batch_bbs = price_batch_crr_bbs(cp, S, K, r, T, sigma, q, nsteps=50, exercise="american")
        batch_bbsr = price_batch_crr_bbsr(cp, S, K, r, T, sigma, q, nsteps=50, exercise="american")
        max_diff_bbs = 0.0
        max_diff_bbsr = 0.0
        for i in range(len(subset_df)):
            s_bbs = crr_bbs(
                int(cp[i]),
                float(S[i]),
                float(K[i]),
                float(r[i]),
                float(T[i]),
                float(sigma[i]),
                divrate=float(q[i]),
                nsteps=50,
                exercise="american",
            )
            s_bbsr = crr_bbsr(
                int(cp[i]),
                float(S[i]),
                float(K[i]),
                float(r[i]),
                float(T[i]),
                float(sigma[i]),
                divrate=float(q[i]),
                nsteps=50,
                exercise="american",
            )
            max_diff_bbs = max(max_diff_bbs, abs(float(batch_bbs[i]) - s_bbs))
            max_diff_bbsr = max(max_diff_bbsr, abs(float(batch_bbsr[i]) - s_bbsr))
        self.assertLess(max_diff_bbs, 1e-13)
        self.assertLess(max_diff_bbsr, 1e-13)

    def test_validation_overflow_and_batch_edge_cases(self):
        # 1. crr_bbs input validation
        for bad_n in (-5, 0, 1):
            with self.assertRaises(ValueError):
                crr_bbs(1, 100.0, 100.0, 0.05, 1.0, 0.2, nsteps=bad_n)
        for bad_ex in ("bermudan", "", "AMERICAN"):
            with self.assertRaises(ValueError):
                crr_bbs(1, 100.0, 100.0, 0.05, 1.0, 0.2, nsteps=10, exercise=bad_ex)
        for bad_args in (
            (1, 0.0, 100.0, 0.05, 1.0, 0.2),
            (1, -10.0, 100.0, 0.05, 1.0, 0.2),
            (1, 100.0, 0.0, 0.05, 1.0, 0.2),
            (1, 100.0, -5.0, 0.05, 1.0, 0.2),
            (1, 100.0, 100.0, 0.05, -0.5, 0.2),
            (1, 100.0, 100.0, 0.05, 1.0, 0.0),
            (1, 100.0, 100.0, 0.05, 1.0, -0.2),
            (1, math.nan, 100.0, 0.05, 1.0, 0.2),
            (1, 100.0, math.nan, 0.05, 1.0, 0.2),
            (1, 100.0, 100.0, math.nan, 1.0, 0.2),
            (1, 100.0, 100.0, 0.05, math.nan, 0.2),
            (1, 100.0, 100.0, 0.05, 1.0, math.nan),
        ):
            with self.assertRaises(ValueError):
                crr_bbs(*bad_args, nsteps=10)
        with self.assertRaises(ValueError):
            crr_bbs(1, 100.0, 100.0, 0.05, 1.0, 0.2, divrate=math.nan, nsteps=10)
        with self.assertRaises(ValueError):
            crr_bbs(1, 100.0, 100.0, 0.05, 1.0, 0.2, borrow_cost=math.inf, nsteps=10)

        for bad_cp in (True, False, 1.0, -1.0):
            with self.assertRaises(TypeError):
                crr_bbs(bad_cp, 100.0, 100.0, 0.05, 1.0, 0.2, nsteps=10)
        for bad_n in (True, False, 10.0, "10"):
            with self.assertRaises(TypeError):
                crr_bbs(1, 100.0, 100.0, 0.05, 1.0, 0.2, nsteps=bad_n)

        # 2. crr_bbsr nsteps parity, minimum, and type validation
        for bad_n in (-4, 0, 2, 3, 5, 51):
            with self.assertRaises(ValueError):
                crr_bbsr(1, 100.0, 100.0, 0.05, 1.0, 0.2, nsteps=bad_n)
        for bad_n in (True, False, 10.0):
            with self.assertRaises(TypeError):
                crr_bbsr(1, 100.0, 100.0, 0.05, 1.0, 0.2, nsteps=bad_n)
        for bad_cp in (True, False, 1.0):
            with self.assertRaises(TypeError):
                crr_bbsr(bad_cp, 100.0, 100.0, 0.05, 1.0, 0.2, nsteps=10)

        # 3. Risk-neutral probability p not in (0, 1) on real SPY row 4122
        base_df = pd.read_parquet(DATA_DIR / "benchmark_chain.parquet")
        r4122 = base_df.iloc[4122]
        cp_4122 = 1 if r4122["option_type"] == "call" else -1
        with self.assertRaises(ValueError):
            crr_bbs(
                cp_4122,
                float(r4122["S"]),
                float(r4122["K"]),
                float(r4122["r"]),
                float(r4122["T"]),
                float(r4122["sigma"]),
                divrate=float(r4122["q"]),
                nsteps=10,
            )
        # In BBSR at N=20, the half-step grid has N/2 = 10 -> p > 1
        with self.assertRaises(ValueError):
            crr_bbsr(
                cp_4122,
                float(r4122["S"]),
                float(r4122["K"]),
                float(r4122["r"]),
                float(r4122["T"]),
                float(r4122["sigma"]),
                divrate=float(r4122["q"]),
                nsteps=20,
            )
        # Same p violation in batch mode raises ValueError
        with self.assertRaises(ValueError):
            price_batch_crr_bbs(
                [cp_4122],
                [float(r4122["S"])],
                [float(r4122["K"])],
                [float(r4122["r"])],
                [float(r4122["T"])],
                [float(r4122["sigma"])],
                [float(r4122["q"])],
                nsteps=10,
            )
        with self.assertRaises(ValueError):
            price_batch_crr_bbsr(
                [cp_4122],
                [float(r4122["S"])],
                [float(r4122["K"])],
                [float(r4122["r"])],
                [float(r4122["T"])],
                [float(r4122["sigma"])],
                [float(r4122["q"])],
                nsteps=20,
            )

        # 4. Overflow guard (log(S0) + (N - 1) * vol_dt > 700): must raise ValueError, never +inf/NaN
        for cp in (1, -1):
            for ex in ("american", "european"):
                with self.assertRaises(ValueError):
                    crr_bbs(cp, 5000.0, 5000.0, 0.05, 10.0, 50.0, nsteps=500, exercise=ex)
                with self.assertRaises(ValueError):
                    crr_bbsr(cp, 5000.0, 5000.0, 0.05, 10.0, 50.0, nsteps=500, exercise=ex)
                with self.assertRaises(ValueError):
                    price_batch_crr_bbs(
                        [cp], [5000.0], [5000.0], [0.05], [10.0], [50.0], [0.0],
                        nsteps=500, exercise=ex,
                    )
                with self.assertRaises(ValueError):
                    price_batch_crr_bbsr(
                        [cp], [5000.0], [5000.0], [0.05], [10.0], [50.0], [0.0],
                        nsteps=500, exercise=ex,
                    )

        # 5. T == 0.0 returns exact intrinsic payoff for scalar and batch (BBS and BBSR)
        for ex in ("american", "european"):
            for fn in (crr_bbs, crr_bbsr):
                self.assertEqual(fn(1, 110.0, 100.0, 0.05, 0.0, 0.2, nsteps=20, exercise=ex), 10.0)
                self.assertEqual(fn(1, 90.0, 100.0, 0.05, 0.0, 0.2, nsteps=20, exercise=ex), 0.0)
                self.assertEqual(fn(-1, 90.0, 100.0, 0.05, 0.0, 0.2, nsteps=20, exercise=ex), 10.0)
                self.assertEqual(fn(-1, 110.0, 100.0, 0.05, 0.0, 0.2, nsteps=20, exercise=ex), 0.0)
                self.assertEqual(fn(1, 108.0, 100.0, 0.05, 0.0, 0.0, nsteps=20, exercise=ex), 8.0)

            for batch_fn in (price_batch_crr_bbs, price_batch_crr_bbsr):
                res = batch_fn(
                    [1, 1, -1, -1],
                    [110.0, 90.0, 90.0, 110.0],
                    [100.0, 100.0, 100.0, 100.0],
                    0.05,
                    0.0,
                    [0.2, 0.2, 0.0, 0.2],
                    0.013,
                    nsteps=20,
                    exercise=ex,
                )
                np.testing.assert_array_equal(res, np.array([10.0, 0.0, 10.0, 0.0]))

        # 6. Batch coercion, sign-normalization (no int8 wraparound), broadcasting, slices, empty
        # Scalar sign-normalization check for +/-200 and 0
        self.assertEqual(
            crr_bbs(200, 100.0, 100.0, 0.05, 1.0, 0.2, nsteps=24),
            crr_bbs(1, 100.0, 100.0, 0.05, 1.0, 0.2, nsteps=24),
        )
        self.assertEqual(
            crr_bbs(-200, 100.0, 100.0, 0.05, 1.0, 0.2, nsteps=24),
            crr_bbs(-1, 100.0, 100.0, 0.05, 1.0, 0.2, nsteps=24),
        )
        self.assertEqual(
            crr_bbsr(200, 100.0, 100.0, 0.05, 1.0, 0.2, nsteps=24),
            crr_bbsr(1, 100.0, 100.0, 0.05, 1.0, 0.2, nsteps=24),
        )
        self.assertEqual(
            crr_bbsr(-200, 100.0, 100.0, 0.05, 1.0, 0.2, nsteps=24),
            crr_bbsr(-1, 100.0, 100.0, 0.05, 1.0, 0.2, nsteps=24),
        )

        # Batch int64 callput with 200 / -200 / 0 vs int8 [1, -1, 1]
        cp_i64 = np.array([200, -200, 0], dtype=np.int64)
        cp_i8 = np.array([1, -1, 1], dtype=np.int8)
        S_3 = np.array([100.0, 100.0, 105.0], dtype=np.float64)
        K_3 = np.array([100.0, 105.0, 100.0], dtype=np.float64)
        r_3 = np.array([0.045, 0.045, 0.045], dtype=np.float64)
        T_3 = np.array([0.5, 0.5, 0.75], dtype=np.float64)
        sig_3 = np.array([0.20, 0.22, 0.18], dtype=np.float64)
        q_3 = np.array([0.013, 0.013, 0.050], dtype=np.float64)

        for batch_fn in (price_batch_crr_bbs, price_batch_crr_bbsr):
            out_i64 = batch_fn(cp_i64, S_3, K_3, r_3, T_3, sig_3, q_3, nsteps=24)
            out_i8 = batch_fn(cp_i8, S_3, K_3, r_3, T_3, sig_3, q_3, nsteps=24)
            np.testing.assert_allclose(out_i64, out_i8, rtol=0.0, atol=1e-14)

            # Length-1 scalar broadcasting (0D float scalars and 1-element arrays with length-10)
            cp_10 = np.array([1, -1] * 5, dtype=np.int8)
            S_10 = np.linspace(90.0, 110.0, 10)
            K_10 = np.full(10, 100.0)
            T_10 = np.linspace(0.25, 1.0, 10)
            sig_10 = np.linspace(0.15, 0.30, 10)
            out_bcast = batch_fn(cp_10, S_10, K_10, 0.045, T_10, sig_10, np.array([0.013]), nsteps=24)
            out_full = batch_fn(
                cp_10,
                S_10,
                K_10,
                np.full(10, 0.045),
                T_10,
                sig_10,
                np.full(10, 0.013),
                nsteps=24,
            )
            np.testing.assert_allclose(out_bcast, out_full, rtol=0.0, atol=1e-14)

            # Non-contiguous strided slices (arr[::2])
            out_slice = batch_fn(
                cp_10[::2],
                S_10[::2],
                K_10[::2],
                np.full(10, 0.045)[::2],
                T_10[::2],
                sig_10[::2],
                np.full(10, 0.013)[::2],
                nsteps=24,
            )
            np.testing.assert_allclose(out_slice, out_full[::2], rtol=0.0, atol=1e-14)

            # Empty arrays (len == 0) return empty float64 array
            empty_i8 = np.empty(0, dtype=np.int8)
            empty_f64 = np.empty(0, dtype=np.float64)
            out_empty = batch_fn(
                empty_i8, empty_f64, empty_f64, 0.045, empty_f64, empty_f64, 0.013, nsteps=24
            )
            self.assertEqual(out_empty.shape, (0,))
            self.assertEqual(out_empty.dtype, np.float64)

            # 2D inputs (ndim != 1) raise ValueError
            with self.assertRaises(ValueError):
                batch_fn(
                    np.ones((2, 2), dtype=np.int8),
                    S_3[:2],
                    K_3[:2],
                    0.045,
                    T_3[:2],
                    sig_3[:2],
                    0.013,
                    nsteps=24,
                )
            with self.assertRaises(ValueError):
                batch_fn(
                    cp_i8[:2],
                    np.full((2, 1), 100.0),
                    K_3[:2],
                    0.045,
                    T_3[:2],
                    sig_3[:2],
                    0.013,
                    nsteps=24,
                )

            # Mismatched lengths raise ValueError
            with self.assertRaises(ValueError):
                batch_fn(cp_i8, S_3[:2], K_3, r_3, T_3, sig_3, q_3, nsteps=24)

            # Empty + nonempty (len > 1) mismatch raises ValueError
            with self.assertRaises(ValueError):
                batch_fn(empty_i8, S_3, K_3, r_3, T_3, sig_3, q_3, nsteps=24)

            # bool / str / object array inputs rejected with TypeError
            with self.assertRaises(TypeError):
                batch_fn(
                    np.array([True, False]),
                    S_3[:2],
                    K_3[:2],
                    0.045,
                    T_3[:2],
                    sig_3[:2],
                    0.013,
                    nsteps=24,
                )
            with self.assertRaises(TypeError):
                batch_fn(
                    cp_i8[:2],
                    np.array(["100.0", "105.0"]),
                    K_3[:2],
                    0.045,
                    T_3[:2],
                    sig_3[:2],
                    0.013,
                    nsteps=24,
                )

    def test_no_c99_fmax_and_nan_propagation(self):
        # Audit Fix A.3: zero C99 fmax in v04_crr_bbs.pxd, v04_crr_bbs.pyx, v04b_crr_bbsr.pyx
        cython_files = [
            ROOT / "engines" / "v04_crr_bbs.pxd",
            ROOT / "engines" / "v04_crr_bbs.pyx",
            ROOT / "engines" / "v04b_crr_bbsr.pyx",
        ]
        fmax_re = re.compile(r"\bfmax\b")
        for path in cython_files:
            self.assertTrue(path.exists(), f"Missing expected Cython source file: {path}")
            for lineno, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
                code_part = line.split("#", 1)[0]
                self.assertIsNone(
                    fmax_re.search(code_part),
                    f"Forbidden C99 fmax found in {path.name}:{lineno}: {line.strip()}",
                )

        # Runtime NaN propagation across all branches of bs_one_step / _bs_from_d1_d2_nogil:
        # With r = -1000, q = -1000, dt = 1.0, both S_q and K_r overflow to +inf so S_q - K_r = NaN.
        # C99 fmax(0.0, NaN) would silently return 0.0; NaN-propagating ternaries must return NaN
        # (or raise ValueError if output finiteness is enforced), never a finite number.
        nan_propagation_cases = [
            ("sigma0_call", 1, 100.0, 100.0, -1000.0, -1000.0, 0.0, 1.0),
            ("sigma0_put", -1, 100.0, 100.0, -1000.0, -1000.0, 0.0, 1.0),
            ("active_call", 1, 100.0, 100.0, -1000.0, -1000.0, 0.2, 1.0),
            ("active_put", -1, 100.0, 100.0, -1000.0, -1000.0, 0.2, 1.0),
            ("left_tail_put", -1, 100.0, 1e10, -1000.0, -1000.0, 0.2, 1.0),
            ("right_tail_call", 1, 1e10, 100.0, -1000.0, -1000.0, 0.2, 1.0),
        ]
        for label, cp, S, K, r, q, sigma, dt in nan_propagation_cases:
            try:
                val = bs_one_step(cp, S, K, r, q, sigma, dt)
            except ValueError:
                continue
            self.assertTrue(
                math.isnan(val),
                f"{label}: expected NaN or ValueError (never silent 0.0 via fmax), got {val!r}",
            )

        # NaN in any numeric parameter (including T == 0.0 intrinsic path) must raise ValueError
        for fn in (crr_bbs, crr_bbsr):
            for ex in ("american", "european"):
                for cp in (1, -1):
                    for T_val in (0.5, 0.0):
                        for kwargs in (
                            {"S0": math.nan, "K": 100.0, "r": 0.05, "time": T_val, "vola": 0.2},
                            {"S0": 100.0, "K": math.nan, "r": 0.05, "time": T_val, "vola": 0.2},
                            {"S0": 100.0, "K": 100.0, "r": math.nan, "time": T_val, "vola": 0.2},
                            {"S0": 100.0, "K": 100.0, "r": 0.05, "time": T_val, "vola": math.nan},
                            {
                                "S0": 100.0,
                                "K": 100.0,
                                "r": 0.05,
                                "time": T_val,
                                "vola": 0.2,
                                "divrate": math.nan,
                            },
                            {
                                "S0": 100.0,
                                "K": 100.0,
                                "r": 0.05,
                                "time": T_val,
                                "vola": 0.2,
                                "borrow_cost": math.nan,
                            },
                        ):
                            with self.assertRaises(ValueError):
                                fn(cp, nsteps=12, exercise=ex, **kwargs)

                    # Extreme negative r, q overflows exp(-r*dt) -> BBS_ERR_OVERFLOW -> ValueError
                    with self.assertRaises(ValueError):
                        fn(
                            cp,
                            100.0,
                            100.0,
                            -1000.0,
                            1.0,
                            0.2,
                            divrate=-1000.0,
                            nsteps=12,
                            exercise=ex,
                        )

        # Batch NaN rejection in non-zero row index across all 6 float arrays (T > 0 and T == 0)
        for batch_fn in (price_batch_crr_bbs, price_batch_crr_bbsr):
            for T_base in (0.5, 0.0):
                base_cp = np.array([1, -1, 1], dtype=np.int8)
                base_arrays = [
                    np.array([100.0, 100.0, 105.0], dtype=np.float64),
                    np.array([100.0, 105.0, 100.0], dtype=np.float64),
                    np.array([0.05, 0.05, 0.05], dtype=np.float64),
                    np.array([T_base, T_base, T_base], dtype=np.float64),
                    np.array([0.20, 0.20, 0.20], dtype=np.float64),
                    np.array([0.01, 0.01, 0.01], dtype=np.float64),
                ]
                for field_idx in range(len(base_arrays)):
                    corrupted = [arr.copy() for arr in base_arrays]
                    corrupted[field_idx][1] = math.nan
                    with self.assertRaises(ValueError):
                        batch_fn(base_cp, *corrupted, nsteps=12, exercise="american")

    def test_centered_d1_and_three_range_layer_split(self):
        # Audit Fix C: verify parity across all 6 combinations of [0, k_lo), [k_lo, k_hi],
        # (k_hi, nsteps) and centered d1 = d1_center + (2*k - (nsteps - 1)) precision.
        regime_cases = [
            # 1. All-active band (k_lo == 0, k_hi == nsteps - 1)
            ("all_active", 100.0, 100.0, 0.05, 0.01, 1.0, 0.20, (2, 3, 4, 10, 11)),
            # 2. All-left-tail (d1(k) < -12 for all k)
            ("all_left_tail", 50.0, 500.0, 0.05, 0.01, 0.10, 0.10, (2, 12, 50)),
            # 3. All-right-tail (d2(k) > +12 for all k)
            ("all_right_tail", 500.0, 50.0, 0.05, 0.01, 0.10, 0.10, (2, 12, 50)),
            # 4. Left-tail + active band only (empty right tail)
            ("left_and_active", 85.0, 100.0, 0.05, 0.01, 0.10, 0.15, (30, 31)),
            # 5. Active band + right-tail only (empty left tail)
            ("active_and_right", 118.0, 100.0, 0.05, 0.01, 0.10, 0.15, (30, 31)),
            # 6. Full 3-range split (left, active, and right all non-empty)
            ("three_range_atm", 100.0, 100.0, 0.05, 0.0, 1.0, 0.20, (13, 14, 15, 25, 100, 101, 500)),
            ("three_range_spy", 689.17, 695.0, 0.045, 0.013, 0.550685, 0.17097, (25, 100, 101)),
        ]
        for label, S0, K, r, q, T, sigma, ns_tuple in regime_cases:
            for nsteps in ns_tuple:
                for cp in (1, -1):
                    for ex in ("american", "european"):
                        got = crr_bbs(
                            cp,
                            S0,
                            K,
                            r,
                            T,
                            sigma,
                            divrate=q,
                            nsteps=nsteps,
                            exercise=ex,
                        )
                        ref = _bbs_pure_python_reference(
                            cp,
                            S0,
                            K,
                            r,
                            T,
                            sigma,
                            divrate=q,
                            nsteps=nsteps,
                            exercise=ex,
                        )
                        self.assertTrue(math.isfinite(got))
                        diff = abs(got - ref)
                        self.assertLess(
                            diff,
                            1e-11,
                            f"{label} failed for cp={cp}, ex={ex}, nsteps={nsteps}: "
                            f"got={got:.16g}, ref={ref:.16g}, diff={diff:.3e}",
                        )

        # Large-N stack/heap boundary (1024 vs 1025/1026) and centered d1 precision at N=2000
        for nsteps in (1024, 1025):
            for cp in (1, -1):
                got = crr_bbs(cp, 100.0, 100.0, 0.05, 1.0, 0.20, nsteps=nsteps, exercise="american")
                ref = _bbs_pure_python_reference(
                    cp, 100.0, 100.0, 0.05, 1.0, 0.20, nsteps=nsteps, exercise="american"
                )
                self.assertLess(abs(got - ref), 1e-10)

        for nsteps in (1024, 1026):
            v_full = crr_bbs(-1, 100.0, 100.0, 0.05, 1.0, 0.20, nsteps=nsteps, exercise="american")
            v_half = crr_bbs(
                -1, 100.0, 100.0, 0.05, 1.0, 0.20, nsteps=nsteps // 2, exercise="american"
            )
            v_bbsr = crr_bbsr(-1, 100.0, 100.0, 0.05, 1.0, 0.20, nsteps=nsteps, exercise="american")
            self.assertLess(abs(v_bbsr - max(0.0, 2.0 * v_full - v_half)), 1e-14)

        # Centered d1 precision check at N=2000 on exact-ATM European Call
        got_2000 = crr_bbs(1, 100.0, 100.0, 0.05, 1.0, 0.20, nsteps=2000, exercise="european")
        ref_2000 = _bbs_pure_python_reference(
            1, 100.0, 100.0, 0.05, 1.0, 0.20, nsteps=2000, exercise="european"
        )
        self.assertLess(abs(got_2000 - ref_2000), 1e-10)

    def test_build_and_benchmark_hygiene(self):
        # Audit Fix B.4: unified build via scripts/build_cython.py, no fragmented build_v04_bbs.py
        self.assertFalse(
            (ROOT / "scripts" / "build_v04_bbs.py").exists(),
            "Fragmented scripts/build_v04_bbs.py must not exist; use scripts/build_cython.py",
        )
        build_script = ROOT / "scripts" / "build" / "build_cython.py"
        self.assertTrue(build_script.exists())
        build_src = build_script.read_text(encoding="utf-8")
        self.assertIn("step05", build_src)
        self.assertIn("v04_crr_bbs", build_src)
        self.assertIn("v04b_crr_bbsr", build_src)

        # Audit Fix C: benchmark_v04_crr_bbs.py syntax + optional --include-3600 (do NOT execute it)
        bench_script = ROOT / "scripts" / "benchmarks" / "benchmark_v04_crr_bbs.py"
        self.assertTrue(bench_script.exists(), "Missing scripts/benchmark_v04_crr_bbs.py")
        bench_src = bench_script.read_text(encoding="utf-8")
        ast.parse(bench_src, filename=str(bench_script))
        self.assertIn(
            "--include-3600",
            bench_src,
            "benchmark_v04_crr_bbs.py must cap v03 at N<=1601 by default with --include-3600 optional",
        )

        # Repo hygiene: no stray v04*.html in repo root and zero em dashes in Step 5 files
        self.assertEqual(
            list(ROOT.glob("v04*.html")),
            [],
            "Annotation .html files must stay strictly inside build/, not in repo root",
        )
        step5_files = [
            ROOT / "engines" / "v04_crr_bbs.pxd",
            ROOT / "engines" / "v04_crr_bbs.pyx",
            ROOT / "engines" / "v04b_crr_bbsr.pyx",
            bench_script,
            Path(__file__).resolve(),
        ]
        for path in step5_files:
            self.assertTrue(path.exists(), f"Missing Step 5 file: {path}")
            content = path.read_text(encoding="utf-8")
            self.assertNotIn(
                "\u2014",
                content,
                f"Forbidden em dash found in {path.name}",
            )


if __name__ == "__main__":
    unittest.main()
