"""Unit tests for v05_tian (Tian 1993 moment-matching binomial tree and Tian + BBS)."""

from decimal import Decimal, getcontext
import math
from pathlib import Path
import re
import sys
import unittest

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
PROC_DIR = ROOT.parent / "data" / "processed"
BASE_PARQUET = PROC_DIR / "benchmark_chain.parquet"
HIGH_DIV_PARQUET = PROC_DIR / "benchmark_chain_high_div.parquet"

sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'engines'))

from enhanced_binomial_tree import black_scholes_greeks  # noqa: E402
from v01_crr_pure_python import crr_pure_python  # noqa: E402
import v05_tian  # noqa: E402
from v05_tian import (  # noqa: E402
    price_batch_tian,
    price_batch_tian_bbs,
    tian_params,
    tian_price,
)


def _decimal_tian_params(
    r: float, q: float, sigma: float, dt: float
) -> tuple[Decimal, Decimal, Decimal]:
    """Compute reference Tian (u, d, p) in 60-digit Decimal arithmetic."""
    getcontext().prec = 60
    r_d = Decimal(str(r))
    q_d = Decimal(str(q))
    sig_d = Decimal(str(sigma))
    dt_d = Decimal(str(dt))

    M = ((r_d - q_d) * dt_d).exp()
    V = (sig_d * sig_d * dt_d).exp()
    rad = (V * V + Decimal(2) * V - Decimal(3)).sqrt()
    half = Decimal("0.5")
    u = half * M * V * (V + Decimal(1) + rad)
    d = half * M * V * (V + Decimal(1) - rad)
    p = (M - d) / (u - d)
    return u, d, p


def _df_to_arrays(df: pd.DataFrame):
    callput = np.where(df["option_type"].to_numpy() == "call", 1, -1).astype(np.int64)
    S = df["S"].to_numpy(dtype=np.float64)
    K = df["K"].to_numpy(dtype=np.float64)
    r = df["r"].to_numpy(dtype=np.float64)
    T = df["T"].to_numpy(dtype=np.float64)
    sigma = df["sigma"].to_numpy(dtype=np.float64)
    q = df["q"].to_numpy(dtype=np.float64)
    return callput, S, K, r, T, sigma, q


def _strip_comments_and_docstrings(source: str) -> str:
    """Remove triple-quoted strings and # line comments for static source audits."""
    no_triple = re.sub(r'"""[\s\S]*?"""|\'\'\'[\s\S]*?\'\'\'', "", source)
    return re.sub(r"#[^\n]*", "", no_triple)


def _bs_otm_parity_reference(
    callput: int,
    S: float,
    K: float,
    r: float,
    q: float,
    sigma: float,
    dt: float,
) -> float:
    """Exact 1-step Black-Scholes using OTM-leg erfc + put-call parity (branching on F_disc >= K_disc)."""
    xi = 1.0 if callput > 0 else -1.0
    disc_r = math.exp(-r * dt)
    disc_q = math.exp(-q * dt)
    F_disc = S * disc_q
    K_disc = K * disc_r
    if S <= 0.0:
        return 0.0 if xi > 0.0 else K_disc
    vol_dt = sigma * math.sqrt(dt)
    if vol_dt <= 1e-12:
        val = xi * (F_disc - K_disc)
        return 0.0 if val < 0.0 else val
    d1 = (math.log(S / K) + (r - q + 0.5 * sigma * sigma) * dt) / vol_dt
    d2 = d1 - vol_dt
    if d2 > 12.0:
        if xi > 0.0:
            v = F_disc - K_disc
            return 0.0 if v < 0.0 else v
        return 0.0
    if d1 < -12.0:
        if xi < 0.0:
            v = K_disc - F_disc
            return 0.0 if v < 0.0 else v
        return 0.0
    inv_sqrt2 = 0.70710678118654752440
    if F_disc >= K_disc:
        put_val = K_disc * 0.5 * math.erfc(d2 * inv_sqrt2) - F_disc * 0.5 * math.erfc(d1 * inv_sqrt2)
        if put_val < 0.0:
            put_val = 0.0
        if xi < 0.0:
            return put_val
        call_val = (F_disc - K_disc) + put_val
        return 0.0 if call_val < 0.0 else call_val
    call_val = F_disc * 0.5 * math.erfc(-d1 * inv_sqrt2) - K_disc * 0.5 * math.erfc(-d2 * inv_sqrt2)
    if call_val < 0.0:
        call_val = 0.0
    if xi > 0.0:
        return call_val
    put_val = (K_disc - F_disc) + call_val
    return 0.0 if put_val < 0.0 else put_val


def _tian_exact_log_reference(
    callput: int,
    S0: float,
    K: float,
    r: float,
    T: float,
    sigma: float,
    q: float,
    nsteps: int,
    exercise: str,
    use_bbs: bool,
) -> float:
    """Independent pure-Python Tian reference computing S_{n,k} = S0 * exp(k*log_u + (n-k)*log_d)."""
    dt = T / nsteps
    u, d, p = tian_params(r, q, sigma, dt)
    qp = 1.0 - p
    log_u = math.log(u)
    log_d = math.log(d)
    disc = math.exp(-r * dt)
    disc_p = disc * p
    disc_q = disc * qp
    xi = 1.0 if callput > 0 else -1.0
    is_am = exercise == "american"

    if use_bbs:
        n_init = nsteps - 1
        V = [0.0] * (n_init + 1)
        for k in range(n_init + 1):
            s_node = S0 * math.exp(k * log_u + (n_init - k) * log_d)
            v_bs = _bs_otm_parity_reference(callput, s_node, K, r, q, sigma, dt)
            if is_am:
                intr = xi * (s_node - K)
                if intr < 0.0:
                    intr = 0.0
                V[k] = intr if v_bs < intr else v_bs
            else:
                V[k] = v_bs
        start_step = nsteps - 2
    else:
        V = [0.0] * (nsteps + 1)
        for k in range(nsteps + 1):
            s_node = S0 * math.exp(k * log_u + (nsteps - k) * log_d)
            payoff = xi * (s_node - K)
            V[k] = 0.0 if payoff < 0.0 else payoff
        start_step = nsteps - 1

    for n in range(start_step, -1, -1):
        for k in range(n + 1):
            cont = disc_p * V[k + 1] + disc_q * V[k]
            if is_am:
                s_node = S0 * math.exp(k * log_u + (n - k) * log_d)
                intr = xi * (s_node - K)
                if intr < 0.0:
                    intr = 0.0
                V[k] = intr if cont < intr else cont
            else:
                V[k] = cont
    return V[0]


class TestV05Tian(unittest.TestCase):
    def test_module_is_compiled_extension(self):
        mod_path = getattr(v05_tian, "__file__", "")
        self.assertTrue(
            mod_path.endswith(".so"),
            f"Expected compiled .so extension for v05_tian, got {mod_path}",
        )

    def test_source_audit_and_build_hygiene(self):
        # Audit Fix B.4: unified build script exists, no per-step compile_step06.py.
        self.assertTrue((ROOT / "scripts" / "build" / "build_cython.py").is_file())
        self.assertFalse(
            (ROOT / "scripts" / "compile_step06.py").exists(),
            "Deprecated scripts/compile_step06.py must not exist (use scripts/build_cython.py --target step06)",
        )

        # Audit Fix A.3 (zero C99 fmax), A.4 (never branch on d1 >= 0), and zero em dashes.
        pyx_path = ROOT / "engines" / "v05_tian.pyx"
        pxd_path = ROOT / "engines" / "v05_tian.pxd"
        self.assertTrue(pyx_path.is_file(), "Missing v05_tian.pyx")
        self.assertTrue(pxd_path.is_file(), "Missing v05_tian.pxd")

        for src_path in (pyx_path, pxd_path):
            raw = src_path.read_text(encoding="utf-8")
            self.assertNotIn("\u2014", raw, f"Em dash found in {src_path.name}")
            stripped = _strip_comments_and_docstrings(raw)
            self.assertIsNone(
                re.search(r"\bfmax\b", stripped),
                f"C99 fmax is forbidden (Audit Fix A.3); found in {src_path.name}",
            )
            self.assertIsNone(
                re.search(r"\bif\s+d1\s*>=?\s*0", stripped),
                f"Forbidden d1 >= 0 branch in {src_path.name} (Audit Fix A.4: branch on F_disc >= K_disc)",
            )

        # Audit Fix B.3 / Section 5.2: v05_tian.pxd exports C nogil API for Steps 7 and 8.
        pxd_code = _strip_comments_and_docstrings(pxd_path.read_text(encoding="utf-8"))
        for const_name in ("STATUS_OK", "STATUS_INVALID_INPUT", "STATUS_DEGENERATE_TREE"):
            self.assertIsNotNone(
                re.search(rf"\b{const_name}\b", pxd_code),
                f"Missing {const_name} declaration in v05_tian.pxd",
            )
        for fn_name in ("tian_params_c", "bs_price_c", "tian_price_single_c"):
            self.assertIsNotNone(
                re.search(rf"\b{fn_name}\s*\([^)]*\)[^\n]*\bnogil\b", pxd_code, re.DOTALL),
                f"Missing nogil C export {fn_name} in v05_tian.pxd",
            )

    def test_three_moment_algebraic_identities(self):
        # BIN-01 and BIN-08: normal, high-vol, tiny-vol, and high-carry regimes (where CRR fails).
        cases = [
            ("normal", 0.05, 0.013, 0.20, 1.0 / 100.0),
            ("high_vol", 0.045, 0.05, 3.29285, 0.021918 / 10.0),
            ("tiny_vol_spy", 0.045, 0.013, 0.01488, 0.021918 / 1000.0),
            ("high_carry_crr_fail", 0.05, 0.20, 0.01, 1.0 / 50.0),
            ("negative_rate", -0.02, 0.0, 0.25, 0.5 / 50.0),
        ]
        for label, r, q, sigma, dt in cases:
            with self.subTest(regime=label):
                u, d, p = tian_params(r, q, sigma, dt)
                qp = 1.0 - p
                M = math.exp((r - q) * dt)
                V = math.exp(sigma * sigma * dt)

                self.assertTrue(math.isfinite(u) and math.isfinite(d) and math.isfinite(p))
                self.assertGreater(d, 0.0)
                self.assertGreater(u, d)
                self.assertGreater(p, 0.0)
                self.assertLess(p, 0.5)

                m1 = p * u + qp * d
                m2 = p * u * u + qp * d * d
                m3 = p * (u ** 3) + qp * (d ** 3)

                self.assertLess(abs(m1 - M) / abs(M), 1e-12)
                self.assertLess(abs(m2 - (M * M * V)) / abs(M * M * V), 1e-12)
                self.assertLess(abs(m3 - (M ** 3 * V ** 3)) / abs(M ** 3 * V ** 3), 1e-12)
                self.assertLess(abs(u * d - M * M * V * V) / abs(M * M * V * V), 1e-12)

        # Verify p depends only on w = expm1(sigma^2 * dt) and is independent of carry (r - q).
        _, _, p_pos_carry = tian_params(0.08, 0.01, 0.22, 0.01)
        _, _, p_neg_carry = tian_params(0.01, 0.25, 0.22, 0.01)
        self.assertLess(abs(p_pos_carry - p_neg_carry), 1e-15)

    def test_cancellation_free_decimal_precision(self):
        # Verify against 60-digit Decimal oracle in tiny-w and large-w regimes.
        cases = [
            ("spy_min_sigma_w_4.85e-9", 0.045, 0.013, 0.01488, 0.021918 / 1000.0),
            ("ultra_tiny_w_1e-14", 0.05, 0.01, 1e-7, 1.0),
            ("large_w_high_vol", 0.045, 0.05, 3.29285, 2.5 / 10.0),
        ]
        for label, r, q, sigma, dt in cases:
            with self.subTest(regime=label):
                u, d, p = tian_params(r, q, sigma, dt)
                u_ref, d_ref, p_ref = _decimal_tian_params(r, q, sigma, dt)

                rel_u = abs(Decimal(u) - u_ref) / abs(u_ref)
                rel_d = abs(Decimal(d) - d_ref) / abs(d_ref)
                rel_p = abs(Decimal(p) - p_ref) / abs(p_ref)

                self.assertLess(float(rel_u), 1e-13)
                self.assertLess(float(rel_d), 1e-13)
                self.assertLess(float(rel_p), 1e-13)

    def test_synthetic_overflow_and_param_guards(self):
        # sigma=20, T=1, N=1 => sigma^2 * dt = 400 > 236 (float64 overflow guard).
        with self.assertRaises(ValueError):
            tian_params(0.05, 0.0, 20.0, 1.0)
        with self.assertRaises(ValueError):
            tian_price(1, 100.0, 100.0, 0.05, 1.0, 20.0, q=0.0, nsteps=1, exercise="american")
        with self.assertRaises(ValueError):
            price_batch_tian(
                np.array([1], dtype=np.int64),
                np.array([100.0]),
                np.array([100.0]),
                np.array([0.05]),
                np.array([1.0]),
                np.array([20.0]),
                np.array([0.0]),
                nsteps=1,
            )

        # Invalid scalar inputs to tian_params.
        for bad_args in [
            (0.05, 0.0, 0.0, 0.01),
            (0.05, 0.0, -0.2, 0.01),
            (0.05, 0.0, 0.2, 0.0),
            (0.05, 0.0, 0.2, -0.01),
            (float("nan"), 0.0, 0.2, 0.01),
            (0.05, float("inf"), 0.2, 0.01),
            (0.05, 0.0, float("nan"), 0.01),
            (0.05, 0.0, 0.2, float("inf")),
        ]:
            with self.assertRaises(ValueError):
                tian_params(*bad_args)

    def test_european_put_call_parity(self):
        contracts = [
            (100.0, 100.0, 0.05, 0.013, 0.20, 1.0, 50),
            (100.0, 110.0, 0.045, 0.05, 0.25, 0.75, 100),
            (689.17, 650.0, 0.045, 0.013, 0.18, 0.25, 51),
            (100.0, 90.0, -0.01, 0.02, 0.30, 1.5, 80),
        ]
        for S0, K, r, q, sigma, T, nsteps in contracts:
            rhs = S0 * math.exp(-q * T) - K * math.exp(-r * T)
            for use_bbs in (False, True):
                with self.subTest(S0=S0, K=K, nsteps=nsteps, use_bbs=use_bbs):
                    c = tian_price(
                        1, S0, K, r, T, sigma, q=q, nsteps=nsteps, exercise="european", use_bbs=use_bbs
                    )
                    p = tian_price(
                        -1, S0, K, r, T, sigma, q=q, nsteps=nsteps, exercise="european", use_bbs=use_bbs
                    )
                    self.assertLess(abs((c - p) - rhs), 1e-10)

    def test_european_convergence_and_bbs_edge_regimes(self):
        # Convergence to analytic Black-Scholes across ATM, deep ITM, and deep OTM calls and puts.
        cases = [
            (1, 100.0, 100.0, 0.05, 0.013, 0.20, 1.0),
            (-1, 100.0, 100.0, 0.05, 0.013, 0.20, 1.0),
            (1, 100.0, 50.0, 0.05, 0.013, 0.20, 1.0),   # deep ITM call
            (-1, 100.0, 50.0, 0.05, 0.013, 0.20, 1.0),  # deep OTM put (right-tail erfc)
            (1, 100.0, 180.0, 0.05, 0.013, 0.20, 1.0),  # deep OTM call (left-tail erfc)
            (-1, 100.0, 180.0, 0.05, 0.013, 0.20, 1.0), # deep ITM put
        ]
        for cp, S0, K, r, q, sigma, T in cases:
            bs = black_scholes_greeks(cp, S0, K, r, T, sigma, divrate=q)[0]
            p_plain = tian_price(
                cp, S0, K, r, T, sigma, q=q, nsteps=200, exercise="european", use_bbs=False
            )
            p_bbs = tian_price(
                cp, S0, K, r, T, sigma, q=q, nsteps=200, exercise="european", use_bbs=True
            )
            self.assertLess(abs(p_plain - bs), 2e-2)
            self.assertLess(abs(p_bbs - bs), 1e-2)

        # Tian + BBS strictly beats plain Tian at N=50 and N=100 on ATM European options.
        for cp in (1, -1):
            bs = black_scholes_greeks(cp, 100.0, 100.0, 0.05, 1.0, 0.20, divrate=0.013)[0]
            for nsteps in (50, 100):
                err_plain = abs(
                    tian_price(cp, 100.0, 100.0, 0.05, 1.0, 0.20, q=0.013, nsteps=nsteps, exercise="european", use_bbs=False)
                    - bs
                )
                err_bbs = abs(
                    tian_price(cp, 100.0, 100.0, 0.05, 1.0, 0.20, q=0.013, nsteps=nsteps, exercise="european", use_bbs=True)
                    - bs
                )
                self.assertLess(err_bbs, err_plain)

        # Exercise tiny-vol guard in bs_price_c (vol_dt <= 1e-12) without NaN/inf.
        S0, K, r, q, T, sigma = 100.0, 95.0, 0.05, 0.01, 0.01, 1e-11
        disc_intr_call = max(S0 * math.exp(-q * T) - K * math.exp(-r * T), 0.0)
        val_call = tian_price(1, S0, K, r, T, sigma, q=q, nsteps=10, exercise="european", use_bbs=True)
        val_put = tian_price(-1, S0, K, r, T, sigma, q=q, nsteps=10, exercise="european", use_bbs=True)
        self.assertTrue(math.isfinite(val_call) and math.isfinite(val_put))
        self.assertAlmostEqual(val_call, disc_intr_call, places=8)
        self.assertAlmostEqual(val_put, 0.0, places=8)

    def test_american_option_economics(self):
        rng = np.random.default_rng(12345)
        for _ in range(25):
            S0 = 100.0
            K = float(rng.uniform(70.0, 130.0))
            r = float(rng.uniform(-0.02, 0.08))
            q = float(rng.uniform(0.0, 0.08))
            sigma = float(rng.uniform(0.08, 0.60))
            T = float(rng.uniform(0.1, 2.0))
            for cp in (1, -1):
                intrinsic = max(cp * (S0 - K), 0.0)
                for use_bbs in (False, True):
                    am = tian_price(cp, S0, K, r, T, sigma, q=q, nsteps=50, exercise="american", use_bbs=use_bbs)
                    eu = tian_price(cp, S0, K, r, T, sigma, q=q, nsteps=50, exercise="european", use_bbs=use_bbs)
                    self.assertGreaterEqual(am, eu - 1e-12)
                    self.assertGreaterEqual(am, intrinsic - 1e-12)

        # BIN-05: American call equals European call when q = 0, r >= 0.
        for use_bbs in (False, True):
            am_call = tian_price(1, 100.0, 95.0, 0.05, 1.0, 0.25, q=0.0, nsteps=100, exercise="american", use_bbs=use_bbs)
            eu_call = tian_price(1, 100.0, 95.0, 0.05, 1.0, 0.25, q=0.0, nsteps=100, exercise="european", use_bbs=use_bbs)
            self.assertAlmostEqual(am_call, eu_call, places=10)

        # BIN-06: American call strictly exceeds European when q > r or r < 0.
        for use_bbs in (False, True):
            am_hi_q = tian_price(1, 100.0, 95.0, 0.045, 1.0, 0.20, q=0.05, nsteps=100, exercise="american", use_bbs=use_bbs)
            eu_hi_q = tian_price(1, 100.0, 95.0, 0.045, 1.0, 0.20, q=0.05, nsteps=100, exercise="european", use_bbs=use_bbs)
            self.assertGreater(am_hi_q, eu_hi_q)

            am_neg_r = tian_price(1, 100.0, 95.0, -0.02, 1.0, 0.20, q=0.0, nsteps=100, exercise="american", use_bbs=use_bbs)
            eu_neg_r = tian_price(1, 100.0, 95.0, -0.02, 1.0, 0.20, q=0.0, nsteps=100, exercise="european", use_bbs=use_bbs)
            self.assertGreater(am_neg_r, eu_neg_r)

    def test_quantlib_and_crr_cross_check(self):
        # QuantLib americanoption.cpp benchmark: S=K=100, r=0.05, q=0, sigma=0.25, T=1 => ~7.9737.
        for use_bbs in (False, True):
            val = tian_price(-1, 100.0, 100.0, 0.05, 1.0, 0.25, q=0.0, nsteps=500, exercise="american", use_bbs=use_bbs)
            self.assertLess(abs(val - 7.9737), 5e-3)

        # Cross-check against v01_crr_pure_python at N=500.
        cases = [
            (1, 100.0, 95.0, 0.045, 0.5, 0.25, 0.05),
            (-1, 100.0, 105.0, 0.045, 0.5, 0.25, 0.013),
            (-1, 689.17, 690.0, 0.045, 0.25, 0.18, 0.013),
            (1, 689.17, 680.0, 0.045, 0.5, 0.20, 0.05),
        ]
        for cp, S0, K, r, T, sigma, q in cases:
            crr_val = crr_pure_python(cp, S0, K, r, T, sigma, divrate=q, nsteps=500, exercise="american")
            for use_bbs in (False, True):
                tian_val = tian_price(cp, S0, K, r, T, sigma, q=q, nsteps=500, exercise="american", use_bbs=use_bbs)
                self.assertLess(abs(tian_val - crr_val), 1e-4 * S0)

    def test_bbs_otm_parity_branch_cancellation_regime(self):
        # Audit Fix A.4: branch on F_disc >= K_disc (never d1 >= 0.0), preventing cancellation
        # when F_disc < K_disc and 0 <= d1 < 0.5 * sigma * sqrt(dt) at BBS layer N - 1.
        # Case 1 (moderate): S0=100, K=250, r=0.05, q=0, sigma=2.0, T=2.0, N=2 -> k=0 has d1=0.583.
        # Case 2 (extreme cancellation stress): sigma=7.0, T=2.0, N=2, K=3.401e12 -> k=0 has
        # F_disc=105.1 << K_disc=3.235e12 and d1=0.050 (buggy d1 >= 0 loses ~8e-7 relative error).
        cases = [
            ("moderate", 100.0, 250.0, 0.05, 0.0, 2.0, 2.0, 2, True),
            ("extreme_a4_stress", 100.0, 3.401e12, 0.05, 0.0, 7.0, 2.0, 2, False),
        ]
        for label, S0, K, r, q, sigma, T, nsteps, check_parity in cases:
            with self.subTest(case=label):
                c_got = tian_price(
                    1, S0, K, r, T, sigma, q=q, nsteps=nsteps, exercise="european", use_bbs=True
                )
                c_ref = _tian_exact_log_reference(
                    1, S0, K, r, T, sigma, q, nsteps, exercise="european", use_bbs=True
                )
                self.assertTrue(math.isfinite(c_got) and c_got > 0.0)
                self.assertLess(abs(c_got - c_ref) / max(abs(c_ref), 1.0), 1e-11)

                p_got = tian_price(
                    -1, S0, K, r, T, sigma, q=q, nsteps=nsteps, exercise="european", use_bbs=True
                )
                p_ref = _tian_exact_log_reference(
                    -1, S0, K, r, T, sigma, q, nsteps, exercise="european", use_bbs=True
                )
                self.assertTrue(math.isfinite(p_got) and p_got > 0.0)
                self.assertLess(abs(p_got - p_ref) / max(abs(p_ref), 1.0), 1e-11)

                if check_parity:
                    rhs = S0 * math.exp(-q * T) - K * math.exp(-r * T)
                    self.assertLess(abs((c_got - p_got) - rhs), 1e-10)

    def test_chunk_boundary_accuracy_and_hoisted_bbs(self):
        # Audit Fix C: verify chunked re-anchored multiplication (re-anchor every 64 nodes),
        # unit-stride s_base * ratio_pow[k], and hoisted BBS layer N - 1 invariants match
        # exact per-node log-space reference across chunk boundaries 63/64/65 and 127/128/129.
        S0, K, r, q, sigma, T = 689.17, 680.0, 0.045, 0.05, 0.22, 0.75
        rhs = S0 * math.exp(-q * T) - K * math.exp(-r * T)

        for nsteps in (63, 64, 65, 127, 128, 129, 255, 256, 257):
            for use_bbs in (False, True):
                with self.subTest(parity_nsteps=nsteps, use_bbs=use_bbs):
                    c = tian_price(
                        1, S0, K, r, T, sigma, q=q, nsteps=nsteps, exercise="european", use_bbs=use_bbs
                    )
                    p = tian_price(
                        -1, S0, K, r, T, sigma, q=q, nsteps=nsteps, exercise="european", use_bbs=use_bbs
                    )
                    self.assertLess(abs((c - p) - rhs), 1e-10)

        for nsteps in (64, 65, 128, 129):
            for use_bbs in (False, True):
                for exercise in ("american", "european"):
                    for cp in (1, -1):
                        with self.subTest(nsteps=nsteps, use_bbs=use_bbs, exercise=exercise, cp=cp):
                            got = tian_price(
                                cp, S0, K, r, T, sigma, q=q, nsteps=nsteps, exercise=exercise, use_bbs=use_bbs
                            )
                            ref = _tian_exact_log_reference(
                                cp, S0, K, r, T, sigma, q, nsteps, exercise=exercise, use_bbs=use_bbs
                            )
                            self.assertLess(abs(got - ref), 1e-11)

    def test_high_exponent_fallback_no_nan(self):
        # Case 1: nsteps * max(|log_u|, |log_d|) + |log(S0)| > 650 (both guards trigger).
        # Case 2 (Audit Fix C): nsteps * max(|log_u|, |log_d|) + |log(S0)| < 650 (~579),
        # while nsteps * |log_u - log_d| >= 650 (~827), specifically testing the ratio_pow guard.
        cases = [
            ("both_exceed_650", 100.0, 100.0, 0.05, 10.0, 5.0, 0.0, 1000),
            ("ratio_pow_only_exceeds_650", 100.0, 100.0, 0.05, 10.0, 4.0, 0.0, 1000),
        ]
        for label, S0, K, r, T, sigma, q, nsteps in cases:
            for cp in (1, -1):
                for use_bbs in (False, True):
                    with self.subTest(case=label, cp=cp, use_bbs=use_bbs):
                        val = tian_price(
                            cp, S0, K, r, T, sigma, q=q, nsteps=nsteps, exercise="american", use_bbs=use_bbs
                        )
                        self.assertTrue(math.isfinite(val))
                        self.assertGreaterEqual(val, 0.0)
                        upper = S0 if cp == 1 else K
                        self.assertLessEqual(val, upper + 1e-9)

    def test_scalar_vs_batch_parity_and_dtypes(self):
        cp_list = [1, -1, 1, -1, 1, -1]
        S = np.array([100.0, 100.0, 689.17, 689.17, 50.0, 200.0], dtype=np.float64)
        K = np.array([95.0, 105.0, 690.0, 690.0, 60.0, 180.0], dtype=np.float64)
        r = np.array([0.045, 0.045, 0.045, 0.045, 0.03, 0.05], dtype=np.float64)
        T = np.array([0.5, 0.5, 0.25, 0.25, 1.0, 0.75], dtype=np.float64)
        sigma = np.array([0.20, 0.22, 0.18, 0.18, 0.35, 0.15], dtype=np.float64)
        q = np.array([0.05, 0.013, 0.05, 0.013, 0.0, 0.04], dtype=np.float64)

        for use_bbs in (False, True):
            for exercise in ("american", "european"):
                expected = np.array(
                    [
                        tian_price(
                            cp_list[i],
                            float(S[i]),
                            float(K[i]),
                            float(r[i]),
                            float(T[i]),
                            float(sigma[i]),
                            q=float(q[i]),
                            nsteps=50,
                            exercise=exercise,
                            use_bbs=use_bbs,
                        )
                        for i in range(len(cp_list))
                    ],
                    dtype=np.float64,
                )
                for cp_arr in (
                    np.array(cp_list, dtype=np.int8),
                    np.array(cp_list, dtype=np.int64),
                    cp_list,
                ):
                    got = price_batch_tian(
                        cp_arr, S, K, r, T, sigma, q, nsteps=50, exercise=exercise, use_bbs=use_bbs
                    )
                    self.assertIsInstance(got, np.ndarray)
                    self.assertEqual(got.dtype, np.float64)
                    np.testing.assert_array_equal(got, expected)

                if use_bbs:
                    got_bbs = price_batch_tian_bbs(
                        np.array(cp_list, dtype=np.int64), S, K, r, T, sigma, q, nsteps=50, exercise=exercise
                    )
                    np.testing.assert_array_equal(got_bbs, expected)

        # Non-contiguous slices must also match bit-for-bit.
        cp_i8 = np.array(cp_list, dtype=np.int8)
        got_slice = price_batch_tian(
            cp_i8[::2], S[::2], K[::2], r[::2], T[::2], sigma[::2], q[::2], nsteps=50, use_bbs=True
        )
        full_bbs = price_batch_tian_bbs(cp_i8, S, K, r, T, sigma, q, nsteps=50)
        np.testing.assert_array_equal(got_slice, full_bbs[::2])

    def test_empty_batch_and_validation_errors(self):
        # Empty batches return empty float64 arrays without crashing.
        for cp_dtype in (np.int8, np.int64):
            empty_cp = np.empty(0, dtype=cp_dtype)
            empty_f = np.empty(0, dtype=np.float64)
            out1 = price_batch_tian(empty_cp, empty_f, empty_f, empty_f, empty_f, empty_f, empty_f, nsteps=50)
            out2 = price_batch_tian_bbs(empty_cp, empty_f, empty_f, empty_f, empty_f, empty_f, empty_f, nsteps=50)
            self.assertEqual(out1.shape, (0,))
            self.assertEqual(out1.dtype, np.float64)
            self.assertEqual(out2.shape, (0,))
            self.assertEqual(out2.dtype, np.float64)

        base_cp = np.array([1, -1], dtype=np.int64)
        base_f = np.array([100.0, 100.0], dtype=np.float64)
        base_r = np.array([0.05, 0.05], dtype=np.float64)
        base_t = np.array([1.0, 1.0], dtype=np.float64)
        base_sig = np.array([0.2, 0.2], dtype=np.float64)
        base_q = np.array([0.01, 0.01], dtype=np.float64)

        # 2D input and mismatched lengths.
        with self.assertRaises(ValueError):
            price_batch_tian(
                base_cp.reshape(1, 2), base_f, base_f, base_r, base_t, base_sig, base_q, nsteps=50
            )
        with self.assertRaises(ValueError):
            price_batch_tian(
                base_cp, base_f[:1], base_f, base_r, base_t, base_sig, base_q, nsteps=50
            )

        # Invalid callput (must be strictly in {-1, +1}).
        for bad_cp in (0, 2, -2):
            with self.assertRaises(ValueError):
                tian_price(bad_cp, 100.0, 100.0, 0.05, 1.0, 0.2, q=0.0, nsteps=50)
            with self.assertRaises(ValueError):
                price_batch_tian(
                    np.array([1, bad_cp], dtype=np.int64),
                    base_f, base_f, base_r, base_t, base_sig, base_q, nsteps=50,
                )

        # NaN and non-positive S, K, T, sigma.
        bad_scalar_cases = [
            (1, 0.0, 100.0, 0.05, 1.0, 0.2, 0.0),
            (1, -10.0, 100.0, 0.05, 1.0, 0.2, 0.0),
            (1, 100.0, 0.0, 0.05, 1.0, 0.2, 0.0),
            (1, 100.0, 100.0, 0.05, 0.0, 0.2, 0.0),
            (1, 100.0, 100.0, 0.05, 1.0, 0.0, 0.0),
            (1, 100.0, 100.0, 0.05, 1.0, -0.1, 0.0),
            (1, float("nan"), 100.0, 0.05, 1.0, 0.2, 0.0),
            (1, 100.0, 100.0, float("nan"), 1.0, 0.2, 0.0),
            (1, 100.0, 100.0, 0.05, 1.0, 0.2, float("inf")),
        ]
        for cp, S0, K, r, T, sig, q in bad_scalar_cases:
            with self.assertRaises(ValueError):
                tian_price(cp, S0, K, r, T, sig, q=q, nsteps=50)

        with self.assertRaises(ValueError):
            price_batch_tian(
                base_cp, base_f, base_f, base_r, base_t, np.array([0.2, float("nan")]), base_q, nsteps=50
            )
        with self.assertRaises(ValueError):
            price_batch_tian(
                base_cp, np.array([100.0, -1.0]), base_f, base_r, base_t, base_sig, base_q, nsteps=50
            )

        # Invalid nsteps and exercise.
        for bad_n in (0, -5):
            with self.assertRaises(ValueError):
                tian_price(1, 100.0, 100.0, 0.05, 1.0, 0.2, nsteps=bad_n)
            with self.assertRaises(ValueError):
                price_batch_tian(base_cp, base_f, base_f, base_r, base_t, base_sig, base_q, nsteps=bad_n)

        # use_bbs=True requires nsteps >= 2.
        with self.assertRaises(ValueError):
            tian_price(1, 100.0, 100.0, 0.05, 1.0, 0.2, nsteps=1, use_bbs=True)
        with self.assertRaises(ValueError):
            price_batch_tian(base_cp, base_f, base_f, base_r, base_t, base_sig, base_q, nsteps=1, use_bbs=True)
        with self.assertRaises(ValueError):
            price_batch_tian_bbs(base_cp, base_f, base_f, base_r, base_t, base_sig, base_q, nsteps=1)

        with self.assertRaises(ValueError):
            tian_price(1, 100.0, 100.0, 0.05, 1.0, 0.2, exercise="bermudan")
        with self.assertRaises(ValueError):
            price_batch_tian(base_cp, base_f, base_f, base_r, base_t, base_sig, base_q, exercise="bermudan")

    def test_full_spy_chain_smoke(self):
        for label, path in [("base", BASE_PARQUET), ("high_div", HIGH_DIV_PARQUET)]:
            df = pd.read_parquet(path)
            callput, S, K, r, T, sigma, q = _df_to_arrays(df)
            intrinsic = np.maximum(callput * (S - K), 0.0)
            upper = np.where(callput == 1, S, K)

            for nsteps in (50, 100):
                for mode, fn in [("plain", price_batch_tian), ("bbs", price_batch_tian_bbs)]:
                    with self.subTest(dataset=label, nsteps=nsteps, mode=mode):
                        prices = fn(callput, S, K, r, T, sigma, q, nsteps=nsteps, exercise="american")
                        self.assertEqual(prices.shape, (len(df),))
                        self.assertEqual(prices.dtype, np.float64)
                        self.assertTrue(np.all(np.isfinite(prices)))
                        self.assertTrue(np.all(prices >= intrinsic - 1e-10))
                        self.assertTrue(np.all(prices <= upper + 1e-10))


if __name__ == "__main__":
    unittest.main()
