"""Unit tests for v06_leisen_reimer_bbs (Leisen-Reimer 1996 Peizer-Pratt Method 2)."""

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
from v05_tian import tian_price  # noqa: E402
import v06_leisen_reimer_bbs  # noqa: E402
from v06_leisen_reimer_bbs import (  # noqa: E402
    lr_bbs_price,
    lr_params,
    lr_price,
    lr_richardson_price,
    peizer_pratt_method2,
    price_batch_lr,
    price_batch_lr_bbs,
    price_batch_lr_richardson,
)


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


def _lr_exact_log_reference(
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
    """Independent pure-Python LR reference computing S_{n,k} = S0 * exp(k*log_u + (n-k)*log_d)."""
    dt = T / nsteps
    u, d, p, qp = lr_params(S0, K, r, q, sigma, T, nsteps)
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


class TestV06LeisenReimerBbs(unittest.TestCase):
    def test_module_is_compiled_extension(self):
        mod_path = getattr(v06_leisen_reimer_bbs, "__file__", "")
        self.assertTrue(
            mod_path.endswith(".so"),
            f"Expected compiled .so extension for v06_leisen_reimer_bbs, got {mod_path}",
        )

    def test_source_audit_and_build_hygiene(self):
        # Audit Fix B.4: unified build script exists, no per-step compile_step06.py.
        self.assertTrue((ROOT / "scripts" / "build" / "build_cython.py").is_file())
        self.assertFalse(
            (ROOT / "scripts" / "compile_step06.py").exists(),
            "Deprecated scripts/compile_step06.py must not exist (use scripts/build_cython.py --target step06)",
        )

        # Audit Fix A.3 (zero C99 fmax), A.4 (never branch on d1 >= 0), and zero em dashes.
        pyx_path = ROOT / "engines" / "v06_leisen_reimer_bbs.pyx"
        pxd_path = ROOT / "engines" / "v06_leisen_reimer_bbs.pxd"
        self.assertTrue(pyx_path.is_file(), "Missing v06_leisen_reimer_bbs.pyx")
        self.assertTrue(pxd_path.is_file(), "Missing v06_leisen_reimer_bbs.pxd")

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

        # Audit Fix B.3 / Section 5.3: v06_leisen_reimer_bbs.pxd exports C nogil API for Steps 7 and 8.
        pxd_code = _strip_comments_and_docstrings(pxd_path.read_text(encoding="utf-8"))
        for const_name in ("STATUS_OK", "STATUS_INVALID_INPUT", "STATUS_DEGENERATE_TREE"):
            self.assertIsNotNone(
                re.search(rf"\b{const_name}\b", pxd_code),
                f"Missing {const_name} declaration in v06_leisen_reimer_bbs.pxd",
            )
        for fn_name in ("pp_method2_tail_c", "lr_params_c", "lr_price_single_c"):
            self.assertIsNotNone(
                re.search(rf"\b{fn_name}\s*\([^)]*\)[^\n]*\bnogil\b", pxd_code, re.DOTALL),
                f"Missing nogil C export {fn_name} in v06_leisen_reimer_bbs.pxd",
            )

    def test_peizer_pratt_structural_and_symmetry(self):
        # LR-01: exact midpoint h(0, N) = 0.5 and symmetry h(-z, N) = 1 - h(z, N).
        for N in (1, 3, 11, 51, 101):
            self.assertEqual(peizer_pratt_method2(0.0, N), 0.5)
            prev = 0.0
            for z in (-6.0, -3.5, -1.0, -0.25, 0.0, 0.25, 1.0, 3.5, 6.0):
                h_pos = peizer_pratt_method2(z, N)
                h_neg = peizer_pratt_method2(-z, N)
                self.assertGreaterEqual(h_pos, 0.0)
                self.assertLessEqual(h_pos, 1.0)
                self.assertGreaterEqual(h_pos, prev)
                prev = h_pos
                self.assertLess(abs(h_neg - (1.0 - h_pos)), 1e-14)

        # At fixed z = 1.0, h(z, N) approaches 0.5 (not Phi(z)) as N grows.
        self.assertLess(abs(peizer_pratt_method2(1.0, 10001) - 0.5), 0.02)

        # Invalid nsteps and non-finite z.
        for bad_n in (0, -1, 2, 50, 100):
            with self.assertRaises(ValueError):
                peizer_pratt_method2(0.5, bad_n)
        with self.assertRaises(ValueError):
            peizer_pratt_method2(float("nan"), 51)

    def test_peizer_pratt_tiny_z_expm1_accuracy(self):
        # Confirm -expm1(-alpha) avoids catastrophic cancellation down to |z| = 1e-12.
        # Because peizer_pratt_method2 returns h = 0.5 + offset in IEEE-754 float64,
        # 1 ULP at 0.5 is 2^-53 = 1.11e-16, which bounds the achievable accuracy of
        # (h - 0.5) at tiny |z|. Verify h matches the exact float64 nearest to
        # 0.5 + expected_offset within 2 ULP AND strictly beats naive 1 - exp(-alpha)
        # (which suffers rel_err = 1.47e-3 at z=1e-6 and 1.0 at z=1e-8, 1e-12).
        N = 101
        denom = N + (1.0 / 3.0) + 0.1 / (N + 1.0)
        ulp_half = math.ulp(0.5)
        for z in (1e-6, 1e-8, 1e-12, -1e-6, -1e-8, -1e-12):
            c = z / denom
            alpha = c * c * (N + (1.0 / 6.0))
            sgn = 1.0 if z >= 0.0 else -1.0
            expected_offset = sgn * 0.5 * math.sqrt(alpha) * (1.0 - 0.25 * alpha)
            expected_h = 0.5 + expected_offset
            h_got = peizer_pratt_method2(z, N)
            self.assertLessEqual(
                abs(h_got - expected_h),
                2.0 * ulp_half,
                f"Exceeded 2 ULP of exact h(z, N) at z={z}: diff={abs(h_got - expected_h)}",
            )
            actual_offset = h_got - 0.5
            rel_err = abs(actual_offset - expected_offset) / (0.5 * math.sqrt(alpha))
            self.assertLess(rel_err, 1e-4, f"Cancellation detected at z={z}: rel_err={rel_err}")

    def test_odd_n_enforcement_and_force_odd(self):
        cp = np.array([1, -1], dtype=np.int64)
        S = np.array([100.0, 100.0], dtype=np.float64)
        K = np.array([100.0, 105.0], dtype=np.float64)
        r = np.array([0.05, 0.05], dtype=np.float64)
        T = np.array([1.0, 0.5], dtype=np.float64)
        sig = np.array([0.20, 0.25], dtype=np.float64)
        q = np.array([0.013, 0.05], dtype=np.float64)

        for even_n in (2, 50, 100):
            with self.assertRaises(ValueError):
                lr_params(100.0, 100.0, 0.05, 0.013, 0.2, 1.0, even_n)
            with self.assertRaises(ValueError):
                lr_price(1, 100.0, 100.0, 0.05, 1.0, 0.2, q=0.013, nsteps=even_n, force_odd=False)
            with self.assertRaises(ValueError):
                lr_bbs_price(1, 100.0, 100.0, 0.05, 1.0, 0.2, q=0.013, nsteps=even_n, force_odd=False)
            with self.assertRaises(ValueError):
                lr_richardson_price(1, 100.0, 100.0, 0.05, 1.0, 0.2, q=0.013, nsteps=even_n, force_odd=False)
            with self.assertRaises(ValueError):
                price_batch_lr(cp, S, K, r, T, sig, q, nsteps=even_n, force_odd=False)
            with self.assertRaises(ValueError):
                price_batch_lr_bbs(cp, S, K, r, T, sig, q, nsteps=even_n, force_odd=False)
            with self.assertRaises(ValueError):
                price_batch_lr_richardson(cp, S, K, r, T, sig, q, nsteps=even_n, force_odd=False)

            # With force_odd=True, even_n must match even_n + 1 bit-for-bit.
            self.assertEqual(
                lr_price(-1, 100.0, 100.0, 0.05, 1.0, 0.2, q=0.013, nsteps=even_n, force_odd=True),
                lr_price(-1, 100.0, 100.0, 0.05, 1.0, 0.2, q=0.013, nsteps=even_n + 1),
            )
            self.assertEqual(
                lr_bbs_price(-1, 100.0, 100.0, 0.05, 1.0, 0.2, q=0.013, nsteps=even_n, force_odd=True),
                lr_bbs_price(-1, 100.0, 100.0, 0.05, 1.0, 0.2, q=0.013, nsteps=even_n + 1),
            )
            self.assertEqual(
                lr_richardson_price(-1, 100.0, 100.0, 0.05, 1.0, 0.2, q=0.013, nsteps=even_n, force_odd=True),
                lr_richardson_price(-1, 100.0, 100.0, 0.05, 1.0, 0.2, q=0.013, nsteps=even_n + 1),
            )
            np.testing.assert_array_equal(
                price_batch_lr(cp, S, K, r, T, sig, q, nsteps=even_n, force_odd=True),
                price_batch_lr(cp, S, K, r, T, sig, q, nsteps=even_n + 1),
            )
            np.testing.assert_array_equal(
                price_batch_lr_bbs(cp, S, K, r, T, sig, q, nsteps=even_n, force_odd=True),
                price_batch_lr_bbs(cp, S, K, r, T, sig, q, nsteps=even_n + 1),
            )
            np.testing.assert_array_equal(
                price_batch_lr_richardson(cp, S, K, r, T, sig, q, nsteps=even_n, force_odd=True),
                price_batch_lr_richardson(cp, S, K, r, T, sig, q, nsteps=even_n + 1),
            )

        # Plain LR allows nsteps=1, whereas LR + BBS and LR + Richardson require odd nsteps >= 3.
        v1 = lr_price(1, 100.0, 100.0, 0.05, 1.0, 0.2, q=0.013, nsteps=1)
        self.assertTrue(math.isfinite(v1) and v1 > 0.0)
        with self.assertRaises(ValueError):
            lr_price(1, 100.0, 100.0, 0.05, 1.0, 0.2, nsteps=1, use_bbs=True)
        with self.assertRaises(ValueError):
            lr_bbs_price(1, 100.0, 100.0, 0.05, 1.0, 0.2, nsteps=1)
        with self.assertRaises(ValueError):
            lr_richardson_price(1, 100.0, 100.0, 0.05, 1.0, 0.2, nsteps=1)
        with self.assertRaises(ValueError):
            price_batch_lr_bbs(cp, S, K, r, T, sig, q, nsteps=1)
        with self.assertRaises(ValueError):
            price_batch_lr_richardson(cp, S, K, r, T, sig, q, nsteps=1)

        # nsteps < 1 always raises ValueError, even with force_odd=True.
        for bad_n in (0, -3):
            with self.assertRaises(ValueError):
                lr_price(1, 100.0, 100.0, 0.05, 1.0, 0.2, nsteps=bad_n, force_odd=True)
            with self.assertRaises(ValueError):
                price_batch_lr(cp, S, K, r, T, sig, q, nsteps=bad_n, force_odd=True)

    def test_martingale_and_normal_params(self):
        # LR-02: exact martingale p*u + q_p*d = M and valid tree factors.
        contracts = [
            (100.0, 100.0, 0.05, 0.0, 0.20, 1.0),
            (100.0, 115.0, 0.045, 0.013, 0.25, 0.5),
            (100.0, 85.0, 0.045, 0.05, 0.30, 1.5),
            (689.17, 690.0, 0.045, 0.013, 0.18, 0.25),
        ]
        for S0, K, r, q, sigma, T in contracts:
            for N in (1, 3, 21, 51, 101):
                u, d, p, qp = lr_params(S0, K, r, q, sigma, T, N)
                M = math.exp((r - q) * (T / N))
                self.assertTrue(all(math.isfinite(x) for x in (u, d, p, qp)))
                self.assertGreater(d, 0.0)
                self.assertGreater(u, d)
                self.assertGreaterEqual(p, 0.0)
                self.assertLessEqual(p, 1.0)
                self.assertGreaterEqual(qp, 0.0)
                self.assertLessEqual(qp, 1.0)
                self.assertLess(abs((p + qp) - 1.0), 1e-14)
                self.assertLess(abs((p * u + qp * d) - M), 1e-13)

    def test_real_spy_edge_rows_stability(self):
        df_base = pd.read_parquet(BASE_PARQUET)
        df_high = pd.read_parquet(HIGH_DIV_PARQUET)

        # 1. Moderate-alpha cancellation regression: high_div idx=940 at N=51 (alpha ~ 32.86).
        row940 = df_high.iloc[940]
        cp940 = 1 if row940["option_type"] == "call" else -1
        u, d, p, qp = lr_params(
            float(row940["S"]),
            float(row940["K"]),
            float(row940["r"]),
            float(row940["q"]),
            float(row940["sigma"]),
            float(row940["T"]),
            51,
        )
        self.assertTrue(all(math.isfinite(x) for x in (u, d, p, qp)))
        self.assertGreater(d, 0.0)
        self.assertGreater(u, d)
        self.assertAlmostEqual(u, 0.9999946280, places=5)
        self.assertAlmostEqual(d, 0.9944456586, places=5)
        self.assertGreater(qp, 0.0)
        self.assertLess(qp, 1e-13)
        price940 = lr_price(
            cp940,
            float(row940["S"]),
            float(row940["K"]),
            float(row940["r"]),
            float(row940["T"]),
            float(row940["sigma"]),
            q=float(row940["q"]),
            nsteps=51,
            exercise="american",
        )
        self.assertTrue(math.isfinite(price940))

        # 2. Mixed-tier boundary regression: high_div idx=933 at N=3 (alpha1=700.001, alpha2=699.904).
        row933 = df_high.iloc[933]
        cp933 = 1 if row933["option_type"] == "call" else -1
        u, d, p, qp = lr_params(
            float(row933["S"]),
            float(row933["K"]),
            float(row933["r"]),
            float(row933["q"]),
            float(row933["sigma"]),
            float(row933["T"]),
            3,
        )
        self.assertTrue(all(math.isfinite(x) for x in (u, d, p, qp)))
        self.assertGreater(d, 0.0)
        self.assertGreater(u, d)
        self.assertAlmostEqual(u, 0.9999086800, places=5)
        self.assertAlmostEqual(d, 0.9068751298, places=5)
        price933 = lr_price(
            cp933,
            float(row933["S"]),
            float(row933["K"]),
            float(row933["r"]),
            float(row933["T"]),
            float(row933["sigma"]),
            q=float(row933["q"]),
            nsteps=3,
            exercise="american",
        )
        self.assertTrue(math.isfinite(price933))

        # 3. Extreme SPY rows across both datasets and odd N ladder.
        extreme_indices = [0, 51, 933, 940, 3974, 4077, 5429]
        for ds_name, df in [("base", df_base), ("high_div", df_high)]:
            for idx in extreme_indices:
                row = df.iloc[idx]
                cp = 1 if row["option_type"] == "call" else -1
                S0, K, r, T, sig, q = (
                    float(row["S"]),
                    float(row["K"]),
                    float(row["r"]),
                    float(row["T"]),
                    float(row["sigma"]),
                    float(row["q"]),
                )
                for N in (3, 11, 21, 51, 101):
                    with self.subTest(dataset=ds_name, idx=idx, N=N):
                        u, d, p, qp = lr_params(S0, K, r, q, sig, T, N)
                        self.assertTrue(all(math.isfinite(x) for x in (u, d, p, qp)))
                        self.assertGreater(d, 0.0)
                        self.assertGreater(u, d)
                        self.assertGreaterEqual(p, 0.0)
                        self.assertLessEqual(p, 1.0)
                        self.assertGreaterEqual(qp, 0.0)
                        self.assertLessEqual(qp, 1.0)

                        v_lr = lr_price(cp, S0, K, r, T, sig, q=q, nsteps=N, exercise="american")
                        v_bbs = lr_bbs_price(cp, S0, K, r, T, sig, q=q, nsteps=N, exercise="american")
                        v_rich = lr_richardson_price(cp, S0, K, r, T, sig, q=q, nsteps=N, exercise="american")
                        self.assertTrue(math.isfinite(v_lr))
                        self.assertTrue(math.isfinite(v_bbs))
                        self.assertTrue(math.isfinite(v_rich))

                # Cross-check extreme deep-ITM rows idx=5429 and idx=51 against Tian(500).
                if idx in (5429, 51):
                    tian_ref = tian_price(cp, S0, K, r, T, sig, q=q, nsteps=500, exercise="american")
                    for N in (21, 51, 101):
                        v_lr = lr_price(cp, S0, K, r, T, sig, q=q, nsteps=N, exercise="american")
                        self.assertLess(abs(v_lr - tian_ref), 1e-8)

    def test_synthetic_tier3_overflow_raises_value_error(self):
        # Synthetic Tier 3 overflow: d2 < 0 < d1 with log(p'/p) = +1756 => u = +inf, d = 0.0.
        with self.assertRaises(ValueError):
            lr_params(100.0, 100.0, 0.05, 0.0, 50.0, 10.0, 3)
        with self.assertRaises(ValueError):
            lr_price(1, 100.0, 100.0, 0.05, 10.0, 50.0, q=0.0, nsteps=3)
        with self.assertRaises(ValueError):
            lr_bbs_price(1, 100.0, 100.0, 0.05, 10.0, 50.0, q=0.0, nsteps=3)
        with self.assertRaises(ValueError):
            lr_richardson_price(1, 100.0, 100.0, 0.05, 10.0, 50.0, q=0.0, nsteps=3)

        cp = np.array([1], dtype=np.int64)
        S = np.array([100.0])
        K = np.array([100.0])
        r = np.array([0.05])
        T = np.array([10.0])
        sig = np.array([50.0])
        q = np.array([0.0])
        with self.assertRaises(ValueError):
            price_batch_lr(cp, S, K, r, T, sig, q, nsteps=3)
        with self.assertRaises(ValueError):
            price_batch_lr_bbs(cp, S, K, r, T, sig, q, nsteps=3)
        with self.assertRaises(ValueError):
            price_batch_lr_richardson(cp, S, K, r, T, sig, q, nsteps=3)

    def test_european_monotone_second_order_convergence(self):
        # LR-03: strictly decreasing O(1/N^2) European convergence on ATM call and put.
        Ns = [15, 31, 63, 127, 255, 511]
        for cp in (1, -1):
            bs = black_scholes_greeks(cp, 100.0, 100.0, 0.05, 1.0, 0.20, divrate=0.0)[0]
            errs = [
                abs(lr_price(cp, 100.0, 100.0, 0.05, 1.0, 0.20, q=0.0, nsteps=N, exercise="european") - bs)
                for N in Ns
            ]
            for i in range(len(errs) - 1):
                self.assertLess(errs[i + 1], errs[i])
            slope = float(np.polyfit(np.log(Ns), np.log(errs), 1)[0])
            self.assertGreaterEqual(slope, -2.05)
            self.assertLessEqual(slope, -1.90)

        # Discrete European put-call parity.
        c = lr_price(1, 100.0, 105.0, 0.045, 0.75, 0.22, q=0.02, nsteps=101, exercise="european")
        p = lr_price(-1, 100.0, 105.0, 0.045, 0.75, 0.22, q=0.02, nsteps=101, exercise="european")
        rhs = 100.0 * math.exp(-0.02 * 0.75) - 105.0 * math.exp(-0.045 * 0.75)
        self.assertLess(abs((c - p) - rhs), 1e-10)

        # Slightly OTM call (K=105): |LR(51) - BS| < 0.05 * |CRR(50) - BS|.
        bs_otm = black_scholes_greeks(1, 100.0, 105.0, 0.05, 1.0, 0.20, divrate=0.0)[0]
        err_lr = abs(lr_price(1, 100.0, 105.0, 0.05, 1.0, 0.20, q=0.0, nsteps=51, exercise="european") - bs_otm)
        err_crr = abs(crr_pure_python(1, 100.0, 105.0, 0.05, 1.0, 0.20, divrate=0.0, nsteps=50, exercise="european") - bs_otm)
        self.assertLess(err_lr, 0.05 * err_crr)

    def test_european_richardson_third_order_and_golden_errors(self):
        # CONV-03: exact golden errors for N = 3 (mod 4) sequence and O(1/N^3) slope.
        Ns_mod3 = [31, 63, 127, 255, 511]
        golden_errs = [2.24e-5, 2.85e-6, 3.60e-7, 4.51e-8, 5.65e-9]
        for cp in (1, -1):
            bs = black_scholes_greeks(cp, 100.0, 100.0, 0.05, 1.0, 0.20, divrate=0.0)[0]
            errs = [
                abs(lr_richardson_price(cp, 100.0, 100.0, 0.05, 1.0, 0.20, q=0.0, nsteps=N, exercise="european") - bs)
                for N in Ns_mod3
            ]
            for got, target in zip(errs, golden_errs):
                self.assertLess(abs(got - target) / target, 2e-2)
            slope = float(np.polyfit(np.log(Ns_mod3), np.log(errs), 1)[0])
            self.assertGreaterEqual(slope, -3.15)
            self.assertLessEqual(slope, -2.85)

        # Generalized Richardson weights for N = 1 (mod 4) sequence (N_half = (N - 3) // 2).
        Ns_mod1 = [21, 41, 81, 161, 321]
        bs_call = black_scholes_greeks(1, 100.0, 100.0, 0.05, 1.0, 0.20, divrate=0.0)[0]
        errs_mod1 = [
            abs(lr_richardson_price(1, 100.0, 100.0, 0.05, 1.0, 0.20, q=0.0, nsteps=N, exercise="european") - bs_call)
            for N in Ns_mod1
        ]
        for i in range(len(errs_mod1) - 1):
            self.assertLess(errs_mod1[i + 1], errs_mod1[i])
        slope_mod1 = float(np.polyfit(np.log(Ns_mod1), np.log(errs_mod1), 1)[0])
        self.assertGreaterEqual(slope_mod1, -3.15)
        self.assertLessEqual(slope_mod1, -2.85)

    def test_lr_bbs_ablation_bias_regression(self):
        # Confirm naive LR + BBS has strictly larger error than plain LR on European ATM options,
        # guarding against accidentally switching the default to use_bbs=True.
        for cp in (1, -1):
            bs = black_scholes_greeks(cp, 100.0, 100.0, 0.05, 1.0, 0.20, divrate=0.013)[0]
            v_plain = lr_price(cp, 100.0, 100.0, 0.05, 1.0, 0.20, q=0.013, nsteps=101, exercise="european")
            v_bbs = lr_bbs_price(cp, 100.0, 100.0, 0.05, 1.0, 0.20, q=0.013, nsteps=101, exercise="european")
            v_bbs_flag = lr_price(
                cp, 100.0, 100.0, 0.05, 1.0, 0.20, q=0.013, nsteps=101, exercise="european", use_bbs=True
            )
            self.assertEqual(v_bbs, v_bbs_flag)
            self.assertGreater(abs(v_bbs - bs), 10.0 * abs(v_plain - bs))

    def test_richardson_canonical_n_half_exact_formula(self):
        # Audit Fix B.3: canonical N_half = ((N - 2) // 2) | 1 with exact generalized weights:
        # American: (N * V_N - N_half * V_half) / (N - N_half) clamped to >= intrinsic
        # European: (N*N * V_N - N_half*N_half * V_half) / (N*N - N_half*N_half) clamped to >= 0
        expected_pairs = [
            (3, 1),
            (5, 1),
            (11, 5),
            (21, 9),
            (51, 25),
            (101, 49),
            (127, 63),
            (201, 99),
        ]
        S0, K, r, T, sig, q = 100.0, 102.0, 0.045, 0.75, 0.24, 0.05
        for N, expected_half in expected_pairs:
            n_half = ((N - 2) // 2) | 1
            self.assertEqual(n_half, expected_half)
            for exercise in ("american", "european"):
                for cp in (1, -1):
                    with self.subTest(N=N, n_half=n_half, exercise=exercise, cp=cp):
                        v_n = lr_price(cp, S0, K, r, T, sig, q=q, nsteps=N, exercise=exercise)
                        v_h = lr_price(cp, S0, K, r, T, sig, q=q, nsteps=n_half, exercise=exercise)
                        if exercise == "american":
                            raw = (N * v_n - n_half * v_h) / (N - n_half)
                            lb = max(cp * (S0 - K), 0.0)
                        else:
                            raw = (N * N * v_n - n_half * n_half * v_h) / (N * N - n_half * n_half)
                            lb = 0.0
                        expected = lb if raw < lb else raw
                        got = lr_richardson_price(cp, S0, K, r, T, sig, q=q, nsteps=N, exercise=exercise)
                        self.assertLessEqual(abs(got - expected), 1e-12 * max(1.0, abs(expected)))

        # Explicitly reject stale pre-audit N_half = (N // 2) | 1 (which maps 101 -> 51 instead of 49).
        v_101 = lr_price(-1, 100.0, 100.0, 0.05, 1.0, 0.25, q=0.0, nsteps=101, exercise="american")
        v_51 = lr_price(-1, 100.0, 100.0, 0.05, 1.0, 0.25, q=0.0, nsteps=51, exercise="american")
        stale_pred = (101 * v_101 - 51 * v_51) / (101 - 51)
        got_101 = lr_richardson_price(-1, 100.0, 100.0, 0.05, 1.0, 0.25, q=0.0, nsteps=101, exercise="american")
        self.assertGreater(abs(got_101 - stale_pred), 1e-7)

    def test_lr_bbs_otm_parity_branch_cancellation_regime(self):
        # Audit Fix A.4: branch on F_disc >= K_disc (never d1 >= 0.0), preventing cancellation
        # when F_disc < K_disc and 0 <= d1 < 0.5 * sigma * sqrt(dt) at BBS layer N - 1.
        # Case 1 (moderate): S0=100, K=250, r=0.05, q=0, sigma=2.0, T=3.0, N=3 -> k=1 has d1=0.832.
        # Case 2 (extreme cancellation stress): S0=100, K=1e26, r=0.05, q=0, sigma=7.0, T=3.0, N=3
        # -> k=1 has F_disc=3.05e15 << K_disc=9.51e25 and d1=0.048 (buggy d1 >= 0 loses ~5.2e-8 rel err).
        cases = [
            ("moderate", 100.0, 250.0, 0.05, 0.0, 2.0, 3.0, 3, True),
            ("extreme_a4_stress", 100.0, 1e26, 0.05, 0.0, 7.0, 3.0, 3, False),
        ]
        for label, S0, K, r, q, sigma, T, nsteps, check_parity in cases:
            with self.subTest(case=label):
                c_got = lr_bbs_price(1, S0, K, r, T, sigma, q=q, nsteps=nsteps, exercise="european")
                c_ref = _lr_exact_log_reference(
                    1, S0, K, r, T, sigma, q, nsteps, exercise="european", use_bbs=True
                )
                self.assertTrue(math.isfinite(c_got) and c_got > 0.0)
                self.assertLess(abs(c_got - c_ref) / max(abs(c_ref), 1.0), 1e-11)

                p_got = lr_bbs_price(-1, S0, K, r, T, sigma, q=q, nsteps=nsteps, exercise="european")
                p_ref = _lr_exact_log_reference(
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
        # exact per-node log-space reference across odd chunk boundaries 63/65 and 127/129.
        S0, K, r, q, sigma, T = 689.17, 680.0, 0.045, 0.05, 0.22, 0.75
        rhs = S0 * math.exp(-q * T) - K * math.exp(-r * T)

        for nsteps in (63, 65, 127, 129, 255, 257):
            for mode, fn in (("plain", lr_price), ("bbs", lr_bbs_price)):
                with self.subTest(parity_nsteps=nsteps, mode=mode):
                    c = fn(1, S0, K, r, T, sigma, q=q, nsteps=nsteps, exercise="european")
                    p = fn(-1, S0, K, r, T, sigma, q=q, nsteps=nsteps, exercise="european")
                    self.assertLess(abs((c - p) - rhs), 1e-10)

        for nsteps in (65, 129):
            for use_bbs, fn in ((False, lr_price), (True, lr_bbs_price)):
                for exercise in ("american", "european"):
                    for cp in (1, -1):
                        with self.subTest(nsteps=nsteps, use_bbs=use_bbs, exercise=exercise, cp=cp):
                            got = fn(cp, S0, K, r, T, sigma, q=q, nsteps=nsteps, exercise=exercise)
                            ref = _lr_exact_log_reference(
                                cp, S0, K, r, T, sigma, q, nsteps, exercise=exercise, use_bbs=use_bbs
                            )
                            self.assertLess(abs(got - ref), 1e-11)

    def test_high_exponent_ratio_pow_fallback_no_nan(self):
        # Audit Fix C: verify both exponent overflow guards on d_pow and ratio_pow.
        # Case 1: nsteps * max(|log_u|, |log_d|) + |log(S0)| ~ 406 < 650, while
        #         nsteps * |log_u - log_d| ~ 803 >= 650 (ratio_pow-only guard).
        # Case 2: both guards exceed 650 (~712 and ~1415).
        cases = [
            ("ratio_pow_only_exceeds_650", 100.0, 100.0, 0.05, 10.0, 4.0, 0.0, 1001),
            ("both_exceed_650", 100.0, 100.0, 0.05, 10.0, 7.0, 0.0, 1001),
        ]
        for label, S0, K, r, T, sig, q, nsteps in cases:
            for cp in (1, -1):
                for mode, fn in (
                    ("lr", lr_price),
                    ("lr_bbs", lr_bbs_price),
                    ("lr_rich", lr_richardson_price),
                ):
                    with self.subTest(case=label, cp=cp, mode=mode):
                        val = fn(cp, S0, K, r, T, sig, q=q, nsteps=nsteps, exercise="american")
                        self.assertTrue(math.isfinite(val))
                        self.assertGreaterEqual(val, 0.0)
                        upper = S0 if cp == 1 else K
                        self.assertLessEqual(val, upper + 1e-9)

    def test_american_economics_and_richardson_speedup(self):
        # American >= European >= 0 and American >= intrinsic across modes (including deep-ITM clamp).
        cases = [
            (1, 100.0, 95.0, 0.045, 1.0, 0.20, 0.05),
            (-1, 100.0, 105.0, 0.05, 1.0, 0.20, 0.013),
            (-1, 100.0, 180.0, 0.05, 0.5, 0.15, 0.0),  # deep-ITM put (tests intrinsic clamp)
            (1, 100.0, 40.0, 0.045, 0.5, 0.15, 0.06),  # deep-ITM call
        ]
        for cp, S0, K, r, T, sig, q in cases:
            intrinsic = max(cp * (S0 - K), 0.0)
            for fn in (lr_price, lr_bbs_price, lr_richardson_price):
                am = fn(cp, S0, K, r, T, sig, q=q, nsteps=51, exercise="american")
                eu = fn(cp, S0, K, r, T, sig, q=q, nsteps=51, exercise="european")
                self.assertGreaterEqual(eu, 0.0)
                self.assertGreaterEqual(am, eu - 1e-12)
                self.assertGreaterEqual(am, intrinsic - 1e-12)

        # No-dividend American call equals European call within 1e-10; high-dividend call exceeds European.
        am_nd = lr_price(1, 100.0, 95.0, 0.05, 1.0, 0.25, q=0.0, nsteps=101, exercise="american")
        eu_nd = lr_price(1, 100.0, 95.0, 0.05, 1.0, 0.25, q=0.0, nsteps=101, exercise="european")
        self.assertAlmostEqual(am_nd, eu_nd, places=10)

        am_hd = lr_price(1, 100.0, 95.0, 0.045, 1.0, 0.20, q=0.05, nsteps=101, exercise="american")
        eu_hd = lr_price(1, 100.0, 95.0, 0.045, 1.0, 0.20, q=0.05, nsteps=101, exercise="european")
        self.assertGreater(am_hd, eu_hd)

        # QuantLib American put benchmark (~7.9737).
        for fn in (lr_price, lr_richardson_price):
            val = fn(-1, 100.0, 100.0, 0.05, 1.0, 0.25, q=0.0, nsteps=201, exercise="american")
            self.assertLess(abs(val - 7.9737), 5e-3)

        # lr_richardson_price(N=101) beats plain lr_price(N=101) on American ATM/ITM puts and high-div calls.
        speedup_cases = [
            (-1, 100.0, 100.0, 0.05, 1.0, 0.20, 0.013),
            (-1, 100.0, 105.0, 0.05, 1.0, 0.20, 0.0),
            (-1, 100.0, 110.0, 0.05, 1.0, 0.25, 0.0),
            (1, 100.0, 95.0, 0.045, 1.0, 0.20, 0.06),
        ]
        for cp, S0, K, r, T, sig, q in speedup_cases:
            ref = lr_richardson_price(cp, S0, K, r, T, sig, q=q, nsteps=1001, exercise="american")
            err_plain = abs(lr_price(cp, S0, K, r, T, sig, q=q, nsteps=101, exercise="american") - ref)
            err_rich = abs(lr_richardson_price(cp, S0, K, r, T, sig, q=q, nsteps=101, exercise="american") - ref)
            self.assertLess(err_rich, err_plain)

    def test_scalar_vs_batch_parity_empty_and_validation(self):
        cp_list = [1, -1, 1, -1, 1, -1]
        S = np.array([100.0, 100.0, 689.17, 689.17, 50.0, 200.0], dtype=np.float64)
        K = np.array([95.0, 105.0, 690.0, 690.0, 60.0, 180.0], dtype=np.float64)
        r = np.array([0.045, 0.045, 0.045, 0.045, 0.03, 0.05], dtype=np.float64)
        T = np.array([0.5, 0.5, 0.25, 0.25, 1.0, 0.75], dtype=np.float64)
        sig = np.array([0.20, 0.22, 0.18, 0.18, 0.35, 0.15], dtype=np.float64)
        q = np.array([0.05, 0.013, 0.05, 0.013, 0.0, 0.04], dtype=np.float64)

        pairs = [
            ("lr", lr_price, price_batch_lr),
            ("lr_bbs", lr_bbs_price, price_batch_lr_bbs),
            ("lr_rich", lr_richardson_price, price_batch_lr_richardson),
        ]
        for label, scalar_fn, batch_fn in pairs:
            for exercise in ("american", "european"):
                expected = np.array(
                    [
                        scalar_fn(
                            cp_list[i],
                            float(S[i]),
                            float(K[i]),
                            float(r[i]),
                            float(T[i]),
                            float(sig[i]),
                            q=float(q[i]),
                            nsteps=51,
                            exercise=exercise,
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
                    with self.subTest(mode=label, exercise=exercise):
                        got = batch_fn(cp_arr, S, K, r, T, sig, q, nsteps=51, exercise=exercise)
                        self.assertIsInstance(got, np.ndarray)
                        self.assertEqual(got.dtype, np.float64)
                        np.testing.assert_array_equal(got, expected)

                # Non-contiguous slice parity.
                cp_i8 = np.array(cp_list, dtype=np.int8)
                got_slice = batch_fn(
                    cp_i8[::2], S[::2], K[::2], r[::2], T[::2], sig[::2], q[::2], nsteps=51, exercise=exercise
                )
                np.testing.assert_array_equal(got_slice, expected[::2])

        # Empty-batch safety across all three batch APIs and both int8/int64 dtypes.
        for cp_dtype in (np.int8, np.int64):
            empty_cp = np.empty(0, dtype=cp_dtype)
            empty_f = np.empty(0, dtype=np.float64)
            for batch_fn in (price_batch_lr, price_batch_lr_bbs, price_batch_lr_richardson):
                out = batch_fn(empty_cp, empty_f, empty_f, empty_f, empty_f, empty_f, empty_f, nsteps=51)
                self.assertEqual(out.shape, (0,))
                self.assertEqual(out.dtype, np.float64)

        # Structural and value validation errors.
        base_cp = np.array([1, -1], dtype=np.int64)
        base_f = np.array([100.0, 100.0], dtype=np.float64)
        base_r = np.array([0.05, 0.05], dtype=np.float64)
        base_t = np.array([1.0, 1.0], dtype=np.float64)
        base_sig = np.array([0.2, 0.2], dtype=np.float64)
        base_q = np.array([0.01, 0.01], dtype=np.float64)

        with self.assertRaises(ValueError):
            price_batch_lr(base_cp.reshape(1, 2), base_f, base_f, base_r, base_t, base_sig, base_q, nsteps=51)
        with self.assertRaises(ValueError):
            price_batch_lr(base_cp, base_f[:1], base_f, base_r, base_t, base_sig, base_q, nsteps=51)

        for bad_cp in (0, 2, -2):
            with self.assertRaises(ValueError):
                lr_price(bad_cp, 100.0, 100.0, 0.05, 1.0, 0.2, nsteps=51)
            with self.assertRaises(ValueError):
                price_batch_lr(
                    np.array([1, bad_cp], dtype=np.int64),
                    base_f, base_f, base_r, base_t, base_sig, base_q, nsteps=51,
                )

        bad_scalar_cases = [
            (1, 0.0, 100.0, 0.05, 1.0, 0.2, 0.0),
            (1, -10.0, 100.0, 0.05, 1.0, 0.2, 0.0),
            (1, 100.0, 0.0, 0.05, 1.0, 0.2, 0.0),
            (1, 100.0, 100.0, 0.05, 0.0, 0.2, 0.0),
            (1, 100.0, 100.0, 0.05, 1.0, 0.0, 0.0),
            (1, 100.0, 100.0, 0.05, 1.0, -0.1, 0.0),
            (1, float("nan"), 100.0, 0.05, 1.0, 0.2, 0.0),
            (1, 100.0, 100.0, float("inf"), 1.0, 0.2, 0.0),
        ]
        for cp_val, S0, K_val, r_val, T_val, sig_val, q_val in bad_scalar_cases:
            with self.assertRaises(ValueError):
                lr_price(cp_val, S0, K_val, r_val, T_val, sig_val, q=q_val, nsteps=51)

        with self.assertRaises(ValueError):
            price_batch_lr(
                base_cp, base_f, base_f, base_r, base_t, np.array([0.2, float("nan")]), base_q, nsteps=51
            )
        with self.assertRaises(ValueError):
            lr_price(1, 100.0, 100.0, 0.05, 1.0, 0.2, nsteps=51, exercise="bermudan")
        with self.assertRaises(ValueError):
            price_batch_lr(base_cp, base_f, base_f, base_r, base_t, base_sig, base_q, nsteps=51, exercise="bermudan")

    def test_full_spy_chain_sweep(self):
        for label, path in [("base", BASE_PARQUET), ("high_div", HIGH_DIV_PARQUET)]:
            df = pd.read_parquet(path)
            callput, S, K, r, T, sigma, q = _df_to_arrays(df)
            intrinsic = np.maximum(callput * (S - K), 0.0)
            upper = np.where(callput == 1, S, K)

            for N in (3, 11, 51, 101):
                for mode, fn in [
                    ("lr", price_batch_lr),
                    ("lr_bbs", price_batch_lr_bbs),
                    ("lr_rich", price_batch_lr_richardson),
                ]:
                    with self.subTest(dataset=label, N=N, mode=mode):
                        prices = fn(callput, S, K, r, T, sigma, q, nsteps=N, exercise="american")
                        self.assertEqual(prices.shape, (len(df),))
                        self.assertEqual(prices.dtype, np.float64)
                        self.assertTrue(np.all(np.isfinite(prices)))
                        self.assertTrue(np.all(prices >= intrinsic - 1e-9))
                        self.assertTrue(np.all(prices <= upper + 1e-9))


if __name__ == "__main__":
    unittest.main()
