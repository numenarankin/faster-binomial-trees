"""Unit and integration tests for Step 10: v10_lr_adaptive_n.

Tests cover:
  1. Module hygiene, compiled extension loading, and public exports
  2. Odd-N doubling ladder identity, zero-waste reuse, and bit-for-bit v09 parity
  3. O(1) analytic short-circuits (European/Merton BS, perpetual immediate-exercise,
     and Kim-Jacka / Merton-sandwich EEP upper bounds)
  4. Real SPY American stopping-trap regressions (Trap 1 turnaround, Trap 2 false
     root collapse + Permanent Cone Exit, Trap 3 Peizer-Pratt plateau fallback)
  5. Serial/parallel, thread-count, schedule, LPT sort, and permutation invariance
  6. Numerical edge cases, telemetry zero-division guards, non-Mersenne ladders,
     broadcasting, and strict input validation
  7. Stratified-100 and full 8,169-contract SPY accuracy and monotonicity gates
"""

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

import v05_tian as v05
import v09_batch_parallel_lr as v09
import v10_lr_adaptive_n as v10


# Canonical stop_reason integer codes from Step 10 plan Section 2.7 / 5.2
REASON_INVALID = 0
REASON_DEGENERATE = 1
REASON_MERTON_BS = 2
REASON_PERPETUAL_EX = 3
REASON_EEP_BOUND = 4
REASON_CONVERGED = 5
REASON_HIT_NMAX = 6

EXPECTED_REASON_KEYS = (
    "invalid",
    "degenerate",
    "merton_bs",
    "perpetual_ex",
    "eep_bound",
    "converged",
    "hit_nmax",
)

EXPECTED_STATS_KEYS = (
    "n_used",
    "stop_reason",
    "n_used_histogram",
    "reason_counts",
    "mean_n_used",
    "mean_n_tree",
    "total_work_units",
    "effective_n",
    "n_hit_nmax",
    "n_pp_plateau_fallbacks",
)


def _bs_price(
    callput: int,
    S: float,
    K: float,
    r: float,
    T: float,
    sigma: float,
    q: float,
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


def _perpetual_boundary(
    is_call: bool, K: float, r: float, q: float, sigma: float
) -> float:
    """Exact perpetual American critical boundary S*_inf."""
    sig2 = sigma * sigma
    b = (r - q) / sig2 - 0.5
    disc = math.sqrt(b * b + (2.0 * r) / sig2)
    if is_call:
        beta_plus = (-b + disc) if b <= 0.0 else ((2.0 * r / sig2) / (b + disc))
        return K * (beta_plus / (beta_plus - 1.0))
    beta_minus = -(b + disc) if b >= 0.0 else (-(2.0 * r / sig2) / (disc - b))
    return K * (beta_minus / (beta_minus - 1.0))


def _df_to_arrays(df: pd.DataFrame):
    """Extract contiguous (callput, S, K, r, T, sigma, q) arrays from a DataFrame."""
    callput = np.where(df["option_type"].to_numpy() == "call", 1, -1).astype(np.int8)
    S = np.ascontiguousarray(df["S"].to_numpy(dtype=np.float64))
    K = np.ascontiguousarray(df["K"].to_numpy(dtype=np.float64))
    r = np.ascontiguousarray(df["r"].to_numpy(dtype=np.float64))
    T = np.ascontiguousarray(df["T"].to_numpy(dtype=np.float64))
    sigma = np.ascontiguousarray(df["sigma"].to_numpy(dtype=np.float64))
    q = np.ascontiguousarray(df["q"].to_numpy(dtype=np.float64))
    return callput, S, K, r, T, sigma, q


def _slice_rows(df: pd.DataFrame, indices):
    """Extract arrays and ref_price for specific integer row positions."""
    sub = df.iloc[list(indices)]
    arrays = _df_to_arrays(sub)
    ref = np.ascontiguousarray(sub["ref_price"].to_numpy(dtype=np.float64))
    return arrays, ref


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
        _CHAIN_CACHE["base_ref"] = np.ascontiguousarray(
            base_df["ref_price"].to_numpy(dtype=np.float64)
        )
        _CHAIN_CACHE["hdiv_ref"] = np.ascontiguousarray(
            hdiv_df["ref_price"].to_numpy(dtype=np.float64)
        )
        _CHAIN_CACHE["strat_ref"] = np.ascontiguousarray(
            strat_df["ref_price"].to_numpy(dtype=np.float64)
        )
        _CHAIN_CACHE["strat_hdiv_ref"] = np.ascontiguousarray(
            strat_hdiv_df["ref_price"].to_numpy(dtype=np.float64)
        )
    return _CHAIN_CACHE


class TestModuleHygieneAndExports(unittest.TestCase):
    """Verify compiled extension loading, public API surface, and source hygiene."""

    def test_compiled_extension_and_exports(self):
        mod_file = getattr(v10, "__file__", "")
        self.assertTrue(
            mod_file.endswith(".so") or mod_file.endswith(".pyd"),
            f"Expected compiled Cython extension, got {mod_file!r}",
        )
        for name in (
            "price_batch_adaptive_lr_richardson",
            "price_single_adaptive_lr_richardson",
            "adaptive_n_summary",
        ):
            self.assertTrue(hasattr(v10, name), f"Missing public export {name}")
            self.assertTrue(callable(getattr(v10, name)))

    def test_pyx_source_has_no_c99_fmax_fmin_or_em_dashes(self):
        src_path = ROOT / "engines" / "v10_lr_adaptive_n.pyx"
        self.assertTrue(src_path.exists(), f"Missing source file {src_path}")
        src = src_path.read_text(encoding="utf-8")
        self.assertNotIn(
            "\u2014", src, "Em dash character is forbidden in v10_lr_adaptive_n.pyx"
        )
        self.assertIsNone(
            re.search(r"\bfmax\s*\(", src),
            "C99 fmax() is forbidden; use NaN-propagating ternary clamps",
        )
        self.assertIsNone(
            re.search(r"\bfmin\s*\(", src),
            "C99 fmin() is forbidden; use NaN-propagating ternary clamps",
        )

    def test_adaptive_n_summary_helper(self):
        cp = np.array([1, -1, 1], dtype=np.int8)
        S = np.array([100.0, 100.0, 100.0])
        K = np.array([100.0, 100.0, 95.0])
        _, stats = v10.price_batch_adaptive_lr_richardson(
            cp, S, K, 0.05, 1.0, 0.20, 0.02, tol=1e-4, return_stats=True
        )
        summary = v10.adaptive_n_summary(stats)
        self.assertIsInstance(summary, str)
        self.assertGreater(len(summary.strip()), 0)


class TestLadderAndUpstreamParity(unittest.TestCase):
    """Verify odd-N doubling identity, exact v09 parity, and scalar/batch equality."""

    @classmethod
    def setUpClass(cls):
        cls.chains = _load_chains()

    def test_odd_ladder_canonical_nhalf_identity(self):
        for n0 in (3, 5, 7, 9, 11, 15, 21):
            n_cur = n0
            for k in range(8):
                expected_closed = (1 << k) * (n0 + 1) - 1
                self.assertEqual(n_cur, expected_closed)
                self.assertEqual(n_cur & 1, 1)
                n_next = 2 * n_cur + 1
                n_half_canonical = ((n_next - 2) // 2) | 1
                self.assertEqual(
                    n_half_canonical,
                    n_cur,
                    f"Canonical N_half mismatch for N_0={n0}, k={k}, N={n_next}",
                )
                n_cur = n_next

    def test_bit_for_bit_parity_with_v09_richardson(self):
        for key in ("strat", "strat_hdiv"):
            cp, S, K, r, T, sig, q = self.chains[key]
            for exercise in ("american", "european"):
                for use_boundary in (True, False):
                    for n_min, n_max in ((15, 31), (31, 63)):
                        p_v10, stats = v10.price_batch_adaptive_lr_richardson(
                            cp,
                            S,
                            K,
                            r,
                            T,
                            sig,
                            q,
                            tol=1e-15,
                            exercise=exercise,
                            n_min=n_min,
                            n_max=n_max,
                            use_boundary=use_boundary,
                            use_analytic_short_circuit=False,
                            use_root_cont_guard=True,
                            pp_plateau_fallback=False,
                            sort_by_cost=False,
                            parallel=False,
                            return_stats=True,
                        )
                        p_v09 = v09.price_batch_parallel_lr_richardson(
                            cp,
                            S,
                            K,
                            r,
                            T,
                            sig,
                            q,
                            nsteps=n_max,
                            exercise=exercise,
                            use_boundary=use_boundary,
                            parallel=False,
                        )
                        self.assertTrue(np.all(np.isfinite(p_v10)))
                        self.assertTrue(
                            np.array_equal(p_v10, p_v09),
                            (
                                f"Bit-for-bit mismatch vs v09 on {key} "
                                f"exercise={exercise} boundary={use_boundary} "
                                f"({n_min}->{n_max}): max_diff={np.max(np.abs(p_v10 - p_v09))}"
                            ),
                        )
                        self.assertTrue(np.all(stats["n_used"] == n_max))
                        self.assertTrue(
                            np.all(stats["stop_reason"] == REASON_HIT_NMAX)
                        )

    def test_unpruned_vs_pruned_parity(self):
        for key in ("strat", "strat_hdiv"):
            cp, S, K, r, T, sig, q = self.chains[key]
            p_pruned = v10.price_batch_adaptive_lr_richardson(
                cp,
                S,
                K,
                r,
                T,
                sig,
                q,
                tol=1e-15,
                n_min=31,
                n_max=63,
                use_boundary=True,
                use_analytic_short_circuit=False,
                pp_plateau_fallback=False,
                parallel=False,
            )
            p_unpruned = v10.price_batch_adaptive_lr_richardson(
                cp,
                S,
                K,
                r,
                T,
                sig,
                q,
                tol=1e-15,
                n_min=31,
                n_max=63,
                use_boundary=False,
                use_analytic_short_circuit=False,
                pp_plateau_fallback=False,
                parallel=False,
            )
            np.testing.assert_allclose(p_pruned, p_unpruned, rtol=1e-12, atol=1e-11)

            p_adapt_pruned = v10.price_batch_adaptive_lr_richardson(
                cp,
                S,
                K,
                r,
                T,
                sig,
                q,
                tol=1e-4,
                use_boundary=True,
                parallel=False,
            )
            p_adapt_unpruned = v10.price_batch_adaptive_lr_richardson(
                cp,
                S,
                K,
                r,
                T,
                sig,
                q,
                tol=1e-4,
                use_boundary=False,
                parallel=False,
            )
            np.testing.assert_allclose(
                p_adapt_pruned, p_adapt_unpruned, rtol=1e-10, atol=1e-9
            )

    def test_scalar_matches_batch_bit_for_bit(self):
        # Mix calls, puts, Merton BS, perpetual immediate-exercise, EEP bound,
        # active tree contracts, degenerate T=0/sigma=0, and invalid rows.
        rows = [
            (1, 100.0, 100.0, 0.05, 1.0, 0.20, 0.00),     # Merton BS call
            (-1, 100.0, 100.0, 0.00, 1.0, 0.20, 0.03),    # Merton BS put
            (1, 350.0, 100.0, 0.03, 1.0, 0.20, 0.05),     # Perpetual immediate call
            (-1, 20.0, 100.0, 0.05, 1.0, 0.20, 0.01),     # Perpetual immediate put
            (1, 100.0, 200.0, 0.05, 0.25, 0.15, 0.01),    # Deep OTM EEP bound
            (-1, 100.0, 100.0, 0.05, 1.0, 0.25, 0.02),    # Active American put
            (1, 110.0, 100.0, 0.04, 1.5, 0.22, 0.05),     # Active American call
            (1, 105.0, 100.0, 0.05, 0.0, 0.20, 0.02),     # Degenerate T=0
            (-1, 95.0, 100.0, 0.05, 1.0, 0.0, 0.02),      # Degenerate sigma=0
            (1, -10.0, 100.0, 0.05, 1.0, 0.20, 0.02),     # Invalid S <= 0
            (-1, float("nan"), 100.0, 0.05, 1.0, 0.20, 0.02),  # Invalid NaN
        ]
        cp = np.array([x[0] for x in rows], dtype=np.int8)
        S = np.array([x[1] for x in rows], dtype=np.float64)
        K = np.array([x[2] for x in rows], dtype=np.float64)
        r = np.array([x[3] for x in rows], dtype=np.float64)
        T = np.array([x[4] for x in rows], dtype=np.float64)
        sig = np.array([x[5] for x in rows], dtype=np.float64)
        q = np.array([x[6] for x in rows], dtype=np.float64)

        for exercise in ("american", "european"):
            for tol_mode in ("l2", "uniform"):
                p_batch, b_stats = v10.price_batch_adaptive_lr_richardson(
                    cp,
                    S,
                    K,
                    r,
                    T,
                    sig,
                    q,
                    tol=1e-4,
                    exercise=exercise,
                    tol_mode=tol_mode,
                    parallel=False,
                    return_stats=True,
                )
                for i, row in enumerate(rows):
                    p_s = v10.price_single_adaptive_lr_richardson(
                        int(row[0]),
                        row[1],
                        row[2],
                        row[3],
                        row[4],
                        row[5],
                        row[6],
                        tol=1e-4,
                        exercise=exercise,
                        tol_mode=tol_mode,
                        return_stats=False,
                    )
                    self.assertIsInstance(p_s, float)
                    p_s2, s_info = v10.price_single_adaptive_lr_richardson(
                        int(row[0]),
                        row[1],
                        row[2],
                        row[3],
                        row[4],
                        row[5],
                        row[6],
                        tol=1e-4,
                        exercise=exercise,
                        tol_mode=tol_mode,
                        return_stats=True,
                    )
                    self.assertIsInstance(s_info, dict)
                    self.assertEqual(int(s_info["n_used"]), int(b_stats["n_used"][i]))
                    self.assertEqual(
                        int(s_info["stop_reason"]), int(b_stats["stop_reason"][i])
                    )
                    if math.isnan(p_batch[i]):
                        self.assertTrue(math.isnan(p_s))
                        self.assertTrue(math.isnan(p_s2))
                    else:
                        self.assertEqual(p_s, float(p_batch[i]))
                        self.assertEqual(p_s2, float(p_batch[i]))


class TestAnalyticShortCircuits(unittest.TestCase):
    """Verify O(1) Merton BS, perpetual immediate-exercise, and EEP upper bounds."""

    @classmethod
    def setUpClass(cls):
        cls.chains = _load_chains()

    def test_european_and_merton_no_exercise_short_circuit(self):
        # American calls with q <= 0, r >= 0 and puts with r <= 0, q >= 0
        cases = [
            (1, 100.0, 100.0, 0.05, 1.0, 0.20, 0.0, "american"),
            (1, 100.0, 95.0, 0.00, 0.5, 0.25, 0.0, "american"),
            (1, 100.0, 105.0, 0.04, 1.2, 0.30, -0.02, "american"),
            (-1, 100.0, 100.0, 0.00, 1.0, 0.20, 0.03, "american"),
            (-1, 100.0, 105.0, -0.02, 0.8, 0.25, 0.00, "american"),
            (-1, 100.0, 95.0, -0.01, 1.5, 0.18, 0.04, "american"),
            (1, 100.0, 100.0, 0.05, 1.0, 0.20, 0.05, "european"),
            (-1, 100.0, 100.0, 0.05, 1.0, 0.20, 0.01, "european"),
            (1, 100.0, 90.0, -0.02, 1.0, 0.20, 0.03, "european"),
            (-1, 100.0, 110.0, 0.03, 1.0, 0.20, -0.02, "european"),
        ]
        for cp_i, S_i, K_i, r_i, T_i, sig_i, q_i, ex in cases:
            p, stats = v10.price_batch_adaptive_lr_richardson(
                [cp_i],
                [S_i],
                [K_i],
                [r_i],
                [T_i],
                [sig_i],
                [q_i],
                tol=1e-4,
                exercise=ex,
                use_analytic_short_circuit=True,
                return_stats=True,
            )
            bs = _bs_price(cp_i, S_i, K_i, r_i, T_i, sig_i, q_i)
            self.assertEqual(int(stats["n_used"][0]), 0)
            self.assertEqual(int(stats["stop_reason"][0]), REASON_MERTON_BS)
            self.assertAlmostEqual(float(p[0]), bs, delta=1e-12)

            # Disabling analytic short-circuit evaluates the tree and still agrees
            p_tree, t_stats = v10.price_batch_adaptive_lr_richardson(
                [cp_i],
                [S_i],
                [K_i],
                [r_i],
                [T_i],
                [sig_i],
                [q_i],
                tol=1e-4,
                exercise=ex,
                use_analytic_short_circuit=False,
                return_stats=True,
            )
            self.assertGreater(int(t_stats["n_used"][0]), 0)
            self.assertAlmostEqual(float(p_tree[0]), bs, delta=1e-4)

    def test_negative_rate_call_and_negative_yield_put_do_not_merton_short_circuit(self):
        # American call with q = 0, r = -0.02 has strictly positive early exercise
        p_call, st_call = v10.price_batch_adaptive_lr_richardson(
            [1],
            [120.0],
            [100.0],
            [-0.02],
            [2.0],
            [0.20],
            [0.0],
            tol=1e-5,
            exercise="american",
            use_analytic_short_circuit=True,
            return_stats=True,
        )
        bs_call = _bs_price(1, 120.0, 100.0, -0.02, 2.0, 0.20, 0.0)
        self.assertNotEqual(int(st_call["stop_reason"][0]), REASON_MERTON_BS)
        self.assertGreater(int(st_call["n_used"][0]), 0)
        self.assertGreater(float(p_call[0]), bs_call + 0.1)

        # American put with r = 0, q = -0.02 has strictly positive early exercise
        p_put, st_put = v10.price_batch_adaptive_lr_richardson(
            [-1],
            [80.0],
            [100.0],
            [0.0],
            [2.0],
            [0.20],
            [-0.02],
            tol=1e-5,
            exercise="american",
            use_analytic_short_circuit=True,
            return_stats=True,
        )
        bs_put = _bs_price(-1, 80.0, 100.0, 0.0, 2.0, 0.20, -0.02)
        self.assertNotEqual(int(st_put["stop_reason"][0]), REASON_MERTON_BS)
        self.assertGreater(int(st_put["n_used"][0]), 0)
        self.assertGreater(float(p_put[0]), bs_put + 0.1)

    def test_perpetual_american_immediate_exercise_certificate(self):
        # Test calls (q > 0, r >= 0 including r == 0) and puts (r > 0, q >= 0 including q == 0)
        regimes = [
            (True, 100.0, 0.04, 0.05, 0.20, 1.0),
            (True, 100.0, 0.00, 0.05, 0.20, 1.0),   # r == 0 call
            (True, 100.0, 0.06, 0.02, 0.15, 0.5),   # b > 0 branch
            (False, 100.0, 0.05, 0.02, 0.20, 1.0),
            (False, 100.0, 0.05, 0.00, 0.20, 1.0),  # q == 0 put
            (False, 100.0, 0.02, 0.06, 0.15, 0.5),  # b < 0 branch
        ]
        for is_call, K, r, q, sig, T in regimes:
            cp_i = 1 if is_call else -1
            s_star = _perpetual_boundary(is_call, K, r, q, sig)

            # Strictly inside perpetual exercise region -> must certify O(1) intrinsic
            s_ex = s_star * 1.001 if is_call else s_star * 0.999
            intr = (s_ex - K) if is_call else (K - s_ex)
            p_ex, st_ex = v10.price_batch_adaptive_lr_richardson(
                [cp_i],
                [s_ex],
                [K],
                [r],
                [T],
                [sig],
                [q],
                tol=1e-4,
                exercise="american",
                use_analytic_short_circuit=True,
                return_stats=True,
            )
            p_v09 = v09.price_batch_parallel_lr_richardson(
                [cp_i], [s_ex], [K], [r], [T], [sig], [q], nsteps=501, parallel=False
            )
            self.assertEqual(int(st_ex["n_used"][0]), 0)
            self.assertEqual(int(st_ex["stop_reason"][0]), REASON_PERPETUAL_EX)
            self.assertEqual(float(p_ex[0]), intr)
            self.assertAlmostEqual(float(p_ex[0]), float(p_v09[0]), delta=1e-10)

            # Just inside continuation region -> must NOT trigger perpetual certificate
            s_cont = s_star * 0.99 if is_call else s_star * 1.01
            _, st_cont = v10.price_batch_adaptive_lr_richardson(
                [cp_i],
                [s_cont],
                [K],
                [r],
                [T],
                [sig],
                [q],
                tol=1e-4,
                exercise="american",
                use_analytic_short_circuit=True,
                return_stats=True,
            )
            self.assertNotEqual(int(st_cont["stop_reason"][0]), REASON_PERPETUAL_EX)

        # Negative r (call) or negative q (put) must not use perpetual certificate
        _, st_neg_r = v10.price_batch_adaptive_lr_richardson(
            [1], [500.0], [100.0], [-0.02], [1.0], [0.20], [0.05], return_stats=True
        )
        self.assertNotEqual(int(st_neg_r["stop_reason"][0]), REASON_PERPETUAL_EX)
        _, st_neg_q = v10.price_batch_adaptive_lr_richardson(
            [-1], [10.0], [100.0], [0.05], [1.0], [0.20], [-0.02], return_stats=True
        )
        self.assertNotEqual(int(st_neg_q["stop_reason"][0]), REASON_PERPETUAL_EX)

        # Real SPY high_div perpetual certificates must match ref_price to < 1e-6
        cp, S, K, r, T, sig, q = self.chains["hdiv"]
        ref = self.chains["hdiv_ref"]
        p, stats = v10.price_batch_adaptive_lr_richardson(
            cp, S, K, r, T, sig, q, tol=1e-4, num_threads=8, return_stats=True
        )
        perp_mask = stats["stop_reason"] == REASON_PERPETUAL_EX
        self.assertGreater(int(np.sum(perp_mask)), 200)
        self.assertTrue(np.all(stats["n_used"][perp_mask] == 0))
        max_perp_err = float(np.max(np.abs(p[perp_mask] - ref[perp_mask])))
        self.assertLess(max_perp_err, 1e-6)

    def test_eep_upper_bound_short_circuit_soundness(self):
        # Synthetic Kim-Jacka call (r >= q > 0) and put (q >= r > 0) cases
        syn_cases = [
            (1, 100.0, 150.0, 0.05, 0.5, 0.15, 0.01),  # Call r >= q > 0
            (-1, 100.0, 60.0, 0.01, 0.5, 0.15, 0.05),  # Put q >= r > 0
        ]
        for cp_i, S_i, K_i, r_i, T_i, sig_i, q_i in syn_cases:
            p, st = v10.price_batch_adaptive_lr_richardson(
                [cp_i], [S_i], [K_i], [r_i], [T_i], [sig_i], [q_i],
                tol=1e-4, tol_mode="uniform", return_stats=True,
            )
            p_ref = v09.price_batch_parallel_lr_richardson(
                [cp_i], [S_i], [K_i], [r_i], [T_i], [sig_i], [q_i],
                nsteps=501, parallel=False,
            )
            self.assertEqual(int(st["stop_reason"][0]), REASON_EEP_BOUND)
            self.assertEqual(int(st["n_used"][0]), 0)
            diff = float(p_ref[0] - p[0])
            self.assertGreaterEqual(diff, -1e-7)
            self.assertLessEqual(diff, 1e-4 + 1e-7)

        # Negative r or q must never trigger EEP bound short-circuit
        _, st_neg = v10.price_batch_adaptive_lr_richardson(
            [1, -1],
            [100.0, 100.0],
            [180.0, 40.0],
            [-0.01, 0.01],
            [0.5, 0.5],
            [0.15, 0.15],
            [0.01, -0.01],
            tol=1e-4,
            return_stats=True,
        )
        self.assertTrue(np.all(st_neg["stop_reason"] != REASON_EEP_BOUND))

        # Full SPY base and high_div EEP short-circuit soundness for both tol_modes
        for key, ref_key in (("base", "base_ref"), ("hdiv", "hdiv_ref")):
            cp, S, K, r, T, sig, q = self.chains[key]
            ref = self.chains[ref_key]
            intr = np.maximum(cp * (S - K), 0.0)
            for tol_mode, sc_thresh in (("l2", 31.0 * 1e-6), ("uniform", 1e-4)):
                p, stats = v10.price_batch_adaptive_lr_richardson(
                    cp,
                    S,
                    K,
                    r,
                    T,
                    sig,
                    q,
                    tol=1e-4,
                    tol_mode=tol_mode,
                    num_threads=8,
                    return_stats=True,
                )
                eep_mask = stats["stop_reason"] == REASON_EEP_BOUND
                self.assertGreater(int(np.sum(eep_mask)), 1000)
                self.assertTrue(np.all(stats["n_used"][eep_mask] == 0))
                self.assertTrue(np.all(p[eep_mask] >= intr[eep_mask] - 1e-12))
                signed_err = ref[eep_mask] - p[eep_mask]
                # Exact American price >= European price, and gap <= sc_thresh
                self.assertGreaterEqual(float(np.min(signed_err)), -1e-7)
                self.assertLessEqual(float(np.max(signed_err)), sc_thresh + 1e-7)


class TestAmericanTrapsRegression(unittest.TestCase):
    """Verify all three empirical SPY American stopping traps and their guards."""

    @classmethod
    def setUpClass(cls):
        cls.chains = _load_chains()

    def test_trap1_n7_to_n15_turnaround_high_div(self):
        arrays, ref = _slice_rows(self.chains["hdiv_df"], [98, 1415])
        for tol_mode in ("l2", "uniform"):
            p, stats = v10.price_batch_adaptive_lr_richardson(
                *arrays,
                tol=1e-4,
                tol_mode=tol_mode,
                parallel=False,
                return_stats=True,
            )
            # Mandatory 3-point minimum guarantees N >= 31 (never stops at N=15)
            self.assertTrue(np.all(stats["n_used"] >= 31))
            max_err = float(np.max(np.abs(p - ref)))
            self.assertLess(
                max_err,
                1e-4,
                f"Trap 1 failed in mode={tol_mode}: errs={p - ref}, n_used={stats['n_used']}",
            )

    def test_trap2_false_root_collapse_and_cone_exit(self):
        # 5 verified SPY high_div false root-collapse rows
        trap_rows = [7415, 6951, 4031, 6442, 750]
        arrays, ref = _slice_rows(self.chains["hdiv_df"], trap_rows)
        cp, S, K = arrays[0], arrays[1], arrays[2]
        intr = np.maximum(cp * (S - K), 0.0)

        p_guarded, st_guarded = v10.price_batch_adaptive_lr_richardson(
            *arrays,
            tol=1e-4,
            tol_mode="l2",
            use_root_cont_guard=True,
            parallel=False,
            return_stats=True,
        )
        p_unguarded, st_unguarded = v10.price_batch_adaptive_lr_richardson(
            *arrays,
            tol=1e-4,
            tol_mode="l2",
            use_root_cont_guard=False,
            parallel=False,
            return_stats=True,
        )
        # Without guard, idx=7415 (position 0) falsely collapses at N=31 with ~0.041 error
        self.assertEqual(int(st_unguarded["n_used"][0]), 31)
        self.assertGreater(abs(float(p_unguarded[0] - ref[0])), 0.03)

        # With guard, none stop at N=31, all recover positive time value, and error drops >30x
        self.assertTrue(np.all(st_guarded["n_used"] > 31))
        self.assertTrue(np.all(p_guarded > intr + 1e-3))
        max_guarded_err = float(np.max(np.abs(p_guarded - ref)))
        self.assertLess(
            max_guarded_err,
            1.5e-3,
            f"Guarded Trap 2 errors too large: {p_guarded - ref}",
        )
        rmse_guarded = float(np.sqrt(np.mean((p_guarded - ref) ** 2)))
        rmse_unguarded = float(np.sqrt(np.mean((p_unguarded - ref) ** 2)))
        self.assertLess(rmse_guarded, 7e-4)
        self.assertLess(rmse_guarded * 25.0, rmse_unguarded)

        # Genuine immediate-exercise non-perpetual rows must still stop cheaply
        imm_arrays, imm_ref = _slice_rows(self.chains["hdiv_df"], [747, 749, 963])
        p_imm, st_imm = v10.price_batch_adaptive_lr_richardson(
            *imm_arrays,
            tol=1e-4,
            tol_mode="l2",
            use_root_cont_guard=True,
            parallel=False,
            return_stats=True,
        )
        self.assertTrue(np.all(st_imm["n_used"] <= 127))
        self.assertTrue(np.all(st_imm["stop_reason"] != REASON_HIT_NMAX))
        self.assertLess(float(np.max(np.abs(p_imm - imm_ref))), 1e-4)

        # Permanent Cone Exit path: OTM American call & put with short-circuit off
        # must never leave cont0_out stale or diverge between pruned and unpruned
        cone_cp = np.array([-1, 1], dtype=np.int8)
        cone_S = np.array([150.0, 60.0])
        cone_K = np.array([100.0, 100.0])
        cone_r = np.array([0.05, 0.04])
        cone_T = np.array([0.25, 0.25])
        cone_sig = np.array([0.15, 0.15])
        cone_q = np.array([0.01, 0.05])
        p_cone_pruned, st_cp = v10.price_batch_adaptive_lr_richardson(
            cone_cp,
            cone_S,
            cone_K,
            cone_r,
            cone_T,
            cone_sig,
            cone_q,
            tol=1e-4,
            use_boundary=True,
            use_analytic_short_circuit=False,
            use_root_cont_guard=True,
            parallel=False,
            return_stats=True,
        )
        p_cone_unpruned, st_cu = v10.price_batch_adaptive_lr_richardson(
            cone_cp,
            cone_S,
            cone_K,
            cone_r,
            cone_T,
            cone_sig,
            cone_q,
            tol=1e-4,
            use_boundary=False,
            use_analytic_short_circuit=False,
            use_root_cont_guard=True,
            parallel=False,
            return_stats=True,
        )
        self.assertTrue(np.all(np.isfinite(p_cone_pruned)))
        np.testing.assert_allclose(p_cone_pruned, p_cone_unpruned, rtol=1e-11, atol=1e-11)
        np.testing.assert_array_equal(st_cp["n_used"], st_cu["n_used"])

    def test_trap3_peizer_pratt_plateau_fallback_and_scheme_purity(self):
        # 3 verified SPY base-chain Peizer-Pratt saturation calls
        trap3_arrays, trap3_ref = _slice_rows(
            self.chains["base_df"], [3922, 7412, 7860]
        )

        p_fb, st_fb = v10.price_batch_adaptive_lr_richardson(
            *trap3_arrays,
            tol=1e-4,
            tol_mode="l2",
            pp_plateau_fallback=True,
            parallel=False,
            return_stats=True,
        )
        self.assertEqual(int(st_fb["n_pp_plateau_fallbacks"]), 3)
        self.assertTrue(np.all(np.isfinite(p_fb)))
        self.assertLess(
            float(np.max(np.abs(p_fb - trap3_ref))),
            1e-4,
            f"Trap 3 with fallback failed: errs={p_fb - trap3_ref}",
        )

        p_no_fb, st_no_fb = v10.price_batch_adaptive_lr_richardson(
            *trap3_arrays,
            tol=1e-4,
            tol_mode="l2",
            pp_plateau_fallback=False,
            parallel=False,
            return_stats=True,
        )
        self.assertEqual(int(st_no_fb["n_pp_plateau_fallbacks"]), 0)
        self.assertGreater(float(np.max(np.abs(p_no_fb - trap3_ref))), 1e-3)

        # Synthetic extreme tiny-sigma inputs where lr_params_c fails at rung 0:
        # Must not divide by zero or return NaN in perpetual check, must latch Tian
        # cleanly across all rungs without mixing LR/Tian, and must report
        # n_pp_plateau_fallbacks == 0 (since fallback came from lr_params_c failure).
        tiny_sigs = np.array([1e-80, 1e-160], dtype=np.float64)
        for use_sc in (True, False):
            p_tiny, st_tiny = v10.price_batch_adaptive_lr_richardson(
                np.array([1, -1], dtype=np.int8),
                np.array([105.0, 95.0]),
                np.array([100.0, 100.0]),
                np.array([0.05, 0.05]),
                np.array([1.0, 1.0]),
                tiny_sigs,
                np.array([0.02, 0.02]),
                tol=1e-4,
                n_min=7,
                n_max=31,
                use_analytic_short_circuit=use_sc,
                pp_plateau_fallback=True,
                parallel=False,
                return_stats=True,
            )
            self.assertTrue(np.all(np.isfinite(p_tiny)))
            self.assertEqual(int(st_tiny["n_pp_plateau_fallbacks"]), 0)
            # Compare against pure Tian Richardson at the same final rung when tree ran
            for i in range(2):
                n_u = int(st_tiny["n_used"][i])
                if n_u > 0:
                    cp_i = 1 if i == 0 else -1
                    S_i = 105.0 if i == 0 else 95.0
                    n_h = ((n_u - 2) // 2) | 1
                    v_n = v05.price_batch_tian(
                        [cp_i], [S_i], [100.0], [0.05], [1.0], [tiny_sigs[i]], [0.02], n_u, "american"
                    )[0]
                    v_h = v05.price_batch_tian(
                        [cp_i], [S_i], [100.0], [0.05], [1.0], [tiny_sigs[i]], [0.02], n_h, "american"
                    )[0]
                    r_tian = max((n_u * v_n - n_h * v_h) / (n_u - n_h), max(cp_i * (S_i - 100.0), 0.0))
                    self.assertAlmostEqual(float(p_tiny[i]), float(r_tian), delta=1e-9)


class TestParallelismAndInvariance(unittest.TestCase):
    """Verify bit-for-bit serial/parallel, schedule, sort, and permutation invariance."""

    @classmethod
    def setUpClass(cls):
        cls.chains = _load_chains()

    def test_serial_parallel_threads_schedules_and_sort_bit_for_bit(self):
        # 400-row mixed slice from base and high_div (exceeds _PARALLEL_WORK_THRESHOLD)
        base_arrays, _ = _slice_rows(self.chains["base_df"], range(0, 200))
        hdiv_arrays, _ = _slice_rows(self.chains["hdiv_df"], range(0, 200))
        mixed = tuple(np.concatenate([a, b]) for a, b in zip(base_arrays, hdiv_arrays))

        ref_p, ref_st = v10.price_batch_adaptive_lr_richardson(
            *mixed,
            tol=1e-4,
            sort_by_cost=False,
            parallel=False,
            return_stats=True,
        )

        configs = [
            dict(parallel=True, num_threads=1, schedule="dynamic", chunksize=4, sort_by_cost=True),
            dict(parallel=True, num_threads=4, schedule="dynamic", chunksize=1, sort_by_cost=True),
            dict(parallel=True, num_threads=8, schedule="dynamic", chunksize=4, sort_by_cost=True),
            dict(parallel=True, num_threads=14, schedule="dynamic", chunksize=16, sort_by_cost=True),
            dict(parallel=True, num_threads=8, schedule="guided", chunksize=4, sort_by_cost=True),
            dict(parallel=True, num_threads=8, schedule="static", chunksize=4, sort_by_cost=True),
            dict(parallel=True, num_threads=8, schedule="dynamic", chunksize=4, sort_by_cost=False),
            dict(parallel=True, num_threads=8, schedule="guided", chunksize=4, sort_by_cost=False),
            dict(parallel=True, num_threads=8, schedule="static", chunksize=4, sort_by_cost=False),
        ]
        for cfg in configs:
            p, st = v10.price_batch_adaptive_lr_richardson(
                *mixed, tol=1e-4, return_stats=True, **cfg
            )
            self.assertTrue(
                np.array_equal(p, ref_p),
                f"Price mismatch for config {cfg}: max_diff={np.max(np.abs(p - ref_p))}",
            )
            self.assertTrue(
                np.array_equal(st["n_used"], ref_st["n_used"]),
                f"n_used mismatch for config {cfg}",
            )
            self.assertTrue(
                np.array_equal(st["stop_reason"], ref_st["stop_reason"]),
                f"stop_reason mismatch for config {cfg}",
            )
            self.assertEqual(
                st["n_pp_plateau_fallbacks"], ref_st["n_pp_plateau_fallbacks"]
            )

    def test_input_permutation_invariance(self):
        # 500-row batch combining base, high_div, trap3 rows, degenerate, and invalid rows
        base_idx = list(range(0, 240)) + [3922, 7412, 7860]
        hdiv_idx = list(range(0, 251))
        b_arrs, _ = _slice_rows(self.chains["base_df"], base_idx)
        h_arrs, _ = _slice_rows(self.chains["hdiv_df"], hdiv_idx)

        extra_cp = np.array([1, -1, 1, -1, 1, -1], dtype=np.int8)
        extra_S = np.array([105.0, 95.0, float("nan"), -5.0, 100.0, 100.0])
        extra_K = np.array([100.0, 100.0, 100.0, 100.0, 0.0, 100.0])
        extra_r = np.array([0.05, 0.05, 0.05, 0.05, 0.05, float("inf")])
        extra_T = np.array([0.0, 1.0, 1.0, 1.0, 1.0, 1.0])
        extra_sig = np.array([0.20, 0.0, 0.20, 0.20, 0.20, 0.20])
        extra_q = np.array([0.02, 0.02, 0.02, 0.02, 0.02, 0.02])
        extra = (extra_cp, extra_S, extra_K, extra_r, extra_T, extra_sig, extra_q)

        arrays = tuple(
            np.concatenate([a, b, c]) for a, b, c in zip(b_arrs, h_arrs, extra)
        )
        n = arrays[0].shape[0]
        self.assertEqual(n, 500)

        p_orig, st_orig = v10.price_batch_adaptive_lr_richardson(
            *arrays,
            tol=1e-4,
            sort_by_cost=True,
            parallel=True,
            num_threads=8,
            schedule="dynamic",
            return_stats=True,
        )

        rng = np.random.default_rng(20261010)
        perm = rng.permutation(n)
        inv_perm = np.argsort(perm)
        shuf_arrays = tuple(np.ascontiguousarray(a[perm]) for a in arrays)

        p_shuf, st_shuf = v10.price_batch_adaptive_lr_richardson(
            *shuf_arrays,
            tol=1e-4,
            sort_by_cost=True,
            parallel=True,
            num_threads=8,
            schedule="dynamic",
            return_stats=True,
        )

        self.assertTrue(np.array_equal(p_orig, p_shuf[inv_perm], equal_nan=True))
        self.assertTrue(
            np.array_equal(st_orig["n_used"], st_shuf["n_used"][inv_perm])
        )
        self.assertTrue(
            np.array_equal(st_orig["stop_reason"], st_shuf["stop_reason"][inv_perm])
        )
        self.assertEqual(
            st_orig["n_pp_plateau_fallbacks"], st_shuf["n_pp_plateau_fallbacks"]
        )


class TestEdgeCasesTelemetryAndValidation(unittest.TestCase):
    """Test numerical edge cases, telemetry contracts, shapes, and input validation."""

    def test_extreme_vol_overflow_guards_and_moneyness_extremes(self):
        # 1. Extreme high vol (sigma = 3.29285), tiny vol (0.01488), tiny T (0.0219),
        #    sub-penny OTM, and deep ITM (10x strike / 0.1x strike).
        cases = [
            (1, 685.0, 685.0, 0.045, 0.021918, 3.29285, 0.013),
            (-1, 685.0, 685.0, 0.045, 0.50, 3.29285, 0.050),
            (1, 685.0, 685.0, 0.045, 1.0, 0.01488, 0.013),
            (-1, 685.0, 685.0, 0.045, 0.021918, 0.15, 0.050),
            (1, 100.0, 260.0, 0.05, 0.10, 0.20, 0.01),    # Sub-penny OTM (< 1e-8)
            (-1, 100.0, 30.0, 0.05, 0.10, 0.20, 0.01),    # Sub-penny OTM put
            (1, 1000.0, 100.0, 0.05, 1.0, 0.20, 0.03),    # Deep ITM call S=10*K
            (-1, 10.0, 100.0, 0.05, 1.0, 0.20, 0.01),     # Deep ITM put K=10*S
        ]
        cp = np.array([c[0] for c in cases], dtype=np.int8)
        S = np.array([c[1] for c in cases], dtype=np.float64)
        K = np.array([c[2] for c in cases], dtype=np.float64)
        r = np.array([c[3] for c in cases], dtype=np.float64)
        T = np.array([c[4] for c in cases], dtype=np.float64)
        sig = np.array([c[5] for c in cases], dtype=np.float64)
        q = np.array([c[6] for c in cases], dtype=np.float64)

        p = v10.price_batch_adaptive_lr_richardson(
            cp, S, K, r, T, sig, q, tol=1e-4, parallel=False
        )
        self.assertTrue(np.all(np.isfinite(p)))
        intr = np.maximum(cp * (S - K), 0.0)
        self.assertTrue(np.all(p >= intr - 1e-10))
        self.assertLess(float(p[4]), 1e-8)
        self.assertLess(float(p[5]), 1e-8)

        # 2. Extreme T = 1e200, sigma = 1e200 (tests LPT key clamping to finite 1e300
        #    and _cmp_job_desc without NaN/Inf crash) mixed with a normal row.
        p_ext, st_ext = v10.price_batch_adaptive_lr_richardson(
            np.array([1, -1, 1], dtype=np.int8),
            np.array([100.0, 100.0, 100.0]),
            np.array([100.0, 100.0, 100.0]),
            np.array([0.05, 0.05, 0.05]),
            np.array([1e200, 1.0, 1e200]),
            np.array([1e200, 0.20, 1e200]),
            np.array([0.02, 0.02, 0.02]),
            tol=1e-4,
            sort_by_cost=True,
            parallel=False,
            return_stats=True,
        )
        # Middle normal row must stay exact and finite
        p_norm = v10.price_single_adaptive_lr_richardson(
            -1, 100.0, 100.0, 0.05, 1.0, 0.20, 0.02, tol=1e-4
        )
        self.assertEqual(float(p_ext[1]), p_norm)

        # 3. Extreme r/q ratio (k_eff = (r/q)*K overflows to Inf in Kim-Jacka):
        #    must not produce NaN or crash.
        p_rq, _ = v10.price_batch_adaptive_lr_richardson(
            np.array([1, -1], dtype=np.int8),
            np.array([100.0, 100.0]),
            np.array([100.0, 100.0]),
            np.array([0.05, 1e-305]),
            np.array([1.0, 1.0]),
            np.array([0.20, 0.20]),
            np.array([1e-305, 0.05]),
            tol=1e-4,
            use_analytic_short_circuit=True,
            parallel=False,
            return_stats=True,
        )
        self.assertTrue(np.all(np.isfinite(p_rq)))
        self.assertTrue(np.all(p_rq >= 0.0))

    def test_degenerate_t_zero_and_sigma_zero_including_interior_optimum(self):
        # T == 0.0 rows
        cp0 = np.array([1, 1, -1, -1], dtype=np.int8)
        S0 = np.array([110.0, 90.0, 90.0, 110.0])
        K0 = np.array([100.0, 100.0, 100.0, 100.0])
        for ex in ("american", "european"):
            p0, st0 = v10.price_batch_adaptive_lr_richardson(
                cp0, S0, K0, 0.05, 0.0, 0.20, 0.02, exercise=ex, return_stats=True
            )
            np.testing.assert_array_equal(p0, np.array([10.0, 0.0, 10.0, 0.0]))
            self.assertTrue(np.all(st0["n_used"] == 0))
            self.assertTrue(np.all(st0["stop_reason"] == REASON_DEGENERATE))

        # sigma == 0.0 including American interior early-exercise optimum t* in (0, T):
        # Call with S=100, K=90, r=0.02, q=0.05, T=10 -> t* = log((0.02*90)/(0.05*100)) / (-0.03) > 0
        # Wait: log(1.8/5.0) / (-0.03) = -1.02165 / -0.03 = 34.05 > 10. Pick r=0.03, q=0.05, S=100, K=120, T=15:
        # ratio = (0.03*120)/(0.05*100) = 0.72 -> t* = log(0.72)/(-0.02) = 16.42.
        # Pick r=0.04, q=0.06, S=100, K=120, T=15 -> ratio = 4.8/6.0 = 0.8 -> t* = log(0.8)/(-0.02) = 11.157 in (0, 15)!
        # Check American call at t*=11.157 vs t=0 and t=15:
        # Actually for call f(t) = S*e^{-qt} - K*e^{-rt}: f''(t*) has sign -(q-r)*q*S*e^{-qt*} < 0 when q > r?
        # Wait: f'(t) = -q S e^{-qt} + r K e^{-rt} = 0 => e^{(r-q)t} = (qS)/(rK).
        # Let's check: when r > q > 0 and K > S, f'(0) = rK - qS > 0, and for large t, f(t) -> 0 from above!
        # Let S=100, K=105, r=0.08, q=0.02, T=10: ratio = (r*K)/(q*S) = 8.4/2.0 = 4.2, t* = log(4.2)/(0.06) = 23.9.
        # Let S=100, K=105, r=0.06, q=0.05, T=20: ratio = 6.3/5.0 = 1.26, t* = log(1.26)/0.01 = 23.1.
        # Let S=100, K=101, r=0.08, q=0.06, T=20: ratio = 8.08/6.0 = 1.3467, t* = log(1.3467)/0.02 = 14.88 in (0, 20)!
        S_opt, K_opt, r_opt, q_opt, T_opt = 100.0, 101.0, 0.08, 0.06, 20.0
        t_star = math.log((r_opt * K_opt) / (q_opt * S_opt)) / (r_opt - q_opt)
        self.assertGreater(t_star, 0.0)
        self.assertLess(t_star, T_opt)
        f_tstar = S_opt * math.exp(-q_opt * t_star) - K_opt * math.exp(-r_opt * t_star)
        f_0 = max(S_opt - K_opt, 0.0)
        f_T = max(S_opt * math.exp(-q_opt * T_opt) - K_opt * math.exp(-r_opt * T_opt), 0.0)
        self.assertGreater(f_tstar, max(f_0, f_T) + 0.1)

        p_opt, st_opt = v10.price_batch_adaptive_lr_richardson(
            [1], [S_opt], [K_opt], [r_opt], [T_opt], [0.0], [q_opt],
            exercise="american", return_stats=True,
        )
        p_v09_opt = v09.price_batch_parallel_lr_richardson(
            [1], [S_opt], [K_opt], [r_opt], [T_opt], [0.0], [q_opt],
            nsteps=31, exercise="american", parallel=False,
        )
        self.assertEqual(int(st_opt["n_used"][0]), 0)
        self.assertEqual(int(st_opt["stop_reason"][0]), REASON_DEGENERATE)
        self.assertAlmostEqual(float(p_opt[0]), f_tstar, delta=1e-12)
        self.assertEqual(float(p_opt[0]), float(p_v09_opt[0]))

    def test_rate_and_yield_regimes(self):
        regimes = [
            (0.05, -0.02),
            (-0.02, 0.05),
            (-0.02, -0.03),
            (0.00, 0.00),
            (0.04, 0.00),
            (0.00, 0.04),
            (0.04, 0.04),
        ]
        for r_i, q_i in regimes:
            for cp_i in (1, -1):
                p_v10 = v10.price_single_adaptive_lr_richardson(
                    cp_i, 100.0, 100.0, r_i, 1.0, 0.25, q_i, tol=1e-4, exercise="american"
                )
                p_v09 = v09.price_batch_parallel_lr_richardson(
                    [cp_i], [100.0], [100.0], [r_i], [1.0], [0.25], [q_i],
                    nsteps=511, exercise="american", parallel=False,
                )[0]
                self.assertTrue(math.isfinite(p_v10))
                self.assertGreaterEqual(p_v10, max(cp_i * (100.0 - 100.0), 0.0) - 1e-10)
                self.assertAlmostEqual(
                    p_v10,
                    float(p_v09),
                    delta=5e-4,
                    msg=f"Mismatch for cp={cp_i}, r={r_i}, q={q_i}",
                )

    def test_invalid_and_nonfinite_rows_isolated(self):
        valid_row = (1, 100.0, 100.0, 0.05, 1.0, 0.20, 0.02)
        bad_rows = [
            (1, float("nan"), 100.0, 0.05, 1.0, 0.20, 0.02),
            (1, 100.0, float("nan"), 0.05, 1.0, 0.20, 0.02),
            (1, 100.0, 100.0, float("nan"), 1.0, 0.20, 0.02),
            (1, 100.0, 100.0, 0.05, float("nan"), 0.20, 0.02),
            (1, 100.0, 100.0, 0.05, 1.0, float("nan"), 0.02),
            (1, 100.0, 100.0, 0.05, 1.0, 0.20, float("nan")),
            (-1, float("inf"), 100.0, 0.05, 1.0, 0.20, 0.02),
            (-1, 100.0, float("-inf"), 0.05, 1.0, 0.20, 0.02),
            (-1, 0.0, 100.0, 0.05, 1.0, 0.20, 0.02),
            (-1, -10.0, 100.0, 0.05, 1.0, 0.20, 0.02),
            (1, 100.0, 0.0, 0.05, 1.0, 0.20, 0.02),
            (1, 100.0, -5.0, 0.05, 1.0, 0.20, 0.02),
            (1, 100.0, 100.0, 0.05, -0.1, 0.20, 0.02),
            (1, 100.0, 100.0, 0.05, 1.0, -0.2, 0.02),
        ]
        # Interleave valid and bad rows
        rows = []
        valid_positions = []
        bad_positions = []
        for idx, brow in enumerate(bad_rows):
            valid_positions.append(len(rows))
            rows.append(valid_row)
            bad_positions.append(len(rows))
            rows.append(brow)

        cp = np.array([x[0] for x in rows], dtype=np.int8)
        S = np.array([x[1] for x in rows], dtype=np.float64)
        K = np.array([x[2] for x in rows], dtype=np.float64)
        r = np.array([x[3] for x in rows], dtype=np.float64)
        T = np.array([x[4] for x in rows], dtype=np.float64)
        sig = np.array([x[5] for x in rows], dtype=np.float64)
        q = np.array([x[6] for x in rows], dtype=np.float64)

        solo_valid = v10.price_single_adaptive_lr_richardson(*valid_row, tol=1e-4)

        for sort_by_cost in (True, False):
            for parallel in (True, False):
                p, st = v10.price_batch_adaptive_lr_richardson(
                    cp, S, K, r, T, sig, q,
                    tol=1e-4,
                    sort_by_cost=sort_by_cost,
                    parallel=parallel,
                    num_threads=4,
                    return_stats=True,
                )
                for pos in bad_positions:
                    self.assertTrue(math.isnan(p[pos]))
                    self.assertEqual(int(st["n_used"][pos]), 0)
                    self.assertEqual(int(st["stop_reason"][pos]), REASON_INVALID)
                for pos in valid_positions:
                    self.assertEqual(float(p[pos]), solo_valid)

    def test_telemetry_empty_all_short_circuit_and_non_mersenne_nmax(self):
        # 1. Empty batch (n == 0)
        empty_cp = np.empty(0, dtype=np.int8)
        empty_f = np.empty(0, dtype=np.float64)
        p_empty = v10.price_batch_adaptive_lr_richardson(
            empty_cp, empty_f, empty_f, 0.05, 1.0, 0.2, 0.01, return_stats=False
        )
        self.assertEqual(p_empty.shape, (0,))
        self.assertEqual(p_empty.dtype, np.float64)

        p_empty2, st_empty = v10.price_batch_adaptive_lr_richardson(
            empty_cp, empty_f, empty_f, 0.05, 1.0, 0.2, 0.01, return_stats=True
        )
        self.assertEqual(p_empty2.shape, (0,))
        for k in EXPECTED_STATS_KEYS:
            self.assertIn(k, st_empty)
        self.assertEqual(st_empty["n_used"].shape, (0,))
        self.assertEqual(st_empty["n_used"].dtype, np.int32)
        self.assertEqual(st_empty["stop_reason"].shape, (0,))
        self.assertEqual(st_empty["stop_reason"].dtype, np.int8)
        self.assertEqual(st_empty["n_used_histogram"], {})
        self.assertEqual(set(st_empty["reason_counts"].keys()), set(EXPECTED_REASON_KEYS))
        self.assertTrue(all(v == 0 for v in st_empty["reason_counts"].values()))
        self.assertEqual(st_empty["mean_n_used"], 0.0)
        self.assertEqual(st_empty["mean_n_tree"], 0.0)
        self.assertEqual(st_empty["total_work_units"], 0.0)
        self.assertEqual(st_empty["effective_n"], 0.0)
        self.assertEqual(st_empty["n_hit_nmax"], 0)
        self.assertEqual(st_empty["n_pp_plateau_fallbacks"], 0)

        # 2. 100% short-circuited European / Merton batch (n_tree == 0)
        n_eu = 10
        p_eu, st_eu = v10.price_batch_adaptive_lr_richardson(
            np.ones(n_eu, dtype=np.int8),
            np.linspace(90.0, 110.0, n_eu),
            100.0,
            0.05,
            1.0,
            0.20,
            0.00,
            exercise="american",
            return_stats=True,
        )
        self.assertTrue(np.all(np.isfinite(p_eu)))
        self.assertEqual(st_eu["n_used_histogram"], {0: n_eu})
        self.assertEqual(st_eu["reason_counts"]["merton_bs"], n_eu)
        self.assertEqual(sum(st_eu["reason_counts"].values()), n_eu)
        self.assertEqual(st_eu["mean_n_used"], 0.0)
        self.assertEqual(st_eu["mean_n_tree"], 0.0)
        self.assertEqual(st_eu["total_work_units"], 0.0)
        self.assertEqual(st_eu["effective_n"], 0.0)
        self.assertEqual(st_eu["n_hit_nmax"], 0)

        # 3. Non-Mersenne n_max = 101 with n_min = 7: ladder is 7 -> 15 -> 31 -> 63 -> 101
        n_nm = 5
        expected_work_per_opt = 7**2 + 15**2 + 31**2 + 63**2 + 101**2
        p_nm, st_nm = v10.price_batch_adaptive_lr_richardson(
            np.full(n_nm, -1, dtype=np.int8),
            np.linspace(95.0, 105.0, n_nm),
            100.0,
            0.05,
            1.0,
            0.25,
            0.02,
            tol=1e-15,
            n_min=7,
            n_max=101,
            use_analytic_short_circuit=False,
            parallel=False,
            return_stats=True,
        )
        self.assertTrue(np.all(np.isfinite(p_nm)))
        self.assertTrue(np.all(st_nm["n_used"] == 101))
        self.assertTrue(np.all(st_nm["stop_reason"] == REASON_HIT_NMAX))
        self.assertEqual(st_nm["n_hit_nmax"], n_nm)
        self.assertEqual(st_nm["n_used_histogram"], {101: n_nm})
        self.assertEqual(st_nm["mean_n_used"], 101.0)
        self.assertEqual(st_nm["mean_n_tree"], 101.0)
        self.assertAlmostEqual(
            st_nm["total_work_units"], float(n_nm * expected_work_per_opt), delta=1e-6
        )
        self.assertAlmostEqual(
            st_nm["effective_n"],
            math.sqrt(expected_work_per_opt / 1.25),
            delta=1e-9,
        )

    def test_shapes_broadcasting_and_input_validation(self):
        # All scalars -> length-1 array
        p1 = v10.price_batch_adaptive_lr_richardson(1, 100.0, 100.0, 0.05, 1.0, 0.2, 0.02)
        self.assertEqual(p1.shape, (1,))
        self.assertEqual(p1.dtype, np.float64)

        # Length-1 array + length-4 array broadcasting
        p4 = v10.price_batch_adaptive_lr_richardson(
            [1], [95.0, 100.0, 105.0, 110.0], 100.0, [0.05], 1.0, 0.2, 0.02
        )
        self.assertEqual(p4.shape, (4,))
        self.assertTrue(np.all(np.isfinite(p4)))

        # Mismatched lengths -> ValueError
        with self.assertRaises(ValueError):
            v10.price_batch_adaptive_lr_richardson(
                [1, -1], [100.0, 105.0, 110.0], 100.0, 0.05, 1.0, 0.2, 0.02
            )
        # Empty + non-unit length -> ValueError
        with self.assertRaises(ValueError):
            v10.price_batch_adaptive_lr_richardson(
                [], [100.0, 105.0], 100.0, 0.05, 1.0, 0.2, 0.02
            )
        # 2D input -> ValueError
        with self.assertRaises(ValueError):
            v10.price_batch_adaptive_lr_richardson(
                1, np.ones((2, 2)) * 100.0, 100.0, 0.05, 1.0, 0.2, 0.02
            )

        # Invalid callput (including bool / np.bool_) rejected in BOTH batch and scalar
        for bad_cp in (0, 2, -2, True, False, np.bool_(True), np.bool_(False)):
            with self.assertRaises(ValueError, msg=f"Batch accepted callput={bad_cp!r}"):
                v10.price_batch_adaptive_lr_richardson(
                    bad_cp, 100.0, 100.0, 0.05, 1.0, 0.2, 0.02
                )
            with self.assertRaises(ValueError, msg=f"Scalar accepted callput={bad_cp!r}"):
                v10.price_single_adaptive_lr_richardson(
                    bad_cp, 100.0, 100.0, 0.05, 1.0, 0.2, 0.02
                )
        with self.assertRaises(ValueError):
            v10.price_batch_adaptive_lr_richardson(
                np.array([True, False]), [100.0, 100.0], 100.0, 0.05, 1.0, 0.2, 0.02
            )

        # Invalid shared parameters in BOTH batch and scalar entry points
        bad_kwargs_list = [
            dict(n_min=6),
            dict(n_min=1),
            dict(n_min=0),
            dict(n_min=-3),
            dict(n_max=100),
            dict(n_min=7, n_max=13),
            dict(n_min=7, n_max=7),
            dict(n_max=65537),
            dict(tol=0.0),
            dict(tol=-1e-4),
            dict(tol=float("nan")),
            dict(tol=float("inf")),
            dict(l2_n_ref=0.0),
            dict(l2_n_ref=-10.0),
            dict(l2_n_ref=float("nan")),
            dict(l2_n_ref=float("inf")),
            dict(kappa_dv=-0.1),
            dict(kappa_dv=float("nan")),
            dict(kappa_dv=float("inf")),
            dict(exercise="bermudan"),
            dict(tol_mode="l1"),
        ]
        for kw in bad_kwargs_list:
            with self.assertRaises(ValueError, msg=f"Batch accepted {kw}"):
                v10.price_batch_adaptive_lr_richardson(
                    1, 100.0, 100.0, 0.05, 1.0, 0.2, 0.02, **kw
                )
            with self.assertRaises(ValueError, msg=f"Scalar accepted {kw}"):
                v10.price_single_adaptive_lr_richardson(
                    1, 100.0, 100.0, 0.05, 1.0, 0.2, 0.02, **kw
                )

        # Batch-only invalid parameters
        for kw in (
            dict(schedule="auto"),
            dict(chunksize=0),
            dict(chunksize=-1),
            dict(num_threads=-1),
        ):
            with self.assertRaises(ValueError, msg=f"Batch accepted {kw}"):
                v10.price_batch_adaptive_lr_richardson(
                    1, 100.0, 100.0, 0.05, 1.0, 0.2, 0.02, **kw
                )


class TestSPYChainsAccuracyAndMonotonicity(unittest.TestCase):
    """Verify no-arbitrage bounds, tolerance monotonicity, and RMSE targets on SPY chains."""

    @classmethod
    def setUpClass(cls):
        cls.chains = _load_chains()

    def _assert_no_arbitrage(self, cp, S, K, prices):
        self.assertTrue(np.all(np.isfinite(prices)))
        intr = np.maximum(cp * (S - K), 0.0)
        upper = np.where(cp > 0, S, K)
        self.assertTrue(np.all(prices >= intr - 1e-9))
        self.assertTrue(np.all(prices <= upper + 1e-9))

    def test_stratified_100_chains_no_arbitrage_and_monotonicity(self):
        for key, ref_key in (("strat", "strat_ref"), ("strat_hdiv", "strat_hdiv_ref")):
            cp, S, K, r, T, sig, q = self.chains[key]
            ref = self.chains[ref_key]
            for tol_mode in ("l2", "uniform"):
                rmses = []
                mean_ns = []
                for tol in (1e-2, 1e-3, 1e-4):
                    p, st = v10.price_batch_adaptive_lr_richardson(
                        cp, S, K, r, T, sig, q,
                        tol=tol,
                        tol_mode=tol_mode,
                        num_threads=8,
                        return_stats=True,
                    )
                    self._assert_no_arbitrage(cp, S, K, p)
                    self.assertEqual(sum(st["n_used_histogram"].values()), len(cp))
                    self.assertEqual(sum(st["reason_counts"].values()), len(cp))
                    rmses.append(float(np.sqrt(np.mean((p - ref) ** 2))))
                    mean_ns.append(st["mean_n_used"])
                self.assertLess(
                    rmses[1],
                    rmses[0],
                    f"{key} ({tol_mode}) RMSE did not drop from 1e-2 to 1e-3: {rmses}",
                )
                self.assertLess(
                    rmses[2],
                    rmses[1],
                    f"{key} ({tol_mode}) RMSE did not drop from 1e-3 to 1e-4: {rmses}",
                )
                self.assertGreaterEqual(mean_ns[1], mean_ns[0])
                self.assertGreaterEqual(mean_ns[2], mean_ns[1])

    def test_full_spy_chains_accuracy_and_monotonicity(self):
        expected_pp_fb = {"base": 3, "hdiv": 0}
        for key, ref_key in (("base", "base_ref"), ("hdiv", "hdiv_ref")):
            cp, S, K, r, T, sig, q = self.chains[key]
            ref = self.chains[ref_key]
            rmses = []
            last_stats = None
            for tol in (1e-2, 1e-3, 1e-4):
                p, st = v10.price_batch_adaptive_lr_richardson(
                    cp, S, K, r, T, sig, q,
                    tol=tol,
                    tol_mode="l2",
                    num_threads=12,
                    return_stats=True,
                )
                self._assert_no_arbitrage(cp, S, K, p)
                self.assertEqual(sum(st["n_used_histogram"].values()), len(cp))
                self.assertEqual(sum(st["reason_counts"].values()), len(cp))
                rmses.append(float(np.sqrt(np.mean((p - ref) ** 2))))
                last_stats = st

            self.assertLess(rmses[1], rmses[0], f"{key} RMSEs: {rmses}")
            self.assertLess(rmses[2], rmses[1], f"{key} RMSEs: {rmses}")
            self.assertLessEqual(
                rmses[2],
                1.1e-4,
                f"Full SPY {key} RMSE at tol=1e-4 exceeded 1.1e-4: {rmses[2]:.6e}",
            )
            self.assertEqual(
                last_stats["n_pp_plateau_fallbacks"], expected_pp_fb[key]
            )
            self.assertLess(last_stats["effective_n"], 600.0)


if __name__ == "__main__":
    unittest.main()
