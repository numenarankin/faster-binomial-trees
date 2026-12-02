"""Unit tests for Step 8: v08_batch_shared_lattice and v09_batch_parallel_lr."""

import importlib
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

import v01_crr_pure_python
import v08_batch_shared_lattice as v08
import v09_batch_parallel_lr as v09


def _bs_price(callput: int, S: float, K: float, r: float, T: float, sigma: float, q: float) -> float:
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


def _make_flat_vol_df(df: pd.DataFrame) -> pd.DataFrame:
    """Create an in-memory flat-vol chain collapsing each expiry slice to a single sigma."""
    flat = df.copy()
    group_cols = ["quote_date", "S", "T", "r", "q"]
    for _, idx in flat.groupby(group_cols, sort=False).groups.items():
        sub = flat.loc[idx]
        atm_dist = np.abs(sub["K"].to_numpy() - sub["S"].to_numpy())
        min_dist = np.min(atm_dist)
        atm_sigmas = sub.loc[atm_dist <= min_dist + 5.0, "sigma"].to_numpy()
        flat.loc[idx, "sigma"] = float(np.median(atm_sigmas))
    return flat


_CHAIN_CACHE = {}


def _load_chains():
    if not _CHAIN_CACHE:
        base_df = pd.read_parquet(DATA_DIR / "benchmark_chain.parquet")
        hdiv_df = pd.read_parquet(DATA_DIR / "benchmark_chain_high_div.parquet")
        strat_df = pd.read_parquet(DATA_DIR / "stratified_100_chain.parquet")
        strat_hdiv_df = pd.read_parquet(DATA_DIR / "stratified_100_high_div.parquet")
        flat_df = _make_flat_vol_df(base_df)
        _CHAIN_CACHE["base_df"] = base_df
        _CHAIN_CACHE["hdiv_df"] = hdiv_df
        _CHAIN_CACHE["base"] = _df_to_arrays(base_df)
        _CHAIN_CACHE["hdiv"] = _df_to_arrays(hdiv_df)
        _CHAIN_CACHE["strat"] = _df_to_arrays(strat_df)
        _CHAIN_CACHE["strat_hdiv"] = _df_to_arrays(strat_hdiv_df)
        _CHAIN_CACHE["flat"] = _df_to_arrays(flat_df)
    return _CHAIN_CACHE


class TestUpstreamParity(unittest.TestCase):
    """Exact parity of v08 and v09 against v01 through v07 and unpruned ablations."""

    @classmethod
    def setUpClass(cls):
        cls.chains = _load_chains()

    def test_v08_crr_no_bbs_matches_v01_and_v03(self):
        v03 = importlib.import_module("v03_crr_compiled")
        for key in ("strat", "strat_hdiv"):
            cp, S, K, r, T, sig, q = self.chains[key]
            for nsteps in (50, 100):
                p_v08 = v08.price_batch_shared_lattice(
                    cp, S, K, r, T, sig, q,
                    nsteps=nsteps, exercise="american", tree="crr", use_bbs=False,
                )
                p_v01 = np.asarray(
                    v01_crr_pure_python.price_batch_pure_python(
                        cp, S, K, r, T, sig, q, nsteps=nsteps, exercise="american"
                    ),
                    dtype=np.float64,
                )
                p_v03 = np.asarray(
                    v03.price_batch_compiled(
                        cp, S, K, r, T, sig, q, nsteps=nsteps, exercise="american"
                    ),
                    dtype=np.float64,
                )
                self.assertTrue(np.all(np.isfinite(p_v08)))
                np.testing.assert_allclose(p_v08, p_v01, rtol=1e-12, atol=1e-11)
                np.testing.assert_allclose(p_v08, p_v03, rtol=1e-12, atol=1e-11)

    def test_v08_crr_bbs_matches_v04_and_v07_full_chains(self):
        v04 = importlib.import_module("v04_crr_bbs")
        v07 = importlib.import_module("v07_boundary_pruning")
        for key in ("base", "hdiv"):
            cp, S, K, r, T, sig, q = self.chains[key]
            p_v08 = v08.price_batch_shared_lattice(
                cp, S, K, r, T, sig, q,
                nsteps=100, exercise="american", tree="crr", use_bbs=True,
            )
            p_v04 = np.asarray(
                v04.price_batch_crr_bbs(
                    cp, S, K, r, T, sig, q, nsteps=100, exercise="american"
                ),
                dtype=np.float64,
            )
            p_v07 = np.asarray(
                v07.price_batch_crr_bbs_pruned(
                    cp, S, K, r, T, sig, q, nsteps=100, exercise="american"
                ),
                dtype=np.float64,
            )
            self.assertTrue(np.all(np.isfinite(p_v08)))
            np.testing.assert_allclose(p_v08, p_v04, rtol=1e-12, atol=1e-11)
            np.testing.assert_allclose(p_v08, p_v07, rtol=1e-12, atol=1e-11)
            for row_idx in (5429, 7860):
                np.testing.assert_allclose(p_v08[row_idx], p_v07[row_idx], rtol=1e-12, atol=1e-11)

    def test_v08_tian_matches_v05_and_v07_full_chains(self):
        v05 = importlib.import_module("v05_tian")
        v07 = importlib.import_module("v07_boundary_pruning")
        for key in ("base", "hdiv"):
            cp, S, K, r, T, sig, q = self.chains[key]
            for use_bbs in (False, True):
                p_v08 = v08.price_batch_shared_lattice(
                    cp, S, K, r, T, sig, q,
                    nsteps=100, exercise="american", tree="tian", use_bbs=use_bbs,
                )
                if use_bbs:
                    p_v05 = np.asarray(
                        v05.price_batch_tian_bbs(
                            cp, S, K, r, T, sig, q, nsteps=100, exercise="american"
                        ),
                        dtype=np.float64,
                    )
                else:
                    p_v05 = np.asarray(
                        v05.price_batch_tian(
                            cp, S, K, r, T, sig, q, nsteps=100, exercise="american"
                        ),
                        dtype=np.float64,
                    )
                p_v07 = np.asarray(
                    v07.price_batch_tian_pruned(
                        cp, S, K, r, T, sig, q, nsteps=100, exercise="american", use_bbs=use_bbs
                    ),
                    dtype=np.float64,
                )
                self.assertTrue(np.all(np.isfinite(p_v08)))
                np.testing.assert_allclose(p_v08, p_v05, rtol=1e-12, atol=1e-11)
                np.testing.assert_allclose(p_v08, p_v07, rtol=1e-12, atol=1e-11)

    def test_v09_defaults_to_plain_lr_no_bbs(self):
        cp = np.array([1, -1, 1, -1], dtype=np.int8)
        S = np.array([100.0, 100.0, 100.0, 100.0], dtype=np.float64)
        K = np.array([100.0, 100.0, 95.0, 105.0], dtype=np.float64)
        r = np.full(4, 0.045, dtype=np.float64)
        T = np.full(4, 1.0, dtype=np.float64)
        sig = np.full(4, 0.22, dtype=np.float64)
        q = np.full(4, 0.013, dtype=np.float64)

        p_default = v09.price_batch_parallel_lr(cp, S, K, r, T, sig, q, nsteps=51, exercise="american")
        p_plain = v09.price_batch_parallel_lr(
            cp, S, K, r, T, sig, q, nsteps=51, exercise="american", use_bbs=False
        )
        p_bbs = v09.price_batch_parallel_lr(
            cp, S, K, r, T, sig, q, nsteps=51, exercise="american", use_bbs=True
        )
        self.assertTrue(np.array_equal(p_default, p_plain))
        self.assertFalse(np.array_equal(p_default, p_bbs))

        # On ATM European options, plain LR (default) must have strictly lower error than LR + BBS.
        eu_default = v09.price_batch_parallel_lr([1], [100.0], [100.0], [0.05], [1.0], [0.20], [0.0], nsteps=51, exercise="european")
        eu_bbs = v09.price_batch_parallel_lr([1], [100.0], [100.0], [0.05], [1.0], [0.20], [0.0], nsteps=51, exercise="european", use_bbs=True)
        bs_atm = _bs_price(1, 100.0, 100.0, 0.05, 1.0, 0.20, 0.0)
        self.assertLess(abs(float(eu_default[0]) - bs_atm), abs(float(eu_bbs[0]) - bs_atm))

    def test_v09_lr_matches_v06_v07_and_unpruned_full_chains(self):
        v06 = importlib.import_module("v06_leisen_reimer_bbs")
        v07 = importlib.import_module("v07_boundary_pruning")
        for key in ("base", "hdiv"):
            cp, S, K, r, T, sig, q = self.chains[key]

            # 1. Plain LR (default use_bbs=False) across all 8,169 rows (0 CRR/Tian fallbacks on SPY).
            p_v09_plain = v09.price_batch_parallel_lr(
                cp, S, K, r, T, sig, q, nsteps=51, exercise="american", use_boundary=True,
            )
            p_v09_plain_unpruned = v09.price_batch_parallel_lr(
                cp, S, K, r, T, sig, q, nsteps=51, exercise="american", use_bbs=False, use_boundary=False,
            )
            p_v06_plain = np.asarray(
                v06.price_batch_lr(cp, S, K, r, T, sig, q, nsteps=51, exercise="american", use_bbs=False),
                dtype=np.float64,
            )
            p_v07_plain = np.asarray(
                v07.price_batch_lr_pruned(cp, S, K, r, T, sig, q, nsteps=51, exercise="american", use_bbs=False),
                dtype=np.float64,
            )
            self.assertTrue(np.all(np.isfinite(p_v09_plain)))
            np.testing.assert_allclose(p_v09_plain, p_v09_plain_unpruned, rtol=1e-13, atol=1e-12)
            np.testing.assert_allclose(p_v09_plain, p_v06_plain, rtol=1e-12, atol=1e-11)
            np.testing.assert_allclose(p_v09_plain, p_v07_plain, rtol=1e-12, atol=1e-11)

            # 2. LR + BBS optional ablation (use_bbs=True).
            p_v09_bbs = v09.price_batch_parallel_lr(
                cp, S, K, r, T, sig, q, nsteps=51, exercise="american", use_bbs=True, use_boundary=True,
            )
            p_v09_bbs_unpruned = v09.price_batch_parallel_lr(
                cp, S, K, r, T, sig, q, nsteps=51, exercise="american", use_bbs=True, use_boundary=False,
            )
            p_v06_bbs = np.asarray(
                v06.price_batch_lr_bbs(cp, S, K, r, T, sig, q, nsteps=51, exercise="american"),
                dtype=np.float64,
            )
            p_v07_bbs = np.asarray(
                v07.price_batch_lr_bbs_pruned(cp, S, K, r, T, sig, q, nsteps=51, exercise="american"),
                dtype=np.float64,
            )
            self.assertTrue(np.all(np.isfinite(p_v09_bbs)))
            np.testing.assert_allclose(p_v09_bbs, p_v09_bbs_unpruned, rtol=1e-13, atol=1e-12)
            np.testing.assert_allclose(p_v09_bbs, p_v06_bbs, rtol=1e-12, atol=1e-11)
            np.testing.assert_allclose(p_v09_bbs, p_v07_bbs, rtol=1e-12, atol=1e-11)

            # 3. LR + Richardson at both N=51 (N%4==3, N_half=25) and N=101 (N%4==1, N_half=49).
            for nsteps in (51, 101):
                for ex in ("american", "european"):
                    p_v09_rich = v09.price_batch_parallel_lr_richardson(
                        cp, S, K, r, T, sig, q, nsteps=nsteps, exercise=ex, use_boundary=True,
                    )
                    p_v06_rich = np.asarray(
                        v06.price_batch_lr_richardson(cp, S, K, r, T, sig, q, nsteps=nsteps, exercise=ex),
                        dtype=np.float64,
                    )
                    p_v07_rich = np.asarray(
                        v07.price_batch_lr_richardson_pruned(cp, S, K, r, T, sig, q, nsteps=nsteps, exercise=ex),
                        dtype=np.float64,
                    )
                    self.assertTrue(np.all(np.isfinite(p_v09_rich)))
                    np.testing.assert_allclose(p_v09_rich, p_v06_rich, rtol=1e-12, atol=1e-11)
                    np.testing.assert_allclose(p_v09_rich, p_v07_rich, rtol=1e-12, atol=1e-11)

            # Explicitly check extreme SPY rows (moderate-alpha, mixed-tier, deep-ITM Tier-3).
            for row_idx in (933, 940, 5429, 7860):
                np.testing.assert_allclose(p_v09_plain[row_idx], p_v06_plain[row_idx], rtol=1e-12, atol=1e-11)
                np.testing.assert_allclose(p_v09_bbs[row_idx], p_v06_bbs[row_idx], rtol=1e-12, atol=1e-11)

    def test_v08_cross_strike_and_boundary_ablation_full_chains(self):
        for key in ("base", "hdiv"):
            cp, S, K, r, T, sig, q = self.chains[key]
            for tree in ("crr", "tian"):
                for use_bbs in (False, True):
                    p_full = v08.price_batch_shared_lattice(
                        cp, S, K, r, T, sig, q,
                        nsteps=100, exercise="american", tree=tree,
                        use_bbs=use_bbs, use_cross_strike=True, use_boundary=True,
                    )
                    p_no_cross = v08.price_batch_shared_lattice(
                        cp, S, K, r, T, sig, q,
                        nsteps=100, exercise="american", tree=tree,
                        use_bbs=use_bbs, use_cross_strike=False, use_boundary=True,
                    )
                    p_unpruned = v08.price_batch_shared_lattice(
                        cp, S, K, r, T, sig, q,
                        nsteps=100, exercise="american", tree=tree,
                        use_bbs=use_bbs, use_cross_strike=False, use_boundary=False,
                    )
                    self.assertTrue(np.all(np.isfinite(p_full)))
                    np.testing.assert_allclose(p_full, p_no_cross, rtol=1e-13, atol=1e-12)
                    np.testing.assert_allclose(p_full, p_unpruned, rtol=1e-13, atol=1e-12)

    def test_v09_price_single_lr_matches_batch_bit_exact(self):
        cases = [
            (1, 100.0, 95.0, 0.045, 0.5, 0.22, 0.013, 51, "american", True, True),
            (-1, 100.0, 105.0, 0.045, 0.5, 0.22, 0.013, 51, "american", True, True),
            (1, 689.17, 430.0, 0.045, 2.112329, 0.01488, 0.05, 51, "american", True, True),
            (-1, 100.0, 100.0, 0.045, 1.0, 0.25, 0.05, 51, "european", True, False),
            (1, 100.0, 90.0, 0.05, 1.0, 0.20, 0.02, 51, "american", False, True),
            (-1, 100.0, 110.0, 0.05, 0.0, 0.20, 0.02, 51, "american", True, True),
            (1, 100.0, 100.0, 0.05, 50.0, 0.0, 0.04, 51, "american", True, True),
        ]
        for cp, S, K, r, T, sig, q, nsteps, ex, use_bbs, use_boundary in cases:
            scalar = v09.price_single_lr(
                cp, S, K, r, T, sig, q=q, nsteps=nsteps,
                exercise=ex, use_bbs=use_bbs, use_boundary=use_boundary,
            )
            batch = v09.price_batch_parallel_lr(
                [cp], [S], [K], [r], [T], [sig], [q], nsteps=nsteps,
                exercise=ex, use_bbs=use_bbs, use_boundary=use_boundary, parallel=False,
            )
            self.assertIsInstance(scalar, float)
            self.assertEqual(scalar, float(batch[0]))


class TestParallelAndScheduleInvariance(unittest.TestCase):
    """Bit-for-bit invariance across serial/parallel, thread counts, and schedules."""

    @classmethod
    def setUpClass(cls):
        cls.chains = _load_chains()

    def test_v08_serial_vs_parallel_bit_exact_smile_and_flat_vol(self):
        batch_sizes = (1, 2, 10, 50, 100, 1000, 8169)
        thread_counts = (1, 2, 4, 8, 22)
        for dataset_key in ("base", "flat"):
            cp, S, K, r, T, sig, q = self.chains[dataset_key]
            for tree in ("crr", "tian"):
                for n in batch_sizes:
                    ref = v08.price_batch_shared_lattice(
                        cp[:n], S[:n], K[:n], r[:n], T[:n], sig[:n], q[:n],
                        nsteps=50, exercise="american", tree=tree, parallel=False,
                    )
                    for nt in thread_counts:
                        got = v08.price_batch_shared_lattice(
                            cp[:n], S[:n], K[:n], r[:n], T[:n], sig[:n], q[:n],
                            nsteps=50, exercise="american", tree=tree,
                            parallel=True, num_threads=nt,
                        )
                        self.assertTrue(
                            np.array_equal(ref, got),
                            f"v08 bit-exact mismatch dataset={dataset_key} tree={tree} n={n} nt={nt} "
                            f"max_diff={np.max(np.abs(ref - got))}",
                        )

    def test_v09_serial_vs_parallel_bit_exact(self):
        cp, S, K, r, T, sig, q = self.chains["base"]
        batch_sizes = (1, 2, 10, 50, 100, 1000, 8169)
        thread_counts = (1, 2, 4, 8, 22)
        for use_bbs in (False, True):
            for n in batch_sizes:
                ref = v09.price_batch_parallel_lr(
                    cp[:n], S[:n], K[:n], r[:n], T[:n], sig[:n], q[:n],
                    nsteps=51, exercise="american", use_bbs=use_bbs, parallel=False,
                )
                for nt in thread_counts:
                    got = v09.price_batch_parallel_lr(
                        cp[:n], S[:n], K[:n], r[:n], T[:n], sig[:n], q[:n],
                        nsteps=51, exercise="american", use_bbs=use_bbs,
                        parallel=True, num_threads=nt,
                    )
                    self.assertTrue(
                        np.array_equal(ref, got),
                        f"v09 bit-exact mismatch use_bbs={use_bbs} n={n} nt={nt} "
                        f"max_diff={np.max(np.abs(ref - got))}",
                    )

    def test_v09_schedule_invariance_bit_exact(self):
        cp, S, K, r, T, sig, q = self.chains["base"]
        for use_bbs in (False, True):
            guided = v09.price_batch_parallel_lr(
                cp, S, K, r, T, sig, q, nsteps=51, use_bbs=use_bbs,
                parallel=True, num_threads=8, schedule="guided",
            )
            dynamic = v09.price_batch_parallel_lr(
                cp, S, K, r, T, sig, q, nsteps=51, use_bbs=use_bbs,
                parallel=True, num_threads=8, schedule="dynamic",
            )
            static = v09.price_batch_parallel_lr(
                cp, S, K, r, T, sig, q, nsteps=51, use_bbs=use_bbs,
                parallel=True, num_threads=8, schedule="static",
            )
            self.assertTrue(np.array_equal(guided, dynamic))
            self.assertTrue(np.array_equal(guided, static))

    def test_v09_richardson_serial_vs_parallel_and_schedule_bit_exact(self):
        cp, S, K, r, T, sig, q = self.chains["base"]
        batch_sizes = (1, 2, 10, 50, 100, 1000, 8169)
        thread_counts = (1, 2, 4, 8, 22)
        for n in batch_sizes:
            ref = v09.price_batch_parallel_lr_richardson(
                cp[:n], S[:n], K[:n], r[:n], T[:n], sig[:n], q[:n],
                nsteps=51, exercise="american", parallel=False,
            )
            for nt in thread_counts:
                got = v09.price_batch_parallel_lr_richardson(
                    cp[:n], S[:n], K[:n], r[:n], T[:n], sig[:n], q[:n],
                    nsteps=51, exercise="american", parallel=True, num_threads=nt,
                )
                self.assertTrue(
                    np.array_equal(ref, got),
                    f"v09 richardson bit-exact mismatch n={n} nt={nt} "
                    f"max_diff={np.max(np.abs(ref - got))}",
                )

        guided = v09.price_batch_parallel_lr_richardson(
            cp, S, K, r, T, sig, q, nsteps=51, parallel=True, num_threads=8, schedule="guided"
        )
        dynamic = v09.price_batch_parallel_lr_richardson(
            cp, S, K, r, T, sig, q, nsteps=51, parallel=True, num_threads=8, schedule="dynamic"
        )
        static = v09.price_batch_parallel_lr_richardson(
            cp, S, K, r, T, sig, q, nsteps=51, parallel=True, num_threads=8, schedule="static"
        )
        self.assertTrue(np.array_equal(guided, dynamic))
        self.assertTrue(np.array_equal(guided, static))


class TestPermutationDuplicatesChunkingAndDiagnostics(unittest.TestCase):
    """Input permutation, duplicate strikes, chunk-size invariance, and diagnostic helpers."""

    @classmethod
    def setUpClass(cls):
        cls.chains = _load_chains()

    def test_v08_input_permutation_invariance(self):
        cp, S, K, r, T, sig, q = self.chains["base"]
        n = len(S)
        rng = np.random.default_rng(123)
        perm = rng.permutation(n)
        inv_perm = np.empty(n, dtype=np.intp)
        inv_perm[perm] = np.arange(n)

        for tree in ("crr", "tian"):
            ref = v08.price_batch_shared_lattice(
                cp, S, K, r, T, sig, q, nsteps=50, exercise="american", tree=tree,
            )
            shuf = v08.price_batch_shared_lattice(
                cp[perm], S[perm], K[perm], r[perm], T[perm], sig[perm], q[perm],
                nsteps=50, exercise="american", tree=tree,
            )
            unshuf = shuf[inv_perm]
            np.testing.assert_allclose(ref, unshuf, rtol=1e-13, atol=1e-12)

    def test_v08_duplicate_strikes_invariance(self):
        # Mix adjacent and non-adjacent duplicate strikes in the same (S, T, sigma, r, q) group.
        strikes = np.array(
            [90.0, 95.0, 95.0, 100.0, 105.0, 95.0, 110.0, 100.0, 100.0, 90.0],
            dtype=np.float64,
        )
        cp = np.array([1, 1, 1, 1, 1, 1, 1, 1, 1, 1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1], dtype=np.int8)
        K = np.concatenate([strikes, strikes])
        n = len(K)
        S = np.full(n, 100.0, dtype=np.float64)
        r = np.full(n, 0.045, dtype=np.float64)
        T = np.full(n, 0.75, dtype=np.float64)
        sig = np.full(n, 0.25, dtype=np.float64)
        q = np.full(n, 0.05, dtype=np.float64)

        for tree in ("crr", "tian"):
            with_cross = v08.price_batch_shared_lattice(
                cp, S, K, r, T, sig, q, nsteps=100, tree=tree, use_cross_strike=True,
            )
            no_cross = v08.price_batch_shared_lattice(
                cp, S, K, r, T, sig, q, nsteps=100, tree=tree, use_cross_strike=False,
            )
            self.assertLessEqual(float(np.max(np.abs(with_cross - no_cross))), 1e-12)
            # Identical (callput, K) entries must match each other.
            self.assertAlmostEqual(with_cross[1], with_cross[2], places=12)
            self.assertAlmostEqual(with_cross[1], with_cross[5], places=12)
            self.assertAlmostEqual(with_cross[11], with_cross[12], places=12)
            self.assertAlmostEqual(with_cross[11], with_cross[15], places=12)

    def test_v08_chunk_size_invariance(self):
        # Single (S, T, sigma, r, q) group with 350 contracts (175 calls + 175 puts).
        strikes = np.linspace(50.0, 150.0, 175, dtype=np.float64)
        K = np.concatenate([strikes, strikes])
        cp = np.concatenate([np.ones(175, dtype=np.int8), -np.ones(175, dtype=np.int8)])
        n = len(K)
        S = np.full(n, 100.0, dtype=np.float64)
        r = np.full(n, 0.045, dtype=np.float64)
        T = np.full(n, 1.0, dtype=np.float64)
        sig = np.full(n, 0.22, dtype=np.float64)
        q = np.full(n, 0.05, dtype=np.float64)

        for tree in ("crr", "tian"):
            ref = v08.price_batch_shared_lattice(
                cp, S, K, r, T, sig, q, nsteps=80, tree=tree, max_chunk_size=1,
            )
            for chunk in (8, 32, 512):
                got = v08.price_batch_shared_lattice(
                    cp, S, K, r, T, sig, q, nsteps=80, tree=tree, max_chunk_size=chunk,
                )
                self.assertLessEqual(float(np.max(np.abs(ref - got))), 1e-12)

    def test_v08_analyze_lattice_groups(self):
        cp, S, K, r, T, sig, q = self.chains["base"]
        info = v08.analyze_lattice_groups(cp, S, K, r, T, sig, q, max_chunk_size=32)
        self.assertIsInstance(info, dict)
        self.assertGreater(len(info), 0)
        int_values = {v for v in info.values() if isinstance(v, (int, np.integer))}
        self.assertIn(8169, int_values)
        self.assertIn(2102, int_values)

        cp_f, S_f, K_f, r_f, T_f, sig_f, q_f = self.chains["flat"]
        info_flat = v08.analyze_lattice_groups(cp_f, S_f, K_f, r_f, T_f, sig_f, q_f, max_chunk_size=32)
        self.assertIsInstance(info_flat, dict)
        flat_int_values = {v for v in info_flat.values() if isinstance(v, (int, np.integer))}
        self.assertIn(8169, flat_int_values)
        self.assertIn(55, flat_int_values)

    def test_v09_stabilized_peizer_pratt_zero_spy_fallbacks(self):
        # Stabilized 2-branch Peizer-Pratt (from v06) must yield 0 CRR/Tian fallbacks
        # across all 8,169 contracts of both base and high-div SPY chains.
        for key in ("base", "hdiv"):
            cp, S, K, r, T, sig, q = self.chains[key]
            for nsteps in (21, 51, 101):
                prices = v09.price_batch_parallel_lr(cp, S, K, r, T, sig, q, nsteps=nsteps)
                self.assertTrue(np.all(np.isfinite(prices)))
                if hasattr(v09, "count_lr_fallbacks"):
                    stats = v09.count_lr_fallbacks(cp, S, K, r, T, sig, q, nsteps=nsteps)
                    self.assertIsInstance(stats, dict)
                    for k_name, v_val in stats.items():
                        if isinstance(v_val, (int, np.integer)):
                            self.assertGreaterEqual(int(v_val), 0)
                            if "fallback" in k_name.lower():
                                self.assertEqual(
                                    int(v_val), 0,
                                    f"Expected 0 LR fallbacks on SPY {key} N={nsteps}, got {k_name}={v_val}",
                                )


class TestFinancialPropertiesAndParity(unittest.TestCase):
    """European Black-Scholes convergence, put-call parity, and American arbitrage bounds."""

    @classmethod
    def setUpClass(cls):
        cls.chains = _load_chains()

    def test_european_bs_convergence_and_put_call_parity(self):
        strikes = np.array([80.0, 90.0, 100.0, 110.0, 120.0], dtype=np.float64)
        n = len(strikes)
        S = np.full(n, 100.0, dtype=np.float64)
        r = np.full(n, 0.045, dtype=np.float64)
        T = np.full(n, 0.75, dtype=np.float64)
        sig = np.full(n, 0.22, dtype=np.float64)
        q = np.full(n, 0.025, dtype=np.float64)
        ones = np.ones(n, dtype=np.int8)

        bs_calls = np.array([_bs_price(1, S[i], strikes[i], r[i], T[i], sig[i], q[i]) for i in range(n)])
        bs_puts = np.array([_bs_price(-1, S[i], strikes[i], r[i], T[i], sig[i], q[i]) for i in range(n)])
        rhs = S * np.exp(-q * T) - strikes * np.exp(-r * T)

        # v09 plain LR (default use_bbs=False) at N = 101: O(1/N^2) max |err| < 1e-4, parity <= 1e-10
        lr_calls = v09.price_batch_parallel_lr(
            ones, S, strikes, r, T, sig, q, nsteps=101, exercise="european", use_bbs=False
        )
        lr_puts = v09.price_batch_parallel_lr(
            -ones, S, strikes, r, T, sig, q, nsteps=101, exercise="european", use_bbs=False
        )
        plain_call_err = float(np.max(np.abs(lr_calls - bs_calls)))
        plain_put_err = float(np.max(np.abs(lr_puts - bs_puts)))
        self.assertLess(plain_call_err, 1e-4)
        self.assertLess(plain_put_err, 1e-4)
        self.assertLessEqual(float(np.max(np.abs((lr_calls - lr_puts) - rhs))), 1e-10)

        # v09 LR+BBS optional ablation (use_bbs=True) at N = 101: exact put-call parity <= 1e-10,
        # while BBS breaks Peizer-Pratt step-N cancellation (O(1/N) bias ~ 1.2e-2 > plain LR error).
        lr_bbs_calls = v09.price_batch_parallel_lr(
            ones, S, strikes, r, T, sig, q, nsteps=101, exercise="european", use_bbs=True
        )
        lr_bbs_puts = v09.price_batch_parallel_lr(
            -ones, S, strikes, r, T, sig, q, nsteps=101, exercise="european", use_bbs=True
        )
        bbs_call_err = float(np.max(np.abs(lr_bbs_calls - bs_calls)))
        bbs_put_err = float(np.max(np.abs(lr_bbs_puts - bs_puts)))
        self.assertLess(bbs_call_err, 2e-2)
        self.assertLess(bbs_put_err, 2e-2)
        self.assertGreater(bbs_call_err, plain_call_err)
        self.assertLessEqual(float(np.max(np.abs((lr_bbs_calls - lr_bbs_puts) - rhs))), 1e-10)

        # v09 LR + Richardson at N = 101 (N_half = 49): O(1/N^3) accuracy < 1e-6, parity <= 1e-10
        rich_calls = v09.price_batch_parallel_lr_richardson(
            ones, S, strikes, r, T, sig, q, nsteps=101, exercise="european"
        )
        rich_puts = v09.price_batch_parallel_lr_richardson(
            -ones, S, strikes, r, T, sig, q, nsteps=101, exercise="european"
        )
        self.assertLess(float(np.max(np.abs(rich_calls - bs_calls))), 1e-6)
        self.assertLess(float(np.max(np.abs(rich_puts - bs_puts))), 1e-6)
        self.assertLessEqual(float(np.max(np.abs((rich_calls - rich_puts) - rhs))), 1e-10)

        # v08 CRR+BBS and Tian+BBS: smooth O(1/N) European convergence (~3e-3 at N=200, halves at N=400)
        for tree in ("crr", "tian"):
            c_200 = v08.price_batch_shared_lattice(
                ones, S, strikes, r, T, sig, q, nsteps=200, exercise="european", tree=tree
            )
            p_200 = v08.price_batch_shared_lattice(
                -ones, S, strikes, r, T, sig, q, nsteps=200, exercise="european", tree=tree
            )
            c_400 = v08.price_batch_shared_lattice(
                ones, S, strikes, r, T, sig, q, nsteps=400, exercise="european", tree=tree
            )
            p_400 = v08.price_batch_shared_lattice(
                -ones, S, strikes, r, T, sig, q, nsteps=400, exercise="european", tree=tree
            )
            err_c_200 = float(np.max(np.abs(c_200 - bs_calls)))
            err_p_200 = float(np.max(np.abs(p_200 - bs_puts)))
            err_c_400 = float(np.max(np.abs(c_400 - bs_calls)))
            err_p_400 = float(np.max(np.abs(p_400 - bs_puts)))
            self.assertLess(err_c_200, 5e-3)
            self.assertLess(err_p_200, 5e-3)
            self.assertLess(err_c_400, 0.6 * err_c_200)
            self.assertLess(err_p_400, 0.6 * err_p_200)
            self.assertLessEqual(float(np.max(np.abs((c_200 - p_200) - rhs))), 1e-10)
            self.assertLessEqual(float(np.max(np.abs((c_400 - p_400) - rhs))), 1e-10)

    def test_v09_lr_richardson_canonical_n_half_and_weights(self):
        # Verify canonical N_half = ((N - 2) // 2) | 1 (11->5, 21->9, 51->25, 101->49)
        # and exact generalized Richardson weights for both American and European.
        cp = np.array([1, -1, 1, -1], dtype=np.int8)
        S = np.full(4, 100.0, dtype=np.float64)
        K = np.array([95.0, 105.0, 100.0, 100.0], dtype=np.float64)
        r = np.full(4, 0.045, dtype=np.float64)
        T = np.full(4, 1.0, dtype=np.float64)
        sig = np.full(4, 0.22, dtype=np.float64)
        q = np.full(4, 0.050, dtype=np.float64)
        intrinsic = np.maximum(cp.astype(np.float64) * (S - K), 0.0)

        for nsteps, expected_n_half in ((11, 5), (21, 9), (51, 25), (101, 49)):
            self.assertEqual(((nsteps - 2) // 2) | 1, expected_n_half)
            for ex in ("american", "european"):
                v_n = v09.price_batch_parallel_lr(
                    cp, S, K, r, T, sig, q, nsteps=nsteps, exercise=ex, use_bbs=False
                )
                v_half = v09.price_batch_parallel_lr(
                    cp, S, K, r, T, sig, q, nsteps=expected_n_half, exercise=ex, use_bbs=False
                )
                if ex == "american":
                    expected = (nsteps * v_n - expected_n_half * v_half) / (nsteps - expected_n_half)
                    expected = np.maximum(expected, intrinsic)
                else:
                    n2 = float(nsteps * nsteps)
                    nh2 = float(expected_n_half * expected_n_half)
                    expected = (n2 * v_n - nh2 * v_half) / (n2 - nh2)
                    expected = np.maximum(expected, 0.0)

                got = v09.price_batch_parallel_lr_richardson(
                    cp, S, K, r, T, sig, q, nsteps=nsteps, exercise=ex
                )
                np.testing.assert_allclose(got, expected, rtol=1e-13, atol=1e-12)

                # For N % 4 == 1 (e.g. N=21, 101), confirm stale (N // 2) | 1 gives a distinct result.
                if nsteps % 4 == 1:
                    wrong_n_half = (nsteps // 2) | 1
                    self.assertNotEqual(wrong_n_half, expected_n_half)
                    v_wrong = v09.price_batch_parallel_lr(
                        cp, S, K, r, T, sig, q, nsteps=wrong_n_half, exercise=ex, use_bbs=False
                    )
                    if ex == "american":
                        wrong_rich = np.maximum(
                            (nsteps * v_n - wrong_n_half * v_wrong) / (nsteps - wrong_n_half),
                            intrinsic,
                        )
                    else:
                        n2 = float(nsteps * nsteps)
                        wh2 = float(wrong_n_half * wrong_n_half)
                        wrong_rich = np.maximum((n2 * v_n - wh2 * v_wrong) / (n2 - wh2), 0.0)
                    self.assertGreater(float(np.max(np.abs(got - wrong_rich))), 1e-10)

    def test_american_dominance_and_intrinsic_bounds_full_chains(self):
        for key in ("base", "hdiv"):
            cp, S, K, r, T, sig, q = self.chains[key]
            intrinsic = np.maximum(cp.astype(np.float64) * (S - K), 0.0)

            am_v08 = v08.price_batch_shared_lattice(
                cp, S, K, r, T, sig, q, nsteps=100, exercise="american", tree="tian"
            )
            eu_v08 = v08.price_batch_shared_lattice(
                cp, S, K, r, T, sig, q, nsteps=100, exercise="european", tree="tian"
            )
            self.assertTrue(np.all(np.isfinite(am_v08)))
            self.assertTrue(np.all(am_v08 >= eu_v08 - 1e-12))
            self.assertTrue(np.all(am_v08 >= intrinsic - 1e-12))

            am_v09 = v09.price_batch_parallel_lr(
                cp, S, K, r, T, sig, q, nsteps=51, exercise="american"
            )
            eu_v09 = v09.price_batch_parallel_lr(
                cp, S, K, r, T, sig, q, nsteps=51, exercise="european"
            )
            self.assertTrue(np.all(np.isfinite(am_v09)))
            self.assertTrue(np.all(am_v09 >= eu_v09 - 1e-12))
            self.assertTrue(np.all(am_v09 >= intrinsic - 1e-12))

            am_v09_rich = v09.price_batch_parallel_lr_richardson(
                cp, S, K, r, T, sig, q, nsteps=51, exercise="american"
            )
            self.assertTrue(np.all(np.isfinite(am_v09_rich)))
            self.assertTrue(np.all(am_v09_rich >= intrinsic - 1e-12))


class TestEdgeCasesAndGuards(unittest.TestCase):
    """Critical numerical edge cases, SPY extremes, monotonicity guards, and overflow safety."""

    @classmethod
    def setUpClass(cls):
        cls.chains = _load_chains()

    def test_real_spy_extreme_rows(self):
        base_df = self.chains["base_df"]
        hdiv_df = self.chains["hdiv_df"]

        # Mixed-tier (933), moderate-alpha (940, 941, 1573, 4581, 4778, 5088),
        # u<=1 temporal-jump calls (4029, 4122, 7972), and Tier-3 deep-ITM (5429, 7860).
        hdiv_indices = [933, 940, 941, 1573, 4581, 4778, 5088, 4029, 4122, 5429, 7860, 7972]
        base_indices = [0, 4122, 5429, 7860]

        sub_df = pd.concat([hdiv_df.iloc[hdiv_indices], base_df.iloc[base_indices]], ignore_index=True)
        cp, S, K, r, T, sig, q = _df_to_arrays(sub_df)
        intrinsic = np.maximum(cp.astype(np.float64) * (S - K), 0.0)

        for nsteps in (3, 21, 51, 101, 201):
            for use_bbs in (False, True):
                p_lr = v09.price_batch_parallel_lr(
                    cp, S, K, r, T, sig, q, nsteps=nsteps, use_bbs=use_bbs, use_boundary=True
                )
                p_lr_unpruned = v09.price_batch_parallel_lr(
                    cp, S, K, r, T, sig, q, nsteps=nsteps, use_bbs=use_bbs, use_boundary=False
                )
                self.assertTrue(np.all(np.isfinite(p_lr)))
                self.assertTrue(np.all(p_lr >= 0.0))
                self.assertTrue(np.all(p_lr >= intrinsic - 1e-12))
                np.testing.assert_allclose(p_lr, p_lr_unpruned, rtol=1e-12, atol=1e-11)

        for nsteps in (11, 51, 101):
            p_rich = v09.price_batch_parallel_lr_richardson(
                cp, S, K, r, T, sig, q, nsteps=nsteps, use_boundary=True
            )
            p_rich_unpruned = v09.price_batch_parallel_lr_richardson(
                cp, S, K, r, T, sig, q, nsteps=nsteps, use_boundary=False
            )
            self.assertTrue(np.all(np.isfinite(p_rich)))
            self.assertTrue(np.all(p_rich >= 0.0))
            self.assertTrue(np.all(p_rich >= intrinsic - 1e-12))
            np.testing.assert_allclose(p_rich, p_rich_unpruned, rtol=1e-12, atol=1e-11)

        for nsteps in (21, 51, 101, 201):
            for tree in ("crr", "tian"):
                for use_bbs in (False, True):
                    p_v08 = v08.price_batch_shared_lattice(
                        cp, S, K, r, T, sig, q, nsteps=nsteps, tree=tree, use_bbs=use_bbs, use_boundary=True
                    )
                    p_v08_unpruned = v08.price_batch_shared_lattice(
                        cp, S, K, r, T, sig, q, nsteps=nsteps, tree=tree,
                        use_bbs=use_bbs, use_cross_strike=False, use_boundary=False,
                    )
                    self.assertTrue(np.all(np.isfinite(p_v08)))
                    self.assertTrue(np.all(p_v08 >= 0.0))
                    self.assertTrue(np.all(p_v08 >= intrinsic - 1e-12))
                    np.testing.assert_allclose(p_v08, p_v08_unpruned, rtol=1e-12, atol=1e-11)

    def test_bbs_permanent_cone_exit_disabled_regression(self):
        # Audit Fix A.1: Under use_bbs=True, layer N-1 applies continuous Black-Scholes
        # while n <= N-2 applies the discrete tree operator. Permanent Cone Exit must be
        # strictly gated on (not use_bbs), otherwise puts/calls with kstar_{N-1} outside
        # the layer miss later exercise and incur large errors.
        rows = []
        for cp_val in (-1, 1):
            for K_val in (80.0, 95.0, 100.0, 105.0, 120.0, 140.0):
                for sig_val in (0.02, 0.05, 0.15, 0.30):
                    for T_val in (0.1, 0.5, 2.0):
                        for q_val in (0.0, 0.013, 0.05, 0.08):
                            rows.append((cp_val, 100.0, K_val, 0.045, T_val, sig_val, q_val))

        cp = np.array([row[0] for row in rows], dtype=np.int8)
        S = np.array([row[1] for row in rows], dtype=np.float64)
        K = np.array([row[2] for row in rows], dtype=np.float64)
        r = np.array([row[3] for row in rows], dtype=np.float64)
        T = np.array([row[4] for row in rows], dtype=np.float64)
        sig = np.array([row[5] for row in rows], dtype=np.float64)
        q = np.array([row[6] for row in rows], dtype=np.float64)

        for nsteps in (11, 21, 51):
            for tree in ("crr", "tian"):
                pruned = v08.price_batch_shared_lattice(
                    cp, S, K, r, T, sig, q, nsteps=nsteps, tree=tree,
                    use_bbs=True, use_boundary=True, use_cross_strike=True,
                )
                unpruned = v08.price_batch_shared_lattice(
                    cp, S, K, r, T, sig, q, nsteps=nsteps, tree=tree,
                    use_bbs=True, use_boundary=False, use_cross_strike=False,
                )
                np.testing.assert_allclose(pruned, unpruned, rtol=1e-13, atol=1e-12)

            lr_pruned = v09.price_batch_parallel_lr(
                cp, S, K, r, T, sig, q, nsteps=nsteps, use_bbs=True, use_boundary=True
            )
            lr_unpruned = v09.price_batch_parallel_lr(
                cp, S, K, r, T, sig, q, nsteps=nsteps, use_bbs=True, use_boundary=False
            )
            np.testing.assert_allclose(lr_pruned, lr_unpruned, rtol=1e-13, atol=1e-12)

    def test_no_c99_fmax_and_nan_propagation(self):
        # Audit Fix A.3: Zero C99 fmax in v08/v09 .pyx sources and strict NaN propagation.
        for fname in ("v08_batch_shared_lattice.pyx", "v09_batch_parallel_lr.pyx"):
            src_path = ROOT / "engines" / fname
            self.assertTrue(src_path.exists(), f"Expected source file {src_path}")
            code_lines = []
            for line in src_path.read_text(encoding="utf-8").splitlines():
                code_lines.append(line.split("#", 1)[0])
            stripped = "\n".join(code_lines)
            self.assertIsNone(
                re.search(r"\bfmax\b", stripped),
                f"Forbidden C99 fmax found in {fname}; use NaN-propagating ternary instead.",
            )

        # Runtime NaN propagation across each of (S, K, r, T, sigma, q) individually.
        base_vals = [100.0, 95.0, 0.045, 0.5, 0.22, 0.013]
        for nan_slot in range(6):
            vals = list(base_vals)
            vals[nan_slot] = float("nan")
            S_v, K_v, r_v, T_v, sig_v, q_v = vals
            for ex in ("american", "european"):
                for tree in ("crr", "tian"):
                    for use_bbs in (False, True):
                        out_v08 = v08.price_batch_shared_lattice(
                            [1], [S_v], [K_v], [r_v], [T_v], [sig_v], [q_v],
                            nsteps=21, exercise=ex, tree=tree, use_bbs=use_bbs, parallel=False,
                        )
                        self.assertTrue(math.isnan(float(out_v08[0])))

                for use_bbs in (False, True):
                    out_v09 = v09.price_batch_parallel_lr(
                        [1], [S_v], [K_v], [r_v], [T_v], [sig_v], [q_v],
                        nsteps=21, exercise=ex, use_bbs=use_bbs, parallel=False,
                    )
                    self.assertTrue(math.isnan(float(out_v09[0])))
                    s_v09 = v09.price_single_lr(
                        1, S_v, K_v, r_v, T_v, sig_v, q=q_v,
                        nsteps=21, exercise=ex, use_bbs=use_bbs,
                    )
                    self.assertTrue(math.isnan(s_v09))

                out_rich = v09.price_batch_parallel_lr_richardson(
                    [1], [S_v], [K_v], [r_v], [T_v], [sig_v], [q_v],
                    nsteps=21, exercise=ex, parallel=False,
                )
                self.assertTrue(math.isnan(float(out_rich[0])))

    def test_merton_shortcuts_put_and_call(self):
        # Audit Fix A.7: Put Merton shortcut (r <= 0, q >= 0) and Call Merton shortcut (q == 0, r >= 0).
        strikes = np.array([80.0, 95.0, 100.0, 105.0, 120.0], dtype=np.float64)
        n = len(strikes)
        S = np.full(n, 100.0, dtype=np.float64)
        T = np.full(n, 1.0, dtype=np.float64)
        sig = np.full(n, 0.25, dtype=np.float64)

        # Put Merton regimes: r <= 0, q >= 0 -> American put == European put == unpruned American put.
        puts = -np.ones(n, dtype=np.int8)
        for r_val, q_val in ((0.0, 0.0), (0.0, 0.05), (-0.02, 0.05)):
            r = np.full(n, r_val, dtype=np.float64)
            q = np.full(n, q_val, dtype=np.float64)
            for tree in ("crr", "tian"):
                for use_bbs in (False, True):
                    am_p = v08.price_batch_shared_lattice(
                        puts, S, strikes, r, T, sig, q, nsteps=50,
                        exercise="american", tree=tree, use_bbs=use_bbs,
                        use_boundary=True, use_cross_strike=True,
                    )
                    am_u = v08.price_batch_shared_lattice(
                        puts, S, strikes, r, T, sig, q, nsteps=50,
                        exercise="american", tree=tree, use_bbs=use_bbs,
                        use_boundary=False, use_cross_strike=False,
                    )
                    eu = v08.price_batch_shared_lattice(
                        puts, S, strikes, r, T, sig, q, nsteps=50,
                        exercise="european", tree=tree, use_bbs=use_bbs,
                    )
                    np.testing.assert_allclose(am_p, eu, rtol=1e-13, atol=1e-12)
                    np.testing.assert_allclose(am_p, am_u, rtol=1e-13, atol=1e-12)

            for use_bbs in (False, True):
                lr_am_p = v09.price_batch_parallel_lr(
                    puts, S, strikes, r, T, sig, q, nsteps=51,
                    exercise="american", use_bbs=use_bbs, use_boundary=True,
                )
                lr_am_u = v09.price_batch_parallel_lr(
                    puts, S, strikes, r, T, sig, q, nsteps=51,
                    exercise="american", use_bbs=use_bbs, use_boundary=False,
                )
                lr_eu = v09.price_batch_parallel_lr(
                    puts, S, strikes, r, T, sig, q, nsteps=51,
                    exercise="european", use_bbs=use_bbs,
                )
                np.testing.assert_allclose(lr_am_p, lr_eu, rtol=1e-13, atol=1e-12)
                np.testing.assert_allclose(lr_am_p, lr_am_u, rtol=1e-13, atol=1e-12)

        # Call Merton regimes: q == 0, r >= 0 -> American call == European call == unpruned American call.
        calls = np.ones(n, dtype=np.int8)
        for r_val, q_val in ((0.05, 0.0), (0.0, 0.0)):
            r = np.full(n, r_val, dtype=np.float64)
            q = np.full(n, q_val, dtype=np.float64)
            for tree in ("crr", "tian"):
                for use_bbs in (False, True):
                    am_p = v08.price_batch_shared_lattice(
                        calls, S, strikes, r, T, sig, q, nsteps=50,
                        exercise="american", tree=tree, use_bbs=use_bbs,
                        use_boundary=True, use_cross_strike=True,
                    )
                    am_u = v08.price_batch_shared_lattice(
                        calls, S, strikes, r, T, sig, q, nsteps=50,
                        exercise="american", tree=tree, use_bbs=use_bbs,
                        use_boundary=False, use_cross_strike=False,
                    )
                    eu = v08.price_batch_shared_lattice(
                        calls, S, strikes, r, T, sig, q, nsteps=50,
                        exercise="european", tree=tree, use_bbs=use_bbs,
                    )
                    np.testing.assert_allclose(am_p, eu, rtol=1e-13, atol=1e-12)
                    np.testing.assert_allclose(am_p, am_u, rtol=1e-13, atol=1e-12)

            for use_bbs in (False, True):
                lr_am_p = v09.price_batch_parallel_lr(
                    calls, S, strikes, r, T, sig, q, nsteps=51,
                    exercise="american", use_bbs=use_bbs, use_boundary=True,
                )
                lr_am_u = v09.price_batch_parallel_lr(
                    calls, S, strikes, r, T, sig, q, nsteps=51,
                    exercise="american", use_bbs=use_bbs, use_boundary=False,
                )
                lr_eu = v09.price_batch_parallel_lr(
                    calls, S, strikes, r, T, sig, q, nsteps=51,
                    exercise="european", use_bbs=use_bbs,
                )
                np.testing.assert_allclose(lr_am_p, lr_eu, rtol=1e-13, atol=1e-12)
                np.testing.assert_allclose(lr_am_p, lr_am_u, rtol=1e-13, atol=1e-12)

    def test_tiny_rate_unpruned_fallback(self):
        # Audit Fix A.7: Tiny positive rate where r*dt*(1 - 1/u) < 1e-12 (puts)
        # or q*dt*(u - 1) < 1e-12 (calls) must fall back safely to unpruned induction.
        cases = [
            (-1, 100.0, 120.0, 1e-15, 1.0, 0.20, 0.0),
            (-1, 100.0, 110.0, 1e-11, 1.0, 0.20, 0.0),
            (1, 100.0, 80.0, 0.0, 1.0, 0.20, 1e-15),
            (1, 100.0, 90.0, 0.05, 1.0, 0.20, 1e-12),
        ]
        cp = np.array([c[0] for c in cases], dtype=np.int8)
        S = np.array([c[1] for c in cases], dtype=np.float64)
        K = np.array([c[2] for c in cases], dtype=np.float64)
        r = np.array([c[3] for c in cases], dtype=np.float64)
        T = np.array([c[4] for c in cases], dtype=np.float64)
        sig = np.array([c[5] for c in cases], dtype=np.float64)
        q = np.array([c[6] for c in cases], dtype=np.float64)

        for tree in ("crr", "tian"):
            for use_bbs in (False, True):
                pruned = v08.price_batch_shared_lattice(
                    cp, S, K, r, T, sig, q, nsteps=100, tree=tree,
                    use_bbs=use_bbs, use_boundary=True, use_cross_strike=True,
                )
                unpruned = v08.price_batch_shared_lattice(
                    cp, S, K, r, T, sig, q, nsteps=100, tree=tree,
                    use_bbs=use_bbs, use_boundary=False, use_cross_strike=False,
                )
                np.testing.assert_allclose(pruned, unpruned, rtol=1e-13, atol=1e-12)

        for use_bbs in (False, True):
            lr_p = v09.price_batch_parallel_lr(
                cp, S, K, r, T, sig, q, nsteps=51, use_bbs=use_bbs, use_boundary=True
            )
            lr_u = v09.price_batch_parallel_lr(
                cp, S, K, r, T, sig, q, nsteps=51, use_bbs=use_bbs, use_boundary=False
            )
            np.testing.assert_allclose(lr_p, lr_u, rtol=1e-13, atol=1e-12)

    def test_v08_put_zone2_cross_strike_bound(self):
        # Audit Fix A.7: Dense multi-strike put chunks verifying Put Zone 2 bound min(n, k_limit[n] + 1).
        strikes = np.linspace(50.0, 150.0, 51, dtype=np.float64)
        n = len(strikes)
        cp = -np.ones(n, dtype=np.int8)
        S = np.full(n, 100.0, dtype=np.float64)
        T = np.full(n, 1.0, dtype=np.float64)
        sig = np.full(n, 0.22, dtype=np.float64)

        for r_val, q_val in ((0.05, 0.0), (0.045, 0.013), (0.01, 0.08)):
            r = np.full(n, r_val, dtype=np.float64)
            q = np.full(n, q_val, dtype=np.float64)
            for tree in ("crr", "tian"):
                for use_bbs in (False, True):
                    p_cross = v08.price_batch_shared_lattice(
                        cp, S, strikes, r, T, sig, q, nsteps=80, tree=tree,
                        use_bbs=use_bbs, use_boundary=True, use_cross_strike=True,
                    )
                    p_nocross = v08.price_batch_shared_lattice(
                        cp, S, strikes, r, T, sig, q, nsteps=80, tree=tree,
                        use_bbs=use_bbs, use_boundary=True, use_cross_strike=False,
                    )
                    p_unpruned = v08.price_batch_shared_lattice(
                        cp, S, strikes, r, T, sig, q, nsteps=80, tree=tree,
                        use_bbs=use_bbs, use_boundary=False, use_cross_strike=False,
                    )
                    np.testing.assert_allclose(p_cross, p_nocross, rtol=1e-13, atol=1e-12)
                    np.testing.assert_allclose(p_cross, p_unpruned, rtol=1e-13, atol=1e-12)

    def test_v08_zero_valid_contracts_guard(self):
        # Audit Fix A.7: Explicitly exercise n_valid == 0 before qsort / prange.
        # 1. All-invalid batch
        cp_inv = np.array([1, -1, 1, -1, 1, -1], dtype=np.int8)
        S_inv = np.array([np.nan, -10.0, 0.0, 100.0, 100.0, np.inf], dtype=np.float64)
        K_inv = np.array([100.0, 100.0, 100.0, -5.0, 100.0, 100.0], dtype=np.float64)
        r_inv = np.full(6, 0.045, dtype=np.float64)
        T_inv = np.array([0.5, 0.5, 0.5, 0.5, -1.0, 0.5], dtype=np.float64)
        sig_inv = np.full(6, 0.22, dtype=np.float64)
        q_inv = np.full(6, 0.013, dtype=np.float64)

        for parallel in (False, True):
            for tree in ("crr", "tian"):
                out = v08.price_batch_shared_lattice(
                    cp_inv, S_inv, K_inv, r_inv, T_inv, sig_inv, q_inv,
                    nsteps=50, tree=tree, parallel=parallel,
                )
                self.assertEqual(out.shape, (6,))
                self.assertEqual(out.dtype, np.float64)
                self.assertTrue(np.all(np.isnan(out)))

        info_inv = v08.analyze_lattice_groups(cp_inv, S_inv, K_inv, r_inv, T_inv, sig_inv, q_inv)
        self.assertIsInstance(info_inv, dict)

        # 2. All-degenerate batch (T == 0 and sigma == 0 only -> n_valid == 0)
        cp_deg = np.array([1, -1, 1, -1], dtype=np.int8)
        S_deg = np.array([105.0, 95.0, 100.0, 100.0], dtype=np.float64)
        K_deg = np.array([100.0, 100.0, 100.0, 100.0], dtype=np.float64)
        r_deg = np.array([0.05, 0.05, 0.05, 0.04], dtype=np.float64)
        T_deg = np.array([0.0, 0.0, 1.0, 1.0], dtype=np.float64)
        sig_deg = np.array([0.20, 0.20, 0.0, 0.0], dtype=np.float64)
        q_deg = np.array([0.01, 0.01, 0.01, 0.05], dtype=np.float64)
        exp_2 = max(0.0, 100.0 * math.exp(-0.01) - 100.0 * math.exp(-0.05))
        exp_3 = max(0.0, 100.0 * math.exp(-0.04) - 100.0 * math.exp(-0.05))

        for parallel in (False, True):
            for tree in ("crr", "tian"):
                out_d = v08.price_batch_shared_lattice(
                    cp_deg, S_deg, K_deg, r_deg, T_deg, sig_deg, q_deg,
                    nsteps=50, tree=tree, parallel=parallel,
                )
                self.assertAlmostEqual(float(out_d[0]), 5.0, places=12)
                self.assertAlmostEqual(float(out_d[1]), 5.0, places=12)
                self.assertAlmostEqual(float(out_d[2]), exp_2, places=10)
                self.assertAlmostEqual(float(out_d[3]), exp_3, places=10)

            out_lr = v09.price_batch_parallel_lr(
                cp_deg, S_deg, K_deg, r_deg, T_deg, sig_deg, q_deg, nsteps=51, parallel=parallel
            )
            out_rich = v09.price_batch_parallel_lr_richardson(
                cp_deg, S_deg, K_deg, r_deg, T_deg, sig_deg, q_deg, nsteps=51, parallel=parallel
            )
            self.assertAlmostEqual(float(out_lr[0]), 5.0, places=12)
            self.assertAlmostEqual(float(out_lr[1]), 5.0, places=12)
            self.assertAlmostEqual(float(out_rich[0]), 5.0, places=12)
            self.assertAlmostEqual(float(out_rich[1]), 5.0, places=12)

        # 3. Mixed invalid + degenerate batch (still n_valid == 0)
        cp_mix = np.array([1, -1, 1, -1], dtype=np.int8)
        S_mix = np.array([np.nan, 95.0, 100.0, -1.0], dtype=np.float64)
        K_mix = np.array([100.0, 100.0, 100.0, 100.0], dtype=np.float64)
        r_mix = np.full(4, 0.05, dtype=np.float64)
        T_mix = np.array([0.5, 0.0, 1.0, 0.5], dtype=np.float64)
        sig_mix = np.array([0.2, 0.2, 0.0, 0.2], dtype=np.float64)
        q_mix = np.full(4, 0.01, dtype=np.float64)
        for tree in ("crr", "tian"):
            out_m = v08.price_batch_shared_lattice(
                cp_mix, S_mix, K_mix, r_mix, T_mix, sig_mix, q_mix, nsteps=50, tree=tree
            )
            self.assertTrue(math.isnan(float(out_m[0])))
            self.assertAlmostEqual(float(out_m[1]), 5.0, places=12)
            self.assertAlmostEqual(float(out_m[2]), exp_2, places=10)
            self.assertTrue(math.isnan(float(out_m[3])))

    def test_v08_crr_outward_fill_no_s0_d_n_underflow(self):
        # Audit Fix A.7: CRR spot table must be filled outward from S0 (never starting at S0 * d^N).
        # Case 1: S0=K=1e-20, sigma=3.22, T=50, N=1000 -> S0 * d^N == 0.0 in float64 while max spot < exp(674).
        # Case 2: S0=K=1e-10, sigma=3.10, T=50, N=1000 -> S0 * d^N is subnormal (~8.9e-312) while max spot < exp(671).
        cp = np.array([1, -1], dtype=np.int8)
        for alpha, sig_val in ((1e-20, 3.22), (1e-10, 3.10)):
            for use_bbs in (False, True):
                ref = v08.price_batch_shared_lattice(
                    cp, [1.0, 1.0], [1.0, 1.0], [0.05, 0.05], [50.0, 50.0],
                    [sig_val, sig_val], [0.01, 0.01],
                    nsteps=1000, exercise="american", tree="crr", use_bbs=use_bbs,
                )
                scaled = v08.price_batch_shared_lattice(
                    cp, [alpha, alpha], [alpha, alpha], [0.05, 0.05], [50.0, 50.0],
                    [sig_val, sig_val], [0.01, 0.01],
                    nsteps=1000, exercise="american", tree="crr", use_bbs=use_bbs,
                )
                self.assertTrue(np.all(np.isfinite(scaled)))
                self.assertTrue(np.all(scaled > 0.0))
                np.testing.assert_allclose(scaled / alpha, ref, rtol=1e-10, atol=1e-12)

    def test_deep_itm_lazy_materialization_and_bbs_active_band(self):
        # Audit Fix C: Deep-ITM lazy single-node materialization and |d1|/|d2| > 12 BBS active band.
        # 1. Deep-ITM all-nodes-exercise collapse (American put and high-div American call).
        cp = np.array([-1, 1], dtype=np.int8)
        S = np.array([100.0, 300.0], dtype=np.float64)
        K = np.array([300.0, 100.0], dtype=np.float64)
        r = np.array([0.05, 0.01], dtype=np.float64)
        T = np.array([1.0, 1.0], dtype=np.float64)
        sig = np.array([0.10, 0.10], dtype=np.float64)
        q = np.array([0.0, 0.10], dtype=np.float64)

        for tree in ("crr", "tian"):
            for use_bbs in (False, True):
                p = v08.price_batch_shared_lattice(
                    cp, S, K, r, T, sig, q, nsteps=100, tree=tree, use_bbs=use_bbs,
                    use_boundary=True, use_cross_strike=True,
                )
                u = v08.price_batch_shared_lattice(
                    cp, S, K, r, T, sig, q, nsteps=100, tree=tree, use_bbs=use_bbs,
                    use_boundary=False, use_cross_strike=False,
                )
                np.testing.assert_allclose(p, u, rtol=1e-13, atol=1e-12)
                np.testing.assert_allclose(p, np.array([200.0, 200.0]), rtol=1e-12, atol=1e-12)

        for use_bbs in (False, True):
            p_lr = v09.price_batch_parallel_lr(
                cp, S, K, r, T, sig, q, nsteps=51, use_bbs=use_bbs, use_boundary=True
            )
            u_lr = v09.price_batch_parallel_lr(
                cp, S, K, r, T, sig, q, nsteps=51, use_bbs=use_bbs, use_boundary=False
            )
            np.testing.assert_allclose(p_lr, u_lr, rtol=1e-13, atol=1e-12)
            np.testing.assert_allclose(p_lr, np.array([200.0, 200.0]), rtol=1e-12, atol=1e-12)

        # 2. European BBS active band (|d1|, |d2| > 12): must NOT clamp European prices up to intrinsic.
        eu_cp = np.array([1, -1, 1, -1], dtype=np.int8)
        eu_S = np.array([200.0, 50.0, 50.0, 200.0], dtype=np.float64)
        eu_K = np.array([100.0, 150.0, 200.0, 50.0], dtype=np.float64)
        eu_r = np.array([0.01, 0.10, 0.04, 0.04], dtype=np.float64)
        eu_T = np.full(4, 1.0, dtype=np.float64)
        eu_sig = np.full(4, 0.05, dtype=np.float64)
        eu_q = np.array([0.10, 0.0, 0.01, 0.01], dtype=np.float64)
        bs_ref = np.array(
            [_bs_price(int(eu_cp[i]), eu_S[i], eu_K[i], eu_r[i], eu_T[i], eu_sig[i], eu_q[i]) for i in range(4)]
        )
        # First two are strictly below intrinsic (100.0).
        self.assertLess(bs_ref[0], 90.0)
        self.assertLess(bs_ref[1], 90.0)

        for tree in ("crr", "tian"):
            eu_v08 = v08.price_batch_shared_lattice(
                eu_cp, eu_S, eu_K, eu_r, eu_T, eu_sig, eu_q,
                nsteps=50, exercise="european", tree=tree, use_bbs=True,
            )
            np.testing.assert_allclose(eu_v08, bs_ref, rtol=1e-10, atol=1e-10)

        eu_v09 = v09.price_batch_parallel_lr(
            eu_cp, eu_S, eu_K, eu_r, eu_T, eu_sig, eu_q,
            nsteps=51, exercise="european", use_bbs=True,
        )
        np.testing.assert_allclose(eu_v09, bs_ref, rtol=1e-10, atol=1e-10)

    def test_synthetic_non_immediate_u_le_1_and_d_ge_1_guards(self):
        # 1. Synthetic LR American call with u <= 1.0 whose optimal exercise is NOT at t = 0
        #    (S=100, K=35, r=-0.10, q=-0.05, sigma=0.05, T=2.0, N=51 gives u=0.998325 <= 1.0
        #     and V[0] ~ 67.77 > 65.0 = S - K).
        p_pruned = v09.price_batch_parallel_lr(
            [1], [100.0], [35.0], [-0.10], [2.0], [0.05], [-0.05],
            nsteps=51, exercise="american", use_bbs=True, use_boundary=True, parallel=False,
        )
        p_unpruned = v09.price_batch_parallel_lr(
            [1], [100.0], [35.0], [-0.10], [2.0], [0.05], [-0.05],
            nsteps=51, exercise="american", use_bbs=True, use_boundary=False, parallel=False,
        )
        self.assertGreater(float(p_unpruned[0]), 66.0)
        self.assertEqual(float(p_pruned[0]), float(p_unpruned[0]))

        # 2. Positive-q LR call with u <= 1.0 (only u > 1.0 guard disables pruning) and
        #    positive-q LR put with d >= 1.0 (only d < 1.0 guard disables pruning).
        cp = np.array([1, -1], dtype=np.int8)
        S = np.array([100.0, 100.0], dtype=np.float64)
        K = np.array([85.0, 120.0], dtype=np.float64)
        r = np.array([0.01, 0.25], dtype=np.float64)
        T = np.array([1.0, 1.0], dtype=np.float64)
        sig = np.array([0.01, 0.01], dtype=np.float64)
        q = np.array([0.25, 0.01], dtype=np.float64)
        lr_p = v09.price_batch_parallel_lr(cp, S, K, r, T, sig, q, nsteps=51, use_boundary=True, parallel=False)
        lr_u = v09.price_batch_parallel_lr(cp, S, K, r, T, sig, q, nsteps=51, use_boundary=False, parallel=False)
        self.assertTrue(np.array_equal(lr_p, lr_u))

        # 3. Synthetic Tian call in v08 with u <= 1.0 and S * u < K < S (where missing u > 1 guard
        #    causes k_prev > n + 1 to skip t=0 exercise completely).
        t_p = v08.price_batch_shared_lattice(
            [1], [100.0], [99.9], [0.01], [1.0], [0.01], [0.40],
            nsteps=50, tree="tian", use_boundary=True, use_cross_strike=True, parallel=False,
        )
        t_u = v08.price_batch_shared_lattice(
            [1], [100.0], [99.9], [0.01], [1.0], [0.01], [0.40],
            nsteps=50, tree="tian", use_boundary=False, use_cross_strike=False, parallel=False,
        )
        self.assertGreaterEqual(float(t_p[0]), 0.1 - 1e-12)
        self.assertLessEqual(abs(float(t_p[0] - t_u[0])), 1e-12)

    def test_negative_dividend_yield(self):
        strikes = np.linspace(60.0, 140.0, 17, dtype=np.float64)
        K = np.concatenate([strikes, strikes])
        cp = np.concatenate([np.ones(len(strikes), dtype=np.int8), -np.ones(len(strikes), dtype=np.int8)])
        n = len(K)
        S = np.full(n, 100.0, dtype=np.float64)
        r = np.full(n, 0.04, dtype=np.float64)
        T = np.full(n, 1.0, dtype=np.float64)
        sig = np.full(n, 0.25, dtype=np.float64)
        q = np.full(n, -0.03, dtype=np.float64)

        for tree in ("crr", "tian"):
            pruned = v08.price_batch_shared_lattice(
                cp, S, K, r, T, sig, q, nsteps=80, tree=tree, use_boundary=True, use_cross_strike=True,
            )
            unpruned = v08.price_batch_shared_lattice(
                cp, S, K, r, T, sig, q, nsteps=80, tree=tree, use_boundary=False, use_cross_strike=False,
            )
            self.assertLessEqual(float(np.max(np.abs(pruned - unpruned))), 1e-12)

        lr_p = v09.price_batch_parallel_lr(cp, S, K, r, T, sig, q, nsteps=51, use_boundary=True)
        lr_u = v09.price_batch_parallel_lr(cp, S, K, r, T, sig, q, nsteps=51, use_boundary=False)
        self.assertLessEqual(float(np.max(np.abs(lr_p - lr_u))), 1e-12)

    def test_zero_rate_and_negative_rate(self):
        strikes = np.linspace(70.0, 130.0, 13, dtype=np.float64)
        K = np.concatenate([strikes, strikes])
        cp = np.concatenate([np.ones(len(strikes), dtype=np.int8), -np.ones(len(strikes), dtype=np.int8)])
        n = len(K)
        S = np.full(n, 100.0, dtype=np.float64)
        T = np.full(n, 1.0, dtype=np.float64)
        sig = np.full(n, 0.22, dtype=np.float64)

        for r_val, q_val in ((0.0, 0.05), (-0.02, 0.01)):
            r = np.full(n, r_val, dtype=np.float64)
            q = np.full(n, q_val, dtype=np.float64)
            for tree in ("crr", "tian"):
                with_cross = v08.price_batch_shared_lattice(
                    cp, S, K, r, T, sig, q, nsteps=80, tree=tree, use_cross_strike=True, use_boundary=True,
                )
                no_cross = v08.price_batch_shared_lattice(
                    cp, S, K, r, T, sig, q, nsteps=80, tree=tree, use_cross_strike=False, use_boundary=True,
                )
                unpruned = v08.price_batch_shared_lattice(
                    cp, S, K, r, T, sig, q, nsteps=80, tree=tree, use_cross_strike=False, use_boundary=False,
                )
                self.assertLessEqual(float(np.max(np.abs(with_cross - no_cross))), 1e-12)
                self.assertLessEqual(float(np.max(np.abs(with_cross - unpruned))), 1e-12)

            lr_p = v09.price_batch_parallel_lr(cp, S, K, r, T, sig, q, nsteps=51, use_boundary=True)
            lr_u = v09.price_batch_parallel_lr(cp, S, K, r, T, sig, q, nsteps=51, use_boundary=False)
            self.assertLessEqual(float(np.max(np.abs(lr_p - lr_u))), 1e-12)

    def test_high_dividend_guaranteed_exercise_stress(self):
        strikes = np.linspace(50.0, 150.0, 21, dtype=np.float64)
        K = np.concatenate([strikes, strikes])
        cp = np.concatenate([np.ones(len(strikes), dtype=np.int8), -np.ones(len(strikes), dtype=np.int8)])
        n = len(K)
        S = np.full(n, 100.0, dtype=np.float64)
        r = np.full(n, 0.01, dtype=np.float64)
        T = np.full(n, 1.5, dtype=np.float64)
        sig = np.full(n, 0.20, dtype=np.float64)
        q = np.full(n, 0.08, dtype=np.float64)

        for tree in ("crr", "tian"):
            pruned = v08.price_batch_shared_lattice(
                cp, S, K, r, T, sig, q, nsteps=100, tree=tree, use_boundary=True, use_cross_strike=True,
            )
            unpruned = v08.price_batch_shared_lattice(
                cp, S, K, r, T, sig, q, nsteps=100, tree=tree, use_boundary=False, use_cross_strike=False,
            )
            self.assertLessEqual(float(np.max(np.abs(pruned - unpruned))), 1e-12)

        lr_p = v09.price_batch_parallel_lr(cp, S, K, r, T, sig, q, nsteps=51, use_boundary=True)
        lr_u = v09.price_batch_parallel_lr(cp, S, K, r, T, sig, q, nsteps=51, use_boundary=False)
        self.assertLessEqual(float(np.max(np.abs(lr_p - lr_u))), 1e-12)

    def test_degenerate_sigma_zero_and_t_zero(self):
        # American interior optimum for sigma == 0.0:
        # Call: S=100, K=100, r=0.05, q=0.04, T=50 -> t* = ln(1.25)/0.01 = 22.314355..., f(t*) = 8.192
        # Put:  S=100, K=100, r=0.04, q=0.05, T=50 -> t* = ln(0.8)/(-0.01) = 22.314355..., f(t*) = 8.192
        t_star = math.log(1.25) / 0.01
        expected_interior = 100.0 * math.exp(-0.04 * t_star) - 100.0 * math.exp(-0.05 * t_star)
        expected_eu_call = max(0.0, 100.0 * math.exp(-0.04 * 50.0) - 100.0 * math.exp(-0.05 * 50.0))

        cp = np.array([1, -1, 1, -1], dtype=np.int8)
        S = np.array([100.0, 100.0, 105.0, 95.0], dtype=np.float64)
        K = np.array([100.0, 100.0, 100.0, 100.0], dtype=np.float64)
        r = np.array([0.05, 0.04, 0.05, 0.05], dtype=np.float64)
        T = np.array([50.0, 50.0, 0.0, 0.0], dtype=np.float64)
        sig = np.array([0.0, 0.0, 0.20, 0.20], dtype=np.float64)
        q = np.array([0.04, 0.05, 0.01, 0.01], dtype=np.float64)

        for tree in ("crr", "tian"):
            am = v08.price_batch_shared_lattice(cp, S, K, r, T, sig, q, nsteps=50, exercise="american", tree=tree)
            eu = v08.price_batch_shared_lattice(cp, S, K, r, T, sig, q, nsteps=50, exercise="european", tree=tree)
            self.assertAlmostEqual(float(am[0]), expected_interior, places=10)
            self.assertAlmostEqual(float(am[1]), expected_interior, places=10)
            self.assertAlmostEqual(float(am[2]), 5.0, places=12)
            self.assertAlmostEqual(float(am[3]), 5.0, places=12)
            self.assertAlmostEqual(float(eu[0]), expected_eu_call, places=10)
            self.assertAlmostEqual(float(eu[1]), expected_eu_call, places=10)
            self.assertAlmostEqual(float(eu[2]), 5.0, places=12)
            self.assertAlmostEqual(float(eu[3]), 5.0, places=12)

        am_lr = v09.price_batch_parallel_lr(cp, S, K, r, T, sig, q, nsteps=51, exercise="american")
        eu_lr = v09.price_batch_parallel_lr(cp, S, K, r, T, sig, q, nsteps=51, exercise="european")
        self.assertAlmostEqual(float(am_lr[0]), expected_interior, places=10)
        self.assertAlmostEqual(float(am_lr[1]), expected_interior, places=10)
        self.assertAlmostEqual(float(am_lr[2]), 5.0, places=12)
        self.assertAlmostEqual(float(am_lr[3]), 5.0, places=12)
        self.assertAlmostEqual(float(eu_lr[0]), expected_eu_call, places=10)
        self.assertAlmostEqual(float(eu_lr[1]), expected_eu_call, places=10)

    def test_mixed_valid_invalid_and_degenerate_batch(self):
        # Mix NaN, inf, non-positive S/K, negative T/sigma, T==0, sigma==0 inside a valid shared-lattice group.
        cp = np.array([1, 1, -1, 1, -1, 1, -1, 1, -1, 1, -1, 1], dtype=np.int8)
        S = np.array([100.0, np.nan, 100.0, -5.0, 100.0, 100.0, 100.0, 100.0, np.inf, 100.0, 100.0, 100.0])
        K = np.array([95.0, 100.0, 105.0, 100.0, 0.0, 100.0, 100.0, 90.0, 100.0, 100.0, 110.0, 105.0])
        r = np.full(len(cp), 0.045, dtype=np.float64)
        T = np.array([0.5, 0.5, 0.5, 0.5, 0.5, -0.1, 0.5, 0.0, 0.5, 0.5, 0.5, 0.5])
        sig = np.array([0.22, 0.22, 0.22, 0.22, 0.22, 0.22, -0.2, 0.22, 0.22, 0.0, 0.22, 0.22])
        q = np.full(len(cp), 0.013, dtype=np.float64)

        valid_idx = [0, 2, 10, 11]
        invalid_idx = [1, 3, 4, 5, 6, 8]

        for tree in ("crr", "tian"):
            mixed = v08.price_batch_shared_lattice(cp, S, K, r, T, sig, q, nsteps=60, tree=tree)
            clean = v08.price_batch_shared_lattice(
                cp[valid_idx], S[valid_idx], K[valid_idx], r[valid_idx], T[valid_idx], sig[valid_idx], q[valid_idx],
                nsteps=60, tree=tree,
            )
            self.assertTrue(np.array_equal(mixed[valid_idx], clean))
            for idx in invalid_idx:
                self.assertTrue(math.isnan(float(mixed[idx])), f"Expected NaN at idx={idx} for tree={tree}")
            # idx 7: T == 0 call with S=100, K=90 -> 10.0
            self.assertAlmostEqual(float(mixed[7]), 10.0, places=12)
            # idx 9: sigma == 0 call with S=100, K=100, r=0.045, q=0.013, T=0.5 -> S*exp(-qT) - K*exp(-rT)
            exp_sig0 = 100.0 * math.exp(-0.013 * 0.5) - 100.0 * math.exp(-0.045 * 0.5)
            self.assertAlmostEqual(float(mixed[9]), exp_sig0, places=10)

        mixed_lr = v09.price_batch_parallel_lr(cp, S, K, r, T, sig, q, nsteps=51)
        clean_lr = v09.price_batch_parallel_lr(
            cp[valid_idx], S[valid_idx], K[valid_idx], r[valid_idx], T[valid_idx], sig[valid_idx], q[valid_idx],
            nsteps=51,
        )
        self.assertTrue(np.array_equal(mixed_lr[valid_idx], clean_lr))
        for idx in invalid_idx:
            self.assertTrue(math.isnan(float(mixed_lr[idx])), f"Expected NaN at idx={idx} for v09")
        self.assertAlmostEqual(float(mixed_lr[7]), 10.0, places=12)

    def test_crr_p_out_of_bounds_fallback_flag(self):
        # Row with critical N = 11.63: at nsteps=5, CRR risk-neutral probability p is outside (0, 1).
        args = ([1], [689.17], [385.0], [0.045], [2.515068], [0.01488], [0.013])
        crr_fb = v08.price_batch_shared_lattice(*args, nsteps=5, tree="crr", fallback_to_tian=True)
        tian_ref = v08.price_batch_shared_lattice(*args, nsteps=5, tree="tian")
        crr_nofb = v08.price_batch_shared_lattice(*args, nsteps=5, tree="crr", fallback_to_tian=False)
        self.assertTrue(math.isfinite(float(crr_fb[0])))
        self.assertLessEqual(abs(float(crr_fb[0] - tian_ref[0])), 1e-12)
        self.assertTrue(math.isnan(float(crr_nofb[0])))

    def test_log_space_fallback_and_true_spot_overflow(self):
        # 1. Intermediate (u/d)^N > 1e308 while max true spot stays < exp(700):
        #    S=100, K=100, r=0.05, q=0.01, sigma=1.7, T=50.0, N=1001.
        cp = np.array([1, -1], dtype=np.int8)
        S = np.array([100.0, 100.0], dtype=np.float64)
        K = np.array([100.0, 100.0], dtype=np.float64)
        r = np.array([0.05, 0.05], dtype=np.float64)
        T = np.array([50.0, 50.0], dtype=np.float64)
        sig = np.array([1.7, 1.7], dtype=np.float64)
        q = np.array([0.01, 0.01], dtype=np.float64)

        for ex in ("american", "european"):
            for tree in ("crr", "tian"):
                p = v08.price_batch_shared_lattice(cp, S, K, r, T, sig, q, nsteps=1001, exercise=ex, tree=tree)
                self.assertTrue(np.all(np.isfinite(p)), f"Expected finite log-space price for v08 {tree} {ex}")
                self.assertTrue(np.all(p > 0.0))
                self.assertLessEqual(float(p[0]), 100.0 + 1e-6)
                self.assertLessEqual(float(p[1]), 100.0 + 1e-6)

            p_lr = v09.price_batch_parallel_lr(cp, S, K, r, T, sig, q, nsteps=1001, exercise=ex)
            self.assertTrue(np.all(np.isfinite(p_lr)), f"Expected finite log-space price for v09 {ex}")
            self.assertTrue(np.all(p_lr > 0.0))
            self.assertLessEqual(float(p_lr[0]), 100.0 + 1e-6)
            self.assertLessEqual(float(p_lr[1]), 100.0 + 1e-6)

        # 2. True spot overflow: log(S0) + N * log(u) > 700 -> must return NaN (not clamped garbage).
        ov_args = ([1], [100.0], [100.0], [0.05], [100.0], [8.0], [0.01])
        for tree in ("crr", "tian"):
            p_ov = v08.price_batch_shared_lattice(*ov_args, nsteps=101, tree=tree)
            self.assertTrue(math.isnan(float(p_ov[0])), f"Expected NaN on true spot overflow for v08 {tree}")
        p_ov_lr = v09.price_batch_parallel_lr(*ov_args, nsteps=101)
        self.assertTrue(math.isnan(float(p_ov_lr[0])), "Expected NaN on true spot overflow for v09")

    def test_nsteps_one_with_bbs(self):
        cp = np.array([1, -1, 1, -1], dtype=np.int8)
        S = np.array([100.0, 100.0, 120.0, 80.0], dtype=np.float64)
        K = np.array([95.0, 105.0, 100.0, 100.0], dtype=np.float64)
        r = np.full(4, 0.045, dtype=np.float64)
        T = np.full(4, 0.5, dtype=np.float64)
        sig = np.full(4, 0.20, dtype=np.float64)
        q = np.full(4, 0.05, dtype=np.float64)

        bs = np.array([_bs_price(int(cp[i]), S[i], K[i], r[i], T[i], sig[i], q[i]) for i in range(4)])
        intr = np.maximum(cp.astype(np.float64) * (S - K), 0.0)
        am_expected = np.maximum(bs, intr)

        for tree in ("crr", "tian"):
            eu_v08 = v08.price_batch_shared_lattice(
                cp, S, K, r, T, sig, q, nsteps=1, exercise="european", tree=tree, use_bbs=True
            )
            am_v08 = v08.price_batch_shared_lattice(
                cp, S, K, r, T, sig, q, nsteps=1, exercise="american", tree=tree, use_bbs=True
            )
            self.assertLessEqual(float(np.max(np.abs(eu_v08 - bs))), 1e-12)
            self.assertLessEqual(float(np.max(np.abs(am_v08 - am_expected))), 1e-12)

        eu_v09 = v09.price_batch_parallel_lr(cp, S, K, r, T, sig, q, nsteps=1, exercise="european", use_bbs=True)
        am_v09 = v09.price_batch_parallel_lr(cp, S, K, r, T, sig, q, nsteps=1, exercise="american", use_bbs=True)
        self.assertLessEqual(float(np.max(np.abs(eu_v09 - bs))), 1e-12)
        self.assertLessEqual(float(np.max(np.abs(am_v09 - am_expected))), 1e-12)

        # Plain LR (use_bbs=False) at nsteps=1 must match v06 plain LR at nsteps=1.
        v06 = importlib.import_module("v06_leisen_reimer_bbs")
        for ex in ("european", "american"):
            p_v09_plain_1 = v09.price_batch_parallel_lr(
                cp, S, K, r, T, sig, q, nsteps=1, exercise=ex, use_bbs=False
            )
            p_v06_plain_1 = np.asarray(
                v06.price_batch_lr(cp, S, K, r, T, sig, q, nsteps=1, exercise=ex, use_bbs=False),
                dtype=np.float64,
            )
            self.assertTrue(np.all(np.isfinite(p_v09_plain_1)))
            np.testing.assert_allclose(p_v09_plain_1, p_v06_plain_1, rtol=1e-12, atol=1e-12)


class TestValidationAndBroadcasting(unittest.TestCase):
    """Scalar/length-1 broadcasting, empty batches, and upfront structural ValueError checks."""

    def test_scalar_and_length_one_broadcasting(self):
        K = np.array([90.0, 95.0, 100.0, 105.0, 110.0], dtype=np.float64)
        cp_full = np.ones(5, dtype=np.int8)
        S_full = np.full(5, 100.0, dtype=np.float64)
        r_full = np.full(5, 0.045, dtype=np.float64)
        T_full = np.full(5, 0.5, dtype=np.float64)
        sig_full = np.full(5, 0.22, dtype=np.float64)
        q_full = np.full(5, 0.013, dtype=np.float64)

        ref_v08 = v08.price_batch_shared_lattice(cp_full, S_full, K, r_full, T_full, sig_full, q_full, nsteps=50)
        got_v08 = v08.price_batch_shared_lattice(1, [100.0], K, 0.045, [0.5], 0.22, 0.013, nsteps=50)
        self.assertEqual(got_v08.dtype, np.float64)
        self.assertEqual(got_v08.shape, (5,))
        self.assertTrue(np.array_equal(ref_v08, got_v08))

        ref_v09 = v09.price_batch_parallel_lr(cp_full, S_full, K, r_full, T_full, sig_full, q_full, nsteps=51)
        got_v09 = v09.price_batch_parallel_lr(1, [100.0], K, 0.045, [0.5], 0.22, 0.013, nsteps=51)
        self.assertEqual(got_v09.dtype, np.float64)
        self.assertEqual(got_v09.shape, (5,))
        self.assertTrue(np.array_equal(ref_v09, got_v09))

        ref_rich = v09.price_batch_parallel_lr_richardson(
            cp_full, S_full, K, r_full, T_full, sig_full, q_full, nsteps=51
        )
        got_rich = v09.price_batch_parallel_lr_richardson(
            1, [100.0], K, 0.045, [0.5], 0.22, 0.013, nsteps=51
        )
        self.assertEqual(got_rich.dtype, np.float64)
        self.assertEqual(got_rich.shape, (5,))
        self.assertTrue(np.array_equal(ref_rich, got_rich))

        # All-scalar inputs -> length-1 float64 array
        s_v08 = v08.price_batch_shared_lattice(1, 100.0, 100.0, 0.045, 0.5, 0.22, 0.013, nsteps=50)
        s_v09 = v09.price_batch_parallel_lr(1, 100.0, 100.0, 0.045, 0.5, 0.22, 0.013, nsteps=51)
        s_rich = v09.price_batch_parallel_lr_richardson(1, 100.0, 100.0, 0.045, 0.5, 0.22, 0.013, nsteps=51)
        self.assertEqual(s_v08.shape, (1,))
        self.assertEqual(s_v09.shape, (1,))
        self.assertEqual(s_rich.shape, (1,))

    def test_empty_batch(self):
        empty_i = np.empty(0, dtype=np.int8)
        empty_f = np.empty(0, dtype=np.float64)
        out_v08 = v08.price_batch_shared_lattice(empty_i, empty_f, empty_f, empty_f, empty_f, empty_f, empty_f, nsteps=50)
        out_v09 = v09.price_batch_parallel_lr(empty_i, empty_f, empty_f, empty_f, empty_f, empty_f, empty_f, nsteps=51)
        out_rich = v09.price_batch_parallel_lr_richardson(
            empty_i, empty_f, empty_f, empty_f, empty_f, empty_f, empty_f, nsteps=51
        )
        for out in (out_v08, out_v09, out_rich):
            self.assertIsInstance(out, np.ndarray)
            self.assertEqual(out.shape, (0,))
            self.assertEqual(out.dtype, np.float64)

    def test_upfront_validation_errors(self):
        cp = np.array([1, -1], dtype=np.int8)
        S = np.array([100.0, 100.0], dtype=np.float64)
        K = np.array([95.0, 105.0], dtype=np.float64)
        r = np.array([0.045, 0.045], dtype=np.float64)
        T = np.array([0.5, 0.5], dtype=np.float64)
        sig = np.array([0.2, 0.2], dtype=np.float64)
        q = np.array([0.013, 0.013], dtype=np.float64)

        # Mismatched lengths
        with self.assertRaises(ValueError):
            v08.price_batch_shared_lattice(cp, S, np.array([95.0, 100.0, 105.0]), r, T, sig, q)
        with self.assertRaises(ValueError):
            v09.price_batch_parallel_lr(cp, S, np.array([95.0, 100.0, 105.0]), r, T, sig, q)
        with self.assertRaises(ValueError):
            v09.price_batch_parallel_lr_richardson(cp, S, np.array([95.0, 100.0, 105.0]), r, T, sig, q)

        # 2D arrays
        with self.assertRaises(ValueError):
            v08.price_batch_shared_lattice(cp, S.reshape(1, 2), K, r, T, sig, q)
        with self.assertRaises(ValueError):
            v09.price_batch_parallel_lr(cp, S.reshape(1, 2), K, r, T, sig, q)
        with self.assertRaises(ValueError):
            v09.price_batch_parallel_lr_richardson(cp, S.reshape(1, 2), K, r, T, sig, q)

        # Invalid callput values
        for bad_cp in ([0, 1], [2, -1], [-2, 1]):
            with self.assertRaises(ValueError):
                v08.price_batch_shared_lattice(bad_cp, S, K, r, T, sig, q)
            with self.assertRaises(ValueError):
                v09.price_batch_parallel_lr(bad_cp, S, K, r, T, sig, q)
            with self.assertRaises(ValueError):
                v09.price_batch_parallel_lr_richardson(bad_cp, S, K, r, T, sig, q)

        # Invalid nsteps
        for bad_n in (0, -5):
            with self.assertRaises(ValueError):
                v08.price_batch_shared_lattice(cp, S, K, r, T, sig, q, nsteps=bad_n)
            with self.assertRaises(ValueError):
                v09.price_batch_parallel_lr(cp, S, K, r, T, sig, q, nsteps=bad_n)
            with self.assertRaises(ValueError):
                v09.price_batch_parallel_lr_richardson(cp, S, K, r, T, sig, q, nsteps=bad_n)
        for even_n in (2, 50, 100):
            with self.assertRaises(ValueError):
                v09.price_batch_parallel_lr(cp, S, K, r, T, sig, q, nsteps=even_n)
            with self.assertRaises(ValueError):
                v09.price_batch_parallel_lr_richardson(cp, S, K, r, T, sig, q, nsteps=even_n)
        # Richardson requires odd nsteps >= 3 (nsteps == 1 has no valid N_half >= 1)
        with self.assertRaises(ValueError):
            v09.price_batch_parallel_lr_richardson(cp, S, K, r, T, sig, q, nsteps=1)

        # Invalid exercise
        with self.assertRaises(ValueError):
            v08.price_batch_shared_lattice(cp, S, K, r, T, sig, q, exercise="bermudan")
        with self.assertRaises(ValueError):
            v09.price_batch_parallel_lr(cp, S, K, r, T, sig, q, exercise="bermudan")
        with self.assertRaises(ValueError):
            v09.price_batch_parallel_lr_richardson(cp, S, K, r, T, sig, q, exercise="bermudan")

        # Invalid tree (v08)
        with self.assertRaises(ValueError):
            v08.price_batch_shared_lattice(cp, S, K, r, T, sig, q, tree="lr")

        # Invalid schedule (v09)
        with self.assertRaises(ValueError):
            v09.price_batch_parallel_lr(cp, S, K, r, T, sig, q, schedule="auto")
        with self.assertRaises(ValueError):
            v09.price_batch_parallel_lr_richardson(cp, S, K, r, T, sig, q, schedule="auto")

        # Invalid max_chunk_size (v08)
        for bad_chunk in (0, -4):
            with self.assertRaises(ValueError):
                v08.price_batch_shared_lattice(cp, S, K, r, T, sig, q, max_chunk_size=bad_chunk)

        # Invalid num_threads
        with self.assertRaises(ValueError):
            v08.price_batch_shared_lattice(cp, S, K, r, T, sig, q, num_threads=-1)
        with self.assertRaises(ValueError):
            v09.price_batch_parallel_lr(cp, S, K, r, T, sig, q, num_threads=-1)
        with self.assertRaises(ValueError):
            v09.price_batch_parallel_lr_richardson(cp, S, K, r, T, sig, q, num_threads=-1)


if __name__ == "__main__":
    unittest.main()
