"""Comprehensive unittest suite for Step 13 (v13): Multi-Step Register Fusion.

Verifies `v13_lr_multistep_fused` against `v09_batch_parallel_lr` across:
  1. Exact bit-for-bit parity when k_fuse=1
  2. Near-machine-precision parity across full 8,169-row SPY base and high-div
     chains (N in {21, 51, 101, 201}), extreme SPY rows and stratified_100 up
     to N=2001, American and European, plain LR and LR+Richardson
  3. Zone 3 vs. Permanent Cone Exit ablation consistency and telemetry schema
  4. Mid-superstep cone-exit edge cases for American Calls and Puts
  5. BBS safety guard (use_bbs=True bit-for-bit parity on active American trees)
  6. Degenerate, negative/zero/tiny-rate, weight-guard, log-space, invalid-row,
     small-N, broadcasting, and input validation edge cases
  7. OpenMP thread-count, schedule, permutation, and scalar-wrapper determinism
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

import v09_batch_parallel_lr as v09
import v13_lr_multistep_fused as v13


EXTREME_SPY_INDICES = (0, 51, 921, 3756, 4122, 5429, 8121, 8167)

TELEMETRY_KEYS = {
    "n_total",
    "n_valid",
    "n_degenerate_or_invalid",
    "n_lr_fallbacks",
    "n_non_straddling",
    "n_log_space",
    "n_can_fuse",
    "n_weight_guarded",
    "n_supersteps_zone3",
    "n_supersteps_cone_exit",
    "n_supersteps_european",
    "n_single_steps_active",
    "n_single_steps_remainder",
    "n_boundary_guard_fallbacks",
    "fused_nodes",
    "total_active_nodes",
    "fused_node_fraction",
}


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


def _slice_arrays(arrays, indices):
    """Slice a 7-tuple of contiguous chain arrays by index array."""
    idx = np.asarray(indices, dtype=np.intp)
    return tuple(np.ascontiguousarray(a[idx]) for a in arrays)


_CHAIN_CACHE = {}


def _load_chains():
    if not _CHAIN_CACHE:
        base_df = pd.read_parquet(DATA_DIR / "benchmark_chain.parquet")
        hdiv_df = pd.read_parquet(DATA_DIR / "benchmark_chain_high_div.parquet")
        strat_df = pd.read_parquet(DATA_DIR / "stratified_100_chain.parquet")
        strat_hdiv_df = pd.read_parquet(DATA_DIR / "stratified_100_high_div.parquet")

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


def _rmse(pred: np.ndarray, ref: np.ndarray) -> float:
    diff = pred - ref
    return float(np.sqrt(np.mean(diff * diff)))


class TestBitForBitKFuse1Parity(unittest.TestCase):
    """Section 6.1: k_fuse=1 must match v09 bit-for-bit (0.00e+00)."""

    @classmethod
    def setUpClass(cls):
        cls.chains = _load_chains()

    def test_k_fuse_1_plain_lr_bit_for_bit(self):
        for chain_key in ("strat", "strat_hdiv"):
            arrays = self.chains[chain_key]
            for exercise in ("american", "european"):
                for nsteps in (21, 51, 101):
                    p_v09 = v09.price_batch_parallel_lr(
                        *arrays,
                        nsteps=nsteps,
                        exercise=exercise,
                        use_bbs=False,
                        use_boundary=True,
                    )
                    p_v13 = v13.price_batch_lr_multistep_fused(
                        *arrays,
                        nsteps=nsteps,
                        exercise=exercise,
                        use_bbs=False,
                        use_boundary=True,
                        k_fuse=1,
                    )
                    self.assertTrue(
                        np.array_equal(p_v13, p_v09),
                        f"k_fuse=1 plain mismatch on {chain_key} {exercise} N={nsteps}: "
                        f"max_diff={np.max(np.abs(p_v13 - p_v09)):.3e}",
                    )

    def test_k_fuse_1_richardson_bit_for_bit(self):
        for chain_key in ("strat", "strat_hdiv"):
            arrays = self.chains[chain_key]
            for exercise in ("american", "european"):
                for nsteps in (21, 51, 101):
                    p_v09 = v09.price_batch_parallel_lr_richardson(
                        *arrays,
                        nsteps=nsteps,
                        exercise=exercise,
                        use_boundary=True,
                    )
                    p_v13 = v13.price_batch_lr_richardson_multistep_fused(
                        *arrays,
                        nsteps=nsteps,
                        exercise=exercise,
                        use_boundary=True,
                        k_fuse=1,
                    )
                    self.assertTrue(
                        np.array_equal(p_v13, p_v09),
                        f"k_fuse=1 Richardson mismatch on {chain_key} {exercise} N={nsteps}: "
                        f"max_diff={np.max(np.abs(p_v13 - p_v09)):.3e}",
                    )

    def test_unpruned_american_matches_v09_bit_for_bit(self):
        """With use_boundary=False, American runs exact unpruned 1-step loop."""
        for chain_key in ("strat", "strat_hdiv"):
            arrays = self.chains[chain_key]
            for k_fuse in (1, 2, 3, 4):
                p_v09 = v09.price_batch_parallel_lr(
                    *arrays, nsteps=51, exercise="american", use_boundary=False
                )
                p_v13 = v13.price_batch_lr_multistep_fused(
                    *arrays,
                    nsteps=51,
                    exercise="american",
                    use_boundary=False,
                    k_fuse=k_fuse,
                )
                self.assertTrue(
                    np.array_equal(p_v13, p_v09),
                    f"use_boundary=False American mismatch on {chain_key} k_fuse={k_fuse}",
                )


class TestNearMachinePrecisionParity(unittest.TestCase):
    """Section 6.2: Near-machine-precision parity for k_fuse in {2, 3, 4}."""

    @classmethod
    def setUpClass(cls):
        cls.chains = _load_chains()

    def _assert_parity(
        self,
        p_v13: np.ndarray,
        p_v09: np.ndarray,
        abs_tol: float,
        rel_tol: float,
        subpenny_tol: float,
        ctx: str,
        ref_price=None,
    ):
        self.assertEqual(p_v13.dtype, np.float64, f"Wrong dtype in {ctx}")
        self.assertEqual(p_v13.shape, p_v09.shape, f"Wrong shape in {ctx}")
        self.assertTrue(np.all(np.isfinite(p_v13)), f"Non-finite values in {ctx}")
        self.assertTrue(np.all(p_v13 >= 0.0), f"Negative price in {ctx}")

        abs_diff = np.abs(p_v13 - p_v09)
        max_abs = float(np.max(abs_diff))
        self.assertLessEqual(
            max_abs, abs_tol, f"max |v13 - v09|={max_abs:.3e} > {abs_tol:.1e} in {ctx}"
        )

        ge_penny = np.abs(p_v09) >= 1e-2
        if np.any(ge_penny):
            max_rel = float(np.max(abs_diff[ge_penny] / np.abs(p_v09[ge_penny])))
            self.assertLessEqual(
                max_rel,
                rel_tol,
                f"max rel diff={max_rel:.3e} > {rel_tol:.1e} in {ctx}",
            )

        sub_penny = ~ge_penny
        if np.any(sub_penny):
            max_sub = float(np.max(abs_diff[sub_penny]))
            self.assertLessEqual(
                max_sub,
                subpenny_tol,
                f"sub-penny max diff={max_sub:.3e} > {subpenny_tol:.1e} in {ctx}",
            )

        if ref_price is not None:
            rmse_diff = abs(_rmse(p_v13, ref_price) - _rmse(p_v09, ref_price))
            self.assertLessEqual(
                rmse_diff,
                1e-12,
                f"|RMSE(v13) - RMSE(v09)|={rmse_diff:.3e} > 1e-12 in {ctx}",
            )

    def test_full_8169_chains_n_up_to_201(self):
        for chain_key, ref_key in (("base", "base_ref"), ("hdiv", "hdiv_ref")):
            arrays = self.chains[chain_key]
            ref_price = self.chains[ref_key]
            for exercise in ("american", "european"):
                ref_arg = ref_price if exercise == "american" else None
                for nsteps in (21, 51, 101, 201):
                    p09_plain = v09.price_batch_parallel_lr(
                        *arrays, nsteps=nsteps, exercise=exercise
                    )
                    p09_rich = v09.price_batch_parallel_lr_richardson(
                        *arrays, nsteps=nsteps, exercise=exercise
                    )
                    for k_fuse in (2, 3, 4):
                        p13_plain = v13.price_batch_lr_multistep_fused(
                            *arrays, nsteps=nsteps, exercise=exercise, k_fuse=k_fuse
                        )
                        self._assert_parity(
                            p13_plain,
                            p09_plain,
                            abs_tol=1e-11,
                            rel_tol=5e-14,
                            subpenny_tol=1e-12,
                            ctx=f"full {chain_key} plain {exercise} N={nsteps} K={k_fuse}",
                            ref_price=ref_arg,
                        )
                        p13_rich = v13.price_batch_lr_richardson_multistep_fused(
                            *arrays, nsteps=nsteps, exercise=exercise, k_fuse=k_fuse
                        )
                        self._assert_parity(
                            p13_rich,
                            p09_rich,
                            abs_tol=1e-11,
                            rel_tol=5e-14,
                            subpenny_tol=1e-12,
                            ctx=f"full {chain_key} rich {exercise} N={nsteps} K={k_fuse}",
                            ref_price=ref_arg,
                        )

    def test_extreme_spy_rows_and_stratified_up_to_n2001(self):
        slices = [
            ("strat", self.chains["strat"], self.chains["strat_ref"]),
            ("strat_hdiv", self.chains["strat_hdiv"], self.chains["strat_hdiv_ref"]),
            (
                "extreme_base",
                _slice_arrays(self.chains["base"], EXTREME_SPY_INDICES),
                None,
            ),
            (
                "extreme_hdiv",
                _slice_arrays(self.chains["hdiv"], EXTREME_SPY_INDICES),
                None,
            ),
        ]
        for label, arrays, ref_price in slices:
            for exercise in ("american", "european"):
                ref_arg = ref_price if exercise == "american" else None
                for nsteps in (51, 501, 2001):
                    p09_plain = v09.price_batch_parallel_lr(
                        *arrays, nsteps=nsteps, exercise=exercise
                    )
                    p09_rich = v09.price_batch_parallel_lr_richardson(
                        *arrays, nsteps=nsteps, exercise=exercise
                    )
                    for k_fuse in (2, 3, 4):
                        p13_plain = v13.price_batch_lr_multistep_fused(
                            *arrays, nsteps=nsteps, exercise=exercise, k_fuse=k_fuse
                        )
                        self._assert_parity(
                            p13_plain,
                            p09_plain,
                            abs_tol=1e-10,
                            rel_tol=5e-13,
                            subpenny_tol=1e-11,
                            ctx=f"{label} plain {exercise} N={nsteps} K={k_fuse}",
                            ref_price=ref_arg,
                        )
                        p13_rich = v13.price_batch_lr_richardson_multistep_fused(
                            *arrays, nsteps=nsteps, exercise=exercise, k_fuse=k_fuse
                        )
                        self._assert_parity(
                            p13_rich,
                            p09_rich,
                            abs_tol=1e-10,
                            rel_tol=5e-13,
                            subpenny_tol=1e-11,
                            ctx=f"{label} rich {exercise} N={nsteps} K={k_fuse}",
                            ref_price=ref_arg,
                        )


class TestZone3AblationAndTelemetry(unittest.TestCase):
    """Section 6.3 & 5.3: Zone 3 ablation consistency and telemetry invariants."""

    @classmethod
    def setUpClass(cls):
        cls.chains = _load_chains()

    def test_zone3_ablation_parity_and_telemetry(self):
        for chain_key in ("strat", "strat_hdiv"):
            arrays = self.chains[chain_key]
            p09_plain = v09.price_batch_parallel_lr(
                *arrays, nsteps=101, exercise="american"
            )
            p09_rich = v09.price_batch_parallel_lr_richardson(
                *arrays, nsteps=101, exercise="american"
            )
            for fuse_zone3 in (False, True):
                for k_fuse in (2, 3, 4):
                    p13_plain = v13.price_batch_lr_multistep_fused(
                        *arrays,
                        nsteps=101,
                        exercise="american",
                        k_fuse=k_fuse,
                        fuse_zone3=fuse_zone3,
                    )
                    p13_rich = v13.price_batch_lr_richardson_multistep_fused(
                        *arrays,
                        nsteps=101,
                        exercise="american",
                        k_fuse=k_fuse,
                        fuse_zone3=fuse_zone3,
                    )
                    self.assertLessEqual(
                        float(np.max(np.abs(p13_plain - p09_plain))), 1e-11
                    )
                    self.assertLessEqual(
                        float(np.max(np.abs(p13_rich - p09_rich))), 1e-11
                    )

            tel_on = v13.collect_fusion_telemetry(
                *arrays, nsteps=101, exercise="american", k_fuse=4, fuse_zone3=True
            )
            tel_off = v13.collect_fusion_telemetry(
                *arrays, nsteps=101, exercise="american", k_fuse=4, fuse_zone3=False
            )

            for tel in (tel_on, tel_off):
                self.assertEqual(set(tel.keys()), TELEMETRY_KEYS)
                self.assertEqual(tel["n_total"], 100)
                self.assertEqual(
                    tel["n_total"], tel["n_valid"] + tel["n_degenerate_or_invalid"]
                )
                self.assertEqual(tel["n_boundary_guard_fallbacks"], 0)
                self.assertGreaterEqual(tel["fused_node_fraction"], 0.0)
                self.assertLessEqual(tel["fused_node_fraction"], 1.0)

            self.assertGreater(tel_on["n_supersteps_zone3"], 0)
            self.assertEqual(tel_off["n_supersteps_zone3"], 0)
            self.assertGreater(
                tel_on["fused_node_fraction"], tel_off["fused_node_fraction"]
            )
            self.assertGreater(tel_on["fused_node_fraction"], 0.5)

    def test_telemetry_european_and_k_fuse_1(self):
        arrays = self.chains["strat"]
        tel_eu = v13.collect_fusion_telemetry(
            *arrays, nsteps=101, exercise="european", k_fuse=4
        )
        self.assertEqual(set(tel_eu.keys()), TELEMETRY_KEYS)
        self.assertGreater(tel_eu["n_supersteps_european"], 0)
        self.assertEqual(tel_eu["n_supersteps_zone3"], 0)
        self.assertEqual(tel_eu["n_supersteps_cone_exit"], 0)
        self.assertEqual(tel_eu["n_boundary_guard_fallbacks"], 0)
        self.assertGreater(tel_eu["fused_node_fraction"], 0.9)

        tel_k1 = v13.collect_fusion_telemetry(
            *arrays, nsteps=101, exercise="american", k_fuse=1
        )
        self.assertEqual(tel_k1["n_can_fuse"], 0)
        self.assertEqual(tel_k1["n_supersteps_zone3"], 0)
        self.assertEqual(tel_k1["n_supersteps_cone_exit"], 0)
        self.assertEqual(tel_k1["n_supersteps_european"], 0)
        self.assertEqual(tel_k1["fused_nodes"], 0)
        self.assertEqual(tel_k1["fused_node_fraction"], 0.0)

    def test_telemetry_zero_division_safety(self):
        # Empty batch
        empty_cp = np.empty(0, dtype=np.int8)
        empty_f = np.empty(0, dtype=np.float64)
        tel_empty = v13.collect_fusion_telemetry(
            empty_cp, empty_f, empty_f, empty_f, empty_f, empty_f, empty_f, nsteps=51
        )
        self.assertEqual(set(tel_empty.keys()), TELEMETRY_KEYS)
        self.assertEqual(tel_empty["n_total"], 0)
        self.assertEqual(tel_empty["total_active_nodes"], 0)
        self.assertEqual(tel_empty["fused_node_fraction"], 0.0)

        # All-degenerate and all-invalid rows
        cp = np.array([1, -1, 1, -1], dtype=np.int8)
        S = np.array([100.0, 100.0, -5.0, np.nan], dtype=np.float64)
        K = np.array([100.0, 100.0, 100.0, 100.0], dtype=np.float64)
        r = np.array([0.05, 0.05, 0.05, 0.05], dtype=np.float64)
        T = np.array([0.0, 1.0, 1.0, 1.0], dtype=np.float64)
        sig = np.array([0.2, 0.0, 0.2, 0.2], dtype=np.float64)
        q = np.array([0.01, 0.01, 0.01, 0.01], dtype=np.float64)
        tel_deg = v13.collect_fusion_telemetry(cp, S, K, r, T, sig, q, nsteps=51)
        self.assertEqual(tel_deg["n_total"], 4)
        self.assertEqual(tel_deg["n_valid"], 0)
        self.assertEqual(tel_deg["n_degenerate_or_invalid"], 4)
        self.assertEqual(tel_deg["total_active_nodes"], 0)
        self.assertEqual(tel_deg["fused_node_fraction"], 0.0)
        self.assertTrue(math.isfinite(tel_deg["fused_node_fraction"]))

    def test_telemetry_full_chains_zero_guard_fallbacks_and_weight_guard(self):
        tel_base_51 = v13.collect_fusion_telemetry(
            *self.chains["base"], nsteps=51, exercise="american", k_fuse=4
        )
        self.assertEqual(tel_base_51["n_total"], 8169)
        self.assertEqual(tel_base_51["n_boundary_guard_fallbacks"], 0)
        self.assertEqual(tel_base_51["n_lr_fallbacks"], 0)
        self.assertGreater(tel_base_51["n_weight_guarded"], 0)

        tel_base_201 = v13.collect_fusion_telemetry(
            *self.chains["base"], nsteps=201, exercise="american", k_fuse=4
        )
        self.assertEqual(tel_base_201["n_boundary_guard_fallbacks"], 0)
        self.assertEqual(tel_base_201["n_weight_guarded"], 0)

        tel_hdiv_51 = v13.collect_fusion_telemetry(
            *self.chains["hdiv"], nsteps=51, exercise="american", k_fuse=4
        )
        self.assertEqual(tel_hdiv_51["n_boundary_guard_fallbacks"], 0)
        self.assertGreater(tel_hdiv_51["n_non_straddling"], 0)
        self.assertGreater(tel_hdiv_51["n_supersteps_zone3"], 0)

    def test_min_fuse_len_sensitivity_and_parity(self):
        arrays = self.chains["strat_hdiv"]
        p09 = v09.price_batch_parallel_lr(*arrays, nsteps=101, exercise="american")
        prev_supersteps = None
        for min_len in (1, 4, 8, 16, 32):
            p13 = v13.price_batch_lr_multistep_fused(
                *arrays, nsteps=101, exercise="american", k_fuse=4, min_fuse_len=min_len
            )
            self.assertLessEqual(float(np.max(np.abs(p13 - p09))), 1e-11)
            tel = v13.collect_fusion_telemetry(
                *arrays, nsteps=101, exercise="american", k_fuse=4, min_fuse_len=min_len
            )
            self.assertEqual(tel["n_boundary_guard_fallbacks"], 0)
            if prev_supersteps is not None:
                self.assertLessEqual(tel["n_supersteps_zone3"], prev_supersteps)
            prev_supersteps = tel["n_supersteps_zone3"]


class TestMidSuperstepConeExit(unittest.TestCase):
    """Section 6.4: Mid-superstep cone-exit edge cases for Calls and Puts."""

    def test_american_call_mid_superstep_cone_exit(self):
        # Strikes across [80..160] with q=0.03, r=0.04 hit k0 == m and k0 == m - 1
        # and exit the early-exercise cone across substeps s = 1..4 of a K-step superstep.
        strikes = np.array([80.0, 100.0, 120.0, 140.0, 160.0], dtype=np.float64)
        n = len(strikes)
        cp = np.ones(n, dtype=np.int8)
        S = np.full(n, 100.0, dtype=np.float64)
        r = np.full(n, 0.04, dtype=np.float64)
        T = np.full(n, 1.0, dtype=np.float64)
        sig = np.full(n, 0.25, dtype=np.float64)
        q = np.full(n, 0.03, dtype=np.float64)

        for nsteps in (49, 51, 53, 55):
            p09_plain = v09.price_batch_parallel_lr(
                cp, S, strikes, r, T, sig, q, nsteps=nsteps, exercise="american"
            )
            p09_rich = v09.price_batch_parallel_lr_richardson(
                cp, S, strikes, r, T, sig, q, nsteps=nsteps, exercise="american"
            )
            for k_fuse in (2, 3, 4):
                for min_len in (1, 4, 8):
                    p13_plain = v13.price_batch_lr_multistep_fused(
                        cp, S, strikes, r, T, sig, q,
                        nsteps=nsteps, exercise="american",
                        k_fuse=k_fuse, min_fuse_len=min_len,
                    )
                    p13_rich = v13.price_batch_lr_richardson_multistep_fused(
                        cp, S, strikes, r, T, sig, q,
                        nsteps=nsteps, exercise="american",
                        k_fuse=k_fuse, min_fuse_len=min_len,
                    )
                    self.assertLessEqual(
                        float(np.max(np.abs(p13_plain - p09_plain))), 1e-12
                    )
                    self.assertLessEqual(
                        float(np.max(np.abs(p13_rich - p09_rich))), 1e-12
                    )

            tel = v13.collect_fusion_telemetry(
                cp, S, strikes, r, T, sig, q,
                nsteps=nsteps, exercise="american", k_fuse=4, min_fuse_len=1,
            )
            self.assertEqual(tel["n_boundary_guard_fallbacks"], 0)
            self.assertGreater(tel["n_supersteps_zone3"], 0)
            self.assertGreater(tel["n_supersteps_cone_exit"], 0)

    def test_american_put_mid_superstep_cone_exit(self):
        # Strikes across [60..140] with r=0.01, q=0.02 hit k0 in {0, 1, 2, 3}
        # and exit the early-exercise cone mid-superstep when k0 < K.
        strikes = np.array([60.0, 80.0, 100.0, 120.0, 140.0], dtype=np.float64)
        n = len(strikes)
        cp = np.full(n, -1, dtype=np.int8)
        S = np.full(n, 100.0, dtype=np.float64)
        r = np.full(n, 0.01, dtype=np.float64)
        T = np.full(n, 1.0, dtype=np.float64)
        sig = np.full(n, 0.25, dtype=np.float64)
        q = np.full(n, 0.02, dtype=np.float64)

        for nsteps in (49, 51, 53, 55):
            p09_plain = v09.price_batch_parallel_lr(
                cp, S, strikes, r, T, sig, q, nsteps=nsteps, exercise="american"
            )
            p09_rich = v09.price_batch_parallel_lr_richardson(
                cp, S, strikes, r, T, sig, q, nsteps=nsteps, exercise="american"
            )
            for k_fuse in (2, 3, 4):
                for min_len in (1, 4, 8):
                    p13_plain = v13.price_batch_lr_multistep_fused(
                        cp, S, strikes, r, T, sig, q,
                        nsteps=nsteps, exercise="american",
                        k_fuse=k_fuse, min_fuse_len=min_len,
                    )
                    p13_rich = v13.price_batch_lr_richardson_multistep_fused(
                        cp, S, strikes, r, T, sig, q,
                        nsteps=nsteps, exercise="american",
                        k_fuse=k_fuse, min_fuse_len=min_len,
                    )
                    self.assertLessEqual(
                        float(np.max(np.abs(p13_plain - p09_plain))), 1e-12
                    )
                    self.assertLessEqual(
                        float(np.max(np.abs(p13_rich - p09_rich))), 1e-12
                    )

            tel = v13.collect_fusion_telemetry(
                cp, S, strikes, r, T, sig, q,
                nsteps=nsteps, exercise="american", k_fuse=4, min_fuse_len=1,
            )
            self.assertEqual(tel["n_boundary_guard_fallbacks"], 0)
            self.assertGreater(tel["n_supersteps_zone3"], 0)
            self.assertGreater(tel["n_supersteps_cone_exit"], 0)


class TestBBSSafetyGuard(unittest.TestCase):
    """Section 6.5: Active American BBS must never activate plain-tree fusion or cone exit."""

    @classmethod
    def setUpClass(cls):
        cls.chains = _load_chains()

    def test_active_american_bbs_bit_for_bit_vs_v09(self):
        for chain_key in ("strat", "strat_hdiv"):
            arrays = self.chains[chain_key]
            for nsteps in (21, 51, 101):
                p09 = v09.price_batch_parallel_lr(
                    *arrays, nsteps=nsteps, exercise="american", use_bbs=True
                )
                for k_fuse in (1, 2, 3, 4):
                    p13 = v13.price_batch_lr_multistep_fused(
                        *arrays,
                        nsteps=nsteps,
                        exercise="american",
                        use_bbs=True,
                        k_fuse=k_fuse,
                    )
                    self.assertTrue(
                        np.array_equal(p13, p09),
                        f"Active American BBS mismatch on {chain_key} N={nsteps} K={k_fuse}: "
                        f"max_diff={np.max(np.abs(p13 - p09)):.3e}",
                    )

    def test_european_bbs_and_merton_shortcut_bbs_parity(self):
        arrays = self.chains["strat"]
        for nsteps in (21, 51, 101):
            p09_eu = v09.price_batch_parallel_lr(
                *arrays, nsteps=nsteps, exercise="european", use_bbs=True
            )
            p13_eu_k1 = v13.price_batch_lr_multistep_fused(
                *arrays, nsteps=nsteps, exercise="european", use_bbs=True, k_fuse=1
            )
            self.assertTrue(np.array_equal(p13_eu_k1, p09_eu))
            for k_fuse in (2, 3, 4):
                p13_eu = v13.price_batch_lr_multistep_fused(
                    *arrays,
                    nsteps=nsteps,
                    exercise="european",
                    use_bbs=True,
                    k_fuse=k_fuse,
                )
                self.assertLessEqual(
                    float(np.max(np.abs(p13_eu - p09_eu))), 1e-11
                )

        # Synthetic Merton-shortcut American BBS rows (eff_american=False -> European BBS fusion)
        cp = np.array([1, 1, -1, -1], dtype=np.int8)
        S = np.array([100.0, 110.0, 100.0, 90.0], dtype=np.float64)
        K = np.array([100.0, 95.0, 100.0, 105.0], dtype=np.float64)
        r = np.array([0.05, 0.03, 0.0, -0.02], dtype=np.float64)
        T = np.array([1.0, 0.5, 1.0, 0.5], dtype=np.float64)
        sig = np.array([0.25, 0.30, 0.25, 0.30], dtype=np.float64)
        q = np.array([0.0, 0.0, 0.04, 0.03], dtype=np.float64)

        p09_m = v09.price_batch_parallel_lr(
            cp, S, K, r, T, sig, q,
            nsteps=51, exercise="american", use_bbs=True, use_boundary=True,
        )
        p13_m_k1 = v13.price_batch_lr_multistep_fused(
            cp, S, K, r, T, sig, q,
            nsteps=51, exercise="american", use_bbs=True, use_boundary=True, k_fuse=1,
        )
        self.assertTrue(np.array_equal(p13_m_k1, p09_m))
        for k_fuse in (2, 3, 4):
            p13_m = v13.price_batch_lr_multistep_fused(
                cp, S, K, r, T, sig, q,
                nsteps=51, exercise="american", use_bbs=True, use_boundary=True, k_fuse=k_fuse,
            )
            self.assertLessEqual(float(np.max(np.abs(p13_m - p09_m))), 1e-11)

        # nsteps=1 with use_bbs=True (direct 1-step BS shortcut)
        p09_n1 = v09.price_batch_parallel_lr(
            cp, S, K, r, T, sig, q, nsteps=1, exercise="american", use_bbs=True
        )
        p13_n1 = v13.price_batch_lr_multistep_fused(
            cp, S, K, r, T, sig, q, nsteps=1, exercise="american", use_bbs=True, k_fuse=4
        )
        self.assertTrue(np.array_equal(p13_n1, p09_n1))


class TestEdgeCasesAndNumericalGuards(unittest.TestCase):
    """Section 6.6: Degenerate, rate, weight-guard, log-space, invalid, and small-N cases."""

    @classmethod
    def setUpClass(cls):
        cls.chains = _load_chains()

    def test_degenerate_t0_and_sigma0_exact_match(self):
        # Includes interior American optimum when r != q and q != 0
        cp = np.array([1, -1, 1, -1, 1, -1], dtype=np.int8)
        S = np.array([110.0, 90.0, 100.0, 100.0, 120.0, 80.0], dtype=np.float64)
        K = np.array([100.0, 100.0, 100.0, 100.0, 100.0, 100.0], dtype=np.float64)
        r = np.array([0.05, 0.05, 0.02, 0.08, 0.01, 0.06], dtype=np.float64)
        T = np.array([0.0, 0.0, 2.0, 2.0, 3.0, 3.0], dtype=np.float64)
        sig = np.array([0.25, 0.25, 0.0, 0.0, 0.0, 0.0], dtype=np.float64)
        q = np.array([0.02, 0.02, 0.08, 0.02, 0.05, 0.01], dtype=np.float64)

        for exercise in ("american", "european"):
            p09_plain = v09.price_batch_parallel_lr(
                cp, S, K, r, T, sig, q, nsteps=51, exercise=exercise
            )
            p09_rich = v09.price_batch_parallel_lr_richardson(
                cp, S, K, r, T, sig, q, nsteps=51, exercise=exercise
            )
            for k_fuse in (1, 2, 3, 4):
                p13_plain = v13.price_batch_lr_multistep_fused(
                    cp, S, K, r, T, sig, q, nsteps=51, exercise=exercise, k_fuse=k_fuse
                )
                p13_rich = v13.price_batch_lr_richardson_multistep_fused(
                    cp, S, K, r, T, sig, q, nsteps=51, exercise=exercise, k_fuse=k_fuse
                )
                self.assertTrue(np.array_equal(p13_plain, p09_plain))
                self.assertTrue(np.array_equal(p13_rich, p09_rich))

    def test_zero_negative_and_tiny_rates(self):
        # Covers r=0, q=0, r<0, q<0, tiny positive r/q (ULP guard), and Merton shortcuts
        cases = [
            (1, 100.0, 100.0, 0.0, 1.0, 0.25, 0.0),
            (-1, 100.0, 100.0, 0.0, 1.0, 0.25, 0.0),
            (1, 100.0, 95.0, 0.05, 1.0, 0.25, 0.0),
            (-1, 100.0, 105.0, 0.0, 1.0, 0.25, 0.04),
            (1, 100.0, 100.0, -0.02, 1.0, 0.25, 0.03),
            (-1, 100.0, 100.0, -0.02, 1.0, 0.25, 0.03),
            (1, 100.0, 100.0, 0.03, 1.0, 0.25, -0.02),
            (-1, 100.0, 100.0, 0.03, 1.0, 0.25, -0.02),
            (1, 100.0, 100.0, 0.05, 1.0, 0.25, 1e-13),
            (-1, 100.0, 100.0, 1e-13, 1.0, 0.25, 0.05),
        ]
        cp = np.array([c[0] for c in cases], dtype=np.int8)
        S = np.array([c[1] for c in cases], dtype=np.float64)
        K = np.array([c[2] for c in cases], dtype=np.float64)
        r = np.array([c[3] for c in cases], dtype=np.float64)
        T = np.array([c[4] for c in cases], dtype=np.float64)
        sig = np.array([c[5] for c in cases], dtype=np.float64)
        q = np.array([c[6] for c in cases], dtype=np.float64)

        for exercise in ("american", "european"):
            p09_plain = v09.price_batch_parallel_lr(
                cp, S, K, r, T, sig, q, nsteps=51, exercise=exercise
            )
            p09_rich = v09.price_batch_parallel_lr_richardson(
                cp, S, K, r, T, sig, q, nsteps=51, exercise=exercise
            )
            for k_fuse in (1, 2, 3, 4):
                p13_plain = v13.price_batch_lr_multistep_fused(
                    cp, S, K, r, T, sig, q, nsteps=51, exercise=exercise, k_fuse=k_fuse
                )
                p13_rich = v13.price_batch_lr_richardson_multistep_fused(
                    cp, S, K, r, T, sig, q, nsteps=51, exercise=exercise, k_fuse=k_fuse
                )
                self.assertTrue(np.all(np.isfinite(p13_plain)))
                self.assertTrue(np.all(np.isfinite(p13_rich)))
                if k_fuse == 1:
                    self.assertTrue(np.array_equal(p13_plain, p09_plain))
                    self.assertTrue(np.array_equal(p13_rich, p09_rich))
                else:
                    self.assertLessEqual(
                        float(np.max(np.abs(p13_plain - p09_plain))), 1e-11
                    )
                    self.assertLessEqual(
                        float(np.max(np.abs(p13_rich - p09_rich))), 1e-11
                    )

        # Verify Merton no-exercise shortcut routes American rows into European fusion
        tel_merton = v13.collect_fusion_telemetry(
            np.array([1, -1], dtype=np.int8),
            np.array([100.0, 100.0]),
            np.array([100.0, 100.0]),
            np.array([0.05, 0.0]),
            np.array([1.0, 1.0]),
            np.array([0.25, 0.25]),
            np.array([0.0, 0.03]),
            nsteps=51,
            exercise="american",
            k_fuse=4,
        )
        self.assertGreater(tel_merton["n_supersteps_european"], 0)
        self.assertEqual(tel_merton["n_supersteps_zone3"], 0)

    def test_extreme_weight_underflow_and_overflow_guards(self):
        # 1. Real SPY underflow rows: idx=5429 at N=51 (w_d ~ 5.9e-271) and idx=921 at N=21 (w_d = 0)
        base = self.chains["base"]
        for row_idx, nsteps in ((5429, 51), (921, 21)):
            row = _slice_arrays(base, [row_idx])
            p09 = v09.price_batch_parallel_lr(*row, nsteps=nsteps, exercise="american")
            p13 = v13.price_batch_lr_multistep_fused(
                *row, nsteps=nsteps, exercise="american", k_fuse=4
            )
            self.assertTrue(np.all(np.isfinite(p13)))
            self.assertTrue(np.array_equal(p13, p09))
            tel = v13.collect_fusion_telemetry(
                *row, nsteps=nsteps, exercise="american", k_fuse=4
            )
            self.assertEqual(tel["n_weight_guarded"], 1)
            self.assertEqual(tel["n_can_fuse"], 0)

        # 2. Synthetic extreme negative rates:
        #    - r=q=-500, N=3 gives w_u, w_d ~ 1.2e72 > 1e70 (would overflow w^4 without guard)
        #    - r=-500, q=0.01, N=51 gives w_u = 0.0 < 1e-70
        for r_val, q_val, nsteps in ((-500.0, -500.0, 3), (-500.0, 0.01, 51)):
            cp = np.array([1, -1], dtype=np.int8)
            S = np.array([100.0, 100.0], dtype=np.float64)
            K = np.array([100.0, 100.0], dtype=np.float64)
            r = np.array([r_val, r_val], dtype=np.float64)
            T = np.array([1.0, 1.0], dtype=np.float64)
            sig = np.array([0.25, 0.25], dtype=np.float64)
            q = np.array([q_val, q_val], dtype=np.float64)
            for exercise in ("american", "european"):
                p09 = v09.price_batch_parallel_lr(
                    cp, S, K, r, T, sig, q, nsteps=nsteps, exercise=exercise
                )
                for k_fuse in (2, 3, 4):
                    p13 = v13.price_batch_lr_multistep_fused(
                        cp, S, K, r, T, sig, q,
                        nsteps=nsteps, exercise=exercise, k_fuse=k_fuse,
                    )
                    self.assertTrue(np.all(np.isfinite(p13)))
                    self.assertTrue(np.array_equal(p13, p09))
            tel = v13.collect_fusion_telemetry(
                cp, S, K, r, T, sig, q, nsteps=nsteps, exercise="european", k_fuse=4
            )
            self.assertEqual(tel["n_weight_guarded"], 2)
            self.assertEqual(tel["n_can_fuse"], 0)

    def test_log_space_overflow_fallback_path(self):
        # sigma=18.0, T=5.0, N=51 triggers N * |log_ratio| > 680 while max_log_s < 700
        cp = np.array([1, -1], dtype=np.int8)
        S = np.array([100.0, 100.0], dtype=np.float64)
        K = np.array([100.0, 100.0], dtype=np.float64)
        r = np.array([0.05, 0.05], dtype=np.float64)
        T = np.array([5.0, 5.0], dtype=np.float64)
        sig = np.array([18.0, 18.0], dtype=np.float64)
        q = np.array([0.01, 0.01], dtype=np.float64)

        for exercise in ("european", "american"):
            p09 = v09.price_batch_parallel_lr(
                cp, S, K, r, T, sig, q, nsteps=51, exercise=exercise
            )
            self.assertTrue(np.all(np.isfinite(p09)))
            for k_fuse in (1, 2, 3, 4):
                p13 = v13.price_batch_lr_multistep_fused(
                    cp, S, K, r, T, sig, q,
                    nsteps=51, exercise=exercise, k_fuse=k_fuse,
                )
                self.assertTrue(np.all(np.isfinite(p13)))
                if k_fuse == 1 or exercise == "american":
                    self.assertTrue(np.array_equal(p13, p09))
                else:
                    self.assertLessEqual(
                        float(np.max(np.abs(p13 - p09))), 1e-11
                    )

        tel_eu = v13.collect_fusion_telemetry(
            cp, S, K, r, T, sig, q, nsteps=51, exercise="european", k_fuse=4
        )
        self.assertEqual(tel_eu["n_log_space"], 2)
        self.assertGreater(tel_eu["n_supersteps_european"], 0)

        # True spot overflow (max_log_s > 700) must return NaN identically to v09
        p09_ovf = v09.price_single_lr(1, 100.0, 100.0, 0.05, 5.0, 25.0, 0.01, nsteps=51)
        p13_ovf = v13.price_single_lr_multistep_fused(
            1, 100.0, 100.0, 0.05, 5.0, 25.0, 0.01, nsteps=51, k_fuse=4
        )
        self.assertTrue(math.isnan(p09_ovf))
        self.assertTrue(math.isnan(p13_ovf))

    def test_invalid_rows_return_nan_without_tainting_neighbors(self):
        # Mix valid rows with every invalid input category
        cp = np.array([1, -1, 1, -1, 1, -1, 1, -1, 1, -1], dtype=np.int8)
        S = np.array(
            [100.0, 0.0, -10.0, 100.0, 100.0, 100.0, 100.0, np.nan, np.inf, 100.0],
            dtype=np.float64,
        )
        K = np.array(
            [100.0, 100.0, 100.0, 0.0, -5.0, 100.0, 100.0, 100.0, 100.0, 95.0],
            dtype=np.float64,
        )
        r = np.array(
            [0.05, 0.05, 0.05, 0.05, 0.05, 0.05, 0.05, 0.05, 0.05, 0.04],
            dtype=np.float64,
        )
        T = np.array(
            [1.0, 1.0, 1.0, 1.0, 1.0, -0.5, 1.0, 1.0, 1.0, 0.75],
            dtype=np.float64,
        )
        sig = np.array(
            [0.25, 0.25, 0.25, 0.25, 0.25, 0.25, -0.2, 0.25, 0.25, 0.30],
            dtype=np.float64,
        )
        q = np.array(
            [0.02, 0.02, 0.02, 0.02, 0.02, 0.02, 0.02, 0.02, 0.02, 0.03],
            dtype=np.float64,
        )
        valid_mask = np.array(
            [True, False, False, False, False, False, False, False, False, True]
        )

        for fn_v09, fn_v13 in (
            (v09.price_batch_parallel_lr, v13.price_batch_lr_multistep_fused),
            (
                v09.price_batch_parallel_lr_richardson,
                v13.price_batch_lr_richardson_multistep_fused,
            ),
        ):
            p09 = fn_v09(cp, S, K, r, T, sig, q, nsteps=51, exercise="american")
            for parallel in (False, True):
                p13 = fn_v13(
                    cp, S, K, r, T, sig, q,
                    nsteps=51, exercise="american", k_fuse=4, parallel=parallel,
                )
                self.assertTrue(np.all(np.isnan(p13[~valid_mask])))
                self.assertTrue(np.all(np.isfinite(p13[valid_mask])))
                self.assertLessEqual(
                    float(np.max(np.abs(p13[valid_mask] - p09[valid_mask]))), 1e-11
                )

    def test_small_odd_nsteps_remainders(self):
        cp = np.array([1, -1, 1, -1], dtype=np.int8)
        S = np.array([100.0, 100.0, 110.0, 90.0], dtype=np.float64)
        K = np.array([100.0, 100.0, 95.0, 105.0], dtype=np.float64)
        r = np.array([0.05, 0.05, 0.04, 0.04], dtype=np.float64)
        T = np.array([1.0, 1.0, 0.5, 0.5], dtype=np.float64)
        sig = np.array([0.25, 0.25, 0.30, 0.30], dtype=np.float64)
        q = np.array([0.02, 0.02, 0.05, 0.02], dtype=np.float64)

        for exercise in ("american", "european"):
            for nsteps in (1, 3, 5, 7, 9):
                p09 = v09.price_batch_parallel_lr(
                    cp, S, K, r, T, sig, q, nsteps=nsteps, exercise=exercise
                )
                for k_fuse in (1, 2, 3, 4):
                    p13 = v13.price_batch_lr_multistep_fused(
                        cp, S, K, r, T, sig, q,
                        nsteps=nsteps, exercise=exercise, k_fuse=k_fuse, min_fuse_len=1,
                    )
                    self.assertLessEqual(float(np.max(np.abs(p13 - p09))), 1e-12)

            for nsteps in (3, 5, 7, 9):
                p09_r = v09.price_batch_parallel_lr_richardson(
                    cp, S, K, r, T, sig, q, nsteps=nsteps, exercise=exercise
                )
                for k_fuse in (1, 2, 3, 4):
                    p13_r = v13.price_batch_lr_richardson_multistep_fused(
                        cp, S, K, r, T, sig, q,
                        nsteps=nsteps, exercise=exercise, k_fuse=k_fuse, min_fuse_len=1,
                    )
                    self.assertLessEqual(float(np.max(np.abs(p13_r - p09_r))), 1e-12)

    def test_empty_single_and_broadcast_inputs(self):
        empty_cp = np.empty(0, dtype=np.int8)
        empty_f = np.empty(0, dtype=np.float64)
        for fn in (
            v13.price_batch_lr_multistep_fused,
            v13.price_batch_lr_richardson_multistep_fused,
        ):
            out = fn(empty_cp, empty_f, empty_f, empty_f, empty_f, empty_f, empty_f)
            self.assertEqual(out.shape, (0,))
            self.assertEqual(out.dtype, np.float64)

        # All-scalar inputs -> shape (1,)
        out_scalar = v13.price_batch_lr_multistep_fused(
            1, 100.0, 100.0, 0.05, 1.0, 0.25, 0.02, nsteps=51, k_fuse=4
        )
        self.assertEqual(out_scalar.shape, (1,))
        p_single = v13.price_single_lr_multistep_fused(
            1, 100.0, 100.0, 0.05, 1.0, 0.25, 0.02, nsteps=51, k_fuse=4
        )
        self.assertEqual(out_scalar[0], p_single)

        # Mixed scalar + 1D length-1 + 1D length-4 broadcasting
        Ks = np.array([90.0, 100.0, 110.0, 120.0], dtype=np.float64)
        out_b = v13.price_batch_lr_richardson_multistep_fused(
            -1, np.array([100.0]), Ks, 0.05, 1.0, 0.25, 0.02, nsteps=51, k_fuse=4
        )
        p09_b = v09.price_batch_parallel_lr_richardson(
            -1, np.array([100.0]), Ks, 0.05, 1.0, 0.25, 0.02, nsteps=51
        )
        self.assertEqual(out_b.shape, (4,))
        self.assertLessEqual(float(np.max(np.abs(out_b - p09_b))), 1e-11)

    def test_input_validation_errors(self):
        base_args = (
            np.array([1, -1], dtype=np.int8),
            np.array([100.0, 100.0]),
            np.array([100.0, 100.0]),
            np.array([0.05, 0.05]),
            np.array([1.0, 1.0]),
            np.array([0.25, 0.25]),
            np.array([0.02, 0.02]),
        )

        # Invalid k_fuse on all 5 public APIs
        for bad_k in (0, -1, 5, 16):
            with self.assertRaises(ValueError):
                v13.price_batch_lr_multistep_fused(*base_args, k_fuse=bad_k)
            with self.assertRaises(ValueError):
                v13.price_batch_lr_richardson_multistep_fused(*base_args, k_fuse=bad_k)
            with self.assertRaises(ValueError):
                v13.price_single_lr_multistep_fused(
                    1, 100.0, 100.0, 0.05, 1.0, 0.25, 0.02, k_fuse=bad_k
                )
            with self.assertRaises(ValueError):
                v13.price_single_lr_richardson_multistep_fused(
                    1, 100.0, 100.0, 0.05, 1.0, 0.25, 0.02, k_fuse=bad_k
                )
            with self.assertRaises(ValueError):
                v13.collect_fusion_telemetry(*base_args, k_fuse=bad_k)

        # Invalid min_fuse_len on all 5 public APIs
        for bad_len in (0, -1, -8):
            with self.assertRaises(ValueError):
                v13.price_batch_lr_multistep_fused(*base_args, min_fuse_len=bad_len)
            with self.assertRaises(ValueError):
                v13.price_batch_lr_richardson_multistep_fused(
                    *base_args, min_fuse_len=bad_len
                )
            with self.assertRaises(ValueError):
                v13.price_single_lr_multistep_fused(
                    1, 100.0, 100.0, 0.05, 1.0, 0.25, 0.02, min_fuse_len=bad_len
                )
            with self.assertRaises(ValueError):
                v13.price_single_lr_richardson_multistep_fused(
                    1, 100.0, 100.0, 0.05, 1.0, 0.25, 0.02, min_fuse_len=bad_len
                )
            with self.assertRaises(ValueError):
                v13.collect_fusion_telemetry(*base_args, min_fuse_len=bad_len)

        # Invalid nsteps
        for bad_n in (-1, 0, 2, 50):
            with self.assertRaises(ValueError):
                v13.price_batch_lr_multistep_fused(*base_args, nsteps=bad_n)
            with self.assertRaises(ValueError):
                v13.price_single_lr_multistep_fused(
                    1, 100.0, 100.0, 0.05, 1.0, 0.25, 0.02, nsteps=bad_n
                )
            with self.assertRaises(ValueError):
                v13.collect_fusion_telemetry(*base_args, nsteps=bad_n)
        for bad_n in (-1, 0, 1, 2, 4, 50):
            with self.assertRaises(ValueError):
                v13.price_batch_lr_richardson_multistep_fused(*base_args, nsteps=bad_n)
            with self.assertRaises(ValueError):
                v13.price_single_lr_richardson_multistep_fused(
                    1, 100.0, 100.0, 0.05, 1.0, 0.25, 0.02, nsteps=bad_n
                )

        # Invalid exercise, schedule, num_threads
        for bad_ex in ("bermudan", "American", ""):
            with self.assertRaises(ValueError):
                v13.price_batch_lr_multistep_fused(*base_args, exercise=bad_ex)
            with self.assertRaises(ValueError):
                v13.price_batch_lr_richardson_multistep_fused(*base_args, exercise=bad_ex)
            with self.assertRaises(ValueError):
                v13.collect_fusion_telemetry(*base_args, exercise=bad_ex)

        for bad_sched in ("auto", "Guided", ""):
            with self.assertRaises(ValueError):
                v13.price_batch_lr_multistep_fused(*base_args, schedule=bad_sched)
            with self.assertRaises(ValueError):
                v13.price_batch_lr_richardson_multistep_fused(
                    *base_args, schedule=bad_sched
                )

        with self.assertRaises(ValueError):
            v13.price_batch_lr_multistep_fused(*base_args, num_threads=-1)
        with self.assertRaises(ValueError):
            v13.price_batch_lr_richardson_multistep_fused(*base_args, num_threads=-1)

        # Invalid callput values (bool, float 1.5, 0, 2)
        for bad_cp in (
            np.array([True, False], dtype=np.bool_),
            np.array([1.5, -1.0], dtype=np.float64),
            np.array([0, 1], dtype=np.int8),
            np.array([2, -1], dtype=np.int8),
        ):
            with self.assertRaises(ValueError):
                v13.price_batch_lr_multistep_fused(bad_cp, *base_args[1:])
            with self.assertRaises(ValueError):
                v13.price_batch_lr_richardson_multistep_fused(bad_cp, *base_args[1:])

        for bad_cp_scalar in (0, 2, -2):
            with self.assertRaises(ValueError):
                v13.price_single_lr_multistep_fused(
                    bad_cp_scalar, 100.0, 100.0, 0.05, 1.0, 0.25, 0.02
                )
            with self.assertRaises(ValueError):
                v13.price_single_lr_richardson_multistep_fused(
                    bad_cp_scalar, 100.0, 100.0, 0.05, 1.0, 0.25, 0.02
                )

        # Mismatched array lengths and 2D input
        with self.assertRaises(ValueError):
            v13.price_batch_lr_multistep_fused(
                np.array([1, -1, 1], dtype=np.int8), *base_args[1:]
            )
        with self.assertRaises(ValueError):
            v13.price_batch_lr_multistep_fused(
                np.ones((2, 1), dtype=np.int8), *base_args[1:]
            )


class TestParallelismDeterminismAndScalars(unittest.TestCase):
    """Section 6.7: Thread-count, schedule, permutation, and scalar-wrapper invariance."""

    @classmethod
    def setUpClass(cls):
        cls.chains = _load_chains()

    def test_thread_schedule_and_permutation_invariance(self):
        rng = np.random.default_rng(202613)
        for chain_key in ("strat", "strat_hdiv"):
            arrays = self.chains[chain_key]
            # N=101 on 100 contracts -> work = 1,020,100 >> 65,536 (triggers OpenMP prange)
            for fn in (
                v13.price_batch_lr_multistep_fused,
                v13.price_batch_lr_richardson_multistep_fused,
            ):
                ref_serial = fn(
                    *arrays, nsteps=101, exercise="american", k_fuse=4, parallel=False
                )
                for n_threads in (1, 4, 8, 12, 22):
                    for sched in ("guided", "dynamic", "static"):
                        p_par = fn(
                            *arrays,
                            nsteps=101,
                            exercise="american",
                            k_fuse=4,
                            parallel=True,
                            num_threads=n_threads,
                            schedule=sched,
                        )
                        self.assertTrue(
                            np.array_equal(p_par, ref_serial),
                            f"Determinism failure on {chain_key} threads={n_threads} sched={sched}",
                        )

                perm = rng.permutation(len(arrays[0]))
                inv_perm = np.argsort(perm)
                perm_arrays = _slice_arrays(arrays, perm)
                p_perm = fn(
                    *perm_arrays,
                    nsteps=101,
                    exercise="american",
                    k_fuse=4,
                    parallel=True,
                    num_threads=8,
                    schedule="guided",
                )
                self.assertTrue(
                    np.array_equal(p_perm[inv_perm], ref_serial),
                    f"Permutation invariance failure on {chain_key}",
                )

    def test_scalar_wrappers_match_batch_bit_for_bit(self):
        arrays = _slice_arrays(self.chains["strat_hdiv"], range(15))
        cp, S, K, r, T, sig, q = arrays

        for exercise in ("american", "european"):
            for k_fuse in (1, 2, 3, 4):
                for fuse_zone3 in (False, True):
                    p_batch = v13.price_batch_lr_multistep_fused(
                        cp, S, K, r, T, sig, q,
                        nsteps=51,
                        exercise=exercise,
                        use_bbs=False,
                        k_fuse=k_fuse,
                        fuse_zone3=fuse_zone3,
                        parallel=False,
                    )
                    p_scalars = np.array(
                        [
                            v13.price_single_lr_multistep_fused(
                                int(cp[i]),
                                float(S[i]),
                                float(K[i]),
                                float(r[i]),
                                float(T[i]),
                                float(sig[i]),
                                float(q[i]),
                                nsteps=51,
                                exercise=exercise,
                                use_bbs=False,
                                k_fuse=k_fuse,
                                fuse_zone3=fuse_zone3,
                            )
                            for i in range(len(cp))
                        ],
                        dtype=np.float64,
                    )
                    self.assertTrue(np.array_equal(p_scalars, p_batch))

                    p_batch_r = v13.price_batch_lr_richardson_multistep_fused(
                        cp, S, K, r, T, sig, q,
                        nsteps=51,
                        exercise=exercise,
                        k_fuse=k_fuse,
                        fuse_zone3=fuse_zone3,
                        parallel=False,
                    )
                    p_scalars_r = np.array(
                        [
                            v13.price_single_lr_richardson_multistep_fused(
                                int(cp[i]),
                                float(S[i]),
                                float(K[i]),
                                float(r[i]),
                                float(T[i]),
                                float(sig[i]),
                                float(q[i]),
                                nsteps=51,
                                exercise=exercise,
                                k_fuse=k_fuse,
                                fuse_zone3=fuse_zone3,
                            )
                            for i in range(len(cp))
                        ],
                        dtype=np.float64,
                    )
                    self.assertTrue(np.array_equal(p_scalars_r, p_batch_r))

        # Scalar wrapper BBS check and invalid NaN propagation
        p_bbs_batch = v13.price_batch_lr_multistep_fused(
            cp, S, K, r, T, sig, q, nsteps=51, exercise="american", use_bbs=True, k_fuse=4
        )
        p_bbs_scalar = v13.price_single_lr_multistep_fused(
            int(cp[0]), float(S[0]), float(K[0]), float(r[0]), float(T[0]),
            float(sig[0]), float(q[0]), nsteps=51, exercise="american", use_bbs=True, k_fuse=4,
        )
        self.assertEqual(p_bbs_scalar, p_bbs_batch[0])
        self.assertTrue(
            math.isnan(
                v13.price_single_lr_multistep_fused(
                    1, -10.0, 100.0, 0.05, 1.0, 0.25, 0.02
                )
            )
        )
        self.assertTrue(
            math.isnan(
                v13.price_single_lr_richardson_multistep_fused(
                    1, 100.0, 100.0, 0.05, 1.0, float("nan"), 0.02
                )
            )
        )


class TestSourceHygiene(unittest.TestCase):
    """Verify v13 Cython source obeys project numerical and style hygiene rules."""

    def test_v13_source_no_c99_fmax_and_no_em_dash(self):
        src_path = ROOT / "engines" / "v13_lr_multistep_fused.pyx"
        self.assertTrue(src_path.exists(), f"Missing {src_path}")
        text = src_path.read_text(encoding="utf-8")
        self.assertIsNone(
            re.search(r"\bfmax[fl]?\s*\(", text),
            "C99 fmax() is forbidden; use NaN-propagating ternaries",
        )
        self.assertNotIn(
            "\u2014", text, "Em dash character is forbidden in project source files"
        )


if __name__ == "__main__":
    unittest.main()
