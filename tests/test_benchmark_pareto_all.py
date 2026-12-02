"""Unit test suite for Step 9: scripts/benchmark_pareto_all.py.

Covers canonical Step 2 + Step 9 error metrics (matching fractional filtered_mape
from scripts/accuracy_metrics.py), MAPE and no-arbitrage guards, deterministic
Pareto frontier extraction, monotone time-to-tolerance extraction (including
j* == 0 and E == 0 guards), convergence-order estimation with raised PDE-oracle
noise floor, v01 scaled reconciliation, CWD-safe output-directory guards,
v04b_crr_bbsr nsteps validation, variant registry and Audit Fixes B.1-B.4/C
(canonical LR+Richardson N_half = ((N - 2) // 2) | 1, trimmed serial grids,
v07 unpruned_fallback_count, v09 use_bbs=False default + Richardson),
cross-variant parity + OpenMP invariance + shuffled row-order preservation,
and end-to-end --quick smoke execution.
"""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import time
import types
import unittest
from unittest import mock
import xml.etree.ElementTree as ET

# Pin BLAS threads and headless Matplotlib cache before NumPy / Matplotlib import.
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("BLIS_NUM_THREADS", "1")
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")
os.environ.setdefault("MPLCONFIGDIR", "/tmp/mplconfig")

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
SCRIPTS_DIR = ROOT / "scripts"
PROC_DIR = ROOT.parent / "data" / "processed"

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'engines'))
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts" / "data"))
sys.path.insert(0, str(ROOT / "scripts" / "benchmarks"))

import accuracy_metrics as step2_metrics  # noqa: E402
import benchmark_pareto_all as bpa  # noqa: E402


def _make_temp_parquet(
    tmp_dir: Path,
    filename: str,
    rows: list[dict],
) -> Path:
    """Write a small synthetic option-chain Parquet file for unit tests."""
    path = tmp_dir / filename
    pd.DataFrame(rows).to_parquet(path, index=False)
    return path


def _peizer_pratt_2_pair(z: float, n: int) -> tuple[float, float]:
    """Stabilized Peizer-Pratt Method 2 returning (h, 1 - h)."""
    c = z / (n + 1.0 / 3.0 + 0.1 / (n + 1.0))
    x = c * c * (n + 1.0 / 6.0)
    exp_neg_x = math.exp(-x)
    s = math.sqrt(max(0.0, -math.expm1(-x)))
    t_large = 0.5 * (1.0 + s)
    t_small = 0.5 * exp_neg_x / (1.0 + s)
    if z >= 0.0:
        return t_large, t_small
    return t_small, t_large


def _compute_lr_non_sat_mask(
    S: np.ndarray,
    K: np.ndarray,
    r: np.ndarray,
    T: np.ndarray,
    sigma: np.ndarray,
    q: np.ndarray,
    nsteps: int,
) -> np.ndarray:
    """Return boolean mask of rows satisfying non-saturated LR criteria at nsteps."""
    mask = np.zeros(len(S), dtype=bool)
    for i in range(len(S)):
        v = float(sigma[i]) * math.sqrt(float(T[i]))
        d1 = (
            math.log(float(S[i]) / float(K[i]))
            + (float(r[i]) - float(q[i]) + 0.5 * float(sigma[i]) ** 2) * float(T[i])
        ) / v
        d2 = d1 - v
        p, pb = _peizer_pratt_2_pair(d2, nsteps)
        p1, p1b = _peizer_pratt_2_pair(d1, nsteps)
        min_p = min(p, pb, p1, p1b)
        if min_p <= 1e-12:
            mask[i] = False
            continue
        R = math.exp((float(r[i]) - float(q[i])) * float(T[i]) / nsteps)
        u = R * p1 / p
        d = R * p1b / pb
        mask[i] = math.isfinite(u) and math.isfinite(d) and (0.0 < d < 1.0 < u)
    return mask


def _price_crr_fast_reference(
    callput: np.ndarray,
    S: np.ndarray,
    K: np.ndarray,
    r: np.ndarray,
    T: np.ndarray,
    sigma: np.ndarray,
    q: np.ndarray,
    nsteps: int = 200,
) -> np.ndarray:
    """Fast reference pricer using existing crr_binomial (compiled if available)."""
    import crr_binomial as crr_mod

    out = np.empty(len(S), dtype=np.float64)
    for i in range(len(S)):
        out[i] = crr_mod.crr_binomial(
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


class TestErrorMetrics(unittest.TestCase):
    """Canonical Step 2 + Step 9 error metrics, MAPE guards, and arbitrage bounds."""

    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.tmp_path = Path(self.tmp.name)

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def _build_hand_checked_bundle(self):
        rows = [
            # 3 calls, 3 puts with known spot, strike, intrinsic, and ref_price
            {
                "orig_row_idx": 10,
                "S": 689.0,
                "K": 680.0,
                "T": 0.50,
                "sigma": 0.20,
                "r": 0.045,
                "q": 0.013,
                "option_type": "call",
                "ref_price": 40.0,
            },
            {
                "orig_row_idx": 20,
                "S": 689.0,
                "K": 700.0,
                "T": 0.50,
                "sigma": 0.20,
                "r": 0.045,
                "q": 0.013,
                "option_type": "call",
                "ref_price": 25.0,
            },
            {
                "orig_row_idx": 30,
                "S": 689.0,
                "K": 750.0,
                "T": 0.25,
                "sigma": 0.18,
                "r": 0.045,
                "q": 0.013,
                "option_type": "call",
                "ref_price": 5.0,
            },
            {
                "orig_row_idx": 40,
                "S": 689.0,
                "K": 690.0,
                "T": 0.50,
                "sigma": 0.20,
                "r": 0.045,
                "q": 0.013,
                "option_type": "put",
                "ref_price": 30.0,
            },
            {
                "orig_row_idx": 50,
                "S": 689.0,
                "K": 720.0,
                "T": 0.75,
                "sigma": 0.22,
                "r": 0.045,
                "q": 0.013,
                "option_type": "put",
                "ref_price": 50.0,
            },
            {
                "orig_row_idx": 60,
                "S": 689.0,
                "K": 650.0,
                "T": 0.25,
                "sigma": 0.20,
                "r": 0.045,
                "q": 0.013,
                "option_type": "put",
                "ref_price": 10.0,
            },
        ]
        pq_path = _make_temp_parquet(self.tmp_path, "hand_checked.parquet", rows)
        return bpa.load_dataset_bundle(pq_path, "hand_checked")

    def test_hand_checked_canonical_and_step9_metrics(self) -> None:
        bundle = self._build_hand_checked_bundle()
        # Signed errors: [+0.10, -0.20, +0.05, -0.30, +0.40, -0.05]
        signed_err = np.array([0.10, -0.20, 0.05, -0.30, 0.40, -0.05], dtype=np.float64)
        pred = bundle.ref_price + signed_err

        metrics = bpa.evaluate_batch_accuracy(
            pred,
            bundle,
            nsteps=51,
            is_lr=False,
            runtime_fallback_count=None,
        )

        abs_err = np.abs(signed_err)
        expected_rms = float(np.sqrt(np.mean(signed_err**2)))
        expected_max = float(np.max(abs_err))
        expected_mae = float(np.mean(abs_err))
        expected_p99 = float(np.quantile(abs_err, 0.99))
        expected_bias = float(np.mean(signed_err))
        # Step 2 scripts/accuracy_metrics.py returns fractional filtered_mape (not percent).
        expected_filtered_mape = float(np.mean(abs_err / bundle.ref_price))
        expected_mape_all_pct = float(100.0 * np.mean(abs_err / bundle.ref_price))
        expected_wape = float(100.0 * np.sum(abs_err) / np.sum(bundle.ref_price))
        expected_bps = float(1e4 * expected_rms / np.median(bundle.S))

        # Verify verbatim parity with Step 2 scripts/accuracy_metrics.py
        canonical = step2_metrics.compute_error_metrics(
            pred, bundle.ref_price, callput=bundle.callput_i64, mape_price_floor=0.05
        )
        for key in (
            "rms_error",
            "max_abs_error",
            "mae",
            "p99_abs_error",
            "mean_signed_error",
            "filtered_mape",
        ):
            self.assertAlmostEqual(metrics[key], canonical[key], places=12)
        self.assertEqual(metrics["mape_count"], canonical["mape_count"])
        self.assertEqual(metrics["n_total"], canonical["n_total"])
        self.assertEqual(metrics["n_nan_or_inf"], canonical["n_nan_or_inf"])

        self.assertAlmostEqual(metrics["rms_error"], expected_rms, places=12)
        self.assertAlmostEqual(metrics["max_abs_error"], expected_max, places=12)
        self.assertAlmostEqual(metrics["mae"], expected_mae, places=12)
        self.assertAlmostEqual(metrics["p99_abs_error"], expected_p99, places=12)
        self.assertAlmostEqual(metrics["mean_signed_error"], expected_bias, places=12)
        self.assertAlmostEqual(metrics["filtered_mape"], expected_filtered_mape, places=12)
        self.assertEqual(metrics["mape_count"], 6)
        self.assertEqual(metrics["n_total"], 6)
        self.assertEqual(metrics["n_nan_or_inf"], 0)

        # Call / put splits
        call_err = signed_err[:3]
        put_err = signed_err[3:]
        self.assertAlmostEqual(
            metrics["calls"]["rms_error"],
            float(np.sqrt(np.mean(call_err**2))),
            places=12,
        )
        self.assertAlmostEqual(
            metrics["calls"]["max_abs_error"], float(np.max(np.abs(call_err))), places=12
        )
        self.assertAlmostEqual(
            metrics["calls"]["mean_signed_error"], float(np.mean(call_err)), places=12
        )
        self.assertAlmostEqual(
            metrics["puts"]["rms_error"],
            float(np.sqrt(np.mean(put_err**2))),
            places=12,
        )
        self.assertAlmostEqual(
            metrics["puts"]["max_abs_error"], float(np.max(np.abs(put_err))), places=12
        )
        self.assertAlmostEqual(
            metrics["puts"]["mean_signed_error"], float(np.mean(put_err)), places=12
        )

        # Step 9 additions
        self.assertAlmostEqual(metrics["rms_bps_of_spot"], expected_bps, places=12)
        self.assertAlmostEqual(metrics["mape_all_pct"], expected_mape_all_pct, places=12)
        self.assertAlmostEqual(metrics["wape_pct"], expected_wape, places=12)
        self.assertIsNone(metrics["lr_fallback_count_runtime"])

        top5 = metrics["top5_worst_rows"]
        self.assertEqual(len(top5), 5)
        self.assertEqual(top5[0]["orig_row_idx"], 50)
        self.assertAlmostEqual(top5[0]["abs_error"], 0.40, places=12)
        self.assertEqual(top5[1]["orig_row_idx"], 40)
        self.assertAlmostEqual(top5[1]["abs_error"], 0.30, places=12)
        for required_key in (
            "orig_row_idx",
            "S",
            "K",
            "T",
            "sigma",
            "option_type",
            "ref_price",
            "pred_price",
            "abs_error",
        ):
            self.assertIn(required_key, top5[0])

    def test_sub_penny_and_zero_price_mape_guard(self) -> None:
        rows = [
            {
                "orig_row_idx": 0,
                "S": 689.0,
                "K": 1100.0,
                "T": 0.1,
                "sigma": 0.15,
                "r": 0.045,
                "q": 0.013,
                "option_type": "call",
                "ref_price": 0.0,
            },
            {
                "orig_row_idx": 1,
                "S": 689.0,
                "K": 1000.0,
                "T": 0.1,
                "sigma": 0.15,
                "r": 0.045,
                "q": 0.013,
                "option_type": "call",
                "ref_price": 1e-4,
            },
            {
                "orig_row_idx": 2,
                "S": 689.0,
                "K": 690.0,
                "T": 0.5,
                "sigma": 0.20,
                "r": 0.045,
                "q": 0.013,
                "option_type": "call",
                "ref_price": 20.0,
            },
            {
                "orig_row_idx": 3,
                "S": 689.0,
                "K": 690.0,
                "T": 0.5,
                "sigma": 0.20,
                "r": 0.045,
                "q": 0.013,
                "option_type": "put",
                "ref_price": 10.0,
            },
        ]
        pq_path = _make_temp_parquet(self.tmp_path, "sub_penny.parquet", rows)
        bundle = bpa.load_dataset_bundle(pq_path, "sub_penny")

        pred = np.array([1e-6, 2e-4, 20.2, 9.8], dtype=np.float64)
        metrics = bpa.evaluate_batch_accuracy(
            pred, bundle, nsteps=51, is_lr=True, runtime_fallback_count=2
        )

        self.assertTrue(math.isfinite(metrics["mape_all_pct"]))
        self.assertEqual(metrics["mape_count"], 2)
        # Only rows 2 and 3 have ref >= 0.05: fractional rel errs 0.2/20 = 0.01 and 0.2/10 = 0.02 -> mean 0.015
        self.assertAlmostEqual(metrics["filtered_mape"], 0.015, places=12)
        self.assertEqual(metrics["lr_fallback_count_runtime"], 2)
        self.assertIn("lr_degenerate_naive_count", metrics)
        self.assertIn("lr_degenerate_stabilized_count", metrics)

    def test_no_arbitrage_bound_assertions(self) -> None:
        bundle = self._build_hand_checked_bundle()
        base = bundle.ref_price.copy()

        # 1. NaN
        bad_nan = base.copy()
        bad_nan[0] = np.nan
        with self.assertRaises((ValueError, AssertionError)):
            bpa.evaluate_batch_accuracy(bad_nan, bundle, nsteps=50, is_lr=False)

        # 2. Inf
        bad_inf = base.copy()
        bad_inf[1] = np.inf
        with self.assertRaises((ValueError, AssertionError)):
            bpa.evaluate_batch_accuracy(bad_inf, bundle, nsteps=50, is_lr=False)

        # 3. Negative price < -1e-12
        bad_neg = base.copy()
        bad_neg[2] = -1e-6
        with self.assertRaises((ValueError, AssertionError)):
            bpa.evaluate_batch_accuracy(bad_neg, bundle, nsteps=50, is_lr=False)

        # 4. Price < intrinsic - 1e-9 (row 0 is ITM call: S=689, K=680 -> intrinsic=9.0)
        bad_intr = base.copy()
        bad_intr[0] = 9.0 - 1e-5
        with self.assertRaises((ValueError, AssertionError)):
            bpa.evaluate_batch_accuracy(bad_intr, bundle, nsteps=50, is_lr=False)

        # 5. Call price > S + 1e-9 (row 0 call, S=689.0)
        bad_call_ub = base.copy()
        bad_call_ub[0] = 689.0 + 1e-5
        with self.assertRaises((ValueError, AssertionError)):
            bpa.evaluate_batch_accuracy(bad_call_ub, bundle, nsteps=50, is_lr=False)

        # 6. Put price > K + 1e-9 (row 3 put, K=690.0)
        bad_put_ub = base.copy()
        bad_put_ub[3] = 690.0 + 1e-5
        with self.assertRaises((ValueError, AssertionError)):
            bpa.evaluate_batch_accuracy(bad_put_ub, bundle, nsteps=50, is_lr=False)

    def test_load_dataset_bundle_requires_finite_ref_price(self) -> None:
        rows_missing = [
            {
                "S": 100.0,
                "K": 100.0,
                "T": 1.0,
                "sigma": 0.2,
                "r": 0.045,
                "q": 0.013,
                "option_type": "call",
            }
        ]
        pq_missing = _make_temp_parquet(self.tmp_path, "missing_ref.parquet", rows_missing)
        with self.assertRaises(ValueError):
            bpa.load_dataset_bundle(pq_missing, "missing_ref")

        rows_nan = [dict(rows_missing[0], ref_price=float("nan"))]
        pq_nan = _make_temp_parquet(self.tmp_path, "nan_ref.parquet", rows_nan)
        with self.assertRaises(ValueError):
            bpa.load_dataset_bundle(pq_nan, "nan_ref")

    def test_unpack_price_result_variants(self) -> None:
        arr_from_list, fb1 = bpa._unpack_price_result([1.0, 2.0, 3.0])
        self.assertEqual(arr_from_list.dtype, np.float64)
        self.assertTrue(arr_from_list.flags["C_CONTIGUOUS"])
        self.assertIsNone(fb1)

        arr_from_np, fb2 = bpa._unpack_price_result(np.array([1.5, 2.5], dtype=np.float32))
        self.assertEqual(arr_from_np.dtype, np.float64)
        self.assertIsNone(fb2)

        arr_from_tuple, fb3 = bpa._unpack_price_result((np.array([4.0, 5.0]), 7))
        self.assertEqual(arr_from_tuple.dtype, np.float64)
        self.assertEqual(fb3, 7)


class TestParetoFrontier(unittest.TestCase):
    """Exact deterministic O(K log K) lower-left Pareto dominance filtering."""

    def test_dominated_points_ties_and_sawtooth(self) -> None:
        points = [
            # Fastest valid point (frontier #1)
            {"variant_id": "v09", "nsteps": 11, "median_s": 0.002, "rms_error": 5e-3, "n_nan_or_inf": 0, "status": "ok"},
            # Same time, worse error -> dominated
            {"variant_id": "v03", "nsteps": 15, "median_s": 0.002, "rms_error": 8e-3, "n_nan_or_inf": 0, "status": "ok"},
            # Exact tie in (time, error) -> tie-broken deterministically by variant_id ("v04" < "v06")
            {"variant_id": "v06", "nsteps": 21, "median_s": 0.005, "rms_error": 1e-3, "n_nan_or_inf": 0, "status": "ok"},
            {"variant_id": "v04", "nsteps": 25, "median_s": 0.005, "rms_error": 1e-3, "n_nan_or_inf": 0, "status": "ok"},
            # Same error as previous frontier point, slower -> dominated
            {"variant_id": "v05", "nsteps": 50, "median_s": 0.010, "rms_error": 1e-3, "n_nan_or_inf": 0, "status": "ok"},
            # Non-monotone CRR sawtooth jump (slower and worse error) -> dominated
            {"variant_id": "v03", "nsteps": 51, "median_s": 0.012, "rms_error": 2e-3, "n_nan_or_inf": 0, "status": "ok"},
            # Lower error, slower (frontier #3)
            {"variant_id": "v06b", "nsteps": 51, "median_s": 0.015, "rms_error": 2e-4, "n_nan_or_inf": 0, "status": "ok"},
            # Invalid points that must be excluded even though they look fast/accurate
            {"variant_id": "bad1", "nsteps": 11, "median_s": 0.001, "rms_error": 1e-6, "n_nan_or_inf": 1, "status": "ok"},
            {"variant_id": "bad2", "nsteps": 11, "median_s": 0.001, "rms_error": 1e-6, "n_nan_or_inf": 0, "status": "failed"},
            {"variant_id": "bad3", "nsteps": 11, "median_s": 0.001, "rms_error": float("nan"), "n_nan_or_inf": 0, "status": "ok"},
        ]
        frontier = bpa.compute_pareto_frontier(points, x_key="median_s", y_key="rms_error")
        keys = [(p["variant_id"], p["nsteps"]) for p in frontier]
        self.assertEqual(keys, [("v09", 11), ("v04", 25), ("v06b", 51)])

        # Verify strict monotonicity of error and non-decreasing time
        for i in range(len(frontier) - 1):
            self.assertLessEqual(frontier[i]["median_s"], frontier[i + 1]["median_s"])
            self.assertGreater(frontier[i]["rms_error"], frontier[i + 1]["rms_error"])

    def test_single_point_and_empty_input(self) -> None:
        self.assertEqual(bpa.compute_pareto_frontier([], "median_s", "rms_error"), [])
        single = [
            {"variant_id": "v01", "nsteps": 50, "median_s": 0.1, "rms_error": 0.02, "n_nan_or_inf": 0, "status": "ok"}
        ]
        out = bpa.compute_pareto_frontier(single, "median_s", "rms_error")
        self.assertEqual(len(out), 1)
        self.assertEqual(out[0]["variant_id"], "v01")

    def test_deterministic_under_shuffled_input(self) -> None:
        base_points = [
            {"variant_id": "v06", "nsteps": 21, "median_s": 0.005, "rms_error": 1e-3, "n_nan_or_inf": 0, "status": "ok"},
            {"variant_id": "v04", "nsteps": 25, "median_s": 0.005, "rms_error": 1e-3, "n_nan_or_inf": 0, "status": "ok"},
            {"variant_id": "v09", "nsteps": 11, "median_s": 0.002, "rms_error": 4e-3, "n_nan_or_inf": 0, "status": "ok"},
            {"variant_id": "v09", "nsteps": 51, "median_s": 0.008, "rms_error": 5e-4, "n_nan_or_inf": 0, "status": "ok"},
            {"variant_id": "v04b", "nsteps": 100, "median_s": 0.020, "rms_error": 8e-5, "n_nan_or_inf": 0, "status": "ok"},
            {"variant_id": "v03", "nsteps": 100, "median_s": 0.030, "rms_error": 2e-3, "n_nan_or_inf": 0, "status": "ok"},
        ]
        expected = [
            (p["variant_id"], p["nsteps"])
            for p in bpa.compute_pareto_frontier(base_points, "median_s", "rms_error")
        ]
        rng = np.random.default_rng(2026)
        for _ in range(10):
            perm = rng.permutation(len(base_points))
            shuffled = [base_points[i] for i in perm]
            got = [
                (p["variant_id"], p["nsteps"])
                for p in bpa.compute_pareto_frontier(shuffled, "median_s", "rms_error")
            ]
            self.assertEqual(got, expected)


class TestTimeToTolerance(unittest.TestCase):
    """Monotone tail-max time-to-tolerance extraction and interpolation edge guards."""

    def test_sawtooth_monotonicity_guard(self) -> None:
        # N=50 dips to 9.5e-4 (< 1e-3), but N=51 bounces back to 1.2e-3 (> 1e-3).
        # Tail-max requires N*=100, not 50.
        points = [
            {"variant_id": "v03", "nsteps": 25, "median_s": 0.010, "rms_error": 5.0e-3, "n_contracts": 100, "n_nan_or_inf": 0, "status": "ok", "timing_scope": "full_chain"},
            {"variant_id": "v03", "nsteps": 50, "median_s": 0.020, "rms_error": 9.5e-4, "n_contracts": 100, "n_nan_or_inf": 0, "status": "ok", "timing_scope": "full_chain"},
            {"variant_id": "v03", "nsteps": 51, "median_s": 0.021, "rms_error": 1.2e-3, "n_contracts": 100, "n_nan_or_inf": 0, "status": "ok", "timing_scope": "full_chain"},
            {"variant_id": "v03", "nsteps": 100, "median_s": 0.050, "rms_error": 8.0e-4, "n_contracts": 100, "n_nan_or_inf": 0, "status": "ok", "timing_scope": "full_chain"},
            {"variant_id": "v03", "nsteps": 101, "median_s": 0.051, "rms_error": 7.5e-4, "n_contracts": 100, "n_nan_or_inf": 0, "status": "ok", "timing_scope": "full_chain"},
        ]
        rows = bpa.extract_time_to_tolerances(points, [1e-3], error_key="rms_error")
        self.assertEqual(len(rows), 1)
        row = rows[0]
        self.assertEqual(row["nsteps"], 100)
        self.assertAlmostEqual(row["median_s"], 0.050, places=12)
        self.assertAlmostEqual(row["latency_us"], 500.0, places=12)
        self.assertAlmostEqual(row["throughput"], 2000.0, places=12)
        self.assertAlmostEqual(row["achieved_error"], 8.0e-4, places=12)
        self.assertEqual(row["status"], "achieved_exact")
        self.assertIsNotNone(row["interp_s"])

    def test_j_star_zero_guard(self) -> None:
        points = [
            {"variant_id": "v06b", "nsteps": 11, "median_s": 0.004, "rms_error": 5.0e-3, "n_contracts": 100, "n_nan_or_inf": 0, "status": "ok", "timing_scope": "full_chain"},
            {"variant_id": "v06b", "nsteps": 21, "median_s": 0.012, "rms_error": 1.0e-3, "n_contracts": 100, "n_nan_or_inf": 0, "status": "ok", "timing_scope": "full_chain"},
        ]
        rows = bpa.extract_time_to_tolerances(points, [1e-2], error_key="rms_error")
        self.assertEqual(len(rows), 1)
        row = rows[0]
        self.assertEqual(row["status"], "achieved_at_min_n")
        self.assertEqual(row["nsteps"], 11)
        self.assertIsNone(row["interp_s"])

    def test_zero_error_guard(self) -> None:
        points = [
            {"variant_id": "exact_v", "nsteps": 15, "median_s": 0.01, "rms_error": 2.0e-3, "n_contracts": 100, "n_nan_or_inf": 0, "status": "ok", "timing_scope": "full_chain"},
            {"variant_id": "exact_v", "nsteps": 50, "median_s": 0.04, "rms_error": 0.0, "n_contracts": 100, "n_nan_or_inf": 0, "status": "ok", "timing_scope": "full_chain"},
        ]
        rows = bpa.extract_time_to_tolerances(points, [1e-3], error_key="rms_error")
        self.assertEqual(len(rows), 1)
        row = rows[0]
        self.assertEqual(row["nsteps"], 50)
        self.assertEqual(row["status"], "achieved_exact")
        self.assertIsNone(row["interp_s"])

    def test_power_law_log_log_interpolation_exact(self) -> None:
        # E(N) = N^(-2), t(N) = N^2 => exact t_interp(tau) = tau^(-1)
        points = [
            {
                "variant_id": "poly",
                "nsteps": n,
                "median_s": float(n * n),
                "rms_error": float(n) ** (-2.0),
                "n_contracts": 100,
                "n_nan_or_inf": 0,
                "status": "ok",
                "timing_scope": "full_chain",
            }
            for n in (10, 20, 40, 80)
        ]
        tau = 1e-3  # strictly between E(20)=2.5e-3 and E(40)=6.25e-4
        rows = bpa.extract_time_to_tolerances(points, [tau], error_key="rms_error")
        self.assertEqual(len(rows), 1)
        row = rows[0]
        self.assertEqual(row["nsteps"], 40)
        self.assertEqual(row["status"], "achieved_exact")
        self.assertIsNotNone(row["interp_s"])
        expected_t = 1.0 / tau
        self.assertLess(abs(row["interp_s"] - expected_t) / expected_t, 1e-12)

    def test_not_reached_in_grid_and_scaled_status(self) -> None:
        points = [
            {"variant_id": "v01_crr_pure_python", "nsteps": 50, "median_s": 1.0, "rms_error": 5.0e-2, "n_contracts": 8169, "n_nan_or_inf": 0, "status": "ok", "timing_scope": "full_chain"},
            {"variant_id": "v01_crr_pure_python", "nsteps": 200, "median_s": 12.0, "rms_error": 8.0e-3, "n_contracts": 8169, "n_nan_or_inf": 0, "status": "ok", "timing_scope": "stratified_100_scaled"},
        ]
        rows = bpa.extract_time_to_tolerances(points, [1e-2, 1e-4], error_key="rms_error")
        by_tol = {r["tolerance"]: r for r in rows}

        self.assertEqual(by_tol[1e-2]["status"], "achieved_scaled_from_100")
        self.assertEqual(by_tol[1e-2]["nsteps"], 200)

        self.assertEqual(by_tol[1e-4]["status"], "not_reached_in_grid")
        self.assertIsNone(by_tol[1e-4]["nsteps"])
        self.assertIsNone(by_tol[1e-4]["median_s"])
        self.assertIsNone(by_tol[1e-4]["interp_s"])


class TestConvergenceOrder(unittest.TestCase):
    """Empirical log-log convergence-order estimation and CRR envelope hull."""

    def test_recovers_exact_orders_1_2_3(self) -> None:
        points = []
        configs = [
            ("smooth_ord1", 1.0, 1.0),
            ("smooth_ord2", 2.0, 1.0),
            ("smooth_ord3", 3.0, 100.0),  # C=100 keeps E(160) = 2.44e-5 > 1e-5 PDE oracle noise floor
        ]
        for vid, alpha, C in configs:
            for n in (20, 40, 80, 160):
                points.append(
                    {
                        "variant_id": vid,
                        "nsteps": n,
                        "median_s": 1e-6 * n * n + 1e-4 * n + 1e-3,
                        "rms_error": C * (float(n) ** (-alpha)),
                        "n_nan_or_inf": 0,
                        "status": "ok",
                    }
                )
        fits = bpa.fit_convergence_orders(points, error_key="rms_error")
        for vid, alpha, C in configs:
            self.assertIn(vid, fits)
            self.assertAlmostEqual(fits[vid]["alpha"], alpha, places=10)
            self.assertLess(abs(fits[vid]["C"] - C) / C, 1e-10)

    def test_filters_zero_and_below_pde_noise_floor_errors(self) -> None:
        # Audit Fix B.2: epsilon_floor must be raised from 1e-6 to 1e-5 (or at least 5e-6)
        # to sit safely above Step 2's PDE + Richardson oracle accuracy (RMS <= 2e-6).
        # The flat 4.0e-6 point at N=1001 sits above the stale 1e-6 floor but below 5e-6/1e-5:
        # if mistakenly included, it biases the OLS slope away from 2.0 to ~1.77.
        points = [
            {"variant_id": "v06_lr", "nsteps": 11, "median_s": 0.001, "rms_error": 11.0 ** (-2.0), "n_nan_or_inf": 0, "status": "ok"},
            {"variant_id": "v06_lr", "nsteps": 31, "median_s": 0.004, "rms_error": 31.0 ** (-2.0), "n_nan_or_inf": 0, "status": "ok"},
            {"variant_id": "v06_lr", "nsteps": 101, "median_s": 0.020, "rms_error": 101.0 ** (-2.0), "n_nan_or_inf": 0, "status": "ok"},
            {"variant_id": "v06_lr", "nsteps": 201, "median_s": 0.050, "rms_error": 201.0 ** (-2.0), "n_nan_or_inf": 0, "status": "ok"},
            # Saturated noise-floor point (4.0e-6 > old 1e-6, < raised 5e-6..1e-5 floor)
            {"variant_id": "v06_lr", "nsteps": 1001, "median_s": 0.400, "rms_error": 4.0e-6, "n_nan_or_inf": 0, "status": "ok"},
            # Sub-1e-6, exact zero, and NaN points must also be filtered out cleanly
            {"variant_id": "v06_lr", "nsteps": 1501, "median_s": 0.800, "rms_error": 5.0e-7, "n_nan_or_inf": 0, "status": "ok"},
            {"variant_id": "v06_lr", "nsteps": 1801, "median_s": 1.200, "rms_error": 0.0, "n_nan_or_inf": 0, "status": "ok"},
            {"variant_id": "v06_lr", "nsteps": 2001, "median_s": 1.600, "rms_error": float("nan"), "n_nan_or_inf": 1, "status": "ok"},
        ]
        fits = bpa.fit_convergence_orders(points, error_key="rms_error")
        self.assertTrue(math.isfinite(fits["v06_lr"]["alpha"]))
        self.assertAlmostEqual(fits["v06_lr"]["alpha"], 2.0, places=10)
        if hasattr(bpa, "CONVERGENCE_EPSILON_FLOOR"):
            self.assertGreaterEqual(bpa.CONVERGENCE_EPSILON_FLOOR, 5e-6)
            self.assertLessEqual(bpa.CONVERGENCE_EPSILON_FLOOR, 1e-5)

    def test_crr_envelope_hull_on_sawtooth(self) -> None:
        # Oscillating CRR sawtooth: even N has 1.6/N, odd N has 0.6/N.
        # Right-to-left running-max upper hull smooths sawtooth to ~O(1/N).
        points = []
        for n in (20, 21, 50, 51, 100, 101, 200, 201, 500, 501):
            mult = 1.6 if n % 2 == 0 else 0.6
            points.append(
                {
                    "variant_id": "v03_crr_compiled",
                    "nsteps": n,
                    "median_s": 1e-6 * n * n,
                    "rms_error": mult / float(n),
                    "n_nan_or_inf": 0,
                    "status": "ok",
                }
            )
        fits = bpa.fit_convergence_orders(points, error_key="rms_error")
        self.assertIn("v03_crr_compiled", fits)
        self.assertLess(abs(fits["v03_crr_compiled"]["alpha"] - 1.0), 0.05)


class TestV01ReconciliationAndOutDirGuard(unittest.TestCase):
    """Post-sweep v01 reconciliation, CWD-safe out-dir guard, and v04b validator."""

    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.tmp_path = Path(self.tmp.name)

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def _make_subset_bundle(self):
        rows = [
            {
                "orig_row_idx": 1,
                "S": 689.0,
                "K": 680.0,
                "T": 0.5,
                "sigma": 0.2,
                "r": 0.045,
                "q": 0.013,
                "option_type": "call",
                "ref_price": 40.0,
            },
            {
                "orig_row_idx": 3,
                "S": 689.0,
                "K": 700.0,
                "T": 0.5,
                "sigma": 0.2,
                "r": 0.045,
                "q": 0.013,
                "option_type": "put",
                "ref_price": 35.0,
            },
        ]
        pq_path = _make_temp_parquet(self.tmp_path, "sub.parquet", rows)
        return bpa.load_dataset_bundle(pq_path, "base")

    def test_reconcile_v01_when_v03_absent(self) -> None:
        subset_bundle = self._make_subset_bundle()
        results = {
            "datasets": {
                "base": {
                    "n_contracts": 5,
                    "measurements": [
                        {
                            "variant_id": "v01_crr_pure_python",
                            "nsteps": 200,
                            "status": "ok",
                            "timing_scope": "stratified_100_scaled",
                            "error_scope": "stratified_100",
                            "median_s": 12.0,
                            "rms_error": 0.0123,
                            "max_abs_error": 0.045,
                            "metrics": {"rms_error": 0.0123, "max_abs_error": 0.045},
                            "_prices": np.array([40.01, 34.99], dtype=np.float64),
                        }
                    ],
                }
            }
        }
        bpa.reconcile_v01_scaled_errors(results, {"base": subset_bundle})
        pt = results["datasets"]["base"]["measurements"][0]
        self.assertEqual(pt["error_scope"], "stratified_100")
        self.assertAlmostEqual(pt["rms_error"], 0.0123, places=12)

    def test_reconcile_v01_when_v03_present(self) -> None:
        subset_bundle = self._make_subset_bundle()
        v03_full_prices = np.array([10.0, 40.01, 20.0, 34.99, 5.0], dtype=np.float64)
        v01_sub_prices = np.array([40.01 + 1e-13, 34.99 - 2e-13], dtype=np.float64)
        v03_metrics = {
            "rms_error": 0.0085,
            "max_abs_error": 0.031,
            "mae": 0.006,
            "p99_abs_error": 0.029,
            "mean_signed_error": -0.001,
            "filtered_mape": 0.05,
            "mape_count": 5,
            "n_total": 5,
            "n_nan_or_inf": 0,
        }
        results = {
            "datasets": {
                "base": {
                    "n_contracts": 5,
                    "measurements": [
                        {
                            "variant_id": "v01_crr_pure_python",
                            "nsteps": 200,
                            "status": "ok",
                            "timing_scope": "stratified_100_scaled",
                            "error_scope": "stratified_100",
                            "median_s": 12.0,
                            "rms_error": 0.0123,
                            "max_abs_error": 0.045,
                            "metrics": {"rms_error": 0.0123, "max_abs_error": 0.045},
                            "_prices": v01_sub_prices,
                        },
                        {
                            "variant_id": "v03_crr_compiled",
                            "nsteps": 200,
                            "status": "ok",
                            "timing_scope": "full_chain",
                            "error_scope": "full_chain",
                            "median_s": 0.02,
                            "rms_error": 0.0085,
                            "max_abs_error": 0.031,
                            "metrics": dict(v03_metrics),
                            "_prices": v03_full_prices,
                        },
                    ],
                }
            }
        }
        bpa.reconcile_v01_scaled_errors(results, {"base": subset_bundle})
        v01_pt = results["datasets"]["base"]["measurements"][0]
        self.assertEqual(v01_pt["error_scope"], "full_chain_verified_via_v03")
        self.assertAlmostEqual(v01_pt["rms_error"], 0.0085, places=12)
        self.assertAlmostEqual(v01_pt["max_abs_error"], 0.031, places=12)
        self.assertIn("subset_metrics", v01_pt)
        self.assertAlmostEqual(v01_pt["subset_metrics"]["rms_error"], 0.0123, places=12)

    def test_reconcile_v01_parity_violation_raises(self) -> None:
        subset_bundle = self._make_subset_bundle()
        v03_full_prices = np.array([10.0, 40.01, 20.0, 34.99, 5.0], dtype=np.float64)
        v01_bad_prices = np.array([40.02, 34.99], dtype=np.float64)  # diff 1e-2 >> 1e-11
        results = {
            "datasets": {
                "base": {
                    "n_contracts": 5,
                    "measurements": [
                        {
                            "variant_id": "v01_crr_pure_python",
                            "nsteps": 200,
                            "status": "ok",
                            "timing_scope": "stratified_100_scaled",
                            "error_scope": "stratified_100",
                            "median_s": 12.0,
                            "rms_error": 0.0123,
                            "max_abs_error": 0.045,
                            "metrics": {"rms_error": 0.0123},
                            "_prices": v01_bad_prices,
                        },
                        {
                            "variant_id": "v03_crr_compiled",
                            "nsteps": 200,
                            "status": "ok",
                            "timing_scope": "full_chain",
                            "error_scope": "full_chain",
                            "median_s": 0.02,
                            "rms_error": 0.0085,
                            "max_abs_error": 0.031,
                            "metrics": {"rms_error": 0.0085},
                            "_prices": v03_full_prices,
                        },
                    ],
                }
            }
        }
        with self.assertRaises((AssertionError, ValueError)):
            bpa.reconcile_v01_scaled_errors(results, {"base": subset_bundle})

    def test_resolve_safe_out_dir_guards(self) -> None:
        # Default resolves strictly outside faster-binomial-trees regardless of CWD
        expected_default = (ROOT.parent / "results").resolve()
        orig_cwd = os.getcwd()
        try:
            os.chdir(str(self.tmp_path))
            self.assertEqual(bpa.resolve_safe_out_dir(None), expected_default)
        finally:
            os.chdir(orig_cwd)

        # Paths inside faster-binomial-trees must be rejected
        for forbidden in (ROOT, ROOT / "results", ROOT / "scripts" / "out"):
            with self.assertRaises(ValueError):
                bpa.resolve_safe_out_dir(forbidden)

        # Paths outside faster-binomial-trees must succeed
        valid_out = self.tmp_path / "results_ok"
        self.assertEqual(bpa.resolve_safe_out_dir(valid_out), valid_out.resolve())

    def test_v04b_crr_bbsr_nsteps_validator(self) -> None:
        for bad_n in (10, 16, 20, 22, 23, 25, 31):
            with self.assertRaises(ValueError):
                bpa.validate_variant_nsteps("v04b_crr_bbsr", bad_n)

        for good_n in (24, 30, 50, 100, 2000):
            bpa.validate_variant_nsteps("v04b_crr_bbsr", good_n)

    def test_time_median_adaptive_early_budget_cutoff(self) -> None:
        calls = {"n": 0}

        def slow_fn():
            calls["n"] += 1
            time.sleep(0.025)
            return np.array([1.0], dtype=np.float64)

        stats = bpa.time_median_adaptive(
            slow_fn,
            min_repeats=5,
            max_repeats=20,
            min_total_s=0.05,
            slow_threshold_s=2.0,
            max_point_seconds=0.005,
        )
        self.assertTrue(stats.budget_exceeded)
        self.assertEqual(calls["n"], 1)

        fast_calls = {"n": 0}

        def fast_fn():
            fast_calls["n"] += 1
            return np.array([1.0], dtype=np.float64)

        fast_stats = bpa.time_median_adaptive(
            fast_fn,
            min_repeats=5,
            max_repeats=10,
            min_total_s=0.001,
            slow_threshold_s=2.0,
            max_point_seconds=5.0,
        )
        self.assertFalse(fast_stats.budget_exceeded)
        self.assertGreaterEqual(fast_stats.reps, 5)
        self.assertGreater(fast_stats.median_s, 0.0)


class TestVariantRegistryAndAuditFixes(unittest.TestCase):
    """Verify Audit Fixes B.1, B.2, B.3, C: registry, v07/v09 APIs, N_half, and grids."""

    def _tiny_arrays(self) -> dict:
        cp_i64 = np.array([1, -1], dtype=np.int64)
        return {
            "callput_i64": cp_i64,
            "callput_i8": cp_i64.astype(np.int8),
            "S": np.array([689.17, 689.17], dtype=np.float64),
            "K": np.array([690.0, 690.0], dtype=np.float64),
            "r": np.array([0.045, 0.045], dtype=np.float64),
            "T": np.array([0.5, 0.5], dtype=np.float64),
            "sigma": np.array([0.20, 0.20], dtype=np.float64),
            "q": np.array([0.013, 0.013], dtype=np.float64),
        }

    def test_lr_richardson_n_half_canonical_formula(self) -> None:
        # Audit Fix B.3: canonical N_half = ((N - 2) // 2) | 1 (NOT (N // 2) | 1).
        expected_pairs = [
            (11, 5),
            (15, 7),
            (21, 9),
            (51, 25),
            (101, 49),
            (501, 249),
            (1001, 499),
            (2001, 999),
        ]
        for nsteps, expected_half in expected_pairs:
            got = bpa.lr_richardson_n_half(nsteps)
            self.assertEqual(
                got,
                expected_half,
                msg=f"lr_richardson_n_half({nsteps}) returned {got}, expected {expected_half}",
            )
            self.assertEqual(got % 2, 1)
            self.assertLess(got, nsteps)

        for bad_n in (-5, 0, 1, 2, 10, 50, 100):
            with self.assertRaises(ValueError):
                bpa.lr_richardson_n_half(bad_n)

    def test_default_step_grids_trimmed_serial_vs_multicore(self) -> None:
        grids = bpa.DEFAULT_STEP_GRIDS
        required_variants = (
            "v01_crr_pure_python",
            "v02_crr_numpy_batch",
            "v03_crr_compiled",
            "v04_crr_bbs",
            "v04b_crr_bbsr",
            "v05_tian",
            "v05b_tian_bbs",
            "v06_lr",
            "v06_lr_bbs",
            "v06b_lr_richardson",
            "v07_crr_pruned",
            "v07_lr_pruned",
            "v07_lr_richardson_pruned",
            "v07_lr_bbs_pruned",
            "v08_shared_lattice_crr",
            "v08_shared_lattice_tian_bbs",
            "v09_parallel_lr_1t",
            "v09_parallel_lr",
            "v09_parallel_lr_richardson",
            "v09_parallel_lr_bbs",
        )
        for vid in required_variants:
            self.assertIn(vid, grids, msg=f"Missing variant in DEFAULT_STEP_GRIDS: {vid}")
            self.assertGreater(len(grids[vid]), 0)
            self.assertEqual(list(grids[vid]), sorted(set(grids[vid])))

        # Audit Fix C: serial single-core variants capped at N <= 1000 / 1001.
        serial_capped_1001 = (
            "v01_crr_pure_python",
            "v02_crr_numpy_batch",
            "v03_crr_compiled",
            "v04_crr_bbs",
            "v05_tian",
            "v05b_tian_bbs",
            "v06_lr",
            "v06_lr_bbs",
            "v06b_lr_richardson",
            "v07_crr_pruned",
            "v07_lr_pruned",
            "v07_lr_richardson_pruned",
            "v07_lr_bbs_pruned",
            "v09_parallel_lr_1t",
        )
        for vid in serial_capped_1001:
            self.assertLessEqual(
                max(grids[vid]),
                1001,
                msg=f"Serial variant {vid} grid not trimmed to <= 1001: max={max(grids[vid])}",
            )

        # Multi-core v08 / v09 retain N = 2000 / 2001.
        self.assertIn(2000, grids["v08_shared_lattice_crr"])
        self.assertIn(2001, grids["v08_shared_lattice_crr"])
        self.assertIn(2000, grids["v08_shared_lattice_tian_bbs"])
        for vid in ("v09_parallel_lr", "v09_parallel_lr_richardson", "v09_parallel_lr_bbs"):
            self.assertIn(2001, grids[vid], msg=f"Multi-core {vid} should include N=2001")

        # Parity and domain floors on every grid.
        lr_variants = (
            "v06_lr",
            "v06_lr_bbs",
            "v06b_lr_richardson",
            "v07_lr_pruned",
            "v07_lr_richardson_pruned",
            "v07_lr_bbs_pruned",
            "v09_parallel_lr_1t",
            "v09_parallel_lr",
            "v09_parallel_lr_richardson",
            "v09_parallel_lr_bbs",
        )
        for vid in lr_variants:
            for n in grids[vid]:
                self.assertGreaterEqual(n, 11, msg=f"{vid} grid contains n < 11: {n}")
                self.assertEqual(n % 2, 1, msg=f"{vid} grid contains even n: {n}")

        for n in grids["v04b_crr_bbsr"]:
            self.assertGreaterEqual(n, 24)
            self.assertEqual(n % 2, 0)

    def test_v07_mock_adapter_registration_and_unpruned_fallback_count(self) -> None:
        # Audit Fix B.1/B.2: register v07_lr_pruned and v07_lr_richardson_pruned,
        # and query unpruned_fallback_count (never nonexistent lr_fallback_count).
        calls = []
        fake_v07 = types.ModuleType("v07_boundary_pruning")
        fake_v07.__file__ = "/tmp/v07_boundary_pruning.cpython-312-x86_64-linux-gnu.so"

        def _make_batch_fn(name: str):
            def _fn(callput, S, K, r, T, sigma, q, nsteps=51, exercise="american", **kwargs):
                calls.append((name, nsteps, exercise, dict(kwargs)))
                return np.full(len(S), 35.0, dtype=np.float64)

            return _fn

        fake_v07.price_batch_crr_pruned = _make_batch_fn("crr_pruned")
        fake_v07.price_batch_lr_pruned = _make_batch_fn("lr_pruned")
        fake_v07.price_batch_lr_richardson_pruned = _make_batch_fn("lr_richardson_pruned")
        fake_v07.price_batch_lr_bbs_pruned = _make_batch_fn("lr_bbs_pruned")

        stats_calls = []

        def _batch_pruning_stats(
            callput, S, K, r, T, sigma, q, nsteps=51, model="lr", use_bbs=False, exercise="american"
        ):
            stats_calls.append((model, use_bbs, nsteps))
            # Exact Step 7 key schema: has unpruned_fallback_count, NO lr_fallback_count.
            return {
                "total_nodes": 100,
                "cont_evals": 40,
                "intr_evals": 10,
                "deep_ex_skipped": 60,
                "euro_tail_nodes": 5,
                "cont_skip_pct": 60.0,
                "intr_skip_pct": 90.0,
                "unpruned_fallback_count": 7,
            }

        fake_v07.batch_pruning_stats = _batch_pruning_stats

        arrays = self._tiny_arrays()
        with mock.patch.dict(sys.modules, {"v07_boundary_pruning": fake_v07}):
            variants = bpa.discover_variants(
                threads=4,
                include_orig=False,
                include_1d_numpy=False,
                include_lr_bbs_ablation=True,
            )
            for vid in (
                "v07_crr_pruned",
                "v07_lr_pruned",
                "v07_lr_richardson_pruned",
                "v07_lr_bbs_pruned",
            ):
                self.assertIn(vid, variants, msg=f"Missing v07 variant: {vid}")

            p_crr, _ = variants["v07_crr_pruned"].run(arrays, 50)
            p_lr, _ = variants["v07_lr_pruned"].run(arrays, 51)
            p_lrr, _ = variants["v07_lr_richardson_pruned"].run(arrays, 51)
            p_lrb, _ = variants["v07_lr_bbs_pruned"].run(arrays, 51)
            for arr in (p_crr, p_lr, p_lrr, p_lrb):
                self.assertEqual(arr.dtype, np.float64)
                self.assertEqual(arr.shape, (2,))

            by_name = {name: (n, ex, kw) for name, n, ex, kw in calls}
            self.assertEqual(by_name["lr_pruned"][0], 51)
            self.assertTrue(by_name["lr_pruned"][2].get("use_pruning", True))
            self.assertFalse(by_name["lr_pruned"][2].get("use_bbs", False))
            self.assertEqual(by_name["lr_richardson_pruned"][0], 51)
            self.assertTrue(by_name["lr_richardson_pruned"][2].get("use_pruning", True))

            # If the variant exposes a post-timing fallback/stats hook, verify it reads unpruned_fallback_count.
            for vid in ("v07_lr_pruned", "v07_lr_bbs_pruned"):
                spec = variants[vid]
                hook = getattr(spec, "fallback_stats_fn", None) or getattr(spec, "get_fallback_count", None)
                if callable(hook):
                    fb = hook(arrays, 51)
                    self.assertEqual(fb, 7)

        for vid in ("v07_lr_pruned", "v07_lr_richardson_pruned", "v07_lr_bbs_pruned"):
            for bad_n in (1, 3, 9, 10, 50, 100):
                with self.assertRaises(ValueError):
                    bpa.validate_variant_nsteps(vid, bad_n)
            for good_n in (11, 51, 101, 1001):
                bpa.validate_variant_nsteps(vid, good_n)

    def test_v09_mock_adapter_registration_defaults_and_richardson(self) -> None:
        # Audit Fix B.1/B.2: v09_parallel_lr defaults to use_bbs=False, and
        # v09_parallel_lr_richardson is registered calling price_batch_parallel_lr_richardson.
        lr_calls = []
        rich_calls = []
        fake_v09 = types.ModuleType("v09_batch_parallel_lr")
        fake_v09.__file__ = "/tmp/v09_batch_parallel_lr.cpython-312-x86_64-linux-gnu.so"

        def _price_batch_parallel_lr(
            callput,
            S,
            K,
            r,
            T,
            sigma,
            q,
            nsteps=51,
            exercise="american",
            use_bbs=False,
            use_boundary=True,
            parallel=True,
            num_threads=0,
            schedule="guided",
        ):
            lr_calls.append(
                {
                    "nsteps": nsteps,
                    "exercise": exercise,
                    "use_bbs": use_bbs,
                    "use_boundary": use_boundary,
                    "parallel": parallel,
                    "num_threads": num_threads,
                }
            )
            return np.full(len(S), 35.0, dtype=np.float64)

        def _price_batch_parallel_lr_richardson(
            callput,
            S,
            K,
            r,
            T,
            sigma,
            q,
            nsteps=51,
            exercise="american",
            use_boundary=True,
            parallel=True,
            num_threads=0,
            schedule="guided",
        ):
            rich_calls.append(
                {
                    "nsteps": nsteps,
                    "exercise": exercise,
                    "use_boundary": use_boundary,
                    "parallel": parallel,
                    "num_threads": num_threads,
                }
            )
            return np.full(len(S), 35.0, dtype=np.float64)

        fake_v09.price_batch_parallel_lr = _price_batch_parallel_lr
        fake_v09.price_batch_parallel_lr_richardson = _price_batch_parallel_lr_richardson

        arrays = self._tiny_arrays()
        with mock.patch.dict(sys.modules, {"v09_batch_parallel_lr": fake_v09}):
            variants_default = bpa.discover_variants(
                threads=8,
                include_orig=False,
                include_1d_numpy=False,
                include_lr_bbs_ablation=False,
            )
            self.assertIn("v09_parallel_lr_1t", variants_default)
            self.assertIn("v09_parallel_lr", variants_default)
            self.assertIn("v09_parallel_lr_richardson", variants_default)
            self.assertNotIn("v09_parallel_lr_bbs", variants_default)

            variants_default["v09_parallel_lr_1t"].run(arrays, 51)
            variants_default["v09_parallel_lr"].run(arrays, 51)
            variants_default["v09_parallel_lr_richardson"].run(arrays, 51)

            self.assertEqual(len(lr_calls), 2)
            self.assertFalse(lr_calls[0]["use_bbs"])
            self.assertFalse(lr_calls[0]["parallel"])
            self.assertEqual(lr_calls[0]["num_threads"], 1)

            self.assertFalse(lr_calls[1]["use_bbs"])
            self.assertTrue(lr_calls[1]["parallel"])
            self.assertEqual(lr_calls[1]["num_threads"], 8)

            self.assertEqual(len(rich_calls), 1)
            self.assertEqual(rich_calls[0]["nsteps"], 51)
            self.assertTrue(rich_calls[0]["use_boundary"])
            self.assertTrue(rich_calls[0]["parallel"])
            self.assertEqual(rich_calls[0]["num_threads"], 8)

            variants_ablation = bpa.discover_variants(
                threads=8,
                include_orig=False,
                include_1d_numpy=False,
                include_lr_bbs_ablation=True,
            )
            self.assertIn("v09_parallel_lr_bbs", variants_ablation)
            variants_ablation["v09_parallel_lr_bbs"].run(arrays, 51)
            self.assertTrue(lr_calls[-1]["use_bbs"])
            self.assertTrue(lr_calls[-1]["parallel"])
            self.assertEqual(lr_calls[-1]["num_threads"], 8)

        for vid in (
            "v09_parallel_lr_1t",
            "v09_parallel_lr",
            "v09_parallel_lr_richardson",
            "v09_parallel_lr_bbs",
        ):
            for bad_n in (1, 3, 9, 10, 50, 100):
                with self.assertRaises(ValueError):
                    bpa.validate_variant_nsteps(vid, bad_n)
            for good_n in (11, 51, 101, 2001):
                bpa.validate_variant_nsteps(vid, good_n)

    def test_source_hygiene_and_audit_compliance(self) -> None:
        src_path = ROOT / "scripts" / "benchmarks" / "benchmark_pareto_all.py"
        src = src_path.read_text(encoding="utf-8")

        # Strict style rule: zero em dashes anywhere in source code.
        self.assertNotIn("\u2014", src, msg="Found forbidden em dash in benchmark_pareto_all.py")

        # Audit Fix B.4: no references to removed per-step compile scripts.
        for stale_script in (
            "compile_reference_oracle",
            "build_v04_bbs",
            "compile_step06",
            "compile_v07_boundary_pruning",
            "compile_v08_v09",
        ):
            self.assertNotIn(
                stale_script,
                src,
                msg=f"Found stale fragmented compile script reference: {stale_script}",
            )

        # Audit Fix B.1/B.2: query unpruned_fallback_count from v07, never lr_fallback_count,
        # and never claim v07 falls back to CRR.
        self.assertIn("unpruned_fallback_count", src)
        self.assertNotIn('"lr_fallback_count"', src)
        self.assertNotIn("'lr_fallback_count'", src)
        self.assertIsNone(
            re.search(r"falls\s+back\s+to\s+crr", src, flags=re.IGNORECASE),
            msg="Found stale claim that v07 falls back to CRR",
        )

        # Audit Fix B.2: no stale LR_BBS(5001) Step 2 oracle references.
        self.assertIsNone(
            re.search(r"lr[\s_+]bbs\s*\(\s*5,?001\s*\)", src, flags=re.IGNORECASE),
            msg="Found stale LR_BBS(5001) oracle reference",
        )

        # Audit Fix B.3: no stale (N // 2) | 1 formula.
        self.assertIsNone(
            re.search(r"\(\s*(?:n|nsteps|N)\s*//\s*2\s*\)\s*\|\s*1", src),
            msg="Found stale (N // 2) | 1 formula; must use ((N - 2) // 2) | 1",
        )


class TestCrossVariantParity(unittest.TestCase):
    """Cross-variant CRR/LR parity, OpenMP thread invariance, and row-order checks."""

    @classmethod
    def setUpClass(cls) -> None:
        # 12-contract basket covering standard q=0.013, high-div q=0.050, deep ITM/OTM,
        # and real SPY extreme rows: idx=0 (sigma=3.29285), idx=51 (sigma=0.01488),
        # idx=4122 (T=2.515, sigma=0.01488), idx=5429 (d1=178.823), idx=8167 (deep-ITM put).
        contracts = [
            (1, 689.17, 690.0, 0.045, 0.50, 0.20, 0.013),
            (-1, 689.17, 690.0, 0.045, 0.50, 0.20, 0.013),
            (1, 689.17, 650.0, 0.045, 0.75, 0.22, 0.050),
            (-1, 689.17, 730.0, 0.045, 0.75, 0.22, 0.050),
            (1, 689.17, 820.0, 0.045, 0.25, 0.18, 0.013),
            (-1, 689.17, 560.0, 0.045, 0.25, 0.28, 0.050),
            (1, 689.17, 600.0, 0.045, 1.50, 0.25, 0.050),
            (-1, 681.76, 870.0, 0.045, 2.5123287671232877, 0.268530011177063, 0.013),
            (1, 689.17, 210.0, 0.045, 0.021917808219178082, 3.2928500175476074, 0.013),
            (1, 689.17, 620.0, 0.045, 0.021917808219178082, 0.014879999682307243, 0.013),
            (1, 689.17, 385.0, 0.045, 2.515068493150685, 0.014879999682307243, 0.013),
            (1, 681.76, 300.0, 0.045, 0.0958904109589041, 0.014879999682307243, 0.013),
        ]
        cls.callput_i64 = np.ascontiguousarray([c[0] for c in contracts], dtype=np.int64)
        cls.callput_i8 = np.ascontiguousarray(cls.callput_i64, dtype=np.int8)
        cls.S = np.ascontiguousarray([c[1] for c in contracts], dtype=np.float64)
        cls.K = np.ascontiguousarray([c[2] for c in contracts], dtype=np.float64)
        cls.r = np.ascontiguousarray([c[3] for c in contracts], dtype=np.float64)
        cls.T = np.ascontiguousarray([c[4] for c in contracts], dtype=np.float64)
        cls.sigma = np.ascontiguousarray([c[5] for c in contracts], dtype=np.float64)
        cls.q = np.ascontiguousarray([c[6] for c in contracts], dtype=np.float64)
        cls.intrinsic = np.maximum(0.0, cls.callput_i64 * (cls.S - cls.K))
        cls.upper_bound = np.where(cls.callput_i64 == 1, cls.S, cls.K)
        cls.arrays = {
            "callput_i64": cls.callput_i64,
            "callput_i8": cls.callput_i8,
            "S": cls.S,
            "K": cls.K,
            "r": cls.r,
            "T": cls.T,
            "sigma": cls.sigma,
            "q": cls.q,
        }
        cls.non_sat_mask = _compute_lr_non_sat_mask(
            cls.S, cls.K, cls.r, cls.T, cls.sigma, cls.q, nsteps=51
        )
        cls.sat_mask = ~cls.non_sat_mask
        cls.ref_prices = 0.5 * (
            _price_crr_fast_reference(
                cls.callput_i64, cls.S, cls.K, cls.r, cls.T, cls.sigma, cls.q, nsteps=400
            )
            + _price_crr_fast_reference(
                cls.callput_i64, cls.S, cls.K, cls.r, cls.T, cls.sigma, cls.q, nsteps=401
            )
        )
        cls.variants = bpa.discover_variants(
            threads=4,
            include_orig=False,
            include_1d_numpy=False,
            include_lr_bbs_ablation=True,
        )

    def test_basket_partition_non_empty(self) -> None:
        self.assertTrue(np.any(self.non_sat_mask))
        self.assertTrue(np.any(self.sat_mask))

    def test_crr_exact_parity_n50(self) -> None:
        self.assertIn("v01_crr_pure_python", self.variants)
        crr_ids = [
            vid
            for vid in (
                "v01_crr_pure_python",
                "v02_crr_numpy_batch",
                "v03_crr_compiled",
                "v07_crr_pruned",
                "v08_shared_lattice_crr",
            )
            if vid in self.variants
        ]
        results = {}
        for vid in crr_ids:
            prices, _ = self.variants[vid].run(self.arrays, 50)
            self.assertTrue(np.all(np.isfinite(prices)), msg=f"Non-finite in {vid}")
            self.assertTrue(np.all(prices >= -1e-12), msg=f"Negative in {vid}")
            self.assertTrue(
                np.all(prices >= self.intrinsic - 1e-9), msg=f"Below intrinsic in {vid}"
            )
            self.assertTrue(
                np.all(prices <= self.upper_bound + 1e-9), msg=f"Above upper bound in {vid}"
            )
            results[vid] = prices

        ref_v01 = results["v01_crr_pure_python"]
        for vid in crr_ids[1:]:
            max_diff = float(np.max(np.abs(results[vid] - ref_v01)))
            self.assertLess(max_diff, 1e-11, msg=f"CRR parity failed for {vid}: {max_diff}")

    def test_lr_plain_parity_n51_non_sat(self) -> None:
        plain_ids = [
            vid
            for vid in ("v06_lr", "v07_lr_pruned", "v09_parallel_lr_1t", "v09_parallel_lr")
            if vid in self.variants
        ]
        if len(plain_ids) < 2:
            self.skipTest("Fewer than 2 plain-LR variants are currently built")
        outputs = {vid: self.variants[vid].run(self.arrays, 51)[0] for vid in plain_ids}
        anchor = outputs[plain_ids[0]][self.non_sat_mask]
        for vid in plain_ids[1:]:
            max_diff = float(np.max(np.abs(outputs[vid][self.non_sat_mask] - anchor)))
            self.assertLess(
                max_diff,
                1e-11,
                msg=f"Plain-LR parity failed ({plain_ids[0]} vs {vid}): {max_diff}",
            )

    def test_lr_richardson_parity_n51_non_sat(self) -> None:
        rich_ids = [
            vid
            for vid in (
                "v06b_lr_richardson",
                "v07_lr_richardson_pruned",
                "v09_parallel_lr_richardson",
            )
            if vid in self.variants
        ]
        if len(rich_ids) < 2:
            self.skipTest("Fewer than 2 LR+Richardson variants are currently built")
        outputs = {vid: self.variants[vid].run(self.arrays, 51)[0] for vid in rich_ids}
        anchor = outputs[rich_ids[0]][self.non_sat_mask]
        for vid in rich_ids[1:]:
            max_diff = float(np.max(np.abs(outputs[vid][self.non_sat_mask] - anchor)))
            self.assertLess(
                max_diff,
                1e-11,
                msg=f"LR+Richardson parity failed ({rich_ids[0]} vs {vid}): {max_diff}",
            )

    def test_lr_bbs_parity_n51_non_sat(self) -> None:
        bbs_ids = [
            vid
            for vid in ("v06_lr_bbs", "v07_lr_bbs_pruned", "v09_parallel_lr_bbs")
            if vid in self.variants
        ]
        if len(bbs_ids) < 2:
            self.skipTest("Fewer than 2 LR+BBS variants are currently built")
        outputs = {vid: self.variants[vid].run(self.arrays, 51)[0] for vid in bbs_ids}
        anchor = outputs[bbs_ids[0]][self.non_sat_mask]
        for vid in bbs_ids[1:]:
            max_diff = float(np.max(np.abs(outputs[vid][self.non_sat_mask] - anchor)))
            self.assertLess(
                max_diff,
                1e-11,
                msg=f"LR+BBS parity failed ({bbs_ids[0]} vs {vid}): {max_diff}",
            )

    def test_openmp_thread_invariance_n51_all_rows(self) -> None:
        if "v09_parallel_lr_1t" not in self.variants or "v09_parallel_lr" not in self.variants:
            self.skipTest("v09_batch_parallel_lr is not currently built")
        p_1t, _ = self.variants["v09_parallel_lr_1t"].run(self.arrays, 51)
        p_mt, _ = self.variants["v09_parallel_lr"].run(self.arrays, 51)
        max_diff = float(np.max(np.abs(p_1t - p_mt)))
        self.assertLess(max_diff, 1e-12, msg=f"OpenMP invariance (plain LR) failed: {max_diff}")

        if "v09_parallel_lr_richardson" in self.variants:
            import v09_batch_parallel_lr as v09_mod

            p_rich_1t, _ = bpa._unpack_price_result(
                v09_mod.price_batch_parallel_lr_richardson(
                    self.callput_i8,
                    self.S,
                    self.K,
                    self.r,
                    self.T,
                    self.sigma,
                    self.q,
                    nsteps=51,
                    use_boundary=True,
                    parallel=False,
                    num_threads=1,
                )
            )
            p_rich_mt, _ = self.variants["v09_parallel_lr_richardson"].run(self.arrays, 51)
            max_diff_rich = float(np.max(np.abs(p_rich_1t - p_rich_mt)))
            self.assertLess(
                max_diff_rich,
                1e-12,
                msg=f"OpenMP invariance (LR+Richardson) failed: {max_diff_rich}",
            )

        if "v09_parallel_lr_bbs" in self.variants:
            import v09_batch_parallel_lr as v09_mod

            p_bbs_1t, _ = bpa._unpack_price_result(
                v09_mod.price_batch_parallel_lr(
                    self.callput_i8,
                    self.S,
                    self.K,
                    self.r,
                    self.T,
                    self.sigma,
                    self.q,
                    nsteps=51,
                    use_bbs=True,
                    use_boundary=True,
                    parallel=False,
                    num_threads=1,
                )
            )
            p_bbs_mt, _ = self.variants["v09_parallel_lr_bbs"].run(self.arrays, 51)
            max_diff_bbs = float(np.max(np.abs(p_bbs_1t - p_bbs_mt)))
            self.assertLess(
                max_diff_bbs,
                1e-12,
                msg=f"OpenMP invariance (LR+BBS) failed: {max_diff_bbs}",
            )

    def test_saturated_extreme_rows_bounds_and_ref_agreement(self) -> None:
        lr_ids = [
            vid
            for vid in (
                "v06_lr",
                "v06_lr_bbs",
                "v06b_lr_richardson",
                "v07_lr_pruned",
                "v07_lr_richardson_pruned",
                "v07_lr_bbs_pruned",
                "v09_parallel_lr_1t",
                "v09_parallel_lr",
                "v09_parallel_lr_richardson",
                "v09_parallel_lr_bbs",
            )
            if vid in self.variants
        ]
        if not lr_ids:
            self.skipTest("No LR variants are currently built")
        ref_sat = self.ref_prices[self.sat_mask]
        intr_sat = self.intrinsic[self.sat_mask]
        ub_sat = self.upper_bound[self.sat_mask]
        for vid in lr_ids:
            prices, _ = self.variants[vid].run(self.arrays, 51)
            p_sat = prices[self.sat_mask]
            self.assertTrue(np.all(np.isfinite(p_sat)), msg=f"Non-finite sat row in {vid}")
            self.assertTrue(
                np.all(p_sat >= intr_sat - 1e-9), msg=f"Lower bound violated in {vid}"
            )
            self.assertTrue(
                np.all(p_sat <= ub_sat + 1e-9), msg=f"Upper bound violated in {vid}"
            )
            max_ref_diff = float(np.max(np.abs(p_sat - ref_sat)))
            self.assertLess(
                max_ref_diff,
                0.05,
                msg=f"Saturated row ref disagreement in {vid}: {max_ref_diff}",
            )

    def test_shuffled_input_row_order_preservation_v08_v09(self) -> None:
        target_ids = [
            (vid, nsteps)
            for vid, nsteps in (
                ("v08_shared_lattice_crr", 50),
                ("v08_shared_lattice_tian_bbs", 50),
                ("v09_parallel_lr_1t", 51),
                ("v09_parallel_lr", 51),
                ("v09_parallel_lr_richardson", 51),
            )
            if vid in self.variants
        ]
        if not target_ids:
            self.skipTest("Neither v08 nor v09 is currently built")

        df = pd.read_parquet(PROC_DIR / "stratified_100_chain.parquet")
        cp_i64 = np.ascontiguousarray(
            np.where(df["option_type"].to_numpy() == "call", 1, -1), dtype=np.int64
        )
        cp_i8 = np.ascontiguousarray(cp_i64, dtype=np.int8)
        S = np.ascontiguousarray(df["S"].to_numpy(dtype=np.float64))
        K = np.ascontiguousarray(df["K"].to_numpy(dtype=np.float64))
        r = np.ascontiguousarray(df["r"].to_numpy(dtype=np.float64))
        T = np.ascontiguousarray(df["T"].to_numpy(dtype=np.float64))
        sigma = np.ascontiguousarray(df["sigma"].to_numpy(dtype=np.float64))
        q = np.ascontiguousarray(df["q"].to_numpy(dtype=np.float64))

        orig_arrays = {
            "callput_i64": cp_i64,
            "callput_i8": cp_i8,
            "S": S,
            "K": K,
            "r": r,
            "T": T,
            "sigma": sigma,
            "q": q,
        }
        rng = np.random.default_rng(123)
        perm = rng.permutation(len(S))
        inv_perm = np.argsort(perm)
        shuf_arrays = {
            k: np.ascontiguousarray(v[perm]) for k, v in orig_arrays.items()
        }

        for vid, nsteps in target_ids:
            p_orig, _ = self.variants[vid].run(orig_arrays, nsteps)
            p_shuf, _ = self.variants[vid].run(shuf_arrays, nsteps)
            max_diff = float(np.max(np.abs(p_shuf[inv_perm] - p_orig)))
            self.assertLess(
                max_diff,
                1e-12,
                msg=f"Row-order mismatch on shuffled input for {vid}: {max_diff}",
            )


class TestEndToEndSmoke(unittest.TestCase):
    """End-to-end --quick smoke run into a TemporaryDirectory outside the repo."""

    def test_cli_all_quick_and_report_regeneration(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_str:
            tmp_root = Path(tmp_str)
            tmp_data = tmp_root / "data_processed"
            tmp_data.mkdir(parents=True, exist_ok=True)
            tmp_out = tmp_root / "results_smoke"
            tmp_out_report = tmp_root / "results_report_only"

            # Copy stratified_100 subsets into temp dir and ensure ref_price exists
            # without modifying any real Parquet file in data/processed/.
            for fname in ("stratified_100_chain.parquet", "stratified_100_high_div.parquet"):
                df = pd.read_parquet(PROC_DIR / fname)
                if "ref_price" not in df.columns:
                    cp = np.where(df["option_type"].to_numpy() == "call", 1, -1).astype(
                        np.int64
                    )
                    ref = _price_crr_fast_reference(
                        cp,
                        df["S"].to_numpy(dtype=np.float64),
                        df["K"].to_numpy(dtype=np.float64),
                        df["r"].to_numpy(dtype=np.float64),
                        df["T"].to_numpy(dtype=np.float64),
                        df["sigma"].to_numpy(dtype=np.float64),
                        df["q"].to_numpy(dtype=np.float64),
                        nsteps=200,
                    )
                    df["ref_price"] = ref
                df.to_parquet(tmp_data / fname, index=False)

            env = os.environ.copy()
            env["OPENBLAS_NUM_THREADS"] = "1"
            env["MKL_NUM_THREADS"] = "1"
            env["BLIS_NUM_THREADS"] = "1"
            env["VECLIB_MAXIMUM_THREADS"] = "1"
            env["NUMEXPR_NUM_THREADS"] = "1"
            env["MPLCONFIGDIR"] = "/tmp/mplconfig"

            cmd_all = [
                sys.executable,
                str(ROOT / "scripts" / "benchmarks" / "benchmark_pareto_all.py"),
                "all",
                "--quick",
                "--repeats",
                "2",
                "--threads",
                "4",
                "--data-dir",
                str(tmp_data),
                "--out-dir",
                str(tmp_out),
            ]
            proc = subprocess.run(
                cmd_all,
                cwd=str(ROOT),
                env=env,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(
                proc.returncode,
                0,
                msg=f"benchmark_pareto_all.py all --quick failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}",
            )

            expected_files = [
                "pareto_raw_results.json",
                "pareto_sweep_table.csv",
                "pareto_summary.md",
                "pareto_rms_base.png",
                "pareto_rms_base.svg",
                "pareto_rms_high_div.png",
                "pareto_rms_high_div.svg",
                "pareto_max_err_panel.png",
                "pareto_max_err_panel.svg",
                "speedup_waterfall.png",
                "speedup_waterfall.svg",
            ]
            for name in expected_files:
                fpath = tmp_out / name
                self.assertTrue(fpath.exists(), msg=f"Missing output artifact: {name}")
                self.assertGreater(fpath.stat().st_size, 0, msg=f"Empty output artifact: {name}")

            # Verify JSON payload and dynamic M=100 metadata
            with (tmp_out / "pareto_raw_results.json").open("r", encoding="utf-8") as fh:
                payload = json.load(fh)
            self.assertIn("metadata", payload)
            self.assertIn("datasets", payload)
            for ds_key in ("base", "high_div"):
                self.assertIn(ds_key, payload["datasets"])
                ds_obj = payload["datasets"][ds_key]
                self.assertEqual(ds_obj["n_contracts"], 100)
                self.assertGreater(len(ds_obj["measurements"]), 0)
                # Verify latency_us matches dynamic M=100 scaling: median_s * 1e6 / 100
                for rec in ds_obj["measurements"]:
                    if rec.get("status") == "ok" and rec.get("median_s"):
                        expected_us = rec["median_s"] * 1e6 / 100.0
                        if "latency_us" in rec:
                            self.assertAlmostEqual(rec["latency_us"], expected_us, places=6)

            # Verify CSV parses cleanly
            csv_df = pd.read_csv(tmp_out / "pareto_sweep_table.csv")
            self.assertGreater(len(csv_df), 0)
            for col in ("dataset", "variant_id", "nsteps", "median_s", "rms_error", "max_abs_error"):
                self.assertIn(col, csv_df.columns)

            # Verify Markdown report has tables, zero NaN table cells, and audit-clean prose
            md_text = (tmp_out / "pareto_summary.md").read_text(encoding="utf-8")
            self.assertIn("|", md_text)
            self.assertNotIn("\u2014", md_text, msg="Found forbidden em dash in pareto_summary.md")
            self.assertIsNone(
                re.search(r"lr[\s_+]bbs\s*\(\s*5,?001\s*\)", md_text, flags=re.IGNORECASE),
                msg="Found stale LR_BBS(5001) oracle claim in pareto_summary.md",
            )
            self.assertIsNone(
                re.search(r"falls\s+back\s+to\s+crr", md_text, flags=re.IGNORECASE),
                msg="Found stale v07 CRR fallback claim in pareto_summary.md",
            )
            for line in md_text.splitlines():
                if line.strip().startswith("|"):
                    cells = [c.strip().lower() for c in line.strip().split("|")]
                    self.assertNotIn("nan", cells, msg=f"Found NaN cell in Markdown table: {line}")

            # Verify SVG files parse cleanly as valid XML and PNG files have valid PNG magic header
            for stem in (
                "pareto_rms_base",
                "pareto_rms_high_div",
                "pareto_max_err_panel",
                "speedup_waterfall",
            ):
                svg_root = ET.fromstring((tmp_out / f"{stem}.svg").read_text(encoding="utf-8"))
                self.assertTrue(svg_root.tag.endswith("svg"), msg=f"Invalid SVG root in {stem}.svg")
                png_header = (tmp_out / f"{stem}.png").read_bytes()[:8]
                self.assertEqual(png_header, b"\x89PNG\r\n\x1a\n", msg=f"Invalid PNG header in {stem}.png")

            # Verify decoupled `report` subcommand regenerates plots and Markdown cleanly
            cmd_report = [
                sys.executable,
                str(ROOT / "scripts" / "benchmarks" / "benchmark_pareto_all.py"),
                "report",
                "--in-json",
                str(tmp_out / "pareto_raw_results.json"),
                "--out-dir",
                str(tmp_out_report),
            ]
            proc_rep = subprocess.run(
                cmd_report,
                cwd=str(ROOT),
                env=env,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(
                proc_rep.returncode,
                0,
                msg=f"report subcommand failed:\nSTDOUT:\n{proc_rep.stdout}\nSTDERR:\n{proc_rep.stderr}",
            )
            for name in expected_files[2:]:  # summary + 4 PNG/SVG pairs
                fpath = tmp_out_report / name
                self.assertTrue(fpath.exists(), msg=f"Missing report artifact: {name}")
                self.assertGreater(fpath.stat().st_size, 0, msg=f"Empty report artifact: {name}")


if __name__ == "__main__":
    unittest.main()
