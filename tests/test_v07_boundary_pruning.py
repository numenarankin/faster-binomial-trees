"""Unit tests for Step 7: Early Exercise Boundary Tracking (v07_boundary_pruning).

Covers:
1. Exact 0.00e+00 bit-for-bit internal parity (use_pruning=True vs False) on
   synthetic matrices and both full 8,169-option SPY benchmark chains.
2. Cross-module parity against v01_crr_pure_python and Steps 4 through 6
   (v03_crr_compiled, v04_crr_bbs, v05_tian, v06_leisen_reimer_bbs).
3. Early-exercise boundary recovery against BSc-Dissertation PSOR reference,
   FMNM perpetual put lower bound, Bjerksund-Stensland high-dividend call
   boundary, CRR discrete put-call symmetry, and dividend-ratio terminal limits.
4. Numerical edge-case guards, domain/nsteps validation, and exact pruning
   telemetry invariants.
"""

import csv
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
REF_BOUNDARY_CSV = (
    PROJECT_ROOT / "refs" / "BSc-Dissertation" / "results" / "exercise_boundary_reference.csv"
)

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'engines'))

from v01_crr_pure_python import crr_pure_python, price_batch_pure_python
import v07_boundary_pruning as v07


def _load_chain_arrays(filename: str) -> dict:
    """Load a SPY benchmark Parquet chain into contiguous NumPy arrays."""
    df = pd.read_parquet(DATA_DIR / filename)
    cp = np.where(df["option_type"].to_numpy() == "call", 1, -1).astype(np.int8)
    return {
        "callput": np.ascontiguousarray(cp, dtype=np.int8),
        "S": np.ascontiguousarray(df["S"].to_numpy(dtype=np.float64)),
        "K": np.ascontiguousarray(df["K"].to_numpy(dtype=np.float64)),
        "r": np.ascontiguousarray(df["r"].to_numpy(dtype=np.float64)),
        "T": np.ascontiguousarray(df["T"].to_numpy(dtype=np.float64)),
        "sigma": np.ascontiguousarray(df["sigma"].to_numpy(dtype=np.float64)),
        "q": np.ascontiguousarray(df["q"].to_numpy(dtype=np.float64)),
    }


def _load_psor_reference_boundary() -> dict[float, float]:
    """Load the 41-point BSc-Dissertation PSOR reference boundary."""
    if REF_BOUNDARY_CSV.exists():
        ref = {}
        with REF_BOUNDARY_CSV.open("r", newline="") as f:
            reader = csv.DictReader(f)
            for row in reader:
                ref[round(float(row["time_to_expiry"]), 6)] = float(row["S_star"])
        return ref
    return {
        0.025: 47.0,
        0.1: 45.075,
        0.25: 43.4,
        0.5: 41.95,
        0.75: 41.075,
        1.0: 40.45,
    }


def _bjerksund_stensland_call_boundary(
    K: float, r: float, q: float, sigma: float, tau: float
) -> float:
    """Bjerksund-Stensland analytical call boundary approximation (q > 0)."""
    b = r - q
    sigma2 = sigma * sigma
    phi = 0.5 - b / sigma2
    beta = phi + math.sqrt(max(0.0, phi * phi + 2.0 * r / sigma2))
    b_inf = (beta / (beta - 1.0)) * K
    b_0 = max(K, (r / q) * K) if q > 0.0 else K
    h = -(b * tau + 2.0 * sigma * math.sqrt(tau)) * (b_0 / (b_inf - b_0))
    return b_0 + (b_inf - b_0) * (1.0 - math.exp(h))


def _call_scalar_model(
    model: str,
    callput: int,
    S0: float,
    K: float,
    r: float,
    T: float,
    sigma: float,
    q: float,
    nsteps: int,
    exercise: str = "american",
    use_pruning: bool = True,
    force_odd: bool = False,
) -> float:
    """Dispatch scalar call to the corresponding v07 scalar API."""
    if model == "crr":
        return v07.price_crr_pruned(
            callput, S0, K, r, T, sigma, divrate=q, nsteps=nsteps,
            exercise=exercise, use_pruning=use_pruning,
        )
    if model == "crr_bbs":
        return v07.price_crr_bbs_pruned(
            callput, S0, K, r, T, sigma, divrate=q, nsteps=nsteps,
            exercise=exercise, use_pruning=use_pruning,
        )
    if model == "tian":
        return v07.price_tian_pruned(
            callput, S0, K, r, T, sigma, divrate=q, nsteps=nsteps,
            exercise=exercise, use_bbs=False, use_pruning=use_pruning,
        )
    if model == "tian_bbs":
        return v07.price_tian_pruned(
            callput, S0, K, r, T, sigma, divrate=q, nsteps=nsteps,
            exercise=exercise, use_bbs=True, use_pruning=use_pruning,
        )
    if model == "lr":
        return v07.price_lr_pruned(
            callput, S0, K, r, T, sigma, divrate=q, nsteps=nsteps,
            exercise=exercise, use_bbs=False, force_odd=force_odd,
            use_pruning=use_pruning,
        )
    if model == "lr_richardson":
        return v07.price_lr_richardson_pruned(
            callput, S0, K, r, T, sigma, divrate=q, nsteps=nsteps,
            exercise=exercise, force_odd=force_odd, use_pruning=use_pruning,
        )
    if model == "lr_bbs":
        return v07.price_lr_bbs_pruned(
            callput, S0, K, r, T, sigma, divrate=q, nsteps=nsteps,
            exercise=exercise, force_odd=force_odd, use_pruning=use_pruning,
        )
    raise ValueError(f"unknown model: {model}")


def _call_batch_model(
    model: str,
    arrays: dict,
    nsteps: int,
    exercise: str = "american",
    use_pruning: bool = True,
    force_odd: bool = False,
) -> np.ndarray:
    """Dispatch batch call to the dedicated v07 batch API."""
    args = (
        arrays["callput"],
        arrays["S"],
        arrays["K"],
        arrays["r"],
        arrays["T"],
        arrays["sigma"],
        arrays["q"],
    )
    if model == "crr":
        return v07.price_batch_crr_pruned(
            *args, nsteps=nsteps, exercise=exercise, use_pruning=use_pruning
        )
    if model == "crr_bbs":
        return v07.price_batch_crr_bbs_pruned(
            *args, nsteps=nsteps, exercise=exercise, use_pruning=use_pruning
        )
    if model == "tian":
        return v07.price_batch_tian_pruned(
            *args, nsteps=nsteps, exercise=exercise, use_bbs=False,
            use_pruning=use_pruning,
        )
    if model == "tian_bbs":
        return v07.price_batch_tian_pruned(
            *args, nsteps=nsteps, exercise=exercise, use_bbs=True,
            use_pruning=use_pruning,
        )
    if model == "lr":
        return v07.price_batch_lr_pruned(
            *args, nsteps=nsteps, exercise=exercise, use_bbs=False,
            force_odd=force_odd, use_pruning=use_pruning,
        )
    if model == "lr_richardson":
        return v07.price_batch_lr_richardson_pruned(
            *args, nsteps=nsteps, exercise=exercise, force_odd=force_odd,
            use_pruning=use_pruning,
        )
    if model == "lr_bbs":
        return v07.price_batch_lr_bbs_pruned(
            *args, nsteps=nsteps, exercise=exercise, force_odd=force_odd,
            use_pruning=use_pruning,
        )
    raise ValueError(f"unknown model: {model}")


ALL_MODELS = ("crr", "crr_bbs", "tian", "tian_bbs", "lr", "lr_richardson", "lr_bbs")

BASE_CHAIN = _load_chain_arrays("benchmark_chain.parquet")
HIGH_DIV_CHAIN = _load_chain_arrays("benchmark_chain_high_div.parquet")


class TestInternalParityAndBatchAPI(unittest.TestCase):
    """Test exact bit-for-bit pruned vs unpruned parity and batch/scalar APIs."""

    def test_scalar_bit_for_bit_parity_all_models(self):
        # Covers puts & calls, ITM/ATM/OTM, q=0, 0<q<r, q>r, and model step ranges.
        param_cases = [
            (1, 100.0, 80.0, 0.05, 1.0, 0.25, 0.0),
            (-1, 100.0, 80.0, 0.05, 1.0, 0.25, 0.0),
            (1, 100.0, 100.0, 0.05, 0.75, 0.20, 0.02),
            (-1, 100.0, 100.0, 0.05, 0.75, 0.20, 0.02),
            (1, 100.0, 120.0, 0.045, 0.5, 0.30, 0.06),
            (-1, 100.0, 120.0, 0.045, 0.5, 0.30, 0.06),
            (1, 100.0, 75.0, 0.045, 1.0, 0.20, 0.07),
            (-1, 100.0, 130.0, 0.045, 1.0, 0.20, 0.06),
        ]
        nsteps_by_model = {
            "crr": (1, 2, 3, 15, 50, 51, 100, 101, 201),
            "crr_bbs": (2, 3, 15, 50, 51, 100, 101, 201),
            "tian": (1, 2, 3, 15, 50, 51, 100, 101, 201),
            "tian_bbs": (2, 3, 15, 50, 51, 100, 101, 201),
            "lr": (1, 3, 15, 51, 101, 201),
            "lr_richardson": (3, 15, 51, 101, 201),
            "lr_bbs": (3, 15, 51, 101, 201),
        }

        for model in ALL_MODELS:
            for nsteps in nsteps_by_model[model]:
                for exercise in ("american", "european"):
                    for cp, S0, K, r, T, sig, q in param_cases:
                        p_pruned = _call_scalar_model(
                            model, cp, S0, K, r, T, sig, q, nsteps,
                            exercise=exercise, use_pruning=True,
                        )
                        p_unpruned = _call_scalar_model(
                            model, cp, S0, K, r, T, sig, q, nsteps,
                            exercise=exercise, use_pruning=False,
                        )
                        self.assertTrue(
                            math.isfinite(p_pruned),
                            f"non-finite pruned price for {model}, N={nsteps}",
                        )
                        self.assertGreaterEqual(p_pruned, 0.0)
                        self.assertEqual(
                            p_pruned,
                            p_unpruned,
                            f"parity mismatch for {model}, ex={exercise}, N={nsteps}, "
                            f"cp={cp}, K={K}, q={q}: {p_pruned} != {p_unpruned}",
                        )

    def test_borrow_cost_adds_to_divrate(self):
        scalar_calls = [
            lambda **kw: v07.price_crr_pruned(-1, 100.0, 105.0, 0.045, 0.5, 0.22, nsteps=51, **kw),
            lambda **kw: v07.price_crr_bbs_pruned(1, 100.0, 95.0, 0.045, 0.5, 0.22, nsteps=51, **kw),
            lambda **kw: v07.price_tian_pruned(-1, 100.0, 105.0, 0.045, 0.5, 0.22, nsteps=51, **kw),
            lambda **kw: v07.price_lr_pruned(1, 100.0, 95.0, 0.045, 0.5, 0.22, nsteps=51, **kw),
            lambda **kw: v07.price_lr_richardson_pruned(-1, 100.0, 105.0, 0.045, 0.5, 0.22, nsteps=51, **kw),
            lambda **kw: v07.price_lr_bbs_pruned(1, 100.0, 95.0, 0.045, 0.5, 0.22, nsteps=51, **kw),
        ]
        for fn in scalar_calls:
            p_split = fn(divrate=0.015, borrow_cost=0.035)
            p_combined = fn(divrate=0.050, borrow_cost=0.0)
            self.assertAlmostEqual(p_split, p_combined, places=14)

    def test_batch_matches_scalar_and_unified_dispatcher(self):
        sample = {
            "callput": np.array([1, -1, 1, -1, 1, -1], dtype=np.int8),
            "S": np.array([100.0, 100.0, 689.17, 689.17, 50.0, 120.0], dtype=np.float64),
            "K": np.array([95.0, 105.0, 690.0, 720.0, 40.0, 150.0], dtype=np.float64),
            "r": np.array([0.045, 0.045, 0.045, 0.045, 0.05, 0.03], dtype=np.float64),
            "T": np.array([0.5, 0.5, 0.25, 1.0, 0.75, 1.5], dtype=np.float64),
            "sigma": np.array([0.20, 0.25, 0.18, 0.30, 0.22, 0.35], dtype=np.float64),
            "q": np.array([0.05, 0.013, 0.05, 0.013, 0.0, 0.06], dtype=np.float64),
        }
        sample_int64 = dict(sample)
        sample_int64["callput"] = sample["callput"].astype(np.int64)

        for model in ALL_MODELS:
            batch_dedicated = _call_batch_model(model, sample, nsteps=51, use_pruning=True)
            batch_int64 = _call_batch_model(model, sample_int64, nsteps=51, use_pruning=True)
            batch_dispatched = v07.price_batch_pruned(
                sample["callput"], sample["S"], sample["K"], sample["r"],
                sample["T"], sample["sigma"], sample["q"],
                nsteps=51, model=model, exercise="american", use_pruning=True,
            )

            self.assertIsInstance(batch_dedicated, np.ndarray)
            self.assertEqual(batch_dedicated.dtype, np.float64)
            self.assertEqual(batch_dedicated.shape, (6,))
            np.testing.assert_array_equal(batch_dedicated, batch_int64)
            np.testing.assert_array_equal(batch_dedicated, batch_dispatched)

            for i in range(6):
                scalar = _call_scalar_model(
                    model,
                    int(sample["callput"][i]),
                    float(sample["S"][i]),
                    float(sample["K"][i]),
                    float(sample["r"][i]),
                    float(sample["T"][i]),
                    float(sample["sigma"][i]),
                    float(sample["q"][i]),
                    nsteps=51,
                    exercise="american",
                    use_pruning=True,
                )
                self.assertEqual(
                    batch_dedicated[i],
                    scalar,
                    f"batch vs scalar mismatch for {model} row {i}",
                )

        # Verify lr_bbs convenience wrapper matches lr(..., use_bbs=True)
        p_lr_bbs_scalar = v07.price_lr_bbs_pruned(-1, 100.0, 105.0, 0.05, 1.0, 0.2, nsteps=51)
        p_lr_flag_scalar = v07.price_lr_pruned(
            -1, 100.0, 105.0, 0.05, 1.0, 0.2, nsteps=51, use_bbs=True
        )
        self.assertEqual(p_lr_bbs_scalar, p_lr_flag_scalar)

    def test_force_odd_behavior_lr(self):
        # Even nsteps=50 with force_odd=True should succeed and keep exact parity.
        for model in ("lr", "lr_bbs", "lr_richardson"):
            p_pruned = _call_scalar_model(
                model, -1, 100.0, 105.0, 0.05, 1.0, 0.20, 0.02,
                nsteps=50, force_odd=True, use_pruning=True,
            )
            p_unpruned = _call_scalar_model(
                model, -1, 100.0, 105.0, 0.05, 1.0, 0.20, 0.02,
                nsteps=50, force_odd=True, use_pruning=False,
            )
            self.assertEqual(p_pruned, p_unpruned)
            # Matches odd nsteps=51 directly
            p_odd = _call_scalar_model(
                model, -1, 100.0, 105.0, 0.05, 1.0, 0.20, 0.02,
                nsteps=51, force_odd=False, use_pruning=True,
            )
            self.assertEqual(p_pruned, p_odd)

        sub = {k: v[:10] for k, v in BASE_CHAIN.items()}
        for model in ("lr", "lr_bbs", "lr_richardson"):
            b_force = _call_batch_model(model, sub, nsteps=50, force_odd=True)
            b_odd = _call_batch_model(model, sub, nsteps=51, force_odd=False)
            np.testing.assert_array_equal(b_force, b_odd)
            b_disp = v07.price_batch_pruned(
                sub["callput"], sub["S"], sub["K"], sub["r"],
                sub["T"], sub["sigma"], sub["q"],
                nsteps=50, model=model, force_odd=True,
            )
            np.testing.assert_array_equal(b_disp, b_odd)

    def test_empty_batch_returns_empty_float64(self):
        empty = {
            "callput": np.empty(0, dtype=np.int8),
            "S": np.empty(0, dtype=np.float64),
            "K": np.empty(0, dtype=np.float64),
            "r": np.empty(0, dtype=np.float64),
            "T": np.empty(0, dtype=np.float64),
            "sigma": np.empty(0, dtype=np.float64),
            "q": np.empty(0, dtype=np.float64),
        }
        for model in ALL_MODELS:
            out = _call_batch_model(model, empty, nsteps=51)
            self.assertEqual(out.shape, (0,))
            self.assertEqual(out.dtype, np.float64)
            out_disp = v07.price_batch_pruned(
                empty["callput"], empty["S"], empty["K"], empty["r"],
                empty["T"], empty["sigma"], empty["q"],
                nsteps=51, model=model,
            )
            self.assertEqual(out_disp.shape, (0,))
            self.assertEqual(out_disp.dtype, np.float64)

    def test_full_spy_chain_parity_base_and_high_div(self):
        # Full 8,169-contract parity gate at N=51 and N=101 on both datasets.
        for label, arrays in (("base", BASE_CHAIN), ("high_div", HIGH_DIV_CHAIN)):
            self.assertEqual(len(arrays["S"]), 8169)
            for nsteps in (51, 101):
                for model in ALL_MODELS:
                    pruned = _call_batch_model(model, arrays, nsteps=nsteps, use_pruning=True)
                    unpruned = _call_batch_model(model, arrays, nsteps=nsteps, use_pruning=False)
                    self.assertTrue(
                        np.all(np.isfinite(pruned)),
                        f"non-finite pruned output on {label} {model} N={nsteps}",
                    )
                    self.assertTrue(
                        np.all(np.isfinite(unpruned)),
                        f"non-finite unpruned output on {label} {model} N={nsteps}",
                    )
                    max_diff = float(np.max(np.abs(pruned - unpruned)))
                    self.assertEqual(
                        max_diff,
                        0.0,
                        f"non-zero parity diff on {label} {model} N={nsteps}: {max_diff:.3e}",
                    )


class TestCrossModuleParity(unittest.TestCase):
    """Cross-module parity against v01 and compiled Steps 4 through 6."""

    def test_parity_with_v01_crr_pure_python(self):
        cases = [
            (1, 100.0, 95.0, 0.05, 1.0, 0.20, 0.00, 51, "american"),
            (-1, 100.0, 105.0, 0.05, 1.0, 0.20, 0.00, 51, "american"),
            (1, 100.0, 95.0, 0.045, 0.5, 0.25, 0.06, 100, "american"),
            (-1, 100.0, 110.0, 0.045, 0.5, 0.25, 0.013, 100, "american"),
            (1, 689.17, 690.0, 0.045, 0.25, 0.18, 0.013, 51, "european"),
            (-1, 689.17, 690.0, 0.045, 0.25, 0.18, 0.05, 51, "european"),
        ]
        for cp, S0, K, r, T, sig, q, nsteps, ex in cases:
            p_v01 = crr_pure_python(cp, S0, K, r, T, sig, divrate=q, nsteps=nsteps, exercise=ex)
            p_v07 = v07.price_crr_pruned(
                cp, S0, K, r, T, sig, divrate=q, nsteps=nsteps, exercise=ex
            )
            self.assertTrue(
                np.isclose(p_v07, p_v01, atol=1e-11, rtol=5e-13),
                f"v07 vs v01 mismatch: v07={p_v07}, v01={p_v01}, diff={abs(p_v07 - p_v01):.3e}",
            )

        # Check a representative slice of SPY contracts via batch API
        idx = np.linspace(0, len(BASE_CHAIN["S"]) - 1, 50, dtype=int)
        sub = {k: v[idx] for k, v in HIGH_DIV_CHAIN.items()}
        p_v01_batch = np.array(
            price_batch_pure_python(
                sub["callput"].tolist(),
                sub["S"].tolist(),
                sub["K"].tolist(),
                sub["r"].tolist(),
                sub["T"].tolist(),
                sub["sigma"].tolist(),
                sub["q"].tolist(),
                nsteps=51,
                exercise="american",
            ),
            dtype=np.float64,
        )
        p_v07_batch = v07.price_batch_crr_pruned(
            sub["callput"], sub["S"], sub["K"], sub["r"],
            sub["T"], sub["sigma"], sub["q"], nsteps=51, exercise="american",
        )
        np.testing.assert_allclose(p_v07_batch, p_v01_batch, atol=1e-11, rtol=5e-13)

    def test_parity_with_v03_crr_compiled(self):
        try:
            import v03_crr_compiled as v03
        except ImportError:
            self.skipTest("v03_crr_compiled is not compiled yet")

        for label, arrays in (("base", BASE_CHAIN), ("high_div", HIGH_DIV_CHAIN)):
            for exercise in ("american", "european"):
                p_v03 = v03.price_batch_compiled(
                    arrays["callput"], arrays["S"], arrays["K"], arrays["r"],
                    arrays["T"], arrays["sigma"], arrays["q"],
                    nsteps=51, exercise=exercise,
                )
                p_v07 = v07.price_batch_crr_pruned(
                    arrays["callput"], arrays["S"], arrays["K"], arrays["r"],
                    arrays["T"], arrays["sigma"], arrays["q"],
                    nsteps=51, exercise=exercise,
                )
                np.testing.assert_allclose(
                    p_v07, p_v03, atol=1e-11, rtol=5e-13,
                    err_msg=f"v07 vs v03 mismatch on {label} ({exercise})",
                )

    def test_parity_with_v04_crr_bbs(self):
        try:
            import v04_crr_bbs as v04
        except ImportError:
            self.skipTest("v04_crr_bbs is not compiled yet")

        for label, arrays in (("base", BASE_CHAIN), ("high_div", HIGH_DIV_CHAIN)):
            for exercise in ("american", "european"):
                p_v04 = v04.price_batch_crr_bbs(
                    arrays["callput"], arrays["S"], arrays["K"], arrays["r"],
                    arrays["T"], arrays["sigma"], arrays["q"],
                    nsteps=51, exercise=exercise,
                )
                p_v07 = v07.price_batch_crr_bbs_pruned(
                    arrays["callput"], arrays["S"], arrays["K"], arrays["r"],
                    arrays["T"], arrays["sigma"], arrays["q"],
                    nsteps=51, exercise=exercise,
                )
                np.testing.assert_allclose(
                    p_v07, p_v04, atol=1e-12, rtol=5e-14,
                    err_msg=f"v07 vs v04_crr_bbs mismatch on {label} ({exercise})",
                )

    def test_parity_with_v05_tian(self):
        try:
            import v05_tian as v05
        except ImportError:
            self.skipTest("v05_tian is not compiled yet")

        for label, arrays in (("base", BASE_CHAIN), ("high_div", HIGH_DIV_CHAIN)):
            for exercise in ("american", "european"):
                for use_bbs in (False, True):
                    p_v05 = v05.price_batch_tian(
                        arrays["callput"], arrays["S"], arrays["K"], arrays["r"],
                        arrays["T"], arrays["sigma"], arrays["q"],
                        nsteps=51, exercise=exercise, use_bbs=use_bbs,
                    )
                    p_v07 = v07.price_batch_tian_pruned(
                        arrays["callput"], arrays["S"], arrays["K"], arrays["r"],
                        arrays["T"], arrays["sigma"], arrays["q"],
                        nsteps=51, exercise=exercise, use_bbs=use_bbs,
                    )
                    np.testing.assert_allclose(
                        p_v07, p_v05, atol=1e-12, rtol=5e-14,
                        err_msg=(
                            f"v07 vs v05_tian (bbs={use_bbs}) mismatch on "
                            f"{label} ({exercise})"
                        ),
                    )

    def test_parity_with_v06_leisen_reimer(self):
        try:
            import v06_leisen_reimer_bbs as v06
        except ImportError:
            self.skipTest("v06_leisen_reimer_bbs is not compiled yet")

        # Audit Fix B.3: test BOTH N=51 (N_half=25) and N=101 (N_half=49) so
        # canonical ((N - 2) // 2) | 1 parity with v06 is verified when N % 4 == 1.
        for nsteps in (51, 101):
            for label, arrays in (("base", BASE_CHAIN), ("high_div", HIGH_DIV_CHAIN)):
                for exercise in ("american", "european"):
                    pairs = [
                        (
                            "lr",
                            v06.price_batch_lr(
                                arrays["callput"], arrays["S"], arrays["K"], arrays["r"],
                                arrays["T"], arrays["sigma"], arrays["q"],
                                nsteps=nsteps, exercise=exercise, use_bbs=False,
                            ),
                            v07.price_batch_lr_pruned(
                                arrays["callput"], arrays["S"], arrays["K"], arrays["r"],
                                arrays["T"], arrays["sigma"], arrays["q"],
                                nsteps=nsteps, exercise=exercise, use_bbs=False,
                            ),
                        ),
                        (
                            "lr_richardson",
                            v06.price_batch_lr_richardson(
                                arrays["callput"], arrays["S"], arrays["K"], arrays["r"],
                                arrays["T"], arrays["sigma"], arrays["q"],
                                nsteps=nsteps, exercise=exercise,
                            ),
                            v07.price_batch_lr_richardson_pruned(
                                arrays["callput"], arrays["S"], arrays["K"], arrays["r"],
                                arrays["T"], arrays["sigma"], arrays["q"],
                                nsteps=nsteps, exercise=exercise,
                            ),
                        ),
                        (
                            "lr_bbs",
                            v06.price_batch_lr_bbs(
                                arrays["callput"], arrays["S"], arrays["K"], arrays["r"],
                                arrays["T"], arrays["sigma"], arrays["q"],
                                nsteps=nsteps, exercise=exercise,
                            ),
                            v07.price_batch_lr_bbs_pruned(
                                arrays["callput"], arrays["S"], arrays["K"], arrays["r"],
                                arrays["T"], arrays["sigma"], arrays["q"],
                                nsteps=nsteps, exercise=exercise,
                            ),
                        ),
                    ]
                    for mode, p_v06, p_v07 in pairs:
                        np.testing.assert_allclose(
                            p_v07, p_v06, atol=1e-12, rtol=5e-14,
                            err_msg=(
                                f"v07 vs v06 ({mode}) mismatch on {label} "
                                f"({exercise}, N={nsteps})"
                            ),
                        )
                        # Explicitly verify extreme Tier-3 / deep-ITM SPY rows 5429 and 7860
                        for row_idx in (5429, 7860):
                            self.assertTrue(
                                np.isclose(
                                    float(p_v07[row_idx]),
                                    float(p_v06[row_idx]),
                                    atol=1e-12,
                                    rtol=5e-14,
                                ),
                                f"extreme row {row_idx} divergence for {mode} on "
                                f"{label} (N={nsteps}): v07={p_v07[row_idx]}, "
                                f"v06={p_v06[row_idx]}",
                            )


class TestExerciseBoundaryRecovery(unittest.TestCase):
    """Validate recovered early-exercise boundaries against analytical & PDE references."""

    def test_extract_boundary_structure_and_price_consistency(self):
        configs = [
            ("crr", False, 100),
            ("crr", True, 100),
            ("tian", False, 100),
            ("tian", True, 100),
            ("lr", False, 101),
            ("lr", True, 101),
        ]
        expected_keys = {
            "price",
            "time",
            "time_to_expiry",
            "k_star",
            "S_star_low",
            "S_star_high",
            "S_star_mid",
        }
        for model, use_bbs, nsteps in configs:
            res = v07.extract_exercise_boundary(
                -1, 100.0, 100.0, 0.05, 1.0, 0.20,
                divrate=0.01, nsteps=nsteps, model=model, use_bbs=use_bbs,
            )
            self.assertEqual(set(res.keys()), expected_keys)
            self.assertIsInstance(res["price"], float)
            self.assertEqual(res["k_star"].shape, (nsteps,))
            self.assertEqual(res["k_star"].dtype, np.int32)
            for key in ("time", "time_to_expiry", "S_star_low", "S_star_high", "S_star_mid"):
                self.assertEqual(res[key].shape, (nsteps,))
                self.assertEqual(res[key].dtype, np.float64)
            np.testing.assert_allclose(res["time"] + res["time_to_expiry"], 1.0, atol=1e-14)
            # Step 0 has only 1 node, so two-sided bracket midpoint is NaN.
            self.assertTrue(math.isnan(float(res["S_star_mid"][0])))

            # Price must match the scalar pricer exactly.
            full_model = f"{model}_bbs" if use_bbs else model
            p_scalar = _call_scalar_model(
                full_model, -1, 100.0, 100.0, 0.05, 1.0, 0.20, 0.01, nsteps=nsteps
            )
            self.assertEqual(res["price"], p_scalar)

    def test_bsc_dissertation_psor_reference_boundary(self):
        ref_map = _load_psor_reference_boundary()
        checkpoints = (0.025, 0.1, 0.25, 0.5, 0.75, 1.0)
        K, r, q, sigma, T = 50.0, 0.05, 0.0, 0.20, 1.25

        widths_by_n = {}
        for nsteps in (1000, 2000):
            dt = T / nsteps
            envelope = 1.5 * sigma * math.sqrt(dt) * K
            res = v07.extract_exercise_boundary(
                -1, 50.0, K, r, T, sigma, divrate=q, nsteps=nsteps, model="crr"
            )
            widths = []
            for tau in checkpoints:
                step_idx = int(round((T - tau) / dt))
                self.assertAlmostEqual(float(res["time_to_expiry"][step_idx]), tau, places=12)
                s_low = float(res["S_star_low"][step_idx])
                s_high = float(res["S_star_high"][step_idx])
                s_mid = float(res["S_star_mid"][step_idx])
                self.assertTrue(math.isfinite(s_low) and math.isfinite(s_high) and math.isfinite(s_mid))
                self.assertLess(s_low, s_mid)
                self.assertLess(s_mid, s_high)
                err = abs(s_mid - ref_map[tau])
                self.assertLessEqual(
                    err, envelope,
                    f"N={nsteps}, tau={tau}: mid={s_mid:.4f}, ref={ref_map[tau]:.4f}, "
                    f"err={err:.4f} > envelope={envelope:.4f}",
                )
                widths.append(s_high - s_low)
            widths_by_n[nsteps] = float(np.mean(widths))

        ratio = widths_by_n[1000] / widths_by_n[2000]
        self.assertLess(
            abs(ratio - math.sqrt(2.0)),
            0.05,
            f"mean bracket width shrinkage ratio {ratio:.4f} not close to sqrt(2)",
        )

    def test_fmnm_perpetual_put_lower_bound_and_monotonicity(self):
        K, r, q, sigma, T, nsteps = 100.0, 0.05, 0.0, 0.20, 1.0, 400
        s0_perpetual = K / (1.0 + (sigma * sigma) / (2.0 * r))
        res = v07.extract_exercise_boundary(
            -1, 100.0, K, r, T, sigma, divrate=q, nsteps=nsteps, model="crr"
        )
        mids = res["S_star_mid"]
        lows = res["S_star_low"]
        highs = res["S_star_high"]

        finite_indices = np.where(np.isfinite(mids))[0]
        self.assertGreater(len(finite_indices), 100)
        for idx in finite_indices:
            self.assertGreater(float(mids[idx]), s0_perpetual)
            self.assertLessEqual(float(mids[idx]), K)

        # Non-increasing in time_to_expiry (increasing step index n -> smaller tau)
        # within one discrete lattice step width.
        for idx in finite_indices[:-1]:
            if math.isfinite(float(mids[idx + 1])):
                step_width = float(highs[idx + 1] - lows[idx + 1])
                self.assertLessEqual(
                    float(mids[idx]),
                    float(mids[idx + 1]) + step_width + 1e-12,
                )

    def test_high_dividend_call_boundary_and_cone_exit_normalization(self):
        K, r, q, sigma, T, nsteps = 100.0, 0.045, 0.050, 0.20, 1.0, 400
        res = v07.extract_exercise_boundary(
            1, 100.0, K, r, T, sigma, divrate=q, nsteps=nsteps, model="crr"
        )
        mids = res["S_star_mid"]
        finite_idx = np.where(np.isfinite(mids))[0]
        self.assertGreater(len(finite_idx), 100)

        for idx in finite_idx:
            self.assertGreaterEqual(float(mids[idx]), K)

        # Boundary should increase with time to expiry tau.
        dt = T / nsteps
        idx_short = int(round((T - 0.05) / dt))
        idx_long = int(round((T - 0.75) / dt))
        self.assertGreater(float(mids[idx_long]), float(mids[idx_short]))

        # Agreement with Bjerksund-Stensland analytical boundary approximation.
        for tau in (0.10, 0.25, 0.50, 0.75):
            idx = int(round((T - tau) / dt))
            s_mid = float(mids[idx])
            bs_ref = _bjerksund_stensland_call_boundary(K, r, q, sigma, tau)
            rel_err = abs(s_mid - bs_ref) / bs_ref
            self.assertLess(
                rel_err,
                0.05,
                f"call boundary vs BS mismatch at tau={tau}: tree={s_mid:.3f}, bs={bs_ref:.3f}",
            )

        # Verify permanent cone exit normalizes k_star[n] == n + 1 for calls
        # and k_star[n] == -1 for puts.
        call_exit = v07.extract_exercise_boundary(
            1, 60.0, 100.0, 0.045, 1.0, 0.20, divrate=0.050, nsteps=200, model="crr"
        )
        no_ex_call = np.where(np.isnan(call_exit["S_star_high"]))[0]
        self.assertGreater(len(no_ex_call), 0)
        for n in no_ex_call:
            self.assertEqual(int(call_exit["k_star"][n]), int(n) + 1)
            self.assertTrue(math.isnan(float(call_exit["S_star_low"][n])))
            self.assertTrue(math.isnan(float(call_exit["S_star_high"][n])))
            self.assertTrue(math.isnan(float(call_exit["S_star_mid"][n])))

        put_exit = v07.extract_exercise_boundary(
            -1, 180.0, 100.0, 0.05, 1.0, 0.20, divrate=0.0, nsteps=200, model="crr"
        )
        no_ex_put = np.where(np.isnan(put_exit["S_star_low"]))[0]
        self.assertGreater(len(no_ex_put), 0)
        for n in no_ex_put:
            self.assertEqual(int(put_exit["k_star"][n]), -1)
            self.assertTrue(math.isnan(float(put_exit["S_star_low"][n])))
            self.assertTrue(math.isnan(float(put_exit["S_star_high"][n])))
            self.assertTrue(math.isnan(float(put_exit["S_star_mid"][n])))

    def test_crr_discrete_put_call_symmetry(self):
        cases = [
            (100.0, 100.0, 0.045, 0.050, 1.0, 0.20, 101),
            (95.0, 105.0, 0.050, 0.020, 0.75, 0.25, 100),
            (120.0, 100.0, 0.030, 0.060, 0.50, 0.30, 51),
        ]
        for S, K, r, q, T, sig, nsteps in cases:
            put_val = v07.price_crr_pruned(-1, S, K, r, T, sig, divrate=q, nsteps=nsteps)
            call_val = v07.price_crr_pruned(1, K, S, q, T, sig, divrate=r, nsteps=nsteps)
            self.assertLessEqual(
                abs(put_val - call_val),
                1e-11,
                f"CRR put-call symmetry diff={abs(put_val - call_val):.3e}",
            )

        # Boundary symmetry: S*_put(tau; K, r, q) * S*_call(tau; K, q, r) approx K^2
        K, r, q, sigma, T, nsteps = 100.0, 0.045, 0.050, 0.20, 1.0, 400
        put_b = v07.extract_exercise_boundary(
            -1, K, K, r, T, sigma, divrate=q, nsteps=nsteps, model="crr"
        )
        call_b = v07.extract_exercise_boundary(
            1, K, K, q, T, sigma, divrate=r, nsteps=nsteps, model="crr"
        )
        both_valid = np.where(
            np.isfinite(put_b["S_star_mid"]) & np.isfinite(call_b["S_star_mid"])
        )[0]
        self.assertGreater(len(both_valid), 100)
        products = put_b["S_star_mid"][both_valid] * call_b["S_star_mid"][both_valid]
        rel_errs = np.abs(products - K * K) / (K * K)
        self.assertLess(float(np.max(rel_errs)), 5e-3)

    def test_dividend_ratio_terminal_limits(self):
        K, sigma, T, nsteps = 100.0, 0.20, 1.0, 400
        dt = T / nsteps

        # Put with q > r: S*_put(T-) <= (r / q) * K = 90.0
        r_put, q_put = 0.045, 0.050
        s_crit_put = K * (1.0 - math.exp(-r_put * dt)) / (1.0 - math.exp(-q_put * dt))
        put_b = v07.extract_exercise_boundary(
            -1, 90.0, K, r_put, T, sigma, divrate=q_put, nsteps=nsteps, model="crr"
        )
        self.assertTrue(math.isfinite(float(put_b["S_star_low"][nsteps - 1])))
        self.assertLessEqual(float(put_b["S_star_low"][nsteps - 1]), s_crit_put + 1e-9)
        self.assertLessEqual(float(put_b["S_star_low"][nsteps - 5]), (r_put / q_put) * K)

        # Call with 0 < q < r: S*_call(T-) >= (r / q) * K = 346.15
        r_call, q_call = 0.045, 0.013
        s_crit_call = K * (1.0 - math.exp(-r_call * dt)) / (1.0 - math.exp(-q_call * dt))
        call_b = v07.extract_exercise_boundary(
            1, 350.0, K, r_call, T, sigma, divrate=q_call, nsteps=nsteps, model="crr"
        )
        self.assertTrue(math.isfinite(float(call_b["S_star_high"][nsteps - 1])))
        self.assertGreaterEqual(float(call_b["S_star_high"][nsteps - 1]), s_crit_call - 1e-9)
        self.assertGreaterEqual(float(call_b["S_star_high"][nsteps - 5]), (r_call / q_call) * K)


class TestEdgeCasesGuardsAndTelemetry(unittest.TestCase):
    """Test numerical guards, domain validation, extreme inputs, and telemetry."""

    def test_tiny_positive_rates_fallback(self):
        cases = [
            (-1, 100.0, 120.0, 1e-15, 1.0, 0.20, 0.0),
            (1, 100.0, 80.0, 0.0, 1.0, 0.20, 1e-15),
        ]
        for model in ALL_MODELS:
            for cp, S0, K, r, T, sig, q in cases:
                p_pruned = _call_scalar_model(
                    model, cp, S0, K, r, T, sig, q, nsteps=51, use_pruning=True
                )
                p_unpruned = _call_scalar_model(
                    model, cp, S0, K, r, T, sig, q, nsteps=51, use_pruning=False
                )
                self.assertEqual(
                    p_pruned, p_unpruned,
                    f"tiny-rate fallback mismatch for {model}, cp={cp}, r={r}, q={q}",
                )

    def test_zero_rate_and_merton_regimes(self):
        for model in ALL_MODELS:
            # r=0, q=0: Merton shortcut matches European to 0.00e+00 and unpruned <= 1e-12
            for cp in (-1, 1):
                p_pruned = _call_scalar_model(
                    model, cp, 100.0, 105.0, 0.0, 1.0, 0.25, 0.0,
                    nsteps=51, exercise="american", use_pruning=True,
                )
                p_euro = _call_scalar_model(
                    model, cp, 100.0, 105.0, 0.0, 1.0, 0.25, 0.0,
                    nsteps=51, exercise="european", use_pruning=True,
                )
                p_unpruned = _call_scalar_model(
                    model, cp, 100.0, 105.0, 0.0, 1.0, 0.25, 0.0,
                    nsteps=51, exercise="american", use_pruning=False,
                )
                self.assertEqual(p_pruned, p_euro)
                self.assertLessEqual(abs(p_pruned - p_unpruned), 1e-12)

            # q=0, r=0.05 American call == European call == unpruned to 0.00e+00
            c_pruned = _call_scalar_model(
                model, 1, 100.0, 95.0, 0.05, 1.0, 0.25, 0.0,
                nsteps=51, exercise="american", use_pruning=True,
            )
            c_euro = _call_scalar_model(
                model, 1, 100.0, 95.0, 0.05, 1.0, 0.25, 0.0,
                nsteps=51, exercise="european", use_pruning=True,
            )
            c_unpruned = _call_scalar_model(
                model, 1, 100.0, 95.0, 0.05, 1.0, 0.25, 0.0,
                nsteps=51, exercise="american", use_pruning=False,
            )
            self.assertEqual(c_pruned, c_euro)
            self.assertEqual(c_pruned, c_unpruned)

            # r=0, q=0.05 American put == European put == unpruned to 0.00e+00
            p_pruned = _call_scalar_model(
                model, -1, 100.0, 105.0, 0.0, 1.0, 0.25, 0.05,
                nsteps=51, exercise="american", use_pruning=True,
            )
            p_euro = _call_scalar_model(
                model, -1, 100.0, 105.0, 0.0, 1.0, 0.25, 0.05,
                nsteps=51, exercise="european", use_pruning=True,
            )
            p_unpruned = _call_scalar_model(
                model, -1, 100.0, 105.0, 0.0, 1.0, 0.25, 0.05,
                nsteps=51, exercise="american", use_pruning=False,
            )
            self.assertEqual(p_pruned, p_euro)
            self.assertEqual(p_pruned, p_unpruned)

    def test_negative_rates_fallback(self):
        cases = [
            (-1, 100.0, 105.0, -0.02, 1.0, 0.25, 0.03),
            (1, 100.0, 95.0, -0.02, 1.0, 0.25, 0.03),
            (-1, 100.0, 105.0, 0.03, 1.0, 0.25, -0.01),
            (1, 100.0, 95.0, 0.03, 1.0, 0.25, -0.01),
        ]
        for model in ALL_MODELS:
            for cp, S0, K, r, T, sig, q in cases:
                p_pruned = _call_scalar_model(
                    model, cp, S0, K, r, T, sig, q, nsteps=51, use_pruning=True
                )
                p_unpruned = _call_scalar_model(
                    model, cp, S0, K, r, T, sig, q, nsteps=51, use_pruning=False
                )
                self.assertTrue(math.isfinite(p_pruned))
                self.assertEqual(p_pruned, p_unpruned)

    def test_extreme_spy_rows(self):
        extreme_indices = np.array([0, 51, 60, 950, 4077, 4122, 5429, 7860], dtype=int)
        for label, arrays in (("base", BASE_CHAIN), ("high_div", HIGH_DIV_CHAIN)):
            sub = {k: np.ascontiguousarray(v[extreme_indices]) for k, v in arrays.items()}
            for model in ALL_MODELS:
                pruned = _call_batch_model(model, sub, nsteps=51, use_pruning=True)
                unpruned = _call_batch_model(model, sub, nsteps=51, use_pruning=False)
                self.assertTrue(
                    np.all(np.isfinite(pruned)),
                    f"non-finite extreme SPY row for {model} on {label}",
                )
                np.testing.assert_array_equal(pruned, unpruned)

    def test_large_s0_overflow_guard(self):
        # Case 1: Plan synthetic stress point (S0=1e5, sigma=3.0, T=5.0, N=2000/2001).
        # Case 2: Exceeds 650.0 exponent guard (sigma=5.0, T=10.0, N=2001 -> ~718.6).
        stress_cases = [
            (1e5, 1e5, 0.05, 5.0, 3.0, 0.02, 2000, 2001),
            (1e5, 1e5, 0.05, 10.0, 5.0, 0.02, 2001, 2001),
        ]
        for S0, K, r, T, sig, q, n_even, n_odd in stress_cases:
            for cp in (-1, 1):
                for model in ("crr", "crr_bbs", "tian", "tian_bbs", "lr", "lr_bbs"):
                    nsteps = n_odd if model.startswith("lr") else n_even
                    p_pruned = _call_scalar_model(
                        model, cp, S0, K, r, T, sig, q, nsteps=nsteps, use_pruning=True
                    )
                    p_unpruned = _call_scalar_model(
                        model, cp, S0, K, r, T, sig, q, nsteps=nsteps, use_pruning=False
                    )
                    self.assertTrue(
                        math.isfinite(p_pruned),
                        f"overflow/NaN for {model} cp={cp} sig={sig} T={T} N={nsteps}",
                    )
                    self.assertGreaterEqual(p_pruned, 0.0)
                    self.assertEqual(p_pruned, p_unpruned)

    def test_european_bbs_below_intrinsic_no_clamping(self):
        S0, K, r, q, sigma, T = 20.0, 100.0, 0.10, 0.0, 0.20, 2.0
        intrinsic = K - S0
        discounted_intr = K * math.exp(-r * T) - S0 * math.exp(-q * T)
        for model in ("crr_bbs", "tian_bbs", "lr_bbs"):
            eu_val = _call_scalar_model(
                model, -1, S0, K, r, T, sigma, q, nsteps=51, exercise="european"
            )
            am_val = _call_scalar_model(
                model, -1, S0, K, r, T, sigma, q, nsteps=51, exercise="american"
            )
            self.assertLess(eu_val, intrinsic - 10.0)
            self.assertAlmostEqual(eu_val, discounted_intr, delta=1e-2)
            self.assertAlmostEqual(am_val, intrinsic, places=10)

    def test_deep_itm_all_nodes_exercise_collapse(self):
        # Deep ITM put (S=10, K=100) and deep ITM high-div call (S=500, K=50, q=0.08).
        for model in ALL_MODELS:
            for use_pruning in (True, False):
                put_val = _call_scalar_model(
                    model, -1, 10.0, 100.0, 0.05, 1.0, 0.20, 0.0,
                    nsteps=51, use_pruning=use_pruning,
                )
                self.assertAlmostEqual(put_val, 90.0, places=10)

                call_val = _call_scalar_model(
                    model, 1, 500.0, 50.0, 0.02, 1.0, 0.20, 0.08,
                    nsteps=51, use_pruning=use_pruning,
                )
                self.assertAlmostEqual(call_val, 450.0, places=10)

    def test_zero_maturity_returns_immediate_payoff(self):
        for model in ALL_MODELS:
            for sig in (0.20, 0.0):
                self.assertEqual(
                    _call_scalar_model(model, 1, 110.0, 100.0, 0.05, 0.0, sig, 0.01, nsteps=51),
                    10.0,
                )
                self.assertEqual(
                    _call_scalar_model(model, 1, 90.0, 100.0, 0.05, 0.0, sig, 0.01, nsteps=51),
                    0.0,
                )
                self.assertEqual(
                    _call_scalar_model(model, -1, 90.0, 100.0, 0.05, 0.0, sig, 0.01, nsteps=51),
                    10.0,
                )
                self.assertEqual(
                    _call_scalar_model(model, -1, 110.0, 100.0, 0.05, 0.0, sig, 0.01, nsteps=51),
                    0.0,
                )

        cp = np.array([1, -1], dtype=np.int8)
        S = np.array([110.0, 90.0], dtype=np.float64)
        K = np.array([100.0, 100.0], dtype=np.float64)
        r = np.array([0.05, 0.05], dtype=np.float64)
        T = np.array([0.0, 0.0], dtype=np.float64)
        sig = np.array([0.0, 0.2], dtype=np.float64)
        q = np.array([0.01, 0.01], dtype=np.float64)
        for model in ALL_MODELS:
            out = v07.price_batch_pruned(cp, S, K, r, T, sig, q, nsteps=51, model=model)
            np.testing.assert_array_equal(out, np.array([10.0, 10.0], dtype=np.float64))

    def test_domain_and_nsteps_validation(self):
        # Invalid domain parameters
        bad_domain_cases = [
            dict(S0=0.0),
            dict(S0=-10.0),
            dict(K=0.0),
            dict(K=-5.0),
            dict(time=-0.1),
            dict(vola=0.0),
            dict(vola=-0.2),
            dict(S0=math.nan),
            dict(K=math.inf),
            dict(r=math.nan),
            dict(time=math.inf),
            dict(vola=math.nan),
            dict(divrate=math.nan),
            dict(exercise="bermudan"),
            dict(nsteps=0),
            dict(nsteps=-5),
        ]
        base = dict(
            callput=-1, S0=100.0, K=100.0, r=0.05, time=1.0,
            vola=0.20, divrate=0.01, nsteps=51, exercise="american",
        )
        for overrides in bad_domain_cases:
            kwargs = dict(base)
            kwargs.update(overrides)
            with self.assertRaises(ValueError, msg=f"expected ValueError for {overrides}"):
                v07.price_crr_pruned(**kwargs)
            with self.assertRaises(ValueError, msg=f"expected ValueError for {overrides}"):
                v07.price_tian_pruned(**kwargs)
            with self.assertRaises(ValueError, msg=f"expected ValueError for {overrides}"):
                v07.price_lr_pruned(**kwargs)

        # Model-specific nsteps minimums and oddness
        with self.assertRaises(ValueError):
            v07.price_crr_bbs_pruned(-1, 100.0, 100.0, 0.05, 1.0, 0.2, nsteps=1)
        with self.assertRaises(ValueError):
            v07.price_tian_pruned(-1, 100.0, 100.0, 0.05, 1.0, 0.2, nsteps=1, use_bbs=True)
        with self.assertRaises(ValueError):
            v07.price_lr_pruned(-1, 100.0, 100.0, 0.05, 1.0, 0.2, nsteps=50, force_odd=False)
        with self.assertRaises(ValueError):
            v07.price_lr_bbs_pruned(-1, 100.0, 100.0, 0.05, 1.0, 0.2, nsteps=50, force_odd=False)
        with self.assertRaises(ValueError):
            v07.price_lr_bbs_pruned(-1, 100.0, 100.0, 0.05, 1.0, 0.2, nsteps=1)
        with self.assertRaises(ValueError):
            v07.price_lr_richardson_pruned(
                -1, 100.0, 100.0, 0.05, 1.0, 0.2, nsteps=50, force_odd=False
            )
        with self.assertRaises(ValueError):
            v07.price_lr_richardson_pruned(-1, 100.0, 100.0, 0.05, 1.0, 0.2, nsteps=1)

        # CRR risk-neutral probability p outside (0, 1)
        with self.assertRaises(ValueError):
            v07.price_crr_pruned(-1, 100.0, 100.0, 0.50, 1.0, 0.01, divrate=0.0, nsteps=2)
        with self.assertRaises(ValueError):
            v07.price_crr_bbs_pruned(-1, 100.0, 100.0, 0.50, 1.0, 0.01, divrate=0.0, nsteps=2)

        # Invalid model name in dispatcher and diagnostics
        sub = {k: v[:2] for k, v in BASE_CHAIN.items()}
        with self.assertRaises(ValueError):
            v07.price_batch_pruned(
                sub["callput"], sub["S"], sub["K"], sub["r"],
                sub["T"], sub["sigma"], sub["q"], nsteps=51, model="invalid_tree",
            )
        with self.assertRaises(ValueError):
            v07.extract_exercise_boundary(
                -1, 100.0, 100.0, 0.05, 1.0, 0.2, nsteps=51, model="invalid_tree"
            )
        with self.assertRaises(ValueError):
            v07.batch_pruning_stats(
                sub["callput"], sub["S"], sub["K"], sub["r"],
                sub["T"], sub["sigma"], sub["q"], nsteps=51, model="invalid_tree",
            )

        # Mismatched batch array lengths
        with self.assertRaises(ValueError):
            v07.price_batch_crr_pruned(
                sub["callput"], sub["S"][:1], sub["K"], sub["r"],
                sub["T"], sub["sigma"], sub["q"], nsteps=51,
            )

        # Batch APIs must reject NaN, Inf, and out-of-domain elements (Audit Fix A.3)
        bad_batch_overrides = [
            ("S", np.nan),
            ("S", 0.0),
            ("K", np.inf),
            ("K", -1.0),
            ("r", np.nan),
            ("T", -0.1),
            ("T", np.inf),
            ("sigma", 0.0),
            ("sigma", np.nan),
            ("q", np.nan),
        ]
        for field, bad_val in bad_batch_overrides:
            bad = {k: v.copy() for k, v in sub.items()}
            bad[field][1] = bad_val
            for model in ALL_MODELS:
                with self.assertRaises(
                    ValueError,
                    msg=f"batch {model} did not reject {field}={bad_val}",
                ):
                    _call_batch_model(model, bad, nsteps=51, use_pruning=True)

    def test_bbs_permanent_cone_exit_regression(self):
        """Audit Fix A.1: Permanent Cone Exit must be gated strictly on not use_bbs.

        Verifies Tian+BBS, CRR+BBS, and LR+BBS puts (kstar_{N-1} == -1) and calls
        (kstar_{N-1} == N) match use_pruning=False to exact 0.00e+00, including
        Tian+BBS contracts with 0 < d < 1 < u where early exercise re-enters at
        step <= N - 2 and a buggy Permanent Cone Exit would drop the early-exercise
        premium.
        """
        # (model_key, base_model, cp, S0, K, r, T, sigma, q, nsteps, expect_reentry)
        cases = [
            ("tian_bbs", "tian", -1, 699.97, 700.0, 0.045, 2.515068, 0.01488, 0.013, 12, True),
            ("tian_bbs", "tian", -1, 100.0, 100.0, 0.045, 2.515068, 0.01488, 0.013, 12, True),
            ("tian_bbs", "tian", 1, 699.3169, 700.0, 0.013, 2.515068, 0.01488, 0.045, 12, True),
            ("crr_bbs", "crr", -1, 107.75, 100.0, 0.045, 2.515068, 0.01488, 0.013, 12, False),
            ("crr_bbs", "crr", -1, 160.0, 100.0, 0.05, 0.25, 0.15, 0.0, 25, False),
            ("crr_bbs", "crr", 1, 60.0, 100.0, 0.045, 0.25, 0.15, 0.050, 25, False),
            ("lr_bbs", "lr", -1, 100.0, 100.0, 0.01, 0.25, 0.15, 0.10, 25, False),
            ("lr_bbs", "lr", 1, 100.0, 100.0, 0.045, 0.25, 0.15, 0.013, 25, False),
        ]
        for (
            model, base_model, cp, S0, K, r, T, sig, q, nsteps, expect_reentry
        ) in cases:
            p_pruned = _call_scalar_model(
                model, cp, S0, K, r, T, sig, q, nsteps=nsteps,
                exercise="american", use_pruning=True,
            )
            p_unpruned = _call_scalar_model(
                model, cp, S0, K, r, T, sig, q, nsteps=nsteps,
                exercise="american", use_pruning=False,
            )
            self.assertTrue(math.isfinite(p_pruned))
            self.assertEqual(
                p_pruned,
                p_unpruned,
                f"A.1 BBS cone-exit mismatch for {model} cp={cp} S0={S0} K={K} N={nsteps}: "
                f"pruned={p_pruned}, unpruned={p_unpruned}, "
                f"diff={abs(p_pruned - p_unpruned):.3e}",
            )

            res = v07.extract_exercise_boundary(
                cp, S0, K, r, T, sig, divrate=q,
                nsteps=nsteps, model=base_model, use_bbs=True,
            )
            self.assertEqual(res["price"], p_unpruned)
            expected_nm1 = -1 if cp < 0 else nsteps
            self.assertEqual(
                int(res["k_star"][nsteps - 1]),
                expected_nm1,
                f"expected kstar_{{N-1}} == {expected_nm1} for {model} cp={cp} S0={S0}",
            )

            if expect_reentry:
                p_euro = _call_scalar_model(
                    model, cp, S0, K, r, T, sig, q, nsteps=nsteps,
                    exercise="european", use_pruning=True,
                )
                self.assertGreater(
                    p_pruned - p_euro,
                    1e-4,
                    f"expected material early-exercise re-entry for {model} cp={cp} S0={S0}",
                )
                if cp < 0:
                    self.assertTrue(bool(np.any(res["k_star"][:-1] >= 0)))
                else:
                    steps_arr = np.arange(nsteps - 1, dtype=np.int32)
                    self.assertTrue(bool(np.any(res["k_star"][:-1] <= steps_arr)))

            # Verify batch_pruning_stats never triggers Permanent Cone Exit on BBS
            one = {
                "callput": np.array([cp], dtype=np.int8),
                "S": np.array([S0], dtype=np.float64),
                "K": np.array([K], dtype=np.float64),
                "r": np.array([r], dtype=np.float64),
                "T": np.array([T], dtype=np.float64),
                "sigma": np.array([sig], dtype=np.float64),
                "q": np.array([q], dtype=np.float64),
            }
            stats = v07.batch_pruning_stats(
                one["callput"], one["S"], one["K"], one["r"],
                one["T"], one["sigma"], one["q"],
                nsteps=nsteps, model=base_model, use_bbs=True,
            )
            self.assertEqual(stats["euro_tail_nodes"], 0)
            self.assertEqual(
                stats["cont_evals"] + stats["deep_ex_skipped"],
                stats["total_nodes"],
            )

    def test_lr_richardson_canonical_n_half_formula(self):
        """Audit Fix B.3: LR + Richardson must use N_half = ((N - 2) // 2) | 1."""
        test_contracts = [
            (-1, 100.0, 100.0, 0.05, 1.0, 0.25, 0.0),
            (1, 100.0, 95.0, 0.045, 0.75, 0.22, 0.05),
            (-1, 689.17, 700.0, 0.045, 0.50, 0.18, 0.013),
        ]
        for nsteps in (3, 5, 9, 13, 25, 51, 101, 201):
            n_half = ((nsteps - 2) // 2) | 1
            for exercise in ("american", "european"):
                for cp, S0, K, r, T, sig, q in test_contracts:
                    v_n = v07.price_lr_pruned(
                        cp, S0, K, r, T, sig, divrate=q,
                        nsteps=nsteps, exercise=exercise, use_pruning=True,
                    )
                    v_half = v07.price_lr_pruned(
                        cp, S0, K, r, T, sig, divrate=q,
                        nsteps=n_half, exercise=exercise, use_pruning=True,
                    )
                    if exercise == "american":
                        raw = (nsteps * v_n - n_half * v_half) / (nsteps - n_half)
                        lb = max(0.0, (S0 - K) if cp > 0 else (K - S0))
                    else:
                        n2 = float(nsteps * nsteps)
                        nh2 = float(n_half * n_half)
                        raw = (n2 * v_n - nh2 * v_half) / (n2 - nh2)
                        s_disc = S0 * math.exp(-q * T)
                        k_disc = K * math.exp(-r * T)
                        lb = max(0.0, (s_disc - k_disc) if cp > 0 else (k_disc - s_disc))
                    expected = lb if raw < lb else raw
                    got = v07.price_lr_richardson_pruned(
                        cp, S0, K, r, T, sig, divrate=q,
                        nsteps=nsteps, exercise=exercise, use_pruning=True,
                    )
                    self.assertAlmostEqual(
                        got,
                        expected,
                        delta=1e-12,
                        msg=(
                            f"LR+Richardson formula mismatch at N={nsteps} "
                            f"(N_half={n_half}), ex={exercise}, cp={cp}"
                        ),
                    )

        # Explicitly guard N=101 against the stale N_half = (101 // 2) | 1 = 51 bug.
        v101 = v07.price_lr_pruned(-1, 100.0, 100.0, 0.05, 1.0, 0.25, nsteps=101)
        v49 = v07.price_lr_pruned(-1, 100.0, 100.0, 0.05, 1.0, 0.25, nsteps=49)
        v51 = v07.price_lr_pruned(-1, 100.0, 100.0, 0.05, 1.0, 0.25, nsteps=51)
        expected_49 = (101.0 * v101 - 49.0 * v49) / (101.0 - 49.0)
        broken_51 = (101.0 * v101 - 51.0 * v51) / (101.0 - 51.0)
        got_101 = v07.price_lr_richardson_pruned(-1, 100.0, 100.0, 0.05, 1.0, 0.25, nsteps=101)
        self.assertLessEqual(abs(got_101 - expected_49), 1e-12)
        self.assertGreater(abs(got_101 - broken_51), 1e-6)

    def test_lr_peizer_pratt_small_z_and_tail_stability(self):
        """Audit Fix A.5: LR Peizer-Pratt uses -expm1(-alpha) and 3-tier log tails."""
        K, r, q, sig, T = 100.0, 0.05, 0.01, 0.20, 1.0
        s_d2_zero = K * math.exp(-(r - q - 0.5 * sig * sig) * T)
        s_d1_zero = K * math.exp(-(r - q + 0.5 * sig * sig) * T)
        near_zero_spots = [
            s_d2_zero,
            s_d2_zero * (1.0 + 1e-8),
            s_d2_zero * (1.0 - 1e-8),
            s_d1_zero,
            s_d1_zero * (1.0 + 1e-8),
            s_d1_zero * (1.0 - 1e-8),
        ]
        for model in ("lr", "lr_richardson", "lr_bbs"):
            for nsteps in (51, 101):
                for exercise in ("american", "european"):
                    for cp in (-1, 1):
                        prices = []
                        for S0 in near_zero_spots:
                            p_pruned = _call_scalar_model(
                                model, cp, S0, K, r, T, sig, q,
                                nsteps=nsteps, exercise=exercise, use_pruning=True,
                            )
                            p_unpruned = _call_scalar_model(
                                model, cp, S0, K, r, T, sig, q,
                                nsteps=nsteps, exercise=exercise, use_pruning=False,
                            )
                            self.assertTrue(math.isfinite(p_pruned))
                            self.assertGreater(p_pruned, 0.0)
                            self.assertEqual(p_pruned, p_unpruned)
                            prices.append(p_pruned)
                        # Smooth continuity across tiny d2 / d1 perturbations (no cancellation jump)
                        self.assertLess(abs(prices[1] - prices[0]), 1e-4)
                        self.assertLess(abs(prices[2] - prices[0]), 1e-4)
                        self.assertLess(abs(prices[4] - prices[3]), 1e-4)
                        self.assertLess(abs(prices[5] - prices[3]), 1e-4)

        # Extreme Tier-3 saturation (|z| > 50, alpha > 700)
        for cp, S0, K_ex in ((-1, 10.0, 100.0), (1, 500.0, 100.0), (-1, 500.0, 100.0), (1, 10.0, 100.0)):
            for model in ("lr", "lr_richardson", "lr_bbs"):
                p_pruned = _call_scalar_model(
                    model, cp, S0, K_ex, 0.045, 0.05, 0.02, 0.013,
                    nsteps=101, exercise="american", use_pruning=True,
                )
                p_unpruned = _call_scalar_model(
                    model, cp, S0, K_ex, 0.045, 0.05, 0.02, 0.013,
                    nsteps=101, exercise="american", use_pruning=False,
                )
                self.assertTrue(math.isfinite(p_pruned))
                self.assertGreaterEqual(p_pruned, 0.0)
                self.assertEqual(p_pruned, p_unpruned)

    def test_chunked_spot_table_cross_boundary_accuracy(self):
        """Audit Fix C: Verify 64-node chunked spot tables across 64k +/- 1 boundaries."""
        cases = [
            (-1, 100.0, 105.0, 0.045, 0.75, 0.22, 0.013),
            (1, 100.0, 95.0, 0.045, 0.75, 0.22, 0.050),
        ]
        for nsteps in (63, 64, 65, 127, 128, 129, 257):
            for model in ALL_MODELS:
                if model.startswith("lr") and (nsteps % 2 == 0):
                    continue
                for cp, S0, K, r, T, sig, q in cases:
                    p_pruned = _call_scalar_model(
                        model, cp, S0, K, r, T, sig, q,
                        nsteps=nsteps, exercise="american", use_pruning=True,
                    )
                    p_unpruned = _call_scalar_model(
                        model, cp, S0, K, r, T, sig, q,
                        nsteps=nsteps, exercise="american", use_pruning=False,
                    )
                    self.assertTrue(math.isfinite(p_pruned))
                    self.assertEqual(
                        p_pruned, p_unpruned,
                        f"chunk-boundary parity mismatch for {model} N={nsteps} cp={cp}",
                    )
                    if model == "crr":
                        p_v01 = crr_pure_python(
                            cp, S0, K, r, T, sig, divrate=q,
                            nsteps=nsteps, exercise="american",
                        )
                        self.assertTrue(
                            np.isclose(p_pruned, p_v01, atol=1e-11, rtol=5e-13),
                            f"CRR chunk drift vs v01 at N={nsteps}: diff={abs(p_pruned - p_v01):.3e}",
                        )

        # Verify boundary extraction across multiple 64-node chunks
        for nsteps in (129, 257):
            for model in ("crr", "tian", "lr"):
                res = v07.extract_exercise_boundary(
                    -1, 100.0, 105.0, 0.045, 0.75, 0.22,
                    divrate=0.013, nsteps=nsteps, model=model, use_bbs=False,
                )
                p_scalar = _call_scalar_model(
                    model, -1, 100.0, 105.0, 0.045, 0.75, 0.22, 0.013, nsteps=nsteps
                )
                self.assertEqual(res["price"], p_scalar)
                self.assertGreater(int(np.sum(np.isfinite(res["S_star_mid"]))), nsteps // 2)

    def test_batch_pruning_stats_invariants_and_values(self):
        expected_keys = {
            "total_nodes",
            "cont_evals",
            "intr_evals",
            "deep_ex_skipped",
            "euro_tail_nodes",
            "cont_skip_pct",
            "intr_skip_pct",
            "unpruned_fallback_count",
        }
        nsteps = 51
        for label, arrays in (("base", BASE_CHAIN), ("high_div", HIGH_DIV_CHAIN)):
            m_count = len(arrays["S"])
            for model in ("crr", "tian", "lr"):
                for use_bbs in (False, True):
                    stats = v07.batch_pruning_stats(
                        arrays["callput"], arrays["S"], arrays["K"], arrays["r"],
                        arrays["T"], arrays["sigma"], arrays["q"],
                        nsteps=nsteps, model=model, use_bbs=use_bbs,
                    )
                    self.assertEqual(set(stats.keys()), expected_keys)

                    expected_total = (
                        m_count * (nsteps - 1) * nsteps // 2
                        if use_bbs
                        else m_count * nsteps * (nsteps + 1) // 2
                    )
                    self.assertEqual(stats["total_nodes"], expected_total)
                    self.assertEqual(
                        stats["cont_evals"] + stats["deep_ex_skipped"],
                        stats["total_nodes"],
                        f"node count identity failed for {label} {model} bbs={use_bbs}",
                    )
                    self.assertGreaterEqual(stats["intr_evals"], 0)
                    self.assertLessEqual(stats["intr_evals"], stats["cont_evals"])
                    self.assertLessEqual(stats["cont_evals"], stats["total_nodes"])
                    self.assertGreaterEqual(stats["euro_tail_nodes"], 0)
                    self.assertLessEqual(stats["euro_tail_nodes"], stats["cont_evals"])

                    # Audit Fix A.1: on SPY (r >= 0.045, q >= 0.013), Permanent Cone Exit
                    # is disabled for BBS so euro_tail_nodes must be 0; plain trees use it.
                    if use_bbs:
                        self.assertEqual(
                            stats["euro_tail_nodes"],
                            0,
                            f"BBS must not trigger Permanent Cone Exit on {label} {model}",
                        )
                    else:
                        self.assertGreater(stats["euro_tail_nodes"], 0)

                    exp_cont_pct = 100.0 * stats["deep_ex_skipped"] / stats["total_nodes"]
                    exp_intr_pct = (
                        100.0 * (stats["total_nodes"] - stats["intr_evals"]) / stats["total_nodes"]
                    )
                    self.assertAlmostEqual(stats["cont_skip_pct"], exp_cont_pct, places=9)
                    self.assertAlmostEqual(stats["intr_skip_pct"], exp_intr_pct, places=9)

                    self.assertGreater(stats["cont_skip_pct"], 10.0)
                    self.assertGreater(stats["intr_skip_pct"], 85.0)
                    if model in ("crr", "tian"):
                        self.assertEqual(stats["unpruned_fallback_count"], 0)
                    else:
                        self.assertGreater(stats["unpruned_fallback_count"], 0)


class TestAuditFixSourceInvariants(unittest.TestCase):
    """Static hygiene checks enforcing Step 7 Audit Fixes (A.3, A.5, B.4, style)."""

    def test_no_c99_fmax_in_pyx(self):
        pyx_path = ROOT / "v07_boundary_pruning.pyx"
        if not pyx_path.exists():
            self.skipTest("v07_boundary_pruning.pyx not present")
        code_lines = [
            line.split("#", 1)[0]
            for line in pyx_path.read_text(encoding="utf-8").splitlines()
        ]
        stripped = "\n".join(code_lines)
        self.assertIsNone(
            re.search(r"\bfmax\s*\(", stripped),
            "C99 fmax() is forbidden (Audit Fix A.3); use NaN-propagating ternaries",
        )

    def test_peizer_pratt_cimported_from_v06(self):
        pyx_path = ROOT / "v07_boundary_pruning.pyx"
        if not pyx_path.exists():
            self.skipTest("v07_boundary_pruning.pyx not present")
        src = pyx_path.read_text(encoding="utf-8")
        self.assertRegex(
            src,
            r"(?:from\s+v06_leisen_reimer_bbs\s+cimport\b|\bcimport\s+v06_leisen_reimer_bbs\b)",
            "v07 must cimport Peizer-Pratt / LR helpers from v06_leisen_reimer_bbs.pxd (Audit Fix A.5)",
        )
        code_lines = [line.split("#", 1)[0] for line in src.splitlines()]
        stripped = "\n".join(code_lines)
        self.assertIsNone(
            re.search(r"1\.0?\s*-\s*e_alpha", stripped),
            "Do not duplicate Peizer-Pratt with 1 - e_alpha (Audit Fix A.5)",
        )

    def test_unified_build_script_only(self):
        build_script = ROOT / "scripts" / "build" / "build_cython.py"
        self.assertTrue(build_script.exists(), "Unified scripts/build_cython.py must exist")
        self.assertIn('"step07"', build_script.read_text(encoding="utf-8"))
        fragmented = ROOT / "scripts" / "compile_v07_boundary_pruning.py"
        self.assertFalse(
            fragmented.exists(),
            "Fragmented scripts/compile_v07_boundary_pruning.py must not exist (Audit Fix B.4)",
        )

    def test_zero_em_dashes_in_step07_files(self):
        candidates = [
            ROOT / "v07_boundary_pruning.pyx",
            ROOT / "scripts" / "benchmarks" / "benchmark_v07_boundary_pruning.py",
            Path(__file__).resolve(),
        ]
        for path in candidates:
            if path.exists():
                text = path.read_text(encoding="utf-8")
                self.assertNotIn(
                    "\u2014",
                    text,
                    f"Em dash found in {path.name}; style rule forbids em dashes",
                )


if __name__ == "__main__":
    unittest.main()
