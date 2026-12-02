"""Unit tests for v03_crr_compiled.pyx (Step 4: Compiled Naive CRR)."""

import importlib.util
import math
from pathlib import Path
import re
import sys
import unittest

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
PROC_DIR = ROOT.parent / "data" / "processed"
BASE_CHAIN_PATH = PROC_DIR / "benchmark_chain.parquet"
HIGH_DIV_CHAIN_PATH = PROC_DIR / "benchmark_chain_high_div.parquet"
STRAT_BASE_PATH = PROC_DIR / "stratified_100_chain.parquet"
STRAT_HIGH_DIV_PATH = PROC_DIR / "stratified_100_high_div.parquet"

sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'engines'))

import v03_crr_compiled
from v01_crr_pure_python import crr_pure_python, price_batch_pure_python
from v03_crr_compiled import crr_compiled, price_batch_compiled


def _df_to_arrays(df: pd.DataFrame):
    """Extract contiguous NumPy input arrays from a benchmark DataFrame."""
    callput = np.where(df["option_type"].to_numpy() == "call", 1, -1).astype(np.int8)
    S = np.ascontiguousarray(df["S"].to_numpy(dtype=np.float64))
    K = np.ascontiguousarray(df["K"].to_numpy(dtype=np.float64))
    r = np.ascontiguousarray(df["r"].to_numpy(dtype=np.float64))
    T = np.ascontiguousarray(df["T"].to_numpy(dtype=np.float64))
    sigma = np.ascontiguousarray(df["sigma"].to_numpy(dtype=np.float64))
    q = np.ascontiguousarray(df["q"].to_numpy(dtype=np.float64))
    return callput, S, K, r, T, sigma, q


def _strip_comments_and_strings(source: str) -> str:
    """Remove Python/Cython comments and string literals from source text."""
    pattern = re.compile(
        r'"""[\s\S]*?"""'
        r"|'''[\s\S]*?'''"
        r'|"(?:\\.|[^"\\\n])*"'
        r"|'(?:\\.|[^'\\\n])*'"
        r"|#[^\n]*",
    )
    return pattern.sub(" ", source)


class TestV03CrrCompiled(unittest.TestCase):
    """Comprehensive parity, identity, API, and edge-case tests for v03."""

    def test_module_is_compiled(self):
        """Verify v03_crr_compiled loads as a compiled shared library (.so)."""
        module_path = getattr(v03_crr_compiled, "__file__", "")
        self.assertTrue(
            module_path.endswith(".so"),
            f"Expected compiled .so extension, got {module_path!r}",
        )

    def test_unified_build_script_step04_config(self):
        """Audit Fix B.4: scripts/build_cython.py owns step04 flags and target config."""
        build_script = ROOT / "scripts" / "build" / "build_cython.py"
        self.assertTrue(build_script.is_file(), "Missing unified scripts/build_cython.py")

        spec = importlib.util.spec_from_file_location("build_cython", build_script)
        self.assertIsNotNone(spec)
        self.assertIsNotNone(spec.loader)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)

        # Verify unified compiler flags (strict IEEE-754, no -ffast-math)
        for required_flag in ("-O3", "-march=native", "-fno-math-errno", "-ffp-contract=off"):
            self.assertIn(required_flag, mod.BASE_COMPILE_ARGS)
        self.assertNotIn("-ffast-math", mod.BASE_COMPILE_ARGS)

        # Verify step04 target registration and single-core extension config
        self.assertIn("step04", mod.TARGETS)
        self.assertEqual(
            mod.TARGETS["step04"],
            [("v03_crr_compiled", "engines/v03_crr_compiled.pyx", False, False)],
        )
        tag_target, entries_target = mod.resolve_extensions("step04", None)
        self.assertEqual(tag_target, "step04")
        self.assertEqual(entries_target, [("v03_crr_compiled", "engines/v03_crr_compiled.pyx", False, False)])

        tag_only, entries_only = mod.resolve_extensions(None, ["v03_crr_compiled"])
        self.assertEqual(tag_only, "v03_crr_compiled")
        self.assertEqual(entries_only, [("v03_crr_compiled", "engines/v03_crr_compiled.pyx", False, False)])

        ext = mod.make_extension("v03_crr_compiled", "engines/v03_crr_compiled.pyx", False)
        self.assertIn("m", ext.libraries)
        self.assertNotIn("-fopenmp", ext.extra_compile_args)
        self.assertNotIn("-fopenmp", ext.extra_link_args)

        # Ensure no fragmented Step 4 compile scripts or stray root HTML annotations exist
        scripts_dir = ROOT / "scripts"
        for forbidden_glob in ("compile_v03*.py", "build_v03*.py", "compile_step04*.py"):
            self.assertEqual(list(scripts_dir.glob(forbidden_glob)), [])
        self.assertFalse(
            (ROOT / "v03_crr_compiled.html").exists(),
            "Annotation HTML must live inside build/, not repo root",
        )

    def test_no_c99_fmax_and_source_hygiene(self):
        """Audit Fix A.3: v03_crr_compiled.pyx must never use C99 fmax or em dashes."""
        pyx_path = ROOT / "engines" / "v03_crr_compiled.pyx"
        self.assertTrue(pyx_path.is_file(), "Missing v03_crr_compiled.pyx")
        source = pyx_path.read_text(encoding="utf-8")

        self.assertNotIn("\u2014", source, "Em dashes are forbidden in source files")
        code_only = _strip_comments_and_strings(source)
        self.assertIsNone(
            re.search(r"\bfmax\b", code_only),
            "C99 fmax is forbidden in v03_crr_compiled.pyx (use NaN-propagating ternaries)",
        )

    def test_scalar_parity_with_v01(self):
        """Scalar crr_compiled matches v01 across minimal N=1,2, grids, and borrow_cost."""
        # Minimal step counts N in {1, 2} directly exercise S_even / S_odd bounds.
        minimal_contracts = [
            # Synthetic ATM call and put where 0 < p < 1 holds at N=1
            (1, 100.0, 100.0, 0.05, 1.0, 0.20, 0.013, 0.0),
            (-1, 100.0, 100.0, 0.05, 1.0, 0.20, 0.013, 0.0),
            # High-div SPY-like contracts where 0 < p < 1 holds at N=1
            (1, 689.17, 690.0, 0.045, 0.25, 0.18, 0.050, 0.0),
            (-1, 689.17, 690.0, 0.045, 0.25, 0.18, 0.050, 0.0),
        ]
        # Also include a real row from benchmark_chain_high_div.parquet
        df_hd = pd.read_parquet(HIGH_DIV_CHAIN_PATH)
        row_hd = df_hd.iloc[0]
        cp_hd = 1 if row_hd["option_type"] == "call" else -1
        minimal_contracts.append(
            (
                cp_hd,
                float(row_hd["S"]),
                float(row_hd["K"]),
                float(row_hd["r"]),
                float(row_hd["T"]),
                float(row_hd["sigma"]),
                float(row_hd["q"]),
                0.0,
            )
        )

        for nsteps in (1, 2):
            for exercise in ("american", "european"):
                for cp, S0, K, r, T, vola, divrate, borrow in minimal_contracts:
                    with self.subTest(
                        nsteps=nsteps, exercise=exercise, cp=cp, S0=S0, K=K
                    ):
                        p_v03 = crr_compiled(
                            cp,
                            S0,
                            K,
                            r,
                            T,
                            vola,
                            divrate=divrate,
                            borrow_cost=borrow,
                            nsteps=nsteps,
                            exercise=exercise,
                        )
                        p_v01 = crr_pure_python(
                            cp,
                            S0,
                            K,
                            r,
                            T,
                            vola,
                            divrate=divrate,
                            borrow_cost=borrow,
                            nsteps=nsteps,
                            exercise=exercise,
                        )
                        self.assertIsInstance(p_v03, float)
                        self.assertLessEqual(abs(p_v03 - p_v01), 1e-11)

        # Broader sweep across call/put, american/european, q, and even/odd nsteps
        for nsteps in (12, 50, 51, 100, 101, 200, 500):
            for q in (0.0, 0.013, 0.050):
                for cp in (1, -1):
                    for exercise in ("american", "european"):
                        K = 95.0 if cp > 0 else 105.0
                        with self.subTest(
                            nsteps=nsteps, q=q, cp=cp, exercise=exercise
                        ):
                            p_v03 = crr_compiled(
                                cp,
                                100.0,
                                K,
                                0.045,
                                0.75,
                                0.24,
                                divrate=q,
                                nsteps=nsteps,
                                exercise=exercise,
                            )
                            p_v01 = crr_pure_python(
                                cp,
                                100.0,
                                K,
                                0.045,
                                0.75,
                                0.24,
                                divrate=q,
                                nsteps=nsteps,
                                exercise=exercise,
                            )
                            self.assertLessEqual(abs(p_v03 - p_v01), 1e-11)

        # Non-zero borrow_cost adds to divrate exactly like v01
        for cp in (1, -1):
            for exercise in ("american", "european"):
                p_v03 = crr_compiled(
                    cp,
                    100.0,
                    102.0,
                    0.05,
                    0.6,
                    0.22,
                    divrate=0.015,
                    borrow_cost=0.025,
                    nsteps=100,
                    exercise=exercise,
                )
                p_v01 = crr_pure_python(
                    cp,
                    100.0,
                    102.0,
                    0.05,
                    0.6,
                    0.22,
                    divrate=0.015,
                    borrow_cost=0.025,
                    nsteps=100,
                    exercise=exercise,
                )
                p_combined = crr_compiled(
                    cp,
                    100.0,
                    102.0,
                    0.05,
                    0.6,
                    0.22,
                    divrate=0.040,
                    borrow_cost=0.0,
                    nsteps=100,
                    exercise=exercise,
                )
                self.assertLessEqual(abs(p_v03 - p_v01), 1e-11)
                self.assertLessEqual(abs(p_v03 - p_combined), 1e-13)

    def test_scalar_large_nsteps_heap_path(self):
        """Test stack/heap threshold (N=1024, 1025) and large heap path (N=1500)."""
        df = pd.read_parquet(BASE_CHAIN_PATH)
        row0 = df.iloc[0]
        row6434 = df.iloc[6434]

        contracts = [
            # Synthetic ATM call and put
            ("atm_call", 1, 100.0, 100.0, 0.045, 1.0, 0.20, 0.013),
            ("atm_put", -1, 100.0, 100.0, 0.045, 1.0, 0.20, 0.013),
            # Deep ITM SPY row 6434 and extreme-vol deep ITM SPY row 0
            (
                "spy_row_6434",
                1 if row6434["option_type"] == "call" else -1,
                float(row6434["S"]),
                float(row6434["K"]),
                float(row6434["r"]),
                float(row6434["T"]),
                float(row6434["sigma"]),
                float(row6434["q"]),
            ),
            (
                "spy_row_0",
                1 if row0["option_type"] == "call" else -1,
                float(row0["S"]),
                float(row0["K"]),
                float(row0["r"]),
                float(row0["T"]),
                float(row0["sigma"]),
                float(row0["q"]),
            ),
        ]

        # Check exact boundary around N=1024 stack limit on synthetic ATM call
        for nsteps in (1024, 1025):
            p_v03 = crr_compiled(1, 100.0, 100.0, 0.045, 1.0, 0.20, divrate=0.013, nsteps=nsteps)
            p_v01 = crr_pure_python(1, 100.0, 100.0, 0.045, 1.0, 0.20, divrate=0.013, nsteps=nsteps)
            self.assertTrue(
                math.isclose(p_v03, p_v01, abs_tol=1e-11, rel_tol=5e-13),
                f"N={nsteps}: v03={p_v03}, v01={p_v01}, diff={abs(p_v03 - p_v01):.3e}",
            )
            self.assertLess(abs(p_v03 - p_v01), 1e-10)

        # Test N=1500 heap allocation path across ATM and deep ITM SPY contracts
        for label, cp, S0, K, r, T, vola, q in contracts:
            for exercise in ("american", "european"):
                with self.subTest(contract=label, exercise=exercise, nsteps=1500):
                    p_v03 = crr_compiled(
                        cp, S0, K, r, T, vola, divrate=q, nsteps=1500, exercise=exercise
                    )
                    p_v01 = crr_pure_python(
                        cp, S0, K, r, T, vola, divrate=q, nsteps=1500, exercise=exercise
                    )
                    diff = abs(p_v03 - p_v01)
                    self.assertTrue(
                        math.isclose(p_v03, p_v01, abs_tol=1e-11, rel_tol=5e-13),
                        f"{label} ({exercise}) N=1500: diff={diff:.3e}, v03={p_v03}, v01={p_v01}",
                    )
                    self.assertLess(diff, 1e-10)

    def test_european_put_call_parity(self):
        """European call - put == S0*exp(-q*T) - K*exp(-r*T) within 1e-10."""
        cases = [
            (100.0, 105.0, 0.045, 0.02, 0.75, 0.22, 150),
            (689.17, 690.0, 0.045, 0.013, 0.50, 0.18, 100),
            (689.17, 650.0, 0.045, 0.050, 1.25, 0.30, 101),
            (50.0, 60.0, 0.01, 0.0, 2.0, 0.35, 200),
        ]
        for S0, K, r, q, T, vola, nsteps in cases:
            with self.subTest(S0=S0, K=K, q=q, nsteps=nsteps):
                c_val = crr_compiled(
                    1, S0, K, r, T, vola, divrate=q, nsteps=nsteps, exercise="european"
                )
                p_val = crr_compiled(
                    -1, S0, K, r, T, vola, divrate=q, nsteps=nsteps, exercise="european"
                )
                rhs = S0 * math.exp(-q * T) - K * math.exp(-r * T)
                self.assertLessEqual(abs((c_val - p_val) - rhs), 1e-10)

        # Also check batch European put-call parity
        S_arr = np.array([c[0] for c in cases], dtype=np.float64)
        K_arr = np.array([c[1] for c in cases], dtype=np.float64)
        r_arr = np.array([c[2] for c in cases], dtype=np.float64)
        q_arr = np.array([c[3] for c in cases], dtype=np.float64)
        T_arr = np.array([c[4] for c in cases], dtype=np.float64)
        sig_arr = np.array([c[5] for c in cases], dtype=np.float64)
        calls = price_batch_compiled(
            1, S_arr, K_arr, r_arr, T_arr, sig_arr, q_arr, nsteps=120, exercise="european"
        )
        puts = price_batch_compiled(
            -1, S_arr, K_arr, r_arr, T_arr, sig_arr, q_arr, nsteps=120, exercise="european"
        )
        rhs_arr = S_arr * np.exp(-q_arr * T_arr) - K_arr * np.exp(-r_arr * T_arr)
        self.assertLessEqual(float(np.max(np.abs((calls - puts) - rhs_arr))), 1e-10)

    def test_american_dominates_european(self):
        """American put > European put (r > 0) and American call > European call (q > r)."""
        am_put = crr_compiled(
            -1, 100.0, 105.0, 0.05, 1.0, 0.20, divrate=0.0, nsteps=100, exercise="american"
        )
        eu_put = crr_compiled(
            -1, 100.0, 105.0, 0.05, 1.0, 0.20, divrate=0.0, nsteps=100, exercise="european"
        )
        self.assertGreater(am_put, eu_put)

        am_call = crr_compiled(
            1, 100.0, 95.0, 0.045, 1.0, 0.20, divrate=0.06, nsteps=100, exercise="american"
        )
        eu_call = crr_compiled(
            1, 100.0, 95.0, 0.045, 1.0, 0.20, divrate=0.06, nsteps=100, exercise="european"
        )
        self.assertGreater(am_call, eu_call)

    def test_no_div_american_call_equals_european(self):
        """With q == 0 and r >= 0, American call equals European call within 1e-12."""
        for K in (80.0, 95.0, 100.0, 115.0):
            for T in (0.25, 1.0):
                am_call = crr_compiled(
                    1, 100.0, K, 0.05, T, 0.25, divrate=0.0, nsteps=100, exercise="american"
                )
                eu_call = crr_compiled(
                    1, 100.0, K, 0.05, T, 0.25, divrate=0.0, nsteps=100, exercise="european"
                )
                self.assertLessEqual(abs(am_call - eu_call), 1e-12)

    def test_batch_parity_stratified_100(self):
        """Batch pricer matches v01 within 1e-11 on both 100-option subsets for N in {50,100,200,500}."""
        datasets = [
            ("base_q0.013", pd.read_parquet(STRAT_BASE_PATH)),
            ("high_div_q0.050", pd.read_parquet(STRAT_HIGH_DIV_PATH)),
        ]
        for label, df in datasets:
            cp, S, K, r, T, sigma, q = _df_to_arrays(df)
            self.assertEqual(len(S), 100)
            for nsteps in (50, 100, 200, 500):
                with self.subTest(dataset=label, nsteps=nsteps, exercise="american"):
                    p_v03 = price_batch_compiled(
                        cp, S, K, r, T, sigma, q, nsteps=nsteps, exercise="american"
                    )
                    p_v01 = np.asarray(
                        price_batch_pure_python(
                            cp, S, K, r, T, sigma, q, nsteps=nsteps, exercise="american"
                        ),
                        dtype=np.float64,
                    )
                    self.assertIsInstance(p_v03, np.ndarray)
                    self.assertEqual(p_v03.dtype, np.float64)
                    self.assertEqual(p_v03.shape, (100,))
                    self.assertTrue(np.all(np.isfinite(p_v03)))
                    max_diff = float(np.max(np.abs(p_v03 - p_v01)))
                    self.assertLessEqual(
                        max_diff,
                        1e-11,
                        f"{label} N={nsteps} max_diff={max_diff:.3e}",
                    )

            # Also verify European batch parity at N=100
            with self.subTest(dataset=label, nsteps=100, exercise="european"):
                p_v03_eu = price_batch_compiled(
                    cp, S, K, r, T, sigma, q, nsteps=100, exercise="european"
                )
                p_v01_eu = np.asarray(
                    price_batch_pure_python(
                        cp, S, K, r, T, sigma, q, nsteps=100, exercise="european"
                    ),
                    dtype=np.float64,
                )
                self.assertTrue(np.all(np.isfinite(p_v03_eu)))
                self.assertLessEqual(float(np.max(np.abs(p_v03_eu - p_v01_eu))), 1e-11)

    def test_full_chain_parity_n100(self):
        """Full 8,169-contract chain parity vs v01 and early-exercise activation at N=100."""
        datasets = [
            ("base_q0.013", BASE_CHAIN_PATH, False),
            ("high_div_q0.050", HIGH_DIV_CHAIN_PATH, True),
        ]
        for label, path, is_high_div in datasets:
            df = pd.read_parquet(path)
            cp, S, K, r, T, sigma, q = _df_to_arrays(df)
            self.assertEqual(len(S), 8169)

            am_v03 = price_batch_compiled(
                cp, S, K, r, T, sigma, q, nsteps=100, exercise="american"
            )
            eu_v03 = price_batch_compiled(
                cp, S, K, r, T, sigma, q, nsteps=100, exercise="european"
            )
            am_v01 = np.asarray(
                price_batch_pure_python(
                    cp, S, K, r, T, sigma, q, nsteps=100, exercise="american"
                ),
                dtype=np.float64,
            )

            self.assertTrue(np.all(np.isfinite(am_v03)))
            self.assertTrue(np.all(np.isfinite(eu_v03)))

            max_diff = float(np.max(np.abs(am_v03 - am_v01)))
            self.assertLessEqual(
                max_diff, 1e-11, f"{label} full chain max_diff={max_diff:.3e}"
            )

            eep = am_v03 - eu_v03
            min_eep = float(np.min(eep))
            self.assertGreaterEqual(
                min_eep, -1e-12, f"{label} American < European: {min_eep:.3e}"
            )

            call_mask = cp == 1
            put_mask = cp == -1
            call_eep_pct = 100.0 * float(np.mean(eep[call_mask] > 1e-6))
            put_eep_pct = 100.0 * float(np.mean(eep[put_mask] > 1e-6))

            if is_high_div:
                # Baseline threshold eep > 1e-6: 3831/3832 = 99.9739% (displayed as 100.0%
                # via :.1f in benchmark_baselines.py; row 3844 has exact EEP 8.86e-7),
                # and puts ~71.8%.
                self.assertGreater(call_eep_pct, 99.95)
                self.assertEqual(f"{call_eep_pct:.1f}", "100.0")
                self.assertGreater(put_eep_pct, 70.0)
                self.assertLess(put_eep_pct, 74.0)
            else:
                self.assertGreater(put_eep_pct, 50.0)

    def test_batch_callput_broadcast_and_empty(self):
        """Test safe callput normalization, type checks, 0D/1D broadcasting, strided views, and empty batches."""
        # 1. Sign normalization without modulo-256 wraparound in scalar API
        call_ref = crr_compiled(1, 100.0, 95.0, 0.045, 0.5, 0.25, divrate=0.013, nsteps=50)
        put_ref = crr_compiled(-1, 100.0, 95.0, 0.045, 0.5, 0.25, divrate=0.013, nsteps=50)
        self.assertNotAlmostEqual(call_ref, put_ref, places=2)

        self.assertEqual(
            crr_compiled(200, 100.0, 95.0, 0.045, 0.5, 0.25, divrate=0.013, nsteps=50),
            call_ref,
        )
        self.assertEqual(
            crr_compiled(0, 100.0, 95.0, 0.045, 0.5, 0.25, divrate=0.013, nsteps=50),
            call_ref,
        )
        self.assertEqual(
            crr_compiled(-200, 100.0, 95.0, 0.045, 0.5, 0.25, divrate=0.013, nsteps=50),
            put_ref,
        )
        self.assertEqual(
            crr_compiled(np.int64(200), 100.0, 95.0, 0.045, 0.5, 0.25, divrate=0.013, nsteps=50),
            call_ref,
        )
        self.assertEqual(
            crr_compiled(np.int64(-200), 100.0, 95.0, 0.045, 0.5, 0.25, divrate=0.013, nsteps=50),
            put_ref,
        )

        # 2. Sign normalization without modulo-256 wraparound in batch API
        for cp_input in (
            [200, -200, 0, 1, -1],
            np.array([200, -200, 0, 1, -1], dtype=np.int64),
            np.array([200, -200, 0, 1, -1], dtype=np.int32),
            np.array([200, -200, 0, 1, -1], dtype=np.int16),
        ):
            res = price_batch_compiled(
                cp_input, 100.0, 95.0, 0.045, 0.5, 0.25, 0.013, nsteps=50
            )
            expected = np.array(
                [call_ref, put_ref, call_ref, call_ref, put_ref], dtype=np.float64
            )
            self.assertTrue(
                np.array_equal(res, expected),
                f"callput normalization mismatch for {type(cp_input)}: {res} vs {expected}",
            )

        # uint8(200) must also normalize to +1 Call, NOT wrap to int8(-56) Put
        res_u8 = price_batch_compiled(
            np.array([200, 0, 1], dtype=np.uint8),
            100.0,
            95.0,
            0.045,
            0.5,
            0.25,
            0.013,
            nsteps=50,
        )
        self.assertTrue(
            np.array_equal(res_u8, np.array([call_ref, call_ref, call_ref], dtype=np.float64))
        )

        # 3. Reject invalid callput types with TypeError in scalar and batch APIs
        for bad_cp in (True, False, np.bool_(True), 1.5, np.float64(1.0), "call", b"1"):
            with self.subTest(api="scalar", bad_cp=bad_cp):
                with self.assertRaises(TypeError):
                    crr_compiled(bad_cp, 100.0, 100.0, 0.05, 1.0, 0.2)
            with self.subTest(api="batch", bad_cp=bad_cp):
                with self.assertRaises(TypeError):
                    price_batch_compiled(bad_cp, 100.0, 100.0, 0.05, 1.0, 0.2, 0.013)

        for bad_cp_arr in (
            np.array([1.5, -1.0], dtype=np.float64),
            np.array([True, False], dtype=np.bool_),
            np.array(["1", "-1"]),
        ):
            with self.subTest(bad_cp_dtype=bad_cp_arr.dtype):
                with self.assertRaises(TypeError):
                    price_batch_compiled(bad_cp_arr, 100.0, 100.0, 0.05, 1.0, 0.2, 0.013)

        # Reject invalid numeric types in float batch inputs with TypeError
        for bad_num in (True, "100.0", b"100", np.array([True]), np.array([100.0 + 0j])):
            with self.subTest(bad_num=bad_num):
                with self.assertRaises(TypeError):
                    price_batch_compiled(1, bad_num, 100.0, 0.05, 1.0, 0.2, 0.013)

        # Reject 2D arrays with ValueError
        with self.assertRaises(ValueError):
            price_batch_compiled(
                np.ones((2, 2), dtype=np.int8), 100.0, 100.0, 0.05, 1.0, 0.2, 0.013
            )
        with self.assertRaises(ValueError):
            price_batch_compiled(
                1, np.full((2, 2), 100.0), 100.0, 0.05, 1.0, 0.2, 0.013
            )

        # 4. Contiguous int8 fast path, non-contiguous strided slices, and bit-for-bit scalar parity
        cp_full = np.array([1, -1, 1, -1, 1, -1, -1, 1], dtype=np.int8)
        S_full = np.array([100.0, 102.0, 105.0, 98.0, 689.17, 685.0, 690.0, 695.0], dtype=np.float64)
        K_full = np.array([95.0, 105.0, 100.0, 100.0, 690.0, 680.0, 700.0, 690.0], dtype=np.float64)
        r_full = np.array([0.045, 0.05, 0.04, 0.03, 0.045, 0.045, 0.045, 0.045], dtype=np.float64)
        T_full = np.array([0.5, 0.75, 0.25, 1.0, 0.5, 0.3, 1.2, 0.8], dtype=np.float64)
        sig_full = np.array([0.2, 0.25, 0.18, 0.3, 0.22, 0.19, 0.24, 0.21], dtype=np.float64)
        q_full = np.array([0.013, 0.05, 0.0, 0.02, 0.013, 0.05, 0.013, 0.05], dtype=np.float64)

        # Contiguous int8 / float64 fast path
        batch_contig = price_batch_compiled(
            cp_full, S_full, K_full, r_full, T_full, sig_full, q_full, nsteps=60
        )
        scalar_contig = np.array(
            [
                crr_compiled(
                    int(cp_full[i]),
                    float(S_full[i]),
                    float(K_full[i]),
                    float(r_full[i]),
                    float(T_full[i]),
                    float(sig_full[i]),
                    divrate=float(q_full[i]),
                    nsteps=60,
                )
                for i in range(len(S_full))
            ],
            dtype=np.float64,
        )
        self.assertTrue(np.array_equal(batch_contig, scalar_contig))

        # Non-contiguous strided slices (step=2)
        cp_slice = cp_full[::2]
        S_slice = S_full[::2]
        K_slice = K_full[::2]
        r_slice = r_full[::2]
        T_slice = T_full[::2]
        sig_slice = sig_full[::2]
        q_slice = q_full[::2]
        self.assertFalse(cp_slice.flags.c_contiguous)
        self.assertFalse(S_slice.flags.c_contiguous)
        batch_slice = price_batch_compiled(
            cp_slice, S_slice, K_slice, r_slice, T_slice, sig_slice, q_slice, nsteps=60
        )
        self.assertTrue(np.array_equal(batch_slice, scalar_contig[::2]))

        # 5. 0D NumPy scalars (as returned by df.iloc[0]) broadcast against length-M arrays
        df_sub = pd.read_parquet(STRAT_BASE_PATH)
        row0 = df_sub.iloc[0]
        S_0d = row0["S"]  # np.float64 scalar
        cp_0d = np.int64(1)
        K_4 = np.array([650.0, 680.0, 690.0, 720.0], dtype=np.float64)
        res_0d = price_batch_compiled(
            cp_0d,
            S_0d,
            K_4,
            np.float64(0.045),
            np.float64(0.5),
            np.float64(0.20),
            np.float64(0.013),
            nsteps=50,
        )
        exp_0d = np.array(
            [
                crr_compiled(1, float(S_0d), float(k), 0.045, 0.5, 0.20, divrate=0.013, nsteps=50)
                for k in K_4
            ],
            dtype=np.float64,
        )
        self.assertEqual(res_0d.shape, (4,))
        self.assertTrue(np.array_equal(res_0d, exp_0d))

        # 6. All-scalar batch (M = 1)
        res_m1 = price_batch_compiled(1, 100.0, 95.0, 0.045, 0.5, 0.25, 0.013, nsteps=50)
        self.assertEqual(res_m1.shape, (1,))
        self.assertEqual(res_m1.dtype, np.float64)
        self.assertEqual(res_m1[0], call_ref)

        # 7. Length-1 broadcast across every individual parameter (M = 4)
        base_args = [
            np.array([1, -1, 1, -1], dtype=np.int8),
            np.array([100.0, 101.0, 102.0, 103.0], dtype=np.float64),
            np.array([95.0, 100.0, 105.0, 110.0], dtype=np.float64),
            np.array([0.04, 0.045, 0.05, 0.055], dtype=np.float64),
            np.array([0.25, 0.5, 0.75, 1.0], dtype=np.float64),
            np.array([0.18, 0.20, 0.22, 0.25], dtype=np.float64),
            np.array([0.0, 0.013, 0.03, 0.05], dtype=np.float64),
        ]
        for broadcast_idx in range(7):
            with self.subTest(broadcast_param_index=broadcast_idx):
                args = [a.copy() for a in base_args]
                args[broadcast_idx] = args[broadcast_idx][:1]
                got = price_batch_compiled(*args, nsteps=40)
                exp = np.array(
                    [
                        crr_compiled(
                            int(args[0][0 if len(args[0]) == 1 else i]),
                            float(args[1][0 if len(args[1]) == 1 else i]),
                            float(args[2][0 if len(args[2]) == 1 else i]),
                            float(args[3][0 if len(args[3]) == 1 else i]),
                            float(args[4][0 if len(args[4]) == 1 else i]),
                            float(args[5][0 if len(args[5]) == 1 else i]),
                            divrate=float(args[6][0 if len(args[6]) == 1 else i]),
                            nsteps=40,
                        )
                        for i in range(4)
                    ],
                    dtype=np.float64,
                )
                self.assertTrue(np.array_equal(got, exp))

        # 8. Empty batches: length-0 + length-1 returns shape (0,) float64; length-0 + length-4 raises ValueError
        empty_i8 = np.empty(0, dtype=np.int8)
        empty_f64 = np.empty(0, dtype=np.float64)

        res_empty_all = price_batch_compiled(
            empty_i8, empty_f64, empty_f64, empty_f64, empty_f64, empty_f64, empty_f64
        )
        self.assertEqual(res_empty_all.shape, (0,))
        self.assertEqual(res_empty_all.dtype, np.float64)

        res_empty_mixed = price_batch_compiled(
            empty_i8, 100.0, np.array([100.0]), 0.045, 0.5, 0.2, 0.013
        )
        self.assertEqual(res_empty_mixed.shape, (0,))
        self.assertEqual(res_empty_mixed.dtype, np.float64)

        with self.assertRaises(ValueError):
            price_batch_compiled(
                empty_i8,
                np.array([100.0, 101.0, 102.0, 103.0]),
                100.0,
                0.045,
                0.5,
                0.2,
                0.013,
            )

    def test_edge_cases_and_validation(self):
        """Verify ordered guards, real SPY extreme rows, T==0, overflow, degenerate u==d, and bad inputs."""
        # 1. Real SPY row 4122: p > 1 at N=10 (raises ValueError), valid at N=12 (matches v01)
        with self.assertRaises(ValueError):
            crr_compiled(
                1, 689.17, 385.0, 0.045, 2.515068, 0.01488, divrate=0.013, nsteps=10
            )
        with self.assertRaises(ValueError) as batch_ctx:
            price_batch_compiled(
                [1, 1],
                [100.0, 689.17],
                [100.0, 385.0],
                [0.045, 0.045],
                [0.5, 2.515068],
                [0.20, 0.01488],
                [0.013, 0.013],
                nsteps=10,
            )
        self.assertIn("1", str(batch_ctx.exception))

        p4122_v03 = crr_compiled(
            1, 689.17, 385.0, 0.045, 2.515068, 0.01488, divrate=0.013, nsteps=12
        )
        p4122_v01 = crr_pure_python(
            1, 689.17, 385.0, 0.045, 2.515068, 0.01488, divrate=0.013, nsteps=12
        )
        self.assertLessEqual(abs(p4122_v03 - p4122_v01), 1e-11)

        # 2. Real SPY extreme high-vol (row 0) and max sigma*sqrt(T) (row 4077)
        extreme_rows = [
            ("row_0_max_sigma", 1, 689.17, 210.0, 0.045, 0.021918, 3.29285, 0.013),
            ("row_4077_max_sig_sqrtT", -1, 689.17, 50.0, 0.045, 2.112329, 0.85388, 0.013),
        ]
        for label, cp, S0, K, r, T, vola, q in extreme_rows:
            for nsteps in (100, 500):
                with self.subTest(row=label, nsteps=nsteps):
                    p_v03 = crr_compiled(cp, S0, K, r, T, vola, divrate=q, nsteps=nsteps)
                    p_v01 = crr_pure_python(cp, S0, K, r, T, vola, divrate=q, nsteps=nsteps)
                    self.assertTrue(math.isfinite(p_v03))
                    self.assertLessEqual(abs(p_v03 - p_v01), 1e-11)

        # 3. T == 0.0 validation order: valid returns intrinsic; invalid inputs still raise ValueError
        for vola in (0.2, 0.0):
            for exercise in ("american", "european"):
                self.assertEqual(
                    crr_compiled(1, 110.0, 100.0, 0.05, 0.0, vola, exercise=exercise), 10.0
                )
                self.assertEqual(
                    crr_compiled(1, 90.0, 100.0, 0.05, 0.0, vola, exercise=exercise), 0.0
                )
                self.assertEqual(
                    crr_compiled(-1, 90.0, 100.0, 0.05, 0.0, vola, exercise=exercise), 10.0
                )
                self.assertEqual(
                    crr_compiled(-1, 110.0, 100.0, 0.05, 0.0, vola, exercise=exercise), 0.0
                )
                self.assertEqual(
                    crr_compiled(1, 100.0, 100.0, 0.05, 0.0, vola, exercise=exercise), 0.0
                )

        batch_t0 = price_batch_compiled(
            [1, 1, -1, -1],
            [110.0, 90.0, 90.0, 110.0],
            100.0,
            0.05,
            0.0,
            [0.2, 0.0, 0.2, 0.0],
            0.013,
            nsteps=10,
        )
        self.assertTrue(
            np.array_equal(batch_t0, np.array([10.0, 0.0, 10.0, 0.0], dtype=np.float64))
        )

        # Invalid inputs with T == 0.0 must be rejected BEFORE zero-maturity short-circuit
        invalid_t0_cases = [
            dict(S0=-10.0, K=100.0, r=0.05, time=0.0, vola=0.2, divrate=0.0),
            dict(S0=0.0, K=100.0, r=0.05, time=0.0, vola=0.2, divrate=0.0),
            dict(S0=100.0, K=-1.0, r=0.05, time=0.0, vola=0.2, divrate=0.0),
            dict(S0=100.0, K=float("nan"), r=0.05, time=0.0, vola=0.2, divrate=0.0),
            dict(S0=100.0, K=100.0, r=0.05, time=0.0, vola=-0.1, divrate=0.0),
            dict(S0=100.0, K=100.0, r=float("inf"), time=0.0, vola=0.2, divrate=0.0),
            dict(S0=100.0, K=100.0, r=0.05, time=0.0, vola=0.2, divrate=float("nan")),
        ]
        for kwargs in invalid_t0_cases:
            with self.subTest(invalid_t0=kwargs):
                with self.assertRaises(ValueError):
                    crr_compiled(1, **kwargs)
                with self.assertRaises(ValueError):
                    price_batch_compiled(
                        1,
                        kwargs["S0"],
                        kwargs["K"],
                        kwargs["r"],
                        kwargs["time"],
                        kwargs["vola"],
                        kwargs["divrate"],
                    )

        # 4. disc / p_u / p_d overflow guard (growth=1.0, valid p in (0,1), disc=+inf)
        with self.assertRaises(ValueError):
            crr_compiled(1, 100.0, 100.0, -1000.0, 1.0, 0.2, divrate=-1000.0, nsteps=1)
        with self.assertRaises(ValueError):
            price_batch_compiled(1, 100.0, 100.0, -1000.0, 1.0, 0.2, -1000.0, nsteps=1)

        # 5. Degenerate u == d guard (tiny positive vola causing u == d == 1.0)
        with self.assertRaises(ValueError):
            crr_compiled(1, 100.0, 100.0, 0.05, 1.0, 1e-20, nsteps=100)
        with self.assertRaises(ValueError):
            price_batch_compiled(1, 100.0, 100.0, 0.05, 1.0, 1e-20, 0.0, nsteps=100)

        # 6. Synthetic overflow in u and in outward lattice cur_up
        with self.assertRaises(ValueError):
            crr_compiled(1, 100.0, 100.0, 0.05, 10.0, 1000.0, nsteps=1)
        with self.assertRaises(ValueError):
            crr_compiled(1, 100.0, 100.0, 0.05, 10.0, 50.0, nsteps=5000)
        with self.assertRaises(ValueError):
            price_batch_compiled(1, 100.0, 100.0, 0.05, 10.0, 50.0, 0.0, nsteps=5000)

        # 7. Boundary K == 0.0 with T > 0 is valid and matches v01
        p_k0_v03 = crr_compiled(1, 100.0, 0.0, 0.05, 1.0, 0.2, divrate=0.013, nsteps=50)
        p_k0_v01 = crr_pure_python(1, 100.0, 0.0, 0.05, 1.0, 0.2, divrate=0.013, nsteps=50)
        self.assertLessEqual(abs(p_k0_v03 - p_k0_v01), 1e-11)

        # 8. Standard validation errors (nsteps, exercise, domain, NaN/Inf, length mismatch)
        for bad_nsteps in (0, -5):
            with self.assertRaises(ValueError):
                crr_compiled(1, 100.0, 100.0, 0.05, 1.0, 0.2, nsteps=bad_nsteps)
            with self.assertRaises(ValueError):
                price_batch_compiled(
                    1, 100.0, 100.0, 0.05, 1.0, 0.2, 0.0, nsteps=bad_nsteps
                )

        for bad_nsteps_type in (True, False, np.bool_(True), 10.5, "100"):
            with self.subTest(bad_nsteps_type=bad_nsteps_type):
                with self.assertRaises(TypeError):
                    crr_compiled(1, 100.0, 100.0, 0.05, 1.0, 0.2, nsteps=bad_nsteps_type)
                with self.assertRaises(TypeError):
                    price_batch_compiled(
                        1, 100.0, 100.0, 0.05, 1.0, 0.2, 0.0, nsteps=bad_nsteps_type
                    )

        with self.assertRaises(ValueError):
            crr_compiled(1, 100.0, 100.0, 0.05, 1.0, 0.2, exercise="bermudan")
        with self.assertRaises(ValueError):
            price_batch_compiled(1, 100.0, 100.0, 0.05, 1.0, 0.2, 0.0, exercise="bermudan")

        invalid_domain_cases = [
            dict(S0=100.0, K=100.0, r=0.05, time=-0.1, vola=0.2, divrate=0.0),
            dict(S0=100.0, K=100.0, r=0.05, time=1.0, vola=0.0, divrate=0.0),
            dict(S0=100.0, K=100.0, r=0.05, time=1.0, vola=-0.2, divrate=0.0),
            dict(S0=0.0, K=100.0, r=0.05, time=1.0, vola=0.2, divrate=0.0),
            dict(S0=-100.0, K=100.0, r=0.05, time=1.0, vola=0.2, divrate=0.0),
            dict(S0=100.0, K=-5.0, r=0.05, time=1.0, vola=0.2, divrate=0.0),
            dict(S0=float("nan"), K=100.0, r=0.05, time=1.0, vola=0.2, divrate=0.0),
            dict(S0=float("inf"), K=100.0, r=0.05, time=1.0, vola=0.2, divrate=0.0),
            dict(S0=100.0, K=float("inf"), r=0.05, time=1.0, vola=0.2, divrate=0.0),
            dict(S0=100.0, K=100.0, r=float("nan"), time=1.0, vola=0.2, divrate=0.0),
            dict(S0=100.0, K=100.0, r=0.05, time=float("nan"), vola=0.2, divrate=0.0),
            dict(S0=100.0, K=100.0, r=0.05, time=1.0, vola=float("nan"), divrate=0.0),
            dict(S0=100.0, K=100.0, r=0.05, time=1.0, vola=0.2, divrate=float("inf")),
        ]
        for kwargs in invalid_domain_cases:
            with self.subTest(invalid_domain=kwargs):
                with self.assertRaises(ValueError):
                    crr_compiled(1, **kwargs)
                with self.assertRaises(ValueError):
                    price_batch_compiled(
                        1,
                        kwargs["S0"],
                        kwargs["K"],
                        kwargs["r"],
                        kwargs["time"],
                        kwargs["vola"],
                        kwargs["divrate"],
                    )

        # Non-finite borrow_cost must also be rejected in scalar API
        for bad_borrow in (float("nan"), float("inf"), float("-inf")):
            with self.subTest(bad_borrow=bad_borrow):
                with self.assertRaises(ValueError):
                    crr_compiled(
                        1, 100.0, 100.0, 0.05, 1.0, 0.2, borrow_cost=bad_borrow, nsteps=50
                    )

        # Valid np.int64 nsteps accepted in both scalar and batch APIs
        p_np_n = crr_compiled(1, 100.0, 100.0, 0.05, 1.0, 0.2, nsteps=np.int64(50))
        p_py_n = crr_compiled(1, 100.0, 100.0, 0.05, 1.0, 0.2, nsteps=50)
        self.assertEqual(p_np_n, p_py_n)
        b_np_n = price_batch_compiled(
            1, 100.0, 100.0, 0.05, 1.0, 0.2, 0.0, nsteps=np.int64(50)
        )
        self.assertEqual(float(b_np_n[0]), p_py_n)

        # Batch length mismatch (e.g., 3 vs 4) raises ValueError
        with self.assertRaises(ValueError):
            price_batch_compiled(
                [1, -1, 1],
                [100.0, 100.0, 100.0, 100.0],
                100.0,
                0.05,
                1.0,
                0.2,
                0.013,
            )


if __name__ == "__main__":
    unittest.main()
