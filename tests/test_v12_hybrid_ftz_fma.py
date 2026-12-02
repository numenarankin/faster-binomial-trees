"""Comprehensive unit test suite for Step 12 (v12): Hybrid-Core LPT + MXCSR FTZ/DAZ + FMA.

Covers:
  - Build and codegen verification (fp_contract_fast, has_mxcsr, objdump vfmadd*pd in v12 vs 0 in v09, no -ffast-math, no fmax)
  - Per-thread MXCSR FTZ/DAZ save/enable/restore lifecycle and host NumPy subnormal preservation
  - Full 8,169-row SPY price and RMSE parity against v09 (standard q=0.013 and high-div q=0.050)
  - Bit-for-bit invariance across LPT on/off, row permutations, thread counts, schedules, chunk sizes, FTZ/DAZ, and scalar/batch
  - O(n) 8-bucket LPT cost classifier precedence rules, stability, and original-index preservation
  - Edge cases, degenerate closed forms, log-space fallback, spot overflow, NaN/Inf propagation, validation, and fresh-subprocess OMP_NUM_THREADS handling
"""

import importlib
import json
import math
import os
from pathlib import Path
import platform
import re
import subprocess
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
import v12_lr_hybrid_ftz_fma as v12


_CHAIN_CACHE = {}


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


def _load_chains():
    if not _CHAIN_CACHE:
        base_df = pd.read_parquet(DATA_DIR / "benchmark_chain.parquet")
        hdiv_df = pd.read_parquet(DATA_DIR / "benchmark_chain_high_div.parquet")
        strat_df = pd.read_parquet(DATA_DIR / "stratified_100_chain.parquet")
        strat_hdiv_df = pd.read_parquet(DATA_DIR / "stratified_100_high_div.parquet")
        _CHAIN_CACHE["base_df"] = base_df
        _CHAIN_CACHE["hdiv_df"] = hdiv_df
        _CHAIN_CACHE["base"] = _df_to_arrays(base_df)
        _CHAIN_CACHE["hdiv"] = _df_to_arrays(hdiv_df)
        _CHAIN_CACHE["base_ref"] = np.ascontiguousarray(
            base_df["ref_price"].to_numpy(dtype=np.float64)
        )
        _CHAIN_CACHE["hdiv_ref"] = np.ascontiguousarray(
            hdiv_df["ref_price"].to_numpy(dtype=np.float64)
        )
        _CHAIN_CACHE["strat"] = _df_to_arrays(strat_df)
        _CHAIN_CACHE["strat_hdiv"] = _df_to_arrays(strat_hdiv_df)
    return _CHAIN_CACHE


def _rmse(pred: np.ndarray, ref: np.ndarray) -> float:
    return float(np.sqrt(np.mean((pred - ref) ** 2)))


def _count_fma_instructions(so_path: Path) -> tuple[int, int]:
    """Return (total_fma_count, packed_pd_fma_count) from objdump -d."""
    proc = subprocess.run(
        ["objdump", "-d", str(so_path)],
        capture_output=True,
        text=True,
        check=True,
    )
    all_fma = re.findall(r"\b(?:vfmadd|vfmsub|vfnmadd|vfnmsub)\w*\b", proc.stdout)
    pd_fma = re.findall(r"\b(?:vfmadd|vfmsub|vfnmadd|vfnmsub)\w*pd\b", proc.stdout)
    return len(all_fma), len(pd_fma)


def _extract_bucket_counts(info: dict) -> list[int]:
    """Extract a length-8 list of counts from inspect_lpt_buckets output."""
    raw = info.get("counts", info.get("bucket_counts"))
    if raw is None:
        raise AssertionError(
            f"inspect_lpt_buckets must include 'counts' or 'bucket_counts', got keys {list(info.keys())}"
        )
    if isinstance(raw, dict):
        return [int(raw.get(b, raw.get(str(b), 0))) for b in range(8)]
    counts = [int(x) for x in raw]
    if len(counts) != 8:
        raise AssertionError(f"Expected 8 bucket counts, got {len(counts)}")
    return counts


class TestBuildAndCodegen(unittest.TestCase):
    """Verify Step 12 build flags, runtime metadata, AVX2 FMA codegen, and source hygiene."""

    def test_runtime_info_schema_and_capabilities(self):
        info = v12.v12_runtime_info()
        required_keys = {
            "has_mxcsr",
            "fp_contract_fast",
            "omp_max_threads",
            "omp_num_threads_env",
            "default_hybrid_threads",
            "host_mxcsr",
            "host_mxcsr_hex",
        }
        self.assertTrue(
            required_keys.issubset(info.keys()),
            f"Missing keys in v12_runtime_info(): {required_keys - set(info.keys())}",
        )
        self.assertIs(info["fp_contract_fast"], True)
        if platform.machine().lower() in ("x86_64", "amd64"):
            self.assertIs(info["has_mxcsr"], True)
        self.assertIsInstance(info["omp_max_threads"], int)
        self.assertGreaterEqual(info["omp_max_threads"], 1)
        self.assertIsInstance(info["default_hybrid_threads"], int)
        self.assertGreaterEqual(info["default_hybrid_threads"], 1)
        self.assertLessEqual(info["default_hybrid_threads"], info["omp_max_threads"])
        self.assertIsInstance(info["host_mxcsr"], int)
        self.assertIsInstance(info["host_mxcsr_hex"], str)
        self.assertEqual(int(info["host_mxcsr_hex"], 16), info["host_mxcsr"])

        env_val = info["omp_num_threads_env"]
        self.assertTrue(env_val is None or isinstance(env_val, str))
        if (env_val is None or env_val.strip() == "") and info["omp_max_threads"] >= 18:
            self.assertEqual(info["default_hybrid_threads"], 14)

    def test_objdump_fma_emitted_in_v12_and_absent_in_v09(self):
        v12_sos = sorted((ROOT / "engines").glob("v12_lr_hybrid_ftz_fma*.so"))
        v09_sos = sorted((ROOT / "engines").glob("v09_batch_parallel_lr*.so"))
        self.assertTrue(v12_sos, "Compiled v12_lr_hybrid_ftz_fma*.so not found")
        self.assertTrue(v09_sos, "Compiled v09_batch_parallel_lr*.so not found")

        v12_total, v12_pd = _count_fma_instructions(v12_sos[0])
        v09_total, v09_pd = _count_fma_instructions(v09_sos[0])

        self.assertGreater(
            v12_pd,
            0,
            f"Expected > 0 AVX2 packed-double FMA instructions in {v12_sos[0].name}, found {v12_pd} (total={v12_total})",
        )
        self.assertGreater(v12_total, 0)
        self.assertEqual(
            v09_total,
            0,
            f"Expected 0 FMA instructions in baseline {v09_sos[0].name}, found {v09_total}",
        )
        self.assertEqual(v09_pd, 0)

    def test_source_hygiene_no_fmax_no_em_dash_no_fast_math(self):
        src_path = ROOT / "engines" / "v12_lr_hybrid_ftz_fma.pyx"
        self.assertTrue(src_path.exists(), f"Missing {src_path}")
        src_text = src_path.read_text(encoding="utf-8")

        self.assertIsNone(
            re.search(r"\bfmax[fl]?\s*\(", src_text),
            "C99 fmax() is forbidden in v12_lr_hybrid_ftz_fma.pyx; use NaN-propagating ternaries",
        )
        self.assertNotIn(
            "\u2014",
            src_text,
            "Em dash character is forbidden in v12_lr_hybrid_ftz_fma.pyx",
        )

        build_mod = importlib.import_module("scripts.build.build_cython")
        ext = build_mod.make_extension(
            "v12_lr_hybrid_ftz_fma", "engines/v12_lr_hybrid_ftz_fma.pyx", True, True
        )
        self.assertIn("-ffp-contract=fast", ext.extra_compile_args)
        self.assertNotIn("-ffast-math", ext.extra_compile_args)


class TestMXCSRLifecycleAndHostSafety(unittest.TestCase):
    """Verify per-thread FTZ/DAZ activation and 100% restoration across threads and host."""

    @classmethod
    def setUpClass(cls):
        cls.chains = _load_chains()

    def _assert_host_subnormals_intact(self, expected_mxcsr: int):
        info = v12.v12_runtime_info()
        self.assertEqual(
            info["host_mxcsr"],
            expected_mxcsr,
            f"Host MXCSR mutated: before={hex(expected_mxcsr)}, after={hex(info['host_mxcsr'])}",
        )
        sub_min = float(np.ldexp(np.float64(1.0), -1074))
        self.assertGreater(sub_min, 0.0, "Host NumPy subnormal ldexp(1.0, -1074) was flushed to 0")
        sub_val = float(np.float64(1e-315) * np.float64(1.0))
        self.assertEqual(sub_val, 1e-315, "Host NumPy subnormal arithmetic was corrupted")

    def test_probe_mxcsr_lifecycle_ftz_daz_enabled(self):
        has_mxcsr = v12.v12_runtime_info()["has_mxcsr"]
        for nt in (0, 1, 4, 12, 14):
            res = v12.probe_mxcsr_lifecycle(num_threads=nt, use_ftz_daz=True)
            for key in (
                "requested_threads",
                "actual_threads",
                "host_before",
                "host_after",
                "worker_before",
                "worker_during",
                "worker_after",
            ):
                self.assertIn(key, res)

            actual = res["actual_threads"]
            self.assertGreaterEqual(actual, 1)
            if nt > 0:
                self.assertEqual(res["requested_threads"], nt)
            self.assertEqual(len(res["worker_before"]), actual)
            self.assertEqual(len(res["worker_during"]), actual)
            self.assertEqual(len(res["worker_after"]), actual)
            self.assertEqual(res["host_before"], res["host_after"])

            for t in range(actual):
                if has_mxcsr:
                    self.assertEqual(
                        res["worker_during"][t] & 0x8040,
                        0x8040,
                        f"Thread {t} (nt={nt}) missing FTZ/DAZ bits: {hex(res['worker_during'][t])}",
                    )
                self.assertEqual(
                    res["worker_after"][t],
                    res["worker_before"][t],
                    f"Thread {t} (nt={nt}) failed to restore MXCSR: "
                    f"before={hex(res['worker_before'][t])}, after={hex(res['worker_after'][t])}",
                )

    def test_probe_mxcsr_lifecycle_ftz_daz_disabled(self):
        res = v12.probe_mxcsr_lifecycle(num_threads=12, use_ftz_daz=False)
        actual = res["actual_threads"]
        self.assertGreaterEqual(actual, 1)
        self.assertEqual(res["host_before"], res["host_after"])
        for t in range(actual):
            self.assertEqual(res["worker_during"][t], res["worker_before"][t])
            self.assertEqual(res["worker_after"][t], res["worker_before"][t])

    def test_probe_mxcsr_lifecycle_invalid_threads(self):
        with self.assertRaises(ValueError):
            v12.probe_mxcsr_lifecycle(num_threads=-1)

    def test_host_mxcsr_and_numpy_subnormals_survive_all_paths(self):
        mxcsr_before = v12.v12_runtime_info()["host_mxcsr"]
        cp, S, K, r, T, sig, q = self.chains["base"]
        cp_s, S_s, K_s, r_s, T_s, sig_s, q_s = self.chains["strat"]

        # 1. Parallel full SPY Richardson (auto and explicit 14 threads)
        v12.price_batch_hybrid_lr_richardson(
            cp, S, K, r, T, sig, q, nsteps=51, num_threads=0, use_ftz_daz=True
        )
        self._assert_host_subnormals_intact(mxcsr_before)

        v12.price_batch_hybrid_lr_richardson(
            cp, S, K, r, T, sig, q, nsteps=51, num_threads=14, use_ftz_daz=True
        )
        self._assert_host_subnormals_intact(mxcsr_before)

        # 2. Serial batch path
        v12.price_batch_hybrid_lr_richardson(
            cp_s, S_s, K_s, r_s, T_s, sig_s, q_s, nsteps=51, parallel=False, use_ftz_daz=True
        )
        self._assert_host_subnormals_intact(mxcsr_before)

        # 3. Single scalar call
        v12.price_single_hybrid_lr(
            -1, 100.0, 100.0, 0.045, 0.5, 0.2, 0.013, nsteps=51, use_ftz_daz=True
        )
        self._assert_host_subnormals_intact(mxcsr_before)

        # 4. Empty batch n=0
        empty_i = np.empty(0, dtype=np.int8)
        empty_f = np.empty(0, dtype=np.float64)
        out_empty = v12.price_batch_hybrid_lr_richardson(
            empty_i, empty_f, empty_f, empty_f, empty_f, empty_f, empty_f,
            nsteps=51, use_ftz_daz=True,
        )
        self.assertEqual(out_empty.shape, (0,))
        self._assert_host_subnormals_intact(mxcsr_before)

        # 5. Invalid/NaN batch
        v12.price_batch_hybrid_lr(
            np.array([1, -1], dtype=np.int8),
            np.array([np.nan, -5.0]),
            np.array([100.0, 100.0]),
            np.array([0.05, 0.05]),
            np.array([0.5, 0.5]),
            np.array([0.2, 0.2]),
            np.array([0.01, 0.01]),
            nsteps=51,
            use_ftz_daz=True,
        )
        self._assert_host_subnormals_intact(mxcsr_before)

        # 6. Validation ValueError
        with self.assertRaises(ValueError):
            v12.price_batch_hybrid_lr_richardson(
                cp_s, S_s, K_s, r_s, T_s, sig_s, q_s, nsteps=50, use_ftz_daz=True
            )
        self._assert_host_subnormals_intact(mxcsr_before)


class TestParityAgainstV09(unittest.TestCase):
    """Verify full 8,169-row SPY price and RMSE parity against v09 baseline."""

    @classmethod
    def setUpClass(cls):
        cls.chains = _load_chains()

    def _assert_v09_parity(self, p_v12: np.ndarray, p_v09: np.ndarray, ref=None, label=""):
        self.assertEqual(p_v12.shape, p_v09.shape, label)
        self.assertEqual(p_v12.dtype, np.float64, label)
        self.assertTrue(np.all(np.isfinite(p_v12)), f"Non-finite values in v12 ({label})")
        self.assertTrue(np.all(np.isfinite(p_v09)), f"Non-finite values in v09 ({label})")

        abs_diff = np.abs(p_v12 - p_v09)
        max_abs = float(np.max(abs_diff))
        self.assertLessEqual(
            max_abs,
            1e-11,
            f"max_abs_diff={max_abs:.3e} > 1e-11 ({label})",
        )

        mask = np.abs(p_v09) >= 1e-4
        if np.any(mask):
            max_rel = float(np.max(abs_diff[mask] / np.abs(p_v09[mask])))
            self.assertLessEqual(
                max_rel,
                1e-13,
                f"max_rel_diff={max_rel:.3e} > 1e-13 ({label})",
            )

        if ref is not None:
            rmse_diff = abs(_rmse(p_v12, ref) - _rmse(p_v09, ref))
            self.assertLessEqual(
                rmse_diff,
                1e-11,
                f"RMSE delta={rmse_diff:.3e} > 1e-11 ({label})",
            )

    def test_plain_lr_parity_full_spy_chains(self):
        for name, ref_key in (("base", "base_ref"), ("hdiv", "hdiv_ref")):
            cp, S, K, r, T, sig, q = self.chains[name]
            ref = self.chains[ref_key]
            for nsteps in (21, 51, 101):
                for exercise in ("american", "european"):
                    p_v12 = v12.price_batch_hybrid_lr(
                        cp, S, K, r, T, sig, q,
                        nsteps=nsteps, exercise=exercise, use_bbs=False,
                    )
                    p_v09 = v09.price_batch_parallel_lr(
                        cp, S, K, r, T, sig, q,
                        nsteps=nsteps, exercise=exercise, use_bbs=False,
                        num_threads=14, schedule="dynamic",
                    )
                    self._assert_v09_parity(
                        p_v12,
                        p_v09,
                        ref=ref if exercise == "american" else None,
                        label=f"plain_lr {name} N={nsteps} {exercise}",
                    )

    def test_lr_bbs_parity_full_spy_chains(self):
        for name, ref_key in (("base", "base_ref"), ("hdiv", "hdiv_ref")):
            cp, S, K, r, T, sig, q = self.chains[name]
            ref = self.chains[ref_key]
            for nsteps in (21, 51, 101):
                for exercise in ("american", "european"):
                    p_v12 = v12.price_batch_hybrid_lr(
                        cp, S, K, r, T, sig, q,
                        nsteps=nsteps, exercise=exercise, use_bbs=True,
                    )
                    p_v09 = v09.price_batch_parallel_lr(
                        cp, S, K, r, T, sig, q,
                        nsteps=nsteps, exercise=exercise, use_bbs=True,
                        num_threads=14, schedule="dynamic",
                    )
                    self._assert_v09_parity(
                        p_v12,
                        p_v09,
                        ref=ref if exercise == "american" else None,
                        label=f"lr_bbs {name} N={nsteps} {exercise}",
                    )

    def test_lr_richardson_parity_full_spy_chains(self):
        for name, ref_key in (("base", "base_ref"), ("hdiv", "hdiv_ref")):
            cp, S, K, r, T, sig, q = self.chains[name]
            ref = self.chains[ref_key]
            for nsteps in (21, 51, 101):
                for exercise in ("american", "european"):
                    p_v12 = v12.price_batch_hybrid_lr_richardson(
                        cp, S, K, r, T, sig, q,
                        nsteps=nsteps, exercise=exercise,
                    )
                    p_v09 = v09.price_batch_parallel_lr_richardson(
                        cp, S, K, r, T, sig, q,
                        nsteps=nsteps, exercise=exercise,
                        num_threads=14, schedule="dynamic",
                    )
                    self._assert_v09_parity(
                        p_v12,
                        p_v09,
                        ref=ref if exercise == "american" else None,
                        label=f"richardson {name} N={nsteps} {exercise}",
                    )

    def test_unpruned_and_pruned_parity_on_stratified(self):
        for name in ("strat", "strat_hdiv"):
            cp, S, K, r, T, sig, q = self.chains[name]
            for use_bbs in (False, True):
                p_pruned = v12.price_batch_hybrid_lr(
                    cp, S, K, r, T, sig, q,
                    nsteps=51, exercise="american", use_bbs=use_bbs, use_boundary=True,
                )
                p_unpruned = v12.price_batch_hybrid_lr(
                    cp, S, K, r, T, sig, q,
                    nsteps=51, exercise="american", use_bbs=use_bbs, use_boundary=False,
                )
                p_v09 = v09.price_batch_parallel_lr(
                    cp, S, K, r, T, sig, q,
                    nsteps=51, exercise="american", use_bbs=use_bbs, use_boundary=False,
                    parallel=False,
                )
                self._assert_v09_parity(
                    p_pruned, p_unpruned, label=f"pruned_vs_unpruned {name} bbs={use_bbs}"
                )
                self._assert_v09_parity(
                    p_unpruned, p_v09, label=f"unpruned_vs_v09 {name} bbs={use_bbs}"
                )

    def test_count_lr_fallbacks_matches_v09(self):
        for name in ("base", "hdiv"):
            cp, S, K, r, T, sig, q = self.chains[name]
            for nsteps in (51, 101):
                c_v12 = v12.count_lr_fallbacks(cp, S, K, r, T, sig, q, nsteps=nsteps)
                c_v09 = v09.count_lr_fallbacks(cp, S, K, r, T, sig, q, nsteps=nsteps)
                self.assertEqual(c_v12, c_v09)
                self.assertEqual(c_v12["n_lr_fallbacks"], 0)
                self.assertEqual(c_v12["n_total"], 8169)

        empty_i = np.empty(0, dtype=np.int8)
        empty_f = np.empty(0, dtype=np.float64)
        self.assertEqual(
            v12.count_lr_fallbacks(empty_i, empty_f, empty_f, empty_f, empty_f, empty_f, empty_f),
            v09.count_lr_fallbacks(empty_i, empty_f, empty_f, empty_f, empty_f, empty_f, empty_f),
        )


class TestAblationInvariance(unittest.TestCase):
    """Verify bit-for-bit invariance across LPT, permutations, threads, schedules, and FTZ/DAZ."""

    @classmethod
    def setUpClass(cls):
        cls.chains = _load_chains()

    def test_lpt_bit_for_bit_invariance_spy_reversed_and_permuted(self):
        rng = np.random.default_rng(12345)
        for name in ("base", "hdiv"):
            cp, S, K, r, T, sig, q = self.chains[name]
            n = len(cp)
            perm = rng.permutation(n)

            # Plain LR
            p_lpt = v12.price_batch_hybrid_lr(
                cp, S, K, r, T, sig, q, nsteps=51, use_lpt=True, num_threads=14
            )
            p_nolpt = v12.price_batch_hybrid_lr(
                cp, S, K, r, T, sig, q, nsteps=51, use_lpt=False, num_threads=14
            )
            self.assertTrue(np.array_equal(p_lpt, p_nolpt), f"Plain LR LPT mismatch on {name}")

            # Richardson
            r_lpt = v12.price_batch_hybrid_lr_richardson(
                cp, S, K, r, T, sig, q, nsteps=51, use_lpt=True, num_threads=14
            )
            r_nolpt = v12.price_batch_hybrid_lr_richardson(
                cp, S, K, r, T, sig, q, nsteps=51, use_lpt=False, num_threads=14
            )
            self.assertTrue(np.array_equal(r_lpt, r_nolpt), f"Richardson LPT mismatch on {name}")

            # Reversed order
            r_rev = v12.price_batch_hybrid_lr_richardson(
                cp[::-1], S[::-1], K[::-1], r[::-1], T[::-1], sig[::-1], q[::-1],
                nsteps=51, use_lpt=True, num_threads=14,
            )
            self.assertTrue(np.array_equal(r_rev, r_lpt[::-1]), f"Reversed LPT mismatch on {name}")

            # Random permutation
            r_perm = v12.price_batch_hybrid_lr_richardson(
                cp[perm], S[perm], K[perm], r[perm], T[perm], sig[perm], q[perm],
                nsteps=51, use_lpt=True, num_threads=14,
            )
            self.assertTrue(np.array_equal(r_perm, r_lpt[perm]), f"Permuted LPT mismatch on {name}")

    def test_thread_count_and_schedule_bit_for_bit_invariance(self):
        cp, S, K, r, T, sig, q = (arr[:2000] for arr in self.chains["hdiv"])

        for fn in (v12.price_batch_hybrid_lr, v12.price_batch_hybrid_lr_richardson):
            p_serial = fn(
                cp, S, K, r, T, sig, q,
                nsteps=51, parallel=False, use_lpt=False, use_ftz_daz=True,
            )

            for nt in (1, 2, 6, 12, 14, 16):
                p_nt = fn(
                    cp, S, K, r, T, sig, q,
                    nsteps=51, parallel=True, num_threads=nt,
                    schedule="dynamic", chunk_size=16, use_lpt=True, use_ftz_daz=True,
                )
                self.assertTrue(
                    np.array_equal(p_nt, p_serial),
                    f"{fn.__name__} mismatch at num_threads={nt}",
                )

            for sched in ("dynamic", "guided", "static"):
                for cs in (1, 8, 16, 64):
                    p_sc = fn(
                        cp, S, K, r, T, sig, q,
                        nsteps=51, parallel=True, num_threads=12,
                        schedule=sched, chunk_size=cs, use_lpt=True, use_ftz_daz=True,
                    )
                    self.assertTrue(
                        np.array_equal(p_sc, p_serial),
                        f"{fn.__name__} mismatch at schedule={sched}, chunk_size={cs}",
                    )

    def test_ftz_daz_parity_spy_and_synthetic_subnormal_stress(self):
        for name in ("base", "hdiv"):
            cp, S, K, r, T, sig, q = self.chains[name]
            for nsteps in (51, 101):
                for fn in (v12.price_batch_hybrid_lr, v12.price_batch_hybrid_lr_richardson):
                    p_ftz = fn(
                        cp, S, K, r, T, sig, q,
                        nsteps=nsteps, num_threads=14, use_ftz_daz=True,
                    )
                    p_noftz = fn(
                        cp, S, K, r, T, sig, q,
                        nsteps=nsteps, num_threads=14, use_ftz_daz=False,
                    )
                    max_diff = float(np.max(np.abs(p_ftz - p_noftz)))
                    self.assertEqual(
                        max_diff,
                        0.0,
                        f"FTZ/DAZ changed SPY price on {name} {fn.__name__} N={nsteps}: max_diff={max_diff:.3e}",
                    )

        # Synthetic deep-OTM subnormal stress contracts
        cp_sub = np.array([1, -1, 1, -1], dtype=np.int8)
        S_sub = np.array([100.0, 400.0, 100.0, 500.0], dtype=np.float64)
        K_sub = np.array([400.0, 100.0, 500.0, 100.0], dtype=np.float64)
        r_sub = np.array([0.045, 0.045, 0.045, 0.045], dtype=np.float64)
        T_sub = np.array([0.05, 0.05, 0.02, 0.02], dtype=np.float64)
        sig_sub = np.array([0.05, 0.05, 0.04, 0.04], dtype=np.float64)
        q_sub = np.array([0.013, 0.013, 0.05, 0.05], dtype=np.float64)

        for fn in (v12.price_batch_hybrid_lr, v12.price_batch_hybrid_lr_richardson):
            p_ftz = fn(cp_sub, S_sub, K_sub, r_sub, T_sub, sig_sub, q_sub, nsteps=101, use_ftz_daz=True)
            p_noftz = fn(cp_sub, S_sub, K_sub, r_sub, T_sub, sig_sub, q_sub, nsteps=101, use_ftz_daz=False)
            self.assertTrue(np.all(np.isfinite(p_ftz)))
            self.assertTrue(np.all(np.isfinite(p_noftz)))
            self.assertLessEqual(float(np.max(np.abs(p_ftz - p_noftz))), 1e-300)

    def test_scalar_vs_batch_bit_for_bit_parity(self):
        cp, S, K, r, T, sig, q = (arr[:20] for arr in self.chains["strat_hdiv"])
        for exercise in ("american", "european"):
            for use_bbs in (False, True):
                for use_ftz_daz in (True, False):
                    p_batch = v12.price_batch_hybrid_lr(
                        cp, S, K, r, T, sig, q,
                        nsteps=51, exercise=exercise, use_bbs=use_bbs,
                        use_ftz_daz=use_ftz_daz, parallel=False,
                    )
                    for i in range(len(cp)):
                        p_single = v12.price_single_hybrid_lr(
                            int(cp[i]), float(S[i]), float(K[i]), float(r[i]),
                            float(T[i]), float(sig[i]), float(q[i]),
                            nsteps=51, exercise=exercise, use_bbs=use_bbs,
                            use_ftz_daz=use_ftz_daz,
                        )
                        p_one = v12.price_batch_hybrid_lr(
                            cp[i:i + 1], S[i:i + 1], K[i:i + 1], r[i:i + 1],
                            T[i:i + 1], sig[i:i + 1], q[i:i + 1],
                            nsteps=51, exercise=exercise, use_bbs=use_bbs,
                            use_ftz_daz=use_ftz_daz,
                        )
                        self.assertEqual(p_single, float(p_batch[i]))
                        self.assertEqual(p_single, float(p_one[0]))


class TestLPTBucketClassifier(unittest.TestCase):
    """Verify O(n) 8-bucket LPT cost classification, precedence order, and index preservation."""

    @classmethod
    def setUpClass(cls):
        cls.chains = _load_chains()

    def _build_mixed_bucket_batch(self):
        # (callput, S, K, r, T, sigma, q, expected_american_bucket)
        rows = [
            # Bucket 0: degenerate and invalid (precedence 1, strictly before Bucket 7)
            (1, 100.0, 100.0, 0.05, 0.0, 0.2, 0.01, 0),
            (-1, 100.0, 100.0, 0.05, 0.5, 0.0, 0.01, 0),
            (1, float("nan"), 100.0, 0.05, 0.5, 0.2, 0.01, 0),
            (-1, -10.0, 100.0, 0.05, 5.0, 50.0, 0.01, 0),
            # Bucket 2: deep-ITM American put (S < 0.85 * K)
            (-1, 70.0, 100.0, 0.05, 0.5, 0.2, 0.01, 2),
            # Bucket 3: ATM American put (0.85*K <= S <= 1.15*K)
            (-1, 100.0, 100.0, 0.05, 0.5, 0.2, 0.01, 3),
            # Bucket 3: ITM high-div American call (S > 1.15*K, straddling)
            (1, 125.0, 100.0, 0.03, 0.5, 0.3, 0.06, 3),
            # Bucket 4: deep-OTM American put (S > 1.15*K)
            (-1, 130.0, 100.0, 0.05, 0.5, 0.2, 0.01, 4),
            # Bucket 4: ATM/OTM high-div American call (S <= 1.15*K, q >= r)
            (1, 100.0, 100.0, 0.03, 0.5, 0.2, 0.06, 4),
            # Bucket 5: low-div American call (q < r)
            (1, 100.0, 100.0, 0.05, 0.5, 0.2, 0.01, 5),
            # Bucket 5: Merton no-exercise American call (q=0, r>=0; precedes Bucket 6)
            (1, 100.0, 100.0, 0.05, 0.5, 0.2, 0.0, 5),
            # Bucket 5: Merton no-exercise American put (r=0, q>=0; precedes Bucket 6)
            (-1, 100.0, 100.0, 0.0, 0.5, 0.2, 0.05, 5),
            # Bucket 6: q < 0 unpruned American put
            (-1, 100.0, 100.0, 0.05, 0.5, 0.2, -0.02, 6),
            # Bucket 6: tiny-rate unpruned American call (q*dt < 1e-12)
            (1, 100.0, 100.0, 0.05, 0.5, 0.2, 1e-13, 6),
            # Bucket 6: high-div non-straddling ITM American call
            (1, 685.0, 500.0, 0.045, 0.5, 0.015, 0.05, 6),
            # Bucket 7: verified finite log-space American put (sigma^2*T*N = 163,620 > 100,000)
            (-1, 100.0, 100.0, 0.05, 5.0, 18.0, 0.0, 7),
        ]
        cp = np.array([x[0] for x in rows], dtype=np.int8)
        S = np.array([x[1] for x in rows], dtype=np.float64)
        K = np.array([x[2] for x in rows], dtype=np.float64)
        r = np.array([x[3] for x in rows], dtype=np.float64)
        T = np.array([x[4] for x in rows], dtype=np.float64)
        sig = np.array([x[5] for x in rows], dtype=np.float64)
        q = np.array([x[6] for x in rows], dtype=np.float64)
        expected = np.array([x[7] for x in rows], dtype=np.uint8)
        return cp, S, K, r, T, sig, q, expected

    def test_all_active_buckets_precedence_and_order_stability(self):
        cp, S, K, r, T, sig, q, expected = self._build_mixed_bucket_batch()
        n = len(cp)

        info = v12.inspect_lpt_buckets(
            cp, S, K, r, T, sig, q, nsteps=101, exercise="american", use_boundary=True
        )
        buckets = np.asarray(info["buckets"], dtype=np.uint8)
        order = np.asarray(info["order"], dtype=np.int64)
        counts = _extract_bucket_counts(info)

        np.testing.assert_array_equal(buckets, expected)
        self.assertEqual(counts, [int(x) for x in np.bincount(expected, minlength=8)])

        # order must be a valid permutation of 0..n-1
        self.assertEqual(order.shape, (n,))
        np.testing.assert_array_equal(np.sort(order), np.arange(n, dtype=np.int64))

        # Buckets along order must be non-increasing (7 -> 6 -> ... -> 0)
        ordered_buckets = buckets[order]
        self.assertTrue(np.all(ordered_buckets[:-1] >= ordered_buckets[1:]))

        # Within each bucket, original indices must stay strictly ascending for locality
        for b in range(8):
            idx_in_bucket = order[ordered_buckets == b]
            if len(idx_in_bucket) > 1:
                self.assertTrue(
                    np.all(idx_in_bucket[:-1] < idx_in_bucket[1:]),
                    f"Bucket {b} broke ascending within-bucket index order: {idx_in_bucket}",
                )

        # European mode routes all valid non-degenerate non-Bucket-7 rows to Bucket 5
        info_eu = v12.inspect_lpt_buckets(
            cp, S, K, r, T, sig, q, nsteps=101, exercise="european", use_boundary=True
        )
        eu_buckets = np.asarray(info_eu["buckets"], dtype=np.uint8)
        expected_eu = np.where(
            expected == 0, 0, np.where(expected == 7, 7, 5)
        ).astype(np.uint8)
        np.testing.assert_array_equal(eu_buckets, expected_eu)

        # American with use_boundary=False routes all valid non-degenerate non-Bucket-7 rows to Bucket 6
        info_nb = v12.inspect_lpt_buckets(
            cp, S, K, r, T, sig, q, nsteps=101, exercise="american", use_boundary=False
        )
        nb_buckets = np.asarray(info_nb["buckets"], dtype=np.uint8)
        expected_nb = np.where(
            expected == 0, 0, np.where(expected == 7, 7, 6)
        ).astype(np.uint8)
        np.testing.assert_array_equal(nb_buckets, expected_nb)

    def test_mixed_bucket_batch_pricing_parity_and_index_preservation(self):
        cp, S, K, r, T, sig, q, _ = self._build_mixed_bucket_batch()
        # Tile 8x (128 rows * 101^2 = 1.3M >= 65,536) so OpenMP + LPT actually executes
        reps = 8
        cp_t = np.tile(cp, reps)
        S_t = np.tile(S, reps)
        K_t = np.tile(K, reps)
        r_t = np.tile(r, reps)
        T_t = np.tile(T, reps)
        sig_t = np.tile(sig, reps)
        q_t = np.tile(q, reps)

        for fn_v12, fn_v09 in (
            (v12.price_batch_hybrid_lr, v09.price_batch_parallel_lr),
            (v12.price_batch_hybrid_lr_richardson, v09.price_batch_parallel_lr_richardson),
        ):
            p_lpt = fn_v12(
                cp_t, S_t, K_t, r_t, T_t, sig_t, q_t,
                nsteps=101, num_threads=8, use_lpt=True,
            )
            p_nolpt = fn_v12(
                cp_t, S_t, K_t, r_t, T_t, sig_t, q_t,
                nsteps=101, num_threads=8, use_lpt=False,
            )
            p_v09 = fn_v09(
                cp_t, S_t, K_t, r_t, T_t, sig_t, q_t,
                nsteps=101, num_threads=8, schedule="dynamic",
            )

            # Bit-for-bit equality (with NaN == NaN) between LPT on/off
            np.testing.assert_array_equal(np.isnan(p_lpt), np.isnan(p_nolpt))
            valid = ~np.isnan(p_lpt)
            self.assertTrue(np.array_equal(p_lpt[valid], p_nolpt[valid]))

            # Invalid rows at exact original indices (2, 3 mod 16) are NaN; all others finite
            invalid_mask = np.zeros(len(cp_t), dtype=bool)
            invalid_mask[2::16] = True
            invalid_mask[3::16] = True
            np.testing.assert_array_equal(np.isnan(p_lpt), invalid_mask)
            self.assertTrue(np.all(np.isfinite(p_lpt[~invalid_mask])))

            # Valid rows (including Bucket 7 log-space row at index 15 mod 16) match v09
            max_diff = float(np.max(np.abs(p_lpt[~invalid_mask] - p_v09[~invalid_mask])))
            self.assertLessEqual(max_diff, 1e-11)

            # Bucket 7 log-space row specifically finite and matches known magnitude (~99.5)
            b7_val = float(p_lpt[15])
            self.assertTrue(math.isfinite(b7_val))
            self.assertAlmostEqual(b7_val, float(p_v09[15]), delta=1e-11)
            self.assertGreater(b7_val, 99.0)
            self.assertLess(b7_val, 100.0)

    def test_inspect_lpt_buckets_empty_and_spy_high_div(self):
        empty_i = np.empty(0, dtype=np.int8)
        empty_f = np.empty(0, dtype=np.float64)
        info_empty = v12.inspect_lpt_buckets(
            empty_i, empty_f, empty_f, empty_f, empty_f, empty_f, empty_f, nsteps=51
        )
        self.assertEqual(len(info_empty["buckets"]), 0)
        self.assertEqual(len(info_empty["order"]), 0)
        self.assertEqual(_extract_bucket_counts(info_empty), [0] * 8)

        cp, S, K, r, T, sig, q = self.chains["hdiv"]
        info = v12.inspect_lpt_buckets(cp, S, K, r, T, sig, q, nsteps=51)
        buckets = np.asarray(info["buckets"], dtype=np.uint8)
        order = np.asarray(info["order"], dtype=np.int64)
        counts = _extract_bucket_counts(info)
        self.assertEqual(len(buckets), 8169)
        self.assertEqual(len(order), 8169)
        self.assertEqual(sum(counts), 8169)
        self.assertGreater(counts[6], 0, "Expected non-straddling high-div calls in Bucket 6")
        ordered_b = buckets[order]
        self.assertTrue(np.all(ordered_b[:-1] >= ordered_b[1:]))


class TestEdgeCasesAndValidation(unittest.TestCase):
    """Verify edge cases, numerical guards, input validation, and OMP_NUM_THREADS startup respect."""

    @classmethod
    def setUpClass(cls):
        cls.chains = _load_chains()

    def test_empty_single_scalar_broadcast_and_strided_views(self):
        empty_i = np.empty(0, dtype=np.int8)
        empty_f = np.empty(0, dtype=np.float64)
        for fn in (v12.price_batch_hybrid_lr, v12.price_batch_hybrid_lr_richardson):
            out = fn(empty_i, empty_f, empty_f, empty_f, empty_f, empty_f, empty_f, nsteps=51)
            self.assertEqual(out.shape, (0,))
            self.assertEqual(out.dtype, np.float64)

        # Single row (n=1)
        p1 = v12.price_batch_hybrid_lr(
            np.array([-1], dtype=np.int8),
            np.array([100.0]), np.array([105.0]), np.array([0.045]),
            np.array([0.5]), np.array([0.25]), np.array([0.013]), nsteps=51,
        )
        p1_single = v12.price_single_hybrid_lr(-1, 100.0, 105.0, 0.045, 0.5, 0.25, 0.013, nsteps=51)
        self.assertEqual(p1.shape, (1,))
        self.assertEqual(float(p1[0]), p1_single)

        # Scalar broadcasting
        Ks = np.array([90.0, 100.0, 110.0], dtype=np.float64)
        p_bcast = v12.price_batch_hybrid_lr_richardson(
            1, 100.0, Ks, 0.045, 0.5, 0.25, 0.013, nsteps=51
        )
        p_full = v12.price_batch_hybrid_lr_richardson(
            np.ones(3, dtype=np.int8),
            np.full(3, 100.0), Ks, np.full(3, 0.045),
            np.full(3, 0.5), np.full(3, 0.25), np.full(3, 0.013), nsteps=51,
        )
        self.assertTrue(np.array_equal(p_bcast, p_full))

        # Non-contiguous strided slices (::2)
        cp, S, K, r, T, sig, q = self.chains["strat"]
        p_strided = v12.price_batch_hybrid_lr_richardson(
            cp[::2], S[::2], K[::2], r[::2], T[::2], sig[::2], q[::2], nsteps=51
        )
        p_contig = v12.price_batch_hybrid_lr_richardson(
            np.ascontiguousarray(cp[::2]),
            np.ascontiguousarray(S[::2]),
            np.ascontiguousarray(K[::2]),
            np.ascontiguousarray(r[::2]),
            np.ascontiguousarray(T[::2]),
            np.ascontiguousarray(sig[::2]),
            np.ascontiguousarray(q[::2]),
            nsteps=51,
        )
        self.assertTrue(np.array_equal(p_strided, p_contig))

    def test_degenerate_t_zero_and_sigma_zero_including_interior_optimum(self):
        # Includes American interior optimum t* = ln((r*K)/(q*S)) / (r - q) in (0, T):
        #   Put:  S=80, K=100, r=0.02, q=0.08, T=20.0 -> t* = 19.3858, f(t*) > max(f(0), f(T))
        #   Call: S=100, K=80, r=0.08, q=0.02, T=20.0 -> t* = 19.3858, f(t*) > max(f(0), f(T))
        cp = np.array([1, -1, 1, -1, -1, 1], dtype=np.int8)
        S = np.array([110.0, 90.0, 100.0, 100.0, 80.0, 100.0], dtype=np.float64)
        K = np.array([100.0, 100.0, 100.0, 100.0, 100.0, 80.0], dtype=np.float64)
        r = np.array([0.05, 0.05, 0.05, 0.05, 0.02, 0.08], dtype=np.float64)
        T = np.array([0.0, 0.0, 1.0, 1.0, 20.0, 20.0], dtype=np.float64)
        sig = np.array([0.2, 0.2, 0.0, 0.0, 0.0, 0.0], dtype=np.float64)
        q = np.array([0.01, 0.01, 0.01, 0.01, 0.08, 0.02], dtype=np.float64)

        for exercise in ("american", "european"):
            for fn_v12, fn_v09 in (
                (v12.price_batch_hybrid_lr, v09.price_batch_parallel_lr),
                (v12.price_batch_hybrid_lr_richardson, v09.price_batch_parallel_lr_richardson),
            ):
                p_v12 = fn_v12(cp, S, K, r, T, sig, q, nsteps=51, exercise=exercise)
                p_v09 = fn_v09(
                    cp, S, K, r, T, sig, q, nsteps=51, exercise=exercise, parallel=False
                )
                np.testing.assert_allclose(p_v12, p_v09, rtol=1e-14, atol=1e-14)

        # Verify American interior optimum strictly beats endpoint payoffs
        p_am = v12.price_batch_hybrid_lr(cp, S, K, r, T, sig, q, nsteps=51, exercise="american")
        t_star_put = math.log((0.02 * 100.0) / (0.08 * 80.0)) / (0.02 - 0.08)
        expected_put = 100.0 * math.exp(-0.02 * t_star_put) - 80.0 * math.exp(-0.08 * t_star_put)
        fT_put = 100.0 * math.exp(-0.02 * 20.0) - 80.0 * math.exp(-0.08 * 20.0)
        self.assertGreater(expected_put, fT_put)
        self.assertAlmostEqual(float(p_am[4]), expected_put, places=12)

        t_star_call = math.log((0.08 * 80.0) / (0.02 * 100.0)) / (0.08 - 0.02)
        expected_call = 100.0 * math.exp(-0.02 * t_star_call) - 80.0 * math.exp(-0.08 * t_star_call)
        self.assertAlmostEqual(float(p_am[5]), expected_call, places=12)

    def test_rates_dividends_extreme_sigma_log_space_and_overflow(self):
        # Edge parameter regimes: r==0, r<0, q<0, tiny-rate ULP guard, extreme SPY sigma,
        # tiny SPY sigma, deep ITM (idx=8167), verified finite log-space fallbacks
        base_df = self.chains["base_df"]
        row_8167 = base_df.iloc[8167]

        cases = [
            (-1, 100.0, 100.0, 0.0, 0.5, 0.2, 0.02),
            (1, 100.0, 100.0, -0.02, 0.5, 0.2, 0.01),
            (-1, 100.0, 100.0, -0.02, 0.5, 0.2, 0.01),
            (1, 100.0, 100.0, 0.05, 0.5, 0.2, -0.02),
            (-1, 100.0, 100.0, 0.05, 0.5, 0.2, -0.02),
            (-1, 100.0, 100.0, 1e-13, 0.5, 0.2, 0.01),
            (1, 100.0, 100.0, 0.05, 0.5, 0.2, 1e-13),
            (-1, 100.0, 100.0, 0.045, 0.5, 3.29285, 0.013),
            (1, 685.0, 500.0, 0.045, 0.5, 0.01488, 0.05),
            (
                1 if row_8167["option_type"] == "call" else -1,
                float(row_8167["S"]),
                float(row_8167["K"]),
                float(row_8167["r"]),
                float(row_8167["T"]),
                float(row_8167["sigma"]),
                float(row_8167["q"]),
            ),
            # Verified finite log-space fallback contracts (N=101 and N=201)
            (-1, 100.0, 100.0, 0.05, 5.0, 18.0, 0.0),
            (-1, 100.0, 100.0, 0.05, 1.0, 35.0, 0.0),
        ]
        cp = np.array([c[0] for c in cases], dtype=np.int8)
        S = np.array([c[1] for c in cases], dtype=np.float64)
        K = np.array([c[2] for c in cases], dtype=np.float64)
        r = np.array([c[3] for c in cases], dtype=np.float64)
        T = np.array([c[4] for c in cases], dtype=np.float64)
        sig = np.array([c[5] for c in cases], dtype=np.float64)
        q = np.array([c[6] for c in cases], dtype=np.float64)

        for nsteps in (101, 201):
            for fn_v12, fn_v09 in (
                (v12.price_batch_hybrid_lr, v09.price_batch_parallel_lr),
                (v12.price_batch_hybrid_lr_richardson, v09.price_batch_parallel_lr_richardson),
            ):
                p_v12 = fn_v12(cp, S, K, r, T, sig, q, nsteps=nsteps)
                p_v09 = fn_v09(cp, S, K, r, T, sig, q, nsteps=nsteps, parallel=False)
                self.assertTrue(np.all(np.isfinite(p_v12)), f"Non-finite in {fn_v12.__name__} N={nsteps}")
                max_diff = float(np.max(np.abs(p_v12 - p_v09)))
                self.assertLessEqual(max_diff, 1e-11)

        # True spot overflow (max_log_s > 700.0) -> NaN
        for fn_v12, fn_v09 in (
            (v12.price_batch_hybrid_lr, v09.price_batch_parallel_lr),
            (v12.price_batch_hybrid_lr_richardson, v09.price_batch_parallel_lr_richardson),
        ):
            p_ov_v12 = fn_v12(
                np.array([-1], dtype=np.int8),
                np.array([100.0]), np.array([100.0]), np.array([0.05]),
                np.array([5.0]), np.array([50.0]), np.array([0.0]), nsteps=101,
            )
            p_ov_v09 = fn_v09(
                np.array([-1], dtype=np.int8),
                np.array([100.0]), np.array([100.0]), np.array([0.05]),
                np.array([5.0]), np.array([50.0]), np.array([0.0]), nsteps=101,
                parallel=False,
            )
            self.assertTrue(math.isnan(float(p_ov_v12[0])))
            self.assertTrue(math.isnan(float(p_ov_v09[0])))

    def test_nan_and_inf_propagation_without_poisoning_neighbors(self):
        # Build a batch with valid rows interleaved with every invalid/NaN/Inf input condition
        n_base = 16
        cp = np.array([1, -1] * (n_base // 2), dtype=np.int8)
        S = np.full(n_base, 100.0, dtype=np.float64)
        K = np.full(n_base, 100.0, dtype=np.float64)
        r = np.full(n_base, 0.045, dtype=np.float64)
        T = np.full(n_base, 0.5, dtype=np.float64)
        sig = np.full(n_base, 0.25, dtype=np.float64)
        q = np.full(n_base, 0.013, dtype=np.float64)

        # Inject invalid values at odd/specific indices, keeping even neighbors valid
        S[1] = np.nan
        K[3] = np.nan
        r[5] = np.nan
        T[7] = np.nan
        sig[9] = np.nan
        q[11] = np.nan
        S[12] = np.inf
        K[13] = -np.inf
        T[14] = -0.1
        sig[15] = -0.2
        invalid_base = np.zeros(n_base, dtype=bool)
        invalid_base[[1, 3, 5, 7, 9, 11, 12, 13, 14, 15]] = True

        # Tile 16x (256 rows * 51^2 > 65,536) to test both serial and parallel + LPT paths
        for reps, parallel in ((1, False), (16, True)):
            cp_r = np.tile(cp, reps)
            S_r = np.tile(S, reps)
            K_r = np.tile(K, reps)
            r_r = np.tile(r, reps)
            T_r = np.tile(T, reps)
            sig_r = np.tile(sig, reps)
            q_r = np.tile(q, reps)
            inv_mask = np.tile(invalid_base, reps)

            for fn_v12, fn_v09 in (
                (v12.price_batch_hybrid_lr, v09.price_batch_parallel_lr),
                (v12.price_batch_hybrid_lr_richardson, v09.price_batch_parallel_lr_richardson),
            ):
                p_v12 = fn_v12(
                    cp_r, S_r, K_r, r_r, T_r, sig_r, q_r,
                    nsteps=51, parallel=parallel, num_threads=8, use_lpt=True,
                )
                p_v09 = fn_v09(
                    cp_r, S_r, K_r, r_r, T_r, sig_r, q_r,
                    nsteps=51, parallel=False,
                )
                np.testing.assert_array_equal(np.isnan(p_v12), inv_mask)
                self.assertTrue(np.all(np.isfinite(p_v12[~inv_mask])))
                max_diff = float(np.max(np.abs(p_v12[~inv_mask] - p_v09[~inv_mask])))
                self.assertLessEqual(max_diff, 1e-11)

    def test_validation_errors(self):
        cp = np.array([1, -1], dtype=np.int8)
        S = np.array([100.0, 100.0])
        K = np.array([100.0, 100.0])
        r = np.array([0.05, 0.05])
        T = np.array([0.5, 0.5])
        sig = np.array([0.2, 0.2])
        q = np.array([0.01, 0.01])

        # Even / invalid nsteps
        for bad_n in (0, -1, 2, 50):
            with self.assertRaises(ValueError):
                v12.price_batch_hybrid_lr(cp, S, K, r, T, sig, q, nsteps=bad_n)
            with self.assertRaises(ValueError):
                v12.price_single_hybrid_lr(1, 100.0, 100.0, 0.05, 0.5, 0.2, 0.01, nsteps=bad_n)
            with self.assertRaises(ValueError):
                v12.count_lr_fallbacks(cp, S, K, r, T, sig, q, nsteps=bad_n)
            with self.assertRaises(ValueError):
                v12.inspect_lpt_buckets(cp, S, K, r, T, sig, q, nsteps=bad_n)

        # Richardson requires odd nsteps >= 3
        for bad_n in (0, 1, 2, 50):
            with self.assertRaises(ValueError):
                v12.price_batch_hybrid_lr_richardson(cp, S, K, r, T, sig, q, nsteps=bad_n)

        # Invalid exercise
        with self.assertRaises(ValueError):
            v12.price_batch_hybrid_lr(cp, S, K, r, T, sig, q, exercise="bermudan")
        with self.assertRaises(ValueError):
            v12.price_batch_hybrid_lr_richardson(cp, S, K, r, T, sig, q, exercise="bermudan")
        with self.assertRaises(ValueError):
            v12.price_single_hybrid_lr(1, 100.0, 100.0, 0.05, 0.5, 0.2, exercise="bermudan")
        with self.assertRaises(ValueError):
            v12.inspect_lpt_buckets(cp, S, K, r, T, sig, q, exercise="bermudan")

        # Invalid schedule
        with self.assertRaises(ValueError):
            v12.price_batch_hybrid_lr(cp, S, K, r, T, sig, q, schedule="auto")
        with self.assertRaises(ValueError):
            v12.price_batch_hybrid_lr_richardson(cp, S, K, r, T, sig, q, schedule="runtime")

        # Invalid chunk_size <= 0
        for bad_cs in (0, -1, -16):
            with self.assertRaises(ValueError):
                v12.price_batch_hybrid_lr(cp, S, K, r, T, sig, q, chunk_size=bad_cs)
            with self.assertRaises(ValueError):
                v12.price_batch_hybrid_lr_richardson(cp, S, K, r, T, sig, q, chunk_size=bad_cs)

        # Invalid num_threads < 0
        with self.assertRaises(ValueError):
            v12.price_batch_hybrid_lr(cp, S, K, r, T, sig, q, num_threads=-1)
        with self.assertRaises(ValueError):
            v12.price_batch_hybrid_lr_richardson(cp, S, K, r, T, sig, q, num_threads=-1)
        with self.assertRaises(ValueError):
            v12.probe_mxcsr_lifecycle(num_threads=-1)

        # Invalid callput (bool, 0, 2)
        with self.assertRaises(ValueError):
            v12.price_batch_hybrid_lr(np.array([True, False]), S, K, r, T, sig, q)
        with self.assertRaises(ValueError):
            v12.price_batch_hybrid_lr(np.array([0, 1], dtype=np.int8), S, K, r, T, sig, q)
        with self.assertRaises(ValueError):
            v12.price_batch_hybrid_lr(np.array([2, -1], dtype=np.int8), S, K, r, T, sig, q)
        with self.assertRaises(ValueError):
            v12.price_single_hybrid_lr(0, 100.0, 100.0, 0.05, 0.5, 0.2)

        # 2D input and mismatched lengths
        with self.assertRaises(ValueError):
            v12.price_batch_hybrid_lr(cp, np.ones((2, 2)), K, r, T, sig, q)
        with self.assertRaises(ValueError):
            v12.price_batch_hybrid_lr(cp, np.array([100.0, 100.0, 100.0]), K, r, T, sig, q)
        with self.assertRaises(ValueError):
            v12.price_batch_hybrid_lr(np.empty(0, dtype=np.int8), S, K, r, T, sig, q)

    def test_omp_num_threads_startup_respect_fresh_subprocesses(self):
        script = (
            "import json, sys; "
            f"sys.path.insert(0, {str(ROOT / 'engines')!r}); "
            f"sys.path.insert(0, {str(ROOT)!r}); "
            "import v12_lr_hybrid_ftz_fma as v12; "
            "info = v12.v12_runtime_info(); "
            "probe = v12.probe_mxcsr_lifecycle(num_threads=0, use_ftz_daz=True); "
            "print(json.dumps({'info': info, 'probe': probe}))"
        )

        def _run_child(omp_env_val):
            env = os.environ.copy()
            if omp_env_val is None:
                env.pop("OMP_NUM_THREADS", None)
            else:
                env["OMP_NUM_THREADS"] = omp_env_val
            proc = subprocess.run(
                [sys.executable, "-c", script],
                env=env,
                capture_output=True,
                text=True,
                check=True,
            )
            return json.loads(proc.stdout.strip().splitlines()[-1])

        # 1. Explicit positive OMP_NUM_THREADS="8"
        res_8 = _run_child("8")
        self.assertEqual(res_8["info"]["omp_num_threads_env"], "8")
        self.assertEqual(res_8["info"]["default_hybrid_threads"], 8)
        self.assertEqual(res_8["probe"]["actual_threads"], 8)

        # 2. Nested OpenMP syntax OMP_NUM_THREADS="6,2"
        res_nested = _run_child("6,2")
        self.assertEqual(res_nested["info"]["default_hybrid_threads"], 6)
        self.assertEqual(res_nested["probe"]["actual_threads"], 6)

        # 3. Unset, empty, whitespace-only, and invalid values must trigger the hybrid cap
        for env_val in (None, "", "   ", "invalid"):
            res = _run_child(env_val)
            max_t = res["info"]["omp_max_threads"]
            expected_cap = 14 if max_t >= 18 else max_t
            self.assertEqual(
                res["info"]["default_hybrid_threads"],
                expected_cap,
                f"OMP_NUM_THREADS={env_val!r} failed hybrid cap: {res['info']}",
            )
            self.assertEqual(
                res["probe"]["actual_threads"],
                expected_cap,
                f"OMP_NUM_THREADS={env_val!r} probe threads mismatch: {res['probe']}",
            )
            if env_val is None:
                self.assertIsNone(res["info"]["omp_num_threads_env"])


if __name__ == "__main__":
    unittest.main()
