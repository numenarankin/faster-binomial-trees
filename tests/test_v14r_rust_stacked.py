"""Parity and edge-case unittest suite for v14r_rust_stacked_lr vs Cython v14_lr_stacked_all."""

from pathlib import Path
import sys
import unittest
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
PROC_DIR = ROOT.parent / "data" / "processed"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'engines'))

import v14_lr_stacked_all as v14  # noqa: E402
import v14r_rust_stacked_lr as v14r  # noqa: E402


def _load_dataset(name: str):
    df = pd.read_parquet(PROC_DIR / f"{name}.parquet")
    cp = np.where(df["option_type"].to_numpy() == "call", 1, -1).astype(np.int64)
    S = np.ascontiguousarray(df["S"].to_numpy(dtype=np.float64))
    K = np.ascontiguousarray(df["K"].to_numpy(dtype=np.float64))
    r = np.ascontiguousarray(df["r"].to_numpy(dtype=np.float64))
    T = np.ascontiguousarray(df["T"].to_numpy(dtype=np.float64))
    sigma = np.ascontiguousarray(df["sigma"].to_numpy(dtype=np.float64))
    q = np.ascontiguousarray(df["q"].to_numpy(dtype=np.float64))
    return cp, S, K, r, T, sigma, q


class TestV14RRustStackedLR(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.datasets = {
            "benchmark_chain": _load_dataset("benchmark_chain"),
            "benchmark_chain_high_div": _load_dataset("benchmark_chain_high_div"),
            "stratified_100_high_div": _load_dataset("stratified_100_high_div"),
        }

    def test_runtime_info_and_mxcsr_preserved(self):
        info_before = v14r.v14r_runtime_info()
        self.assertTrue(info_before["has_avx2_fma"])
        cp, S, K, r, T, sigma, q = self.datasets["benchmark_chain"]
        _ = v14r.price_batch_rust_stacked_lr_richardson(
            cp, S, K, r, T, sigma, q, tol=1e-3, num_threads=14, use_ftz_daz=True
        )
        info_after = v14r.v14r_runtime_info()
        self.assertEqual(info_before["host_mxcsr"], info_after["host_mxcsr"])
        # Confirm host NumPy subnormals remain intact after FTZ/DAZ region exits.
        tiny = np.array([1e-315], dtype=np.float64)
        self.assertGreater(float((tiny * 1.0)[0]), 0.0)

    def test_adaptive_parity_vs_cython_v14(self):
        for ds_name in ("benchmark_chain", "benchmark_chain_high_div"):
            cp, S, K, r, T, sigma, q = self.datasets[ds_name]
            for tol in (1e-2, 1e-3, 1e-4):
                with self.subTest(ds=ds_name, tol=tol):
                    # Exact untruncated parity (< 1e-11)
                    ref_exact = v14.price_batch_stacked_lr_richardson(
                        cp, S, K, r, T, sigma, q, tol=tol, use_adaptive=True,
                        use_truncation=False, num_threads=8,
                    )
                    got_exact = v14r.price_batch_rust_stacked_lr_richardson(
                        cp, S, K, r, T, sigma, q, tol=tol, use_adaptive=True,
                        use_truncation=False, num_threads=8,
                    )
                    max_diff_exact = float(np.max(np.abs(got_exact - ref_exact)))
                    self.assertLess(max_diff_exact, 1e-10, f"{ds_name} exact tol={tol} diff={max_diff_exact}")

                    # Default mode (Rust evaluates exact untruncated 4-wide AVX2 on N <= 255,
                    # Chen-Joshi OTM truncation on N > 255; diff vs Cython v14 is <= O(1e-7)
                    # Chen-Joshi truncation tolerance, strictly closer to exact tree).
                    ref, ref_st = v14.price_batch_stacked_lr_richardson(
                        cp, S, K, r, T, sigma, q, tol=tol, use_adaptive=True,
                        num_threads=8, return_stats=True,
                    )
                    got, got_st = v14r.price_batch_rust_stacked_lr_richardson(
                        cp, S, K, r, T, sigma, q, tol=tol, use_adaptive=True,
                        num_threads=8, return_stats=True,
                    )
                    max_diff = float(np.max(np.abs(got - ref)))
                    self.assertLess(max_diff, 5e-7, f"{ds_name} tol={tol} diff={max_diff}")
                    ref_mean_n = float(np.mean(ref_st["n_used"]))
                    self.assertAlmostEqual(got_st["mean_n"], ref_mean_n, delta=0.1)

    def test_fixed_n_parity_vs_cython_v14(self):
        for ds_name in ("benchmark_chain", "benchmark_chain_high_div"):
            cp, S, K, r, T, sigma, q = self.datasets[ds_name]
            for nsteps in (31, 101, 201, 501):
                for exercise in ("american", "european"):
                    with self.subTest(ds=ds_name, nsteps=nsteps, exercise=exercise):
                        ref_exact = v14.price_batch_stacked_lr_richardson(
                            cp, S, K, r, T, sigma, q, nsteps=nsteps, exercise=exercise,
                            use_adaptive=False, use_truncation=False, num_threads=8,
                        )
                        got_exact = v14r.price_batch_rust_stacked_lr_richardson(
                            cp, S, K, r, T, sigma, q, nsteps=nsteps, exercise=exercise,
                            use_adaptive=False, use_truncation=False, num_threads=8,
                        )
                        max_diff = float(np.max(np.abs(got_exact - ref_exact)))
                        self.assertLess(
                            max_diff, 1e-10, f"{ds_name} N={nsteps} {exercise} diff={max_diff}"
                        )

    def test_fuse_k_and_truncation_ablations(self):
        cp, S, K, r, T, sigma, q = self.datasets["stratified_100_high_div"]
        for fuse_k in (1, 2, 3, 4):
            for use_trunc in (False, True):
                with self.subTest(fuse_k=fuse_k, use_trunc=use_trunc):
                    ref = v14.price_batch_stacked_lr_richardson(
                        cp, S, K, r, T, sigma, q, nsteps=101,
                        use_adaptive=False, use_truncation=use_trunc, fuse_k=fuse_k,
                        num_threads=4,
                    )
                    got = v14r.price_batch_rust_stacked_lr_richardson(
                        cp, S, K, r, T, sigma, q, nsteps=101,
                        use_adaptive=False, use_truncation=use_trunc, fuse_k=fuse_k,
                        num_threads=4,
                    )
                    limit = 1e-11 if not use_trunc else 5e-7
                    self.assertLess(float(np.max(np.abs(got - ref))), limit)

    def test_thread_invariance(self):
        cp, S, K, r, T, sigma, q = self.datasets["benchmark_chain_high_div"]
        p1 = v14r.price_batch_rust_stacked_lr_richardson(
            cp, S, K, r, T, sigma, q, tol=1e-3, parallel=False, num_threads=1
        )
        for nt in (1, 4, 8, 14):
            with self.subTest(num_threads=nt):
                pt = v14r.price_batch_rust_stacked_lr_richardson(
                    cp, S, K, r, T, sigma, q, tol=1e-3, parallel=True, num_threads=nt
                )
                self.assertLess(float(np.max(np.abs(p1 - pt))), 1e-12)

    def test_degenerate_and_nan_edges(self):
        cp = np.array([1, -1, 1, -1, 1, -1, 1, -1, 1, -1], dtype=np.int8)
        S = np.array([100.0, 100.0, 100.0, 100.0, 100.0, 100.0, 100.0, 100.0, np.nan, 100.0])
        K = np.array([95.0, 105.0, 95.0, 105.0, 100.0, 100.0, 100.0, 100.0, 100.0, -5.0])
        r = np.array([0.05, 0.05, 0.05, 0.05, 0.05, 0.0, 1e-16, 1e-16, 0.05, 0.05])
        T = np.array([0.0, 0.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0])
        sigma = np.array([0.2, 0.2, 0.0, 0.0, 0.2, 0.2, 0.2, 0.2, 0.2, 0.2])
        q = np.array([0.02, 0.02, 0.08, 0.02, 0.0, 0.05, 1e-16, 1e-16, 0.02, 0.02])

        ref = v14.price_batch_stacked_lr_richardson(cp, S, K, r, T, sigma, q, tol=1e-4)
        got = v14r.price_batch_rust_stacked_lr_richardson(cp, S, K, r, T, sigma, q, tol=1e-4)
        self.assertTrue(np.isnan(got[8]) and np.isnan(ref[8]))
        self.assertTrue(np.isnan(got[9]) and np.isnan(ref[9]))
        self.assertLess(float(np.max(np.abs(got[:8] - ref[:8]))), 1e-11)


if __name__ == "__main__":
    unittest.main(verbosity=2)
