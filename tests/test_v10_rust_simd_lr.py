"""Parity and edge-case test suite for v10_rust_simd_lr vs Cython v09_batch_parallel_lr."""

from pathlib import Path
import sys
import unittest
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
PROC_DIR = ROOT.parent / "data" / "processed"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'engines'))

import v09_batch_parallel_lr as v09  # noqa: E402
import v10_rust_simd_lr as v10  # noqa: E402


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


class TestV10RustSimdLR(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.datasets = {
            "benchmark_chain": _load_dataset("benchmark_chain"),
            "benchmark_chain_high_div": _load_dataset("benchmark_chain_high_div"),
            "stratified_100_high_div": _load_dataset("stratified_100_high_div"),
        }

    def test_avx2_fma_detected(self):
        self.assertTrue(v10.has_avx2_fma())

    def test_full_chain_parity_plain_and_richardson(self):
        for ds_name in ("benchmark_chain", "benchmark_chain_high_div"):
            cp, S, K, r, T, sigma, q = self.datasets[ds_name]
            for nsteps in (31, 101, 201):
                for exercise in ("american", "european"):
                    with self.subTest(ds=ds_name, nsteps=nsteps, exercise=exercise):
                        ref_lr = v09.price_batch_parallel_lr(
                            cp, S, K, r, T, sigma, q, nsteps=nsteps, exercise=exercise,
                            use_bbs=False, use_boundary=True, parallel=True, num_threads=8,
                        )
                        got_lr = v10.price_batch_rust_simd_lr(
                            cp, S, K, r, T, sigma, q, nsteps=nsteps, exercise=exercise,
                            use_boundary=True, parallel=True, num_threads=8,
                        )
                        max_diff_lr = float(np.max(np.abs(got_lr - ref_lr)))
                        self.assertLess(
                            max_diff_lr,
                            1e-11,
                            f"{ds_name} N={nsteps} {exercise} plain LR diff={max_diff_lr}",
                        )

                        ref_rich = v09.price_batch_parallel_lr_richardson(
                            cp, S, K, r, T, sigma, q, nsteps=nsteps, exercise=exercise,
                            use_boundary=True, parallel=True, num_threads=8,
                        )
                        got_rich = v10.price_batch_rust_simd_lr_richardson(
                            cp, S, K, r, T, sigma, q, nsteps=nsteps, exercise=exercise,
                            use_boundary=True, parallel=True, num_threads=8,
                        )
                        max_diff_rich = float(np.max(np.abs(got_rich - ref_rich)))
                        self.assertLess(
                            max_diff_rich,
                            1e-11,
                            f"{ds_name} N={nsteps} {exercise} LR+Rich diff={max_diff_rich}",
                        )

    def test_shuffled_divergent_4wide_packs(self):
        """Shuffling rows forces every 4-wide SIMD pack to hold wildly different strikes/maturities."""
        rng = np.random.default_rng(42)
        for ds_name in ("benchmark_chain", "benchmark_chain_high_div"):
            cp, S, K, r, T, sigma, q = self.datasets[ds_name]
            perm = rng.permutation(len(S))
            cp_s, S_s, K_s, r_s, T_s, sig_s, q_s = (
                cp[perm], S[perm], K[perm], r[perm], T[perm], sigma[perm], q[perm]
            )
            with self.subTest(ds=ds_name):
                ref = v09.price_batch_parallel_lr_richardson(
                    cp_s, S_s, K_s, r_s, T_s, sig_s, q_s, nsteps=101, exercise="american",
                    use_boundary=True, parallel=True, num_threads=8,
                )
                got = v10.price_batch_rust_simd_lr_richardson(
                    cp_s, S_s, K_s, r_s, T_s, sig_s, q_s, nsteps=101, exercise="american",
                    use_boundary=True, parallel=True, num_threads=8,
                )
                max_diff = float(np.max(np.abs(got - ref)))
                self.assertLess(max_diff, 1e-11, f"Shuffled {ds_name} max diff={max_diff}")

    def test_unpruned_parity_and_pruned_self_parity(self):
        cp, S, K, r, T, sigma, q = self.datasets["benchmark_chain_high_div"]
        pruned = v10.price_batch_rust_simd_lr_richardson(
            cp, S, K, r, T, sigma, q, nsteps=101, exercise="american",
            use_boundary=True, parallel=True, num_threads=8,
        )
        unpruned = v10.price_batch_rust_simd_lr_richardson(
            cp, S, K, r, T, sigma, q, nsteps=101, exercise="american",
            use_boundary=False, parallel=True, num_threads=8,
        )
        self.assertLess(float(np.max(np.abs(pruned - unpruned))), 1e-11)

    def test_thread_count_invariance(self):
        cp, S, K, r, T, sigma, q = self.datasets["benchmark_chain_high_div"]
        p1 = v10.price_batch_rust_simd_lr_richardson(
            cp, S, K, r, T, sigma, q, nsteps=51, exercise="american",
            parallel=False, num_threads=1,
        )
        for nt in (1, 2, 4, 8, 12):
            with self.subTest(num_threads=nt):
                pt = v10.price_batch_rust_simd_lr_richardson(
                    cp, S, K, r, T, sigma, q, nsteps=51, exercise="american",
                    parallel=True, num_threads=nt,
                )
                np.testing.assert_array_equal(p1, pt)

    def test_small_and_remainder_batch_sizes(self):
        cp, S, K, r, T, sigma, q = self.datasets["stratified_100_high_div"]
        for n_len in (0, 1, 2, 3, 4, 5, 7, 13):
            with self.subTest(n_len=n_len):
                ref = v09.price_batch_parallel_lr_richardson(
                    cp[:n_len], S[:n_len], K[:n_len], r[:n_len], T[:n_len],
                    sigma[:n_len], q[:n_len], nsteps=51, exercise="american",
                    parallel=True, num_threads=4,
                )
                got = v10.price_batch_rust_simd_lr_richardson(
                    cp[:n_len], S[:n_len], K[:n_len], r[:n_len], T[:n_len],
                    sigma[:n_len], q[:n_len], nsteps=51, exercise="american",
                    parallel=True, num_threads=4,
                )
                if n_len == 0:
                    self.assertEqual(got.shape, (0,))
                else:
                    self.assertLess(float(np.max(np.abs(got - ref))), 1e-11)

    def test_degenerate_merton_tiny_rate_and_nan_edges(self):
        cp = np.array([1, -1, 1, -1, 1, -1, 1, -1, 1, -1], dtype=np.int8)
        S = np.array([100.0, 100.0, 100.0, 100.0, 100.0, 100.0, 100.0, 100.0, np.nan, 100.0])
        K = np.array([95.0, 105.0, 95.0, 105.0, 100.0, 100.0, 100.0, 100.0, 100.0, -5.0])
        r = np.array([0.05, 0.05, 0.05, 0.05, 0.05, 0.0, 1e-16, 1e-16, 0.05, 0.05])
        T = np.array([0.0, 0.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0])
        sigma = np.array([0.2, 0.2, 0.0, 0.0, 0.2, 0.2, 0.2, 0.2, 0.2, 0.2])
        q = np.array([0.02, 0.02, 0.08, 0.02, 0.0, 0.05, 1e-16, 1e-16, 0.02, 0.02])

        ref = v09.price_batch_parallel_lr_richardson(cp, S, K, r, T, sigma, q, nsteps=51)
        got = v10.price_batch_rust_simd_lr_richardson(cp, S, K, r, T, sigma, q, nsteps=51)

        self.assertTrue(np.isnan(got[8]) and np.isnan(ref[8]))
        self.assertTrue(np.isnan(got[9]) and np.isnan(ref[9]))
        self.assertLess(float(np.max(np.abs(got[:8] - ref[:8]))), 1e-11)

    def test_input_validation_errors(self):
        with self.assertRaises(ValueError):
            v10.price_batch_rust_simd_lr(1, 100.0, 100.0, 0.05, 1.0, 0.2, 0.01, nsteps=50)
        with self.assertRaises(ValueError):
            v10.price_batch_rust_simd_lr_richardson(1, 100.0, 100.0, 0.05, 1.0, 0.2, 0.01, nsteps=1)
        with self.assertRaises(ValueError):
            v10.price_batch_rust_simd_lr(
                np.array([257], dtype=np.int64),
                np.array([100.0]), np.array([100.0]), np.array([0.05]),
                np.array([1.0]), np.array([0.2]), np.array([0.01]),
                nsteps=51,
            )
        with self.assertRaises(ValueError):
            v10.price_batch_rust_simd_lr(
                np.array([True]),
                np.array([100.0]), np.array([100.0]), np.array([0.05]),
                np.array([1.0]), np.array([0.2]), np.array([0.01]),
                nsteps=51,
            )
        with self.assertRaises(ValueError):
            v10.price_batch_rust_simd_lr(
                np.array([0], dtype=np.int8),
                np.array([100.0]), np.array([100.0]), np.array([0.05]),
                np.array([1.0]), np.array([0.2]), np.array([0.01]),
                nsteps=51,
            )


if __name__ == "__main__":
    unittest.main(verbosity=2)
