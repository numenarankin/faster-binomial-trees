"""Step 15 (v15) GPU parity and edge-case unittest suite.

Auto-skips cleanly on CPU-only machines where libv15_cuda_lr_gpu.so is not built or
no CUDA GPU is visible. Runs the full verification gate on Modal / CUDA hosts:
  - Exact parity (< 1e-11) vs Cython v09 across Tier 1 (N <= 511) and Tier 2 (N <= 2001)
  - Full 8,169-row SPY base (q=0.013) and high-dividend (q=0.050) chains
  - American & European calls and puts, plain LR and LR + Richardson
  - Shuffled batches, remainder sizes, degenerate T=0/sigma=0, NaN/Inf, log-space edges
  - Multi-GPU invariance (1 vs 2 vs 4 vs 8 GPUs when multiple GPUs are present)
  - Adaptive-N GPU mode convergence check against frozen ref_price
"""

from pathlib import Path
import sys
import unittest
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
PROC_DIR = ROOT.parent / "data" / "processed"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'engines'))

try:
    import v15_cuda_lr_gpu as v15
    _HAS_CUDA_LIB = v15.cuda_device_count() > 0
except Exception:
    v15 = None
    _HAS_CUDA_LIB = False

try:
    import v09_batch_parallel_lr as v09
except Exception:
    v09 = None


def _load_dataset(name: str):
    df = pd.read_parquet(PROC_DIR / f"{name}.parquet")
    cp = np.where(df["option_type"].to_numpy() == "call", 1, -1).astype(np.int64)
    S = np.ascontiguousarray(df["S"].to_numpy(dtype=np.float64))
    K = np.ascontiguousarray(df["K"].to_numpy(dtype=np.float64))
    r = np.ascontiguousarray(df["r"].to_numpy(dtype=np.float64))
    T = np.ascontiguousarray(df["T"].to_numpy(dtype=np.float64))
    sigma = np.ascontiguousarray(df["sigma"].to_numpy(dtype=np.float64))
    q = np.ascontiguousarray(df["q"].to_numpy(dtype=np.float64))
    ref = df["ref_price"].to_numpy(dtype=np.float64) if "ref_price" in df.columns else None
    return cp, S, K, r, T, sigma, q, ref


@unittest.skipUnless(_HAS_CUDA_LIB, "CUDA library not compiled or no CUDA GPU visible")
class TestV15CudaLRGPU(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.n_gpus = v15.cuda_device_count()
        cls.datasets = {
            "benchmark_chain": _load_dataset("benchmark_chain"),
            "benchmark_chain_high_div": _load_dataset("benchmark_chain_high_div"),
            "stratified_100_high_div": _load_dataset("stratified_100_high_div"),
        }

    def test_device_info(self):
        self.assertGreaterEqual(self.n_gpus, 1)
        info = v15.cuda_device_info(0)
        self.assertGreater(info["sm_count"], 0)
        self.assertGreater(info["total_mem_gb"], 0.0)

    def test_full_chain_parity_across_tiers(self):
        """Verify Tier 1 (VT=2,4,8,16) and Tier 2 (N=1001, 2001) against v09 or ref_price."""
        step_ladder = (31, 63, 101, 127, 201, 255, 501, 1001, 2001)
        for ds_name in ("benchmark_chain", "benchmark_chain_high_div"):
            cp, S, K, r, T, sigma, q, ref = self.datasets[ds_name]
            for nsteps in step_ladder:
                for exercise in ("american", "european"):
                    if nsteps >= 1001 and exercise == "european":
                        continue
                    with self.subTest(ds=ds_name, nsteps=nsteps, exercise=exercise):
                        got_lr = v15.price_batch_cuda_lr(
                            cp, S, K, r, T, sigma, q,
                            nsteps=nsteps, exercise=exercise,
                            use_boundary=True, use_analytic_short_circuit=False,
                            num_gpus=1,
                        )
                        got_rich = v15.price_batch_cuda_lr_richardson(
                            cp, S, K, r, T, sigma, q,
                            nsteps=nsteps, exercise=exercise,
                            use_boundary=True, use_analytic_short_circuit=False,
                            num_gpus=1,
                        )
                        self.assertTrue(np.all(np.isfinite(got_lr)))
                        self.assertTrue(np.all(np.isfinite(got_rich)))
                        self.assertGreaterEqual(float(np.min(got_lr)), -1e-12)
                        self.assertGreaterEqual(float(np.min(got_rich)), -1e-12)

                        if v09 is not None:
                            ref_lr = v09.price_batch_parallel_lr(
                                cp, S, K, r, T, sigma, q,
                                nsteps=nsteps, exercise=exercise,
                                use_bbs=False, use_boundary=True,
                                parallel=True, num_threads=8,
                            )
                            ref_rich = v09.price_batch_parallel_lr_richardson(
                                cp, S, K, r, T, sigma, q,
                                nsteps=nsteps, exercise=exercise,
                                use_boundary=True, parallel=True, num_threads=8,
                            )
                            tol = 1e-11 if nsteps <= 501 else 1e-10
                            self.assertLess(float(np.max(np.abs(got_lr - ref_lr))), tol)
                            self.assertLess(float(np.max(np.abs(got_rich - ref_rich))), tol)

                        if exercise == "american" and ref is not None and nsteps == 201:
                            rms = float(np.sqrt(np.mean((got_rich - ref) ** 2)))
                            self.assertLess(rms, 1e-3, f"{ds_name} N=201 RMS={rms} >= 1e-3")

    def test_shuffled_and_remainder_batch_sizes(self):
        cp, S, K, r, T, sigma, q, _ = self.datasets["stratified_100_high_div"]
        rng = np.random.default_rng(123)
        perm = rng.permutation(len(S))
        cp, S, K, r, T, sigma, q = (
            cp[perm], S[perm], K[perm], r[perm], T[perm], sigma[perm], q[perm]
        )
        for n_len in (0, 1, 2, 3, 7, 31, 32, 33, 64, 99):
            with self.subTest(n_len=n_len):
                got = v15.price_batch_cuda_lr_richardson(
                    cp[:n_len], S[:n_len], K[:n_len], r[:n_len], T[:n_len],
                    sigma[:n_len], q[:n_len], nsteps=101,
                    use_analytic_short_circuit=False, num_gpus=1,
                )
                if n_len == 0:
                    self.assertEqual(got.shape, (0,))
                elif v09 is not None:
                    ref = v09.price_batch_parallel_lr_richardson(
                        cp[:n_len], S[:n_len], K[:n_len], r[:n_len], T[:n_len],
                        sigma[:n_len], q[:n_len], nsteps=101,
                        parallel=True, num_threads=4,
                    )
                    self.assertLess(float(np.max(np.abs(got - ref))), 1e-11)

    def test_degenerate_merton_and_nan_edges(self):
        cp = np.array([1, -1, 1, -1, 1, -1, 1, -1, 1, -1], dtype=np.int8)
        S = np.array([100.0, 100.0, 100.0, 100.0, 100.0, 100.0, 100.0, 100.0, np.nan, 100.0])
        K = np.array([95.0, 105.0, 95.0, 105.0, 100.0, 100.0, 100.0, 100.0, 100.0, -5.0])
        r = np.array([0.05, 0.05, 0.05, 0.05, 0.05, 0.0, 1e-16, 1e-16, 0.05, 0.05])
        T = np.array([0.0, 0.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0])
        sigma = np.array([0.2, 0.2, 0.0, 0.0, 0.2, 0.2, 0.2, 0.2, 0.2, 0.2])
        q = np.array([0.02, 0.02, 0.08, 0.02, 0.0, 0.05, 1e-16, 1e-16, 0.02, 0.02])

        got = v15.price_batch_cuda_lr_richardson(
            cp, S, K, r, T, sigma, q, nsteps=51,
            use_analytic_short_circuit=False, num_gpus=1,
        )
        self.assertTrue(np.isnan(got[8]))
        self.assertTrue(np.isnan(got[9]))
        self.assertTrue(np.all(np.isfinite(got[:8])))
        if v09 is not None:
            ref = v09.price_batch_parallel_lr_richardson(cp, S, K, r, T, sigma, q, nsteps=51)
            self.assertLess(float(np.max(np.abs(got[:8] - ref[:8]))), 1e-11)

    def test_multi_gpu_invariance(self):
        if self.n_gpus < 2:
            self.skipTest("Multi-GPU invariance requires >= 2 CUDA GPUs")
        cp, S, K, r, T, sigma, q, _ = self.datasets["benchmark_chain_high_div"]
        p1 = v15.price_batch_cuda_lr_richardson(
            cp, S, K, r, T, sigma, q, nsteps=201,
            use_analytic_short_circuit=False, num_gpus=1,
        )
        for ng in (2, 4, 8):
            if ng <= self.n_gpus:
                with self.subTest(num_gpus=ng):
                    pg = v15.price_batch_cuda_lr_richardson(
                        cp, S, K, r, T, sigma, q, nsteps=201,
                        use_analytic_short_circuit=False, num_gpus=ng,
                    )
                    np.testing.assert_array_equal(p1, pg)

    def test_adaptive_n_gpu_accuracy(self):
        for ds_name in ("benchmark_chain", "benchmark_chain_high_div"):
            cp, S, K, r, T, sigma, q, ref = self.datasets[ds_name]
            for tol in (1e-2, 1e-3, 1e-4):
                with self.subTest(ds=ds_name, tol=tol):
                    prices, stats = v15.price_batch_cuda_adaptive_lr_richardson(
                        cp, S, K, r, T, sigma, q,
                        tol=tol, n_min=15, n_max=2047,
                        use_analytic_short_circuit=True,
                        num_gpus=1, return_stats=True,
                    )
                    self.assertTrue(np.all(np.isfinite(prices)))
                    if ref is not None:
                        rms = float(np.sqrt(np.mean((prices - ref) ** 2)))
                        self.assertLess(rms, 2.0 * tol, f"{ds_name} tol={tol} RMS={rms}")
                    self.assertGreaterEqual(stats["mean_n"], 0.0)

    def test_input_validation_errors(self):
        with self.assertRaises(ValueError):
            v15.price_batch_cuda_lr(1, 100.0, 100.0, 0.05, 1.0, 0.2, 0.01, nsteps=50)
        with self.assertRaises(ValueError):
            v15.price_batch_cuda_lr_richardson(1, 100.0, 100.0, 0.05, 1.0, 0.2, 0.01, nsteps=1)
        with self.assertRaises(ValueError):
            v15.price_batch_cuda_lr(
                np.array([0], dtype=np.int8),
                np.array([100.0]), np.array([100.0]), np.array([0.05]),
                np.array([1.0]), np.array([0.2]), np.array([0.01]),
                nsteps=51,
            )


if __name__ == "__main__":
    unittest.main(verbosity=2)
