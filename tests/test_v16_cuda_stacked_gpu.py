"""Parity and edge-case unittest suite for v16_cuda_stacked_lr_gpu vs v14 / v14r.

Auto-skips cleanly on CPU-only hosts where `libv16_cuda_stacked_lr_gpu.so` is not built
or no CUDA device is visible. On CUDA hosts (e.g. Modal H100), validates:
  - Exact untruncated adaptive-N parity (< 1e-10 vs Cython v14 / Rust v14r)
  - Default stacked adaptive-N parity (< 5e-7 vs v14, matching mean_n and RMS)
  - Fixed-N parity across Tier 0.5 (N=15, 31), Tier 1 (N=101, 201), Tier 2 (N=501, 1001)
  - Degenerate (T=0, sigma=0, r=0, q=0) and NaN/negative edge handling
  - Multi-GPU invariance when >= 2 GPUs are visible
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
    import v16_cuda_stacked_lr_gpu as v16
    _HAS_CUDA = v16.cuda_device_count() > 0
except Exception as exc:
    v16 = None
    _HAS_CUDA = False
    _SKIP_REASON = f"v16 CUDA library unavailable on this host: {exc}"
else:
    _SKIP_REASON = "No visible CUDA GPU detected on this host"

try:
    import v14_lr_stacked_all as v14
except Exception:
    v14 = None

try:
    import v14r_rust_stacked_lr as v14r
except Exception:
    v14r = None


def _load_dataset(name: str):
    df = pd.read_parquet(PROC_DIR / f"{name}.parquet")
    cp = np.where(df["option_type"].to_numpy() == "call", 1, -1).astype(np.int8)
    S = np.ascontiguousarray(df["S"].to_numpy(dtype=np.float64))
    K = np.ascontiguousarray(df["K"].to_numpy(dtype=np.float64))
    r = np.ascontiguousarray(df["r"].to_numpy(dtype=np.float64))
    T = np.ascontiguousarray(df["T"].to_numpy(dtype=np.float64))
    sigma = np.ascontiguousarray(df["sigma"].to_numpy(dtype=np.float64))
    q = np.ascontiguousarray(df["q"].to_numpy(dtype=np.float64))
    ref = np.ascontiguousarray(df["ref_price"].to_numpy(dtype=np.float64))
    return cp, S, K, r, T, sigma, q, ref


def _cpu_ref_fn():
    if v14r is not None:
        return v14r.price_batch_rust_stacked_lr_richardson
    if v14 is not None:
        return v14.price_batch_stacked_lr_richardson
    return None


@unittest.skipUnless(_HAS_CUDA, _SKIP_REASON)
class TestV16CudaStackedGPU(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.datasets = {
            "benchmark_chain": _load_dataset("benchmark_chain"),
            "benchmark_chain_high_div": _load_dataset("benchmark_chain_high_div"),
        }
        fn = _cpu_ref_fn()
        cls.cpu_ref = staticmethod(fn) if fn is not None else None

    def test_device_info(self):
        cnt = v16.cuda_device_count()
        self.assertGreaterEqual(cnt, 1)
        info = v16.cuda_device_info(0)
        self.assertGreater(info["sm_count"], 0)
        self.assertGreater(info["total_mem_gb"], 0.0)

    def test_adaptive_parity_and_rms(self):
        for ds_name, (cp, S, K, r, T, sigma, q, ref_price) in self.datasets.items():
            for tol in (1e-2, 1e-3, 1e-4):
                with self.subTest(ds=ds_name, tol=tol):
                    gpu_out, gpu_st, kms = v16.price_batch_cuda_stacked_lr_richardson(
                        cp, S, K, r, T, sigma, q,
                        tol=tol, use_adaptive=True, num_gpus=1,
                        return_stats=True, return_kernel_ms=True,
                    )
                    self.assertGreaterEqual(kms, 0.0)
                    rms_gpu = float(np.sqrt(np.mean((gpu_out - ref_price) ** 2)))
                    self.assertLess(rms_gpu, tol * 2.0)

                    if self.cpu_ref is not None:
                        cpu_exact = self.cpu_ref(
                            cp, S, K, r, T, sigma, q,
                            tol=tol, use_adaptive=True, use_truncation=False,
                        )
                        gpu_exact = v16.price_batch_cuda_stacked_lr_richardson(
                            cp, S, K, r, T, sigma, q,
                            tol=tol, use_adaptive=True, use_truncation=False, num_gpus=1,
                        )
                        max_diff = float(np.max(np.abs(gpu_exact - cpu_exact)))
                        self.assertLess(max_diff, 1e-10, f"{ds_name} tol={tol} exact diff={max_diff}")

                        cpu_def, cpu_st = self.cpu_ref(
                            cp, S, K, r, T, sigma, q,
                            tol=tol, use_adaptive=True, return_stats=True,
                        )
                        self.assertLess(float(np.max(np.abs(gpu_out - cpu_def))), 5e-7)
                        cpu_mean_n = float(np.mean(cpu_st["n_used"]))
                        self.assertAlmostEqual(gpu_st["mean_n"], cpu_mean_n, delta=0.5)

    def test_fixed_n_all_tiers_parity(self):
        if self.cpu_ref is None:
            self.skipTest("No CPU reference (v14/v14r) available")
        cp, S, K, r, T, sigma, q, _ = self.datasets["benchmark_chain_high_div"]
        # Covers Tier 0.5 (15, 31), Tier 1 (101, 201), Tier 2 (501, 1001)
        for nsteps in (15, 31, 101, 201, 501, 1001):
            for exercise in ("american", "european"):
                with self.subTest(nsteps=nsteps, exercise=exercise):
                    cpu = self.cpu_ref(
                        cp, S, K, r, T, sigma, q,
                        nsteps=nsteps, exercise=exercise,
                        use_adaptive=False, use_truncation=False,
                    )
                    gpu = v16.price_batch_cuda_stacked_lr_richardson(
                        cp, S, K, r, T, sigma, q,
                        nsteps=nsteps, exercise=exercise,
                        use_adaptive=False, use_truncation=False, num_gpus=1,
                    )
                    max_diff = float(np.max(np.abs(gpu - cpu)))
                    tol_n = 1e-10 if nsteps <= 501 else 5e-10
                    self.assertLess(max_diff, tol_n, f"N={nsteps} {exercise} diff={max_diff}")

    def test_degenerate_and_nan_edges(self):
        cp = np.array([1, -1, 1, -1, 1, -1, 1, -1, 1, -1], dtype=np.int8)
        S = np.array([100.0, 100.0, 100.0, 100.0, 100.0, 100.0, 100.0, 100.0, np.nan, 100.0])
        K = np.array([95.0, 105.0, 95.0, 105.0, 100.0, 100.0, 100.0, 100.0, 100.0, -5.0])
        r = np.array([0.05, 0.05, 0.05, 0.05, 0.05, 0.0, 1e-16, 1e-16, 0.05, 0.05])
        T = np.array([0.0, 0.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0])
        sigma = np.array([0.2, 0.2, 0.0, 0.0, 0.2, 0.2, 0.2, 0.2, 0.2, 0.2])
        q = np.array([0.02, 0.02, 0.08, 0.02, 0.0, 0.05, 1e-16, 1e-16, 0.02, 0.02])

        got = v16.price_batch_cuda_stacked_lr_richardson(cp, S, K, r, T, sigma, q, tol=1e-4, num_gpus=1)
        self.assertTrue(np.isnan(got[8]) and np.isnan(got[9]))
        if self.cpu_ref is not None:
            ref = self.cpu_ref(cp, S, K, r, T, sigma, q, tol=1e-4)
            self.assertLess(float(np.max(np.abs(got[:8] - ref[:8]))), 1e-10)

    def test_multigpu_invariance(self):
        if v16.cuda_device_count() < 2:
            self.skipTest("Requires >= 2 GPUs for multi-GPU invariance test")
        cp, S, K, r, T, sigma, q, _ = self.datasets["benchmark_chain_high_div"]
        p1 = v16.price_batch_cuda_stacked_lr_richardson(cp, S, K, r, T, sigma, q, tol=1e-3, num_gpus=1)
        p2 = v16.price_batch_cuda_stacked_lr_richardson(cp, S, K, r, T, sigma, q, tol=1e-3, num_gpus=2)
        np.testing.assert_array_equal(p1, p2)


if __name__ == "__main__":
    unittest.main(verbosity=2)
