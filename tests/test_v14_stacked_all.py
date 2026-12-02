"""Unit tests for Step 14 (v14): Combined Stacked Engine (v10 + v11 + v12 + v13).

Covers:
  1. Build codegen (AVX2 vfmadd*pd verification), runtime info, MXCSR lifecycle,
     host NumPy subnormal preservation, and fresh-subprocess OMP_NUM_THREADS checks.
  2. Fixed-N stacked parity against v09_batch_parallel_lr (ablation ladder, exact
     zero-cone parity, OTM + K-step fusion parity, mid-superstep cone-exit stress,
     and American arbitrage lower bound).
  3. Cross-interaction verification: adaptive odd-N x OTM truncation x K-step fusion
     (coupled tolerance sweep, European high-order convergence without floor, and
     SPY Traps 1, 2, 3 regression under the full stacked engine).
  4. Bit-for-bit determinism across LPT, threads, schedules, chunk sizes, input
     permutations, FTZ/DAZ parity, LPT bucket classifier rules, and scalar parity.
  5. Extreme SPY rows, synthetic stress cases, NaN/Inf isolation, upfront input
     validation, static source hygiene (zero fmax, zero em dashes), and full
     8,169-row SPY integration gate on both base and high-dividend chains.
"""

import math
import os
from pathlib import Path
import platform
import re
import shutil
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
import v14_lr_stacked_all as v14


def _bs_price(
    callput: int, S: float, K: float, r: float, T: float, sigma: float, q: float
) -> float:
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


def _rmse(pred: np.ndarray, ref: np.ndarray) -> float:
    diff = np.asarray(pred, dtype=np.float64) - np.asarray(ref, dtype=np.float64)
    return float(np.sqrt(np.mean(diff * diff)))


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
    idx = np.asarray(indices, dtype=np.intp)
    return tuple(np.ascontiguousarray(a[idx]) for a in arrays)


def _intrinsic(cp: np.ndarray, S: np.ndarray, K: np.ndarray) -> np.ndarray:
    return np.maximum(cp.astype(np.float64) * (S - K), 0.0)


def _extract_bucket_counts(info: dict, num_buckets: int) -> list[int]:
    """Normalize inspect_lpt_buckets count representation (list, ndarray, or dict)."""
    raw = info.get("bucket_counts", info.get("counts"))
    if raw is None:
        raise AssertionError(
            f"inspect_lpt_buckets result missing bucket_counts/counts: keys={list(info)}"
        )
    if isinstance(raw, dict):
        return [int(raw.get(b, 0)) for b in range(num_buckets)]
    counts = [int(x) for x in raw]
    if len(counts) != num_buckets:
        raise AssertionError(
            f"Expected {num_buckets} bucket counts, got {len(counts)}: {counts}"
        )
    return counts


_CHAIN_CACHE: dict = {}


def _load_chains() -> dict:
    if not _CHAIN_CACHE:
        base_df = pd.read_parquet(DATA_DIR / "benchmark_chain.parquet")
        hdiv_df = pd.read_parquet(DATA_DIR / "benchmark_chain_high_div.parquet")
        strat_df = pd.read_parquet(DATA_DIR / "stratified_100_chain.parquet")
        strat_hdiv_df = pd.read_parquet(DATA_DIR / "stratified_100_high_div.parquet")
        _CHAIN_CACHE["base_df"] = base_df
        _CHAIN_CACHE["hdiv_df"] = hdiv_df
        _CHAIN_CACHE["strat_df"] = strat_df
        _CHAIN_CACHE["strat_hdiv_df"] = strat_hdiv_df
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


class TestBuildCodegenAndMXCSR(unittest.TestCase):
    """Build flags, AVX2 FMA codegen, MXCSR lifecycle, and OMP_NUM_THREADS checks."""

    @classmethod
    def setUpClass(cls):
        cls.chains = _load_chains()

    def test_runtime_info_keys_and_flags(self):
        info = v14.v14_runtime_info()
        required = {
            "has_mxcsr",
            "fp_contract_fast",
            "omp_max_threads",
            "omp_num_threads_env",
            "default_hybrid_threads",
            "host_mxcsr",
            "host_mxcsr_hex",
        }
        self.assertTrue(required.issubset(info.keys()), f"Missing keys: {required - set(info)}")
        self.assertIsInstance(info["fp_contract_fast"], bool)
        self.assertTrue(info["fp_contract_fast"])
        self.assertIsInstance(info["has_mxcsr"], bool)
        if platform.machine().lower() in ("x86_64", "amd64"):
            self.assertTrue(info["has_mxcsr"])
        self.assertGreaterEqual(int(info["omp_max_threads"]), 1)
        self.assertGreaterEqual(int(info["default_hybrid_threads"]), 1)
        self.assertIsInstance(info["host_mxcsr"], int)
        self.assertIsInstance(info["host_mxcsr_hex"], str)
        self.assertTrue(info["host_mxcsr_hex"].lower().startswith("0x"))

    def test_objdump_vfmadd_codegen_in_v14_and_absent_in_v09(self):
        if platform.machine().lower() not in ("x86_64", "amd64"):
            self.skipTest("x86_64 AVX2 FMA disassembly check only applies on x86_64")
        objdump_bin = shutil.which("objdump")
        if objdump_bin is None:
            self.skipTest("objdump not available in PATH")

        v14_so = Path(v14.__file__)
        v09_so = Path(v09.__file__)
        self.assertTrue(v14_so.exists(), f"Missing v14 extension: {v14_so}")
        self.assertTrue(v09_so.exists(), f"Missing v09 extension: {v09_so}")

        pattern = re.compile(r"\bvfmadd\d*pd\b")
        out_v14 = subprocess.run(
            [objdump_bin, "-d", str(v14_so)],
            capture_output=True,
            text=True,
            check=True,
        ).stdout
        out_v09 = subprocess.run(
            [objdump_bin, "-d", str(v09_so)],
            capture_output=True,
            text=True,
            check=True,
        ).stdout
        v14_fma_count = len(pattern.findall(out_v14))
        v09_fma_count = len(pattern.findall(out_v09))
        self.assertGreater(v14_fma_count, 0, "Expected vfmadd*pd instructions in v14 .so")
        self.assertEqual(v09_fma_count, 0, "Expected 0 vfmadd*pd instructions in v09 .so")

    def test_probe_mxcsr_lifecycle_threads_and_validation(self):
        has_mxcsr = bool(v14.v14_runtime_info()["has_mxcsr"])
        for nt in (0, 1, 4, 12, 14):
            res = v14.probe_mxcsr_lifecycle(num_threads=nt, use_ftz_daz=True)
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
            actual = int(res["actual_threads"])
            self.assertGreaterEqual(actual, 1)
            if nt > 0:
                self.assertEqual(int(res["requested_threads"]), nt)
            self.assertEqual(len(res["worker_before"]), actual)
            self.assertEqual(len(res["worker_during"]), actual)
            self.assertEqual(len(res["worker_after"]), actual)
            self.assertEqual(res["host_before"], res["host_after"])
            for t in range(actual):
                if has_mxcsr:
                    self.assertEqual(res["worker_during"][t] & 0x8040, 0x8040)
                self.assertEqual(res["worker_after"][t], res["worker_before"][t])

        res_off = v14.probe_mxcsr_lifecycle(num_threads=4, use_ftz_daz=False)
        self.assertEqual(res_off["host_before"], res_off["host_after"])
        self.assertEqual(res_off["worker_during"], res_off["worker_before"])
        self.assertEqual(res_off["worker_after"], res_off["worker_before"])

        with self.assertRaises(ValueError):
            v14.probe_mxcsr_lifecycle(num_threads=-1)

    def test_host_mxcsr_and_numpy_subnormals_preserved(self):
        mxcsr_before = v14.v14_runtime_info()["host_mxcsr"]
        cp, S, K, r, T, sig, q = self.chains["strat"]

        def _assert_intact():
            self.assertEqual(v14.v14_runtime_info()["host_mxcsr"], mxcsr_before)
            self.assertGreater(float(np.ldexp(np.float64(1.0), -1074)), 0.0)
            self.assertEqual(float(np.float64(1e-315) * np.float64(1.0)), 1e-315)

        # 1. Parallel adaptive call
        v14.price_batch_stacked_lr_richardson(
            cp, S, K, r, T, sig, q, tol=1e-4, parallel=True, use_ftz_daz=True
        )
        _assert_intact()

        # 2. Serial adaptive call
        v14.price_batch_stacked_lr_richardson(
            cp, S, K, r, T, sig, q, tol=1e-4, parallel=False, use_ftz_daz=True
        )
        _assert_intact()

        # 3. Scalar call
        v14.price_single_stacked_lr_richardson(
            int(cp[0]), float(S[0]), float(K[0]), float(r[0]),
            float(T[0]), float(sig[0]), float(q[0]),
            tol=1e-4, use_ftz_daz=True,
        )
        _assert_intact()

        # 4. Empty batch
        empty_i = np.empty(0, dtype=np.int8)
        empty_f = np.empty(0, dtype=np.float64)
        v14.price_batch_stacked_lr_richardson(
            empty_i, empty_f, empty_f, empty_f, empty_f, empty_f, empty_f,
            use_ftz_daz=True,
        )
        _assert_intact()

        # 5. Early ValueError exit
        with self.assertRaises(ValueError):
            v14.price_batch_stacked_lr_richardson(
                cp, S, K, r, T, sig, q, fuse_k=5, use_ftz_daz=True
            )
        _assert_intact()

    def test_omp_num_threads_fresh_subprocess_respect(self):
        snippet = (
            "import json, sys; "
            f"sys.path.insert(0, {str(ROOT / 'engines')!r}); "
            f"sys.path.insert(0, {str(ROOT)!r}); "
            "import v14_lr_stacked_all as v14; "
            "info = v14.v14_runtime_info(); "
            "probe = v14.probe_mxcsr_lifecycle(num_threads=0, use_ftz_daz=True); "
            "print(json.dumps({'info': info, 'actual': probe['actual_threads']}))"
        )
        base_env = os.environ.copy()

        # Explicit OMP_NUM_THREADS=8 must be honored
        env8 = dict(base_env)
        env8["OMP_NUM_THREADS"] = "8"
        proc8 = subprocess.run(
            [sys.executable, "-c", snippet],
            env=env8,
            capture_output=True,
            text=True,
            check=True,
        )
        import json

        data8 = json.loads(proc8.stdout.strip().splitlines()[-1])
        self.assertEqual(data8["info"]["default_hybrid_threads"], 8)
        self.assertEqual(data8["actual"], 8)

        # Empty and whitespace OMP_NUM_THREADS must activate the hybrid 14-thread cap on >=18 vCPUs
        for raw_val in ("", "   "):
            env_blank = dict(base_env)
            env_blank["OMP_NUM_THREADS"] = raw_val
            proc = subprocess.run(
                [sys.executable, "-c", snippet],
                env=env_blank,
                capture_output=True,
                text=True,
                check=True,
            )
            data = json.loads(proc.stdout.strip().splitlines()[-1])
            omp_max = int(data["info"]["omp_max_threads"])
            expected_cap = 14 if omp_max >= 18 else omp_max
            self.assertEqual(data["info"]["default_hybrid_threads"], expected_cap)
            self.assertEqual(data["actual"], expected_cap)


class TestFixedNStackedParityAgainstV09(unittest.TestCase):
    """Fixed-N (use_adaptive=False) ablation parity against v09_batch_parallel_lr."""

    @classmethod
    def setUpClass(cls):
        cls.chains = _load_chains()

    def test_fixed_n_baseline_parity_and_stats_schema(self):
        for key in ("strat", "strat_hdiv"):
            cp, S, K, r, T, sig, q = self.chains[key]
            n = len(S)
            for exercise in ("american", "european"):
                for nsteps in (3, 21, 51, 101, 201):
                    p_v09 = v09.price_batch_parallel_lr_richardson(
                        cp, S, K, r, T, sig, q,
                        nsteps=nsteps, exercise=exercise, num_threads=4,
                    )
                    p_v14, stats = v14.price_batch_stacked_lr_richardson(
                        cp, S, K, r, T, sig, q,
                        nsteps=nsteps,
                        exercise=exercise,
                        use_adaptive=False,
                        use_truncation=False,
                        fuse_k=1,
                        use_lpt=True,
                        use_ftz_daz=True,
                        num_threads=4,
                        return_stats=True,
                    )
                    self.assertTrue(np.all(np.isfinite(p_v14)))
                    max_diff = float(np.max(np.abs(p_v14 - p_v09)))
                    self.assertLessEqual(
                        max_diff, 1e-11,
                        f"Fixed-N parity failed ({key}, {exercise}, N={nsteps}): max_diff={max_diff}",
                    )
                    self.assertEqual(int(stats["n_pp_plateau_fallbacks"]), 0)
                    n_half = ((nsteps - 2) // 2) | 1
                    expected_work = n * (nsteps * nsteps + n_half * n_half)
                    self.assertEqual(int(stats["total_work_units"]), expected_work)
                    self.assertTrue(np.all(stats["n_used"] == nsteps))
                    self.assertTrue(np.all(stats["stop_reason"] == 7))

    def test_fixed_n_zero_cone_exact_and_fused_parity(self):
        for key in ("strat", "strat_hdiv"):
            cp, S, K, r, T, sig, q = self.chains[key]
            for nsteps in (21, 51, 101):
                for exercise in ("american", "european"):
                    # fuse_k=1: exact 0.0 bit-for-bit parity with otm_eps_mode="zero"
                    p_no_otm_k1 = v14.price_batch_stacked_lr_richardson(
                        cp, S, K, r, T, sig, q,
                        nsteps=nsteps, exercise=exercise,
                        use_adaptive=False, use_truncation=False, fuse_k=1,
                        num_threads=4,
                    )
                    p_zero_k1 = v14.price_batch_stacked_lr_richardson(
                        cp, S, K, r, T, sig, q,
                        nsteps=nsteps, exercise=exercise,
                        use_adaptive=False, use_truncation=True,
                        otm_eps_mode="zero", fuse_k=1,
                        num_threads=4,
                    )
                    self.assertEqual(
                        float(np.max(np.abs(p_zero_k1 - p_no_otm_k1))), 0.0,
                        f"Expected exact 0.0 zero-cone diff (k=1, {key}, {exercise}, N={nsteps})",
                    )

                    # fuse_k=4: exact 0.0 on European, <= 1e-11 IEEE-754 rounding on American
                    p_no_otm_k4 = v14.price_batch_stacked_lr_richardson(
                        cp, S, K, r, T, sig, q,
                        nsteps=nsteps, exercise=exercise,
                        use_adaptive=False, use_truncation=False, fuse_k=4,
                        num_threads=4,
                    )
                    p_zero_k4 = v14.price_batch_stacked_lr_richardson(
                        cp, S, K, r, T, sig, q,
                        nsteps=nsteps, exercise=exercise,
                        use_adaptive=False, use_truncation=True,
                        otm_eps_mode="zero", fuse_k=4,
                        num_threads=4,
                    )
                    diff_k4 = float(np.max(np.abs(p_zero_k4 - p_no_otm_k4)))
                    if exercise == "european":
                        self.assertEqual(
                            diff_k4, 0.0,
                            f"Expected exact 0.0 European zero-cone diff (k=4, {key}, N={nsteps})",
                        )
                    else:
                        self.assertLessEqual(
                            diff_k4, 1e-11,
                            f"American zero-cone diff (k=4, {key}, N={nsteps})={diff_k4}",
                        )

    def test_fixed_n_otm_and_fusion_parity_and_telemetry(self):
        for key, ref_key in (("strat", "strat_ref"), ("strat_hdiv", "strat_hdiv_ref")):
            cp, S, K, r, T, sig, q = self.chains[key]
            ref = self.chains[ref_key]
            for exercise in ("american", "european"):
                for nsteps in (51, 101, 201):
                    p_v09 = v09.price_batch_parallel_lr_richardson(
                        cp, S, K, r, T, sig, q,
                        nsteps=nsteps, exercise=exercise, num_threads=4,
                    )
                    tol_bound = 1e-7 if nsteps >= 201 else 1e-6
                    for fuse_k in (1, 2, 3, 4):
                        p_v14 = v14.price_batch_stacked_lr_richardson(
                            cp, S, K, r, T, sig, q,
                            nsteps=nsteps,
                            exercise=exercise,
                            use_adaptive=False,
                            use_truncation=True,
                            otm_eps_mode="inv_n2",
                            otm_eps=1e-4,
                            fuse_k=fuse_k,
                            num_threads=4,
                        )
                        self.assertTrue(np.all(np.isfinite(p_v14)))
                        max_diff = float(np.max(np.abs(p_v14 - p_v09)))
                        self.assertLessEqual(
                            max_diff, tol_bound,
                            f"OTM+K={fuse_k} diff too large ({key}, {exercise}, N={nsteps}): {max_diff}",
                        )
                        if exercise == "american":
                            rmse_diff = abs(_rmse(p_v14, ref) - _rmse(p_v09, ref))
                            self.assertLessEqual(rmse_diff, 1e-7)

            # Telemetry verification for K=4 + OTM (zone3 ON vs OFF)
            tel_on = v14.batch_stacked_telemetry(
                cp, S, K, r, T, sig, q,
                nsteps=101,
                exercise="american",
                use_adaptive=False,
                use_truncation=True,
                otm_eps_mode="inv_n2",
                otm_eps=1e-4,
                fuse_k=4,
                fuse_zone3=True,
            )
            self.assertEqual(int(tel_on["n_boundary_guard_fallbacks"]), 0)
            self.assertGreater(int(tel_on["n_supersteps_zone3"]), 0)
            self.assertGreater(float(tel_on["node_ratio_vs_v09"]), 0.0)
            self.assertLess(float(tel_on["node_ratio_vs_v09"]), 1.0)
            self.assertGreater(float(tel_on["fused_node_fraction"]), 0.0)
            self.assertLessEqual(float(tel_on["fused_node_fraction"]), 1.0)

            tel_off = v14.batch_stacked_telemetry(
                cp, S, K, r, T, sig, q,
                nsteps=101,
                exercise="american",
                use_adaptive=False,
                use_truncation=True,
                otm_eps_mode="inv_n2",
                otm_eps=1e-4,
                fuse_k=4,
                fuse_zone3=False,
            )
            self.assertEqual(int(tel_off["n_boundary_guard_fallbacks"]), 0)
            self.assertEqual(int(tel_off["n_supersteps_zone3"]), 0)

    def test_mid_superstep_cone_exit_stress_puts_and_calls(self):
        # Synthetic batch specifically targeting calls with k0 near m / m-1
        # and puts with small k0 in {0, 1, 2, 3} exiting the cone mid-superstep.
        rows = []
        # Puts (r > q) from near-ATM to moderately OTM
        for S_val in (92.0, 96.0, 100.0, 104.0, 108.0, 112.0, 118.0, 125.0):
            for T_val in (0.05, 0.25, 0.75):
                rows.append((-1, S_val, 100.0, 0.05, T_val, 0.25, 0.01))
        # High-dividend calls (q > r) from moderately OTM to near-ATM
        for S_val in (78.0, 84.0, 90.0, 95.0, 100.0, 105.0, 110.0):
            for T_val in (0.05, 0.25, 0.75):
                rows.append((1, S_val, 100.0, 0.02, T_val, 0.25, 0.08))

        cp = np.array([x[0] for x in rows], dtype=np.int8)
        S = np.array([x[1] for x in rows], dtype=np.float64)
        K = np.array([x[2] for x in rows], dtype=np.float64)
        r = np.array([x[3] for x in rows], dtype=np.float64)
        T = np.array([x[4] for x in rows], dtype=np.float64)
        sig = np.array([x[5] for x in rows], dtype=np.float64)
        q = np.array([x[6] for x in rows], dtype=np.float64)

        for nsteps in (21, 51, 101):
            p_v09 = v09.price_batch_parallel_lr_richardson(
                cp, S, K, r, T, sig, q, nsteps=nsteps, exercise="american", parallel=False
            )
            for fuse_k in (2, 3, 4):
                p_no_otm = v14.price_batch_stacked_lr_richardson(
                    cp, S, K, r, T, sig, q,
                    nsteps=nsteps, exercise="american",
                    use_adaptive=False, use_truncation=False, fuse_k=fuse_k,
                    parallel=False,
                )
                p_zero_otm = v14.price_batch_stacked_lr_richardson(
                    cp, S, K, r, T, sig, q,
                    nsteps=nsteps, exercise="american",
                    use_adaptive=False, use_truncation=True, otm_eps_mode="zero",
                    fuse_k=fuse_k, parallel=False,
                )
                self.assertTrue(np.all(np.isfinite(p_no_otm)))
                self.assertTrue(np.all(np.isfinite(p_zero_otm)))
                self.assertLessEqual(float(np.max(np.abs(p_no_otm - p_v09))), 1e-11)
                self.assertLessEqual(float(np.max(np.abs(p_zero_otm - p_v09))), 1e-11)

        tel = v14.batch_stacked_telemetry(
            cp, S, K, r, T, sig, q,
            nsteps=101, exercise="american",
            use_adaptive=False, use_truncation=True, otm_eps_mode="inv_n2",
            otm_eps=1e-4, fuse_k=4,
        )
        self.assertEqual(int(tel["n_boundary_guard_fallbacks"]), 0)
        self.assertGreater(int(tel["n_supersteps_cone_exit"]), 0)
        self.assertGreater(int(tel["n_supersteps_zone3"]), 0)

    def test_american_arbitrage_lower_bound_and_o1_early_exit(self):
        # 1. Permanent Cone Exit counterexample from Step 11
        p_ce = v14.price_single_stacked_lr_richardson(
            -1, 99.99, 100.0, 0.045, 0.005, 0.01, 0.050,
            nsteps=31, exercise="american",
            use_adaptive=False, use_truncation=True,
            otm_eps_mode="fixed", otm_eps=0.01, fuse_k=4,
        )
        p_ce_v09 = float(
            v09.price_batch_parallel_lr_richardson(
                [-1], [99.99], [100.0], [0.045], [0.005], [0.01], [0.050],
                nsteps=31, exercise="american", parallel=False,
            )[0]
        )
        self.assertGreaterEqual(p_ce, 0.01 - 1e-15)
        self.assertLessEqual(abs(p_ce - p_ce_v09), 31.0 * 0.01 + 1e-9)

        # 2. Near-ATM O(1) terminal early-exit case: 0 < intrinsic < eps_eff
        p_early = v14.price_single_stacked_lr_richardson(
            -1, 99.999, 100.0, 0.05, 0.0001, 0.001, 0.01,
            nsteps=21, exercise="american",
            use_adaptive=False, use_truncation=True,
            otm_eps_mode="fixed", otm_eps=0.5, fuse_k=4,
        )
        self.assertGreaterEqual(p_early, 0.001 - 1e-15)

        # 3. Arbitrage lower bound across both stratified SPY chains
        for key in ("strat", "strat_hdiv"):
            cp, S, K, r, T, sig, q = self.chains[key]
            intr = _intrinsic(cp, S, K)
            for mode, eps in (("fixed", 1e-3), ("inv_n2", 1e-4)):
                p = v14.price_batch_stacked_lr_richardson(
                    cp, S, K, r, T, sig, q,
                    nsteps=51, exercise="american",
                    use_adaptive=False, use_truncation=True,
                    otm_eps_mode=mode, otm_eps=eps, fuse_k=4, num_threads=4,
                )
                self.assertTrue(np.all(np.isfinite(p)))
                self.assertTrue(np.all(p >= intr - 1e-12))


class TestCrossInteractionAdaptiveXOTMXFusion(unittest.TestCase):
    """Adaptive odd-N x OTM truncation x K-step fusion cross-interaction tests."""

    @classmethod
    def setUpClass(cls):
        cls.chains = _load_chains()

    def test_coupled_tolerance_non_interference_sweep(self):
        configs = [
            ("l2", "inv_n2", (1e-2, 1e-3, 1e-4, 1e-5, 1e-6)),
            ("uniform", "inv_n2", (1e-3, 1e-4, 1e-5, 1e-6)),
            ("l2", "inv_n3", (1e-3, 1e-4, 1e-5, 1e-6)),
        ]
        for key, ref_key in (("strat", "strat_ref"), ("strat_hdiv", "strat_hdiv_ref")):
            cp, S, K, r, T, sig, q = self.chains[key]
            ref = self.chains[ref_key]
            for tol_mode, otm_mode, tol_list in configs:
                prev_rmse = None
                prev_c_eff = None
                for tol in tol_list:
                    p_otm, st_otm = v14.price_batch_stacked_lr_richardson(
                        cp, S, K, r, T, sig, q,
                        tol=tol,
                        tol_mode=tol_mode,
                        use_adaptive=True,
                        use_truncation=True,
                        otm_eps_mode=otm_mode,
                        otm_eps=1e-4,
                        fuse_k=4,
                        num_threads=4,
                        return_stats=True,
                    )
                    p_no, st_no = v14.price_batch_stacked_lr_richardson(
                        cp, S, K, r, T, sig, q,
                        tol=tol,
                        tol_mode=tol_mode,
                        use_adaptive=True,
                        use_truncation=False,
                        fuse_k=4,
                        num_threads=4,
                        return_stats=True,
                    )
                    self.assertTrue(np.all(np.isfinite(p_otm)))
                    self.assertTrue(np.all(np.isfinite(p_no)))

                    c_eff = float(st_otm["otm_c_eff"])
                    self.assertGreater(c_eff, 0.0)
                    self.assertLessEqual(c_eff, 1e-4 + 1e-18)
                    if prev_c_eff is not None:
                        self.assertLessEqual(c_eff, prev_c_eff + 1e-18)
                    prev_c_eff = c_eff

                    n_otm = st_otm["n_used"]
                    n_no = st_no["n_used"]
                    abs_diff = np.abs(p_otm - p_no)

                    matched = n_otm == n_no
                    if np.any(matched):
                        self.assertLessEqual(
                            float(np.max(abs_diff[matched])),
                            0.05 * tol + 1e-11,
                            f"Rung-matched OTM perturbation exceeded 0.05*tol "
                            f"({key}, {tol_mode}, {otm_mode}, tol={tol})",
                        )

                    shifted = ~matched
                    if np.any(shifted):
                        n_hi = np.maximum(n_otm[shifted], n_no[shifted]).astype(np.float64)
                        if tol_mode == "l2":
                            thresh_hi = (tol / 100.0) * n_hi
                        else:
                            thresh_hi = np.full_like(n_hi, tol)
                        self.assertTrue(
                            np.all(abs_diff[shifted] <= 1.05 * thresh_hi + 1e-11),
                            f"Rung-shifted diff exceeded thresh_k "
                            f"({key}, {tol_mode}, {otm_mode}, tol={tol})",
                        )

                    rmse_otm = _rmse(p_otm, ref)
                    rmse_no = _rmse(p_no, ref)
                    self.assertLessEqual(
                        abs(rmse_otm - rmse_no),
                        0.05 * tol + 1e-9,
                        f"Chain RMSE mismatch ({key}, {tol_mode}, {otm_mode}, tol={tol})",
                    )
                    if tol_mode == "l2" and otm_mode == "inv_n2":
                        if prev_rmse is not None and tol >= 1e-5:
                            self.assertLess(
                                rmse_otm, prev_rmse * 1.05,
                                f"Expected monotone RMSE decrease at tol={tol} on {key}",
                            )
                        prev_rmse = rmse_otm

                if tol_mode == "l2" and otm_mode == "inv_n2":
                    # No stalling: RMSE at tol=1e-6 drops dramatically vs tol=1e-2
                    # and reaches the exact n_max=2047 v09 LR floor.
                    p_loose = v14.price_batch_stacked_lr_richardson(
                        cp, S, K, r, T, sig, q,
                        tol=1e-2, tol_mode="l2", use_adaptive=True,
                        use_truncation=True, otm_eps_mode="inv_n2", fuse_k=4, num_threads=4,
                    )
                    self.assertLess(prev_rmse, 0.10 * _rmse(p_loose, ref))
                    p_v09_max = v09.price_batch_parallel_lr_richardson(
                        cp, S, K, r, T, sig, q,
                        nsteps=2047, exercise="american", num_threads=4,
                    )
                    self.assertLessEqual(abs(prev_rmse - _rmse(p_v09_max, ref)), 1e-5)

    def test_european_high_order_convergence_zero_floor(self):
        cases = [
            (1, 100.0, 100.0, 0.05, 1.0, 0.20, 0.01),
            (-1, 100.0, 100.0, 0.05, 1.0, 0.20, 0.01),
            (1, 110.0, 100.0, 0.04, 0.5, 0.25, 0.03),
            (-1, 90.0, 100.0, 0.04, 0.5, 0.25, 0.03),
            (1, 100.0, 120.0, 0.03, 2.0, 0.30, 0.02),
            (-1, 100.0, 80.0, 0.03, 2.0, 0.30, 0.02),
        ]
        cp = np.array([c[0] for c in cases], dtype=np.int8)
        S = np.array([c[1] for c in cases], dtype=np.float64)
        K = np.array([c[2] for c in cases], dtype=np.float64)
        r = np.array([c[3] for c in cases], dtype=np.float64)
        T = np.array([c[4] for c in cases], dtype=np.float64)
        sig = np.array([c[5] for c in cases], dtype=np.float64)
        q = np.array([c[6] for c in cases], dtype=np.float64)
        bs = np.array([_bs_price(*c) for c in cases], dtype=np.float64)

        errs = []
        for tol in (1e-3, 1e-5, 1e-7):
            p = v14.price_batch_stacked_lr_richardson(
                cp, S, K, r, T, sig, q,
                tol=tol,
                tol_mode="uniform",
                exercise="european",
                use_adaptive=True,
                use_truncation=True,
                otm_eps_mode="inv_n2",
                fuse_k=4,
                use_analytic_short_circuit=False,
                parallel=False,
            )
            self.assertTrue(np.all(np.isfinite(p)))
            errs.append(float(np.max(np.abs(p - bs))))

        self.assertLess(errs[1], errs[0])
        self.assertLess(errs[2], errs[1])
        self.assertLess(errs[2], 1e-7, f"European convergence floored: {errs}")

    def test_spy_traps_1_2_3_full_stack(self):
        base = self.chains["base"]
        base_ref = self.chains["base_ref"]
        hdiv = self.chains["hdiv"]
        hdiv_ref = self.chains["hdiv_ref"]

        # Trap 1: high_div N=7->15 turnaround rows
        t1_idx = [1415, 98]
        p_t1 = v14.price_batch_stacked_lr_richardson(
            *_slice_arrays(hdiv, t1_idx), tol=1e-4, num_threads=4
        )
        self.assertLess(float(np.max(np.abs(p_t1 - hdiv_ref[t1_idx]))), 1e-4)

        # Trap 2: high_div false root-collapse rows
        # Without the root-continuation guard these collapse to intrinsic (err ~0.019).
        # With the guard they climb to n_max=2047 and match exact v09(2047) within 1e-6
        # (where v09(2047) itself has ~9.4e-4 residual vs PDE ref on idx 4031).
        t2_idx = [7415, 6951, 4031, 6442, 750]
        t2_slice = _slice_arrays(hdiv, t2_idx)
        p_t2 = v14.price_batch_stacked_lr_richardson(
            *t2_slice, tol=1e-4, num_threads=4
        )
        p_t2_v09 = v09.price_batch_parallel_lr_richardson(
            *t2_slice, nsteps=2047, exercise="american", parallel=False
        )
        self.assertLess(float(np.max(np.abs(p_t2 - hdiv_ref[t2_idx]))), 1.5e-3)
        self.assertLess(float(np.max(np.abs(p_t2[:3] - p_t2_v09[:3]))), 1e-6)

        # Genuine immediate-exercise rows must stay accurate and cheap
        imm_idx = [747, 749, 963]
        p_imm, st_imm = v14.price_batch_stacked_lr_richardson(
            *_slice_arrays(hdiv, imm_idx), tol=1e-4, num_threads=4, return_stats=True
        )
        self.assertLess(float(np.max(np.abs(p_imm - hdiv_ref[imm_idx]))), 1e-4)
        self.assertTrue(np.all(st_imm["n_used"] <= 31))

        # Trap 3: base Peizer-Pratt saturation rows (3 Tian rung-0 fallbacks)
        t3_idx = [3922, 7412, 7860]
        p_t3, st_t3 = v14.price_batch_stacked_lr_richardson(
            *_slice_arrays(base, t3_idx), tol=1e-4, num_threads=4, return_stats=True
        )
        self.assertEqual(int(st_t3["n_pp_plateau_fallbacks"]), 3)
        self.assertLess(float(np.max(np.abs(p_t3 - base_ref[t3_idx]))), 1e-4)


class TestDeterminismLPTAndParallelInvariance(unittest.TestCase):
    """Determinism across LPT, threads, schedules, permutations, FTZ, and scalar API."""

    @classmethod
    def setUpClass(cls):
        cls.chains = _load_chains()

    def test_bit_exact_invariance_adaptive_and_fixed_n(self):
        rng = np.random.default_rng(20261201)
        for key in ("strat", "strat_hdiv"):
            arrays = self.chains[key]
            cp, S, K, r, T, sig, q = arrays
            n = len(S)
            perm = rng.permutation(n)
            perm_arrays = _slice_arrays(arrays, perm)

            for use_adaptive in (True, False):
                common = dict(
                    use_adaptive=use_adaptive,
                    tol=1e-4,
                    nsteps=51,
                    use_truncation=True,
                    fuse_k=4,
                    use_ftz_daz=True,
                )
                p_ref = v14.price_batch_stacked_lr_richardson(
                    cp, S, K, r, T, sig, q,
                    parallel=False, use_lpt=False, **common,
                )

                # LPT on/off
                p_lpt = v14.price_batch_stacked_lr_richardson(
                    cp, S, K, r, T, sig, q,
                    parallel=False, use_lpt=True, **common,
                )
                self.assertTrue(np.array_equal(p_lpt, p_ref))

                # Thread counts
                for nt in (1, 2, 6, 12, 14, 16):
                    p_nt = v14.price_batch_stacked_lr_richardson(
                        cp, S, K, r, T, sig, q,
                        parallel=True, num_threads=nt, use_lpt=True, **common,
                    )
                    self.assertTrue(
                        np.array_equal(p_nt, p_ref),
                        f"Thread invariance broken (key={key}, adaptive={use_adaptive}, nt={nt})",
                    )

                # Schedules and chunk sizes
                for sched in ("dynamic", "guided", "static"):
                    for csz in (0, 1, 4, 16):
                        p_sc = v14.price_batch_stacked_lr_richardson(
                            cp, S, K, r, T, sig, q,
                            parallel=True, num_threads=6, schedule=sched,
                            chunk_size=csz, use_lpt=True, **common,
                        )
                        self.assertTrue(
                            np.array_equal(p_sc, p_ref),
                            f"Schedule invariance broken ({key}, {sched}, chunk={csz})",
                        )

                # Random input permutation invariance
                p_perm = v14.price_batch_stacked_lr_richardson(
                    *perm_arrays,
                    parallel=True, num_threads=6, use_lpt=True, **common,
                )
                self.assertTrue(np.array_equal(p_perm, p_ref[perm]))

    def test_ftz_daz_parity_full_spy_and_subnormal_stress(self):
        for key in ("base", "hdiv"):
            cp, S, K, r, T, sig, q = self.chains[key]
            # Full stacked adaptive mode on all 8,169 rows
            p_on = v14.price_batch_stacked_lr_richardson(
                cp, S, K, r, T, sig, q, tol=1e-4, use_adaptive=True, use_ftz_daz=True
            )
            p_off = v14.price_batch_stacked_lr_richardson(
                cp, S, K, r, T, sig, q, tol=1e-4, use_adaptive=True, use_ftz_daz=False
            )
            self.assertEqual(float(np.max(np.abs(p_on - p_off))), 0.0)

            # Fixed-N mode on all 8,169 rows
            p_f_on = v14.price_batch_stacked_lr_richardson(
                cp, S, K, r, T, sig, q, nsteps=51, use_adaptive=False, use_ftz_daz=True
            )
            p_f_off = v14.price_batch_stacked_lr_richardson(
                cp, S, K, r, T, sig, q, nsteps=51, use_adaptive=False, use_ftz_daz=False
            )
            self.assertEqual(float(np.max(np.abs(p_f_on - p_f_off))), 0.0)

        # Synthetic ultra-deep-OTM subnormal stress
        for use_trunc in (False, True):
            for use_ad in (False, True):
                p_sub_on = v14.price_single_stacked_lr_richardson(
                    1, 100.0, 400.0, 0.05, 0.05, 0.05, 0.01,
                    nsteps=101, tol=1e-4,
                    use_adaptive=use_ad, use_truncation=use_trunc,
                    use_ftz_daz=True,
                )
                p_sub_off = v14.price_single_stacked_lr_richardson(
                    1, 100.0, 400.0, 0.05, 0.05, 0.05, 0.01,
                    nsteps=101, tol=1e-4,
                    use_adaptive=use_ad, use_truncation=use_trunc,
                    use_ftz_daz=False,
                )
                self.assertTrue(math.isfinite(p_sub_on))
                self.assertLessEqual(abs(p_sub_on - p_sub_off), 1e-300)

    def test_inspect_lpt_buckets_adaptive_16_and_fixed_8(self):
        # 1. Adaptive 16-bucket classifier (0..15)
        adaptive_cases = [
            # Bucket 0: invalid NaN
            (0, (1, float("nan"), 100.0, 0.05, 0.5, 0.2, 0.01), "american"),
            # Bucket 0: invalid S <= 0 with huge sigma must NEVER land in Bucket 15
            (0, (-1, -10.0, 100.0, 0.05, 5.0, 50.0, 0.01), "american"),
            # Bucket 0: degenerate T == 0
            (0, (1, 100.0, 100.0, 0.05, 0.0, 0.2, 0.01), "american"),
            # Bucket 0: degenerate sigma == 0
            (0, (-1, 100.0, 100.0, 0.05, 0.5, 0.0, 0.01), "american"),
            # Bucket 0: Merton no-exercise American call (q <= 0, r >= 0)
            (0, (1, 100.0, 100.0, 0.05, 1.0, 0.2, 0.0), "american"),
            # Bucket 0: Merton no-exercise American put (r <= 0, q >= 0)
            (0, (-1, 100.0, 100.0, 0.0, 1.0, 0.2, 0.05), "american"),
            # Bucket 0: European option
            (0, (1, 100.0, 100.0, 0.05, 1.0, 0.2, 0.01), "european"),
            # Bucket 15: log-space fallback proxy (sigma^2 * T * n_max > 100000)
            (15, (-1, 100.0, 100.0, 0.05, 5.0, 18.0, 0.01), "american"),
            # Bucket 14: large s2 = T^3 * sigma^2 >= 2.0 (T=3.0, sigma=0.3 -> s2=2.43), ATM put
            (14, (-1, 100.0, 100.0, 0.05, 3.0, 0.3, 0.01), "american"),
            # Bucket 1: tiny s2 < 1e-6 (T=0.01, sigma=0.05 -> s2=2.5e-9), ATM put
            (1, (-1, 100.0, 100.0, 0.05, 0.01, 0.05, 0.01), "american"),
        ]
        for expected_b, row, ex in adaptive_cases:
            cp_i, S_i, K_i, r_i, T_i, sig_i, q_i = row
            info = v14.inspect_lpt_buckets(
                [cp_i], [S_i], [K_i], [r_i], [T_i], [sig_i], [q_i],
                exercise=ex, use_adaptive=True, n_max=2047,
            )
            counts = _extract_bucket_counts(info, 16)
            self.assertEqual(sum(counts), 1)
            self.assertEqual(
                counts[expected_b], 1,
                f"Adaptive row {row} ({ex}) expected bucket {expected_b}, got {counts}",
            )

        # Deep-OTM demotion vs ATM baseline, and unpruned q < 0 boost
        atm_info = v14.inspect_lpt_buckets(
            [-1], [100.0], [100.0], [0.05], [1.0], [0.2], [0.01],
            exercise="american", use_adaptive=True,
        )
        otm_info = v14.inspect_lpt_buckets(
            [-1], [140.0], [100.0], [0.05], [1.0], [0.2], [0.01],
            exercise="american", use_adaptive=True,
        )
        boost_info = v14.inspect_lpt_buckets(
            [-1], [100.0], [100.0], [0.05], [1.0], [0.2], [-0.02],
            exercise="american", use_adaptive=True,
        )
        b_atm = _extract_bucket_counts(atm_info, 16).index(1)
        b_otm = _extract_bucket_counts(otm_info, 16).index(1)
        b_boost = _extract_bucket_counts(boost_info, 16).index(1)
        self.assertLess(b_otm, b_atm)
        self.assertGreater(b_boost, b_atm)

        # Combined adaptive batch checks sum of counts and non-increasing order
        am_rows = [r for _, r, ex in adaptive_cases if ex == "american"]
        am_exp = [b for b, _, ex in adaptive_cases if ex == "american"]
        info_am = v14.inspect_lpt_buckets(
            [x[0] for x in am_rows],
            [x[1] for x in am_rows],
            [x[2] for x in am_rows],
            [x[3] for x in am_rows],
            [x[4] for x in am_rows],
            [x[5] for x in am_rows],
            [x[6] for x in am_rows],
            exercise="american",
            use_adaptive=True,
            n_max=2047,
        )
        counts_am = _extract_bucket_counts(info_am, 16)
        self.assertEqual(sum(counts_am), len(am_rows))
        if "order" in info_am and info_am["order"] is not None:
            order = np.asarray(info_am["order"], dtype=np.intp)
            self.assertEqual(sorted(order.tolist()), list(range(len(am_rows))))
            ordered_buckets = [am_exp[idx] for idx in order]
            self.assertEqual(ordered_buckets, sorted(ordered_buckets, reverse=True))

        # 2. Fixed-N 8-bucket classifier (0..7)
        fixed_cases = [
            # Bucket 0: invalid NaN, invalid S <= 0 with huge sigma, degenerate T=0, sigma=0
            (0, (1, float("nan"), 100.0, 0.05, 0.5, 0.2, 0.01)),
            (0, (-1, -10.0, 100.0, 0.05, 5.0, 50.0, 0.01)),
            (0, (1, 100.0, 100.0, 0.05, 0.0, 0.2, 0.01)),
            (0, (-1, 100.0, 100.0, 0.05, 0.5, 0.0, 0.01)),
            # Bucket 2: deep-ITM put
            (2, (-1, 70.0, 100.0, 0.05, 0.5, 0.2, 0.01)),
            # Bucket 3: ATM put
            (3, (-1, 100.0, 100.0, 0.05, 0.5, 0.2, 0.01)),
            # Bucket 4: deep-OTM put
            (4, (-1, 130.0, 100.0, 0.05, 0.5, 0.2, 0.01)),
            # Bucket 5: low-div call, Merton call, Merton put
            (5, (1, 100.0, 100.0, 0.05, 0.5, 0.2, 0.01)),
            (5, (1, 100.0, 100.0, 0.05, 0.5, 0.2, 0.0)),
            (5, (-1, 100.0, 100.0, 0.0, 0.5, 0.2, 0.05)),
            # Bucket 6: q < 0 unpruned, tiny-rate ULP unpruned, non-straddling high-div call
            (6, (-1, 100.0, 100.0, 0.05, 0.5, 0.2, -0.02)),
            (6, (1, 100.0, 100.0, 0.05, 0.5, 0.2, 1e-13)),
            (6, (1, 685.0, 500.0, 0.045, 0.5, 0.015, 0.05)),
            # Bucket 7: finite log-space fallback
            (7, (-1, 100.0, 100.0, 0.05, 5.0, 18.0, 0.0)),
        ]
        for expected_b, row in fixed_cases:
            cp_i, S_i, K_i, r_i, T_i, sig_i, q_i = row
            info = v14.inspect_lpt_buckets(
                [cp_i], [S_i], [K_i], [r_i], [T_i], [sig_i], [q_i],
                nsteps=101, exercise="american", use_adaptive=False,
            )
            counts = _extract_bucket_counts(info, 8)
            self.assertEqual(sum(counts), 1)
            self.assertEqual(
                counts[expected_b], 1,
                f"Fixed-N row {row} expected bucket {expected_b}, got {counts}",
            )

        # European fixed-N lands in Bucket 5
        eu_info = v14.inspect_lpt_buckets(
            [1], [100.0], [100.0], [0.05], [0.5], [0.2], [0.01],
            nsteps=101, exercise="european", use_adaptive=False,
        )
        self.assertEqual(_extract_bucket_counts(eu_info, 8)[5], 1)

    def test_scalar_matches_batch_bit_for_bit(self):
        base = self.chains["base"]
        hdiv = self.chains["hdiv"]
        mix = [
            tuple(float(a[0]) if i > 0 else int(a[0]) for i, a in enumerate(base)),
            tuple(float(a[3922]) if i > 0 else int(a[3922]) for i, a in enumerate(base)),
            tuple(float(a[8167]) if i > 0 else int(a[8167]) for i, a in enumerate(base)),
            tuple(float(a[7415]) if i > 0 else int(a[7415]) for i, a in enumerate(hdiv)),
            tuple(float(a[3844]) if i > 0 else int(a[3844]) for i, a in enumerate(hdiv)),
            (1, 100.0, 100.0, 0.05, 0.0, 0.2, 0.01),
            (-1, 90.0, 100.0, 0.08, 5.0, 0.0, 0.02),
            (1, 100.0, 100.0, 0.05, 1.0, 0.2, 0.0),
            (-1, float("nan"), 100.0, 0.05, 1.0, 0.2, 0.01),
        ]
        cp = np.array([m[0] for m in mix], dtype=np.int8)
        S = np.array([m[1] for m in mix], dtype=np.float64)
        K = np.array([m[2] for m in mix], dtype=np.float64)
        r = np.array([m[3] for m in mix], dtype=np.float64)
        T = np.array([m[4] for m in mix], dtype=np.float64)
        sig = np.array([m[5] for m in mix], dtype=np.float64)
        q = np.array([m[6] for m in mix], dtype=np.float64)

        for use_adaptive in (True, False):
            for exercise in ("american", "european"):
                batch = v14.price_batch_stacked_lr_richardson(
                    cp, S, K, r, T, sig, q,
                    tol=1e-4, nsteps=51, exercise=exercise,
                    use_adaptive=use_adaptive, num_threads=4,
                )
                for i, row in enumerate(mix):
                    scalar = v14.price_single_stacked_lr_richardson(
                        row[0], row[1], row[2], row[3], row[4], row[5], row[6],
                        tol=1e-4, nsteps=51, exercise=exercise,
                        use_adaptive=use_adaptive,
                    )
                    if math.isnan(batch[i]):
                        self.assertTrue(math.isnan(scalar))
                    else:
                        self.assertEqual(scalar, float(batch[i]))


class TestEdgeCasesValidationAndFullSPYGate(unittest.TestCase):
    """Extreme SPY rows, synthetic edge cases, validation, hygiene, and 8,169-row gate."""

    @classmethod
    def setUpClass(cls):
        cls.chains = _load_chains()

    def test_extreme_spy_rows_and_non_straddling_calls(self):
        base = self.chains["base"]
        base_ref = self.chains["base_ref"]
        hdiv = self.chains["hdiv"]
        hdiv_ref = self.chains["hdiv_ref"]

        # Extreme base rows: sigma=3.29285 (0), tiny sigma (51, 4122, 5429),
        # small price (655), dominant put (8167)
        ext_base = [0, 51, 655, 921, 4122, 5429, 8167]
        p_ext = v14.price_batch_stacked_lr_richardson(
            *_slice_arrays(base, ext_base), tol=1e-4, num_threads=4
        )
        self.assertTrue(np.all(np.isfinite(p_ext)))
        self.assertLess(float(np.max(np.abs(p_ext - base_ref[ext_base]))), 2e-4)

        # Smallest SPY price (hdiv row 3844, ~$0.00016173): strictly positive,
        # within caller abs tol=1e-4 of ref_price, and OTM perturbation < 0.1% relative
        row_3844 = _slice_arrays(hdiv, [3844])
        p_3844 = float(
            v14.price_batch_stacked_lr_richardson(
                *row_3844, tol=1e-4, parallel=False
            )[0]
        )
        p_3844_no_otm = float(
            v14.price_batch_stacked_lr_richardson(
                *row_3844, tol=1e-4, use_truncation=False, parallel=False
            )[0]
        )
        ref_3844 = float(hdiv_ref[3844])
        self.assertGreater(p_3844, 0.0)
        self.assertLess(abs(p_3844 - ref_3844), 1e-4)
        self.assertLess(abs(p_3844 - p_3844_no_otm) / ref_3844, 1e-3)

        # All 283 non-straddling high-div calls and 223 p_edge base rows at fixed N=21
        fb_hdiv = v14.count_lr_fallbacks(*hdiv, nsteps=21)
        self.assertEqual(int(fb_hdiv["n_lr_fallbacks"]), 0)
        self.assertGreater(int(fb_hdiv["n_non_straddling"]), 200)
        for key in ("base", "hdiv"):
            arrays = self.chains[key]
            p_v09_21 = v09.price_batch_parallel_lr_richardson(
                *arrays, nsteps=21, exercise="american", num_threads=6
            )
            p_v14_21 = v14.price_batch_stacked_lr_richardson(
                *arrays, nsteps=21, exercise="american",
                use_adaptive=False, use_truncation=True, fuse_k=4, num_threads=6,
            )
            self.assertTrue(np.all(np.isfinite(p_v14_21)))
            self.assertLessEqual(float(np.max(np.abs(p_v14_21 - p_v09_21))), 1e-5)

    def test_synthetic_extreme_vol_logspace_degenerate_and_exotic_carry(self):
        # 1. Tiny synthetic sigma under FTZ/DAZ (must not divide by zero in sig2)
        for sig_tiny in (1e-80, 1e-160):
            for cp_i in (1, -1):
                p = v14.price_single_stacked_lr_richardson(
                    cp_i, 100.0, 95.0, 0.05, 1.0, sig_tiny, 0.02,
                    tol=1e-4, use_adaptive=True, use_ftz_daz=True,
                )
                self.assertTrue(math.isfinite(p))
                self.assertGreaterEqual(p, max(cp_i * (100.0 - 95.0), 0.0) - 1e-12)

        # 2. Verified finite log-space fallback vs true spot overflow
        p_log_v14 = v14.price_single_stacked_lr_richardson(
            -1, 100.0, 100.0, 0.05, 5.0, 18.0, 0.0,
            nsteps=101, exercise="american",
            use_adaptive=False, use_truncation=False, fuse_k=4,
        )
        p_log_v09 = float(
            v09.price_batch_parallel_lr_richardson(
                [-1], [100.0], [100.0], [0.05], [5.0], [18.0], [0.0],
                nsteps=101, exercise="american", parallel=False,
            )[0]
        )
        self.assertTrue(math.isfinite(p_log_v14))
        self.assertLessEqual(abs(p_log_v14 - p_log_v09), 1e-11)

        p_log_ad = v14.price_single_stacked_lr_richardson(
            -1, 100.0, 100.0, 0.05, 5.0, 18.0, 0.0,
            tol=1e-4, exercise="american", use_adaptive=True,
        )
        self.assertTrue(math.isfinite(p_log_ad))

        p_overflow = v14.price_single_stacked_lr_richardson(
            -1, 100.0, 100.0, 0.05, 5.0, 50.0, 0.0,
            nsteps=101, exercise="american", use_adaptive=False,
        )
        self.assertTrue(math.isnan(p_overflow))

        # 3. Degenerate T == 0 and sigma == 0 (including strict American interior optimum t*)
        # Call with r > q > 0 and r*K > q*S has strict interior maximum t* in (0, T)
        S_c, K_c, r_c, q_c, T_c = 100.0, 95.0, 0.08, 0.07, 10.0
        t_star_c = math.log((r_c * K_c) / (q_c * S_c)) / (r_c - q_c)
        self.assertGreater(t_star_c, 0.0)
        self.assertLess(t_star_c, T_c)
        f_star_c = S_c * math.exp(-q_c * t_star_c) - K_c * math.exp(-r_c * t_star_c)
        self.assertGreater(f_star_c, S_c - K_c)
        self.assertGreater(f_star_c, S_c * math.exp(-q_c * T_c) - K_c * math.exp(-r_c * T_c))
        expected_c = f_star_c

        # Put with q > r > 0 and q*S > r*K has strict interior maximum t* in (0, T)
        S_p, K_p, r_p, q_p, T_p = 95.0, 100.0, 0.07, 0.08, 10.0
        t_star_p = math.log((r_p * K_p) / (q_p * S_p)) / (r_p - q_p)
        self.assertGreater(t_star_p, 0.0)
        self.assertLess(t_star_p, T_p)
        f_star_p = K_p * math.exp(-r_p * t_star_p) - S_p * math.exp(-q_p * t_star_p)
        self.assertGreater(f_star_p, K_p - S_p)
        self.assertGreater(f_star_p, K_p * math.exp(-r_p * T_p) - S_p * math.exp(-q_p * T_p))
        expected_p = f_star_p
        deg_cp = np.array([1, -1, 1, -1], dtype=np.int8)
        deg_S = np.array([105.0, 95.0, S_c, S_p], dtype=np.float64)
        deg_K = np.array([100.0, 100.0, K_c, K_p], dtype=np.float64)
        deg_r = np.array([0.05, 0.05, r_c, r_p], dtype=np.float64)
        deg_T = np.array([0.0, 0.0, T_c, T_p], dtype=np.float64)
        deg_sig = np.array([0.2, 0.2, 0.0, 0.0], dtype=np.float64)
        deg_q = np.array([0.01, 0.01, q_c, q_p], dtype=np.float64)
        p_deg, st_deg = v14.price_batch_stacked_lr_richardson(
            deg_cp, deg_S, deg_K, deg_r, deg_T, deg_sig, deg_q,
            use_adaptive=True, return_stats=True, parallel=False,
        )
        np.testing.assert_allclose(
            p_deg, [5.0, 5.0, expected_c, expected_p], rtol=1e-13, atol=1e-13
        )
        self.assertTrue(np.all(st_deg["n_used"] == 0))
        self.assertTrue(np.all(st_deg["stop_reason"] == 1))

        # 4. Exotic carry regimes + micro-scale underlying
        exotic = [
            (-1, 100.0, 100.0, 0.05, 1.0, 0.20, -0.02),   # q < 0
            (1, 100.0, 100.0, 0.05, 1.0, 0.20, -0.02),    # q < 0 call
            (1, 100.0, 100.0, -0.03, 1.0, 0.20, 0.0),     # r < 0, q == 0 call (early ex possible!)
            (-1, 100.0, 100.0, -0.03, 1.0, 0.20, 0.02),   # r < 0 put
            (1, 100.0, 100.0, 0.0, 1.0, 0.20, 0.0),       # r == q == 0
            (-1, 100.0, 100.0, 0.04, 1.0, 0.20, 0.04),    # r == q > 0
            (1, 100.0, 100.0, 1e-13, 1.0, 0.20, 1e-13),   # tiny-rate ULP guard
            (-1, 1e-3, 1e-3, 0.05, 1.0, 0.20, 0.01),      # micro-scale S=K=1e-3
            (1, 1e-3, 1e-3, 0.02, 1.0, 0.20, 0.05),       # micro-scale call
        ]
        ex_cp = np.array([e[0] for e in exotic], dtype=np.int8)
        ex_S = np.array([e[1] for e in exotic], dtype=np.float64)
        ex_K = np.array([e[2] for e in exotic], dtype=np.float64)
        ex_r = np.array([e[3] for e in exotic], dtype=np.float64)
        ex_T = np.array([e[4] for e in exotic], dtype=np.float64)
        ex_sig = np.array([e[5] for e in exotic], dtype=np.float64)
        ex_q = np.array([e[6] for e in exotic], dtype=np.float64)

        for exercise in ("american", "european"):
            p_v09_ex = v09.price_batch_parallel_lr_richardson(
                ex_cp, ex_S, ex_K, ex_r, ex_T, ex_sig, ex_q,
                nsteps=51, exercise=exercise, parallel=False,
            )
            p_v14_ex_fixed = v14.price_batch_stacked_lr_richardson(
                ex_cp, ex_S, ex_K, ex_r, ex_T, ex_sig, ex_q,
                nsteps=51, exercise=exercise, use_adaptive=False,
                use_truncation=True, fuse_k=4, parallel=False,
            )
            self.assertTrue(np.all(np.isfinite(p_v14_ex_fixed)))
            self.assertLessEqual(float(np.max(np.abs(p_v14_ex_fixed - p_v09_ex))), 1e-6)

            p_v14_ex_ad = v14.price_batch_stacked_lr_richardson(
                ex_cp, ex_S, ex_K, ex_r, ex_T, ex_sig, ex_q,
                tol=1e-4, exercise=exercise, use_adaptive=True, parallel=False,
            )
            self.assertTrue(np.all(np.isfinite(p_v14_ex_ad)))
            if exercise == "american":
                self.assertTrue(np.all(p_v14_ex_ad >= _intrinsic(ex_cp, ex_S, ex_K) - 1e-12))

        # Verify r < 0, q == 0 American call is strictly above European BS (no false Merton!)
        p_am_neg_r = v14.price_single_stacked_lr_richardson(
            1, 100.0, 80.0, -0.05, 2.0, 0.20, 0.0,
            tol=1e-4, exercise="american", use_adaptive=True,
        )
        bs_neg_r = _bs_price(1, 100.0, 80.0, -0.05, 2.0, 0.20, 0.0)
        self.assertGreater(p_am_neg_r, bs_neg_r + 0.1)

    def test_empty_single_broadcast_strided_and_nan_isolation(self):
        # Empty batch (n == 0)
        ei = np.empty(0, dtype=np.int8)
        ef = np.empty(0, dtype=np.float64)
        for use_ad in (True, False):
            p_empty = v14.price_batch_stacked_lr_richardson(
                ei, ef, ef, ef, ef, ef, ef, use_adaptive=use_ad
            )
            self.assertEqual(p_empty.shape, (0,))
            self.assertEqual(p_empty.dtype, np.float64)
            p_empty2, st_empty = v14.price_batch_stacked_lr_richardson(
                ei, ef, ef, ef, ef, ef, ef, use_adaptive=use_ad, return_stats=True
            )
            self.assertEqual(p_empty2.shape, (0,))
            self.assertEqual(len(st_empty["n_used"]), 0)
            self.assertEqual(int(st_empty["total_work_units"]), 0)
        tel_empty = v14.batch_stacked_telemetry(ei, ef, ef, ef, ef, ef, ef)
        self.assertEqual(float(tel_empty["fused_node_fraction"]), 0.0)
        fb_empty = v14.count_lr_fallbacks(ei, ef, ef, ef, ef, ef, ef)
        self.assertEqual(int(fb_empty["n_total"]), 0)

        # Length-1 and scalar broadcasting
        p_bcast = v14.price_batch_stacked_lr_richardson(
            1, 100.0, [95.0, 100.0, 105.0], 0.05, 1.0, 0.20, 0.01, tol=1e-4
        )
        self.assertEqual(p_bcast.shape, (3,))
        self.assertTrue(np.all(np.isfinite(p_bcast)))
        self.assertGreater(p_bcast[0], p_bcast[1])
        self.assertGreater(p_bcast[1], p_bcast[2])

        # Non-contiguous strided slice views
        cp, S, K, r, T, sig, q = self.chains["strat"]
        p_strided = v14.price_batch_stacked_lr_richardson(
            cp[::2], S[::2], K[::2], r[::2], T[::2], sig[::2], q[::2],
            tol=1e-4, num_threads=4,
        )
        p_contig = v14.price_batch_stacked_lr_richardson(
            np.ascontiguousarray(cp[::2]),
            np.ascontiguousarray(S[::2]),
            np.ascontiguousarray(K[::2]),
            np.ascontiguousarray(r[::2]),
            np.ascontiguousarray(T[::2]),
            np.ascontiguousarray(sig[::2]),
            np.ascontiguousarray(q[::2]),
            tol=1e-4, num_threads=4,
        )
        self.assertTrue(np.array_equal(p_strided, p_contig))

        # Mixed invalid rows (NaN, +Inf, -Inf, S<=0, K<=0, T<0, sigma<0) isolated cleanly
        clean = [a[:12].copy() for a in self.chains["strat"]]
        p_clean = v14.price_batch_stacked_lr_richardson(*clean, tol=1e-4, num_threads=4)

        dirty = [a.copy() for a in clean]
        bad_indices = [1, 3, 5, 6, 8, 9, 10]
        dirty[1][1] = float("nan")    # S = NaN
        dirty[2][3] = float("inf")    # K = +Inf
        dirty[3][5] = float("-inf")   # r = -Inf
        dirty[1][6] = 0.0             # S <= 0
        dirty[2][8] = -5.0            # K <= 0
        dirty[4][9] = -0.1            # T < 0
        dirty[5][10] = -0.2           # sigma < 0
        good_indices = [i for i in range(12) if i not in bad_indices]

        for use_ad in (True, False):
            p_clean_m = v14.price_batch_stacked_lr_richardson(
                *clean, tol=1e-4, nsteps=51, use_adaptive=use_ad, num_threads=4
            )
            p_dirty, st_dirty = v14.price_batch_stacked_lr_richardson(
                *dirty, tol=1e-4, nsteps=51, use_adaptive=use_ad,
                num_threads=4, return_stats=True,
            )
            self.assertTrue(np.all(np.isnan(p_dirty[bad_indices])))
            self.assertTrue(np.all(st_dirty["n_used"][bad_indices] == 0))
            self.assertTrue(np.all(st_dirty["stop_reason"][bad_indices] == 0))
            self.assertTrue(np.array_equal(p_dirty[good_indices], p_clean_m[good_indices]))

    def test_upfront_validation_errors(self):
        ok = (
            np.array([1, -1], dtype=np.int8),
            np.array([100.0, 100.0], dtype=np.float64),
            np.array([100.0, 100.0], dtype=np.float64),
            np.array([0.05, 0.05], dtype=np.float64),
            np.array([1.0, 1.0], dtype=np.float64),
            np.array([0.2, 0.2], dtype=np.float64),
            np.array([0.01, 0.01], dtype=np.float64),
        )

        # Invalid callput in batch and scalar APIs (including bool / np.bool_)
        for bad_cp in (True, False, np.bool_(True), 0, 2, -2, 1.5):
            with self.assertRaises(ValueError):
                v14.price_single_stacked_lr_richardson(
                    bad_cp, 100.0, 100.0, 0.05, 1.0, 0.2, 0.01
                )
            with self.assertRaises(ValueError):
                v14.price_batch_stacked_lr_richardson(bad_cp, *ok[1:])
        with self.assertRaises(ValueError):
            v14.price_batch_stacked_lr_richardson(np.array([True, False]), *ok[1:])

        # Invalid kwargs
        bad_kwargs_list = [
            dict(fuse_k=0),
            dict(fuse_k=-1),
            dict(fuse_k=5),
            dict(min_fuse_len=0),
            dict(min_fuse_len=-3),
            dict(use_adaptive=False, nsteps=2),
            dict(use_adaptive=False, nsteps=4),
            dict(use_adaptive=False, nsteps=1),
            dict(use_adaptive=False, nsteps=65537),
            dict(use_adaptive=True, n_min=1),
            dict(use_adaptive=True, n_min=4),
            dict(use_adaptive=True, n_max=100),
            dict(use_adaptive=True, n_min=7, n_max=13),
            dict(use_adaptive=True, n_max=65537),
            dict(tol=0.0),
            dict(tol=-1e-4),
            dict(tol=float("nan")),
            dict(tol=float("inf")),
            dict(l2_n_ref=0.0),
            dict(l2_n_ref=-10.0),
            dict(l2_n_ref=float("nan")),
            dict(l2_n_ref=float("inf")),
            dict(kappa_dv=-0.1),
            dict(kappa_dv=float("nan")),
            dict(kappa_dv=float("inf")),
            dict(otm_eps=-1e-4),
            dict(otm_eps=float("nan")),
            dict(otm_eps=float("inf")),
            dict(otm_eta=0.0),
            dict(otm_eta=-0.01),
            dict(otm_eta=1.01),
            dict(otm_eta=float("nan")),
            dict(otm_eta=float("inf")),
            dict(exercise="bermudan"),
            dict(tol_mode="l1"),
            dict(otm_eps_mode="linear"),
            dict(schedule="auto"),
            dict(chunk_size=-1),
            dict(num_threads=-1),
        ]
        for kw in bad_kwargs_list:
            with self.assertRaises(ValueError, msg=f"Expected ValueError for {kw}"):
                v14.price_batch_stacked_lr_richardson(*ok, **kw)

        # 2D input and mismatched array lengths
        with self.assertRaises(ValueError):
            v14.price_batch_stacked_lr_richardson(
                ok[0], np.ones((2, 2)), ok[2], ok[3], ok[4], ok[5], ok[6]
            )
        with self.assertRaises(ValueError):
            v14.price_batch_stacked_lr_richardson(
                ok[0], np.array([100.0, 100.0, 100.0]), ok[2], ok[3], ok[4], ok[5], ok[6]
            )

    def test_static_source_hygiene_no_fmax_no_em_dash(self):
        pyx_path = ROOT / "engines" / "v14_lr_stacked_all.pyx"
        self.assertTrue(pyx_path.exists(), f"Missing source file: {pyx_path}")
        src = pyx_path.read_text(encoding="utf-8")
        self.assertIsNone(
            re.search(r"\bfmax\s*\(", src),
            "C99 fmax() is forbidden in v14_lr_stacked_all.pyx",
        )
        self.assertNotIn(
            "\u2014", src, "Em dash character is forbidden in v14_lr_stacked_all.pyx"
        )

    def test_full_spy_8169_integration_gate(self):
        for key, ref_key in (("base", "base_ref"), ("hdiv", "hdiv_ref")):
            cp, S, K, r, T, sig, q = self.chains[key]
            ref = self.chains[ref_key]
            intr = _intrinsic(cp, S, K)

            p_fast = v14.price_batch_stacked_lr_richardson(
                cp, S, K, r, T, sig, q, tol=1e-4, return_stats=False
            )
            p_stat, stats = v14.price_batch_stacked_lr_richardson(
                cp, S, K, r, T, sig, q, tol=1e-4, return_stats=True
            )
            self.assertEqual(p_fast.shape, (8169,))
            self.assertTrue(np.array_equal(p_fast, p_stat))
            self.assertTrue(np.all(np.isfinite(p_fast)))

            # Strict no-arbitrage bounds
            self.assertTrue(np.all(p_fast >= intr - 1e-12))
            is_call = cp > 0
            self.assertTrue(np.all(p_fast[is_call] <= S[is_call] + 1e-9))
            self.assertTrue(np.all(p_fast[~is_call] <= K[~is_call] + 1e-9))

            # Accuracy gate on both full 8,169-row chains
            chain_rmse = _rmse(p_fast, ref)
            self.assertLessEqual(
                chain_rmse, 1.1e-4,
                f"Full SPY 8,169-row RMSE exceeded 1.1e-4 on {key}: {chain_rmse:.6e}",
            )
            if key == "base":
                self.assertEqual(int(stats["n_pp_plateau_fallbacks"]), 3)


if __name__ == "__main__":
    unittest.main()
