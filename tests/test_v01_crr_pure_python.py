"""Unit tests for v01_crr_pure_python.py."""

import importlib.util
import math
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'engines'))

from v01_crr_pure_python import crr_pure_python, price_batch_pure_python


def _load_crr_binomial_py():
    """Load crr_binomial.py explicitly (bypassing any compiled .so)."""
    spec = importlib.util.spec_from_file_location(
        "crr_binomial_py_uncompiled", ROOT / "engines" / "crr_binomial.py"
    )
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


CRR_NUMPY_PY = _load_crr_binomial_py()


class TestCrrPurePython(unittest.TestCase):
    def test_parity_with_numpy_crr(self):
        cases = [
            (1, 100.0, 100.0, 0.05, 1.0, 0.20, 0.00, 50, "american"),
            (-1, 100.0, 100.0, 0.05, 1.0, 0.20, 0.00, 50, "american"),
            (1, 100.0, 95.0, 0.045, 0.5, 0.25, 0.05, 101, "american"),
            (-1, 100.0, 110.0, 0.045, 0.5, 0.25, 0.013, 100, "american"),
            (1, 689.17, 690.0, 0.045, 0.25, 0.18, 0.013, 100, "european"),
            (-1, 689.17, 690.0, 0.045, 0.25, 0.18, 0.05, 100, "european"),
        ]
        for callput, S0, K, r, T, vola, q, nsteps, ex in cases:
            p_py = crr_pure_python(
                callput, S0, K, r, T, vola, divrate=q, nsteps=nsteps, exercise=ex
            )
            p_np = CRR_NUMPY_PY.crr_binomial(
                callput, S0, K, r, T, vola, divrate=q, nsteps=nsteps, exercise=ex
            )
            self.assertAlmostEqual(p_py, p_np, places=11)

    def test_european_put_call_parity(self):
        S0, K, r, q, T, vola = 100.0, 105.0, 0.045, 0.02, 0.75, 0.22
        call_val = crr_pure_python(
            1, S0, K, r, T, vola, divrate=q, nsteps=150, exercise="european"
        )
        put_val = crr_pure_python(
            -1, S0, K, r, T, vola, divrate=q, nsteps=150, exercise="european"
        )
        rhs = S0 * math.exp(-q * T) - K * math.exp(-r * T)
        self.assertAlmostEqual(call_val - put_val, rhs, places=10)

    def test_american_dominates_european(self):
        # American put with r > 0 and American call with high dividend q > r
        am_put = crr_pure_python(-1, 100.0, 105.0, 0.05, 1.0, 0.2, divrate=0.0, nsteps=100, exercise="american")
        eu_put = crr_pure_python(-1, 100.0, 105.0, 0.05, 1.0, 0.2, divrate=0.0, nsteps=100, exercise="european")
        self.assertGreater(am_put, eu_put)

        am_call = crr_pure_python(1, 100.0, 95.0, 0.045, 1.0, 0.2, divrate=0.06, nsteps=100, exercise="american")
        eu_call = crr_pure_python(1, 100.0, 95.0, 0.045, 1.0, 0.2, divrate=0.06, nsteps=100, exercise="european")
        self.assertGreater(am_call, eu_call)

    def test_no_div_american_call_equals_european(self):
        am_call = crr_pure_python(1, 100.0, 95.0, 0.05, 1.0, 0.25, divrate=0.0, nsteps=100, exercise="american")
        eu_call = crr_pure_python(1, 100.0, 95.0, 0.05, 1.0, 0.25, divrate=0.0, nsteps=100, exercise="european")
        self.assertAlmostEqual(am_call, eu_call, places=12)

    def test_batch_matches_scalar(self):
        cp = [1, -1, 1, -1]
        S = [100.0, 100.0, 689.17, 689.17]
        K = [95.0, 105.0, 690.0, 690.0]
        r = [0.045] * 4
        T = [0.5, 0.5, 0.25, 0.25]
        sig = [0.2, 0.2, 0.18, 0.18]
        q = [0.05, 0.013, 0.05, 0.013]
        batch = price_batch_pure_python(cp, S, K, r, T, sig, q, nsteps=50)
        for i in range(4):
            single = crr_pure_python(cp[i], S[i], K[i], r[i], T[i], sig[i], divrate=q[i], nsteps=50)
            self.assertEqual(batch[i], single)

    def test_validation_errors(self):
        with self.assertRaises(ValueError):
            crr_pure_python(1, 100.0, 100.0, 0.05, 1.0, 0.2, nsteps=0)
        with self.assertRaises(ValueError):
            crr_pure_python(1, 100.0, 100.0, 0.05, 1.0, 0.2, exercise="bermudan")


if __name__ == "__main__":
    unittest.main()
