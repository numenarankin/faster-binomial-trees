"""Compute and validate independent reference prices for the August SPY chain.

Run on an Apple Silicon Mac with Homebrew libomp installed:
`uv run --managed-python --python 3.12 wrds_oracle.py`.
"""
# /// script
# dependencies = ["cython>=3,<4", "setuptools<81", "numpy==1.26.4", "pandas>=2.2,<3"]
# ///
import json
import os
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pyximport

ROOT = Path(os.environ.get("WRDS_BENCHMARK_DIR", Path(__file__).resolve().parent / "work")).expanduser().resolve()
REPO = Path(__file__).resolve().parent.parent.parent
DATE = "2025-08-28"
STEM = f"wrds_optionmetrics_ivydb_us_spy_{DATE}"
OUT = ROOT / "results" / DATE


def load_oracle():
    if sys.platform == "darwin":
        omp = Path(os.environ.get("OPENMP_PREFIX", "/opt/homebrew/opt/libomp"))
        cflags = f"-O3 -Xpreprocessor -fopenmp -I{omp}/include"
        ldflags = f"-L{omp}/lib -Wl,-rpath,{omp}/lib -lomp"
        # Conda's build-time SDK path may not exist on a different Mac.
        import subprocess
        os.environ.setdefault("SDKROOT", subprocess.check_output(
            ["xcrun", "--show-sdk-path"], text=True).strip())
    else:
        cflags, ldflags = "-O3 -fopenmp", "-fopenmp"
    for key, flags in [("CFLAGS", cflags), ("LDFLAGS", ldflags)]:
        os.environ[key] = (os.environ.get(key, "") + " " + flags).strip()
    sys.path.insert(0, str(REPO / "scripts" / "data"))
    pyximport.install(build_dir=str(Path.home() / ".cache" / "wrds-spy-oracle"),
                      language_level=3, setup_args={"include_dirs": [np.get_include()]})
    import _reference_oracle
    return _reference_oracle


def run():
    oracle = load_oracle()
    OUT.mkdir(parents=True, exist_ok=True)
    summary = {}
    for regime in ("base", "high_div"):
        df = pd.read_csv(ROOT / f"{STEM}_{regime}.csv")
        cp = np.where(df.option_type == "call", 1, -1).astype("int8")
        arrays = (cp, *(np.ascontiguousarray(df[k], dtype=np.float64)
                        for k in ("S", "K", "r", "T", "sigma", "q")))

        def prices(grid, idx):
            return oracle.pde_cn_bs_richardson_batch(
                *(a[idx] for a in arrays), nx_coarse=grid, m_coarse=grid // 5,
                exercise="american", n_threads=min(8, os.cpu_count() or 1))[0]

        previous = prices(1000, slice(None))
        reference = prices(2000, slice(None))
        delta = np.abs(reference - previous)
        refined = {}
        # A contract very near its exercise boundary can need more refinement
        # than the original December chain. Keep the validation thresholds fixed.
        for grid in (4000, 8000, 16000, 32000):
            idx = np.flatnonzero(delta > 1.5e-5)
            refined[grid] = len(idx)
            if len(idx):
                print(f"{regime}: refining {len(idx)} contracts at grid {grid}", flush=True)
                finer = prices(grid, idx)
                delta[idx] = np.abs(finer - reference[idx])
                reference[idx] = finer
        rms = float(np.sqrt(np.mean(delta**2)))
        max_delta = float(delta.max())
        intrinsic = np.maximum(0, cp * (df.S - df.K))
        european = oracle.bsm_european_batch(*arrays)
        if (not np.isfinite(reference).all() or not np.isfinite(delta).all()
                or rms > 2e-6 or max_delta > 2e-5
                or not (reference >= np.maximum(intrinsic, european) - 1e-10).all()
                or not (reference <= np.where(cp == 1, df.S, df.K) + 1e-10).all()):
            raise ValueError(f"{regime}: reference validation failed ({rms=}, {max_delta=})")
        output = OUT / f"{regime}_reference.csv"
        tmp = output.with_suffix(".tmp")
        df.assign(ref_price=reference).to_csv(tmp, index=False)
        tmp.replace(output)
        summary[regime] = dict(rows=len(df), grid_refinements=refined,
                               convergence_rms=rms, convergence_max=max_delta)
        print(regime, summary[regime], flush=True)
    (OUT / "oracle_checks.json").write_text(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    run()
