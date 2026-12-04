"""Join the saved August H100 prices to the matching independent reference rows."""
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(os.environ.get("WRDS_BENCHMARK_DIR", Path(__file__).resolve().parent / "work")).expanduser().resolve()
DATE = "2025-08-28"
OUT = ROOT / "results" / DATE


def main():
    rows = []
    timing = json.loads((OUT / "h100_timings.json").read_text())
    with np.load(OUT / "h100_prices.npz", allow_pickle=False) as prices:
        for scenario, chain in timing["chains"].items():
            path = ROOT / f"wrds_optionmetrics_ivydb_us_spy_{DATE}_{scenario}.csv"
            if hashlib.sha256(path.read_bytes()).hexdigest() != chain["input_sha256"]:
                raise ValueError(f"{scenario}: input changed since timing")
            original = pd.read_csv(path, float_precision="round_trip")
            df = pd.read_csv(OUT / f"{scenario}_reference.csv", float_precision="round_trip")
            pd.testing.assert_frame_equal(df.drop(columns="ref_price"), original,
                                          rtol=1e-14, atol=1e-15)
            for setting, stat in chain["settings"].items():
                p = prices[f"{scenario}_{setting}"]
                if p.shape != (len(df),) or len(df) != chain["rows"]:
                    raise ValueError(f"{scenario}: row count mismatch")
                diff = p - df.ref_price.to_numpy()
                if not np.isfinite(diff).all():
                    raise ValueError(f"{scenario}: nonfinite price or reference")
                rows.append(dict(scenario=scenario, setting=setting, rows=len(df),
                                 wall_ms=stat["wall_median_ms"], kernel_ms=stat["kernel_median_ms"],
                                 rms=float(np.sqrt(np.mean(diff**2))),
                                 p99_abs=float(np.quantile(np.abs(diff), .99)),
                                 max_abs=float(np.max(np.abs(diff)))))
    scores = pd.DataFrame(rows)
    scores.to_csv(OUT / "h100_scores.csv", index=False)
    print("Fastest measured configuration per scenario with RMS <= $0.01:")
    print(scores[scores.rms <= .01].sort_values("wall_ms").drop_duplicates("scenario").to_string(index=False))


if __name__ == "__main__":
    main()
