"""Time Rankin's v16 engine on the August SPY chain: modal run modal_wrds_h100.py"""
import hashlib
import io
import json
import os
from pathlib import Path
import sys
import time

import modal

DATE = "2025-08-28"
ROOT = Path(os.environ.get("WRDS_BENCHMARK_DIR", Path(__file__).resolve().parent / "work")).expanduser().resolve()
REPO = Path(__file__).resolve().parent.parent.parent
COMMIT = "69aa452073aa2c948b8bc2000f3570a517e36f6c"
ENGINE_SHA256 = {
    "engines/v16_cuda_stacked_lr_gpu.py": "e15f77f52e91c12787d3835008b368173ba613fdafcbf3b4aa4a7ac9bf54d0d5",
    "engines/v16_cuda_stacked_lr_gpu.cu": "591617587f7876f15ded4ec026e8229cc44f8958aaad05225b43998edd958c8a",
    "scripts/build/compile_v16_cuda_stacked.py": "cb3a29083ff21f4e0997ae1bcdd7b03b1e1e3ed8632cbb711cffccfc7ae672f8",
}
app = modal.App("wrds-spy-aug28-v16-h100")
image = (modal.Image.from_registry("nvidia/cuda:12.6.2-devel-ubuntu22.04", add_python="3.12")
         .pip_install("numpy==1.26.4", "pandas==2.3.2"))
for source in ("engines/v16_cuda_stacked_lr_gpu.py", "engines/v16_cuda_stacked_lr_gpu.cu",
               "scripts/build/compile_v16_cuda_stacked.py"):
    image = image.add_local_file(REPO / source, "/engine/" + source, copy=True)
image = image.run_commands("python /engine/scripts/build/compile_v16_cuda_stacked.py --arch sm_90")


@app.function(image=image, gpu="H100!", timeout=600)
def benchmark(inputs: dict) -> tuple:
    import numpy as np
    import pandas as pd
    sys.path.insert(0, "/engine/engines")
    import v16_cuda_stacked_lr_gpu as engine
    device = engine.cuda_device_info(0)
    if engine.cuda_device_count() != 1 or "H100" not in device["name"]:
        raise RuntimeError(f"Expected exactly one H100; got {device}")
    print("Pricing device:", device, flush=True)
    report = {"commit": COMMIT, "date": DATE, "device": device, "chains": {}}
    predictions = {}
    configs = {f"N{n}": dict(use_adaptive=False, nsteps=n) for n in (51, 101, 201, 501, 1001)}
    configs.update({f"tol{t:g}": dict(use_adaptive=True, tol=t) for t in (1e-2, 1e-3, 1e-4)})
    for label, blob in inputs.items():
        df = pd.read_csv(io.BytesIO(blob))
        flags = df["option_type"].map({"call": 1, "put": -1}).to_numpy(dtype="int8")
        args = (flags, *(np.ascontiguousarray(df[k], dtype=np.float64)
                         for k in ("S", "K", "r", "T", "sigma", "q")))
        chain = {"rows": len(df), "input_sha256": hashlib.sha256(blob).hexdigest(), "settings": {}}
        report["chains"][label] = chain
        for key, config in configs.items():
            price = engine.price_batch_cuda_stacked_lr_richardson
            for _ in range(3):
                price(*args, **config, num_gpus=1)
            wall, kernel = [], []
            adaptive = config["use_adaptive"]
            for _ in range(15 if adaptive else 11):
                start = time.perf_counter_ns()
                timed = price(*args, **config, num_gpus=1, return_stats=adaptive, return_kernel_ms=True)
                wall.append((time.perf_counter_ns() - start) / 1e6)
                kernel.append(timed[-1])
            if not np.isfinite(timed[0]).all():
                raise ValueError(f"{label} {key}: nonfinite GPU price")
            predictions[f"{label}_{key}"] = timed[0]
            chain["settings"][key] = dict(wall_median_ms=float(np.median(wall)),
                                          kernel_median_ms=float(np.median(kernel)),
                                          warmups=3, wall_ms=wall, kernel_ms=kernel)
    data = io.BytesIO()
    np.savez_compressed(data, **predictions)
    return report, data.getvalue()


@app.local_entrypoint()
def main():
    for rel, expected in ENGINE_SHA256.items():
        if hashlib.sha256((REPO / rel).read_bytes()).hexdigest() != expected:
            raise ValueError(f"Engine source differs from measured revision {COMMIT}: {rel}")
    inputs = {k: (ROOT / f"wrds_optionmetrics_ivydb_us_spy_{DATE}_{k}.csv").read_bytes()
              for k in ("base", "high_div")}
    timings, prices = benchmark.remote(inputs)
    out = ROOT / "results" / DATE
    out.mkdir(parents=True, exist_ok=True)
    (out / "h100_prices.npz").write_bytes(prices)
    (out / "h100_timings.json").write_text(json.dumps(timings, indent=2) + "\n")
    print(f"Saved {timings['device']['name']} timings and prices in {out}")
