"""Full-market v16 benchmark: modal run modal_market_8h100.py"""
import hashlib
import io
import json
import os
from pathlib import Path
import sys
import time

import modal

ROOT = Path(os.environ.get("WRDS_BENCHMARK_DIR", Path(__file__).resolve().parent / "work")).expanduser().resolve()
REPO = Path(__file__).resolve().parent.parent.parent
OUT = ROOT / "results/2025-08-28/all_tickers"
COMMIT = "69aa452073aa2c948b8bc2000f3570a517e36f6c"
ENGINE_SHA256 = {
    "engines/v16_cuda_stacked_lr_gpu.py": "e15f77f52e91c12787d3835008b368173ba613fdafcbf3b4aa4a7ac9bf54d0d5",
    "engines/v16_cuda_stacked_lr_gpu.cu": "591617587f7876f15ded4ec026e8229cc44f8958aaad05225b43998edd958c8a",
    "scripts/build/compile_v16_cuda_stacked.py": "cb3a29083ff21f4e0997ae1bcdd7b03b1e1e3ed8632cbb711cffccfc7ae672f8",
}
app = modal.App("wrds-market-aug28-v16-8h100")
image = (modal.Image.from_registry("nvidia/cuda:12.6.2-devel-ubuntu22.04", add_python="3.12")
         .pip_install("numpy==1.26.4", "pandas==2.3.2"))
for source in ("engines/v16_cuda_stacked_lr_gpu.py", "engines/v16_cuda_stacked_lr_gpu.cu",
               "scripts/build/compile_v16_cuda_stacked.py"):
    image = image.add_local_file(REPO/source, "/engine/"+source, copy=True)
image = image.run_commands("python /engine/scripts/build/compile_v16_cuda_stacked.py --arch sm_90")


@app.function(image=image, gpu="H100!:8", cpu=8, timeout=600)
def price_market(blob: bytes):
    import numpy as np
    sys.path.insert(0,"/engine/engines")
    import v16_cuda_stacked_lr_gpu as e
    devices = [e.cuda_device_info(i) for i in range(e.cuda_device_count())]
    if len(devices)!=8 or any("H100" not in d["name"] for d in devices):
        raise RuntimeError(f"Expected eight H100s; got {devices}")
    print("Verified devices:", devices, flush=True)
    with np.load(io.BytesIO(blob), allow_pickle=False) as z:
        args = tuple(z[k] for k in ("cp","S","K","r","T","sigma"))
    n = len(args[0])
    configs = {f"N{i}":dict(nsteps=i,use_adaptive=False) for i in (51,101,201,501,1001)}
    configs.update({f"tol{i:g}":dict(tol=i,use_adaptive=True) for i in (.01,.001,.0001)})
    prices, metrics = {}, {}
    for label,q in (("base",.013),("high_div",.05)):
        arrays = (*args,np.full(n,q))
        for key,config in configs.items():
            run = e.price_batch_cuda_stacked_lr_richardson
            for _ in range(3):
                run(*arrays,**config,num_gpus=8)
            wall,kernel=[],[]
            for _ in range(15 if config["use_adaptive"] else 11):
                start = time.perf_counter_ns()
                timed = run(*arrays,**config,num_gpus=8,return_stats=config["use_adaptive"],return_kernel_ms=True)
                wall.append((time.perf_counter_ns()-start)/1e6)
                kernel.append(timed[-1])
            p=timed[0]
            one=run(*arrays,**config,num_gpus=1)
            finite=np.isfinite(p)
            diff=float(np.max(np.abs(p[finite]-one[finite]))) if finite.any() else None
            tag=f"{label}_{key}"
            prices[tag]=p
            metrics[tag]=dict(wall_ms=wall,kernel_ms=kernel,wall_median_ms=float(np.median(wall)),
                              kernel_median_ms=float(np.median(kernel)),nonfinite=int((~finite).sum()),
                              parity_max_abs=diff,bit_identical=bool(np.array_equal(p.view("u8"),one.view("u8"))))
            print(tag,n,metrics[tag]["wall_median_ms"],"ms; 1/8 max diff",diff,flush=True)
    # Compress after timing. Local rows map one-to-one to the two parquet files.
    pack=io.BytesIO()
    np.savez_compressed(pack,**prices)
    return dict(devices=devices,rows=n,input_sha256=hashlib.sha256(blob).hexdigest(),
                commit=COMMIT,settings=metrics),pack.getvalue()


@app.local_entrypoint()
def main():
    for rel, expected in ENGINE_SHA256.items():
        if hashlib.sha256((REPO / rel).read_bytes()).hexdigest() != expected:
            raise ValueError(f"Engine source differs from measured revision {COMMIT}: {rel}")
    report,prices=price_market.remote((OUT/"engine_inputs.npz").read_bytes())
    for name,data in [("8h100_prices.npz",prices),("8h100_timings.json",(json.dumps(report,indent=2)+"\n").encode())]:
        p=OUT/name
        p.with_suffix(".tmp").write_bytes(data)
        p.with_suffix(".tmp").replace(p)
    print(f"Saved eight-H100 results for {report['rows']:,} contracts per scenario")
