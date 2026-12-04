"""Recompute Rankin's independent PDE oracle for all market rows on CPUs.

uv run --no-project --with modal==1.7.0 --with numpy==1.26.4 --python 3.12 modal run modal_market_oracle.py
"""
import hashlib
import io
import json
import os
from pathlib import Path
import sys

import modal
import numpy as np

ROOT = Path(os.environ.get("WRDS_BENCHMARK_DIR", Path(__file__).resolve().parent / "work")).expanduser().resolve()
OUT = ROOT / "results/2025-08-28/all_tickers"
SRC = Path(__file__).resolve().parent.parent.parent / "scripts/data/_reference_oracle.pyx"
app = modal.App("wrds-market-aug28-pde-reference")
image = (modal.Image.debian_slim(python_version="3.12").apt_install("build-essential")
         .pip_install("numpy==1.26.4","Cython==3.1.3","setuptools==80.9.0")
         .add_local_file(SRC,"/oracle/_reference_oracle.pyx",copy=True)
         .run_commands("""cd /oracle && CFLAGS="-O3 -fopenmp -I$(python -c 'import numpy;print(numpy.get_include())')" LDFLAGS="-fopenmp" cythonize -3 -i _reference_oracle.pyx"""))
CHUNK=1024


@app.function(image=image,cpu=4,max_containers=48,timeout=1800,retries=1)
def oracle_chunk(task):
    sys.path.insert(0,"/oracle")
    import _reference_oracle as oracle
    start,common=task
    result={}
    for label,q in (("base",.013),("high_div",.05)):
        cp,s,k,r,t,sig=common
        args=(*common,np.full(len(cp),q))
        def prices(grid,idx):
            return oracle.pde_cn_bs_richardson_batch(
                *(a[idx] for a in args),nx_coarse=grid,m_coarse=grid//5,
                exercise="american",n_threads=4)[0]
        prev=prices(1000,slice(None))
        ref=prices(2000,slice(None))
        delta=np.abs(ref-prev)
        grid_used=np.full(len(cp),2000,dtype=np.int32)
        for grid in (4000,8000,16000,32000):
            idx=np.flatnonzero(delta>1.5e-5)
            if not len(idx):
                break
            fine=prices(grid,idx)
            delta[idx]=np.abs(fine-ref[idx])
            ref[idx]=fine
            grid_used[idx]=grid
        if (not np.isfinite(ref).all() or not np.isfinite(delta).all() or
                np.any(ref<np.maximum(0,cp*(s-k))-1e-9) or
                np.any(ref<oracle.bsm_european_batch(*args)-1e-9) or
                np.any(ref>np.where(cp==1,s,k)+1e-9)):
            raise RuntimeError(f"Oracle bounds/finite failure: {start}, {label}")
        result[label],result[label+"_delta"],result[label+"_grid"]=ref,delta,grid_used
    return start,result


@app.local_entrypoint()
def main():
    digest=hashlib.sha256((OUT/"engine_inputs.npz").read_bytes()).hexdigest()
    tag=hashlib.sha256((digest+hashlib.sha256(SRC.read_bytes()).hexdigest()+
                        hashlib.sha256(Path(__file__).read_bytes()).hexdigest()).encode()).hexdigest()[:16]
    cache=OUT/"oracle_chunks"/tag
    cache.mkdir(parents=True,exist_ok=True)
    with np.load(OUT/"engine_inputs.npz",allow_pickle=False) as z:
        arrays=tuple(z[k] for k in ("cp","S","K","r","T","sigma"))
    starts=list(range(0,len(arrays[0]),CHUNK))
    rest=[i for i in starts if not (cache/f"{i}.npz").exists()]
    tasks=((i,tuple(a[i:i+CHUNK] for a in arrays)) for i in rest)
    for done,(i,result) in enumerate(oracle_chunk.map(tasks,order_outputs=False),1):
        buf=io.BytesIO()
        np.savez_compressed(buf,**result)
        tmp=cache/f"{i}.tmp"
        tmp.write_bytes(buf.getvalue())
        tmp.replace(cache/f"{i}.npz")
        if done%10==0 or done==len(rest):
            print(f"Reference chunks {len(starts)-len(rest)+done}/{len(starts)}",flush=True)
    pieces={}
    for i in starts:
        with np.load(cache/f"{i}.npz",allow_pickle=False) as z:
            for key in z.files:
                pieces.setdefault(key,[]).append(z[key])
    all_refs={k:np.concatenate(v) for k,v in pieces.items()}
    out=OUT/"market_reference.npz"
    buf=io.BytesIO()
    np.savez_compressed(buf,**all_refs)
    out.with_suffix(".tmp").write_bytes(buf.getvalue())
    out.with_suffix(".tmp").replace(out)
    report={"input_sha256":digest,"oracle_sha256":hashlib.sha256(SRC.read_bytes()).hexdigest(),"regimes":{}}
    for label in ("base","high_div"):
        delta=all_refs[label+"_delta"]
        report["regimes"][label]=dict(rows=len(delta),grid_rms=float(np.mean(delta**2)**.5),
                                     grid_max=float(delta.max()),above_2e_5=int((delta>2e-5).sum()))
    (OUT/"market_oracle_checks.json").write_text(json.dumps(report,indent=2)+"\n")
    print(report,flush=True)
