"""Score every August market price, not a sampled panel. Run with Anaconda Python."""
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(os.environ.get("WRDS_BENCHMARK_DIR", Path(__file__).resolve().parent / "work")).expanduser().resolve()
OUT=ROOT/"results/2025-08-28/all_tickers"


def main():
    time=json.loads((OUT/"8h100_timings.json").read_text())
    checks=json.loads((OUT/"market_oracle_checks.json").read_text())
    digest=hashlib.sha256((OUT/"engine_inputs.npz").read_bytes()).hexdigest()
    assert digest==checks["input_sha256"]==time["input_sha256"]
    assert len(time["devices"])==8 and all("H100" in d["name"] for d in time["devices"])
    rows=[]; validation={}
    keys=["quote_date","expiration","option_type","K"]
    with (np.load(OUT/"engine_inputs.npz",allow_pickle=False) as inp,
          np.load(OUT/"market_reference.npz",allow_pickle=False) as ref,
          np.load(OUT/"8h100_prices.npz",allow_pickle=False) as gpu):
        for label in ("base","high_div"):
            b=pd.read_parquet(OUT/f"{label}.parquet")
            for col in ("S","K","T","r","sigma"):
                assert np.array_equal(b[col],inp[col])
            assert np.array_equal(np.where(b.option_type=="call",1,-1),inp["cp"])
            assert b.q.eq(.013 if label=="base" else .05).all()
            y=ref[label]
            assert y.shape==(len(b),) and np.isfinite(y).all()
            b["ref_price"]=y
            b["oracle_grid_delta"]=ref[label+"_delta"]
            b["oracle_final_grid"]=ref[label+"_grid"]
            # Compare the overlapping SPY reference against the independent Mac build.
            old=pd.read_csv(OUT.parent/f"{label}_reference.csv")
            comp=b[b.secid==109820].merge(old,on=keys,validate="1:1",suffixes=("","_spy"))
            assert len(comp)==len(old)==3486
            delta_spy=comp.ref_price-comp.ref_price_spy
            validation[label]={"spy_overlap":len(comp),"spy_reference_rms_difference":float(np.mean(delta_spy**2)**.5),
                               "spy_reference_max_difference":float(delta_spy.abs().max())}
            for tag,v in time["settings"].items():
                scenario,setting=tag.rsplit("_",1)
                if label!=scenario: continue
                p=gpu[tag]
                assert v["bit_identical"] and v["nonfinite"]==0 and np.isfinite(p).all() and p.shape==y.shape
                diff=p-y
                b[setting]=p
                i=int(np.argmax(np.abs(diff)))
                rows.append(dict(scenario=label,setting=setting,rows=len(p),median_wall_ms=v["wall_median_ms"],
                                 median_kernel_ms=v["kernel_median_ms"],rms=float(np.mean(diff**2)**.5),
                                 p99_abs=float(np.quantile(np.abs(diff),.99)),max_abs=float(abs(diff[i])),
                                 worst_ticker=b.ticker.iloc[i],worst_optionid=int(b.optionid.iloc[i]),
                                 within_cent=float(np.mean(np.abs(diff)<=.01)),parity_max_abs=v["parity_max_abs"]))
            tmp=OUT/f"{label}_prices.tmp"
            b.to_parquet(tmp,index=False,compression="zstd")
            tmp.replace(OUT/f"{label}_prices.parquet")
    f=pd.DataFrame(rows)
    assert f.groupby("scenario").size().to_dict()=={"base":8,"high_div":8}
    f.to_csv(OUT/"8h100_scores.csv",index=False)
    (OUT/"spy_overlap_checks.json").write_text(json.dumps(validation,indent=2)+"\n")
    print(f.to_string(index=False),flush=True)
    print("Oracle grid convergence:",checks["regimes"])
    print("SPY overlap:",validation)


if __name__=="__main__":
    main()
