"""Export the Aug 28 American stock/ADR/ETF universe. Uses libpq's PGUSER/.pgpass."""
import json
import os
from pathlib import Path
import tempfile

import numpy as np
import pandas as pd
import psycopg2
import pyarrow as pa
import pyarrow.parquet as pq

DATE = "2025-08-28"
ROOT = Path(os.environ.get("WRDS_BENCHMARK_DIR", Path(__file__).resolve().parent / "work")).expanduser().resolve()
OUT = ROOT / "results" / DATE / "all_tickers"
SQL = """
WITH symbols AS MATERIALIZED (
    SELECT s.secid::int, n.ticker, n.class AS share_class, s.issue_type,
           p.close::float8 AS spot
    FROM optionm_all.securd s JOIN optionm_all.opinfd i USING (secid)
    JOIN optionm_all.secprd2025 p USING (secid)
    LEFT JOIN LATERAL (
        SELECT ticker, class FROM optionm_all.secnmd
        WHERE secid=s.secid AND effect_date <= p.date ORDER BY effect_date DESC LIMIT 1
    ) n ON true
    WHERE p.date=%(date)s AND i.exercise_style='A' AND s.index_flag='0'
      AND s.issue_type IN ('0','F','%%')
)
SELECT o.date AS quote_date, o.exdate AS expiration, o.secid::int, s.ticker,
       s.share_class, s.issue_type, o.optionid::bigint, o.cp_flag, s.spot AS "S",
       o.strike_price/1000.0 AS "K", o.impl_volatility AS sigma, o.volume::bigint,
       o.best_bid AS bid, o.best_offer AS ask
FROM optionm_all.opprcd2025 o JOIN symbols s USING(secid)
WHERE o.date=%(date)s AND o.cp_flag IN ('C','P') AND o.ss_flag='0' AND o.contract_size=100
ORDER BY o.secid, o.optionid
"""


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    dtype = {k: "string" for k in ("quote_date","expiration","ticker","share_class","issue_type","cp_flag")}
    dtype.update({k: "float64" for k in ("S","K","sigma","bid","ask")})
    dtype.update(secid="int64", optionid="int64", volume="Int64")
    with tempfile.TemporaryDirectory(dir=OUT) as tmpdir:
        tmp = Path(tmpdir)
        with psycopg2.connect(host="wrds-pgdata.wharton.upenn.edu", port=9737, dbname="wrds",
                              sslmode="require") as db, db.cursor() as c:
            c.execute("SELECT count(*) FROM optionm_all.opprcd2025 WHERE date=%s", (DATE,))
            all_raw = c.fetchone()[0]
            with (tmp/"raw.csv").open("wb") as file:
                c.copy_expert("COPY (" + c.mogrify(SQL, {"date": DATE}).decode() + ") TO STDOUT WITH CSV HEADER", file)
        kept, audit_rows = [], 0
        writer = None
        try:
            for f in pd.read_csv(tmp/"raw.csv", chunksize=50000, dtype=dtype,
                                 keep_default_na=False, na_values=[""]):
                days = (pd.to_datetime(f.expiration) - pd.to_datetime(f.quote_date)).dt.days
                f["T"], f["r"], f["q"] = days/365, .045, .013
                f["option_type"] = f.cp_flag.map({"C":"call","P":"put"})
                f["keep"] = ((f.volume.fillna(0)>0) & (days>7) & (f[["S","K","sigma"]]>0).all(axis=1)
                             & np.isfinite(f[["S","K","sigma"]]).all(axis=1))
                good = (f.bid>=0) & (f.ask>=f.bid) & (f.ask>0)
                f["quote_mid"], f["spread"] = ((f.bid+f.ask)/2).where(good), (f.ask-f.bid).where(good)
                tab = pa.Table.from_pandas(f, preserve_index=False)
                if writer is None:
                    writer = pq.ParquetWriter(tmp/"audit.parquet", tab.schema, compression="zstd")
                writer.write_table(tab)
                kept.append(f.loc[f.keep].copy())
                audit_rows += len(f)
        finally:
            if writer: writer.close()
        f = pd.concat(kept, ignore_index=True)
        assert not f.duplicated(["quote_date","optionid"]).any() and set(f.quote_date)=={DATE}
        assert f.ticker.notna().all() and set(f.cp_flag)=={"C","P"}
        spy = pd.read_csv(ROOT/f"wrds_optionmetrics_ivydb_us_spy_{DATE}_base.csv")
        key = ["expiration","option_type","K"]
        def ordered(frame):
            return frame.sort_values(key)[spy.columns].reset_index(drop=True)
        pd.testing.assert_frame_equal(ordered(f[f.secid==109820]), ordered(spy),
                                      check_dtype=False, atol=1e-12, rtol=1e-12)
        cols = ["secid","ticker","share_class","issue_type","optionid",*spy.columns]
        base = f[cols].copy()
        for label, q in [("base",.013),("high_div",.05)]:
            base.assign(q=q).to_parquet(tmp/f"{label}.parquet", index=False, compression="zstd")
        # Modal receives only numeric engine inputs, in the exact local Parquet order.
        np.savez_compressed(tmp/"engine_inputs.npz", cp=np.where(f.cp_flag=="C",1,-1).astype("int8"),
                            **{k:f[k].to_numpy(dtype="float64") for k in ("S","K","r","T","sigma")})
        counts = dict(date=DATE, provider="OptionMetrics IvyDB US", market_raw=all_raw,
                      standard_stock_adr_etf_audit=audit_rows, kept=len(f), underlyings=f.secid.nunique(),
                      ticker_class_pairs=len(f[["ticker","share_class"]].drop_duplicates()),
                      calls=int((f.cp_flag=="C").sum()), puts=int((f.cp_flag=="P").sum()),
                      by_issue_type=f.groupby("issue_type").size().to_dict(),
                      spy_matches=len(spy))
        (tmp/"universe.json").write_text(json.dumps(counts,indent=2)+"\n")
        for name in ("audit.parquet","base.parquet","high_div.parquet","engine_inputs.npz","universe.json"):
            (tmp/name).replace(OUT/name)
        print(json.dumps(counts,indent=2))


if __name__=="__main__":
    main()
