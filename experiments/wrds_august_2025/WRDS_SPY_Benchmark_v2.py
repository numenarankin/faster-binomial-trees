#!/usr/bin/env python3
"""Export an SPY benchmark from WRDS (default: August 28, 2025).

Run `python WRDS_SPY_Benchmark_v2.py` in an environment with wrds, numpy,
and pandas. If prompted, sign in with your WRDS account. The base, high-dividend
and audit CSVs are written under WRDS_BENCHMARK_DIR (default: ./work beside the script) only if one source covers all dates.
For the original benchmark, pass --dates 2025-12-11 2025-12-12.
"""

import argparse
import re
from contextlib import closing
from datetime import date
import os
from pathlib import Path

import numpy as np
import pandas as pd
import wrds
from sqlalchemy.exc import DBAPIError

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--dates", nargs="+", type=date.fromisoformat, default=[date(2025, 8, 28)])
dates = tuple(sorted({d.isoformat() for d in parser.parse_args().dates}))
year = dates[0][:4]
if any(d[:4] != year for d in dates):
    parser.error("Run dates from one calendar year at a time.")

db = wrds.Connection(autoconnect=False)
db.connect()


def query_frame(sql, params=None):
    # Execute through the WRDS connection directly: pandas 2.2's SQL reader
    # requires SQLAlchemy 2, but older WRDS clients require SQLAlchemy 1.4.
    with closing(db.connection.exec_driver_sql(sql, params)) as result:
        return pd.DataFrame.from_records(result.fetchall(), columns=list(result.keys()))


ticker = "SPY"

access = query_frame("""
    SELECT nspname AS schema_name,
           has_schema_privilege(current_user, oid, 'USAGE') AS can_use
    FROM pg_namespace
    WHERE nspname ~ '^(cboe|optionm)'
    ORDER BY nspname
""")
print("WRDS access check")
print(access.to_string(index=False) if len(access) else "No matching schemas listed.")


# ## Find the tables your account can read
# The access check above shows permission to enter a schema. The check below also requires permission to read each table. Full products take priority. A US sample product is eligible only if it contains usable SPY observations on both requested dates.

catalog = query_frame("""
    SELECT n.nspname AS schema_name, c.relname AS table_name, a.attname AS field
    FROM pg_namespace n
    JOIN pg_class c ON c.relnamespace = n.oid
    JOIN pg_attribute a ON a.attrelid = c.oid
    WHERE n.nspname ~ '^(cboe|optionm)'
      AND c.relkind IN ('r','v','m','p','f')
      AND has_schema_privilege(current_user, n.oid, 'USAGE')
      AND has_table_privilege(current_user, c.oid, 'SELECT')
      AND c.relname ~* '^(opt_?contract|opt_?price|eq_?price|iv_?listed|opprcd|secprd)(_?[0-9]{4})?$'
      AND a.attnum > 0 AND NOT a.attisdropped
    ORDER BY n.nspname, c.relname, a.attnum
""")

def normalized(name):
    return name.replace("_", "").lower()

def quoted(name):
    return '"' + name.replace('"', '""') + '"'

def table_for(schemas, name, fields):
    for schema in schemas:
        tables = catalog.loc[catalog.schema_name == schema]
        for target in (normalized(name) + year, normalized(name)):
            for table, group in tables.groupby("table_name"):
                if normalized(table) != target:
                    continue
                columns = {normalized(col): col for col in group.field}
                if all(normalized(col) in columns for col in fields.split()):
                    exprs = [f"{quoted(columns[normalized(col)])} AS {quoted(col)}" for col in fields.split()]
                    path = f"{quoted(schema)}.{quoted(table)}"
                    return "(SELECT " + ", ".join(exprs) + " FROM " + path + ")", f"{schema}.{table}"
    return None, None

cboe_fields = {
    "optcontract": "optid eqid opraroot strike expdate putcall exercise startdate enddate units cash multiplier basketid",
    "optprice": "optid date_ volume bid ask",
    "eqprice": "eqid date_ close_ bid ask",
    "ivlisted": "optid date_ ivmid",
}
ivy_fields = {
    "opprcd": "optionid secid date exdate strike_price cp_flag volume best_bid best_offer impl_volatility ss_flag",
    "secprd": "secid date close",
}

visible = set(catalog.schema_name)
ivy_us = [s for s in ("optionm_all", "optionm", "optionm_us", "optionm_" + year) if s in visible]
providers = [
    ("Cboe Hanweck", ["cboe_eod", "cboe"], cboe_fields, "cboe"),
    ("OptionMetrics IvyDB US", ivy_us, ivy_fields, "ivy"),
    ("Cboe sample", ["cboe_sample"], cboe_fields, "cboe"),
    ("OptionMetrics US sample", ["optionmsamp_us", "optionmsamp"], ivy_fields, "ivy"),
]


def fetch_rows(kind, sources):
    if kind == "cboe":
        sql = f"""
SELECT op.date_ AS quote_date, oc.expdate AS expiration, oc.optid, oc.eqid,
       oc.strike AS strike, oc.putcall, op.volume, op.bid, op.ask,
       ep.close_ AS spot_close, ep.bid AS spot_bid, ep.ask AS spot_ask,
       iv.ivmid AS iv_mid_raw
FROM {sources["optcontract"]} oc
JOIN {sources["optprice"]} op
  ON op.optid = oc.optid AND op.date_ BETWEEN oc.startdate AND oc.enddate
LEFT JOIN {sources["eqprice"]} ep ON ep.eqid = oc.eqid AND ep.date_ = op.date_
LEFT JOIN {sources["ivlisted"]} iv ON iv.optid = op.optid AND iv.date_ = op.date_
WHERE oc.opraroot = %(ticker)s AND op.date_ IN %(dates)s
  AND oc.exercise = 'A' AND oc.putcall IN ('C', 'P')
  AND oc.multiplier = 100 AND oc.units = 100 AND oc.basketid IS NULL
  AND COALESCE(oc.cash, 0) = 0
ORDER BY op.date_, oc.expdate, oc.putcall, oc.strike
"""
        return query_frame(sql, params={"ticker": ticker, "dates": dates})
    # OptionMetrics permanent security ID for the SPY ETF. Strike is in thousandths of a dollar.
    sql = f"""
    SELECT o.date AS quote_date, o.exdate AS expiration, o.optionid AS optid,
           o.secid AS eqid, o.strike_price / 1000.0 AS strike, o.cp_flag AS putcall,
           o.volume, o.best_bid AS bid, o.best_offer AS ask, s.close AS spot_close,
           NULL AS spot_bid, NULL AS spot_ask, o.impl_volatility AS iv_mid_raw
    FROM {sources["opprcd"]} o
    LEFT JOIN {sources["secprd"]} s ON s.secid = o.secid AND s.date = o.date
    WHERE o.secid = %(secid)s AND o.date IN %(dates)s
      AND CAST(o.ss_flag AS text) = '0' AND o.cp_flag IN ('C', 'P')
    ORDER BY o.date, o.exdate, o.cp_flag, o.strike_price
    """
    return query_frame(sql, params={"secid": 109820, "dates": dates})

def prepare_rows(raw):
    raw["quote_date"] = pd.to_datetime(raw["quote_date"]).dt.normalize()
    raw["expiration"] = pd.to_datetime(raw["expiration"]).dt.normalize()
    for col in ["strike", "volume", "bid", "ask", "spot_close", "spot_bid", "spot_ask", "iv_mid_raw"]:
        raw[col] = pd.to_numeric(raw[col], errors="coerce").astype(float)
    raw["days_left"] = (raw["expiration"] - raw["quote_date"]).dt.days
    raw["S"] = raw["spot_close"]
    raw["K"] = raw["strike"]
    raw["T"] = raw["days_left"] / 365
    raw["option_type"] = raw["putcall"].map({"C": "call", "P": "put"})
    raw["sigma"] = raw["iv_mid_raw"]
    raw["r"], raw["q"] = 0.045, 0.013
    good_quote = (raw["bid"] >= 0) & (raw["ask"] >= raw["bid"]) & (raw["ask"] > 0)
    raw["quote_mid"] = ((raw["bid"] + raw["ask"]) / 2).where(good_quote)
    raw["spread"] = (raw["ask"] - raw["bid"]).where(good_quote)
    raw["keep"] = (
        (raw["volume"] > 0) & (raw["days_left"] > 7) &
        (raw[["S", "K", "sigma"]] > 0).all(axis=1) &
        np.isfinite(raw[["S", "K", "sigma"]]).all(axis=1) &
        raw["option_type"].notna()
    )
    return raw

raw = None
messages = []
for provider, schemas, fields, kind in providers:
    selected = {table: table_for(schemas, table, cols) for table, cols in fields.items()}
    missing = [table for table, (query, _) in selected.items() if query is None]
    if missing:
        messages.append(f"{provider}: no readable matching {', '.join(missing)}.")
        continue
    sources = {name: pair[0] for name, pair in selected.items()}
    try:
        candidate = prepare_rows(fetch_rows(kind, sources))
    except DBAPIError as exc:
        # A visible WRDS view can still deny access to its underlying schema.
        if getattr(exc.orig, "pgcode", None) != "42501":
            raise
        messages.append(f"{provider}: {str(exc.orig).strip()}.")
        continue
    usable_dates = set(candidate.loc[candidate["keep"], "quote_date"].dt.strftime("%Y-%m-%d"))
    missing_dates = set(dates) - usable_dates
    if missing_dates:
        messages.append(f"{provider}: no usable SPY rows for {', '.join(sorted(missing_dates))}.")
        continue
    if candidate.duplicated(["quote_date", "optid"]).any():
        messages.append(f"{provider}: duplicate contract-date keys. Excluded from this pull.")
        continue
    raw = candidate
    raw["provider"] = provider
    raw["source_tables"] = ", ".join(pair[1] for pair in selected.values())
    print("Using:", provider, " | ", raw["source_tables"].iloc[0])
    break
print("\n".join(messages))
if raw is None:
    db.close()
    raise SystemExit(f"No matching WRDS source for {', '.join(dates)}. No CSVs were written.")

if raw is not None:
    columns = ["quote_date", "expiration", "S", "K", "T", "sigma", "r", "q", "option_type"]
    base = raw.loc[raw["keep"], columns].sort_values(["quote_date", "T", "option_type", "K"])
    counts = base.groupby(["quote_date", "option_type"]).size()
    print(counts.to_string())
    if set(base["quote_date"].dt.strftime("%Y-%m-%d")) != set(dates):
        raise ValueError("One or more requested dates has no usable contracts.")
    if base.duplicated(["quote_date", "expiration", "K", "option_type"]).any():
        raise ValueError("More than one contract has the same comparison key. Inspect contract IDs.")
    near_spot = base[(base["K"] / base["S"]).between(0.98, 1.02) & base["T"].between(14/365, 90/365)]
    median_iv = near_spot["sigma"].median()
    print("Median near-the-money annualized IV (decimal):", median_iv)
    if ticker == "SPY" and pd.notna(median_iv) and median_iv > 3:
        raise ValueError("Near-the-money SPY implied volatility exceeds 300%. Check the source IV units before exporting.")
    out = Path(os.environ.get("WRDS_BENCHMARK_DIR", Path(__file__).resolve().parent / "work")).expanduser().resolve()
    out.mkdir(parents=True, exist_ok=True)
    vendor_slug = re.sub(r"[^a-z0-9]+", "_", provider.lower()).strip("_")
    stem = f"wrds_{vendor_slug}_{ticker.lower()}_" + "_".join(dates)
    base.to_csv(out / f"{stem}_base.csv", index=False)
    base.assign(q=0.05).to_csv(out / f"{stem}_high_div.csv", index=False)
    raw.to_csv(out / f"{stem}_audit.csv", index=False)
    print("Saved:", f"{stem}_base.csv,", f"{stem}_high_div.csv,", f"{stem}_audit.csv")
    db.close()


# ## Read the outputs
# The base and high-dividend CSVs have Rankin’s nine columns. The audit CSV captures source tables, provider, identifiers, original prices and the keep flag. OptionMetrics spot bid/ask are left blank because its high/low fields have a different meaning. The two dividend assumptions are 1.3% and 5%; the rate is 4.5% in both. Any new vendor input set needs its own reference prices.
#
# If the notebook finds no usable source, the run finishes after the access report. Booth lists [OptionMetrics through WRDS](https://www.chicagobooth.edu/research/fama-miller/data). The Fama-Miller Center can help with account entitlements. Rankin’s original [public data instructions](https://github.com/numenarankin/faster-binomial-trees#93-acquiring-raw-data-and-building-benchmark-parquet-datasets) remain available for reproducing the published benchmark.
