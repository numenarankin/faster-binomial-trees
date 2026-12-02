"""Build clean benchmark option chain Parquet slices from raw SPY data.

Reads data/raw/SPY_options.parquet and data/raw/SPY_underlying.parquet, joins on
quote date, selects two dense recent trading dates (2025-12-11 and 2025-12-12)
filtered to actively traded valid contracts (volume > 0, T > 7/365, positive
finite strike, spot, and implied volatility), normalizes columns, and writes:
  - data/processed/benchmark_chain.parquet (r=0.045, q=0.013)
  - data/processed/benchmark_chain_high_div.parquet (r=0.045, q=0.05)
"""

from pathlib import Path
import duckdb
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent.parent
DATA_DIR = ROOT.parent / "data"
RAW_DIR = DATA_DIR / "raw"
PROC_DIR = DATA_DIR / "processed"

DATES = ("2025-12-11", "2025-12-12")
R_RATE = 0.045
Q_BASE = 0.013
Q_HIGH_DIV = 0.05
MIN_DAYS_TO_EXPIRY = 7

COLUMNS = [
    "quote_date",
    "expiration",
    "S",
    "K",
    "T",
    "sigma",
    "r",
    "q",
    "option_type",
]


def load_clean_slice() -> pd.DataFrame:
    opts_path = str(RAW_DIR / "SPY_options.parquet")
    und_path = str(RAW_DIR / "SPY_underlying.parquet")
    date_list = ", ".join(f"DATE '{d}'" for d in DATES)

    query = f"""
    SELECT
        CAST(o.date AS DATE) AS quote_date,
        CAST(o.expiration AS DATE) AS expiration,
        CAST(u.close AS DOUBLE) AS S,
        CAST(o.strike AS DOUBLE) AS K,
        CAST((CAST(o.expiration AS DATE) - CAST(o.date AS DATE)) AS DOUBLE) / 365.0 AS T,
        CAST(o.implied_volatility AS DOUBLE) AS sigma,
        CAST({R_RATE} AS DOUBLE) AS r,
        CAST({Q_BASE} AS DOUBLE) AS q,
        lower(o.type) AS option_type
    FROM read_parquet('{opts_path}') o
    INNER JOIN read_parquet('{und_path}') u
        ON CAST(o.date AS DATE) = CAST(u.date AS DATE)
    WHERE CAST(o.date AS DATE) IN ({date_list})
      AND o.implied_volatility IS NOT NULL
      AND NOT isnan(o.implied_volatility)
      AND NOT isinf(o.implied_volatility)
      AND o.implied_volatility > 0
      AND o.strike IS NOT NULL AND o.strike > 0
      AND u.close IS NOT NULL AND u.close > 0
      AND o.volume > 0
      AND lower(o.type) IN ('call', 'put')
      AND (CAST(o.expiration AS DATE) - CAST(o.date AS DATE)) > {MIN_DAYS_TO_EXPIRY}
    ORDER BY quote_date, T, option_type, K
    """

    con = duckdb.connect()
    df = con.execute(query).df()
    con.close()

    df = df[COLUMNS].copy()
    return df


def verify_df(df: pd.DataFrame, label: str) -> None:
    num_cols = ["S", "K", "T", "sigma", "r", "q"]
    nan_count = int(df.isna().sum().sum())
    inf_count = int(np.isinf(df[num_cols].to_numpy()).sum())
    assert nan_count == 0, f"{label}: found {nan_count} NaNs"
    assert inf_count == 0, f"{label}: found {inf_count} Infs"
    assert (df["T"] > 7.0 / 365.0).all(), f"{label}: found T <= 7/365"
    assert (df["sigma"] > 0).all(), f"{label}: found sigma <= 0"
    assert (df["S"] > 0).all() and (df["K"] > 0).all(), f"{label}: non-positive S or K"
    assert set(df["option_type"].unique()) == {"call", "put"}, f"{label}: unexpected option_type"

    counts = df["option_type"].value_counts().to_dict()
    dates = sorted(df["quote_date"].dt.strftime("%Y-%m-%d").unique().tolist())
    print(f"[{label}]")
    print(f"  rows:        {len(df):,}")
    print(f"  dates:       {dates}")
    print(f"  call/put:    call={counts.get('call', 0):,}, put={counts.get('put', 0):,}")
    print(f"  T range:     [{df['T'].min():.6f}, {df['T'].max():.6f}]")
    print(f"  sigma range: [{df['sigma'].min():.6f}, {df['sigma'].max():.6f}]")
    print(f"  r, q:        r={df['r'].iloc[0]}, q={df['q'].iloc[0]}")
    print(f"  NaN / Inf:   {nan_count} / {inf_count}")


def main() -> None:
    PROC_DIR.mkdir(parents=True, exist_ok=True)
    df_base = load_clean_slice()
    out_base = PROC_DIR / "benchmark_chain.parquet"
    df_base.to_parquet(out_base, index=False)
    verify_df(pd.read_parquet(out_base), out_base.name)

    df_high = df_base.copy()
    df_high["q"] = Q_HIGH_DIV
    out_high = PROC_DIR / "benchmark_chain_high_div.parquet"
    df_high.to_parquet(out_high, index=False)
    verify_df(pd.read_parquet(out_high), out_high.name)


if __name__ == "__main__":
    main()
