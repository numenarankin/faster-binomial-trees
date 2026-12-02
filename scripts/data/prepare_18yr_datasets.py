"""Build compact 18-year real-market ETF option Parquet datasets for GPU scaling runs.

Source data:
    https://github.com/lambdaclass/options_portfolio_backtester/releases/tag/data-v1
    Expected files in `--raw-dir`:
      - SPY_options.parquet, SPY_underlying.parquet
      - QQQ_options.parquet, QQQ_underlying.parquet
      - IWM_options.parquet, IWM_underlying.parquet

Outputs in `--out-dir`:
    - spy_18yr_vol_gt_0.parquet (10,551,756 actively traded SPY quotes, 2008-2025)
    - spy_qqq_iwm_18yr.parquet  (53,407,063 total clean quotes; 20,700,054 with volume > 0)

Usage (from `faster-binomial-trees/`):
    python3 scripts/prepare_18yr_datasets.py --raw-dir ../data/raw --out-dir ../data/processed
"""

from __future__ import annotations

import argparse
from pathlib import Path
import urllib.request

import duckdb

RELEASE_BASE = (
    "https://github.com/lambdaclass/options_portfolio_backtester/releases/download/data-v1"
)
SYMBOLS = (
    ("SPY", 0.013),
    ("QQQ", 0.006),
    ("IWM", 0.014),
)
DEFAULT_R = 0.045


def download_raw_files(raw_dir: Path) -> None:
    raw_dir.mkdir(parents=True, exist_ok=True)
    for sym, _ in SYMBOLS:
        for suffix in ("options", "underlying"):
            fname = f"{sym}_{suffix}.parquet"
            dest = raw_dir / fname
            if dest.exists():
                print(f"Exists: {dest}")
                continue
            url = f"{RELEASE_BASE}/{fname}"
            print(f"Downloading {url} -> {dest} ...")
            urllib.request.urlretrieve(url, dest)


def build_datasets(raw_dir: Path, out_dir: Path, r_rate: float = DEFAULT_R) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect()

    spy_opts = str(raw_dir / "SPY_options.parquet")
    spy_und = str(raw_dir / "SPY_underlying.parquet")
    spy_out = out_dir / "spy_18yr_vol_gt_0.parquet"

    print(f"Building {spy_out} ...")
    con.execute(
        f"""
        COPY (
            SELECT
                CASE WHEN UPPER(o.type) IN ('C', 'CALL') THEN CAST(1 AS TINYINT)
                     ELSE CAST(-1 AS TINYINT) END AS cp,
                CAST(u.adjusted_close AS FLOAT) AS S,
                CAST(o.strike AS FLOAT) AS K,
                CAST(DATEDIFF('day', CAST(o.quotedate AS DATE), CAST(o.expiration AS DATE)) / 365.0 AS FLOAT) AS T,
                CAST(o.impliedvol AS FLOAT) AS sigma
            FROM read_parquet('{spy_opts}') o
            JOIN read_parquet('{spy_und}') u
              ON CAST(o.quotedate AS DATE) = CAST(u.date AS DATE)
            WHERE o.volume > 0
              AND u.adjusted_close > 0
              AND o.strike > 0
              AND o.impliedvol > 0
              AND DATEDIFF('day', CAST(o.quotedate AS DATE), CAST(o.expiration AS DATE)) > 0
              AND ISFINITE(u.adjusted_close)
              AND ISFINITE(o.strike)
              AND ISFINITE(o.impliedvol)
        ) TO '{spy_out}' (FORMAT PARQUET, COMPRESSION ZSTD, ROW_GROUP_SIZE 1000000);
        """
    )

    union_parts = []
    for sym, q_val in SYMBOLS:
        opts_p = raw_dir / f"{sym}_options.parquet"
        und_p = raw_dir / f"{sym}_underlying.parquet"
        if not (opts_p.exists() and und_p.exists()):
            raise FileNotFoundError(
                f"Missing raw Parquet files for {sym} in {raw_dir}. Pass --download to fetch them."
            )
        union_parts.append(
            f"""
            SELECT
                CASE WHEN UPPER(o.type) IN ('C', 'CALL') THEN CAST(1 AS TINYINT)
                     ELSE CAST(-1 AS TINYINT) END AS cp,
                CAST(u.adjusted_close AS FLOAT) AS S,
                CAST(o.strike AS FLOAT) AS K,
                CAST(DATEDIFF('day', CAST(o.quotedate AS DATE), CAST(o.expiration AS DATE)) / 365.0 AS FLOAT) AS T,
                CAST(o.impliedvol AS FLOAT) AS sigma,
                CAST({q_val} AS FLOAT) AS q,
                (COALESCE(o.volume, 0) > 0) AS has_vol
            FROM read_parquet('{opts_p}') o
            JOIN read_parquet('{und_p}') u
              ON CAST(o.quotedate AS DATE) = CAST(u.date AS DATE)
            WHERE u.adjusted_close > 0
              AND o.strike > 0
              AND o.impliedvol > 0
              AND DATEDIFF('day', CAST(o.quotedate AS DATE), CAST(o.expiration AS DATE)) > 0
              AND ISFINITE(u.adjusted_close)
              AND ISFINITE(o.strike)
              AND ISFINITE(o.impliedvol)
            """
        )

    all_out = out_dir / "spy_qqq_iwm_18yr.parquet"
    print(f"Building {all_out} ...")
    con.execute(
        f"""
        COPY (
            {' UNION ALL '.join(union_parts)}
        ) TO '{all_out}' (FORMAT PARQUET, COMPRESSION ZSTD, ROW_GROUP_SIZE 1000000);
        """
    )

    spy_cnt = con.execute(f"SELECT COUNT(*) FROM read_parquet('{spy_out}')").fetchone()[0]
    all_cnt, vol_cnt = con.execute(
        f"SELECT COUNT(*), SUM(CASE WHEN has_vol THEN 1 ELSE 0 END) FROM read_parquet('{all_out}')"
    ).fetchone()
    print(f"Done (r={r_rate}):")
    print(f"  {spy_out.name}: {spy_cnt:,} rows ({spy_out.stat().st_size / (1024**2):.2f} MiB)")
    print(
        f"  {all_out.name}: {all_cnt:,} total rows, {vol_cnt:,} vol>0 rows "
        f"({all_out.stat().st_size / (1024**2):.2f} MiB)"
    )


def main() -> None:
    root = Path(__file__).resolve().parent.parent.parent
    parser = argparse.ArgumentParser(description="Prepare 18-year SPY/QQQ/IWM Parquet files")
    parser.add_argument("--raw-dir", type=Path, default=root.parent / "data" / "raw")
    parser.add_argument("--out-dir", type=Path, default=root.parent / "data" / "processed")
    parser.add_argument("--download", action="store_true", help="Download raw Parquet files from GitHub release")
    args = parser.parse_args()

    if args.download:
        download_raw_files(args.raw_dir)
    build_datasets(args.raw_dir, args.out_dir)


if __name__ == "__main__":
    main()
