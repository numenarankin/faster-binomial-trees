# August 28, 2025: American option pricing on WRDS chains

We tested the [v16 FP64 CUDA engine at revision `69aa452`](https://github.com/numenarankin/faster-binomial-trees/tree/69aa452073aa2c948b8bc2000f3570a517e36f6c) on a single trading day from OptionMetrics IvyDB US. This is a new benchmark, not a replication of the December 11–12 SPY benchmark. The accessible WRDS 2025 option-price file ended August 29, and the full Cboe Hanweck EOD product was unavailable to the research account.

## What ran

- **SPY:** 3,486 of 8,752 contract quotes qualified: 1,551 calls and 1,935 puts. We timed the full chain on one NVIDIA H100 80 GB. [GPU run](https://modal.com/apps/rankin/main/ap-yAO6kkyaEDG4YPoJuF03eT) · [all 16 scores](published/h100_scores.csv).
- **US-listed stocks, ETFs and ADRs/ADSs:** 225,870 contracts (130,108 calls, 95,762 puts) across 4,047 security IDs, or 4,043 base ticker strings because some stocks have multiple share classes. The input comprises 175,213 common-stock, 40,567 ETF and 10,090 ADR/ADS contracts. All 3,486 SPY observations match the single-ticker experiment. [Universe counts](published/all_tickers/universe.json).
- **Market hardware:** The engine divided each real chain across **eight H100 80 GB GPUs on one host**, not eight copies of SPY. We verified device identities and compared every output with the same configuration on one GPU: all were finite and bit-identical. This parity test is not a measured speedup. [GPU run](https://modal.com/apps/rankin/main/ap-JPVmZc7316Con5u2tE9ZpK) · [all 16 scores](published/all_tickers/8h100_scores.csv).

## How fast at a specified accuracy?

All errors below are **US dollars per share**, scored against independent American PDE prices for every observation. Both scenarios use `r = 4.5%`; `q = 1.3%` (base) and `5%` (high) are hypothetical common yields, not vendor dividend estimates. Wall times are medians after 3 warm-ups (11 fixed-step or 15 adaptive repetitions); they exclude cloud startup, data preparation and reference computation.

| Chain and yield | Fastest tested at RMS ≤ $0.01 | Warm wall | RMS | P99 absolute | Max absolute |
|---|---|---:|---:|---:|---:|
| SPY, base (1 H100) | 51 steps | 0.168 ms | $0.006441 | $0.013265 | $0.166073 |
| SPY, high (1 H100) | 51 steps | 0.165 ms | $0.004208 | $0.012548 | $0.137652 |
| Market, base (8 H100s) | 51 steps | 1.098 ms | $0.002299 | $0.005668 | $0.216981 |
| Market, high (8 H100s) | 51 steps | 1.075 ms | $0.001854 | $0.005352 | $0.190101 |

At 51 steps **99.58%** of market base prices and **99.61%** of market high-dividend prices were within one cent. For SPY alone, the fastest tested setting to meet the one-cent **P99** target was 101 steps under both yields (0.225 and 0.220 ms).

### One-tenth of a penny ($0.001): market, eight H100s

| Meaning of tolerance | Base: configuration / warm time | High: configuration / warm time | Both scenarios |
|---|---|---|---:|
| Set the adaptive engine parameter `tol=0.001` | adaptive / 8.453 ms | adaptive / 8.146 ms | **16.599 ms** |
| Fastest tested configuration with measured RMS ≤ $0.001 | 201 steps / 2.742 ms | 101 steps / 1.406 ms | **4.148 ms** |
| Fastest tested configuration with measured P99 absolute error ≤ $0.001 | 201 steps / 2.742 ms | 201 steps / 2.846 ms | **5.588 ms** |

Totals sum the two separately measured medians using unrounded values, not the elapsed time of a single combined call. No tested configuration kept **every** market price within $0.001. No CPU pricing baseline was timed on these August data.

## Inputs and validation

The market pull uses `optionm_all.opprcd2025`, `secprd2025`, `securd`, `opinfd` and `secnmd`. It selects 100-share standard-settlement calls and puts on non-index American-style common stocks, ETFs and ADRs/ADSs, and uses the ticker and class in force on the quote date. From 1,656,038 raw contract quotes, 1,539,318 belonged to the audit universe. Positive volume, more than seven calendar days to expiry and positive finite spot, strike and implied volatility reduce this to 225,870. Spot is the underlying's unadjusted close, strike is in dollars, time is calendar days/365, and implied volatility is an annualized decimal.

We recomputed the repository's independent Richardson-extrapolated finite-difference oracle separately for every contract and yield. The market [CPU reference run](https://modal.com/apps/rankin/main/ap-AqXwsZWMCWpWM7oIRT9UDE) produced 451,740 reference prices. Successive-grid RMS differences were $0.000000756 (base) and $0.000000632 (high); no contract exceeded $0.00002 between its two final refinements. This checks self-convergence, not an absolute error guarantee. [Market convergence](published/all_tickers/market_oracle_checks.json) · [SPY convergence](published/oracle_checks.json) · [SPY overlap checks](published/all_tickers/spy_overlap_checks.json).

## Reproduce

The [published snapshots](published/) are readable without a WRDS or Modal account. They contain aggregate scores, actual device metadata, warm repeats, universe counts and validation checks. Licensed vendor records, per-contract price vectors, credentials and execution logs are not included. The repository's code license does not license OptionMetrics data.

From this directory, use Python 3.12 with `numpy`, `pandas`, `pyarrow`, `psycopg2-binary`, `wrds` and compatible SQLAlchemy installed. For the cloud runs use the Modal CLI (`modal==1.7.0` was used) and [browser authentication](https://modal.com/docs/reference/cli/token). The local reference driver uses `uv`, a C compiler and OpenMP (`brew install libomp` on Apple Silicon; `OPENMP_PREFIX` can override its prefix). See [Modal GPU selection](https://modal.com/docs/guide/gpu) for the strict H100 requests. The scripts default to the git-ignored `work/` below this directory; set `WRDS_BENCHMARK_DIR` to use an existing work directory.

```bash
# WRDS account with IvyDB US access; for libpq set PGUSER to your username
# and use your existing password file. No login details go into the repo.
python WRDS_SPY_Benchmark_v2.py --dates 2025-08-28
python wrds_market_pull.py

# Independent reference and timed pricing stages may run concurrently.
uv run --managed-python --python 3.12 wrds_oracle.py
modal run modal_wrds_h100.py
python score_wrds_h100.py

modal run modal_market_8h100.py
uv run --no-project --python 3.12 --with modal==1.7.0 --with numpy==1.26.4 modal run modal_market_oracle.py
python score_market_8h100.py
```

`wrds_market_pull.py` needs the SPY base export for its overlap check; `score_market_8h100.py` also needs both SPY references. Fresh results are written under `work/results/2025-08-28/`, not over `published/`. The public market score snapshot omits the two identifiers for individual worst-error contracts; the local scorer retains them. The [original WRDS notebook](WRDS_SPY_Benchmark_v2.ipynb) is archived for the December specification; the Python driver above is the version used for August.

**Acknowledgment:** We acknowledge OptionMetrics and the Fama-Miller Center for Research in Finance at Chicago Booth. Wharton Research Data Services (WRDS) was used in preparing this August 2025 American option pricing benchmark. This service and the data available thereon constitute valuable intellectual property and trade secrets of WRDS and/or its third-party suppliers.
