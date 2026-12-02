"""Step 2 CLI driver: compute, cross-validate, and atomically freeze ref_price.

Runs the compiled Cython + OpenMP Quadratic-Graded Rannacher Crank-Nicolson +
Brennan-Schwartz PDE Richardson oracle (default) or optional QuantLib engine,
executes the full multi-engine cross-validation suite (PDE self-convergence,
European BSM exactness, plain stabilized Leisen-Reimer + Richardson, Tian BBSR,
pure-SciPy Howard policy iteration, American put-call symmetry, and no-arbitrage
bounds), atomically updates all 4 processed Parquet datasets, and writes a JSON
audit report outside faster-binomial-trees/.
"""

import argparse
import json
import math
import os
from pathlib import Path
import sys
import time

import numpy as np
import pandas as pd
from scipy.linalg import solve_banded

ROOT = Path(__file__).resolve().parent.parent.parent
SCRIPTS_DIR = ROOT / "scripts"
PROC_DIR = ROOT.parent / "data" / "processed"
DEFAULT_REPORT = ROOT.parent / "results" / "step-02-reference-validation.json"

BASE_PATH = PROC_DIR / "benchmark_chain.parquet"
HIGH_DIV_PATH = PROC_DIR / "benchmark_chain_high_div.parquet"
SUBSET_BASE_PATH = PROC_DIR / "stratified_100_chain.parquet"
SUBSET_HIGH_DIV_PATH = PROC_DIR / "stratified_100_high_div.parquet"

sys.path.insert(0, str(SCRIPTS_DIR))
import _reference_oracle as oracle  # noqa: E402
from accuracy_metrics import compute_error_metrics  # noqa: E402

EXTREME_SPY_INDICES = (0, 51, 3844, 3974, 4077, 5429, 8167)


def df_to_arrays(df: pd.DataFrame):
    callput = np.where(df["option_type"].to_numpy() == "call", 1, -1).astype(np.int8)
    S = np.ascontiguousarray(df["S"].to_numpy(dtype=np.float64))
    K = np.ascontiguousarray(df["K"].to_numpy(dtype=np.float64))
    r = np.ascontiguousarray(df["r"].to_numpy(dtype=np.float64))
    T = np.ascontiguousarray(df["T"].to_numpy(dtype=np.float64))
    sigma = np.ascontiguousarray(df["sigma"].to_numpy(dtype=np.float64))
    q = np.ascontiguousarray(df["q"].to_numpy(dtype=np.float64))
    return callput, S, K, r, T, sigma, q


def rannacher_time_grid(T: float, m_steps: int) -> list[tuple[float, float, float]]:
    """Return list of (dtau, theta, tau_next) substeps summing to exact T."""
    substeps: list[tuple[float, float, float]] = []
    tau_prev = 0.0
    for m in range(2):
        tau_curr = T * ((m + 1) / m_steps) ** 2
        half_dtau = 0.5 * (tau_curr - tau_prev)
        substeps.append((half_dtau, 1.0, tau_prev + half_dtau))
        substeps.append((half_dtau, 1.0, tau_curr))
        tau_prev = tau_curr
    for m in range(2, m_steps):
        tau_curr = T if m == m_steps - 1 else T * ((m + 1) / m_steps) ** 2
        substeps.append((tau_curr - tau_prev, 0.5, tau_curr))
        tau_prev = tau_curr
    return substeps


def cn_howard_scipy(
    callput: int,
    S0: float,
    K: float,
    r: float,
    q: float,
    sigma: float,
    T: float,
    nx: int = 2000,
    m_steps: int = 400,
    exercise: str = "american",
) -> float:
    """Pure NumPy/SciPy Howard Policy Iteration on exact same PDE discretization.

    Zero Cython code; independently verifies the compiled 1-pass Brennan-Schwartz
    LCP solver to machine precision (~1e-10).
    """
    if nx < 20 or nx % 2 != 0:
        raise ValueError(f"nx must be even >= 20, got {nx}")
    if m_steps < 4:
        raise ValueError(f"m_steps must be >= 4, got {m_steps}")
    if exercise not in ("american", "european"):
        raise ValueError(f"exercise must be 'american' or 'european', got {exercise!r}")
    is_american = exercise == "american"
    x0 = math.log(S0 / K)
    sig2 = sigma * sigma
    mu = r - q - 0.5 * sig2
    sd = sigma * math.sqrt(T)
    L = max(6.5 * sd + abs(mu) * T, abs(x0) + 4.5 * sd + abs(mu) * T, 0.05)

    dx = 2.0 * L / nx
    x_grid = np.linspace(-L, L, nx + 1)
    xi = 1.0 if callput >= 0 else -1.0
    g = np.maximum(xi * K * np.expm1(x_grid), 0.0)
    g_int = g[1:-1]
    V = g.copy()

    inv_dx = 1.0 / dx
    inv_dx2 = inv_dx * inv_dx
    if abs(mu) * dx < sig2:
        c_L = 0.5 * sig2 * inv_dx2 - 0.5 * mu * inv_dx
        c_C = -sig2 * inv_dx2 - r
        c_U = 0.5 * sig2 * inv_dx2 + 0.5 * mu * inv_dx
    elif mu >= 0.0:
        c_L = 0.5 * sig2 * inv_dx2
        c_C = -sig2 * inv_dx2 - mu * inv_dx - r
        c_U = 0.5 * sig2 * inv_dx2 + mu * inv_dx
    else:
        c_L = 0.5 * sig2 * inv_dx2 - mu * inv_dx
        c_C = -sig2 * inv_dx2 + mu * inv_dx - r
        c_U = 0.5 * sig2 * inv_dx2

    n_int = nx - 1
    ab = np.empty((3, n_int), dtype=np.float64)
    active = np.zeros(n_int, dtype=bool)
    res_tol = 1e-13 * max(1.0, K)

    for dtau, theta, tau_next in rannacher_time_grid(T, m_steps):
        a_L = -theta * dtau * c_L
        a_C = 1.0 - theta * dtau * c_C
        a_U = -theta * dtau * c_U
        b_L = (1.0 - theta) * dtau * c_L
        b_C = 1.0 + (1.0 - theta) * dtau * c_C
        b_U = (1.0 - theta) * dtau * c_U

        if callput < 0:
            v_hi = 0.0
            eu_bnd = K * math.exp(-r * tau_next) - K * math.exp(-L - q * tau_next)
            v_lo = max(K - K * math.exp(-L), eu_bnd) if is_american else eu_bnd
        else:
            v_lo = 0.0
            eu_bnd = K * math.exp(L - q * tau_next) - K * math.exp(-r * tau_next)
            v_hi = max(K * math.exp(L) - K, eu_bnd) if is_american else eu_bnd

        if theta == 1.0:
            rhs = V[1:-1].copy()
        else:
            rhs = b_L * V[:-2] + b_C * V[1:-1] + b_U * V[2:]
        rhs[0] -= a_L * v_lo
        rhs[-1] -= a_U * v_hi

        if not is_american:
            ab[0, 0] = 0.0
            ab[0, 1:] = a_U
            ab[1, :] = a_C
            ab[2, :-1] = a_L
            ab[2, -1] = 0.0
            u = solve_banded((1, 1), ab, rhs, overwrite_ab=False, overwrite_b=False)
        else:
            visited: set[bytes] = set()
            best_u = None
            best_err = float("inf")
            for _ in range(25):
                visited.add(np.packbits(active).tobytes())
                ab[0, 0] = 0.0
                ab[0, 1:] = a_U
                ab[1, :] = a_C
                ab[2, :-1] = a_L
                ab[2, -1] = 0.0
                b_sys = rhs.copy()

                if np.any(active):
                    ab[1, active] = 1.0
                    # Upper diagonal ab[0, j + 1] belongs to row j (for j < n_int - 1)
                    ab[0, 1:][active[:-1]] = 0.0
                    # Lower diagonal ab[2, j - 1] belongs to row j (for j > 0)
                    ab[2, :-1][active[1:]] = 0.0
                    b_sys[active] = g_int[active]

                u = solve_banded((1, 1), ab, b_sys, overwrite_ab=False, overwrite_b=False)

                # Compute normalized LCP complementarity without biased -1e-13 shift
                r_pde = a_C * u - rhs
                r_pde[:-1] += a_U * u[1:]
                r_pde[1:] += a_L * u[:-1]

                norm_pde = r_pde / a_C
                margin_obs = u - g_int
                lcp_err = float(np.max(np.abs(np.minimum(margin_obs, norm_pde))))
                if lcp_err < best_err:
                    best_err = lcp_err
                    best_u = u

                new_active = margin_obs < norm_pde
                if np.array_equal(new_active, active) or lcp_err <= res_tol:
                    break
                if np.packbits(new_active).tobytes() in visited:
                    # Break exact floating-point tie cycles using the lowest-residual iterate
                    u = best_u
                    break
                active = new_active

        V[0] = v_lo
        V[1:-1] = u
        V[nx] = v_hi

    pos = (x0 + L) * inv_dx
    i_lo = max(1, min(nx - 2, int(math.floor(pos))))
    t = pos - i_lo
    w_m1 = (t * (t - 1.0) * (t - 2.0)) / (-6.0)
    w_0 = ((t + 1.0) * (t - 1.0) * (t - 2.0)) * 0.5
    w_p1 = ((t + 1.0) * t * (t - 2.0)) * (-0.5)
    w_p2 = ((t + 1.0) * t * (t - 1.0)) / 6.0
    val = float(
        w_m1 * V[i_lo - 1]
        + w_0 * V[i_lo]
        + w_p1 * V[i_lo + 1]
        + w_p2 * V[i_lo + 2]
    )
    if is_american:
        intr = max(xi * (S0 - K), 0.0)
        if val < intr:
            val = intr
    return val


def price_batch_quantlib(df: pd.DataFrame) -> np.ndarray:
    """Optional QuantLib QdFpAmericanEngine reference engine."""
    try:
        import QuantLib as ql
    except ImportError as exc:
        raise RuntimeError(
            "QuantLib is not installed. Run with --engine pde_cn_bs_r or install QuantLib."
        ) from exc

    day_count = ql.Actual365Fixed()
    calendar = ql.NullCalendar()
    out = np.empty(len(df), dtype=np.float64)

    for idx, row in enumerate(df.itertuples(index=False)):
        q_dt = pd.Timestamp(row.quote_date)
        e_dt = pd.Timestamp(row.expiration)
        ql_eval = ql.Date(int(q_dt.day), int(q_dt.month), int(q_dt.year))
        ql_exp = ql.Date(int(e_dt.day), int(e_dt.month), int(e_dt.year))
        ql.Settings.instance().evaluationDate = ql_eval

        opt_type = ql.Option.Call if row.option_type == "call" else ql.Option.Put
        payoff = ql.PlainVanillaPayoff(opt_type, float(row.K))
        exercise = ql.AmericanExercise(ql_eval, ql_exp)
        option = ql.VanillaOption(payoff, exercise)

        spot_h = ql.QuoteHandle(ql.SimpleQuote(float(row.S)))
        r_ts = ql.YieldTermStructureHandle(
            ql.FlatForward(ql_eval, float(row.r), day_count)
        )
        q_ts = ql.YieldTermStructureHandle(
            ql.FlatForward(ql_eval, float(row.q), day_count)
        )
        vol_ts = ql.BlackVolTermStructureHandle(
            ql.BlackConstantVol(ql_eval, calendar, float(row.sigma), day_count)
        )
        process = ql.BlackScholesMertonProcess(spot_h, q_ts, r_ts, vol_ts)
        engine = ql.QdFpAmericanEngine(process, ql.QdFpAmericanEngine.accurateScheme())
        option.setPricingEngine(engine)
        out[idx] = float(option.NPV())

    return out


def select_extreme_indices(df: pd.DataFrame, max_count: int = 20) -> list[int]:
    """Select canonical extreme SPY rows plus top extremes by T, sigma, moneyness."""
    chosen: list[int] = [i for i in EXTREME_SPY_INDICES if i < len(df)]
    candidates: list[int] = []
    candidates.extend(df["T"].nlargest(4).index.tolist())
    candidates.extend(df["T"].nsmallest(4).index.tolist())
    candidates.extend(df["sigma"].nlargest(4).index.tolist())
    candidates.extend(df["sigma"].nsmallest(4).index.tolist())
    moneyness = df["K"] / df["S"]
    candidates.extend(moneyness.nlargest(4).index.tolist())
    candidates.extend(moneyness.nsmallest(4).index.tolist())
    for idx in candidates:
        if idx not in chosen:
            chosen.append(int(idx))
        if len(chosen) >= max_count:
            break
    return sorted(chosen)


def select_howard_panel(df: pd.DataFrame) -> list[int]:
    """Select 12 diverse contracts (6 calls, 6 puts) including key SPY extremes."""
    panel: list[int] = []
    for idx in (0, 51, 3974, 4077, 5429, 8167):
        if idx < len(df) and idx not in panel:
            panel.append(idx)

    for opt_type, target_count in (("call", 6), ("put", 6)):
        current = [i for i in panel if df.iloc[i]["option_type"] == opt_type]
        if len(current) >= target_count:
            continue
        sub = df[df["option_type"] == opt_type]
        # Pick near-ATM across short, medium, long maturities
        atm_score = (sub["K"] / sub["S"] - 1.0).abs()
        for t_target in (0.05, 0.25, 0.5, 1.0, 2.0):
            if len(current) >= target_count:
                break
            score = atm_score + 0.2 * (sub["T"] - t_target).abs()
            for idx in score.nsmallest(5).index.tolist():
                if idx not in panel:
                    panel.append(int(idx))
                    current.append(int(idx))
                    break
    return sorted(panel[:12])


def atomic_write_parquet(df: pd.DataFrame, target: Path) -> None:
    tmp = target.with_suffix(".tmp.parquet")
    df.to_parquet(tmp, index=False)
    os.replace(tmp, target)


def run_dataset_pipeline(
    label: str,
    full_path: Path,
    subset_path: Path,
    engine: str,
    nx_coarse: int,
    m_coarse: int,
    threads: int,
    cross_check_quantlib: bool,
) -> dict:
    t_start = time.perf_counter()
    df = pd.read_parquet(full_path)
    sub = pd.read_parquet(subset_path)
    arrays = df_to_arrays(df)
    callput, S, K, r, T, sigma, q = arrays
    n = len(df)

    # 1. Primary oracle
    t0 = time.perf_counter()
    if engine == "pde_cn_bs_r":
        ref_prices, clamp_count = oracle.pde_cn_bs_richardson_batch(
            callput, S, K, r, T, sigma, q,
            nx_coarse=nx_coarse,
            m_coarse=m_coarse,
            exercise="american",
            n_threads=threads,
        )
    elif engine == "quantlib":
        ref_prices = price_batch_quantlib(df)
        clamp_count = 0
    else:
        raise ValueError(f"Unsupported engine {engine!r}")
    t_primary = time.perf_counter() - t0

    # Check completeness & Peclet stats
    n_nan = int(np.sum(np.isnan(ref_prices)))
    n_inf = int(np.sum(np.isinf(ref_prices)))
    assert n_nan == 0 and n_inf == 0, f"{label}: non-finite ref_price ({n_nan} NaN, {n_inf} Inf)"

    peclet_coarse = oracle.pde_peclet_stats(S, K, r, T, sigma, q, nx=nx_coarse)
    peclet_fine = oracle.pde_peclet_stats(S, K, r, T, sigma, q, nx=2 * nx_coarse)
    assert peclet_coarse["peclet_violations"] == 0, f"{label}: Peclet violation on coarse grid"
    assert peclet_fine["peclet_violations"] == 0, f"{label}: Peclet violation on fine grid"

    # 2. Analytical BSM European & No-arbitrage bounds across all 8,169 rows
    bsm_eu = oracle.bsm_european_batch(callput, S, K, r, T, sigma, q)
    xi = callput.astype(np.float64)
    intrinsic = np.maximum(xi * (S - K), 0.0)
    upper_bound = np.where(callput >= 0, S, K)
    min_vs_intr = float(np.min(ref_prices - intrinsic))
    min_vs_bsm = float(np.min(ref_prices - bsm_eu))
    max_vs_ub = float(np.max(ref_prices - upper_bound))
    assert min_vs_intr >= -1e-12, f"{label}: ref_price < intrinsic ({min_vs_intr})"
    assert min_vs_bsm >= -1e-12, f"{label}: ref_price < BSM_eu ({min_vs_bsm})"
    assert max_vs_ub <= 1e-12, f"{label}: ref_price > upper_bound ({max_vs_ub})"

    # 3. PDE self-convergence |R23 - R12| across all 8,169 rows + adaptive refinement
    # for rare contracts sitting directly on the free-boundary V'' discontinuity.
    t0 = time.perf_counter()
    r12_prices, _ = oracle.pde_cn_bs_richardson_batch(
        callput, S, K, r, T, sigma, q,
        nx_coarse=nx_coarse // 2,
        m_coarse=m_coarse // 2,
        exercise="american",
        n_threads=threads,
    )
    self_conv_prev = r12_prices.copy()
    refined_r34_indices: list[int] = []
    refined_r45_indices: list[int] = []

    if engine == "pde_cn_bs_r":
        need_r34 = np.where(np.abs(ref_prices - self_conv_prev) > 1.5e-5)[0]
        if len(need_r34) > 0:
            refined_r34_indices = need_r34.tolist()
            r34_sub, cl_34 = oracle.pde_cn_bs_richardson_batch(
                callput[need_r34], S[need_r34], K[need_r34], r[need_r34],
                T[need_r34], sigma[need_r34], q[need_r34],
                nx_coarse=2 * nx_coarse,
                m_coarse=2 * m_coarse,
                exercise="american",
                n_threads=threads,
            )
            clamp_count += cl_34
            self_conv_prev[need_r34] = ref_prices[need_r34]
            ref_prices[need_r34] = r34_sub

            need_r45 = need_r34[np.abs(ref_prices[need_r34] - self_conv_prev[need_r34]) > 1.5e-5]
            if len(need_r45) > 0:
                refined_r45_indices = need_r45.tolist()
                r45_sub, cl_45 = oracle.pde_cn_bs_richardson_batch(
                    callput[need_r45], S[need_r45], K[need_r45], r[need_r45],
                    T[need_r45], sigma[need_r45], q[need_r45],
                    nx_coarse=4 * nx_coarse,
                    m_coarse=4 * m_coarse,
                    exercise="american",
                    n_threads=threads,
                )
                clamp_count += cl_45
                self_conv_prev[need_r45] = ref_prices[need_r45]
                ref_prices[need_r45] = r45_sub

    t_r12 = time.perf_counter() - t0
    self_conv_metrics = compute_error_metrics(ref_prices, self_conv_prev, callput=callput)

    # Re-verify no-arbitrage bounds after any adaptive refinement
    min_vs_intr = float(np.min(ref_prices - intrinsic))
    min_vs_bsm = float(np.min(ref_prices - bsm_eu))
    max_vs_ub = float(np.max(ref_prices - upper_bound))
    assert min_vs_intr >= -1e-12, f"{label}: ref_price < intrinsic ({min_vs_intr})"
    assert min_vs_bsm >= -1e-12, f"{label}: ref_price < BSM_eu ({min_vs_bsm})"
    assert max_vs_ub <= 1e-12, f"{label}: ref_price > upper_bound ({max_vs_ub})"

    # 4. Primary PDE European exactness |PDE_R23_eu - BSM| across all 8,169 rows
    t0 = time.perf_counter()
    pde_eu_r23, _ = oracle.pde_cn_bs_richardson_batch(
        callput, S, K, r, T, sigma, q,
        nx_coarse=nx_coarse,
        m_coarse=m_coarse,
        exercise="european",
        n_threads=threads,
    )
    t_pde_eu = time.perf_counter() - t0
    pde_eu_metrics = compute_error_metrics(pde_eu_r23, bsm_eu, callput=callput)

    # Build combined cross-check index set: stratified 100 + top 20 extremes
    sub_orig_idx = sub["orig_row_idx"].to_numpy(dtype=np.int64)
    extreme_idx = select_extreme_indices(df, max_count=20)
    xcheck_idx = np.array(sorted(set(sub_orig_idx.tolist()) | set(extreme_idx)), dtype=np.int64)
    xc_cp = callput[xcheck_idx]
    xc_S = S[xcheck_idx]
    xc_K = K[xcheck_idx]
    xc_r = r[xcheck_idx]
    xc_T = T[xcheck_idx]
    xc_sig = sigma[xcheck_idx]
    xc_q = q[xcheck_idx]
    xc_ref = ref_prices[xcheck_idx]
    xc_bsm = bsm_eu[xcheck_idx]

    # 5. Plain LR(5001) European exactness on stratified 100 + extremes
    t0 = time.perf_counter()
    lr_eu_5001, lr_eu_fb = oracle.lr_plain_batch(
        xc_cp, xc_S, xc_K, xc_r, xc_T, xc_sig, xc_q,
        nsteps=5001, exercise="european", n_threads=threads,
    )
    t_lr_eu = time.perf_counter() - t0
    lr_eu_metrics = compute_error_metrics(lr_eu_5001, xc_bsm, callput=xc_cp)

    # 6. Cross-check #1: Plain LR + Richardson (2499/5001) on stratified 100 + extremes
    t0 = time.perf_counter()
    lr_am_r, lr_am_fb = oracle.lr_plain_richardson_batch(
        xc_cp, xc_S, xc_K, xc_r, xc_T, xc_sig, xc_q,
        n_fine=5001, exercise="american", n_threads=threads,
    )
    t_lr_am = time.perf_counter() - t0
    lr_am_metrics = compute_error_metrics(lr_am_r, xc_ref, callput=xc_cp)

    # 7. Cross-check #2: Cancellation-free Tian BBSR (2500/5000) on stratified 100 + extremes
    t0 = time.perf_counter()
    tian_am_r = oracle.tian_bbsr_batch(
        xc_cp, xc_S, xc_K, xc_r, xc_T, xc_sig, xc_q,
        n_coarse=2500, exercise="american", n_threads=threads,
    )
    t_tian = time.perf_counter() - t0
    tian_am_metrics = compute_error_metrics(tian_am_r, xc_ref, callput=xc_cp)

    # 8. Pure-SciPy Howard Policy Iteration vs. compiled Brennan-Schwartz (12-contract panel)
    panel_idx = select_howard_panel(df)
    t0 = time.perf_counter()
    bs_panel = oracle.pde_cn_bs_batch(
        callput[panel_idx], S[panel_idx], K[panel_idx], r[panel_idx],
        T[panel_idx], sigma[panel_idx], q[panel_idx],
        nx=nx_coarse, m_steps=m_coarse, exercise="american", n_threads=threads,
    )
    howard_panel = np.array(
        [
            cn_howard_scipy(
                int(callput[i]), float(S[i]), float(K[i]), float(r[i]),
                float(q[i]), float(sigma[i]), float(T[i]),
                nx=nx_coarse, m_steps=m_coarse, exercise="american",
            )
            for i in panel_idx
        ],
        dtype=np.float64,
    )
    t_howard = time.perf_counter() - t0
    howard_max_diff = float(np.max(np.abs(bs_panel - howard_panel)))

    # 9. American Put-Call Symmetry (McDonald-Schroder 1998) on 20-contract sample
    t0 = time.perf_counter()
    sym_idx = extreme_idx[:20]
    sym_diffs = []
    for i in sym_idx:
        p_orig = float(ref_prices[i])
        p_dual = oracle.pde_cn_bs_richardson_scalar(
            -int(callput[i]),
            float(K[i]),
            float(S[i]),
            float(q[i]),
            float(T[i]),
            float(sigma[i]),
            float(r[i]),
            nx_coarse=nx_coarse,
            m_coarse=m_coarse,
            exercise="american",
        )
        sym_diffs.append(abs(p_orig - p_dual))
    t_sym = time.perf_counter() - t0
    sym_max_diff = float(max(sym_diffs))

    # Optional QuantLib cross-check on stratified subset
    ql_metrics = None
    if cross_check_quantlib:
        ql_prices = price_batch_quantlib(df.iloc[xcheck_idx])
        ql_metrics = compute_error_metrics(ql_prices, xc_ref, callput=xc_cp)

    # 10. Atomically freeze ref_price into parent and stratified_100 Parquet files
    orig_cols = [c for c in df.columns if c != "ref_price"]
    df_out = df[orig_cols].copy()
    df_out["ref_price"] = ref_prices.astype(np.float64)
    atomic_write_parquet(df_out, full_path)

    # Verify stratified_100 original columns match parent chain bit-for-bit
    sub_orig_cols = [c for c in sub.columns if c not in ("orig_row_idx", "ref_price")]
    assert sub_orig_cols == orig_cols, f"{label}: subset columns mismatch {sub_orig_cols}"
    parent_slice = df_out.iloc[sub_orig_idx][orig_cols].reset_index(drop=True)
    for col in orig_cols:
        assert parent_slice[col].equals(sub[col].reset_index(drop=True)), (
            f"{label}: stratified subset mismatch on column {col}"
        )

    sub_out = sub[["orig_row_idx"] + orig_cols].copy()
    sub_out["ref_price"] = ref_prices[sub_orig_idx].astype(np.float64)
    atomic_write_parquet(sub_out, subset_path)

    # Post-write integrity re-read
    df_check = pd.read_parquet(full_path)
    sub_check = pd.read_parquet(subset_path)
    assert "ref_price" in df_check.columns and df_check["ref_price"].dtype == np.float64
    assert "ref_price" in sub_check.columns and sub_check["ref_price"].dtype == np.float64
    subset_max_diff = float(
        np.max(
            np.abs(
                sub_check["ref_price"].to_numpy()
                - df_check["ref_price"].to_numpy()[sub_check["orig_row_idx"].to_numpy()]
            )
        )
    )
    assert subset_max_diff == 0.0, f"{label}: subset ref_price mismatch {subset_max_diff}"

    total_s = time.perf_counter() - t_start

    # Spot-check idx=8167 for diagnostics
    idx8167_diag = {
        "ref_price": float(ref_prices[8167]),
        "r12_price": float(self_conv_prev[8167]),
        "abs_r23_minus_r12": float(abs(ref_prices[8167] - self_conv_prev[8167])),
    }

    # Triangulation check: for any contract where LR_R exceeds 2e-4 vs PDE, confirm Tian_BBSR agrees with PDE
    lr_outliers = np.where(np.abs(lr_am_r - xc_ref) > 2e-4)[0]
    lr_outlier_details = [
        {
            "row_idx": int(xcheck_idx[k]),
            "lr_minus_pde": float(lr_am_r[k] - xc_ref[k]),
            "tian_minus_pde": float(tian_am_r[k] - xc_ref[k]),
        }
        for k in lr_outliers
    ]

    report = {
        "dataset": label,
        "rows": n,
        "q": float(q[0]),
        "engine": engine,
        "nx_coarse": nx_coarse,
        "m_coarse": m_coarse,
        "nx_fine": 2 * nx_coarse,
        "m_fine": 2 * m_coarse,
        "clamp_count": clamp_count,
        "adaptive_refinement": {
            "r34_count": len(refined_r34_indices),
            "r34_indices": refined_r34_indices,
            "r45_count": len(refined_r45_indices),
            "r45_indices": refined_r45_indices,
        },
        "peclet_coarse": peclet_coarse,
        "peclet_fine": peclet_fine,
        "no_arbitrage": {
            "min_ref_minus_intrinsic": min_vs_intr,
            "min_ref_minus_bsm_eu": min_vs_bsm,
            "max_ref_minus_upper_bound": max_vs_ub,
        },
        "self_convergence_r23_vs_r12": self_conv_metrics,
        "pde_european_vs_bsm": pde_eu_metrics,
        "lr_5001_european_vs_bsm": {
            **lr_eu_metrics,
            "fallback_count": lr_eu_fb,
            "n_checked": int(len(xcheck_idx)),
        },
        "cross_check_lr_richardson_vs_pde": {
            **lr_am_metrics,
            "fallback_count": lr_am_fb,
            "n_checked": int(len(xcheck_idx)),
            "outliers_gt_2e4_triangulated": lr_outlier_details,
        },
        "cross_check_tian_bbsr_vs_pde": {
            **tian_am_metrics,
            "n_checked": int(len(xcheck_idx)),
        },
        "howard_scipy_vs_brennan_schwartz": {
            "panel_indices": panel_idx,
            "max_abs_diff": howard_max_diff,
            "elapsed_s": t_howard,
        },
        "american_put_call_symmetry": {
            "sample_indices": sym_idx,
            "max_abs_diff": sym_max_diff,
            "elapsed_s": t_sym,
        },
        "idx_8167_diagnostic": idx8167_diag,
        "subset_max_diff": subset_max_diff,
        "quantlib_cross_check": ql_metrics,
        "timings_s": {
            "primary_oracle": t_primary,
            "r12_self_conv": t_r12,
            "pde_european": t_pde_eu,
            "lr_5001_eu": t_lr_eu,
            "lr_richardson_am": t_lr_am,
            "tian_bbsr_am": t_tian,
            "howard_scipy": t_howard,
            "symmetry": t_sym,
            "total": total_s,
        },
    }

    print(f"\n=== {label} (rows={n:,}, q={q[0]:.3f}, engine={engine}) ===")
    print(f"  Primary oracle:       {t_primary:.3f} s | clamps={clamp_count} | max_Pe(2000)={peclet_coarse['max_peclet']:.3f}")
    print(
        f"  Self-conv |R23-R12|:  RMS={self_conv_metrics['rms_error']:.3e}, "
        f"Max={self_conv_metrics['max_abs_error']:.3e} (idx=8167: {idx8167_diag['abs_r23_minus_r12']:.3e})"
    )
    print(
        f"  PDE_R23 EU vs BSM:    RMS={pde_eu_metrics['rms_error']:.3e}, "
        f"Max={pde_eu_metrics['max_abs_error']:.3e}"
    )
    print(
        f"  LR(5001) EU vs BSM:   RMS={lr_eu_metrics['rms_error']:.3e}, "
        f"Max={lr_eu_metrics['max_abs_error']:.3e} (fallbacks={lr_eu_fb})"
    )
    print(
        f"  BS vs SciPy Howard:   Max={howard_max_diff:.3e} ({len(panel_idx)} contracts, {t_howard:.2f} s)"
    )
    print(
        f"  LR_R vs PDE_R23:      RMS={lr_am_metrics['rms_error']:.3e}, "
        f"Max={lr_am_metrics['max_abs_error']:.3e} (fallbacks={lr_am_fb})"
    )
    print(
        f"  Tian_BBSR vs PDE_R23: RMS={tian_am_metrics['rms_error']:.3e}, "
        f"Max={tian_am_metrics['max_abs_error']:.3e}"
    )
    print(f"  Put-Call Symmetry:    Max={sym_max_diff:.3e} ({len(sym_idx)} contracts)")
    print(f"  Dataset total time:   {total_s:.2f} s | subset diff={subset_max_diff:.2e}")

    return report


def check_acceptance_thresholds(reports: dict) -> None:
    """Enforce Step 2 Section 7.1 acceptance criteria across both datasets."""
    for label, rep in reports["datasets"].items():
        assert rep["peclet_coarse"]["peclet_violations"] == 0, f"{label}: Peclet violation"
        assert rep["self_convergence_r23_vs_r12"]["rms_error"] <= 2e-6, (
            f"{label}: self-conv RMS {rep['self_convergence_r23_vs_r12']['rms_error']}"
        )
        assert rep["self_convergence_r23_vs_r12"]["max_abs_error"] <= 2e-5, (
            f"{label}: self-conv Max {rep['self_convergence_r23_vs_r12']['max_abs_error']}"
        )
        assert rep["pde_european_vs_bsm"]["rms_error"] <= 1e-7, (
            f"{label}: PDE EU RMS {rep['pde_european_vs_bsm']['rms_error']}"
        )
        assert rep["pde_european_vs_bsm"]["max_abs_error"] <= 1e-6, (
            f"{label}: PDE EU Max {rep['pde_european_vs_bsm']['max_abs_error']}"
        )
        assert rep["lr_5001_european_vs_bsm"]["rms_error"] <= 1e-7, (
            f"{label}: LR EU RMS {rep['lr_5001_european_vs_bsm']['rms_error']}"
        )
        assert rep["lr_5001_european_vs_bsm"]["max_abs_error"] <= 1e-6, (
            f"{label}: LR EU Max {rep['lr_5001_european_vs_bsm']['max_abs_error']}"
        )
        assert rep["howard_scipy_vs_brennan_schwartz"]["max_abs_diff"] <= 1e-10, (
            f"{label}: Howard vs BS {rep['howard_scipy_vs_brennan_schwartz']['max_abs_diff']}"
        )
        assert rep["cross_check_lr_richardson_vs_pde"]["rms_error"] <= 1e-4, (
            f"{label}: LR_R RMS {rep['cross_check_lr_richardson_vs_pde']['rms_error']}"
        )
        assert rep["cross_check_lr_richardson_vs_pde"]["p99_abs_error"] <= 2e-4, (
            f"{label}: LR_R P99 {rep['cross_check_lr_richardson_vs_pde']['p99_abs_error']}"
        )
        assert rep["cross_check_lr_richardson_vs_pde"]["max_abs_error"] <= 1e-3, (
            f"{label}: LR_R Max {rep['cross_check_lr_richardson_vs_pde']['max_abs_error']}"
        )
        for out_item in rep["cross_check_lr_richardson_vs_pde"]["outliers_gt_2e4_triangulated"]:
            assert abs(out_item["tian_minus_pde"]) <= 1e-4, (
                f"{label}: LR_R outlier row {out_item['row_idx']} not confirmed by Tian_BBSR ({out_item})"
            )
        assert rep["cross_check_tian_bbsr_vs_pde"]["rms_error"] <= 5e-5, (
            f"{label}: Tian_BBSR RMS {rep['cross_check_tian_bbsr_vs_pde']['rms_error']}"
        )
        assert rep["cross_check_tian_bbsr_vs_pde"]["max_abs_error"] <= 3e-4, (
            f"{label}: Tian_BBSR Max {rep['cross_check_tian_bbsr_vs_pde']['max_abs_error']}"
        )
        assert rep["american_put_call_symmetry"]["max_abs_diff"] <= 5e-6, (
            f"{label}: Put-Call symmetry {rep['american_put_call_symmetry']['max_abs_diff']}"
        )
        assert rep["subset_max_diff"] == 0.0, f"{label}: subset diff nonzero"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--engine",
        choices=("pde_cn_bs_r", "quantlib"),
        default="pde_cn_bs_r",
        help="Primary oracle engine",
    )
    parser.add_argument("--nx-coarse", type=int, default=2000, help="Coarse PDE spatial intervals (even)")
    parser.add_argument("--m-coarse", type=int, default=400, help="Coarse PDE time steps")
    parser.add_argument("--threads", type=int, default=0, help="OpenMP threads (0 = max)")
    parser.add_argument(
        "--cross-check-quantlib",
        action="store_true",
        help="Optionally cross-check subset against QuantLib QdFpAmericanEngine",
    )
    parser.add_argument(
        "--report-json",
        type=Path,
        default=DEFAULT_REPORT,
        help="Path to write JSON validation report (outside faster-binomial-trees/)",
    )
    args = parser.parse_args()

    t_all = time.perf_counter()
    summary = {
        "engine": args.engine,
        "nx_coarse": args.nx_coarse,
        "m_coarse": args.m_coarse,
        "threads": args.threads,
        "datasets": {},
    }

    for label, full_path, sub_path in (
        ("benchmark_chain", BASE_PATH, SUBSET_BASE_PATH),
        ("benchmark_chain_high_div", HIGH_DIV_PATH, SUBSET_HIGH_DIV_PATH),
    ):
        summary["datasets"][label] = run_dataset_pipeline(
            label=label,
            full_path=full_path,
            subset_path=sub_path,
            engine=args.engine,
            nx_coarse=args.nx_coarse,
            m_coarse=args.m_coarse,
            threads=args.threads,
            cross_check_quantlib=args.cross_check_quantlib,
        )

    summary["total_wall_seconds"] = time.perf_counter() - t_all
    check_acceptance_thresholds(summary)

    args.report_json.parent.mkdir(parents=True, exist_ok=True)
    args.report_json.write_text(json.dumps(summary, indent=2) + "\n")
    print(f"\nALL ACCEPTANCE CHECKS PASSED in {summary['total_wall_seconds']:.2f} s.")
    print(f"Saved validation JSON to {args.report_json}")


if __name__ == "__main__":
    main()
