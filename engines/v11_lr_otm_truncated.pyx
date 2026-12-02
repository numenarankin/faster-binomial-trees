# cython: language_level=3
# cython: boundscheck=False
# cython: wraparound=False
# cython: cdivision=True
# cython: nonecheck=False
# cython: initializedcheck=False
"""Step 11: Chen-Joshi OTM Tolerance Truncation on Parallel Leisen-Reimer (Cython + OpenMP).

Implements `v11_lr_otm_truncated` on top of the Step 8 `v09_batch_parallel_lr` kernel:
  - Stabilized 2-branch rationalized + log-space Peizer-Pratt Method 2
    parameterization (cimported from v06_leisen_reimer_bbs.pxd)
  - Plain Leisen-Reimer as default (use_bbs=False) with optional BBS ablation
  - Two-point generalized Richardson extrapolation (`price_batch_lr_otm_richardson`)
    using canonical N_half = ((N - 2) // 2) | 1
  - Step 7 lazy single-node deep-ITM materialization + 3-zone boundary pruning
    + Merton shortcuts + tiny-rate ULP unpruned fallback + Permanent Cone Exit
    strictly gated on (not use_bbs)
  - Chen-Joshi (2012) dynamic OTM tolerance truncation + exact zero-payoff cone
    trimming via monotonic index bounds (k_hi for puts, k_lo for calls)
  - Analytic O(1) terminal strike-crossing initialization at layer N
  - Scale-safe (1e-6 * min(S0, K)) and negative-rate-safe (exp(r * T)) eps(N)
    scheduling ("zero", "fixed", "inv_n2", "inv_n3")
  - Arbitrage-free American root lower-bound clamp on single-grid exit
  - Zero-overhead `use_otm=False` fast path mirroring v09 verbatim
  - Separate zero-overhead telemetry kernel (`batch_otm_truncation_stats`)
  - 128-byte cache-line-padded thread-local workspaces under OpenMP prange
  - NaN-propagating ternary clamps throughout (no C99 max intrinsics)
"""

from cython.parallel cimport prange, threadid
from libc.math cimport NAN, ceil, exp, fabs, floor, isfinite, log, sqrt
from libc.stdlib cimport free, malloc
from openmp cimport omp_get_max_threads

import numpy as np
cimport numpy as cnp

from v04_crr_bbs cimport _bs_from_d1_d2_nogil
from v05_tian cimport tian_params_c
from v06_leisen_reimer_bbs cimport lr_params_c

cdef long long _PARALLEL_WORK_THRESHOLD = 65536


cdef enum OtmEpsMode:
    OTM_EPS_ZERO = 0
    OTM_EPS_FIXED = 1
    OTM_EPS_INV_N2 = 2
    OTM_EPS_INV_N3 = 3


cdef struct OtmEvalStats:
    long long full_nodes
    long long v09_nodes
    long long v11_nodes
    int lr_fallback
    int otm_active
    int otm_bypassed_non_prune
    int log_space_fallback
    int early_zero_exit


# =============================================================================
# Scalar Math, Validation & Parameter Helpers (Preserved Verbatim from v09)
# =============================================================================

cdef inline double _max0(double x) noexcept nogil:
    """NaN-propagating max(x, 0.0) using ternary comparison."""
    return 0.0 if x < 0.0 else x


cdef inline double _clamp_lower(double val, double lb) noexcept nogil:
    """NaN-propagating max(val, lb) using ternary comparison."""
    return lb if val < lb else val


cdef inline bint _is_valid_row(
    double S,
    double K,
    double r,
    double T,
    double sigma,
    double q,
) noexcept nogil:
    if not (
        isfinite(S)
        and isfinite(K)
        and isfinite(r)
        and isfinite(T)
        and isfinite(sigma)
        and isfinite(q)
    ):
        return False
    if S <= 0.0 or K <= 0.0 or T < 0.0 or sigma < 0.0:
        return False
    return True


cdef inline double _price_degenerate_nogil(
    signed char xi_i,
    double S,
    double K,
    double r,
    double T,
    double q,
    bint is_american,
) noexcept nogil:
    """Exact closed-form price for valid T == 0.0 or sigma == 0.0 rows."""
    cdef double xi = 1.0 if xi_i > 0 else -1.0
    cdef double f0, fT, best, ratio, t_star, ft

    if T == 0.0:
        return _max0(xi * (S - K))

    fT = xi * (S * exp(-q * T) - K * exp(-r * T))
    if not is_american:
        return _max0(fT)

    f0 = xi * (S - K)
    best = _max0(f0)
    if fT > best:
        best = fT

    if r != q and q != 0.0:
        ratio = (r * K) / (q * S)
        if ratio > 0.0 and isfinite(ratio):
            t_star = log(ratio) / (r - q)
            if t_star > 0.0 and t_star < T:
                ft = xi * (S * exp(-q * t_star) - K * exp(-r * t_star))
                if ft > best:
                    best = ft

    return best


cdef inline double _bs_exact_nogil(
    double xi,
    double S,
    double K,
    double r,
    double q,
    double sigma,
    double dt,
) noexcept nogil:
    """Hardened Black-Scholes price with OTM-leg erfc and put-call parity."""
    cdef double disc_r, disc_q, F_disc, K_disc, vol_dt, d1, d2
    if dt <= 0.0:
        return _max0(xi * (S - K))
    disc_r = exp(-r * dt)
    disc_q = exp(-q * dt)
    F_disc = S * disc_q
    K_disc = K * disc_r
    vol_dt = sigma * sqrt(dt)
    if vol_dt <= 1e-12:
        return _max0(xi * (F_disc - K_disc))
    d1 = (log(S / K) + (r - q + 0.5 * sigma * sigma) * dt) / vol_dt
    d2 = d1 - vol_dt
    return _bs_from_d1_d2_nogil(xi, F_disc, K_disc, d1, d2)


cdef inline double _bs_price_hoisted_nogil(
    double xi,
    double S,
    double log_s_over_k,
    double disc_q_dt,
    double K_disc_dt,
    double vol_dt,
    double inv_vol_dt,
    double drift_dt,
) noexcept nogil:
    """Hardened 1-step Black-Scholes using pre-hoisted loop invariants."""
    cdef double F_disc, d1, d2
    if S <= 0.0:
        return 0.0 if xi > 0.0 else K_disc_dt
    F_disc = S * disc_q_dt
    if vol_dt <= 1e-12:
        return _max0(xi * (F_disc - K_disc_dt))
    d1 = (log_s_over_k + drift_dt) * inv_vol_dt
    d2 = d1 - vol_dt
    return _bs_from_d1_d2_nogil(xi, F_disc, K_disc_dt, d1, d2)


cdef inline bint _is_merton_no_exercise(bint is_call, double r, double q) noexcept nogil:
    if is_call:
        return q <= 0.0 and r >= 0.0
    return r <= 0.0 and q >= 0.0


cdef inline bint _can_prune_american(
    bint is_call,
    double r,
    double q,
    double dt,
    double u,
    double d,
    double p,
    double qp,
) noexcept nogil:
    """Check Theorems 1 & 2 preconditions and tiny-rate ULP guard (Audit Fix A.7)."""
    if r < 0.0 or q < 0.0:
        return False
    if not (d > 0.0 and d < 1.0 and u > 1.0):
        return False
    if not (p > 0.0 and p < 1.0 and qp > 0.0 and qp < 1.0):
        return False
    if is_call:
        if q * dt < 1e-12 or q * dt * (u - 1.0) < 1e-12:
            return False
    else:
        if r * dt < 1e-12 or r * dt * (1.0 - 1.0 / u) < 1e-12:
            return False
    return True


cdef inline bint _can_otm_unpruned_american(
    bint is_call,
    double r,
    double q,
    double u,
    double d,
    double w_u,
    double w_d,
) noexcept nogil:
    """Check one-sided Theorem 4 preconditions when Step 7 ITM pruning is inactive."""
    if r < 0.0 or q < 0.0:
        return False
    if not (d > 0.0 and u > d and w_u >= 0.0 and w_d >= 0.0):
        return False
    if is_call:
        return u > 1.0
    return d < 1.0


cdef inline void _fill_general_spot_tables(
    double S0,
    double log_S0,
    double u,
    double d,
    double log_d,
    double log_ratio,
    Py_ssize_t n_top,
    double* d_pow,
    double* ratio_pow,
) noexcept nogil:
    """Chunked 64-node re-anchored d_pow[n] = S0 * d^n and ratio_pow[k] = (u / d)^k."""
    cdef double ratio = u / d
    cdef double cur_d = S0
    cdef double cur_r = 1.0
    cdef Py_ssize_t i

    d_pow[0] = cur_d
    ratio_pow[0] = cur_r
    for i in range(1, n_top + 1):
        if (i & 63) == 0:
            cur_d = exp(log_S0 + (<double>i) * log_d)
            cur_r = exp((<double>i) * log_ratio)
        else:
            cur_d *= d
            cur_r *= ratio
        d_pow[i] = cur_d
        ratio_pow[i] = cur_r


cdef inline Py_ssize_t _init_general_bbs_layer_nm1(
    bint is_call,
    bint is_american,
    double K,
    double r,
    double q,
    double sigma,
    double dt,
    double disc,
    double log_S0,
    double log_K,
    double log_d,
    double log_ratio,
    Py_ssize_t nsteps,
    const double* d_pow,
    const double* ratio_pow,
    double* V,
) noexcept nogil:
    """Initialize LR BBS layer N - 1 with |d1|/|d2| > 12 active band; return exact kstar."""
    cdef Py_ssize_t nm1 = nsteps - 1
    cdef Py_ssize_t k_lo, k_hi, k
    cdef Py_ssize_t kstar = nsteps if is_call else -1
    cdef double s_base = d_pow[nm1]
    cdef double disc_q = exp(-q * dt)
    cdef double K_r = K * disc
    cdef double vol_dt = sigma * sqrt(dt)
    cdef double inv_vol_dt, drift_dt, l0, d1_0, step_d1, k_lo_d, k_hi_d
    cdef double s_node, d1, v_bs, intr

    if vol_dt <= 1e-12 or log_ratio <= 0.0:
        if not is_american:
            if is_call:
                for k in range(nsteps):
                    V[k] = _max0(s_base * ratio_pow[k] * disc_q - K_r)
            else:
                for k in range(nsteps):
                    V[k] = _max0(K_r - s_base * ratio_pow[k] * disc_q)
        elif is_call:
            for k in range(nsteps):
                s_node = s_base * ratio_pow[k]
                v_bs = _max0(s_node * disc_q - K_r)
                intr = s_node - K
                if intr > v_bs:
                    V[k] = intr
                    if kstar == nsteps:
                        kstar = k
                else:
                    V[k] = v_bs
        else:
            for k in range(nsteps):
                s_node = s_base * ratio_pow[k]
                v_bs = _max0(K_r - s_node * disc_q)
                intr = K - s_node
                if intr > v_bs:
                    V[k] = intr
                    kstar = k
                else:
                    V[k] = v_bs
        return kstar

    inv_vol_dt = 1.0 / vol_dt
    drift_dt = (r - q + 0.5 * sigma * sigma) * dt
    l0 = (log_S0 - log_K) + (<double>nm1) * log_d
    d1_0 = (l0 + drift_dt) * inv_vol_dt
    step_d1 = log_ratio * inv_vol_dt

    k_lo_d = ceil((-12.0 - d1_0) / step_d1)
    if k_lo_d <= 0.0:
        k_lo = 0
    elif k_lo_d >= <double>nsteps:
        k_lo = nsteps
    else:
        k_lo = <Py_ssize_t>k_lo_d
    while k_lo > 0 and (d1_0 + (<double>(k_lo - 1)) * step_d1) >= -12.0:
        k_lo -= 1

    k_hi_d = floor((12.0 + vol_dt - d1_0) / step_d1)
    if k_hi_d < 0.0:
        k_hi = -1
    elif k_hi_d >= <double>nm1:
        k_hi = nm1
    else:
        k_hi = <Py_ssize_t>k_hi_d
    while k_hi < nm1 and (d1_0 + (<double>(k_hi + 1)) * step_d1 - vol_dt) <= 12.0:
        k_hi += 1

    if k_hi + 1 < k_lo:
        k_hi = k_lo - 1

    if not is_american:
        if is_call:
            for k in range(0, k_lo):
                V[k] = 0.0
            for k in range(k_lo, k_hi + 1):
                s_node = s_base * ratio_pow[k]
                d1 = d1_0 + (<double>k) * step_d1
                V[k] = _bs_from_d1_d2_nogil(
                    1.0, s_node * disc_q, K_r, d1, d1 - vol_dt
                )
            for k in range(k_hi + 1, nsteps):
                V[k] = _max0(s_base * ratio_pow[k] * disc_q - K_r)
        else:
            for k in range(0, k_lo):
                V[k] = _max0(K_r - s_base * ratio_pow[k] * disc_q)
            for k in range(k_lo, k_hi + 1):
                s_node = s_base * ratio_pow[k]
                d1 = d1_0 + (<double>k) * step_d1
                V[k] = _bs_from_d1_d2_nogil(
                    -1.0, s_node * disc_q, K_r, d1, d1 - vol_dt
                )
            for k in range(k_hi + 1, nsteps):
                V[k] = 0.0
    elif is_call:
        for k in range(0, k_lo):
            s_node = s_base * ratio_pow[k]
            intr = s_node - K
            if intr > 0.0:
                V[k] = intr
                if kstar == nsteps:
                    kstar = k
            else:
                V[k] = 0.0
        for k in range(k_lo, k_hi + 1):
            s_node = s_base * ratio_pow[k]
            d1 = d1_0 + (<double>k) * step_d1
            v_bs = _bs_from_d1_d2_nogil(
                1.0, s_node * disc_q, K_r, d1, d1 - vol_dt
            )
            intr = s_node - K
            if intr > v_bs:
                V[k] = intr
                if kstar == nsteps:
                    kstar = k
            else:
                V[k] = v_bs
        for k in range(k_hi + 1, nsteps):
            s_node = s_base * ratio_pow[k]
            v_bs = _max0(s_node * disc_q - K_r)
            intr = s_node - K
            if intr > v_bs:
                V[k] = intr
                if kstar == nsteps:
                    kstar = k
            else:
                V[k] = v_bs
    else:
        for k in range(0, k_lo):
            s_node = s_base * ratio_pow[k]
            v_bs = _max0(K_r - s_node * disc_q)
            intr = K - s_node
            if intr > v_bs:
                V[k] = intr
                kstar = k
            else:
                V[k] = v_bs
        for k in range(k_lo, k_hi + 1):
            s_node = s_base * ratio_pow[k]
            d1 = d1_0 + (<double>k) * step_d1
            v_bs = _bs_from_d1_d2_nogil(
                -1.0, s_node * disc_q, K_r, d1, d1 - vol_dt
            )
            intr = K - s_node
            if intr > v_bs:
                V[k] = intr
                kstar = k
            else:
                V[k] = v_bs
        for k in range(k_hi + 1, nsteps):
            s_node = s_base * ratio_pow[k]
            intr = K - s_node
            if intr > 0.0:
                V[k] = intr
                kstar = k
            else:
                V[k] = 0.0

    return kstar


cdef double _price_log_space_single_nogil(
    bint is_call,
    double K,
    double r,
    double q,
    double sigma,
    double dt,
    double disc,
    double w_u,
    double w_d,
    double log_S0,
    double log_K,
    double log_u,
    double log_d,
    Py_ssize_t nsteps,
    bint is_american,
    bint use_bbs,
    double* V,
) noexcept nogil:
    """Unclamped log-space evaluation when (u/d)^N overflows while true spots stay <= exp(700)."""
    cdef double xi = 1.0 if is_call else -1.0
    cdef double dl = log_u - log_d
    cdef double disc_q_dt, K_disc_dt, vol_dt, inv_vol_dt, drift_dt
    cdef double l0_s, l0_sk, s_node, v_bs, intr, cont
    cdef Py_ssize_t n_init, start_step, step, k

    if use_bbs:
        n_init = nsteps - 1
        disc_q_dt = exp(-q * dt)
        K_disc_dt = K * disc
        vol_dt = sigma * sqrt(dt)
        inv_vol_dt = (1.0 / vol_dt) if vol_dt > 1e-12 else 0.0
        drift_dt = (r - q + 0.5 * sigma * sigma) * dt
        l0_s = log_S0 + (<double>n_init) * log_d
        l0_sk = (log_S0 - log_K) + (<double>n_init) * log_d
        for k in range(n_init + 1):
            s_node = exp(l0_s + (<double>k) * dl)
            v_bs = _bs_price_hoisted_nogil(
                xi, s_node, l0_sk + (<double>k) * dl,
                disc_q_dt, K_disc_dt, vol_dt, inv_vol_dt, drift_dt,
            )
            if is_american:
                intr = _max0(xi * (s_node - K))
                V[k] = _clamp_lower(v_bs, intr)
            else:
                V[k] = v_bs
        start_step = n_init - 1
    else:
        n_init = nsteps
        l0_s = log_S0 + (<double>n_init) * log_d
        if is_call:
            for k in range(n_init + 1):
                V[k] = _max0(exp(l0_s + (<double>k) * dl) - K)
        else:
            for k in range(n_init + 1):
                V[k] = _max0(K - exp(l0_s + (<double>k) * dl))
        start_step = n_init - 1

    if is_american:
        if is_call:
            for step in range(start_step, -1, -1):
                l0_s = log_S0 + (<double>step) * log_d
                for k in range(step + 1):
                    cont = w_u * V[k + 1] + w_d * V[k]
                    intr = exp(l0_s + (<double>k) * dl) - K
                    V[k] = intr if cont < intr else cont
        else:
            for step in range(start_step, -1, -1):
                l0_s = log_S0 + (<double>step) * log_d
                for k in range(step + 1):
                    cont = w_u * V[k + 1] + w_d * V[k]
                    intr = K - exp(l0_s + (<double>k) * dl)
                    V[k] = intr if cont < intr else cont
    else:
        for step in range(start_step, -1, -1):
            for k in range(step + 1):
                V[k] = w_u * V[k + 1] + w_d * V[k]

    return V[0]


# =============================================================================
# Step 11 OTM Tolerance Scheduling & Analytic Terminal Boundary Helpers
# =============================================================================

cdef inline double _compute_otm_eps_raw_nogil(
    double otm_eps,
    int eps_mode,
    Py_ssize_t nsteps,
) noexcept nogil:
    """Unscaled per-step OTM tolerance eps_raw(N)."""
    cdef double n_d
    if eps_mode == OTM_EPS_ZERO or otm_eps <= 0.0:
        return 0.0
    n_d = <double>nsteps
    if eps_mode == OTM_EPS_INV_N2:
        return otm_eps / (n_d * n_d)
    if eps_mode == OTM_EPS_INV_N3:
        return otm_eps / (n_d * n_d * n_d)
    return otm_eps


cdef inline double _compute_otm_eps_nogil(
    double otm_eps,
    int eps_mode,
    Py_ssize_t nsteps,
    double S0,
    double K,
    double r,
    double T,
) noexcept nogil:
    """Effective per-step OTM tolerance with micro-scale cap and negative-rate cancellation."""
    cdef double n_d, eps_val, scale_cap, rate_scale
    if eps_mode == OTM_EPS_ZERO or otm_eps <= 0.0:
        return 0.0
    n_d = <double>nsteps
    if eps_mode == OTM_EPS_INV_N2:
        eps_val = otm_eps / (n_d * n_d)
        scale_cap = 1e-6 * (S0 if S0 < K else K)
        if eps_val > scale_cap:
            eps_val = scale_cap
    elif eps_mode == OTM_EPS_INV_N3:
        eps_val = otm_eps / (n_d * n_d * n_d)
        scale_cap = 1e-6 * (S0 if S0 < K else K)
        if eps_val > scale_cap:
            eps_val = scale_cap
    else:
        # OTM_EPS_FIXED: honor exact caller-specified dollar tolerance
        eps_val = otm_eps

    if r < 0.0:
        # Cancel backward-discounting amplification exp(|r| * T)
        rate_scale = exp(r * T)
        if isfinite(rate_scale) and rate_scale > 0.0:
            eps_val *= rate_scale
        else:
            eps_val = 0.0
    return eps_val


cdef inline Py_ssize_t _init_terminal_put_otm_nogil(
    double K,
    double log_S0,
    double log_K,
    double log_d,
    double log_ratio,
    Py_ssize_t nsteps,
    double eps_eff,
    const double* d_pow,
    const double* ratio_pow,
    double* V,
) noexcept nogil:
    """Fill non-zero terminal put payoffs [0..k_hi], trim <= eps_eff, set sentinel V[k_hi+1]=0."""
    cdef double s_base = d_pow[nsteps]
    cdef double k_cross_d
    cdef Py_ssize_t k_hi, k

    if log_ratio > 0.0:
        k_cross_d = floor((log_K - log_S0 - (<double>nsteps) * log_d) / log_ratio)
        if k_cross_d < 0.0:
            k_hi = -1
        elif k_cross_d >= <double>nsteps:
            k_hi = nsteps
        else:
            k_hi = <Py_ssize_t>k_cross_d
        while k_hi < nsteps and (K - s_base * ratio_pow[k_hi + 1]) > 0.0:
            k_hi += 1
        while k_hi >= 0 and (K - s_base * ratio_pow[k_hi]) <= 0.0:
            k_hi -= 1
    else:
        k_hi = nsteps
        while k_hi >= 0 and (K - s_base * ratio_pow[k_hi]) <= 0.0:
            k_hi -= 1

    # Shrink further for dynamic eps_eff before writing payoffs
    while k_hi >= 0 and (K - s_base * ratio_pow[k_hi]) <= eps_eff:
        k_hi -= 1

    for k in range(k_hi + 1):
        V[k] = K - s_base * ratio_pow[k]
    if k_hi + 1 <= nsteps:
        V[k_hi + 1] = 0.0
    return k_hi


cdef inline Py_ssize_t _init_terminal_call_otm_nogil(
    double K,
    double log_S0,
    double log_K,
    double log_d,
    double log_ratio,
    Py_ssize_t nsteps,
    double eps_eff,
    const double* d_pow,
    const double* ratio_pow,
    double* V,
) noexcept nogil:
    """Fill non-zero terminal call payoffs [k_lo..nsteps], trim <= eps_eff, set sentinel V[k_lo-1]=0."""
    cdef double s_base = d_pow[nsteps]
    cdef double k_cross_d
    cdef Py_ssize_t k_lo, k

    if log_ratio > 0.0:
        k_cross_d = ceil((log_K - log_S0 - (<double>nsteps) * log_d) / log_ratio)
        if k_cross_d <= 0.0:
            k_lo = 0
        elif k_cross_d > <double>nsteps:
            k_lo = nsteps + 1
        else:
            k_lo = <Py_ssize_t>k_cross_d
        while k_lo > 0 and (s_base * ratio_pow[k_lo - 1] - K) > 0.0:
            k_lo -= 1
        while k_lo <= nsteps and (s_base * ratio_pow[k_lo] - K) <= 0.0:
            k_lo += 1
    else:
        k_lo = 0
        while k_lo <= nsteps and (s_base * ratio_pow[k_lo] - K) <= 0.0:
            k_lo += 1

    # Advance further for dynamic eps_eff before writing payoffs
    while k_lo <= nsteps and (s_base * ratio_pow[k_lo] - K) <= eps_eff:
        k_lo += 1

    for k in range(k_lo, nsteps + 1):
        V[k] = s_base * ratio_pow[k] - K
    if k_lo > 0:
        V[k_lo - 1] = 0.0
    return k_lo


# =============================================================================
# Core Single-Contract Timed Pricing Kernels (Zero Telemetry Overhead)
# =============================================================================

cdef inline double _lr_v09_backward_nogil(
    bint is_call,
    bint is_american,
    bint eff_american,
    bint use_bbs,
    bint use_boundary,
    double K,
    double r,
    double q,
    double sigma,
    double dt,
    double disc,
    double u,
    double d,
    double p,
    double qp,
    double w_u,
    double w_d,
    double log_S0,
    double log_K,
    double log_d,
    double log_ratio,
    Py_ssize_t nsteps,
    const double* d_pow,
    const double* ratio_pow,
    double* V,
) noexcept nogil:
    """Verbatim v09 backward-induction path for use_otm=False (zero OTM overhead)."""
    cdef bint do_prune
    cdef double s_base, cont, intr, v_right, v_left
    cdef Py_ssize_t step, step2, k, j, kstar, new_kstar, stopped_at

    if not eff_american:
        if use_bbs:
            _init_general_bbs_layer_nm1(
                is_call, False, K, r, q, sigma, dt, disc,
                log_S0, log_K, log_d, log_ratio, nsteps, d_pow, ratio_pow, V
            )
            for step in range(nsteps - 2, -1, -1):
                for j in range(step + 1):
                    V[j] = w_u * V[j + 1] + w_d * V[j]
        else:
            s_base = d_pow[nsteps]
            if is_call:
                for k in range(nsteps + 1):
                    V[k] = _max0(s_base * ratio_pow[k] - K)
            else:
                for k in range(nsteps + 1):
                    V[k] = _max0(K - s_base * ratio_pow[k])
            for step in range(nsteps - 1, -1, -1):
                for j in range(step + 1):
                    V[j] = w_u * V[j + 1] + w_d * V[j]
        return V[0] if isfinite(V[0]) else NAN

    do_prune = use_boundary and _can_prune_american(is_call, r, q, dt, u, d, p, qp)

    if not do_prune:
        if use_bbs:
            _init_general_bbs_layer_nm1(
                is_call, True, K, r, q, sigma, dt, disc,
                log_S0, log_K, log_d, log_ratio, nsteps, d_pow, ratio_pow, V
            )
            step = nsteps - 2
        else:
            s_base = d_pow[nsteps]
            if is_call:
                for k in range(nsteps + 1):
                    V[k] = _max0(s_base * ratio_pow[k] - K)
            else:
                for k in range(nsteps + 1):
                    V[k] = _max0(K - s_base * ratio_pow[k])
            step = nsteps - 1

        if is_call:
            while step >= 0:
                s_base = d_pow[step]
                for k in range(step + 1):
                    cont = w_u * V[k + 1] + w_d * V[k]
                    intr = s_base * ratio_pow[k] - K
                    V[k] = intr if cont < intr else cont
                step -= 1
        else:
            while step >= 0:
                s_base = d_pow[step]
                for k in range(step + 1):
                    cont = w_u * V[k + 1] + w_d * V[k]
                    intr = K - s_base * ratio_pow[k]
                    V[k] = intr if cont < intr else cont
                step -= 1
        return V[0] if isfinite(V[0]) else NAN

    if use_bbs:
        kstar = _init_general_bbs_layer_nm1(
            is_call, True, K, r, q, sigma, dt, disc,
            log_S0, log_K, log_d, log_ratio, nsteps, d_pow, ratio_pow, V
        )
    else:
        s_base = d_pow[nsteps]
        step = nsteps - 1
        if is_call:
            for k in range(nsteps + 1):
                V[k] = _max0(s_base * ratio_pow[k] - K)
            s_base = d_pow[step]
            kstar = nsteps
            for k in range(step + 1):
                cont = w_u * V[k + 1] + w_d * V[k]
                intr = s_base * ratio_pow[k] - K
                if intr > cont:
                    V[k] = intr
                    if kstar == nsteps:
                        kstar = k
                else:
                    V[k] = cont
        else:
            for k in range(nsteps + 1):
                V[k] = _max0(K - s_base * ratio_pow[k])
            s_base = d_pow[step]
            kstar = -1
            for k in range(step + 1):
                cont = w_u * V[k + 1] + w_d * V[k]
                intr = K - s_base * ratio_pow[k]
                if intr > cont:
                    V[k] = intr
                    kstar = k
                else:
                    V[k] = cont

    if not is_call:
        if not use_bbs:
            for step in range(nsteps - 2, -1, -1):
                if kstar < 0:
                    for step2 in range(step, -1, -1):
                        for j in range(step2 + 1):
                            V[j] = w_u * V[j + 1] + w_d * V[j]
                    break
                s_base = d_pow[step]
                if kstar >= 1:
                    V[kstar - 1] = K - s_base * ratio_pow[kstar - 1]
                new_kstar = kstar - 1

                k = kstar
                while k <= step:
                    cont = w_u * V[k + 1] + w_d * V[k]
                    intr = K - s_base * ratio_pow[k]
                    if intr > cont:
                        V[k] = intr
                        new_kstar = k
                        k += 1
                    else:
                        V[k] = cont
                        k += 1
                        break

                for j in range(k, step + 1):
                    V[j] = w_u * V[j + 1] + w_d * V[j]

                kstar = new_kstar
        else:
            for step in range(nsteps - 2, -1, -1):
                s_base = d_pow[step]
                if kstar >= 1:
                    V[kstar - 1] = K - s_base * ratio_pow[kstar - 1]
                new_kstar = (kstar - 1) if kstar >= 0 else -1

                k = kstar if kstar >= 0 else 0
                while k <= step:
                    cont = w_u * V[k + 1] + w_d * V[k]
                    intr = K - s_base * ratio_pow[k]
                    if intr > cont:
                        V[k] = intr
                        new_kstar = k
                        k += 1
                    else:
                        V[k] = cont
                        k += 1
                        break

                for j in range(k, step + 1):
                    V[j] = w_u * V[j + 1] + w_d * V[j]

                kstar = new_kstar
    else:
        if not use_bbs:
            for step in range(nsteps - 2, -1, -1):
                if kstar > step + 1:
                    for step2 in range(step, -1, -1):
                        for j in range(step2 + 1):
                            V[j] = w_u * V[j + 1] + w_d * V[j]
                    break
                s_base = d_pow[step]
                k = (kstar - 1) if kstar <= step else step
                new_kstar = kstar if kstar <= step else (step + 1)

                v_right = V[k + 1]
                if kstar <= step:
                    V[kstar] = s_base * ratio_pow[kstar] - K

                stopped_at = -1
                v_left = 0.0
                while k >= 0:
                    v_left = V[k]
                    cont = w_u * v_right + w_d * v_left
                    intr = s_base * ratio_pow[k] - K
                    if intr > cont:
                        V[k] = intr
                        new_kstar = k
                        v_right = v_left
                        k -= 1
                    else:
                        V[k] = cont
                        stopped_at = k
                        break

                if stopped_at >= 1:
                    for j in range(stopped_at - 1):
                        V[j] = w_u * V[j + 1] + w_d * V[j]
                    V[stopped_at - 1] = w_u * v_left + w_d * V[stopped_at - 1]

                kstar = new_kstar
        else:
            for step in range(nsteps - 2, -1, -1):
                s_base = d_pow[step]
                k = (kstar - 1) if kstar <= step else step
                new_kstar = kstar if kstar <= step else (step + 1)

                v_right = V[k + 1]
                if kstar <= step:
                    V[kstar] = s_base * ratio_pow[kstar] - K

                stopped_at = -1
                v_left = 0.0
                while k >= 0:
                    v_left = V[k]
                    cont = w_u * v_right + w_d * v_left
                    intr = s_base * ratio_pow[k] - K
                    if intr > cont:
                        V[k] = intr
                        new_kstar = k
                        v_right = v_left
                        k -= 1
                    else:
                        V[k] = cont
                        stopped_at = k
                        break

                if stopped_at >= 1:
                    for j in range(stopped_at - 1):
                        V[j] = w_u * V[j + 1] + w_d * V[j]
                    V[stopped_at - 1] = w_u * v_left + w_d * V[stopped_at - 1]

                kstar = new_kstar

    return V[0] if isfinite(V[0]) else NAN


cdef inline double _lr_otm_price_single_nogil(
    signed char callput,
    double S0,
    double K,
    double r,
    double T,
    double sigma,
    double q,
    Py_ssize_t nsteps,
    bint is_american,
    bint use_bbs,
    bint use_boundary,
    bint use_otm,
    int eps_mode,
    double otm_eps,
    double* V,
    double* d_pow,
    double* ratio_pow,
) noexcept nogil:
    """Single-contract stabilized Leisen-Reimer + Chen-Joshi OTM truncation kernel."""
    cdef int p_status
    cdef bint is_call = callput > 0
    cdef bint eff_american, do_prune, can_otm_euro
    cdef double xi = 1.0 if is_call else -1.0
    cdef double dt, u = 0.0, d = 0.0, p = 0.0, qp = 0.0
    cdef double disc, w_u, w_d, eps_eff
    cdef double log_S0, log_K, log_u, log_d, log_ratio, max_log_s, min_log_s
    cdef double s_base, cont, intr, v_bs, v_right, v_left
    cdef Py_ssize_t n_top, start_step, step, step2, k, j
    cdef Py_ssize_t kstar, new_kstar, stopped_at
    cdef Py_ssize_t k_hi, k_lo, upper, lo, lim

    if not _is_valid_row(S0, K, r, T, sigma, q):
        return NAN

    if T == 0.0 or sigma == 0.0:
        return _price_degenerate_nogil(callput, S0, K, r, T, q, is_american)

    if nsteps == 1 and use_bbs:
        v_bs = _bs_exact_nogil(xi, S0, K, r, q, sigma, T)
        if is_american:
            intr = _max0(xi * (S0 - K))
            return _clamp_lower(v_bs, intr)
        return v_bs

    dt = T / (<double>nsteps)
    p_status = lr_params_c(S0, K, r, q, sigma, T, <int>nsteps, &u, &d, &p, &qp)
    if p_status != 0:
        p_status = tian_params_c(r, q, sigma, dt, &u, &d, &p)
        if p_status != 0:
            return NAN
        qp = 1.0 - p

    disc = exp(-r * dt)
    w_u = disc * p
    w_d = disc * qp
    if not (isfinite(disc) and isfinite(w_u) and isfinite(w_d)):
        return NAN

    log_S0 = log(S0)
    log_K = log(K)
    log_u = log(u)
    log_d = log(d)
    log_ratio = log_u - log_d
    if not (
        isfinite(log_S0)
        and isfinite(log_K)
        and isfinite(log_u)
        and isfinite(log_d)
        and isfinite(log_ratio)
    ):
        return NAN

    max_log_s = log_S0 + (<double>nsteps) * (log_u if log_u > 0.0 else 0.0)
    if log_S0 + (<double>nsteps) * log_d > max_log_s:
        max_log_s = log_S0 + (<double>nsteps) * log_d
    if max_log_s > 700.0:
        return NAN

    eff_american = is_american and not (use_boundary and _is_merton_no_exercise(is_call, r, q))

    min_log_s = log_S0 + (<double>nsteps) * log_d
    if (<double>nsteps) * fabs(log_ratio) > 680.0 or min_log_s < -680.0:
        v_bs = _price_log_space_single_nogil(
            is_call, K, r, q, sigma, dt, disc, w_u, w_d,
            log_S0, log_K, log_u, log_d, nsteps, eff_american, use_bbs, V
        )
        return v_bs if isfinite(v_bs) else NAN

    n_top = (nsteps - 1) if use_bbs else nsteps
    _fill_general_spot_tables(S0, log_S0, u, d, log_d, log_ratio, n_top, d_pow, ratio_pow)

    # Zero-overhead fast path mirroring v09 verbatim when use_otm is False
    if not use_otm:
        return _lr_v09_backward_nogil(
            is_call, is_american, eff_american, use_bbs, use_boundary,
            K, r, q, sigma, dt, disc, u, d, p, qp, w_u, w_d,
            log_S0, log_K, log_d, log_ratio, nsteps, d_pow, ratio_pow, V
        )

    eps_eff = _compute_otm_eps_nogil(otm_eps, eps_mode, nsteps, S0, K, r, T)

    # --- European / Merton Pure-Continuation Path ---
    if not eff_american:
        can_otm_euro = (
            (d > 0.0 and u > d and w_u >= 0.0 and w_d >= 0.0)
            and not (is_american and q < 0.0)
        )
        if not can_otm_euro:
            return _lr_v09_backward_nogil(
                is_call, is_american, False, use_bbs, use_boundary,
                K, r, q, sigma, dt, disc, u, d, p, qp, w_u, w_d,
                log_S0, log_K, log_d, log_ratio, nsteps, d_pow, ratio_pow, V
            )

        if use_bbs:
            _init_general_bbs_layer_nm1(
                is_call, False, K, r, q, sigma, dt, disc,
                log_S0, log_K, log_d, log_ratio, nsteps, d_pow, ratio_pow, V
            )
            start_step = nsteps - 2
            if is_call:
                k_lo = 0
                while k_lo < nsteps and V[k_lo] <= eps_eff:
                    k_lo += 1
                if k_lo >= nsteps:
                    return _max0(xi * (S0 - K)) if is_american else 0.0
                if k_lo > 0:
                    V[k_lo - 1] = 0.0
            else:
                k_hi = nsteps - 1
                while k_hi >= 0 and V[k_hi] <= eps_eff:
                    k_hi -= 1
                if k_hi < 0:
                    return _max0(xi * (S0 - K)) if is_american else 0.0
                if k_hi + 1 <= nsteps:
                    V[k_hi + 1] = 0.0
        else:
            start_step = nsteps - 1
            if is_call:
                k_lo = _init_terminal_call_otm_nogil(
                    K, log_S0, log_K, log_d, log_ratio, nsteps, eps_eff, d_pow, ratio_pow, V
                )
                if k_lo > nsteps:
                    return _max0(xi * (S0 - K)) if is_american else 0.0
            else:
                k_hi = _init_terminal_put_otm_nogil(
                    K, log_S0, log_K, log_d, log_ratio, nsteps, eps_eff, d_pow, ratio_pow, V
                )
                if k_hi < 0:
                    return _max0(xi * (S0 - K)) if is_american else 0.0

        if is_call:
            for step in range(start_step, -1, -1):
                lo = (k_lo - 1) if k_lo > 0 else 0
                if lo > step:
                    V[0] = 0.0
                    break
                for j in range(lo, step + 1):
                    V[j] = w_u * V[j + 1] + w_d * V[j]
                if step > 0:
                    k_lo = lo
                    while k_lo <= step and V[k_lo] <= eps_eff:
                        k_lo += 1
                    if k_lo > 0:
                        V[k_lo - 1] = 0.0
        else:
            for step in range(start_step, -1, -1):
                upper = step if step < k_hi else k_hi
                if upper < 0:
                    V[0] = 0.0
                    break
                for j in range(upper + 1):
                    V[j] = w_u * V[j + 1] + w_d * V[j]
                if step > 0:
                    k_hi = upper
                    while k_hi >= 0 and V[k_hi] <= eps_eff:
                        k_hi -= 1
                    if k_hi + 1 <= nsteps:
                        V[k_hi + 1] = 0.0

        if not isfinite(V[0]):
            return NAN
        if is_american:
            return _clamp_lower(V[0], _max0(xi * (S0 - K)))
        return V[0]

    # --- American Path ---
    do_prune = use_boundary and _can_prune_american(is_call, r, q, dt, u, d, p, qp)

    if not do_prune:
        if not (use_boundary and _can_otm_unpruned_american(is_call, r, q, u, d, w_u, w_d)):
            return _lr_v09_backward_nogil(
                is_call, is_american, True, use_bbs, False,
                K, r, q, sigma, dt, disc, u, d, p, qp, w_u, w_d,
                log_S0, log_K, log_d, log_ratio, nsteps, d_pow, ratio_pow, V
            )

        # Unpruned American with one-sided Theorem 4 OTM truncation
        if use_bbs:
            _init_general_bbs_layer_nm1(
                is_call, True, K, r, q, sigma, dt, disc,
                log_S0, log_K, log_d, log_ratio, nsteps, d_pow, ratio_pow, V
            )
            start_step = nsteps - 2
            if is_call:
                k_lo = 0
                while k_lo < nsteps and V[k_lo] <= eps_eff:
                    k_lo += 1
                if k_lo >= nsteps:
                    return _max0(S0 - K)
                if k_lo > 0:
                    V[k_lo - 1] = 0.0
            else:
                k_hi = nsteps - 1
                while k_hi >= 0 and V[k_hi] <= eps_eff:
                    k_hi -= 1
                if k_hi < 0:
                    return _max0(K - S0)
                if k_hi + 1 <= nsteps:
                    V[k_hi + 1] = 0.0
        else:
            start_step = nsteps - 1
            if is_call:
                k_lo = _init_terminal_call_otm_nogil(
                    K, log_S0, log_K, log_d, log_ratio, nsteps, eps_eff, d_pow, ratio_pow, V
                )
                if k_lo > nsteps:
                    return _max0(S0 - K)
            else:
                k_hi = _init_terminal_put_otm_nogil(
                    K, log_S0, log_K, log_d, log_ratio, nsteps, eps_eff, d_pow, ratio_pow, V
                )
                if k_hi < 0:
                    return _max0(K - S0)

        if is_call:
            for step in range(start_step, -1, -1):
                lo = (k_lo - 1) if k_lo > 0 else 0
                if lo > step:
                    V[0] = 0.0
                    break
                s_base = d_pow[step]
                for k in range(lo, step + 1):
                    cont = w_u * V[k + 1] + w_d * V[k]
                    intr = s_base * ratio_pow[k] - K
                    V[k] = intr if cont < intr else cont
                if step > 0:
                    k_lo = lo
                    while k_lo <= step and V[k_lo] <= eps_eff:
                        k_lo += 1
                    if k_lo > 0:
                        V[k_lo - 1] = 0.0
        else:
            for step in range(start_step, -1, -1):
                upper = step if step < k_hi else k_hi
                if upper < 0:
                    V[0] = 0.0
                    break
                s_base = d_pow[step]
                for k in range(upper + 1):
                    cont = w_u * V[k + 1] + w_d * V[k]
                    intr = K - s_base * ratio_pow[k]
                    V[k] = intr if cont < intr else cont
                if step > 0:
                    k_hi = upper
                    while k_hi >= 0 and V[k_hi] <= eps_eff:
                        k_hi -= 1
                    if k_hi + 1 <= nsteps:
                        V[k_hi + 1] = 0.0

        if not isfinite(V[0]):
            return NAN
        return _clamp_lower(V[0], _max0(xi * (S0 - K)))

    # --- Pruned American 3-Zone + Chen-Joshi OTM Truncation ---
    if not is_call:
        if not use_bbs:
            k_hi = _init_terminal_put_otm_nogil(
                K, log_S0, log_K, log_d, log_ratio, nsteps, eps_eff, d_pow, ratio_pow, V
            )
            if k_hi < 0:
                return _max0(K - S0)

            # Step N - 1: establish exact kstar and initial k_hi
            step = nsteps - 1
            s_base = d_pow[step]
            kstar = -1
            upper = step if step < k_hi else k_hi
            for k in range(upper + 1):
                cont = w_u * V[k + 1] + w_d * V[k]
                intr = K - s_base * ratio_pow[k]
                if intr > cont:
                    V[k] = intr
                    kstar = k
                else:
                    V[k] = cont
            if step > 0:
                k_hi = upper
                while k_hi > kstar and k_hi >= 0 and V[k_hi] <= eps_eff:
                    k_hi -= 1
                if k_hi + 1 <= nsteps:
                    V[k_hi + 1] = 0.0

            # Steps N - 2 down to 0
            for step in range(nsteps - 2, -1, -1):
                if kstar < 0:
                    # Permanent Cone Exit (strictly gated on not use_bbs) + OTM upper bound
                    for step2 in range(step, -1, -1):
                        upper = step2 if step2 < k_hi else k_hi
                        if upper < 0:
                            V[0] = 0.0
                            break
                        for j in range(upper + 1):
                            V[j] = w_u * V[j + 1] + w_d * V[j]
                        if step2 > 0:
                            k_hi = upper
                            while k_hi >= 0 and V[k_hi] <= eps_eff:
                                k_hi -= 1
                            if k_hi + 1 <= nsteps:
                                V[k_hi + 1] = 0.0
                    break

                s_base = d_pow[step]
                if kstar >= 1:
                    V[kstar - 1] = K - s_base * ratio_pow[kstar - 1]
                new_kstar = kstar - 1

                upper = step if step < k_hi else k_hi
                k = kstar
                while k <= upper:
                    cont = w_u * V[k + 1] + w_d * V[k]
                    intr = K - s_base * ratio_pow[k]
                    if intr > cont:
                        V[k] = intr
                        new_kstar = k
                        k += 1
                    else:
                        V[k] = cont
                        k += 1
                        break

                # Zone 3: branchless SIMD loop bounded by upper + 1
                for j in range(k, upper + 1):
                    V[j] = w_u * V[j + 1] + w_d * V[j]

                if step > 0:
                    k_hi = upper
                    while k_hi > new_kstar and k_hi >= 0 and V[k_hi] <= eps_eff:
                        k_hi -= 1
                    if k_hi + 1 <= nsteps:
                        V[k_hi + 1] = 0.0

                kstar = new_kstar
        else:
            # BBS American Put (nsteps >= 3, NEVER trigger Permanent Cone Exit)
            kstar = _init_general_bbs_layer_nm1(
                False, True, K, r, q, sigma, dt, disc,
                log_S0, log_K, log_d, log_ratio, nsteps, d_pow, ratio_pow, V
            )
            k_hi = nsteps - 1
            while k_hi > kstar and k_hi >= 0 and V[k_hi] <= eps_eff:
                k_hi -= 1
            if k_hi < 0:
                V[0] = 0.0
            else:
                if k_hi + 1 <= nsteps:
                    V[k_hi + 1] = 0.0
                for step in range(nsteps - 2, -1, -1):
                    upper = step if step < k_hi else k_hi
                    if upper < 0:
                        V[0] = 0.0
                        break
                    s_base = d_pow[step]
                    if kstar >= 1:
                        V[kstar - 1] = K - s_base * ratio_pow[kstar - 1]
                    new_kstar = (kstar - 1) if kstar >= 0 else -1

                    k = kstar if kstar >= 0 else 0
                    while k <= upper:
                        cont = w_u * V[k + 1] + w_d * V[k]
                        intr = K - s_base * ratio_pow[k]
                        if intr > cont:
                            V[k] = intr
                            new_kstar = k
                            k += 1
                        else:
                            V[k] = cont
                            k += 1
                            break

                    for j in range(k, upper + 1):
                        V[j] = w_u * V[j + 1] + w_d * V[j]

                    if step > 0:
                        k_hi = upper
                        while k_hi > new_kstar and k_hi >= 0 and V[k_hi] <= eps_eff:
                            k_hi -= 1
                        if k_hi + 1 <= nsteps:
                            V[k_hi + 1] = 0.0

                    kstar = new_kstar
    else:
        if not use_bbs:
            k_lo = _init_terminal_call_otm_nogil(
                K, log_S0, log_K, log_d, log_ratio, nsteps, eps_eff, d_pow, ratio_pow, V
            )
            if k_lo > nsteps:
                return _max0(S0 - K)

            # Step N - 1: establish exact kstar and initial k_lo
            step = nsteps - 1
            s_base = d_pow[step]
            kstar = nsteps
            lo = (k_lo - 1) if k_lo > 0 else 0
            for k in range(lo, step + 1):
                cont = w_u * V[k + 1] + w_d * V[k]
                intr = s_base * ratio_pow[k] - K
                if intr > cont:
                    V[k] = intr
                    if kstar == nsteps:
                        kstar = k
                else:
                    V[k] = cont
            if step > 0:
                k_lo = lo
                lim = kstar if kstar <= step + 1 else (step + 1)
                while k_lo < lim and V[k_lo] <= eps_eff:
                    k_lo += 1
                if k_lo > 0:
                    V[k_lo - 1] = 0.0

            # Steps N - 2 down to 0
            for step in range(nsteps - 2, -1, -1):
                if kstar > step + 1:
                    # Permanent Cone Exit (strictly gated on not use_bbs) + OTM lower bound
                    for step2 in range(step, -1, -1):
                        lo = (k_lo - 1) if k_lo > 0 else 0
                        if lo > step2:
                            V[0] = 0.0
                            break
                        for j in range(lo, step2 + 1):
                            V[j] = w_u * V[j + 1] + w_d * V[j]
                        if step2 > 0:
                            k_lo = lo
                            while k_lo <= step2 and V[k_lo] <= eps_eff:
                                k_lo += 1
                            if k_lo > 0:
                                V[k_lo - 1] = 0.0
                    break

                s_base = d_pow[step]
                k = (kstar - 1) if kstar <= step else step
                new_kstar = kstar if kstar <= step else (step + 1)
                lo = (k_lo - 1) if k_lo > 0 else 0

                v_right = V[k + 1]
                if kstar <= step:
                    V[kstar] = s_base * ratio_pow[kstar] - K

                stopped_at = -1
                v_left = 0.0
                while k >= lo:
                    v_left = V[k]
                    cont = w_u * v_right + w_d * v_left
                    intr = s_base * ratio_pow[k] - K
                    if intr > cont:
                        V[k] = intr
                        new_kstar = k
                        v_right = v_left
                        k -= 1
                    else:
                        V[k] = cont
                        stopped_at = k
                        break

                # Zone 3: branchless SIMD loop starting at lo
                if stopped_at >= 1 and lo < stopped_at:
                    for j in range(lo, stopped_at - 1):
                        V[j] = w_u * V[j + 1] + w_d * V[j]
                    V[stopped_at - 1] = w_u * v_left + w_d * V[stopped_at - 1]

                if step > 0:
                    k_lo = lo
                    lim = new_kstar if new_kstar <= step + 1 else (step + 1)
                    while k_lo < lim and V[k_lo] <= eps_eff:
                        k_lo += 1
                    if k_lo > 0:
                        V[k_lo - 1] = 0.0

                kstar = new_kstar
        else:
            # BBS American Call (nsteps >= 3, NEVER trigger Permanent Cone Exit)
            kstar = _init_general_bbs_layer_nm1(
                True, True, K, r, q, sigma, dt, disc,
                log_S0, log_K, log_d, log_ratio, nsteps, d_pow, ratio_pow, V
            )
            k_lo = 0
            lim = kstar if kstar <= nsteps else nsteps
            while k_lo < lim and V[k_lo] <= eps_eff:
                k_lo += 1
            if k_lo >= nsteps:
                V[0] = 0.0
            else:
                if k_lo > 0:
                    V[k_lo - 1] = 0.0
                for step in range(nsteps - 2, -1, -1):
                    lo = (k_lo - 1) if k_lo > 0 else 0
                    if lo > step:
                        V[0] = 0.0
                        break
                    s_base = d_pow[step]
                    k = (kstar - 1) if kstar <= step else step
                    new_kstar = kstar if kstar <= step else (step + 1)

                    v_right = V[k + 1]
                    if kstar <= step:
                        V[kstar] = s_base * ratio_pow[kstar] - K

                    stopped_at = -1
                    v_left = 0.0
                    while k >= lo:
                        v_left = V[k]
                        cont = w_u * v_right + w_d * v_left
                        intr = s_base * ratio_pow[k] - K
                        if intr > cont:
                            V[k] = intr
                            new_kstar = k
                            v_right = v_left
                            k -= 1
                        else:
                            V[k] = cont
                            stopped_at = k
                            break

                    if stopped_at >= 1 and lo < stopped_at:
                        for j in range(lo, stopped_at - 1):
                            V[j] = w_u * V[j + 1] + w_d * V[j]
                        V[stopped_at - 1] = w_u * v_left + w_d * V[stopped_at - 1]

                    if step > 0:
                        k_lo = lo
                        lim = new_kstar if new_kstar <= step + 1 else (step + 1)
                        while k_lo < lim and V[k_lo] <= eps_eff:
                            k_lo += 1
                        if k_lo > 0:
                            V[k_lo - 1] = 0.0

                    kstar = new_kstar

    if not isfinite(V[0]):
        return NAN
    if is_american:
        return _clamp_lower(V[0], _max0(xi * (S0 - K)))
    return V[0]


cdef inline double _lr_otm_richardson_single_nogil(
    signed char callput,
    double S0,
    double K,
    double r,
    double T,
    double sigma,
    double q,
    Py_ssize_t nsteps,
    Py_ssize_t n_half,
    bint is_american,
    bint use_boundary,
    bint use_otm,
    int eps_mode,
    double otm_eps,
    double* V,
    double* d_pow,
    double* ratio_pow,
) noexcept nogil:
    """Two-point generalized Richardson extrapolation on plain LR + OTM truncation."""
    cdef double v_n, v_h, n_d, nh_d, n2, nh2, raw, lb, xi

    if not _is_valid_row(S0, K, r, T, sigma, q):
        return NAN

    if T == 0.0 or sigma == 0.0:
        return _price_degenerate_nogil(callput, S0, K, r, T, q, is_american)

    v_n = _lr_otm_price_single_nogil(
        callput, S0, K, r, T, sigma, q, nsteps, is_american, False, use_boundary,
        use_otm, eps_mode, otm_eps, V, d_pow, ratio_pow
    )
    if not isfinite(v_n):
        return NAN

    v_h = _lr_otm_price_single_nogil(
        callput, S0, K, r, T, sigma, q, n_half, is_american, False, use_boundary,
        use_otm, eps_mode, otm_eps, V, d_pow, ratio_pow
    )
    if not isfinite(v_h):
        return NAN

    n_d = <double>nsteps
    nh_d = <double>n_half
    if is_american:
        raw = (n_d * v_n - nh_d * v_h) / (n_d - nh_d)
        xi = 1.0 if callput > 0 else -1.0
        lb = _max0(xi * (S0 - K))
        return _clamp_lower(raw, lb)
    else:
        n2 = n_d * n_d
        nh2 = nh_d * nh_d
        raw = (n2 * v_n - nh2 * v_h) / (n2 - nh2)
        return _max0(raw)


# =============================================================================
# Separate Non-Hot Telemetry Kernel (Zero Overhead on Timed Pricing Path)
# =============================================================================

cdef void _lr_otm_price_single_stats_nogil(
    signed char callput,
    double S0,
    double K,
    double r,
    double T,
    double sigma,
    double q,
    Py_ssize_t nsteps,
    bint is_american,
    bint use_bbs,
    bint use_boundary,
    bint use_otm,
    int eps_mode,
    double otm_eps,
    double* V,
    double* d_pow,
    double* ratio_pow,
    OtmEvalStats* stats,
) noexcept nogil:
    """Instrument exact node counts and path counters for one grid evaluation."""
    cdef int p_status
    cdef bint is_call = callput > 0
    cdef bint eff_american, do_prune, can_otm_euro
    cdef double dt, u = 0.0, d = 0.0, p = 0.0, qp = 0.0
    cdef double disc, w_u, w_d, eps_eff
    cdef double log_S0, log_K, log_u, log_d, log_ratio, max_log_s, min_log_s
    cdef double s_base, cont, intr, v_right, v_left
    cdef Py_ssize_t n_top, start_step, step, step2, k, j
    cdef Py_ssize_t kstar, new_kstar, stopped_at
    cdef Py_ssize_t k_hi, k_lo, upper, lo, lim, k_start, k_top
    cdef long long full_n, v09_n, v11_n

    stats.full_nodes = 0
    stats.v09_nodes = 0
    stats.v11_nodes = 0
    stats.lr_fallback = 0
    stats.otm_active = 0
    stats.otm_bypassed_non_prune = 0
    stats.log_space_fallback = 0
    stats.early_zero_exit = 0

    if nsteps == 1 and use_bbs:
        stats.full_nodes = 1
        stats.v09_nodes = 1
        stats.v11_nodes = 1
        if use_otm:
            stats.otm_bypassed_non_prune = 1
        return

    full_n = (<long long>nsteps) * (<long long>(nsteps + 1)) // 2
    if use_bbs:
        full_n = (<long long>(nsteps - 1)) * (<long long>nsteps) // 2
    stats.full_nodes = full_n

    dt = T / (<double>nsteps)
    p_status = lr_params_c(S0, K, r, q, sigma, T, <int>nsteps, &u, &d, &p, &qp)
    if p_status != 0:
        stats.lr_fallback = 1
        p_status = tian_params_c(r, q, sigma, dt, &u, &d, &p)
        if p_status != 0:
            stats.v09_nodes = full_n
            stats.v11_nodes = full_n
            return
        qp = 1.0 - p

    disc = exp(-r * dt)
    w_u = disc * p
    w_d = disc * qp
    if not (isfinite(disc) and isfinite(w_u) and isfinite(w_d)):
        stats.v09_nodes = full_n
        stats.v11_nodes = full_n
        return

    log_S0 = log(S0)
    log_K = log(K)
    log_u = log(u)
    log_d = log(d)
    log_ratio = log_u - log_d
    if not (
        isfinite(log_S0)
        and isfinite(log_K)
        and isfinite(log_u)
        and isfinite(log_d)
        and isfinite(log_ratio)
    ):
        stats.v09_nodes = full_n
        stats.v11_nodes = full_n
        return

    max_log_s = log_S0 + (<double>nsteps) * (log_u if log_u > 0.0 else 0.0)
    if log_S0 + (<double>nsteps) * log_d > max_log_s:
        max_log_s = log_S0 + (<double>nsteps) * log_d
    if max_log_s > 700.0:
        stats.v09_nodes = full_n
        stats.v11_nodes = full_n
        return

    eff_american = is_american and not (use_boundary and _is_merton_no_exercise(is_call, r, q))

    min_log_s = log_S0 + (<double>nsteps) * log_d
    if (<double>nsteps) * fabs(log_ratio) > 680.0 or min_log_s < -680.0:
        stats.log_space_fallback = 1
        stats.v09_nodes = full_n
        stats.v11_nodes = full_n
        return

    n_top = (nsteps - 1) if use_bbs else nsteps
    _fill_general_spot_tables(S0, log_S0, u, d, log_d, log_ratio, n_top, d_pow, ratio_pow)

    # --- European / Merton Path ---
    if not eff_american:
        can_otm_euro = (
            use_otm
            and (d > 0.0 and u > d and w_u >= 0.0 and w_d >= 0.0)
            and not (is_american and q < 0.0)
        )
        if not can_otm_euro:
            if use_otm:
                stats.otm_bypassed_non_prune = 1
            stats.v09_nodes = full_n
            stats.v11_nodes = full_n
            return

        stats.otm_active = 1
        eps_eff = _compute_otm_eps_nogil(otm_eps, eps_mode, nsteps, S0, K, r, T)
        stats.v09_nodes = full_n
        v11_n = 0

        if use_bbs:
            _init_general_bbs_layer_nm1(
                is_call, False, K, r, q, sigma, dt, disc,
                log_S0, log_K, log_d, log_ratio, nsteps, d_pow, ratio_pow, V
            )
            start_step = nsteps - 2
            if is_call:
                k_lo = 0
                while k_lo < nsteps and V[k_lo] <= eps_eff:
                    k_lo += 1
                if k_lo >= nsteps:
                    stats.early_zero_exit = 1
                    stats.v11_nodes = 0
                    return
                if k_lo > 0:
                    V[k_lo - 1] = 0.0
            else:
                k_hi = nsteps - 1
                while k_hi >= 0 and V[k_hi] <= eps_eff:
                    k_hi -= 1
                if k_hi < 0:
                    stats.early_zero_exit = 1
                    stats.v11_nodes = 0
                    return
                if k_hi + 1 <= nsteps:
                    V[k_hi + 1] = 0.0
        else:
            start_step = nsteps - 1
            if is_call:
                k_lo = _init_terminal_call_otm_nogil(
                    K, log_S0, log_K, log_d, log_ratio, nsteps, eps_eff, d_pow, ratio_pow, V
                )
                if k_lo > nsteps:
                    stats.early_zero_exit = 1
                    stats.v11_nodes = 0
                    return
            else:
                k_hi = _init_terminal_put_otm_nogil(
                    K, log_S0, log_K, log_d, log_ratio, nsteps, eps_eff, d_pow, ratio_pow, V
                )
                if k_hi < 0:
                    stats.early_zero_exit = 1
                    stats.v11_nodes = 0
                    return

        if is_call:
            for step in range(start_step, -1, -1):
                lo = (k_lo - 1) if k_lo > 0 else 0
                if lo > step:
                    stats.early_zero_exit = 1
                    V[0] = 0.0
                    break
                v11_n += <long long>(step - lo + 1)
                for j in range(lo, step + 1):
                    V[j] = w_u * V[j + 1] + w_d * V[j]
                if step > 0:
                    k_lo = lo
                    while k_lo <= step and V[k_lo] <= eps_eff:
                        k_lo += 1
                    if k_lo > 0:
                        V[k_lo - 1] = 0.0
        else:
            for step in range(start_step, -1, -1):
                upper = step if step < k_hi else k_hi
                if upper < 0:
                    stats.early_zero_exit = 1
                    V[0] = 0.0
                    break
                v11_n += <long long>(upper + 1)
                for j in range(upper + 1):
                    V[j] = w_u * V[j + 1] + w_d * V[j]
                if step > 0:
                    k_hi = upper
                    while k_hi >= 0 and V[k_hi] <= eps_eff:
                        k_hi -= 1
                    if k_hi + 1 <= nsteps:
                        V[k_hi + 1] = 0.0

        stats.v11_nodes = v11_n
        return

    # --- American Path ---
    do_prune = use_boundary and _can_prune_american(is_call, r, q, dt, u, d, p, qp)

    if not do_prune:
        if not (use_otm and use_boundary and _can_otm_unpruned_american(is_call, r, q, u, d, w_u, w_d)):
            if use_otm:
                stats.otm_bypassed_non_prune = 1
            stats.v09_nodes = full_n
            stats.v11_nodes = full_n
            return

        stats.otm_active = 1
        eps_eff = _compute_otm_eps_nogil(otm_eps, eps_mode, nsteps, S0, K, r, T)
        stats.v09_nodes = full_n
        v11_n = 0

        if use_bbs:
            _init_general_bbs_layer_nm1(
                is_call, True, K, r, q, sigma, dt, disc,
                log_S0, log_K, log_d, log_ratio, nsteps, d_pow, ratio_pow, V
            )
            start_step = nsteps - 2
            if is_call:
                k_lo = 0
                while k_lo < nsteps and V[k_lo] <= eps_eff:
                    k_lo += 1
                if k_lo >= nsteps:
                    stats.early_zero_exit = 1
                    stats.v11_nodes = 0
                    return
                if k_lo > 0:
                    V[k_lo - 1] = 0.0
            else:
                k_hi = nsteps - 1
                while k_hi >= 0 and V[k_hi] <= eps_eff:
                    k_hi -= 1
                if k_hi < 0:
                    stats.early_zero_exit = 1
                    stats.v11_nodes = 0
                    return
                if k_hi + 1 <= nsteps:
                    V[k_hi + 1] = 0.0
        else:
            start_step = nsteps - 1
            if is_call:
                k_lo = _init_terminal_call_otm_nogil(
                    K, log_S0, log_K, log_d, log_ratio, nsteps, eps_eff, d_pow, ratio_pow, V
                )
                if k_lo > nsteps:
                    stats.early_zero_exit = 1
                    stats.v11_nodes = 0
                    return
            else:
                k_hi = _init_terminal_put_otm_nogil(
                    K, log_S0, log_K, log_d, log_ratio, nsteps, eps_eff, d_pow, ratio_pow, V
                )
                if k_hi < 0:
                    stats.early_zero_exit = 1
                    stats.v11_nodes = 0
                    return

        if is_call:
            for step in range(start_step, -1, -1):
                lo = (k_lo - 1) if k_lo > 0 else 0
                if lo > step:
                    stats.early_zero_exit = 1
                    V[0] = 0.0
                    break
                v11_n += <long long>(step - lo + 1)
                s_base = d_pow[step]
                for k in range(lo, step + 1):
                    cont = w_u * V[k + 1] + w_d * V[k]
                    intr = s_base * ratio_pow[k] - K
                    V[k] = intr if cont < intr else cont
                if step > 0:
                    k_lo = lo
                    while k_lo <= step and V[k_lo] <= eps_eff:
                        k_lo += 1
                    if k_lo > 0:
                        V[k_lo - 1] = 0.0
        else:
            for step in range(start_step, -1, -1):
                upper = step if step < k_hi else k_hi
                if upper < 0:
                    stats.early_zero_exit = 1
                    V[0] = 0.0
                    break
                v11_n += <long long>(upper + 1)
                s_base = d_pow[step]
                for k in range(upper + 1):
                    cont = w_u * V[k + 1] + w_d * V[k]
                    intr = K - s_base * ratio_pow[k]
                    V[k] = intr if cont < intr else cont
                if step > 0:
                    k_hi = upper
                    while k_hi >= 0 and V[k_hi] <= eps_eff:
                        k_hi -= 1
                    if k_hi + 1 <= nsteps:
                        V[k_hi + 1] = 0.0

        stats.v11_nodes = v11_n
        return

    v09_n = 0
    v11_n = 0

    if not use_otm:
        # Mirror v09 pruned path to get exact v09_equiv_nodes with otm_nodes_skipped == 0
        if use_bbs:
            kstar = _init_general_bbs_layer_nm1(
                is_call, True, K, r, q, sigma, dt, disc,
                log_S0, log_K, log_d, log_ratio, nsteps, d_pow, ratio_pow, V
            )
        else:
            s_base = d_pow[nsteps]
            step = nsteps - 1
            v09_n += <long long>(step + 1)
            if is_call:
                for k in range(nsteps + 1):
                    V[k] = _max0(s_base * ratio_pow[k] - K)
                s_base = d_pow[step]
                kstar = nsteps
                for k in range(step + 1):
                    cont = w_u * V[k + 1] + w_d * V[k]
                    intr = s_base * ratio_pow[k] - K
                    if intr > cont:
                        V[k] = intr
                        if kstar == nsteps:
                            kstar = k
                    else:
                        V[k] = cont
            else:
                for k in range(nsteps + 1):
                    V[k] = _max0(K - s_base * ratio_pow[k])
                s_base = d_pow[step]
                kstar = -1
                for k in range(step + 1):
                    cont = w_u * V[k + 1] + w_d * V[k]
                    intr = K - s_base * ratio_pow[k]
                    if intr > cont:
                        V[k] = intr
                        kstar = k
                    else:
                        V[k] = cont

        if not is_call:
            for step in range(nsteps - 2, -1, -1):
                if (not use_bbs) and kstar < 0:
                    v09_n += (<long long>(step + 1)) * (<long long>(step + 2)) // 2
                    break
                s_base = d_pow[step]
                if kstar >= 1:
                    V[kstar - 1] = K - s_base * ratio_pow[kstar - 1]
                    v09_n += 1
                new_kstar = (kstar - 1) if kstar >= 0 else -1
                k_start = kstar if kstar >= 0 else 0
                if k_start <= step:
                    v09_n += <long long>(step - k_start + 1)
                k = k_start
                while k <= step:
                    cont = w_u * V[k + 1] + w_d * V[k]
                    intr = K - s_base * ratio_pow[k]
                    if intr > cont:
                        V[k] = intr
                        new_kstar = k
                        k += 1
                    else:
                        V[k] = cont
                        k += 1
                        break
                for j in range(k, step + 1):
                    V[j] = w_u * V[j + 1] + w_d * V[j]
                kstar = new_kstar
        else:
            for step in range(nsteps - 2, -1, -1):
                if (not use_bbs) and kstar > step + 1:
                    v09_n += (<long long>(step + 1)) * (<long long>(step + 2)) // 2
                    break
                s_base = d_pow[step]
                k_top = (kstar - 1) if kstar <= step else step
                new_kstar = kstar if kstar <= step else (step + 1)
                v_right = V[k_top + 1]
                if kstar <= step:
                    V[kstar] = s_base * ratio_pow[kstar] - K
                    v09_n += 1
                if k_top >= 0:
                    v09_n += <long long>(k_top + 1)
                stopped_at = -1
                v_left = 0.0
                k = k_top
                while k >= 0:
                    v_left = V[k]
                    cont = w_u * v_right + w_d * v_left
                    intr = s_base * ratio_pow[k] - K
                    if intr > cont:
                        V[k] = intr
                        new_kstar = k
                        v_right = v_left
                        k -= 1
                    else:
                        V[k] = cont
                        stopped_at = k
                        break
                if stopped_at >= 1:
                    for j in range(stopped_at - 1):
                        V[j] = w_u * V[j + 1] + w_d * V[j]
                    V[stopped_at - 1] = w_u * v_left + w_d * V[stopped_at - 1]
                kstar = new_kstar

        if v09_n > full_n:
            v09_n = full_n
        stats.v09_nodes = v09_n
        stats.v11_nodes = v09_n
        return

    # --- Pruned American WITH OTM Active ---
    stats.otm_active = 1
    eps_eff = _compute_otm_eps_nogil(otm_eps, eps_mode, nsteps, S0, K, r, T)

    if not is_call:
        if not use_bbs:
            k_hi = _init_terminal_put_otm_nogil(
                K, log_S0, log_K, log_d, log_ratio, nsteps, eps_eff, d_pow, ratio_pow, V
            )
            if k_hi < 0:
                stats.early_zero_exit = 1
                stats.v09_nodes = full_n
                stats.v11_nodes = 0
                return

            step = nsteps - 1
            s_base = d_pow[step]
            kstar = -1
            upper = step if step < k_hi else k_hi
            v09_n += <long long>(step + 1)
            v11_n += <long long>(upper + 1)
            for k in range(upper + 1):
                cont = w_u * V[k + 1] + w_d * V[k]
                intr = K - s_base * ratio_pow[k]
                if intr > cont:
                    V[k] = intr
                    kstar = k
                else:
                    V[k] = cont
            if step > 0:
                k_hi = upper
                while k_hi > kstar and k_hi >= 0 and V[k_hi] <= eps_eff:
                    k_hi -= 1
                if k_hi + 1 <= nsteps:
                    V[k_hi + 1] = 0.0

            for step in range(nsteps - 2, -1, -1):
                if kstar < 0:
                    v09_n += (<long long>(step + 1)) * (<long long>(step + 2)) // 2
                    for step2 in range(step, -1, -1):
                        upper = step2 if step2 < k_hi else k_hi
                        if upper < 0:
                            stats.early_zero_exit = 1
                            V[0] = 0.0
                            break
                        v11_n += <long long>(upper + 1)
                        for j in range(upper + 1):
                            V[j] = w_u * V[j + 1] + w_d * V[j]
                        if step2 > 0:
                            k_hi = upper
                            while k_hi >= 0 and V[k_hi] <= eps_eff:
                                k_hi -= 1
                            if k_hi + 1 <= nsteps:
                                V[k_hi + 1] = 0.0
                    break

                s_base = d_pow[step]
                if kstar >= 1:
                    V[kstar - 1] = K - s_base * ratio_pow[kstar - 1]
                    v09_n += 1
                    v11_n += 1
                new_kstar = kstar - 1

                upper = step if step < k_hi else k_hi
                if kstar <= step:
                    v09_n += <long long>(step - kstar + 1)
                if kstar <= upper:
                    v11_n += <long long>(upper - kstar + 1)

                k = kstar
                while k <= upper:
                    cont = w_u * V[k + 1] + w_d * V[k]
                    intr = K - s_base * ratio_pow[k]
                    if intr > cont:
                        V[k] = intr
                        new_kstar = k
                        k += 1
                    else:
                        V[k] = cont
                        k += 1
                        break

                for j in range(k, upper + 1):
                    V[j] = w_u * V[j + 1] + w_d * V[j]

                if step > 0:
                    k_hi = upper
                    while k_hi > new_kstar and k_hi >= 0 and V[k_hi] <= eps_eff:
                        k_hi -= 1
                    if k_hi + 1 <= nsteps:
                        V[k_hi + 1] = 0.0

                kstar = new_kstar
        else:
            kstar = _init_general_bbs_layer_nm1(
                False, True, K, r, q, sigma, dt, disc,
                log_S0, log_K, log_d, log_ratio, nsteps, d_pow, ratio_pow, V
            )
            k_hi = nsteps - 1
            while k_hi > kstar and k_hi >= 0 and V[k_hi] <= eps_eff:
                k_hi -= 1
            if k_hi < 0:
                stats.early_zero_exit = 1
                stats.v09_nodes = full_n
                stats.v11_nodes = 0
                return
            if k_hi + 1 <= nsteps:
                V[k_hi + 1] = 0.0
            for step in range(nsteps - 2, -1, -1):
                upper = step if step < k_hi else k_hi
                if upper < 0:
                    stats.early_zero_exit = 1
                    v09_n += (<long long>(step + 1)) * (<long long>(step + 2)) // 2
                    break
                s_base = d_pow[step]
                if kstar >= 1:
                    V[kstar - 1] = K - s_base * ratio_pow[kstar - 1]
                    v09_n += 1
                    v11_n += 1
                new_kstar = (kstar - 1) if kstar >= 0 else -1
                k_start = kstar if kstar >= 0 else 0
                if k_start <= step:
                    v09_n += <long long>(step - k_start + 1)
                if k_start <= upper:
                    v11_n += <long long>(upper - k_start + 1)

                k = k_start
                while k <= upper:
                    cont = w_u * V[k + 1] + w_d * V[k]
                    intr = K - s_base * ratio_pow[k]
                    if intr > cont:
                        V[k] = intr
                        new_kstar = k
                        k += 1
                    else:
                        V[k] = cont
                        k += 1
                        break

                for j in range(k, upper + 1):
                    V[j] = w_u * V[j + 1] + w_d * V[j]

                if step > 0:
                    k_hi = upper
                    while k_hi > new_kstar and k_hi >= 0 and V[k_hi] <= eps_eff:
                        k_hi -= 1
                    if k_hi + 1 <= nsteps:
                        V[k_hi + 1] = 0.0

                kstar = new_kstar
    else:
        if not use_bbs:
            k_lo = _init_terminal_call_otm_nogil(
                K, log_S0, log_K, log_d, log_ratio, nsteps, eps_eff, d_pow, ratio_pow, V
            )
            if k_lo > nsteps:
                stats.early_zero_exit = 1
                stats.v09_nodes = full_n
                stats.v11_nodes = 0
                return

            step = nsteps - 1
            s_base = d_pow[step]
            kstar = nsteps
            lo = (k_lo - 1) if k_lo > 0 else 0
            v09_n += <long long>(step + 1)
            v11_n += <long long>(step - lo + 1)
            for k in range(lo, step + 1):
                cont = w_u * V[k + 1] + w_d * V[k]
                intr = s_base * ratio_pow[k] - K
                if intr > cont:
                    V[k] = intr
                    if kstar == nsteps:
                        kstar = k
                else:
                    V[k] = cont
            if step > 0:
                k_lo = lo
                lim = kstar if kstar <= step + 1 else (step + 1)
                while k_lo < lim and V[k_lo] <= eps_eff:
                    k_lo += 1
                if k_lo > 0:
                    V[k_lo - 1] = 0.0

            for step in range(nsteps - 2, -1, -1):
                if kstar > step + 1:
                    v09_n += (<long long>(step + 1)) * (<long long>(step + 2)) // 2
                    for step2 in range(step, -1, -1):
                        lo = (k_lo - 1) if k_lo > 0 else 0
                        if lo > step2:
                            stats.early_zero_exit = 1
                            V[0] = 0.0
                            break
                        v11_n += <long long>(step2 - lo + 1)
                        for j in range(lo, step2 + 1):
                            V[j] = w_u * V[j + 1] + w_d * V[j]
                        if step2 > 0:
                            k_lo = lo
                            while k_lo <= step2 and V[k_lo] <= eps_eff:
                                k_lo += 1
                            if k_lo > 0:
                                V[k_lo - 1] = 0.0
                    break

                s_base = d_pow[step]
                k_top = (kstar - 1) if kstar <= step else step
                new_kstar = kstar if kstar <= step else (step + 1)
                lo = (k_lo - 1) if k_lo > 0 else 0

                v_right = V[k_top + 1]
                if kstar <= step:
                    V[kstar] = s_base * ratio_pow[kstar] - K
                    v09_n += 1
                    v11_n += 1
                if k_top >= 0:
                    v09_n += <long long>(k_top + 1)
                if k_top >= lo:
                    v11_n += <long long>(k_top - lo + 1)

                stopped_at = -1
                v_left = 0.0
                k = k_top
                while k >= lo:
                    v_left = V[k]
                    cont = w_u * v_right + w_d * v_left
                    intr = s_base * ratio_pow[k] - K
                    if intr > cont:
                        V[k] = intr
                        new_kstar = k
                        v_right = v_left
                        k -= 1
                    else:
                        V[k] = cont
                        stopped_at = k
                        break

                if stopped_at >= 1 and lo < stopped_at:
                    for j in range(lo, stopped_at - 1):
                        V[j] = w_u * V[j + 1] + w_d * V[j]
                    V[stopped_at - 1] = w_u * v_left + w_d * V[stopped_at - 1]

                if step > 0:
                    k_lo = lo
                    lim = new_kstar if new_kstar <= step + 1 else (step + 1)
                    while k_lo < lim and V[k_lo] <= eps_eff:
                        k_lo += 1
                    if k_lo > 0:
                        V[k_lo - 1] = 0.0

                kstar = new_kstar
        else:
            kstar = _init_general_bbs_layer_nm1(
                True, True, K, r, q, sigma, dt, disc,
                log_S0, log_K, log_d, log_ratio, nsteps, d_pow, ratio_pow, V
            )
            k_lo = 0
            lim = kstar if kstar <= nsteps else nsteps
            while k_lo < lim and V[k_lo] <= eps_eff:
                k_lo += 1
            if k_lo >= nsteps:
                stats.early_zero_exit = 1
                stats.v09_nodes = full_n
                stats.v11_nodes = 0
                return
            if k_lo > 0:
                V[k_lo - 1] = 0.0
            for step in range(nsteps - 2, -1, -1):
                lo = (k_lo - 1) if k_lo > 0 else 0
                if lo > step:
                    stats.early_zero_exit = 1
                    v09_n += (<long long>(step + 1)) * (<long long>(step + 2)) // 2
                    break
                s_base = d_pow[step]
                k_top = (kstar - 1) if kstar <= step else step
                new_kstar = kstar if kstar <= step else (step + 1)

                v_right = V[k_top + 1]
                if kstar <= step:
                    V[kstar] = s_base * ratio_pow[kstar] - K
                    v09_n += 1
                    v11_n += 1
                if k_top >= 0:
                    v09_n += <long long>(k_top + 1)
                if k_top >= lo:
                    v11_n += <long long>(k_top - lo + 1)

                stopped_at = -1
                v_left = 0.0
                k = k_top
                while k >= lo:
                    v_left = V[k]
                    cont = w_u * v_right + w_d * v_left
                    intr = s_base * ratio_pow[k] - K
                    if intr > cont:
                        V[k] = intr
                        new_kstar = k
                        v_right = v_left
                        k -= 1
                    else:
                        V[k] = cont
                        stopped_at = k
                        break

                if stopped_at >= 1 and lo < stopped_at:
                    for j in range(lo, stopped_at - 1):
                        V[j] = w_u * V[j + 1] + w_d * V[j]
                    V[stopped_at - 1] = w_u * v_left + w_d * V[stopped_at - 1]

                if step > 0:
                    k_lo = lo
                    lim = new_kstar if new_kstar <= step + 1 else (step + 1)
                    while k_lo < lim and V[k_lo] <= eps_eff:
                        k_lo += 1
                    if k_lo > 0:
                        V[k_lo - 1] = 0.0

                kstar = new_kstar

    if v09_n > full_n:
        v09_n = full_n
    if v11_n > v09_n:
        v11_n = v09_n
    stats.v09_nodes = v09_n
    stats.v11_nodes = v11_n


# =============================================================================
# Upfront Validation & Broadcasting Helpers
# =============================================================================

cdef tuple _coerce_and_broadcast_inputs(callput, S, K, r, T, sigma, q):
    """Validate ndim <= 1, common length, strict callput in {-1, +1}, and broadcast."""
    raw_names = ("callput", "S", "K", "r", "T", "sigma", "q")
    raw_objs = (callput, S, K, r, T, sigma, q)
    arrs = []
    lengths = []

    for name, obj in zip(raw_names, raw_objs):
        arr = np.asarray(obj)
        if arr.ndim > 1:
            raise ValueError(f"{name} must be a scalar or 1D array, got {arr.ndim}D")
        arrs.append(arr)
        if arr.ndim == 1:
            lengths.append(arr.shape[0])

    cp_raw = arrs[0]
    if cp_raw.size > 0:
        if cp_raw.dtype == np.bool_:
            raise ValueError("callput values must be integers strictly in {-1, +1}, got bool")
        if not np.all((cp_raw == 1) | (cp_raw == -1)):
            raise ValueError("callput values must be strictly +1 or -1")

    cdef Py_ssize_t n = 1
    has_zero = any(L == 0 for L in lengths)
    non_one = {L for L in lengths if L != 1}

    if has_zero:
        if any(L > 1 for L in lengths):
            raise ValueError(f"Mismatched input array lengths: {lengths}")
        n = 0
    elif non_one:
        if len(non_one) > 1:
            raise ValueError(f"Mismatched input array lengths: {lengths}")
        n = next(iter(non_one))
    else:
        n = 1

    if n == 0:
        return (
            0,
            np.empty(0, dtype=np.int8),
            np.empty(0, dtype=np.float64),
            np.empty(0, dtype=np.float64),
            np.empty(0, dtype=np.float64),
            np.empty(0, dtype=np.float64),
            np.empty(0, dtype=np.float64),
            np.empty(0, dtype=np.float64),
        )

    cdef cnp.ndarray[cnp.int8_t, ndim=1] cp_arr
    if cp_raw.ndim == 0:
        cp_arr = np.full(n, int(cp_raw.item()), dtype=np.int8)
    elif cp_raw.shape[0] == 1 and n > 1:
        cp_arr = np.full(n, int(cp_raw[0]), dtype=np.int8)
    else:
        cp_arr = np.ascontiguousarray(cp_raw, dtype=np.int8)

    out_floats = []
    for idx in range(1, 7):
        a = arrs[idx]
        if a.ndim == 0:
            out_floats.append(np.full(n, float(a.item()), dtype=np.float64))
        elif a.shape[0] == 1 and n > 1:
            out_floats.append(np.full(n, float(a[0]), dtype=np.float64))
        else:
            out_floats.append(np.ascontiguousarray(a, dtype=np.float64))

    return (
        n,
        cp_arr,
        out_floats[0],
        out_floats[1],
        out_floats[2],
        out_floats[3],
        out_floats[4],
        out_floats[5],
    )


cdef int _parse_schedule(str schedule) except -1:
    if schedule == "guided":
        return 0
    if schedule == "dynamic":
        return 1
    if schedule == "static":
        return 2
    raise ValueError(f"schedule must be 'guided', 'dynamic', or 'static', got {schedule!r}")


cdef int _parse_otm_eps_mode(str otm_eps_mode) except -1:
    if otm_eps_mode == "zero":
        return OTM_EPS_ZERO
    if otm_eps_mode == "fixed":
        return OTM_EPS_FIXED
    if otm_eps_mode == "inv_n2":
        return OTM_EPS_INV_N2
    if otm_eps_mode == "inv_n3":
        return OTM_EPS_INV_N3
    raise ValueError(
        f"otm_eps_mode must be 'zero', 'fixed', 'inv_n2', or 'inv_n3', got {otm_eps_mode!r}"
    )


cdef void _validate_otm_eps(double otm_eps) except *:
    if not isfinite(otm_eps) or otm_eps < 0.0:
        raise ValueError(f"otm_eps must be finite and >= 0.0, got {otm_eps!r}")


cdef signed char _validate_scalar_callput(object callput) except -99:
    if isinstance(callput, (bool, np.bool_)):
        raise ValueError(f"callput must be an integer in {{-1, +1}}, got bool {callput!r}")
    if not isinstance(callput, (int, np.integer)):
        raise ValueError(f"callput must be an integer in {{-1, +1}}, got {callput!r}")
    cdef long cp_val = int(callput)
    if cp_val != 1 and cp_val != -1:
        raise ValueError(f"callput must be +1 or -1, got {cp_val}")
    return <signed char>cp_val


# =============================================================================
# Public Python API
# =============================================================================

def price_batch_lr_otm(
    callput,
    S,
    K,
    r,
    T,
    sigma,
    q,
    int nsteps=51,
    str exercise="american",
    bint use_bbs=False,
    bint use_boundary=True,
    bint use_otm=True,
    str otm_eps_mode="inv_n2",
    double otm_eps=1e-4,
    bint parallel=True,
    int num_threads=0,
    str schedule="guided",
):
    """Price a batch of options using parallel Leisen-Reimer + Chen-Joshi OTM truncation.

    Defaults to plain Leisen-Reimer (use_bbs=False) with dynamic OTM tolerance
    eps(N) = otm_eps / N^2 (otm_eps_mode='inv_n2', otm_eps=1e-4).
    """
    cdef bint is_american
    cdef int sched_id, eps_mode

    if nsteps < 1 or (nsteps & 1) == 0:
        raise ValueError(f"Leisen-Reimer requires an odd nsteps >= 1, got {nsteps}")
    if exercise == "american":
        is_american = True
    elif exercise == "european":
        is_american = False
    else:
        raise ValueError(f"exercise must be 'american' or 'european', got {exercise!r}")
    if num_threads < 0:
        raise ValueError(f"num_threads must be >= 0, got {num_threads}")
    sched_id = _parse_schedule(schedule)
    eps_mode = _parse_otm_eps_mode(otm_eps_mode)
    _validate_otm_eps(otm_eps)

    n_obj, cp_arr, S_arr, K_arr, r_arr, T_arr, sig_arr, q_arr = _coerce_and_broadcast_inputs(
        callput, S, K, r, T, sigma, q
    )
    cdef Py_ssize_t n = <Py_ssize_t>n_obj
    cdef cnp.ndarray[cnp.float64_t, ndim=1] out_arr = np.empty(n, dtype=np.float64)
    if n == 0:
        return out_arr

    cdef const cnp.int8_t* cp_ptr = <const cnp.int8_t*>cnp.PyArray_DATA(cp_arr)
    cdef const double* S_ptr = <const double*>cnp.PyArray_DATA(S_arr)
    cdef const double* K_ptr = <const double*>cnp.PyArray_DATA(K_arr)
    cdef const double* r_ptr = <const double*>cnp.PyArray_DATA(r_arr)
    cdef const double* T_ptr = <const double*>cnp.PyArray_DATA(T_arr)
    cdef const double* sig_ptr = <const double*>cnp.PyArray_DATA(sig_arr)
    cdef const double* q_ptr = <const double*>cnp.PyArray_DATA(q_arr)
    cdef double* out_ptr = <double*>cnp.PyArray_DATA(out_arr)

    cdef Py_ssize_t nsteps_sz = <Py_ssize_t>nsteps
    cdef Py_ssize_t stride_d, i
    cdef size_t bytes_d_slot
    cdef int n_slots, eff_slots, tid
    cdef long long total_work
    cdef bint use_omp
    cdef double* ws_d = NULL

    if not parallel:
        n_slots = 1
    elif num_threads > 0:
        n_slots = num_threads
    else:
        n_slots = omp_get_max_threads()
        if n_slots < 1:
            n_slots = 1

    total_work = (<long long>n) * (<long long>nsteps_sz) * (<long long>nsteps_sz)
    use_omp = (
        parallel
        and (n_slots > 1)
        and (n >= 2)
        and (total_work >= _PARALLEL_WORK_THRESHOLD)
    )
    eff_slots = n_slots if use_omp else 1

    # 128-byte cache-line-aligned thread-local workspace: V, d_pow, ratio_pow
    bytes_d_slot = (((<size_t>(3 * (nsteps_sz + 1))) * sizeof(double) + 127) & (~(<size_t>127)))
    stride_d = <Py_ssize_t>(bytes_d_slot // sizeof(double))

    ws_d = <double*>malloc((<size_t>eff_slots) * bytes_d_slot)
    if ws_d == NULL:
        raise MemoryError("Failed to allocate thread workspace for v11")

    try:
        with nogil:
            if use_omp:
                if sched_id == 0:
                    for i in prange(n, schedule="guided", num_threads=n_slots):
                        tid = threadid()
                        out_ptr[i] = _lr_otm_price_single_nogil(
                            cp_ptr[i], S_ptr[i], K_ptr[i], r_ptr[i], T_ptr[i],
                            sig_ptr[i], q_ptr[i], nsteps_sz, is_american, use_bbs,
                            use_boundary, use_otm, eps_mode, otm_eps,
                            ws_d + (<Py_ssize_t>tid) * stride_d,
                            ws_d + (<Py_ssize_t>tid) * stride_d + (nsteps_sz + 1),
                            ws_d + (<Py_ssize_t>tid) * stride_d + 2 * (nsteps_sz + 1),
                        )
                elif sched_id == 1:
                    for i in prange(n, schedule="dynamic", chunksize=16, num_threads=n_slots):
                        tid = threadid()
                        out_ptr[i] = _lr_otm_price_single_nogil(
                            cp_ptr[i], S_ptr[i], K_ptr[i], r_ptr[i], T_ptr[i],
                            sig_ptr[i], q_ptr[i], nsteps_sz, is_american, use_bbs,
                            use_boundary, use_otm, eps_mode, otm_eps,
                            ws_d + (<Py_ssize_t>tid) * stride_d,
                            ws_d + (<Py_ssize_t>tid) * stride_d + (nsteps_sz + 1),
                            ws_d + (<Py_ssize_t>tid) * stride_d + 2 * (nsteps_sz + 1),
                        )
                else:
                    for i in prange(n, schedule="static", num_threads=n_slots):
                        tid = threadid()
                        out_ptr[i] = _lr_otm_price_single_nogil(
                            cp_ptr[i], S_ptr[i], K_ptr[i], r_ptr[i], T_ptr[i],
                            sig_ptr[i], q_ptr[i], nsteps_sz, is_american, use_bbs,
                            use_boundary, use_otm, eps_mode, otm_eps,
                            ws_d + (<Py_ssize_t>tid) * stride_d,
                            ws_d + (<Py_ssize_t>tid) * stride_d + (nsteps_sz + 1),
                            ws_d + (<Py_ssize_t>tid) * stride_d + 2 * (nsteps_sz + 1),
                        )
            else:
                for i in range(n):
                    out_ptr[i] = _lr_otm_price_single_nogil(
                        cp_ptr[i], S_ptr[i], K_ptr[i], r_ptr[i], T_ptr[i],
                        sig_ptr[i], q_ptr[i], nsteps_sz, is_american, use_bbs,
                        use_boundary, use_otm, eps_mode, otm_eps,
                        ws_d,
                        ws_d + (nsteps_sz + 1),
                        ws_d + 2 * (nsteps_sz + 1),
                    )
    finally:
        free(ws_d)

    return out_arr


def price_batch_lr_otm_richardson(
    callput,
    S,
    K,
    r,
    T,
    sigma,
    q,
    int nsteps=51,
    str exercise="american",
    bint use_boundary=True,
    bint use_otm=True,
    str otm_eps_mode="inv_n2",
    double otm_eps=1e-4,
    bint parallel=True,
    int num_threads=0,
    str schedule="guided",
):
    """Price a batch using parallel plain LR + generalized Richardson + OTM truncation.

    Uses canonical N_half = ((N - 2) // 2) | 1 with exact weights:
      - American: (N * V_N - N_half * V_half) / (N - N_half), clamped to intrinsic
      - European: (N^2 * V_N - N_half^2 * V_half) / (N^2 - N_half^2), clamped to 0
    """
    cdef bint is_american
    cdef int sched_id, eps_mode

    if nsteps < 3 or (nsteps & 1) == 0:
        raise ValueError(
            f"Leisen-Reimer Richardson requires an odd nsteps >= 3, got {nsteps}"
        )
    if exercise == "american":
        is_american = True
    elif exercise == "european":
        is_american = False
    else:
        raise ValueError(f"exercise must be 'american' or 'european', got {exercise!r}")
    if num_threads < 0:
        raise ValueError(f"num_threads must be >= 0, got {num_threads}")
    sched_id = _parse_schedule(schedule)
    eps_mode = _parse_otm_eps_mode(otm_eps_mode)
    _validate_otm_eps(otm_eps)

    n_obj, cp_arr, S_arr, K_arr, r_arr, T_arr, sig_arr, q_arr = _coerce_and_broadcast_inputs(
        callput, S, K, r, T, sigma, q
    )
    cdef Py_ssize_t n = <Py_ssize_t>n_obj
    cdef cnp.ndarray[cnp.float64_t, ndim=1] out_arr = np.empty(n, dtype=np.float64)
    if n == 0:
        return out_arr

    cdef const cnp.int8_t* cp_ptr = <const cnp.int8_t*>cnp.PyArray_DATA(cp_arr)
    cdef const double* S_ptr = <const double*>cnp.PyArray_DATA(S_arr)
    cdef const double* K_ptr = <const double*>cnp.PyArray_DATA(K_arr)
    cdef const double* r_ptr = <const double*>cnp.PyArray_DATA(r_arr)
    cdef const double* T_ptr = <const double*>cnp.PyArray_DATA(T_arr)
    cdef const double* sig_ptr = <const double*>cnp.PyArray_DATA(sig_arr)
    cdef const double* q_ptr = <const double*>cnp.PyArray_DATA(q_arr)
    cdef double* out_ptr = <double*>cnp.PyArray_DATA(out_arr)

    cdef Py_ssize_t nsteps_sz = <Py_ssize_t>nsteps
    cdef Py_ssize_t n_half_sz = <Py_ssize_t>(((nsteps - 2) // 2) | 1)
    cdef Py_ssize_t stride_d, i
    cdef size_t bytes_d_slot
    cdef int n_slots, eff_slots, tid
    cdef long long total_work
    cdef bint use_omp
    cdef double* ws_d = NULL

    if not parallel:
        n_slots = 1
    elif num_threads > 0:
        n_slots = num_threads
    else:
        n_slots = omp_get_max_threads()
        if n_slots < 1:
            n_slots = 1

    total_work = (<long long>n) * (
        (<long long>nsteps_sz) * (<long long>nsteps_sz)
        + (<long long>n_half_sz) * (<long long>n_half_sz)
    )
    use_omp = (
        parallel
        and (n_slots > 1)
        and (n >= 2)
        and (total_work >= _PARALLEL_WORK_THRESHOLD)
    )
    eff_slots = n_slots if use_omp else 1

    bytes_d_slot = (((<size_t>(3 * (nsteps_sz + 1))) * sizeof(double) + 127) & (~(<size_t>127)))
    stride_d = <Py_ssize_t>(bytes_d_slot // sizeof(double))

    ws_d = <double*>malloc((<size_t>eff_slots) * bytes_d_slot)
    if ws_d == NULL:
        raise MemoryError("Failed to allocate thread workspace for v11 Richardson")

    try:
        with nogil:
            if use_omp:
                if sched_id == 0:
                    for i in prange(n, schedule="guided", num_threads=n_slots):
                        tid = threadid()
                        out_ptr[i] = _lr_otm_richardson_single_nogil(
                            cp_ptr[i], S_ptr[i], K_ptr[i], r_ptr[i], T_ptr[i],
                            sig_ptr[i], q_ptr[i], nsteps_sz, n_half_sz, is_american,
                            use_boundary, use_otm, eps_mode, otm_eps,
                            ws_d + (<Py_ssize_t>tid) * stride_d,
                            ws_d + (<Py_ssize_t>tid) * stride_d + (nsteps_sz + 1),
                            ws_d + (<Py_ssize_t>tid) * stride_d + 2 * (nsteps_sz + 1),
                        )
                elif sched_id == 1:
                    for i in prange(n, schedule="dynamic", chunksize=16, num_threads=n_slots):
                        tid = threadid()
                        out_ptr[i] = _lr_otm_richardson_single_nogil(
                            cp_ptr[i], S_ptr[i], K_ptr[i], r_ptr[i], T_ptr[i],
                            sig_ptr[i], q_ptr[i], nsteps_sz, n_half_sz, is_american,
                            use_boundary, use_otm, eps_mode, otm_eps,
                            ws_d + (<Py_ssize_t>tid) * stride_d,
                            ws_d + (<Py_ssize_t>tid) * stride_d + (nsteps_sz + 1),
                            ws_d + (<Py_ssize_t>tid) * stride_d + 2 * (nsteps_sz + 1),
                        )
                else:
                    for i in prange(n, schedule="static", num_threads=n_slots):
                        tid = threadid()
                        out_ptr[i] = _lr_otm_richardson_single_nogil(
                            cp_ptr[i], S_ptr[i], K_ptr[i], r_ptr[i], T_ptr[i],
                            sig_ptr[i], q_ptr[i], nsteps_sz, n_half_sz, is_american,
                            use_boundary, use_otm, eps_mode, otm_eps,
                            ws_d + (<Py_ssize_t>tid) * stride_d,
                            ws_d + (<Py_ssize_t>tid) * stride_d + (nsteps_sz + 1),
                            ws_d + (<Py_ssize_t>tid) * stride_d + 2 * (nsteps_sz + 1),
                        )
            else:
                for i in range(n):
                    out_ptr[i] = _lr_otm_richardson_single_nogil(
                        cp_ptr[i], S_ptr[i], K_ptr[i], r_ptr[i], T_ptr[i],
                        sig_ptr[i], q_ptr[i], nsteps_sz, n_half_sz, is_american,
                        use_boundary, use_otm, eps_mode, otm_eps,
                        ws_d,
                        ws_d + (nsteps_sz + 1),
                        ws_d + 2 * (nsteps_sz + 1),
                    )
    finally:
        free(ws_d)

    return out_arr


def price_single_lr_otm(
    object callput,
    double S,
    double K,
    double r,
    double T,
    double sigma,
    double q=0.0,
    int nsteps=51,
    str exercise="american",
    bint use_bbs=False,
    bint use_boundary=True,
    bint use_otm=True,
    str otm_eps_mode="inv_n2",
    double otm_eps=1e-4,
):
    """Scalar wrapper invoking the exact same nogil kernel as price_batch_lr_otm."""
    cdef signed char cp_c = _validate_scalar_callput(callput)
    cdef bint is_american
    cdef int eps_mode

    if nsteps < 1 or (nsteps & 1) == 0:
        raise ValueError(f"Leisen-Reimer requires an odd nsteps >= 1, got {nsteps}")
    if exercise == "american":
        is_american = True
    elif exercise == "european":
        is_american = False
    else:
        raise ValueError(f"exercise must be 'american' or 'european', got {exercise!r}")
    eps_mode = _parse_otm_eps_mode(otm_eps_mode)
    _validate_otm_eps(otm_eps)

    cdef Py_ssize_t nsteps_sz = <Py_ssize_t>nsteps
    cdef double* ws_d = <double*>malloc((<size_t>(3 * (nsteps_sz + 1))) * sizeof(double))
    cdef double res
    if ws_d == NULL:
        raise MemoryError("Failed to allocate workspace for price_single_lr_otm")

    try:
        with nogil:
            res = _lr_otm_price_single_nogil(
                cp_c, S, K, r, T, sigma, q, nsteps_sz,
                is_american, use_bbs, use_boundary, use_otm, eps_mode, otm_eps,
                ws_d,
                ws_d + (nsteps_sz + 1),
                ws_d + 2 * (nsteps_sz + 1),
            )
    finally:
        free(ws_d)

    return float(res)


def price_single_lr_otm_richardson(
    object callput,
    double S,
    double K,
    double r,
    double T,
    double sigma,
    double q=0.0,
    int nsteps=51,
    str exercise="american",
    bint use_boundary=True,
    bint use_otm=True,
    str otm_eps_mode="inv_n2",
    double otm_eps=1e-4,
):
    """Scalar wrapper invoking the exact same nogil kernel as price_batch_lr_otm_richardson."""
    cdef signed char cp_c = _validate_scalar_callput(callput)
    cdef bint is_american
    cdef int eps_mode

    if nsteps < 3 or (nsteps & 1) == 0:
        raise ValueError(
            f"Leisen-Reimer Richardson requires an odd nsteps >= 3, got {nsteps}"
        )
    if exercise == "american":
        is_american = True
    elif exercise == "european":
        is_american = False
    else:
        raise ValueError(f"exercise must be 'american' or 'european', got {exercise!r}")
    eps_mode = _parse_otm_eps_mode(otm_eps_mode)
    _validate_otm_eps(otm_eps)

    cdef Py_ssize_t nsteps_sz = <Py_ssize_t>nsteps
    cdef Py_ssize_t n_half_sz = <Py_ssize_t>(((nsteps - 2) // 2) | 1)
    cdef double* ws_d = <double*>malloc((<size_t>(3 * (nsteps_sz + 1))) * sizeof(double))
    cdef double res
    if ws_d == NULL:
        raise MemoryError("Failed to allocate workspace for price_single_lr_otm_richardson")

    try:
        with nogil:
            res = _lr_otm_richardson_single_nogil(
                cp_c, S, K, r, T, sigma, q, nsteps_sz, n_half_sz,
                is_american, use_boundary, use_otm, eps_mode, otm_eps,
                ws_d,
                ws_d + (nsteps_sz + 1),
                ws_d + 2 * (nsteps_sz + 1),
            )
    finally:
        free(ws_d)

    return float(res)


def batch_otm_truncation_stats(
    callput,
    S,
    K,
    r,
    T,
    sigma,
    q,
    int nsteps=51,
    str exercise="american",
    bint richardson=True,
    bint use_bbs=False,
    bint use_boundary=True,
    bint use_otm=True,
    str otm_eps_mode="inv_n2",
    double otm_eps=1e-4,
):
    """Return exact aggregate node-reduction and path-routing telemetry over a batch."""
    cdef bint is_american
    cdef int eps_mode

    if richardson and use_bbs:
        raise ValueError("Richardson mode uses plain LR only (use_bbs must be False)")
    if richardson:
        if nsteps < 3 or (nsteps & 1) == 0:
            raise ValueError(
                f"Leisen-Reimer Richardson requires an odd nsteps >= 3, got {nsteps}"
            )
    else:
        if nsteps < 1 or (nsteps & 1) == 0:
            raise ValueError(f"Leisen-Reimer requires an odd nsteps >= 1, got {nsteps}")

    if exercise == "american":
        is_american = True
    elif exercise == "european":
        is_american = False
    else:
        raise ValueError(f"exercise must be 'american' or 'european', got {exercise!r}")

    eps_mode = _parse_otm_eps_mode(otm_eps_mode)
    _validate_otm_eps(otm_eps)

    n_obj, cp_arr, S_arr, K_arr, r_arr, T_arr, sig_arr, q_arr = _coerce_and_broadcast_inputs(
        callput, S, K, r, T, sigma, q
    )
    cdef Py_ssize_t n = <Py_ssize_t>n_obj
    cdef Py_ssize_t nsteps_sz = <Py_ssize_t>nsteps
    cdef Py_ssize_t n_half_sz = <Py_ssize_t>(((nsteps - 2) // 2) | 1) if richardson else 0

    cdef double eps_n, eps_nh, n_d, nh_d, b_n, b_h, w1, w2, theo_bound
    n_d = <double>nsteps_sz
    if use_otm:
        eps_n = _compute_otm_eps_raw_nogil(otm_eps, eps_mode, nsteps_sz)
    else:
        eps_n = 0.0

    if richardson:
        nh_d = <double>n_half_sz
        if use_otm:
            eps_nh = _compute_otm_eps_raw_nogil(otm_eps, eps_mode, n_half_sz)
        else:
            eps_nh = 0.0
        b_n = n_d * eps_n
        b_h = nh_d * eps_nh
        if is_american:
            w1 = n_d / (n_d - nh_d)
            w2 = nh_d / (n_d - nh_d)
        else:
            w1 = (n_d * n_d) / (n_d * n_d - nh_d * nh_d)
            w2 = (nh_d * nh_d) / (n_d * n_d - nh_d * nh_d)
        theo_bound = (w1 * b_n) if (w1 * b_n) >= (w2 * b_h) else (w2 * b_h)
        eps_n_half_out = float(eps_nh)
    else:
        theo_bound = n_d * eps_n
        eps_n_half_out = None

    if n == 0:
        return {
            "n_total": 0,
            "n_valid": 0,
            "n_degenerate_or_invalid": 0,
            "n_grid_evals": 0,
            "n_lr_fallbacks": 0,
            "n_otm_active": 0,
            "n_otm_bypassed_non_prune": 0,
            "n_log_space_fallbacks": 0,
            "n_early_zero_exits": 0,
            "total_full_nodes": 0,
            "total_v09_equiv_nodes": 0,
            "total_v11_nodes": 0,
            "otm_nodes_skipped": 0,
            "node_ratio_vs_full": 1.0,
            "node_ratio_vs_v09": 1.0,
            "otm_skip_fraction_vs_v09": 0.0,
            "calls_node_ratio_vs_v09": None,
            "puts_node_ratio_vs_v09": None,
            "otm_eps_mode": otm_eps_mode,
            "otm_eps": float(otm_eps),
            "eps_N": float(eps_n),
            "eps_N_half": eps_n_half_out,
            "theoretical_max_trunc_err_bound": float(theo_bound),
        }

    cdef const cnp.int8_t* cp_ptr = <const cnp.int8_t*>cnp.PyArray_DATA(cp_arr)
    cdef const double* S_ptr = <const double*>cnp.PyArray_DATA(S_arr)
    cdef const double* K_ptr = <const double*>cnp.PyArray_DATA(K_arr)
    cdef const double* r_ptr = <const double*>cnp.PyArray_DATA(r_arr)
    cdef const double* T_ptr = <const double*>cnp.PyArray_DATA(T_arr)
    cdef const double* sig_ptr = <const double*>cnp.PyArray_DATA(sig_arr)
    cdef const double* q_ptr = <const double*>cnp.PyArray_DATA(q_arr)

    cdef double* ws_d = <double*>malloc((<size_t>(3 * (nsteps_sz + 1))) * sizeof(double))
    if ws_d == NULL:
        raise MemoryError("Failed to allocate workspace for batch_otm_truncation_stats")

    cdef Py_ssize_t i
    cdef Py_ssize_t n_valid = 0, n_grid_evals = 0
    cdef Py_ssize_t n_lr_fb = 0, n_otm_act = 0, n_otm_byp = 0
    cdef Py_ssize_t n_log_fb = 0, n_early_z = 0
    cdef long long total_full = 0, total_v09 = 0, total_v11 = 0
    cdef long long calls_v09 = 0, calls_v11 = 0
    cdef long long puts_v09 = 0, puts_v11 = 0
    cdef OtmEvalStats st_n, st_h
    cdef signed char cp_i
    cdef double s_i, k_i, r_i, t_i, sig_i, q_i

    try:
        with nogil:
            for i in range(n):
                cp_i = cp_ptr[i]
                s_i = S_ptr[i]
                k_i = K_ptr[i]
                r_i = r_ptr[i]
                t_i = T_ptr[i]
                sig_i = sig_ptr[i]
                q_i = q_ptr[i]
                if not _is_valid_row(s_i, k_i, r_i, t_i, sig_i, q_i) or t_i == 0.0 or sig_i == 0.0:
                    continue
                n_valid += 1

                _lr_otm_price_single_stats_nogil(
                    cp_i, s_i, k_i, r_i, t_i, sig_i, q_i, nsteps_sz,
                    is_american, use_bbs, use_boundary, use_otm, eps_mode, otm_eps,
                    ws_d, ws_d + (nsteps_sz + 1), ws_d + 2 * (nsteps_sz + 1), &st_n
                )
                n_grid_evals += 1
                n_lr_fb += st_n.lr_fallback
                n_otm_act += st_n.otm_active
                n_otm_byp += st_n.otm_bypassed_non_prune
                n_log_fb += st_n.log_space_fallback
                n_early_z += st_n.early_zero_exit
                total_full += st_n.full_nodes
                total_v09 += st_n.v09_nodes
                total_v11 += st_n.v11_nodes
                if cp_i > 0:
                    calls_v09 += st_n.v09_nodes
                    calls_v11 += st_n.v11_nodes
                else:
                    puts_v09 += st_n.v09_nodes
                    puts_v11 += st_n.v11_nodes

                if richardson:
                    _lr_otm_price_single_stats_nogil(
                        cp_i, s_i, k_i, r_i, t_i, sig_i, q_i, n_half_sz,
                        is_american, False, use_boundary, use_otm, eps_mode, otm_eps,
                        ws_d, ws_d + (nsteps_sz + 1), ws_d + 2 * (nsteps_sz + 1), &st_h
                    )
                    n_grid_evals += 1
                    n_lr_fb += st_h.lr_fallback
                    n_otm_act += st_h.otm_active
                    n_otm_byp += st_h.otm_bypassed_non_prune
                    n_log_fb += st_h.log_space_fallback
                    n_early_z += st_h.early_zero_exit
                    total_full += st_h.full_nodes
                    total_v09 += st_h.v09_nodes
                    total_v11 += st_h.v11_nodes
                    if cp_i > 0:
                        calls_v09 += st_h.v09_nodes
                        calls_v11 += st_h.v11_nodes
                    else:
                        puts_v09 += st_h.v09_nodes
                        puts_v11 += st_h.v11_nodes
    finally:
        free(ws_d)

    cdef long long skipped = total_v09 - total_v11
    cdef double ratio_full = (<double>total_v11 / <double>total_full) if total_full > 0 else 1.0
    cdef double ratio_v09 = (<double>total_v11 / <double>total_v09) if total_v09 > 0 else 1.0
    cdef double skip_frac = (<double>skipped / <double>total_v09) if total_v09 > 0 else 0.0
    calls_ratio = (float(calls_v11) / float(calls_v09)) if calls_v09 > 0 else None
    puts_ratio = (float(puts_v11) / float(puts_v09)) if puts_v09 > 0 else None

    return {
        "n_total": int(n),
        "n_valid": int(n_valid),
        "n_degenerate_or_invalid": int(n - n_valid),
        "n_grid_evals": int(n_grid_evals),
        "n_lr_fallbacks": int(n_lr_fb),
        "n_otm_active": int(n_otm_act),
        "n_otm_bypassed_non_prune": int(n_otm_byp),
        "n_log_space_fallbacks": int(n_log_fb),
        "n_early_zero_exits": int(n_early_z),
        "total_full_nodes": int(total_full),
        "total_v09_equiv_nodes": int(total_v09),
        "total_v11_nodes": int(total_v11),
        "otm_nodes_skipped": int(skipped),
        "node_ratio_vs_full": float(ratio_full),
        "node_ratio_vs_v09": float(ratio_v09),
        "otm_skip_fraction_vs_v09": float(skip_frac),
        "calls_node_ratio_vs_v09": calls_ratio,
        "puts_node_ratio_vs_v09": puts_ratio,
        "otm_eps_mode": otm_eps_mode,
        "otm_eps": float(otm_eps),
        "eps_N": float(eps_n),
        "eps_N_half": eps_n_half_out,
        "theoretical_max_trunc_err_bound": float(theo_bound),
    }


def count_lr_fallbacks(
    callput,
    S,
    K,
    r,
    T,
    sigma,
    q,
    int nsteps=51,
):
    """Return LR fallback and non-straddling (u <= 1 or d >= 1) telemetry counts."""
    if nsteps < 1 or (nsteps & 1) == 0:
        raise ValueError(f"Leisen-Reimer requires an odd nsteps >= 1, got {nsteps}")

    n_obj, cp_arr, S_arr, K_arr, r_arr, T_arr, sig_arr, q_arr = _coerce_and_broadcast_inputs(
        callput, S, K, r, T, sigma, q
    )
    cdef Py_ssize_t n = <Py_ssize_t>n_obj
    if n == 0:
        return {
            "n_total": 0,
            "n_valid": 0,
            "n_lr_ok": 0,
            "n_lr_fallbacks": 0,
            "n_non_straddling": 0,
            "n_degenerate_or_invalid": 0,
        }

    cdef const double* S_ptr = <const double*>cnp.PyArray_DATA(S_arr)
    cdef const double* K_ptr = <const double*>cnp.PyArray_DATA(K_arr)
    cdef const double* r_ptr = <const double*>cnp.PyArray_DATA(r_arr)
    cdef const double* T_ptr = <const double*>cnp.PyArray_DATA(T_arr)
    cdef const double* sig_ptr = <const double*>cnp.PyArray_DATA(sig_arr)
    cdef const double* q_ptr = <const double*>cnp.PyArray_DATA(q_arr)

    cdef Py_ssize_t i
    cdef Py_ssize_t n_valid = 0, n_lr_ok = 0, n_fallbacks = 0, n_non_straddle = 0
    cdef double s_i, k_i, r_i, t_i, sig_i, q_i
    cdef double u = 0.0, d = 0.0, p = 0.0, qp = 0.0
    cdef int p_status

    with nogil:
        for i in range(n):
            s_i = S_ptr[i]
            k_i = K_ptr[i]
            r_i = r_ptr[i]
            t_i = T_ptr[i]
            sig_i = sig_ptr[i]
            q_i = q_ptr[i]
            if not _is_valid_row(s_i, k_i, r_i, t_i, sig_i, q_i) or t_i == 0.0 or sig_i == 0.0:
                continue
            n_valid += 1
            p_status = lr_params_c(s_i, k_i, r_i, q_i, sig_i, t_i, nsteps, &u, &d, &p, &qp)
            if p_status == 0:
                n_lr_ok += 1
                if not (d < 1.0 and u > 1.0):
                    n_non_straddle += 1
            else:
                n_fallbacks += 1

    return {
        "n_total": int(n),
        "n_valid": int(n_valid),
        "n_lr_ok": int(n_lr_ok),
        "n_lr_fallbacks": int(n_fallbacks),
        "n_non_straddling": int(n_non_straddle),
        "n_degenerate_or_invalid": int(n - n_valid),
    }
