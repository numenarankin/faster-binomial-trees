# cython: language_level=3
# cython: boundscheck=False
# cython: wraparound=False
# cython: cdivision=True
# cython: nonecheck=False
# cython: initializedcheck=False
"""Step 8: Multi-Core Parallel Leisen-Reimer Batch Pricer (Cython + OpenMP).

Implements `v09_batch_parallel_lr` combining:
  - Stabilized 2-branch rationalized + log-space Peizer-Pratt Method 2
    parameterization (cimported from v06_leisen_reimer_bbs.pxd: 0 CRR/Tian
    fallbacks across all 8,169 SPY contracts)
  - Plain Leisen-Reimer as default (use_bbs=False; Audit Fix B.1) with
    optional LR + BBS ablation (use_bbs=True)
  - Two-point generalized Richardson extrapolation (`price_batch_parallel_lr_richardson`)
    using canonical N_half = ((N - 2) // 2) | 1 (Audit Fix B.3)
  - Step 5 active-band (|d1|/|d2| > 12) Terminal Black-Scholes (BBS) at N - 1
  - Step 7 lazy single-node deep-ITM materialization + 3-zone boundary pruning
    + Merton shortcuts (put r <= 0, q >= 0; call q <= 0, r >= 0) + tiny-rate
    ULP unpruned fallback + Permanent Cone Exit strictly gated on (not use_bbs)
  - Chunked 64-node re-anchored d_pow / ratio_pow spot tables with Py_ssize_t loops
  - 128-byte cache-line-padded thread-local workspaces under OpenMP prange
  - Compile-time OpenMP schedule dispatch ("guided", "dynamic", "static")
  - Work-based serial-vs-parallel dispatch gate (PARALLEL_WORK_THRESHOLD = 65,536)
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


cdef inline double _lr_price_single_nogil(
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
    double* V,
    double* d_pow,
    double* ratio_pow,
) noexcept nogil:
    """Single-contract stabilized Leisen-Reimer kernel (single source of truth for scalar and batch)."""
    cdef int p_status
    cdef bint is_call = callput > 0
    cdef bint eff_american, do_prune
    cdef double xi = 1.0 if is_call else -1.0
    cdef double dt, u = 0.0, d = 0.0, p = 0.0, qp = 0.0
    cdef double disc, w_u, w_d
    cdef double log_S0, log_K, log_u, log_d, log_ratio, max_log_s, min_log_s
    cdef double s_base, cont, intr, v_bs, v_right, v_left
    cdef Py_ssize_t n_top, step, step2, k, j, kstar, new_kstar, stopped_at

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
        # Per-contract fallback to cancellation-free Tian on extreme synthetic inputs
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

    # True spot overflow check (Audit Fix / Section 4.2)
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

    # --- Pruned American 3-Zone Path (Step 7 lazy materialization, exact parity with v07) ---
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
                    # Permanent Cone Exit: strictly gated on (not use_bbs) (Audit Fix A.1)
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
            # BBS American Put: NEVER trigger Permanent Cone Exit (Audit Fix A.1)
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
                    # Permanent Cone Exit: strictly gated on (not use_bbs) (Audit Fix A.1)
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
            # BBS American Call: NEVER trigger Permanent Cone Exit (Audit Fix A.1)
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


cdef inline double _lr_richardson_single_nogil(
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
    double* V,
    double* d_pow,
    double* ratio_pow,
) noexcept nogil:
    """Two-point generalized Richardson extrapolation on plain LR (Audit Fix B.3)."""
    cdef double v_n, v_h, n_d, nh_d, n2, nh2, raw, lb, xi

    if not _is_valid_row(S0, K, r, T, sigma, q):
        return NAN

    if T == 0.0 or sigma == 0.0:
        return _price_degenerate_nogil(callput, S0, K, r, T, q, is_american)

    v_n = _lr_price_single_nogil(
        callput, S0, K, r, T, sigma, q, nsteps, is_american, False, use_boundary,
        V, d_pow, ratio_pow
    )
    if not isfinite(v_n):
        return NAN

    v_h = _lr_price_single_nogil(
        callput, S0, K, r, T, sigma, q, n_half, is_american, False, use_boundary,
        V, d_pow, ratio_pow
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


# =============================================================================
# Public Python API
# =============================================================================

def price_batch_parallel_lr(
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
    bint parallel=True,
    int num_threads=0,
    str schedule="guided",
):
    """Price a batch of options using parallel strike-specific Leisen-Reimer + boundary pruning.

    Defaults to plain Leisen-Reimer (use_bbs=False; Audit Fix B.1). Set use_bbs=True
    for optional Terminal Black-Scholes ablation.
    """
    cdef bint is_american
    cdef int sched_id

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
        raise MemoryError("Failed to allocate thread workspace for v09")

    try:
        with nogil:
            if use_omp:
                if sched_id == 0:
                    for i in prange(n, schedule="guided", num_threads=n_slots):
                        tid = threadid()
                        out_ptr[i] = _lr_price_single_nogil(
                            cp_ptr[i], S_ptr[i], K_ptr[i], r_ptr[i], T_ptr[i],
                            sig_ptr[i], q_ptr[i], nsteps_sz, is_american, use_bbs,
                            use_boundary,
                            ws_d + (<Py_ssize_t>tid) * stride_d,
                            ws_d + (<Py_ssize_t>tid) * stride_d + (nsteps_sz + 1),
                            ws_d + (<Py_ssize_t>tid) * stride_d + 2 * (nsteps_sz + 1),
                        )
                elif sched_id == 1:
                    for i in prange(n, schedule="dynamic", chunksize=16, num_threads=n_slots):
                        tid = threadid()
                        out_ptr[i] = _lr_price_single_nogil(
                            cp_ptr[i], S_ptr[i], K_ptr[i], r_ptr[i], T_ptr[i],
                            sig_ptr[i], q_ptr[i], nsteps_sz, is_american, use_bbs,
                            use_boundary,
                            ws_d + (<Py_ssize_t>tid) * stride_d,
                            ws_d + (<Py_ssize_t>tid) * stride_d + (nsteps_sz + 1),
                            ws_d + (<Py_ssize_t>tid) * stride_d + 2 * (nsteps_sz + 1),
                        )
                else:
                    for i in prange(n, schedule="static", num_threads=n_slots):
                        tid = threadid()
                        out_ptr[i] = _lr_price_single_nogil(
                            cp_ptr[i], S_ptr[i], K_ptr[i], r_ptr[i], T_ptr[i],
                            sig_ptr[i], q_ptr[i], nsteps_sz, is_american, use_bbs,
                            use_boundary,
                            ws_d + (<Py_ssize_t>tid) * stride_d,
                            ws_d + (<Py_ssize_t>tid) * stride_d + (nsteps_sz + 1),
                            ws_d + (<Py_ssize_t>tid) * stride_d + 2 * (nsteps_sz + 1),
                        )
            else:
                for i in range(n):
                    out_ptr[i] = _lr_price_single_nogil(
                        cp_ptr[i], S_ptr[i], K_ptr[i], r_ptr[i], T_ptr[i],
                        sig_ptr[i], q_ptr[i], nsteps_sz, is_american, use_bbs,
                        use_boundary,
                        ws_d,
                        ws_d + (nsteps_sz + 1),
                        ws_d + 2 * (nsteps_sz + 1),
                    )
    finally:
        free(ws_d)

    return out_arr


def price_batch_parallel_lr_richardson(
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
    bint parallel=True,
    int num_threads=0,
    str schedule="guided",
):
    """Price a batch using parallel plain Leisen-Reimer + generalized Richardson extrapolation.

    Uses canonical N_half = ((N - 2) // 2) | 1 (Audit Fix B.3) with exact weights:
      - American: (N * V_N - N_half * V_half) / (N - N_half), clamped to intrinsic
      - European: (N^2 * V_N - N_half^2 * V_half) / (N^2 - N_half^2), clamped to 0
    """
    cdef bint is_american
    cdef int sched_id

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
        raise MemoryError("Failed to allocate thread workspace for v09 Richardson")

    try:
        with nogil:
            if use_omp:
                if sched_id == 0:
                    for i in prange(n, schedule="guided", num_threads=n_slots):
                        tid = threadid()
                        out_ptr[i] = _lr_richardson_single_nogil(
                            cp_ptr[i], S_ptr[i], K_ptr[i], r_ptr[i], T_ptr[i],
                            sig_ptr[i], q_ptr[i], nsteps_sz, n_half_sz, is_american,
                            use_boundary,
                            ws_d + (<Py_ssize_t>tid) * stride_d,
                            ws_d + (<Py_ssize_t>tid) * stride_d + (nsteps_sz + 1),
                            ws_d + (<Py_ssize_t>tid) * stride_d + 2 * (nsteps_sz + 1),
                        )
                elif sched_id == 1:
                    for i in prange(n, schedule="dynamic", chunksize=16, num_threads=n_slots):
                        tid = threadid()
                        out_ptr[i] = _lr_richardson_single_nogil(
                            cp_ptr[i], S_ptr[i], K_ptr[i], r_ptr[i], T_ptr[i],
                            sig_ptr[i], q_ptr[i], nsteps_sz, n_half_sz, is_american,
                            use_boundary,
                            ws_d + (<Py_ssize_t>tid) * stride_d,
                            ws_d + (<Py_ssize_t>tid) * stride_d + (nsteps_sz + 1),
                            ws_d + (<Py_ssize_t>tid) * stride_d + 2 * (nsteps_sz + 1),
                        )
                else:
                    for i in prange(n, schedule="static", num_threads=n_slots):
                        tid = threadid()
                        out_ptr[i] = _lr_richardson_single_nogil(
                            cp_ptr[i], S_ptr[i], K_ptr[i], r_ptr[i], T_ptr[i],
                            sig_ptr[i], q_ptr[i], nsteps_sz, n_half_sz, is_american,
                            use_boundary,
                            ws_d + (<Py_ssize_t>tid) * stride_d,
                            ws_d + (<Py_ssize_t>tid) * stride_d + (nsteps_sz + 1),
                            ws_d + (<Py_ssize_t>tid) * stride_d + 2 * (nsteps_sz + 1),
                        )
            else:
                for i in range(n):
                    out_ptr[i] = _lr_richardson_single_nogil(
                        cp_ptr[i], S_ptr[i], K_ptr[i], r_ptr[i], T_ptr[i],
                        sig_ptr[i], q_ptr[i], nsteps_sz, n_half_sz, is_american,
                        use_boundary,
                        ws_d,
                        ws_d + (nsteps_sz + 1),
                        ws_d + 2 * (nsteps_sz + 1),
                    )
    finally:
        free(ws_d)

    return out_arr


def price_single_lr(
    int callput,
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
):
    """Scalar wrapper invoking the exact same nogil LR kernel as price_batch_parallel_lr."""
    cdef bint is_american
    if callput != 1 and callput != -1:
        raise ValueError(f"callput must be +1 or -1, got {callput}")
    if nsteps < 1 or (nsteps & 1) == 0:
        raise ValueError(f"Leisen-Reimer requires an odd nsteps >= 1, got {nsteps}")
    if exercise == "american":
        is_american = True
    elif exercise == "european":
        is_american = False
    else:
        raise ValueError(f"exercise must be 'american' or 'european', got {exercise!r}")

    cdef Py_ssize_t nsteps_sz = <Py_ssize_t>nsteps
    cdef double* ws_d = <double*>malloc((<size_t>(3 * (nsteps_sz + 1))) * sizeof(double))
    cdef double res
    if ws_d == NULL:
        raise MemoryError("Failed to allocate workspace for price_single_lr")

    try:
        with nogil:
            res = _lr_price_single_nogil(
                <signed char>callput, S, K, r, T, sigma, q, nsteps_sz,
                is_american, use_bbs, use_boundary,
                ws_d,
                ws_d + (nsteps_sz + 1),
                ws_d + 2 * (nsteps_sz + 1),
            )
    finally:
        free(ws_d)

    return float(res)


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
