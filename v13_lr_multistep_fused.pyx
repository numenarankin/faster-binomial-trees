# cython: language_level=3
# cython: boundscheck=False
# cython: wraparound=False
# cython: cdivision=True
# cython: nonecheck=False
# cython: initializedcheck=False
"""Step 13 (v13): Multi-Step Register Fusion in Continuation Zone.

Derives directly from `v09_batch_parallel_lr.pyx` and isolates one optimization
axis: K-step register fusion (k_fuse in {1, 2, 3, 4}, default 4) across pure
continuation regions of the binomial backward pass:
  - Pure European and Merton no-exercise trees
  - Permanent Cone Exit tails (strictly gated on not use_bbs)
  - Active American Zone 3 continuation sweeps (not use_bbs), paired with a
    runtime-certified O(K^2) stack boundary triangle and automatic 1-step fallback

All other algorithmic, numerical, and compiler settings remain strictly identical
to v09 (-ffp-contract=off, stabilized Peizer-Pratt Method 2 via v06 cimport,
plain Leisen-Reimer default use_bbs=False, canonical N_half = ((N - 2) // 2) | 1,
chunked 64-node re-anchored spot tables, 128-byte cache-line-padded thread-local
workspaces, and NaN-propagating ternary clamps with zero C99 fmax).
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
    """Check Theorems 1 & 2 preconditions and tiny-rate ULP guard."""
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


# =============================================================================
# Step 13 K-Step Register-Fused Continuation Sweeps
# =============================================================================

cdef inline bint _compute_fused_weights_nogil(
    double w_u,
    double w_d,
    int k_fuse,
    double* w0_out,
    double* w1_out,
    double* w2_out,
    double* w3_out,
    double* w4_out,
) noexcept nogil:
    """Compute exact K-step binomial stencil weights with subnormal/overflow guard.

    Uses long double intermediates once per option so each W_r is rounded once
    to nearest double (eliminating multi-ULP intermediate rounding drift in
    3*wd^2*wu, 3*wd*wu^2, and 6*wd^2*wu^2 at large N = 2001).
    """
    cdef long double wu_ld, wd_ld, wd2_ld, wu2_ld
    cdef double w0 = 0.0, w1 = 0.0, w2 = 0.0, w3 = 0.0, w4 = 0.0

    if not (
        k_fuse >= 2
        and w_u >= 1e-70
        and w_d >= 1e-70
        and w_u <= 1e70
        and w_d <= 1e70
    ):
        w0_out[0] = 0.0
        w1_out[0] = 0.0
        w2_out[0] = 0.0
        w3_out[0] = 0.0
        w4_out[0] = 0.0
        return False

    wu_ld = <long double>w_u
    wd_ld = <long double>w_d

    if k_fuse == 4:
        wd2_ld = wd_ld * wd_ld
        wu2_ld = wu_ld * wu_ld
        w0 = <double>(wd2_ld * wd2_ld)
        w1 = <double>((<long double>4.0) * wd2_ld * wd_ld * wu_ld)
        w2 = <double>((<long double>6.0) * wd2_ld * wu2_ld)
        w3 = <double>((<long double>4.0) * wd_ld * wu2_ld * wu_ld)
        w4 = <double>(wu2_ld * wu2_ld)
        if not (
            isfinite(w0)
            and isfinite(w1)
            and isfinite(w2)
            and isfinite(w3)
            and isfinite(w4)
        ):
            return False
    elif k_fuse == 3:
        wd2_ld = wd_ld * wd_ld
        wu2_ld = wu_ld * wu_ld
        w0 = <double>(wd2_ld * wd_ld)
        w1 = <double>((<long double>3.0) * wd2_ld * wu_ld)
        w2 = <double>((<long double>3.0) * wd_ld * wu2_ld)
        w3 = <double>(wu2_ld * wu_ld)
        if not (isfinite(w0) and isfinite(w1) and isfinite(w2) and isfinite(w3)):
            return False
    else:
        w0 = <double>(wd_ld * wd_ld)
        w1 = <double>((<long double>2.0) * wd_ld * wu_ld)
        w2 = <double>(wu_ld * wu_ld)
        if not (isfinite(w0) and isfinite(w1) and isfinite(w2)):
            return False

    w0_out[0] = w0
    w1_out[0] = w1
    w2_out[0] = w2
    w3_out[0] = w3
    w4_out[0] = w4
    return True


cdef inline void _fuse2_sweep_nogil(
    double* V,
    Py_ssize_t j_lo,
    Py_ssize_t j_hi,
    double w0,
    double w1,
    double w2,
) noexcept nogil:
    cdef Py_ssize_t j
    for j in range(j_lo, j_hi):
        V[j] = (w0 * V[j] + w1 * V[j + 1]) + w2 * V[j + 2]


cdef inline void _fuse3_sweep_nogil(
    double* V,
    Py_ssize_t j_lo,
    Py_ssize_t j_hi,
    double w0,
    double w1,
    double w2,
    double w3,
) noexcept nogil:
    cdef Py_ssize_t j
    for j in range(j_lo, j_hi):
        V[j] = (w0 * V[j] + w1 * V[j + 1]) + (w2 * V[j + 2] + w3 * V[j + 3])


cdef inline void _fuse4_sweep_nogil(
    double* V,
    Py_ssize_t j_lo,
    Py_ssize_t j_hi,
    double w0,
    double w1,
    double w2,
    double w3,
    double w4,
) noexcept nogil:
    cdef Py_ssize_t j
    for j in range(j_lo, j_hi):
        V[j] = (
            (w0 * V[j] + w1 * V[j + 1])
            + (w2 * V[j + 2] + w3 * V[j + 3])
        ) + w4 * V[j + 4]


cdef inline void _fuse_dispatch_sweep_nogil(
    double* V,
    Py_ssize_t j_lo,
    Py_ssize_t j_hi,
    int k_fuse,
    double w0,
    double w1,
    double w2,
    double w3,
    double w4,
) noexcept nogil:
    if k_fuse == 4:
        _fuse4_sweep_nogil(V, j_lo, j_hi, w0, w1, w2, w3, w4)
    elif k_fuse == 3:
        _fuse3_sweep_nogil(V, j_lo, j_hi, w0, w1, w2, w3)
    else:
        _fuse2_sweep_nogil(V, j_lo, j_hi, w0, w1, w2)


cdef inline void _european_tail_fused_nogil(
    double* V,
    Py_ssize_t m,
    double w_u,
    double w_d,
    bint can_fuse,
    int k_fuse,
    double w0,
    double w1,
    double w2,
    double w3,
    double w4,
) noexcept nogil:
    """Advance pure continuation layer m down to layer 0 (European, Merton, or Cone Exit)."""
    cdef Py_ssize_t j
    if can_fuse:
        if k_fuse == 4:
            while m >= 4:
                _fuse4_sweep_nogil(V, 0, m - 3, w0, w1, w2, w3, w4)
                m -= 4
        elif k_fuse == 3:
            while m >= 3:
                _fuse3_sweep_nogil(V, 0, m - 2, w0, w1, w2, w3)
                m -= 3
        else:
            while m >= 2:
                _fuse2_sweep_nogil(V, 0, m - 1, w0, w1, w2)
                m -= 2
    while m > 0:
        m -= 1
        for j in range(m + 1):
            V[j] = w_u * V[j + 1] + w_d * V[j]


cdef double _price_log_space_single_fused_nogil(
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
    bint can_fuse,
    int k_fuse,
    double w0,
    double w1,
    double w2,
    double w3,
    double w4,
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
        _european_tail_fused_nogil(
            V, n_init, w_u, w_d, can_fuse, k_fuse, w0, w1, w2, w3, w4
        )

    return V[0]


cdef inline double _lr_price_single_fused_nogil(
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
    int k_fuse,
    Py_ssize_t min_fuse_len,
    bint fuse_zone3,
    double* V,
    double* d_pow,
    double* ratio_pow,
) noexcept nogil:
    """Single-contract stabilized Leisen-Reimer kernel with K-step continuation fusion."""
    cdef int p_status
    cdef bint is_call = callput > 0
    cdef bint eff_american, do_prune, can_fuse, tri_ok
    cdef double xi = 1.0 if is_call else -1.0
    cdef double dt, u = 0.0, d = 0.0, p = 0.0, qp = 0.0
    cdef double disc, w_u, w_d
    cdef double w0 = 0.0, w1 = 0.0, w2 = 0.0, w3 = 0.0, w4 = 0.0
    cdef double log_S0, log_K, log_u, log_d, log_ratio, max_log_s, min_log_s
    cdef double s_base, cont, intr, v_bs, v_right, v_left
    cdef double tri[10]
    cdef Py_ssize_t n_top, m, step, k, j, jj, kstar, new_kstar, stopped_at
    cdef Py_ssize_t k0, base, k_cur, new_k, j_hi, s, t, idx, r_idx, j_w_lo, j_w_hi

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
    can_fuse = _compute_fused_weights_nogil(w_u, w_d, k_fuse, &w0, &w1, &w2, &w3, &w4)

    min_log_s = log_S0 + (<double>nsteps) * log_d
    if (<double>nsteps) * fabs(log_ratio) > 680.0 or min_log_s < -680.0:
        v_bs = _price_log_space_single_fused_nogil(
            is_call, K, r, q, sigma, dt, disc, w_u, w_d,
            log_S0, log_K, log_u, log_d, nsteps, eff_american, use_bbs,
            can_fuse, k_fuse, w0, w1, w2, w3, w4, V,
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
            _european_tail_fused_nogil(
                V, nsteps - 1, w_u, w_d, can_fuse, k_fuse, w0, w1, w2, w3, w4
            )
        else:
            s_base = d_pow[nsteps]
            if is_call:
                for k in range(nsteps + 1):
                    V[k] = _max0(s_base * ratio_pow[k] - K)
            else:
                for k in range(nsteps + 1):
                    V[k] = _max0(K - s_base * ratio_pow[k])
            _european_tail_fused_nogil(
                V, nsteps, w_u, w_d, can_fuse, k_fuse, w0, w1, w2, w3, w4
            )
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

    # --- Pruned American 3-Zone Path ---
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
            # Active American Put (plain LR): K-step Zone 3 + Permanent Cone Exit fusion
            m = nsteps - 1
            while m > 0:
                if kstar < 0:
                    _european_tail_fused_nogil(
                        V, m, w_u, w_d, can_fuse, k_fuse, w0, w1, w2, w3, w4
                    )
                    break

                if (
                    can_fuse
                    and fuse_zone3
                    and m >= k_fuse
                    and (m - k_fuse - (kstar + 2) + 1) >= min_fuse_len
                ):
                    k0 = kstar
                    base = k0 - k_fuse
                    for r_idx in range(k_fuse + 2):
                        tri[k_fuse + r_idx] = V[k0 + r_idx]
                    k_cur = k0
                    tri_ok = True

                    for s in range(1, k_fuse + 1):
                        t = m - s
                        j_hi = k0 + 1 + (k_fuse - s)
                        if k_cur < 0:
                            for jj in range(0, j_hi + 1):
                                idx = jj - base
                                tri[idx] = w_u * tri[idx + 1] + w_d * tri[idx]
                        else:
                            s_base = d_pow[t]
                            if k_cur >= 1:
                                tri[(k_cur - 1) - base] = K - s_base * ratio_pow[k_cur - 1]
                            new_k = k_cur - 1
                            j = k_cur
                            while j <= j_hi:
                                idx = j - base
                                cont = w_u * tri[idx + 1] + w_d * tri[idx]
                                intr = K - s_base * ratio_pow[j]
                                if intr > cont:
                                    tri[idx] = intr
                                    new_k = j
                                    j += 1
                                else:
                                    tri[idx] = cont
                                    j += 1
                                    break
                            if new_k > k0:
                                tri_ok = False
                                break
                            for jj in range(j, j_hi + 1):
                                idx = jj - base
                                tri[idx] = w_u * tri[idx + 1] + w_d * tri[idx]
                            k_cur = new_k

                    if tri_ok:
                        _fuse_dispatch_sweep_nogil(
                            V, k0 + 2, m - k_fuse + 1, k_fuse, w0, w1, w2, w3, w4
                        )
                        j_w_lo = k_cur if k_cur >= 0 else 0
                        for jj in range(j_w_lo, k0 + 2):
                            V[jj] = tri[jj - base]
                        kstar = k_cur
                        m -= k_fuse
                        continue

                # Exact 1-step v09 put update
                step = m - 1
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
                m = step
        else:
            # BBS American Put: strictly 1-step, NEVER trigger fusion or Permanent Cone Exit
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
            # Active American Call (plain LR): K-step Zone 3 + Permanent Cone Exit fusion
            m = nsteps - 1
            while m > 0:
                if kstar > m:
                    _european_tail_fused_nogil(
                        V, m, w_u, w_d, can_fuse, k_fuse, w0, w1, w2, w3, w4
                    )
                    break

                k0 = kstar
                base = k0 - k_fuse - 1
                if can_fuse and fuse_zone3 and m >= k_fuse and base >= min_fuse_len:
                    for r_idx in range(k_fuse + 2):
                        tri[r_idx] = V[base + r_idx]
                    k_cur = k0
                    tri_ok = True

                    for s in range(1, k_fuse + 1):
                        t = m - s
                        if k_cur > t + 1:
                            for idx in range(0, t - base + 1):
                                tri[idx] = w_u * tri[idx + 1] + w_d * tri[idx]
                        else:
                            s_base = d_pow[t]
                            k = (k_cur - 1) if k_cur <= t else t
                            new_k = k_cur if k_cur <= t else (t + 1)
                            v_right = tri[(k + 1) - base]
                            if k_cur <= t:
                                tri[k_cur - base] = s_base * ratio_pow[k_cur] - K
                            stopped_at = base - 1
                            v_left = 0.0
                            j = k
                            while j >= base:
                                v_left = tri[j - base]
                                cont = w_u * v_right + w_d * v_left
                                intr = s_base * ratio_pow[j] - K
                                if intr > cont:
                                    tri[j - base] = intr
                                    new_k = j
                                    v_right = v_left
                                    j -= 1
                                else:
                                    tri[j - base] = cont
                                    stopped_at = j
                                    break
                            if new_k < k0 - s or stopped_at < base:
                                tri_ok = False
                                break
                            if stopped_at > base:
                                for jj in range(base, stopped_at - 1):
                                    idx = jj - base
                                    tri[idx] = w_u * tri[idx + 1] + w_d * tri[idx]
                                tri[(stopped_at - 1) - base] = (
                                    w_u * v_left + w_d * tri[(stopped_at - 1) - base]
                                )
                            k_cur = new_k

                    if tri_ok:
                        _fuse_dispatch_sweep_nogil(
                            V, 0, base, k_fuse, w0, w1, w2, w3, w4
                        )
                        j_w_hi = k_cur if k_cur <= (m - k_fuse) else (m - k_fuse)
                        for jj in range(base, j_w_hi + 1):
                            V[jj] = tri[jj - base]
                        kstar = k_cur
                        m -= k_fuse
                        continue

                # Exact 1-step v09 call update
                step = m - 1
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
                m = step
        else:
            # BBS American Call: strictly 1-step, NEVER trigger fusion or Permanent Cone Exit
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


cdef inline double _lr_richardson_single_fused_nogil(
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
    int k_fuse,
    Py_ssize_t min_fuse_len,
    bint fuse_zone3,
    double* V,
    double* d_pow,
    double* ratio_pow,
) noexcept nogil:
    """Two-point generalized Richardson extrapolation on plain LR with K-step fusion."""
    cdef double v_n, v_h, n_d, nh_d, n2, nh2, raw, lb, xi

    if not _is_valid_row(S0, K, r, T, sigma, q):
        return NAN

    if T == 0.0 or sigma == 0.0:
        return _price_degenerate_nogil(callput, S0, K, r, T, q, is_american)

    v_n = _lr_price_single_fused_nogil(
        callput, S0, K, r, T, sigma, q, nsteps, is_american, False, use_boundary,
        k_fuse, min_fuse_len, fuse_zone3, V, d_pow, ratio_pow,
    )
    if not isfinite(v_n):
        return NAN

    v_h = _lr_price_single_fused_nogil(
        callput, S0, K, r, T, sigma, q, n_half, is_american, False, use_boundary,
        k_fuse, min_fuse_len, fuse_zone3, V, d_pow, ratio_pow,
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
# Diagnostic-Only Telemetry Kernel (Strictly Outside Hot Pricing Path)
# =============================================================================

cdef struct _FusionTelemetry:
    long long n_valid
    long long n_lr_fallbacks
    long long n_non_straddling
    long long n_log_space
    long long n_can_fuse
    long long n_weight_guarded
    long long n_supersteps_zone3
    long long n_supersteps_cone_exit
    long long n_supersteps_european
    long long n_single_steps_active
    long long n_single_steps_remainder
    long long n_boundary_guard_fallbacks
    long long fused_nodes
    long long total_active_nodes


cdef inline void _european_tail_telemetry_nogil(
    double* V,
    Py_ssize_t m,
    double w_u,
    double w_d,
    bint can_fuse,
    int k_fuse,
    double w0,
    double w1,
    double w2,
    double w3,
    double w4,
    bint is_cone_exit,
    _FusionTelemetry* tel,
) noexcept nogil:
    """Telemetry-instrumented European/Merton/Cone-Exit tail."""
    cdef Py_ssize_t j
    cdef long long span_nodes
    if can_fuse:
        if k_fuse == 4:
            while m >= 4:
                _fuse4_sweep_nogil(V, 0, m - 3, w0, w1, w2, w3, w4)
                span_nodes = 4 * (<long long>m) - 6
                tel.fused_nodes += span_nodes
                tel.total_active_nodes += span_nodes
                if is_cone_exit:
                    tel.n_supersteps_cone_exit += 1
                else:
                    tel.n_supersteps_european += 1
                m -= 4
        elif k_fuse == 3:
            while m >= 3:
                _fuse3_sweep_nogil(V, 0, m - 2, w0, w1, w2, w3)
                span_nodes = 3 * (<long long>m) - 3
                tel.fused_nodes += span_nodes
                tel.total_active_nodes += span_nodes
                if is_cone_exit:
                    tel.n_supersteps_cone_exit += 1
                else:
                    tel.n_supersteps_european += 1
                m -= 3
        else:
            while m >= 2:
                _fuse2_sweep_nogil(V, 0, m - 1, w0, w1, w2)
                span_nodes = 2 * (<long long>m) - 1
                tel.fused_nodes += span_nodes
                tel.total_active_nodes += span_nodes
                if is_cone_exit:
                    tel.n_supersteps_cone_exit += 1
                else:
                    tel.n_supersteps_european += 1
                m -= 2
    while m > 0:
        m -= 1
        for j in range(m + 1):
            V[j] = w_u * V[j + 1] + w_d * V[j]
        tel.n_single_steps_remainder += 1
        tel.total_active_nodes += (<long long>(m + 1))


cdef void _collect_single_telemetry_nogil(
    signed char callput,
    double S0,
    double K,
    double r,
    double T,
    double sigma,
    double q,
    Py_ssize_t nsteps,
    bint is_american,
    bint use_boundary,
    int k_fuse,
    Py_ssize_t min_fuse_len,
    bint fuse_zone3,
    double* V,
    double* d_pow,
    double* ratio_pow,
    _FusionTelemetry* tel,
) noexcept nogil:
    """Serial plain-LR (use_bbs=False) telemetry trace mirroring the hot kernel."""
    cdef int p_status
    cdef bint is_call = callput > 0
    cdef bint eff_american, do_prune, weight_ok, can_fuse, tri_ok
    cdef double dt, u = 0.0, d = 0.0, p = 0.0, qp = 0.0
    cdef double disc, w_u, w_d
    cdef double w0 = 0.0, w1 = 0.0, w2 = 0.0, w3 = 0.0, w4 = 0.0
    cdef double log_S0, log_K, log_u, log_d, log_ratio, max_log_s, min_log_s, dl, l0_s
    cdef double s_base, cont, intr, v_right, v_left
    cdef double tri[10]
    cdef Py_ssize_t m, step, k, j, jj, kstar, new_kstar, stopped_at
    cdef Py_ssize_t k0, base, k_cur, new_k, j_hi, s, t, idx, r_idx, j_w_lo, j_w_hi
    cdef Py_ssize_t z3_width
    cdef long long tri_nodes

    if not _is_valid_row(S0, K, r, T, sigma, q) or T == 0.0 or sigma == 0.0:
        return

    tel.n_valid += 1

    dt = T / (<double>nsteps)
    p_status = lr_params_c(S0, K, r, q, sigma, T, <int>nsteps, &u, &d, &p, &qp)
    if p_status != 0:
        tel.n_lr_fallbacks += 1
        p_status = tian_params_c(r, q, sigma, dt, &u, &d, &p)
        if p_status != 0:
            return
        qp = 1.0 - p
    else:
        if not (d > 0.0 and d < 1.0 and u > 1.0):
            tel.n_non_straddling += 1

    disc = exp(-r * dt)
    w_u = disc * p
    w_d = disc * qp
    if not (isfinite(disc) and isfinite(w_u) and isfinite(w_d)):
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
        return

    max_log_s = log_S0 + (<double>nsteps) * (log_u if log_u > 0.0 else 0.0)
    if log_S0 + (<double>nsteps) * log_d > max_log_s:
        max_log_s = log_S0 + (<double>nsteps) * log_d
    if max_log_s > 700.0:
        return

    eff_american = is_american and not (use_boundary and _is_merton_no_exercise(is_call, r, q))
    weight_ok = (w_u >= 1e-70 and w_d >= 1e-70 and w_u <= 1e70 and w_d <= 1e70)
    if not weight_ok:
        tel.n_weight_guarded += 1
    can_fuse = _compute_fused_weights_nogil(w_u, w_d, k_fuse, &w0, &w1, &w2, &w3, &w4)
    if can_fuse:
        tel.n_can_fuse += 1

    min_log_s = log_S0 + (<double>nsteps) * log_d
    if (<double>nsteps) * fabs(log_ratio) > 680.0 or min_log_s < -680.0:
        tel.n_log_space += 1
        dl = log_u - log_d
        l0_s = log_S0 + (<double>nsteps) * log_d
        if is_call:
            for k in range(nsteps + 1):
                V[k] = _max0(exp(l0_s + (<double>k) * dl) - K)
        else:
            for k in range(nsteps + 1):
                V[k] = _max0(K - exp(l0_s + (<double>k) * dl))
        if eff_american:
            for step in range(nsteps - 1, -1, -1):
                l0_s = log_S0 + (<double>step) * log_d
                if is_call:
                    for k in range(step + 1):
                        cont = w_u * V[k + 1] + w_d * V[k]
                        intr = exp(l0_s + (<double>k) * dl) - K
                        V[k] = intr if cont < intr else cont
                else:
                    for k in range(step + 1):
                        cont = w_u * V[k + 1] + w_d * V[k]
                        intr = K - exp(l0_s + (<double>k) * dl)
                        V[k] = intr if cont < intr else cont
                tel.n_single_steps_active += 1
                tel.total_active_nodes += (<long long>(step + 1))
        else:
            _european_tail_telemetry_nogil(
                V, nsteps, w_u, w_d, can_fuse, k_fuse, w0, w1, w2, w3, w4, False, tel
            )
        return

    _fill_general_spot_tables(S0, log_S0, u, d, log_d, log_ratio, nsteps, d_pow, ratio_pow)

    if not eff_american:
        s_base = d_pow[nsteps]
        if is_call:
            for k in range(nsteps + 1):
                V[k] = _max0(s_base * ratio_pow[k] - K)
        else:
            for k in range(nsteps + 1):
                V[k] = _max0(K - s_base * ratio_pow[k])
        _european_tail_telemetry_nogil(
            V, nsteps, w_u, w_d, can_fuse, k_fuse, w0, w1, w2, w3, w4, False, tel
        )
        return

    do_prune = use_boundary and _can_prune_american(is_call, r, q, dt, u, d, p, qp)

    if not do_prune:
        s_base = d_pow[nsteps]
        if is_call:
            for k in range(nsteps + 1):
                V[k] = _max0(s_base * ratio_pow[k] - K)
        else:
            for k in range(nsteps + 1):
                V[k] = _max0(K - s_base * ratio_pow[k])
        step = nsteps - 1
        while step >= 0:
            s_base = d_pow[step]
            if is_call:
                for k in range(step + 1):
                    cont = w_u * V[k + 1] + w_d * V[k]
                    intr = s_base * ratio_pow[k] - K
                    V[k] = intr if cont < intr else cont
            else:
                for k in range(step + 1):
                    cont = w_u * V[k + 1] + w_d * V[k]
                    intr = K - s_base * ratio_pow[k]
                    V[k] = intr if cont < intr else cont
            tel.n_single_steps_active += 1
            tel.total_active_nodes += (<long long>(step + 1))
            step -= 1
        return

    # Pruned American step N - 1 pass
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
    tel.n_single_steps_active += 1
    tel.total_active_nodes += (<long long>(step + 1))

    m = nsteps - 1
    if not is_call:
        while m > 0:
            if kstar < 0:
                _european_tail_telemetry_nogil(
                    V, m, w_u, w_d, can_fuse, k_fuse, w0, w1, w2, w3, w4, True, tel
                )
                break

            z3_width = m - k_fuse - (kstar + 2) + 1
            if can_fuse and fuse_zone3 and m >= k_fuse and z3_width >= min_fuse_len:
                k0 = kstar
                base = k0 - k_fuse
                for r_idx in range(k_fuse + 2):
                    tri[k_fuse + r_idx] = V[k0 + r_idx]
                k_cur = k0
                tri_ok = True
                tri_nodes = 0

                for s in range(1, k_fuse + 1):
                    t = m - s
                    j_hi = k0 + 1 + (k_fuse - s)
                    if k_cur < 0:
                        for jj in range(0, j_hi + 1):
                            idx = jj - base
                            tri[idx] = w_u * tri[idx + 1] + w_d * tri[idx]
                        tri_nodes += (<long long>(j_hi + 1))
                    else:
                        s_base = d_pow[t]
                        if k_cur >= 1:
                            tri[(k_cur - 1) - base] = K - s_base * ratio_pow[k_cur - 1]
                            tri_nodes += 1
                        new_k = k_cur - 1
                        j = k_cur
                        while j <= j_hi:
                            idx = j - base
                            cont = w_u * tri[idx + 1] + w_d * tri[idx]
                            intr = K - s_base * ratio_pow[j]
                            if intr > cont:
                                tri[idx] = intr
                                new_k = j
                                j += 1
                            else:
                                tri[idx] = cont
                                j += 1
                                break
                        if new_k > k0:
                            tri_ok = False
                            break
                        for jj in range(j, j_hi + 1):
                            idx = jj - base
                            tri[idx] = w_u * tri[idx + 1] + w_d * tri[idx]
                        tri_nodes += (<long long>(j_hi - k_cur + 1))
                        k_cur = new_k

                if tri_ok:
                    _fuse_dispatch_sweep_nogil(
                        V, k0 + 2, m - k_fuse + 1, k_fuse, w0, w1, w2, w3, w4
                    )
                    j_w_lo = k_cur if k_cur >= 0 else 0
                    for jj in range(j_w_lo, k0 + 2):
                        V[jj] = tri[jj - base]
                    tel.n_supersteps_zone3 += 1
                    tel.fused_nodes += (<long long>k_fuse) * (<long long>z3_width)
                    tel.total_active_nodes += (<long long>k_fuse) * (<long long>z3_width) + tri_nodes
                    kstar = k_cur
                    m -= k_fuse
                    continue
                else:
                    tel.n_boundary_guard_fallbacks += 1

            step = m - 1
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
            tel.n_single_steps_active += 1
            tel.total_active_nodes += (<long long>(step - kstar + 1)) + (1 if kstar >= 1 else 0)
            kstar = new_kstar
            m = step
    else:
        while m > 0:
            if kstar > m:
                _european_tail_telemetry_nogil(
                    V, m, w_u, w_d, can_fuse, k_fuse, w0, w1, w2, w3, w4, True, tel
                )
                break

            k0 = kstar
            base = k0 - k_fuse - 1
            if can_fuse and fuse_zone3 and m >= k_fuse and base >= min_fuse_len:
                for r_idx in range(k_fuse + 2):
                    tri[r_idx] = V[base + r_idx]
                k_cur = k0
                tri_ok = True
                tri_nodes = 0

                for s in range(1, k_fuse + 1):
                    t = m - s
                    if k_cur > t + 1:
                        for idx in range(0, t - base + 1):
                            tri[idx] = w_u * tri[idx + 1] + w_d * tri[idx]
                        tri_nodes += (<long long>(t - base + 1))
                    else:
                        s_base = d_pow[t]
                        k = (k_cur - 1) if k_cur <= t else t
                        new_k = k_cur if k_cur <= t else (t + 1)
                        v_right = tri[(k + 1) - base]
                        if k_cur <= t:
                            tri[k_cur - base] = s_base * ratio_pow[k_cur] - K
                            tri_nodes += 1
                        stopped_at = base - 1
                        v_left = 0.0
                        j = k
                        while j >= base:
                            v_left = tri[j - base]
                            cont = w_u * v_right + w_d * v_left
                            intr = s_base * ratio_pow[j] - K
                            if intr > cont:
                                tri[j - base] = intr
                                new_k = j
                                v_right = v_left
                                j -= 1
                            else:
                                tri[j - base] = cont
                                stopped_at = j
                                break
                        if new_k < k0 - s or stopped_at < base:
                            tri_ok = False
                            break
                        if stopped_at > base:
                            for jj in range(base, stopped_at - 1):
                                idx = jj - base
                                tri[idx] = w_u * tri[idx + 1] + w_d * tri[idx]
                            tri[(stopped_at - 1) - base] = (
                                w_u * v_left + w_d * tri[(stopped_at - 1) - base]
                            )
                        tri_nodes += (<long long>(k - base + 1))
                        k_cur = new_k

                if tri_ok:
                    _fuse_dispatch_sweep_nogil(
                        V, 0, base, k_fuse, w0, w1, w2, w3, w4
                    )
                    j_w_hi = k_cur if k_cur <= (m - k_fuse) else (m - k_fuse)
                    for jj in range(base, j_w_hi + 1):
                        V[jj] = tri[jj - base]
                    tel.n_supersteps_zone3 += 1
                    tel.fused_nodes += (<long long>k_fuse) * (<long long>base)
                    tel.total_active_nodes += (<long long>k_fuse) * (<long long>base) + tri_nodes
                    kstar = k_cur
                    m -= k_fuse
                    continue
                else:
                    tel.n_boundary_guard_fallbacks += 1

            step = m - 1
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
            tel.n_single_steps_active += 1
            tel.total_active_nodes += (<long long>(kstar if kstar <= step else step)) + 1
            kstar = new_kstar
            m = step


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


cdef int _validate_fusion_knobs(int k_fuse, int min_fuse_len) except -1:
    if k_fuse < 1 or k_fuse > 4:
        raise ValueError(f"k_fuse must be in {{1, 2, 3, 4}}, got {k_fuse}")
    if min_fuse_len < 1:
        raise ValueError(f"min_fuse_len must be >= 1, got {min_fuse_len}")
    return 0


# =============================================================================
# Public Python API
# =============================================================================

def price_batch_lr_multistep_fused(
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
    int k_fuse=4,
    int min_fuse_len=8,
    bint fuse_zone3=True,
    bint parallel=True,
    int num_threads=0,
    str schedule="guided",
):
    """Parallel plain Leisen-Reimer with K-step register fusion in continuation zones."""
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
    _validate_fusion_knobs(k_fuse, min_fuse_len)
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
    cdef Py_ssize_t min_len_sz = <Py_ssize_t>min_fuse_len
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

    bytes_d_slot = (((<size_t>(3 * (nsteps_sz + 1))) * sizeof(double) + 127) & (~(<size_t>127)))
    stride_d = <Py_ssize_t>(bytes_d_slot // sizeof(double))

    ws_d = <double*>malloc((<size_t>eff_slots) * bytes_d_slot)
    if ws_d == NULL:
        raise MemoryError("Failed to allocate thread workspace for v13")

    try:
        with nogil:
            if use_omp:
                if sched_id == 0:
                    for i in prange(n, schedule="guided", num_threads=n_slots):
                        tid = threadid()
                        out_ptr[i] = _lr_price_single_fused_nogil(
                            cp_ptr[i], S_ptr[i], K_ptr[i], r_ptr[i], T_ptr[i],
                            sig_ptr[i], q_ptr[i], nsteps_sz, is_american, use_bbs,
                            use_boundary, k_fuse, min_len_sz, fuse_zone3,
                            ws_d + (<Py_ssize_t>tid) * stride_d,
                            ws_d + (<Py_ssize_t>tid) * stride_d + (nsteps_sz + 1),
                            ws_d + (<Py_ssize_t>tid) * stride_d + 2 * (nsteps_sz + 1),
                        )
                elif sched_id == 1:
                    for i in prange(n, schedule="dynamic", chunksize=16, num_threads=n_slots):
                        tid = threadid()
                        out_ptr[i] = _lr_price_single_fused_nogil(
                            cp_ptr[i], S_ptr[i], K_ptr[i], r_ptr[i], T_ptr[i],
                            sig_ptr[i], q_ptr[i], nsteps_sz, is_american, use_bbs,
                            use_boundary, k_fuse, min_len_sz, fuse_zone3,
                            ws_d + (<Py_ssize_t>tid) * stride_d,
                            ws_d + (<Py_ssize_t>tid) * stride_d + (nsteps_sz + 1),
                            ws_d + (<Py_ssize_t>tid) * stride_d + 2 * (nsteps_sz + 1),
                        )
                else:
                    for i in prange(n, schedule="static", num_threads=n_slots):
                        tid = threadid()
                        out_ptr[i] = _lr_price_single_fused_nogil(
                            cp_ptr[i], S_ptr[i], K_ptr[i], r_ptr[i], T_ptr[i],
                            sig_ptr[i], q_ptr[i], nsteps_sz, is_american, use_bbs,
                            use_boundary, k_fuse, min_len_sz, fuse_zone3,
                            ws_d + (<Py_ssize_t>tid) * stride_d,
                            ws_d + (<Py_ssize_t>tid) * stride_d + (nsteps_sz + 1),
                            ws_d + (<Py_ssize_t>tid) * stride_d + 2 * (nsteps_sz + 1),
                        )
            else:
                for i in range(n):
                    out_ptr[i] = _lr_price_single_fused_nogil(
                        cp_ptr[i], S_ptr[i], K_ptr[i], r_ptr[i], T_ptr[i],
                        sig_ptr[i], q_ptr[i], nsteps_sz, is_american, use_bbs,
                        use_boundary, k_fuse, min_len_sz, fuse_zone3,
                        ws_d,
                        ws_d + (nsteps_sz + 1),
                        ws_d + 2 * (nsteps_sz + 1),
                    )
    finally:
        free(ws_d)

    return out_arr


def price_batch_lr_richardson_multistep_fused(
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
    int k_fuse=4,
    int min_fuse_len=8,
    bint fuse_zone3=True,
    bint parallel=True,
    int num_threads=0,
    str schedule="guided",
):
    """Parallel plain LR + generalized Richardson (canonical N_half = ((N - 2) // 2) | 1)
    with K-step register fusion in continuation zones."""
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
    _validate_fusion_knobs(k_fuse, min_fuse_len)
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
    cdef Py_ssize_t min_len_sz = <Py_ssize_t>min_fuse_len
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
        raise MemoryError("Failed to allocate thread workspace for v13 Richardson")

    try:
        with nogil:
            if use_omp:
                if sched_id == 0:
                    for i in prange(n, schedule="guided", num_threads=n_slots):
                        tid = threadid()
                        out_ptr[i] = _lr_richardson_single_fused_nogil(
                            cp_ptr[i], S_ptr[i], K_ptr[i], r_ptr[i], T_ptr[i],
                            sig_ptr[i], q_ptr[i], nsteps_sz, n_half_sz, is_american,
                            use_boundary, k_fuse, min_len_sz, fuse_zone3,
                            ws_d + (<Py_ssize_t>tid) * stride_d,
                            ws_d + (<Py_ssize_t>tid) * stride_d + (nsteps_sz + 1),
                            ws_d + (<Py_ssize_t>tid) * stride_d + 2 * (nsteps_sz + 1),
                        )
                elif sched_id == 1:
                    for i in prange(n, schedule="dynamic", chunksize=16, num_threads=n_slots):
                        tid = threadid()
                        out_ptr[i] = _lr_richardson_single_fused_nogil(
                            cp_ptr[i], S_ptr[i], K_ptr[i], r_ptr[i], T_ptr[i],
                            sig_ptr[i], q_ptr[i], nsteps_sz, n_half_sz, is_american,
                            use_boundary, k_fuse, min_len_sz, fuse_zone3,
                            ws_d + (<Py_ssize_t>tid) * stride_d,
                            ws_d + (<Py_ssize_t>tid) * stride_d + (nsteps_sz + 1),
                            ws_d + (<Py_ssize_t>tid) * stride_d + 2 * (nsteps_sz + 1),
                        )
                else:
                    for i in prange(n, schedule="static", num_threads=n_slots):
                        tid = threadid()
                        out_ptr[i] = _lr_richardson_single_fused_nogil(
                            cp_ptr[i], S_ptr[i], K_ptr[i], r_ptr[i], T_ptr[i],
                            sig_ptr[i], q_ptr[i], nsteps_sz, n_half_sz, is_american,
                            use_boundary, k_fuse, min_len_sz, fuse_zone3,
                            ws_d + (<Py_ssize_t>tid) * stride_d,
                            ws_d + (<Py_ssize_t>tid) * stride_d + (nsteps_sz + 1),
                            ws_d + (<Py_ssize_t>tid) * stride_d + 2 * (nsteps_sz + 1),
                        )
            else:
                for i in range(n):
                    out_ptr[i] = _lr_richardson_single_fused_nogil(
                        cp_ptr[i], S_ptr[i], K_ptr[i], r_ptr[i], T_ptr[i],
                        sig_ptr[i], q_ptr[i], nsteps_sz, n_half_sz, is_american,
                        use_boundary, k_fuse, min_len_sz, fuse_zone3,
                        ws_d,
                        ws_d + (nsteps_sz + 1),
                        ws_d + 2 * (nsteps_sz + 1),
                    )
    finally:
        free(ws_d)

    return out_arr


def price_single_lr_multistep_fused(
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
    int k_fuse=4,
    int min_fuse_len=8,
    bint fuse_zone3=True,
):
    """Scalar wrapper sharing the exact nogil kernel as price_batch_lr_multistep_fused."""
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
    _validate_fusion_knobs(k_fuse, min_fuse_len)

    cdef Py_ssize_t nsteps_sz = <Py_ssize_t>nsteps
    cdef Py_ssize_t min_len_sz = <Py_ssize_t>min_fuse_len
    cdef double* ws_d = <double*>malloc((<size_t>(3 * (nsteps_sz + 1))) * sizeof(double))
    cdef double res
    if ws_d == NULL:
        raise MemoryError("Failed to allocate workspace for price_single_lr_multistep_fused")

    try:
        with nogil:
            res = _lr_price_single_fused_nogil(
                <signed char>callput, S, K, r, T, sigma, q, nsteps_sz,
                is_american, use_bbs, use_boundary, k_fuse, min_len_sz, fuse_zone3,
                ws_d,
                ws_d + (nsteps_sz + 1),
                ws_d + 2 * (nsteps_sz + 1),
            )
    finally:
        free(ws_d)

    return float(res)


def price_single_lr_richardson_multistep_fused(
    int callput,
    double S,
    double K,
    double r,
    double T,
    double sigma,
    double q=0.0,
    int nsteps=51,
    str exercise="american",
    bint use_boundary=True,
    int k_fuse=4,
    int min_fuse_len=8,
    bint fuse_zone3=True,
):
    """Scalar Richardson wrapper sharing the exact nogil kernel."""
    cdef bint is_american
    if callput != 1 and callput != -1:
        raise ValueError(f"callput must be +1 or -1, got {callput}")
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
    _validate_fusion_knobs(k_fuse, min_fuse_len)

    cdef Py_ssize_t nsteps_sz = <Py_ssize_t>nsteps
    cdef Py_ssize_t n_half_sz = <Py_ssize_t>(((nsteps - 2) // 2) | 1)
    cdef Py_ssize_t min_len_sz = <Py_ssize_t>min_fuse_len
    cdef double* ws_d = <double*>malloc((<size_t>(3 * (nsteps_sz + 1))) * sizeof(double))
    cdef double res
    if ws_d == NULL:
        raise MemoryError(
            "Failed to allocate workspace for price_single_lr_richardson_multistep_fused"
        )

    try:
        with nogil:
            res = _lr_richardson_single_fused_nogil(
                <signed char>callput, S, K, r, T, sigma, q, nsteps_sz, n_half_sz,
                is_american, use_boundary, k_fuse, min_len_sz, fuse_zone3,
                ws_d,
                ws_d + (nsteps_sz + 1),
                ws_d + 2 * (nsteps_sz + 1),
            )
    finally:
        free(ws_d)

    return float(res)


def collect_fusion_telemetry(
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
    int k_fuse=4,
    int min_fuse_len=8,
    bint fuse_zone3=True,
):
    """Diagnostic-only (serial) telemetry counting fused supersteps, cone-exit steps,
    weight-guarded contracts, boundary-guard fallbacks, and fused active-node fraction."""
    cdef bint is_american
    if nsteps < 1 or (nsteps & 1) == 0:
        raise ValueError(f"Leisen-Reimer requires an odd nsteps >= 1, got {nsteps}")
    if exercise == "american":
        is_american = True
    elif exercise == "european":
        is_american = False
    else:
        raise ValueError(f"exercise must be 'american' or 'european', got {exercise!r}")
    _validate_fusion_knobs(k_fuse, min_fuse_len)

    n_obj, cp_arr, S_arr, K_arr, r_arr, T_arr, sig_arr, q_arr = _coerce_and_broadcast_inputs(
        callput, S, K, r, T, sigma, q
    )
    cdef Py_ssize_t n = <Py_ssize_t>n_obj
    if n == 0:
        return {
            "n_total": 0,
            "n_valid": 0,
            "n_degenerate_or_invalid": 0,
            "n_lr_fallbacks": 0,
            "n_non_straddling": 0,
            "n_log_space": 0,
            "n_can_fuse": 0,
            "n_weight_guarded": 0,
            "n_supersteps_zone3": 0,
            "n_supersteps_cone_exit": 0,
            "n_supersteps_european": 0,
            "n_single_steps_active": 0,
            "n_single_steps_remainder": 0,
            "n_boundary_guard_fallbacks": 0,
            "fused_nodes": 0,
            "total_active_nodes": 0,
            "fused_node_fraction": 0.0,
        }

    cdef const cnp.int8_t* cp_ptr = <const cnp.int8_t*>cnp.PyArray_DATA(cp_arr)
    cdef const double* S_ptr = <const double*>cnp.PyArray_DATA(S_arr)
    cdef const double* K_ptr = <const double*>cnp.PyArray_DATA(K_arr)
    cdef const double* r_ptr = <const double*>cnp.PyArray_DATA(r_arr)
    cdef const double* T_ptr = <const double*>cnp.PyArray_DATA(T_arr)
    cdef const double* sig_ptr = <const double*>cnp.PyArray_DATA(sig_arr)
    cdef const double* q_ptr = <const double*>cnp.PyArray_DATA(q_arr)

    cdef Py_ssize_t nsteps_sz = <Py_ssize_t>nsteps
    cdef Py_ssize_t min_len_sz = <Py_ssize_t>min_fuse_len
    cdef Py_ssize_t i
    cdef double* ws_d = <double*>malloc((<size_t>(3 * (nsteps_sz + 1))) * sizeof(double))
    if ws_d == NULL:
        raise MemoryError("Failed to allocate workspace for collect_fusion_telemetry")

    cdef _FusionTelemetry tel
    tel.n_valid = 0
    tel.n_lr_fallbacks = 0
    tel.n_non_straddling = 0
    tel.n_log_space = 0
    tel.n_can_fuse = 0
    tel.n_weight_guarded = 0
    tel.n_supersteps_zone3 = 0
    tel.n_supersteps_cone_exit = 0
    tel.n_supersteps_european = 0
    tel.n_single_steps_active = 0
    tel.n_single_steps_remainder = 0
    tel.n_boundary_guard_fallbacks = 0
    tel.fused_nodes = 0
    tel.total_active_nodes = 0

    try:
        with nogil:
            for i in range(n):
                _collect_single_telemetry_nogil(
                    cp_ptr[i], S_ptr[i], K_ptr[i], r_ptr[i], T_ptr[i],
                    sig_ptr[i], q_ptr[i], nsteps_sz, is_american, use_boundary,
                    k_fuse, min_len_sz, fuse_zone3,
                    ws_d,
                    ws_d + (nsteps_sz + 1),
                    ws_d + 2 * (nsteps_sz + 1),
                    &tel,
                )
    finally:
        free(ws_d)

    cdef double frac = (
        (<double>tel.fused_nodes) / (<double>tel.total_active_nodes)
        if tel.total_active_nodes > 0
        else 0.0
    )

    return {
        "n_total": int(n),
        "n_valid": int(tel.n_valid),
        "n_degenerate_or_invalid": int(n - tel.n_valid),
        "n_lr_fallbacks": int(tel.n_lr_fallbacks),
        "n_non_straddling": int(tel.n_non_straddling),
        "n_log_space": int(tel.n_log_space),
        "n_can_fuse": int(tel.n_can_fuse),
        "n_weight_guarded": int(tel.n_weight_guarded),
        "n_supersteps_zone3": int(tel.n_supersteps_zone3),
        "n_supersteps_cone_exit": int(tel.n_supersteps_cone_exit),
        "n_supersteps_european": int(tel.n_supersteps_european),
        "n_single_steps_active": int(tel.n_single_steps_active),
        "n_single_steps_remainder": int(tel.n_single_steps_remainder),
        "n_boundary_guard_fallbacks": int(tel.n_boundary_guard_fallbacks),
        "fused_nodes": int(tel.fused_nodes),
        "total_active_nodes": int(tel.total_active_nodes),
        "fused_node_fraction": float(frac),
    }
