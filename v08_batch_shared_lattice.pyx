# cython: language_level=3
# cython: boundscheck=False
# cython: wraparound=False
# cython: cdivision=True
# cython: nonecheck=False
# cython: initializedcheck=False
"""Step 8: Multi-Option Shared-Lattice Batch Pricer (Cython + OpenMP).

Implements `v08_batch_shared_lattice` combining:
  - Upfront scalar/length-1 broadcasting and strict structural validation
  - Pre-filtering of invalid and degenerate (T == 0, sigma == 0) contracts
    before sorting so NaN never enters C qsort
  - Reentrant, thread-safe C qsort over self-contained SortEntry structs
    grouping exact (S, T, sigma, r, q) tuples
  - Thread-independent 4-field WorkItem pairing of call and put chunks
    (guaranteeing bit-for-bit invariance across serial/parallel and thread counts)
  - Shared asset lattice construction per WorkItem:
      * CRR: outward parity-split S_even / S_odd fill from S0 with 64-node
        chunked re-anchoring (never starting from S0 * d^N)
      * Tian: cancellation-free expm1 parameters (via v05_tian.pxd) with
        64-node chunked re-anchored d_pow / ratio_pow tables
  - Step 5 active-band (|d1|/|d2| > 12) Terminal Black-Scholes (BBS) at N - 1
  - Step 7 lazy single-node deep-ITM materialization + 3-zone boundary pruning
    + Merton shortcuts (put r <= 0, q >= 0; call q <= 0, r >= 0) + tiny-rate
    ULP unpruned fallback + Permanent Cone Exit strictly gated on (not use_bbs)
  - Exact cross-strike k_limit[n] propagation within each same-type chunk
    (Put Zone 2 bounded by min(step, k_limit[step] + 1); zero-exercise fast skip)
  - 128-byte cache-line-padded thread-local workspaces under OpenMP prange
  - NaN-propagating ternary clamps throughout (no C99 max intrinsics)
"""

from cython.parallel cimport prange, threadid
from libc.math cimport NAN, ceil, erfc, exp, expm1, fabs, floor, isfinite, ldexp, log, sqrt
from libc.stdint cimport SIZE_MAX, int32_t
from libc.stdlib cimport free, malloc, qsort
from openmp cimport omp_get_max_threads

import numpy as np
cimport numpy as cnp

from v04_crr_bbs cimport _bs_from_d1_d2_nogil
from v05_tian cimport tian_params_c

cdef double _INV_SQRT2 = 0.707106781186547524400844362104849039
cdef long long _PARALLEL_WORK_THRESHOLD = 65536


cdef struct SortEntry:
    double S
    double T
    double sigma
    double r
    double q
    double directed_K
    int orig_idx
    signed char xi


cdef struct WorkItem:
    int call_start
    int call_end
    int put_start
    int put_end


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


cdef int _cmp_sort_entry(const void* a_ptr, const void* b_ptr) noexcept nogil:
    """Strict weak ordering on (S, T, sigma, r, q, xi, directed_K, orig_idx)."""
    cdef const SortEntry* a = <const SortEntry*>a_ptr
    cdef const SortEntry* b = <const SortEntry*>b_ptr

    if a.S < b.S:
        return -1
    if a.S > b.S:
        return 1
    if a.T < b.T:
        return -1
    if a.T > b.T:
        return 1
    if a.sigma < b.sigma:
        return -1
    if a.sigma > b.sigma:
        return 1
    if a.r < b.r:
        return -1
    if a.r > b.r:
        return 1
    if a.q < b.q:
        return -1
    if a.q > b.q:
        return 1
    if a.xi < b.xi:
        return -1
    if a.xi > b.xi:
        return 1
    if a.directed_K < b.directed_K:
        return -1
    if a.directed_K > b.directed_K:
        return 1
    if a.orig_idx < b.orig_idx:
        return -1
    if a.orig_idx > b.orig_idx:
        return 1
    return 0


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


cdef inline void _fill_crr_spot_tables(
    double S0,
    double log_S0,
    double u,
    double d,
    double vol_dt,
    Py_ssize_t n_top,
    double* S_even,
    double* S_odd,
) noexcept nogil:
    """Outward parity-split CRR spot fill from S0 with 64-node chunked re-anchoring."""
    cdef double cur_up = S0
    cdef double cur_dn = S0
    cdef Py_ssize_t m, idx_up, idx_dn

    if (n_top & 1) == 0:
        S_even[n_top >> 1] = S0
    else:
        S_odd[n_top >> 1] = S0

    for m in range(1, n_top + 1):
        if (m & 63) == 0:
            cur_up = exp(log_S0 + (<double>m) * vol_dt)
            cur_dn = exp(log_S0 - (<double>m) * vol_dt)
        else:
            cur_up *= u
            cur_dn *= d
        idx_up = n_top + m
        idx_dn = n_top - m
        if (idx_up & 1) == 0:
            S_even[idx_up >> 1] = cur_up
            S_even[idx_dn >> 1] = cur_dn
        else:
            S_odd[idx_up >> 1] = cur_up
            S_odd[idx_dn >> 1] = cur_dn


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
    """Chunked re-anchored d_pow[n] = S0 * d^n and ratio_pow[k] = (u / d)^k."""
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


cdef inline Py_ssize_t _init_crr_bbs_layer_nm1(
    bint is_call,
    bint is_american,
    double K,
    double r,
    double q,
    double sigma,
    double dt,
    double disc,
    double vol_dt,
    double log_S0,
    double log_K,
    Py_ssize_t nsteps,
    const double* S_even,
    double* V,
) noexcept nogil:
    """Initialize CRR-BBS layer N - 1 with |d1|/|d2| > 12 active band; return kstar."""
    cdef Py_ssize_t nm1 = nsteps - 1
    cdef Py_ssize_t k_lo, k_hi, k
    cdef Py_ssize_t kstar = nsteps if is_call else -1
    cdef double disc_q = exp(-q * dt)
    cdef double K_r = K * disc
    cdef double d1_center, d1, k_lo_d, k_hi_d, v_bs, intr

    if vol_dt <= 1e-12:
        if not is_american:
            if is_call:
                for k in range(nsteps):
                    V[k] = _max0(S_even[k] * disc_q - K_r)
            else:
                for k in range(nsteps):
                    V[k] = _max0(K_r - S_even[k] * disc_q)
        elif is_call:
            for k in range(nsteps):
                v_bs = _max0(S_even[k] * disc_q - K_r)
                intr = S_even[k] - K
                if intr > v_bs:
                    V[k] = intr
                    if kstar == nsteps:
                        kstar = k
                else:
                    V[k] = v_bs
        else:
            for k in range(nsteps):
                v_bs = _max0(K_r - S_even[k] * disc_q)
                intr = K - S_even[k]
                if intr > v_bs:
                    V[k] = intr
                    kstar = k
                else:
                    V[k] = v_bs
        return kstar

    d1_center = ((log_S0 - log_K) + (r - q + 0.5 * sigma * sigma) * dt) / vol_dt

    k_lo_d = ceil(0.5 * (<double>nm1 - 12.0 - d1_center))
    if k_lo_d <= 0.0:
        k_lo = 0
    elif k_lo_d >= <double>nsteps:
        k_lo = nsteps
    else:
        k_lo = <Py_ssize_t>k_lo_d
    while k_lo > 0 and (d1_center + <double>(2 * (k_lo - 1) - nm1)) >= -12.0:
        k_lo -= 1

    k_hi_d = floor(0.5 * (<double>nm1 + 12.0 + vol_dt - d1_center))
    if k_hi_d < 0.0:
        k_hi = -1
    elif k_hi_d >= <double>nm1:
        k_hi = nm1
    else:
        k_hi = <Py_ssize_t>k_hi_d
    while k_hi < nm1 and (d1_center + <double>(2 * (k_hi + 1) - nm1) - vol_dt) <= 12.0:
        k_hi += 1

    if k_hi + 1 < k_lo:
        k_hi = k_lo - 1

    if not is_american:
        if is_call:
            for k in range(0, k_lo):
                V[k] = 0.0
            for k in range(k_lo, k_hi + 1):
                d1 = d1_center + <double>(2 * k - nm1)
                V[k] = _bs_from_d1_d2_nogil(
                    1.0, S_even[k] * disc_q, K_r, d1, d1 - vol_dt
                )
            for k in range(k_hi + 1, nsteps):
                V[k] = _max0(S_even[k] * disc_q - K_r)
        else:
            for k in range(0, k_lo):
                V[k] = _max0(K_r - S_even[k] * disc_q)
            for k in range(k_lo, k_hi + 1):
                d1 = d1_center + <double>(2 * k - nm1)
                V[k] = _bs_from_d1_d2_nogil(
                    -1.0, S_even[k] * disc_q, K_r, d1, d1 - vol_dt
                )
            for k in range(k_hi + 1, nsteps):
                V[k] = 0.0
    elif is_call:
        for k in range(0, k_lo):
            intr = S_even[k] - K
            if intr > 0.0:
                V[k] = intr
                if kstar == nsteps:
                    kstar = k
            else:
                V[k] = 0.0
        for k in range(k_lo, k_hi + 1):
            d1 = d1_center + <double>(2 * k - nm1)
            v_bs = _bs_from_d1_d2_nogil(
                1.0, S_even[k] * disc_q, K_r, d1, d1 - vol_dt
            )
            intr = S_even[k] - K
            if intr > v_bs:
                V[k] = intr
                if kstar == nsteps:
                    kstar = k
            else:
                V[k] = v_bs
        for k in range(k_hi + 1, nsteps):
            v_bs = _max0(S_even[k] * disc_q - K_r)
            intr = S_even[k] - K
            if intr > v_bs:
                V[k] = intr
                if kstar == nsteps:
                    kstar = k
            else:
                V[k] = v_bs
    else:
        for k in range(0, k_lo):
            v_bs = _max0(K_r - S_even[k] * disc_q)
            intr = K - S_even[k]
            if intr > v_bs:
                V[k] = intr
                kstar = k
            else:
                V[k] = v_bs
        for k in range(k_lo, k_hi + 1):
            d1 = d1_center + <double>(2 * k - nm1)
            v_bs = _bs_from_d1_d2_nogil(
                -1.0, S_even[k] * disc_q, K_r, d1, d1 - vol_dt
            )
            intr = K - S_even[k]
            if intr > v_bs:
                V[k] = intr
                kstar = k
            else:
                V[k] = v_bs
        for k in range(k_hi + 1, nsteps):
            intr = K - S_even[k]
            if intr > 0.0:
                V[k] = intr
                kstar = k
            else:
                V[k] = 0.0

    return kstar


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
    """Initialize Tian BBS layer N - 1 with |d1|/|d2| > 12 active band; return kstar."""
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
    """Unclamped log-space spot evaluation when (u/d)^N overflows while true spots stay <= exp(700)."""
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


cdef inline double _price_crr_contract_on_lattice(
    bint is_call,
    double K,
    double r,
    double q,
    double sigma,
    double dt,
    double disc,
    double w_u,
    double w_d,
    double vol_dt,
    double log_S0,
    Py_ssize_t nsteps,
    Py_ssize_t n_top,
    bint eff_american,
    bint use_bbs,
    bint do_prune,
    bint can_cross_strike,
    const double* S_even,
    const double* S_odd,
    double* V,
    int32_t* k_limit,
) noexcept nogil:
    """Price one contract on an already-built CRR S_even/S_odd lattice."""
    cdef double log_K = log(K)
    cdef const double* s_ptr
    cdef double cont, intr, v_right, v_left
    cdef Py_ssize_t step, step2, offset, k, j, kstar, new_kstar, k_hi, stopped_at
    cdef int32_t klim

    if not eff_american:
        if use_bbs:
            _init_crr_bbs_layer_nm1(
                is_call, False, K, r, q, sigma, dt, disc, vol_dt,
                log_S0, log_K, nsteps, S_even, V
            )
            for step in range(nsteps - 2, -1, -1):
                for j in range(step + 1):
                    V[j] = w_u * V[j + 1] + w_d * V[j]
        else:
            if is_call:
                for k in range(nsteps + 1):
                    V[k] = _max0(S_even[k] - K)
            else:
                for k in range(nsteps + 1):
                    V[k] = _max0(K - S_even[k])
            for step in range(nsteps - 1, -1, -1):
                for j in range(step + 1):
                    V[j] = w_u * V[j + 1] + w_d * V[j]
        return V[0]

    if not do_prune:
        if use_bbs:
            _init_crr_bbs_layer_nm1(
                is_call, True, K, r, q, sigma, dt, disc, vol_dt,
                log_S0, log_K, nsteps, S_even, V
            )
            step = nsteps - 2
        else:
            if is_call:
                for k in range(nsteps + 1):
                    V[k] = _max0(S_even[k] - K)
            else:
                for k in range(nsteps + 1):
                    V[k] = _max0(K - S_even[k])
            step = nsteps - 1

        if is_call:
            while step >= 0:
                offset = n_top - step
                if (offset & 1) == 0:
                    s_ptr = S_even + (offset >> 1)
                else:
                    s_ptr = S_odd + (offset >> 1)
                for k in range(step + 1):
                    cont = w_u * V[k + 1] + w_d * V[k]
                    intr = s_ptr[k] - K
                    V[k] = intr if cont < intr else cont
                step -= 1
        else:
            while step >= 0:
                offset = n_top - step
                if (offset & 1) == 0:
                    s_ptr = S_even + (offset >> 1)
                else:
                    s_ptr = S_odd + (offset >> 1)
                for k in range(step + 1):
                    cont = w_u * V[k + 1] + w_d * V[k]
                    intr = K - s_ptr[k]
                    V[k] = intr if cont < intr else cont
                step -= 1
        return V[0]

    # --- Pruned American 3-Zone Path (Step 7 lazy materialization + cross-strike k_limit) ---
    if use_bbs:
        kstar = _init_crr_bbs_layer_nm1(
            is_call, True, K, r, q, sigma, dt, disc, vol_dt,
            log_S0, log_K, nsteps, S_even, V
        )
    else:
        step = nsteps - 1
        offset = n_top - step
        if (offset & 1) == 0:
            s_ptr = S_even + (offset >> 1)
        else:
            s_ptr = S_odd + (offset >> 1)
        if is_call:
            for k in range(nsteps + 1):
                V[k] = _max0(S_even[k] - K)
            kstar = nsteps
            for k in range(step + 1):
                cont = w_u * V[k + 1] + w_d * V[k]
                intr = s_ptr[k] - K
                if intr > cont:
                    V[k] = intr
                    if kstar == nsteps:
                        kstar = k
                else:
                    V[k] = cont
        else:
            for k in range(nsteps + 1):
                V[k] = _max0(K - S_even[k])
            kstar = -1
            for k in range(step + 1):
                cont = w_u * V[k + 1] + w_d * V[k]
                intr = K - s_ptr[k]
                if intr > cont:
                    V[k] = intr
                    kstar = k
                else:
                    V[k] = cont

    if not is_call:
        # American Put: lazy single-node materialization + cross-strike Zone 2 upper bound
        for step in range(nsteps - 2, -1, -1):
            if (not use_bbs) and kstar < 0:
                # Permanent Cone Exit: strictly gated on (not use_bbs) (Audit Fix A.1)
                for step2 in range(step, -1, -1):
                    for j in range(step2 + 1):
                        V[j] = w_u * V[j + 1] + w_d * V[j]
                    if can_cross_strike:
                        k_limit[step2] = -1
                break

            if can_cross_strike:
                klim = k_limit[step]
                if klim < 0 and kstar <= 0:
                    for j in range(step + 1):
                        V[j] = w_u * V[j + 1] + w_d * V[j]
                    kstar = -1
                    continue

            offset = n_top - step
            if (offset & 1) == 0:
                s_ptr = S_even + (offset >> 1)
            else:
                s_ptr = S_odd + (offset >> 1)

            if kstar >= 1:
                V[kstar - 1] = K - s_ptr[kstar - 1]
            new_kstar = (kstar - 1) if kstar >= 0 else -1

            k = kstar if kstar >= 0 else 0
            k_hi = step
            if can_cross_strike:
                klim = k_limit[step]
                if klim >= 0 and (<Py_ssize_t>klim + 1) < k_hi:
                    k_hi = <Py_ssize_t>klim + 1

            while k <= k_hi:
                cont = w_u * V[k + 1] + w_d * V[k]
                intr = K - s_ptr[k]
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
            if can_cross_strike:
                k_limit[step] = <int32_t>new_kstar
    else:
        # American Call: lazy single-node materialization + scalar-carry + cross-strike fast skip
        for step in range(nsteps - 2, -1, -1):
            if (not use_bbs) and kstar > step + 1:
                # Permanent Cone Exit: strictly gated on (not use_bbs) (Audit Fix A.1)
                for step2 in range(step, -1, -1):
                    for j in range(step2 + 1):
                        V[j] = w_u * V[j + 1] + w_d * V[j]
                    if can_cross_strike:
                        k_limit[step2] = <int32_t>(step2 + 1)
                break

            if can_cross_strike:
                klim = k_limit[step]
                if klim > step and kstar > step:
                    for j in range(step + 1):
                        V[j] = w_u * V[j + 1] + w_d * V[j]
                    kstar = step + 1
                    k_limit[step] = <int32_t>(step + 1)
                    continue

            offset = n_top - step
            if (offset & 1) == 0:
                s_ptr = S_even + (offset >> 1)
            else:
                s_ptr = S_odd + (offset >> 1)

            k = (kstar - 1) if kstar <= step else step
            new_kstar = kstar if kstar <= step else (step + 1)

            v_right = V[k + 1]
            if kstar <= step:
                V[kstar] = s_ptr[kstar] - K

            stopped_at = -1
            v_left = 0.0
            while k >= 0:
                v_left = V[k]
                cont = w_u * v_right + w_d * v_left
                intr = s_ptr[k] - K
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
            if can_cross_strike:
                k_limit[step] = <int32_t>new_kstar

    return V[0]


cdef inline double _price_tian_contract_on_lattice(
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
    double log_d,
    double log_ratio,
    Py_ssize_t nsteps,
    bint eff_american,
    bint use_bbs,
    bint do_prune,
    bint can_cross_strike,
    const double* d_pow,
    const double* ratio_pow,
    double* V,
    int32_t* k_limit,
) noexcept nogil:
    """Price one contract on an already-built Tian d_pow/ratio_pow lattice."""
    cdef double log_K = log(K)
    cdef double s_base, cont, intr, v_right, v_left
    cdef Py_ssize_t step, step2, k, j, kstar, new_kstar, k_hi, stopped_at
    cdef int32_t klim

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
        return V[0]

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
        return V[0]

    # --- Pruned American 3-Zone Path (Step 7 lazy materialization + cross-strike k_limit) ---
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
        for step in range(nsteps - 2, -1, -1):
            if (not use_bbs) and kstar < 0:
                for step2 in range(step, -1, -1):
                    for j in range(step2 + 1):
                        V[j] = w_u * V[j + 1] + w_d * V[j]
                    if can_cross_strike:
                        k_limit[step2] = -1
                break

            if can_cross_strike:
                klim = k_limit[step]
                if klim < 0 and kstar <= 0:
                    for j in range(step + 1):
                        V[j] = w_u * V[j + 1] + w_d * V[j]
                    kstar = -1
                    continue

            s_base = d_pow[step]
            if kstar >= 1:
                V[kstar - 1] = K - s_base * ratio_pow[kstar - 1]
            new_kstar = (kstar - 1) if kstar >= 0 else -1

            k = kstar if kstar >= 0 else 0
            k_hi = step
            if can_cross_strike:
                klim = k_limit[step]
                if klim >= 0 and (<Py_ssize_t>klim + 1) < k_hi:
                    k_hi = <Py_ssize_t>klim + 1

            while k <= k_hi:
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
            if can_cross_strike:
                k_limit[step] = <int32_t>new_kstar
    else:
        for step in range(nsteps - 2, -1, -1):
            if (not use_bbs) and kstar > step + 1:
                for step2 in range(step, -1, -1):
                    for j in range(step2 + 1):
                        V[j] = w_u * V[j + 1] + w_d * V[j]
                    if can_cross_strike:
                        k_limit[step2] = <int32_t>(step2 + 1)
                break

            if can_cross_strike:
                klim = k_limit[step]
                if klim > step and kstar > step:
                    for j in range(step + 1):
                        V[j] = w_u * V[j + 1] + w_d * V[j]
                    kstar = step + 1
                    k_limit[step] = <int32_t>(step + 1)
                    continue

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
            if can_cross_strike:
                k_limit[step] = <int32_t>new_kstar

    return V[0]


cdef inline void _write_item_nan(
    const WorkItem* item,
    const SortEntry* entries,
    double* out,
) noexcept nogil:
    cdef int idx
    for idx in range(item.put_start, item.put_end):
        out[entries[idx].orig_idx] = NAN
    for idx in range(item.call_start, item.call_end):
        out[entries[idx].orig_idx] = NAN


cdef void _process_work_item_nogil(
    const WorkItem* item,
    const SortEntry* entries,
    Py_ssize_t nsteps,
    bint is_american,
    bint is_tian_requested,
    bint use_bbs,
    bint use_cross_strike,
    bint use_boundary,
    bint fallback_to_tian,
    double* V,
    double* buf_a,
    double* buf_b,
    int32_t* k_limit,
    double* out,
) noexcept nogil:
    """Build shared lattice once for a paired (call_chunk, put_chunk) WorkItem and price all strikes."""
    cdef int rep_idx = item.put_start if item.put_start < item.put_end else item.call_start
    cdef double S0 = entries[rep_idx].S
    cdef double T = entries[rep_idx].T
    cdef double sigma = entries[rep_idx].sigma
    cdef double r = entries[rep_idx].r
    cdef double q = entries[rep_idx].q
    cdef double dt = T / (<double>nsteps)
    cdef double vol_dt = sigma * sqrt(dt)
    cdef double u = 0.0, d = 0.0, p = 0.0, qp = 0.0, g = 0.0
    cdef double disc, w_u, w_d
    cdef double log_S0, log_u, log_d, log_ratio, max_log_s, min_log_s
    cdef double K_val, price_val, scale_factor
    cdef int p_status, idx, shift_exp
    cdef Py_ssize_t n_top = (nsteps - 1) if use_bbs else nsteps
    cdef Py_ssize_t step
    cdef bint use_crr = not is_tian_requested
    cdef bint use_log_space = False
    cdef bint eff_american, do_prune, can_cross

    # Step 1: Compute shared lattice parameters (u, d, p)
    if use_crr:
        u = exp(vol_dt)
        if not isfinite(u) or u <= 0.0:
            _write_item_nan(item, entries, out)
            return
        d = 1.0 / u
        g = expm1((r - q) * dt) + 1.0
        if not isfinite(g) or not (u > d):
            _write_item_nan(item, entries, out)
            return
        p = (g - d) / (u - d)
        if not (p > 0.0 and p < 1.0 and isfinite(p)):
            if fallback_to_tian:
                p_status = tian_params_c(r, q, sigma, dt, &u, &d, &p)
                if p_status != 0:
                    _write_item_nan(item, entries, out)
                    return
                use_crr = False
            else:
                _write_item_nan(item, entries, out)
                return
        qp = 1.0 - p
    else:
        if sigma * sigma * dt > 100.0:
            p_status = 2
        else:
            p_status = tian_params_c(r, q, sigma, dt, &u, &d, &p)
        if p_status != 0:
            # Fallback to CRR if Tian variance overflows and CRR is valid
            u = exp(vol_dt)
            if not isfinite(u) or u <= 0.0:
                _write_item_nan(item, entries, out)
                return
            d = 1.0 / u
            g = expm1((r - q) * dt) + 1.0
            if not isfinite(g) or not (u > d):
                _write_item_nan(item, entries, out)
                return
            p = (g - d) / (u - d)
            if not (p > 0.0 and p < 1.0 and isfinite(p)):
                _write_item_nan(item, entries, out)
                return
            use_crr = True
        qp = 1.0 - p

    disc = exp(-r * dt)
    w_u = disc * p
    w_d = disc * qp
    if not (isfinite(disc) and isfinite(w_u) and isfinite(w_d)):
        _write_item_nan(item, entries, out)
        return

    log_S0 = log(S0)
    log_u = vol_dt if use_crr else log(u)
    log_d = (-vol_dt) if use_crr else log(d)
    log_ratio = log_u - log_d
    if not (isfinite(log_S0) and isfinite(log_u) and isfinite(log_d) and isfinite(log_ratio)):
        _write_item_nan(item, entries, out)
        return

    # Step 2: Check true spot overflow vs intermediate table overflow
    max_log_s = log_S0 + (<double>nsteps) * (log_u if log_u > 0.0 else 0.0)
    if log_S0 + (<double>nsteps) * log_d > max_log_s:
        max_log_s = log_S0 + (<double>nsteps) * log_d

    shift_exp = 0
    if use_crr:
        if max_log_s > 750.0:
            _write_item_nan(item, entries, out)
            return
        if max_log_s > 700.0:
            # Exact IEEE-754 power-of-2 scale-down keeps outward CRR table finite with zero mantissa loss
            shift_exp = <int>ceil((max_log_s - 680.0) / 0.6931471805599453)
            S0 = ldexp(S0, -shift_exp)
            log_S0 = log(S0)
        _fill_crr_spot_tables(S0, log_S0, u, d, vol_dt, n_top, buf_a, buf_b)
    else:
        if max_log_s > 700.0:
            _write_item_nan(item, entries, out)
            return
        min_log_s = log_S0 + (<double>nsteps) * log_d
        if (<double>nsteps) * fabs(log_ratio) > 680.0 or min_log_s < -680.0:
            use_log_space = True
        else:
            _fill_general_spot_tables(S0, log_S0, u, d, log_d, log_ratio, n_top, buf_a, buf_b)

    # Step 3: Price Put chunk (sorted descending in K: directed_K = -K ascending)
    if item.put_start < item.put_end:
        if use_log_space:
            eff_american = is_american and not (use_boundary and _is_merton_no_exercise(False, r, q))
            for idx in range(item.put_start, item.put_end):
                K_val = -entries[idx].directed_K
                price_val = _price_log_space_single_nogil(
                    False, K_val, r, q, sigma, dt, disc, w_u, w_d,
                    log_S0, log(K_val), log_u, log_d, nsteps, eff_american, use_bbs, V
                )
                out[entries[idx].orig_idx] = price_val if isfinite(price_val) else NAN
        else:
            eff_american = is_american and not (use_boundary and _is_merton_no_exercise(False, r, q))
            do_prune = eff_american and use_boundary and _can_prune_american(
                False, r, q, dt, u, d, p, qp
            )
            can_cross = do_prune and use_cross_strike and (item.put_end - item.put_start > 1)
            if can_cross:
                for step in range(nsteps - 1):
                    k_limit[step] = <int32_t>step
            for idx in range(item.put_start, item.put_end):
                K_val = -entries[idx].directed_K
                if shift_exp > 0:
                    K_val = ldexp(K_val, -shift_exp)
                if use_crr:
                    price_val = _price_crr_contract_on_lattice(
                        False, K_val, r, q, sigma, dt, disc, w_u, w_d, vol_dt, log_S0,
                        nsteps, n_top, eff_american, use_bbs, do_prune, can_cross,
                        buf_a, buf_b, V, k_limit
                    )
                else:
                    price_val = _price_tian_contract_on_lattice(
                        False, K_val, r, q, sigma, dt, disc, w_u, w_d, log_S0, log_d, log_ratio,
                        nsteps, eff_american, use_bbs, do_prune, can_cross,
                        buf_a, buf_b, V, k_limit
                    )
                if shift_exp > 0:
                    price_val = ldexp(price_val, shift_exp)
                out[entries[idx].orig_idx] = price_val if isfinite(price_val) else NAN

    # Step 4: Price Call chunk (sorted ascending in K: directed_K = +K ascending)
    if item.call_start < item.call_end:
        if use_log_space:
            eff_american = is_american and not (use_boundary and _is_merton_no_exercise(True, r, q))
            for idx in range(item.call_start, item.call_end):
                K_val = entries[idx].directed_K
                price_val = _price_log_space_single_nogil(
                    True, K_val, r, q, sigma, dt, disc, w_u, w_d,
                    log_S0, log(K_val), log_u, log_d, nsteps, eff_american, use_bbs, V
                )
                out[entries[idx].orig_idx] = price_val if isfinite(price_val) else NAN
        else:
            eff_american = is_american and not (use_boundary and _is_merton_no_exercise(True, r, q))
            do_prune = eff_american and use_boundary and _can_prune_american(
                True, r, q, dt, u, d, p, qp
            )
            can_cross = do_prune and use_cross_strike and (item.call_end - item.call_start > 1)
            if can_cross:
                for step in range(nsteps - 1):
                    k_limit[step] = 0
            for idx in range(item.call_start, item.call_end):
                K_val = entries[idx].directed_K
                if shift_exp > 0:
                    K_val = ldexp(K_val, -shift_exp)
                if use_crr:
                    price_val = _price_crr_contract_on_lattice(
                        True, K_val, r, q, sigma, dt, disc, w_u, w_d, vol_dt, log_S0,
                        nsteps, n_top, eff_american, use_bbs, do_prune, can_cross,
                        buf_a, buf_b, V, k_limit
                    )
                else:
                    price_val = _price_tian_contract_on_lattice(
                        True, K_val, r, q, sigma, dt, disc, w_u, w_d, log_S0, log_d, log_ratio,
                        nsteps, eff_american, use_bbs, do_prune, can_cross,
                        buf_a, buf_b, V, k_limit
                    )
                if shift_exp > 0:
                    price_val = ldexp(price_val, shift_exp)
                out[entries[idx].orig_idx] = price_val if isfinite(price_val) else NAN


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

    # Strict callput validation BEFORE casting to int8 (prevents wrap-around)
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


cdef Py_ssize_t _build_work_items_nogil(
    const SortEntry* entries,
    Py_ssize_t n_valid,
    int max_chunk_size,
    WorkItem* items,
    Py_ssize_t* out_n_groups,
    Py_ssize_t* out_max_group_size,
    Py_ssize_t* out_multi_contracts,
) noexcept nogil:
    """Group sorted SortEntry rows by exact (S, T, sigma, r, q) and emit paired WorkItems."""
    cdef Py_ssize_t g0 = 0
    cdef Py_ssize_t g1, split, n_puts, n_calls, n_put_chunks, n_call_chunks, n_chunks, m
    cdef Py_ssize_t n_items = 0
    cdef Py_ssize_t n_groups = 0
    cdef Py_ssize_t max_gsize = 0
    cdef Py_ssize_t multi_contracts = 0
    cdef Py_ssize_t gsize, p_s, p_e, c_s, c_e
    cdef double gS, gT, gSig, gR, gQ

    while g0 < n_valid:
        gS = entries[g0].S
        gT = entries[g0].T
        gSig = entries[g0].sigma
        gR = entries[g0].r
        gQ = entries[g0].q
        g1 = g0 + 1
        while (
            g1 < n_valid
            and entries[g1].S == gS
            and entries[g1].T == gT
            and entries[g1].sigma == gSig
            and entries[g1].r == gR
            and entries[g1].q == gQ
        ):
            g1 += 1

        gsize = g1 - g0
        n_groups += 1
        if gsize > max_gsize:
            max_gsize = gsize
        if gsize >= 2:
            multi_contracts += gsize

        split = g0
        while split < g1 and entries[split].xi < 0:
            split += 1

        n_puts = split - g0
        n_calls = g1 - split
        n_put_chunks = (n_puts + max_chunk_size - 1) // max_chunk_size if n_puts > 0 else 0
        n_call_chunks = (n_calls + max_chunk_size - 1) // max_chunk_size if n_calls > 0 else 0
        n_chunks = n_put_chunks if n_put_chunks > n_call_chunks else n_call_chunks

        for m in range(n_chunks):
            if m < n_put_chunks:
                p_s = g0 + m * max_chunk_size
                p_e = p_s + max_chunk_size
                if p_e > split:
                    p_e = split
            else:
                p_s = split
                p_e = split

            if m < n_call_chunks:
                c_s = split + m * max_chunk_size
                c_e = c_s + max_chunk_size
                if c_e > g1:
                    c_e = g1
            else:
                c_s = g1
                c_e = g1

            items[n_items].call_start = <int>c_s
            items[n_items].call_end = <int>c_e
            items[n_items].put_start = <int>p_s
            items[n_items].put_end = <int>p_e
            n_items += 1

        g0 = g1

    out_n_groups[0] = n_groups
    out_max_group_size[0] = max_gsize
    out_multi_contracts[0] = multi_contracts
    return n_items


# =============================================================================
# Public Python API
# =============================================================================

def price_batch_shared_lattice(
    callput,
    S,
    K,
    r,
    T,
    sigma,
    q,
    int nsteps=100,
    str exercise="american",
    str tree="tian",
    bint use_bbs=True,
    bint use_cross_strike=True,
    bint use_boundary=True,
    bint parallel=True,
    int num_threads=0,
    int max_chunk_size=32,
    bint fallback_to_tian=True,
):
    """Price a batch of options using exact (S, T, sigma, r, q) shared-lattice grouping + OpenMP."""
    cdef bint is_american, is_tian
    if nsteps < 1:
        raise ValueError(f"nsteps must be >= 1, got {nsteps}")
    if exercise == "american":
        is_american = True
    elif exercise == "european":
        is_american = False
    else:
        raise ValueError(f"exercise must be 'american' or 'european', got {exercise!r}")
    if tree == "tian":
        is_tian = True
    elif tree == "crr":
        is_tian = False
    else:
        raise ValueError(f"tree must be 'crr' or 'tian', got {tree!r}")
    if max_chunk_size < 1:
        raise ValueError(f"max_chunk_size must be >= 1, got {max_chunk_size}")
    if num_threads < 0:
        raise ValueError(f"num_threads must be >= 0, got {num_threads}")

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

    cdef SortEntry* entries = NULL
    cdef WorkItem* items = NULL
    cdef double* ws_d = NULL
    cdef int32_t* ws_i = NULL

    cdef Py_ssize_t i, n_valid = 0, n_items = 0
    cdef Py_ssize_t n_groups = 0, max_gsize = 0, multi_contracts = 0
    cdef Py_ssize_t nsteps_sz = <Py_ssize_t>nsteps
    cdef Py_ssize_t stride_d, stride_i, item_idx
    cdef size_t bytes_d_slot, bytes_i_slot
    cdef int n_slots, eff_slots, tid
    cdef long long total_work
    cdef bint use_omp
    cdef double s_i, k_i, r_i, t_i, sig_i, q_i, v_bs, intr, xi
    cdef signed char cp_i

    if not parallel:
        n_slots = 1
    elif num_threads > 0:
        n_slots = num_threads
    else:
        n_slots = omp_get_max_threads()
        if n_slots < 1:
            n_slots = 1

    try:
        entries = <SortEntry*>malloc((<size_t>n) * sizeof(SortEntry))
        if entries == NULL:
            raise MemoryError("Failed to allocate SortEntry buffer")

        with nogil:
            for i in range(n):
                s_i = S_ptr[i]
                k_i = K_ptr[i]
                r_i = r_ptr[i]
                t_i = T_ptr[i]
                sig_i = sig_ptr[i]
                q_i = q_ptr[i]
                cp_i = cp_ptr[i]

                if not _is_valid_row(s_i, k_i, r_i, t_i, sig_i, q_i):
                    out_ptr[i] = NAN
                elif t_i == 0.0 or sig_i == 0.0:
                    out_ptr[i] = _price_degenerate_nogil(cp_i, s_i, k_i, r_i, t_i, q_i, is_american)
                elif nsteps == 1 and use_bbs:
                    xi = 1.0 if cp_i > 0 else -1.0
                    v_bs = _bs_exact_nogil(xi, s_i, k_i, r_i, q_i, sig_i, t_i)
                    if is_american:
                        intr = _max0(xi * (s_i - k_i))
                        out_ptr[i] = _clamp_lower(v_bs, intr)
                    else:
                        out_ptr[i] = v_bs
                else:
                    entries[n_valid].S = s_i
                    entries[n_valid].T = t_i
                    entries[n_valid].sigma = sig_i
                    entries[n_valid].r = r_i
                    entries[n_valid].q = q_i
                    entries[n_valid].directed_K = k_i if cp_i > 0 else -k_i
                    entries[n_valid].orig_idx = <int>i
                    entries[n_valid].xi = cp_i
                    n_valid += 1

        # Audit Fix A.7: explicit guard before qsort / prange when all rows were filtered
        if n_valid == 0:
            return out_arr

        items = <WorkItem*>malloc((<size_t>n_valid) * sizeof(WorkItem))
        if items == NULL:
            raise MemoryError("Failed to allocate WorkItem buffer")

        with nogil:
            qsort(entries, <size_t>n_valid, sizeof(SortEntry), _cmp_sort_entry)
            n_items = _build_work_items_nogil(
                entries, n_valid, max_chunk_size, items,
                &n_groups, &max_gsize, &multi_contracts
            )

        total_work = (<long long>n_valid) * (<long long>nsteps_sz) * (<long long>nsteps_sz)
        use_omp = (
            parallel
            and (n_slots > 1)
            and (n_items >= 2)
            and (total_work >= _PARALLEL_WORK_THRESHOLD)
        )
        eff_slots = n_slots if use_omp else 1

        # 128-byte cache-line-aligned thread-local workspaces
        bytes_d_slot = (((<size_t>(3 * (nsteps_sz + 1))) * sizeof(double) + 127) & (~(<size_t>127)))
        stride_d = <Py_ssize_t>(bytes_d_slot // sizeof(double))
        bytes_i_slot = (((<size_t>(nsteps_sz if nsteps_sz > 1 else 1)) * sizeof(int32_t) + 127) & (~(<size_t>127)))
        stride_i = <Py_ssize_t>(bytes_i_slot // sizeof(int32_t))

        ws_d = <double*>malloc((<size_t>eff_slots) * bytes_d_slot)
        if ws_d == NULL:
            raise MemoryError("Failed to allocate double thread workspace")
        ws_i = <int32_t*>malloc((<size_t>eff_slots) * bytes_i_slot)
        if ws_i == NULL:
            raise MemoryError("Failed to allocate int32 thread workspace")

        with nogil:
            if use_omp:
                for item_idx in prange(n_items, schedule="guided", num_threads=n_slots):
                    tid = threadid()
                    _process_work_item_nogil(
                        &items[item_idx],
                        entries,
                        nsteps_sz,
                        is_american,
                        is_tian,
                        use_bbs,
                        use_cross_strike,
                        use_boundary,
                        fallback_to_tian,
                        ws_d + (<Py_ssize_t>tid) * stride_d,
                        ws_d + (<Py_ssize_t>tid) * stride_d + (nsteps_sz + 1),
                        ws_d + (<Py_ssize_t>tid) * stride_d + 2 * (nsteps_sz + 1),
                        ws_i + (<Py_ssize_t>tid) * stride_i,
                        out_ptr,
                    )
            else:
                for item_idx in range(n_items):
                    _process_work_item_nogil(
                        &items[item_idx],
                        entries,
                        nsteps_sz,
                        is_american,
                        is_tian,
                        use_bbs,
                        use_cross_strike,
                        use_boundary,
                        fallback_to_tian,
                        ws_d,
                        ws_d + (nsteps_sz + 1),
                        ws_d + 2 * (nsteps_sz + 1),
                        ws_i,
                        out_ptr,
                    )
    finally:
        if ws_i != NULL:
            free(ws_i)
        if ws_d != NULL:
            free(ws_d)
        if items != NULL:
            free(items)
        if entries != NULL:
            free(entries)

    return out_arr


def analyze_lattice_groups(
    callput,
    S,
    K,
    r,
    T,
    sigma,
    q,
    int max_chunk_size=32,
):
    """Return grouping and WorkItem statistics for exact (S, T, sigma, r, q) shared lattices."""
    if max_chunk_size < 1:
        raise ValueError(f"max_chunk_size must be >= 1, got {max_chunk_size}")

    n_obj, cp_arr, S_arr, K_arr, r_arr, T_arr, sig_arr, q_arr = _coerce_and_broadcast_inputs(
        callput, S, K, r, T, sigma, q
    )
    cdef Py_ssize_t n = <Py_ssize_t>n_obj
    if n == 0:
        return {
            "n_total": 0,
            "n_valid": 0,
            "n_filtered": 0,
            "n_groups": 0,
            "n_work_items": 0,
            "mean_group_size": 0.0,
            "max_group_size": 0,
            "lattice_reduction": 1.0,
            "work_item_reduction": 1.0,
            "contracts_in_multi_groups": 0,
        }

    cdef const cnp.int8_t* cp_ptr = <const cnp.int8_t*>cnp.PyArray_DATA(cp_arr)
    cdef const double* S_ptr = <const double*>cnp.PyArray_DATA(S_arr)
    cdef const double* K_ptr = <const double*>cnp.PyArray_DATA(K_arr)
    cdef const double* r_ptr = <const double*>cnp.PyArray_DATA(r_arr)
    cdef const double* T_ptr = <const double*>cnp.PyArray_DATA(T_arr)
    cdef const double* sig_ptr = <const double*>cnp.PyArray_DATA(sig_arr)
    cdef const double* q_ptr = <const double*>cnp.PyArray_DATA(q_arr)

    cdef SortEntry* entries = NULL
    cdef WorkItem* items = NULL
    cdef Py_ssize_t i, n_valid = 0, n_items = 0
    cdef Py_ssize_t n_groups = 0, max_gsize = 0, multi_contracts = 0
    cdef double s_i, k_i, r_i, t_i, sig_i, q_i
    cdef signed char cp_i

    try:
        entries = <SortEntry*>malloc((<size_t>n) * sizeof(SortEntry))
        if entries == NULL:
            raise MemoryError("Failed to allocate SortEntry buffer")

        with nogil:
            for i in range(n):
                s_i = S_ptr[i]
                k_i = K_ptr[i]
                r_i = r_ptr[i]
                t_i = T_ptr[i]
                sig_i = sig_ptr[i]
                q_i = q_ptr[i]
                cp_i = cp_ptr[i]
                if _is_valid_row(s_i, k_i, r_i, t_i, sig_i, q_i) and t_i > 0.0 and sig_i > 0.0:
                    entries[n_valid].S = s_i
                    entries[n_valid].T = t_i
                    entries[n_valid].sigma = sig_i
                    entries[n_valid].r = r_i
                    entries[n_valid].q = q_i
                    entries[n_valid].directed_K = k_i if cp_i > 0 else -k_i
                    entries[n_valid].orig_idx = <int>i
                    entries[n_valid].xi = cp_i
                    n_valid += 1

        if n_valid == 0:
            return {
                "n_total": int(n),
                "n_valid": 0,
                "n_filtered": int(n),
                "n_groups": 0,
                "n_work_items": 0,
                "mean_group_size": 0.0,
                "max_group_size": 0,
                "lattice_reduction": 1.0,
                "work_item_reduction": 1.0,
                "contracts_in_multi_groups": 0,
            }

        items = <WorkItem*>malloc((<size_t>n_valid) * sizeof(WorkItem))
        if items == NULL:
            raise MemoryError("Failed to allocate WorkItem buffer")

        with nogil:
            qsort(entries, <size_t>n_valid, sizeof(SortEntry), _cmp_sort_entry)
            n_items = _build_work_items_nogil(
                entries, n_valid, max_chunk_size, items,
                &n_groups, &max_gsize, &multi_contracts
            )
    finally:
        if items != NULL:
            free(items)
        if entries != NULL:
            free(entries)

    return {
        "n_total": int(n),
        "n_valid": int(n_valid),
        "n_filtered": int(n - n_valid),
        "n_groups": int(n_groups),
        "n_work_items": int(n_items),
        "mean_group_size": float(n_valid) / float(n_groups) if n_groups > 0 else 0.0,
        "max_group_size": int(max_gsize),
        "lattice_reduction": float(n_valid) / float(n_groups) if n_groups > 0 else 1.0,
        "work_item_reduction": float(n_valid) / float(n_items) if n_items > 0 else 1.0,
        "contracts_in_multi_groups": int(multi_contracts),
    }
