# cython: language_level=3
# cython: boundscheck=False
# cython: wraparound=False
# cython: cdivision=True
# cython: nonecheck=False
# cython: initializedcheck=False
"""Step 7: Early Exercise Boundary Tracking Inside Compiled Loop (Cython).

Implements single-core nogil 3-zone boundary-tracked backward induction for:
  - CRR and CRR + Terminal Black-Scholes (BBS)
  - Cancellation-free Tian (1993) and Tian + BBS
  - Stabilized 3-tier Peizer-Pratt Leisen-Reimer (plain LR, LR + Richardson,
    and LR + BBS ablation)

Audit Fixes applied:
  - A.1: Permanent Cone Exit is gated strictly on (not use_bbs). Under BBS,
    layer N - 1 uses continuous Black-Scholes while steps <= N - 2 use the
    discrete lattice operator, so early exercise can re-enter after an empty
    penultimate exercise set.
  - A.3: Zero C99 max intrinsics; all clamps use NaN-propagating ternaries.
  - A.5: Reuses pp_method2_tail_c and lr_params_c via cimport from
    v06_leisen_reimer_bbs.pxd (and tian_params_c from v05_tian.pxd,
    _bs_from_d1_d2_nogil from v04_crr_bbs.pxd).
  - B.3: Canonical LR + Richardson N_half = ((N - 2) // 2) | 1 with exact
    generalized weights and no-arbitrage lower-bound clamp.
  - C: Chunked re-anchored multiplication (every 64 nodes) for spot tables,
    unit-stride s_base * ratio_pow[k] for Tian/LR and parity-split S_even/S_odd
    for CRR, Py_ssize_t loop counters, and single-allocation batch workspaces.
"""

from libc.math cimport ceil, erfc, exp, expm1, fabs, floor, isfinite, log, sqrt
from libc.stdint cimport SIZE_MAX
from libc.stdlib cimport free, malloc

import numpy as np
cimport numpy as cnp

from v04_crr_bbs cimport _bs_from_d1_d2_nogil
from v05_tian cimport tian_params_c
from v06_leisen_reimer_bbs cimport lr_params_c, pp_method2_tail_c

cdef double _INV_SQRT2 = 0.707106781186547524400844362104849039
cdef Py_ssize_t _STACK_NSTEPS_LIMIT = 1024

cdef enum V07Status:
    V07_OK = 0
    V07_ERR_INVALID_INPUT = -1
    V07_ERR_INVALID_PROB = -2
    V07_ERR_DEGENERATE = -3
    V07_ERR_OVERFLOW = -4

cdef enum V07ModelKind:
    MODEL_CRR = 0
    MODEL_TIAN = 1
    MODEL_LR = 2

ctypedef fused int_cp_t:
    cnp.int8_t
    cnp.int64_t


cdef inline double _max0(double x) noexcept nogil:
    """NaN-propagating max(x, 0.0) using ternary comparison."""
    return 0.0 if x < 0.0 else x


cdef inline double _clamp_lower(double val, double lb) noexcept nogil:
    """NaN-propagating max(val, lb) using ternary comparison."""
    return lb if val < lb else val


cdef double* _alloc_workspace(Py_ssize_t nsteps) except NULL:
    """Allocate a contiguous 3 * (nsteps + 1) double workspace with size_t guards."""
    cdef size_t n_u = <size_t>nsteps + 1
    if n_u > (SIZE_MAX // sizeof(double)) // 3:
        raise MemoryError(f"nsteps={nsteps} is too large to allocate workspace")
    cdef size_t nbytes = (n_u * 3) * sizeof(double)
    cdef double* buf = <double*>malloc(nbytes)
    if buf == NULL:
        raise MemoryError(f"Failed to allocate {nbytes} bytes for v07 workspace")
    return buf


cdef inline double _bs_price_hoisted_c(
    double xi,
    double S,
    double log_s_over_k,
    double disc_q_dt,
    double K_disc_dt,
    double vol_dt,
    double inv_vol_dt,
    double drift_dt,
) noexcept nogil:
    """Hardened 1-step Black-Scholes with OTM erfc + put-call parity."""
    cdef double F_disc, d1, d2, put_val, call_val

    if not isfinite(S):
        if S != S:
            return S
        if S > 0.0:
            return S if xi > 0.0 else 0.0
        return 0.0 if xi > 0.0 else K_disc_dt

    if S <= 0.0:
        return 0.0 if xi > 0.0 else K_disc_dt

    F_disc = S * disc_q_dt
    if vol_dt <= 1e-12:
        return _max0(xi * (F_disc - K_disc_dt))

    d1 = (log_s_over_k + drift_dt) * inv_vol_dt
    d2 = d1 - vol_dt

    if d2 > 12.0:
        if xi > 0.0:
            return _max0(F_disc - K_disc_dt)
        return 0.0
    if d1 < -12.0:
        if xi < 0.0:
            return _max0(K_disc_dt - F_disc)
        return 0.0

    if F_disc >= K_disc_dt:
        put_val = _max0(
            K_disc_dt * 0.5 * erfc(d2 * _INV_SQRT2)
            - F_disc * 0.5 * erfc(d1 * _INV_SQRT2)
        )
        if xi < 0.0:
            return put_val
        return _max0((F_disc - K_disc_dt) + put_val)
    else:
        call_val = _max0(
            F_disc * 0.5 * erfc(-d1 * _INV_SQRT2)
            - K_disc_dt * 0.5 * erfc(-d2 * _INV_SQRT2)
        )
        if xi > 0.0:
            return call_val
        return _max0((K_disc_dt - F_disc) + call_val)


cdef inline bint _is_merton_no_exercise(bint is_call, double r, double q) noexcept nogil:
    """Return True when American early exercise is mathematically never optimal."""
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
    """Check Theorems 1 & 2 preconditions and tiny-rate ULP contiguity guard."""
    if r < 0.0 or q < 0.0:
        return False
    if is_call:
        if q * dt < 1e-12:
            return False
    else:
        if r * dt < 1e-12:
            return False
    if not (d > 0.0 and d < 1.0 and u > 1.0):
        return False
    if not (p > 0.0 and p < 1.0 and qp > 0.0 and qp < 1.0):
        return False
    return True


cdef int _overflow_fallback_call_c(
    double S0,
    double K,
    double r,
    double T,
    double sigma,
    double q,
    Py_ssize_t nsteps,
    bint is_american,
    bint use_bbs,
    double u,
    double d,
    double p,
    double qp,
    double dt,
    double disc,
    double log_S0,
    double log_K,
    double log_u,
    double log_d,
    double* W,
    double* price_out,
) noexcept nogil:
    """Overflow-safe numeraire-scaled Call fallback W[k] = V[k] / S_{n,k}."""
    cdef double w_up = disc * p * u
    cdef double w_dn = disc * qp * d
    cdef double disc_q_dt, vol_dt, inv_vol_dt, drift_dt
    cdef double l0, dl, log_s_over_k, k_over_s, intr_w, w_bs, cont
    cdef Py_ssize_t n_init, start_step, n, k

    if not (isfinite(w_up) and isfinite(w_dn)):
        return V07_ERR_OVERFLOW

    dl = log_u - log_d

    if use_bbs:
        n_init = nsteps - 1
        disc_q_dt = exp(-q * dt)
        vol_dt = sigma * sqrt(dt)
        inv_vol_dt = (1.0 / vol_dt) if vol_dt > 1e-12 else 0.0
        drift_dt = (r - q + 0.5 * sigma * sigma) * dt
        l0 = (log_S0 - log_K) + (<double>n_init) * log_d

        for k in range(n_init + 1):
            log_s_over_k = l0 + (<double>k) * dl
            if log_s_over_k > 650.0:
                w_bs = disc_q_dt
                intr_w = 1.0
            elif log_s_over_k < -650.0:
                w_bs = 0.0
                intr_w = 0.0
            else:
                k_over_s = exp(-log_s_over_k)
                w_bs = _bs_price_hoisted_c(
                    1.0,
                    1.0,
                    log_s_over_k,
                    disc_q_dt,
                    k_over_s * disc,
                    vol_dt,
                    inv_vol_dt,
                    drift_dt,
                )
                intr_w = _max0(1.0 - k_over_s)
            if is_american:
                W[k] = _clamp_lower(w_bs, intr_w)
            else:
                W[k] = w_bs
        start_step = n_init - 1
    else:
        n_init = nsteps
        l0 = (log_S0 - log_K) + (<double>n_init) * log_d
        for k in range(n_init + 1):
            log_s_over_k = l0 + (<double>k) * dl
            if log_s_over_k <= 0.0:
                W[k] = 0.0
            elif log_s_over_k > 650.0:
                W[k] = 1.0
            else:
                W[k] = 1.0 - exp(-log_s_over_k)
        start_step = n_init - 1

    if is_american:
        for n in range(start_step, -1, -1):
            l0 = (log_S0 - log_K) + (<double>n) * log_d
            for k in range(n + 1):
                cont = w_up * W[k + 1] + w_dn * W[k]
                log_s_over_k = l0 + (<double>k) * dl
                if log_s_over_k <= 0.0:
                    W[k] = cont
                elif log_s_over_k > 650.0:
                    W[k] = _clamp_lower(cont, 1.0)
                else:
                    intr_w = 1.0 - exp(-log_s_over_k)
                    W[k] = _clamp_lower(cont, intr_w)
    else:
        for n in range(start_step, -1, -1):
            for k in range(n + 1):
                W[k] = w_up * W[k + 1] + w_dn * W[k]

    price_out[0] = S0 * W[0]
    if not isfinite(price_out[0]):
        return V07_ERR_OVERFLOW
    return V07_OK


cdef int _overflow_fallback_put_c(
    double S0,
    double K,
    double r,
    double T,
    double sigma,
    double q,
    Py_ssize_t nsteps,
    bint is_american,
    bint use_bbs,
    double w_u,
    double w_d,
    double dt,
    double disc,
    double log_S0,
    double log_K,
    double log_u,
    double log_d,
    double* V,
    double* price_out,
) noexcept nogil:
    """Overflow-safe Put fallback using K-scaled log ratios log(S / K)."""
    cdef double disc_q_dt, vol_dt, inv_vol_dt, drift_dt
    cdef double l0, dl, log_s_over_k, s_over_k, intr, v_bs, cont
    cdef Py_ssize_t n_init, start_step, n, k

    dl = log_u - log_d

    if use_bbs:
        n_init = nsteps - 1
        disc_q_dt = exp(-q * dt)
        vol_dt = sigma * sqrt(dt)
        inv_vol_dt = (1.0 / vol_dt) if vol_dt > 1e-12 else 0.0
        drift_dt = (r - q + 0.5 * sigma * sigma) * dt
        l0 = (log_S0 - log_K) + (<double>n_init) * log_d

        for k in range(n_init + 1):
            log_s_over_k = l0 + (<double>k) * dl
            if log_s_over_k > 650.0:
                v_bs = 0.0
                intr = 0.0
            elif log_s_over_k < -650.0:
                v_bs = K * disc
                intr = K
            else:
                s_over_k = exp(log_s_over_k)
                v_bs = K * _bs_price_hoisted_c(
                    -1.0,
                    s_over_k,
                    log_s_over_k,
                    disc_q_dt,
                    disc,
                    vol_dt,
                    inv_vol_dt,
                    drift_dt,
                )
                intr = _max0(K * (1.0 - s_over_k))
            if is_american:
                V[k] = _clamp_lower(v_bs, intr)
            else:
                V[k] = v_bs
        start_step = n_init - 1
    else:
        n_init = nsteps
        l0 = (log_S0 - log_K) + (<double>n_init) * log_d
        for k in range(n_init + 1):
            log_s_over_k = l0 + (<double>k) * dl
            if log_s_over_k >= 0.0:
                V[k] = 0.0
            elif log_s_over_k < -650.0:
                V[k] = K
            else:
                V[k] = K * (1.0 - exp(log_s_over_k))
        start_step = n_init - 1

    if is_american:
        for n in range(start_step, -1, -1):
            l0 = (log_S0 - log_K) + (<double>n) * log_d
            for k in range(n + 1):
                cont = w_u * V[k + 1] + w_d * V[k]
                log_s_over_k = l0 + (<double>k) * dl
                if log_s_over_k >= 0.0:
                    V[k] = cont
                elif log_s_over_k < -650.0:
                    V[k] = _clamp_lower(cont, K)
                else:
                    intr = K * (1.0 - exp(log_s_over_k))
                    V[k] = _clamp_lower(cont, intr)
    else:
        for n in range(start_step, -1, -1):
            for k in range(n + 1):
                V[k] = w_u * V[k + 1] + w_d * V[k]

    price_out[0] = V[0]
    if not isfinite(price_out[0]):
        return V07_ERR_OVERFLOW
    return V07_OK


cdef inline void _fill_crr_spot_tables(
    double S0,
    double u,
    double d,
    double vol_dt,
    Py_ssize_t n_top,
    double* S_even,
    double* S_odd,
) noexcept nogil:
    """Outward parity-split CRR spot fill with 64-node chunked re-anchoring."""
    cdef double cur_up = S0
    cdef double cur_dn = S0
    cdef Py_ssize_t m, idx_up, idx_dn

    if (n_top & 1) == 0:
        S_even[n_top >> 1] = S0
    else:
        S_odd[n_top >> 1] = S0

    for m in range(1, n_top + 1):
        if (m & 63) == 0:
            cur_up = S0 * exp((<double>m) * vol_dt)
            cur_dn = S0 * exp(-(<double>m) * vol_dt)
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
            cur_d = S0 * exp((<double>i) * log_d)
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
    """Initialize CRR-BBS penultimate layer N - 1 and return exact kstar_{N-1}."""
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
    """Initialize Tian/LR BBS penultimate layer N - 1 and return exact kstar_{N-1}."""
    cdef Py_ssize_t nm1 = nsteps - 1
    cdef Py_ssize_t k
    cdef Py_ssize_t kstar = nsteps if is_call else -1
    cdef double xi = 1.0 if is_call else -1.0
    cdef double s_base = d_pow[nm1]
    cdef double disc_q_dt = exp(-q * dt)
    cdef double K_disc_dt = K * disc
    cdef double vol_dt = sigma * sqrt(dt)
    cdef double inv_vol_dt = (1.0 / vol_dt) if vol_dt > 1e-12 else 0.0
    cdef double drift_dt = (r - q + 0.5 * sigma * sigma) * dt
    cdef double l0 = (log_S0 - log_K) + (<double>nm1) * log_d
    cdef double s_node, v_bs, intr

    if not is_american:
        for k in range(nsteps):
            s_node = s_base * ratio_pow[k]
            V[k] = _bs_price_hoisted_c(
                xi, s_node, l0 + (<double>k) * log_ratio,
                disc_q_dt, K_disc_dt, vol_dt, inv_vol_dt, drift_dt
            )
    elif is_call:
        for k in range(nsteps):
            s_node = s_base * ratio_pow[k]
            v_bs = _bs_price_hoisted_c(
                1.0, s_node, l0 + (<double>k) * log_ratio,
                disc_q_dt, K_disc_dt, vol_dt, inv_vol_dt, drift_dt
            )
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
            v_bs = _bs_price_hoisted_c(
                -1.0, s_node, l0 + (<double>k) * log_ratio,
                disc_q_dt, K_disc_dt, vol_dt, inv_vol_dt, drift_dt
            )
            intr = K - s_node
            if intr > v_bs:
                V[k] = intr
                kstar = k
            else:
                V[k] = v_bs

    return kstar


cdef int _price_single_crr_nogil(
    int callput,
    double S0,
    double K,
    double r,
    double T,
    double sigma,
    double q,
    Py_ssize_t nsteps,
    bint is_american,
    bint use_bbs,
    bint use_pruning,
    double* V,
    double* S_even,
    double* S_odd,
    double* out_price,
    double* out_bad_p,
) noexcept nogil:
    """Hot single-contract CRR / CRR+BBS nogil pricing kernel (pruned or unpruned)."""
    cdef bint is_call, eff_american, do_prune
    cdef double dt, vol_dt, u, d, g, p, qp, disc, w_u, w_d
    cdef double log_S0, log_K, cont, intr, v_right, v_left
    cdef double* s_ptr
    cdef Py_ssize_t n_top, step, step2, offset, k, j, kstar, new_kstar, stopped_at

    if not (
        isfinite(S0)
        and isfinite(K)
        and isfinite(r)
        and isfinite(T)
        and isfinite(sigma)
        and isfinite(q)
    ):
        return V07_ERR_INVALID_INPUT
    if S0 <= 0.0 or K <= 0.0 or T < 0.0 or sigma < 0.0:
        return V07_ERR_INVALID_INPUT
    if nsteps < 1 or (use_bbs and nsteps < 2):
        return V07_ERR_INVALID_INPUT

    is_call = callput >= 0

    if T == 0.0:
        intr = (S0 - K) if is_call else (K - S0)
        out_price[0] = _max0(intr)
        return V07_OK

    if sigma <= 0.0:
        return V07_ERR_INVALID_INPUT

    dt = T / (<double>nsteps)
    vol_dt = sigma * sqrt(dt)
    u = exp(vol_dt)
    if not isfinite(u):
        return V07_ERR_OVERFLOW
    d = 1.0 / u
    if not (u > d):
        return V07_ERR_INVALID_INPUT

    g = expm1((r - q) * dt) + 1.0
    if not isfinite(g):
        return V07_ERR_OVERFLOW
    p = (g - d) / (u - d)
    if not (p > 0.0 and p < 1.0):
        out_bad_p[0] = p
        return V07_ERR_INVALID_PROB
    qp = 1.0 - p

    disc = exp(-r * dt)
    w_u = disc * p
    w_d = disc * qp
    if not (isfinite(disc) and isfinite(w_u) and isfinite(w_d)):
        return V07_ERR_OVERFLOW

    log_S0 = log(S0)
    log_K = log(K)
    if not (isfinite(log_S0) and isfinite(log_K)):
        return V07_ERR_INVALID_INPUT

    # Merton pure-European shortcut when pruning is active.
    eff_american = is_american
    if is_american and use_pruning and _is_merton_no_exercise(is_call, r, q):
        eff_american = False

    n_top = (nsteps - 1) if use_bbs else nsteps

    # Overflow pre-check before building spot tables (Audit Fix / Section 4.6).
    if (<double>n_top) * vol_dt + fabs(log_S0) >= 650.0:
        if is_call:
            return _overflow_fallback_call_c(
                S0, K, r, T, sigma, q, nsteps, eff_american, use_bbs,
                u, d, p, qp, dt, disc, log_S0, log_K, vol_dt, -vol_dt, V, out_price
            )
        else:
            return _overflow_fallback_put_c(
                S0, K, r, T, sigma, q, nsteps, eff_american, use_bbs,
                w_u, w_d, dt, disc, log_S0, log_K, vol_dt, -vol_dt, V, out_price
            )

    _fill_crr_spot_tables(S0, u, d, vol_dt, n_top, S_even, S_odd)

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
        if not isfinite(V[0]):
            return V07_ERR_OVERFLOW
        out_price[0] = V[0]
        return V07_OK

    do_prune = use_pruning and _can_prune_american(is_call, r, q, dt, u, d, p, qp)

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
                    V[k] = intr if intr > cont else cont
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
                    V[k] = intr if intr > cont else cont
                step -= 1

        if not isfinite(V[0]):
            return V07_ERR_OVERFLOW
        out_price[0] = V[0]
        return V07_OK

    # --- Pruned American 3-Zone Path ---
    if use_bbs:
        kstar = _init_crr_bbs_layer_nm1(
            is_call, True, K, r, q, sigma, dt, disc, vol_dt,
            log_S0, log_K, nsteps, S_even, V
        )
    else:
        # Fill maturity layer N and establish exact kstar_{N-1}.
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

    # Backward induction steps N - 2 down to 0.
    if not is_call:
        # Algorithm A: American Put
        if not use_bbs:
            for step in range(nsteps - 2, -1, -1):
                if kstar < 0:
                    # Permanent cone exit (valid ONLY when not use_bbs; Audit Fix A.1).
                    for step2 in range(step, -1, -1):
                        for j in range(step2 + 1):
                            V[j] = w_u * V[j + 1] + w_d * V[j]
                    break
                offset = n_top - step
                if (offset & 1) == 0:
                    s_ptr = S_even + (offset >> 1)
                else:
                    s_ptr = S_odd + (offset >> 1)

                if kstar >= 1:
                    V[kstar - 1] = K - s_ptr[kstar - 1]
                new_kstar = kstar - 1

                k = kstar
                while k <= step:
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
        else:
            # BBS American Put: NEVER trigger Permanent Cone Exit (Audit Fix A.1).
            for step in range(nsteps - 2, -1, -1):
                offset = n_top - step
                if (offset & 1) == 0:
                    s_ptr = S_even + (offset >> 1)
                else:
                    s_ptr = S_odd + (offset >> 1)

                if kstar >= 1:
                    V[kstar - 1] = K - s_ptr[kstar - 1]
                new_kstar = (kstar - 1) if kstar >= 0 else -1

                k = kstar if kstar >= 0 else 0
                while k <= step:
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
    else:
        # Algorithm B: American Call (scalar-carry safe in-place)
        if not use_bbs:
            for step in range(nsteps - 2, -1, -1):
                if kstar > step + 1:
                    # Permanent cone exit (valid ONLY when not use_bbs; Audit Fix A.1).
                    for step2 in range(step, -1, -1):
                        for j in range(step2 + 1):
                            V[j] = w_u * V[j + 1] + w_d * V[j]
                    break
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
        else:
            # BBS American Call: NEVER trigger Permanent Cone Exit (Audit Fix A.1).
            for step in range(nsteps - 2, -1, -1):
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

    if not isfinite(V[0]):
        return V07_ERR_OVERFLOW
    out_price[0] = V[0]
    return V07_OK


cdef int _price_single_general_nogil(
    int model_kind,
    int callput,
    double S0,
    double K,
    double r,
    double T,
    double sigma,
    double q,
    Py_ssize_t nsteps,
    bint is_american,
    bint use_bbs,
    bint use_pruning,
    double* V,
    double* d_pow,
    double* ratio_pow,
    double* out_price,
) noexcept nogil:
    """Hot single-contract Tian / LR (plain or BBS) nogil pricing kernel."""
    cdef int p_status
    cdef bint is_call, eff_american, do_prune, use_tables
    cdef double dt, u, d, p, qp, disc, w_u, w_d
    cdef double log_S0, log_K, log_u, log_d, log_ratio, abs_lu, abs_ld, max_abs_log
    cdef double s_base, cont, intr, v_right, v_left
    cdef Py_ssize_t n_top, step, step2, k, j, kstar, new_kstar, stopped_at

    if not (
        isfinite(S0)
        and isfinite(K)
        and isfinite(r)
        and isfinite(T)
        and isfinite(sigma)
        and isfinite(q)
    ):
        return V07_ERR_INVALID_INPUT
    if S0 <= 0.0 or K <= 0.0 or T < 0.0 or sigma < 0.0:
        return V07_ERR_INVALID_INPUT
    if model_kind == MODEL_TIAN:
        if nsteps < 1 or (use_bbs and nsteps < 2):
            return V07_ERR_INVALID_INPUT
    else:
        if nsteps < 1 or (nsteps & 1) == 0 or (use_bbs and nsteps < 3):
            return V07_ERR_INVALID_INPUT

    is_call = callput >= 0

    if T == 0.0:
        intr = (S0 - K) if is_call else (K - S0)
        out_price[0] = _max0(intr)
        return V07_OK

    if sigma <= 0.0:
        return V07_ERR_INVALID_INPUT

    dt = T / (<double>nsteps)
    if model_kind == MODEL_TIAN:
        p_status = tian_params_c(r, q, sigma, dt, &u, &d, &p)
        if p_status != 0:
            return V07_ERR_INVALID_INPUT if p_status == 1 else V07_ERR_DEGENERATE
        qp = 1.0 - p
    else:
        p_status = lr_params_c(S0, K, r, q, sigma, T, <int>nsteps, &u, &d, &p, &qp)
        if p_status != 0:
            return V07_ERR_INVALID_INPUT if p_status == 1 else V07_ERR_DEGENERATE

    disc = exp(-r * dt)
    w_u = disc * p
    w_d = disc * qp
    if not (isfinite(disc) and isfinite(w_u) and isfinite(w_d)):
        return V07_ERR_OVERFLOW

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
        return V07_ERR_OVERFLOW

    # Merton pure-European shortcut when pruning is active.
    eff_american = is_american
    if is_american and use_pruning and _is_merton_no_exercise(is_call, r, q):
        eff_american = False

    abs_lu = fabs(log_u)
    abs_ld = fabs(log_d)
    max_abs_log = abs_lu if abs_lu > abs_ld else abs_ld
    use_tables = (
        ((<double>nsteps) * max_abs_log + fabs(log_S0) < 650.0)
        and ((<double>nsteps) * fabs(log_ratio) < 650.0)
    )

    if not use_tables:
        if is_call:
            return _overflow_fallback_call_c(
                S0, K, r, T, sigma, q, nsteps, eff_american, use_bbs,
                u, d, p, qp, dt, disc, log_S0, log_K, log_u, log_d, V, out_price
            )
        else:
            return _overflow_fallback_put_c(
                S0, K, r, T, sigma, q, nsteps, eff_american, use_bbs,
                w_u, w_d, dt, disc, log_S0, log_K, log_u, log_d, V, out_price
            )

    n_top = (nsteps - 1) if use_bbs else nsteps
    _fill_general_spot_tables(S0, u, d, log_d, log_ratio, n_top, d_pow, ratio_pow)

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
        if not isfinite(V[0]):
            return V07_ERR_OVERFLOW
        out_price[0] = V[0]
        return V07_OK

    do_prune = use_pruning and _can_prune_american(is_call, r, q, dt, u, d, p, qp)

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
                    V[k] = intr if intr > cont else cont
                step -= 1
        else:
            while step >= 0:
                s_base = d_pow[step]
                for k in range(step + 1):
                    cont = w_u * V[k + 1] + w_d * V[k]
                    intr = K - s_base * ratio_pow[k]
                    V[k] = intr if intr > cont else cont
                step -= 1

        if not isfinite(V[0]):
            return V07_ERR_OVERFLOW
        out_price[0] = V[0]
        return V07_OK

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
        # Algorithm A: American Put
        if not use_bbs:
            for step in range(nsteps - 2, -1, -1):
                if kstar < 0:
                    # Permanent cone exit (valid ONLY when not use_bbs; Audit Fix A.1).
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
            # BBS American Put: NEVER trigger Permanent Cone Exit (Audit Fix A.1).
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
        # Algorithm B: American Call (scalar-carry safe in-place)
        if not use_bbs:
            for step in range(nsteps - 2, -1, -1):
                if kstar > step + 1:
                    # Permanent cone exit (valid ONLY when not use_bbs; Audit Fix A.1).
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
            # BBS American Call: NEVER trigger Permanent Cone Exit (Audit Fix A.1).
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

    if not isfinite(V[0]):
        return V07_ERR_OVERFLOW
    out_price[0] = V[0]
    return V07_OK


cdef inline int _price_single_lr_richardson_nogil(
    int callput,
    double S0,
    double K,
    double r,
    double T,
    double sigma,
    double q,
    Py_ssize_t nsteps,
    Py_ssize_t n_half,
    bint is_american,
    bint use_pruning,
    double* V,
    double* d_pow,
    double* ratio_pow,
    double* out_price,
) noexcept nogil:
    """Two-point generalized Richardson extrapolation on plain LR (Audit Fix B.3)."""
    cdef double v_n = 0.0
    cdef double v_h = 0.0
    cdef double n_d = <double>nsteps
    cdef double nh_d = <double>n_half
    cdef double n2, nh2, raw, lb, xi, intr
    cdef bint is_call, eff_american
    cdef int status

    if not (
        isfinite(S0)
        and isfinite(K)
        and isfinite(r)
        and isfinite(T)
        and isfinite(sigma)
        and isfinite(q)
    ):
        return V07_ERR_INVALID_INPUT
    if S0 <= 0.0 or K <= 0.0 or T < 0.0 or sigma < 0.0:
        return V07_ERR_INVALID_INPUT
    if nsteps < 3 or (nsteps & 1) == 0:
        return V07_ERR_INVALID_INPUT

    is_call = callput >= 0
    xi = 1.0 if is_call else -1.0
    if T == 0.0:
        intr = xi * (S0 - K)
        out_price[0] = _max0(intr)
        return V07_OK
    if sigma <= 0.0:
        return V07_ERR_INVALID_INPUT

    status = _price_single_general_nogil(
        MODEL_LR, callput, S0, K, r, T, sigma, q,
        nsteps, is_american, False, use_pruning,
        V, d_pow, ratio_pow, &v_n
    )
    if status != V07_OK:
        return status

    status = _price_single_general_nogil(
        MODEL_LR, callput, S0, K, r, T, sigma, q,
        n_half, is_american, False, use_pruning,
        V, d_pow, ratio_pow, &v_h
    )
    if status != V07_OK:
        return status

    eff_american = is_american and (not _is_merton_no_exercise(is_call, r, q))
    if eff_american:
        raw = (n_d * v_n - nh_d * v_h) / (n_d - nh_d)
        lb = _max0(xi * (S0 - K))
        out_price[0] = _clamp_lower(raw, lb)
    else:
        n2 = n_d * n_d
        nh2 = nh_d * nh_d
        raw = (n2 * v_n - nh2 * v_h) / (n2 - nh2)
        out_price[0] = _max0(raw)

    if not isfinite(out_price[0]):
        return V07_ERR_OVERFLOW
    return V07_OK


# =============================================================================
# Validation, Error Reporting, and Batch Array Helpers
# =============================================================================

cdef bint _parse_exercise(str exercise) except -1:
    if exercise == "american":
        return True
    if exercise == "european":
        return False
    raise ValueError(f"exercise must be 'american' or 'european', got {exercise!r}")


cdef Py_ssize_t _validate_nsteps_crr_or_tian(int nsteps, bint use_bbs) except -1:
    if nsteps < 1:
        raise ValueError(f"nsteps must be >= 1, got {nsteps}")
    if use_bbs and nsteps < 2:
        raise ValueError(f"use_bbs=True requires nsteps >= 2, got {nsteps}")
    return <Py_ssize_t>nsteps


cdef Py_ssize_t _validate_nsteps_lr(int nsteps, bint force_odd, int min_odd) except -1:
    if nsteps < 1:
        raise ValueError(f"nsteps must be >= 1, got {nsteps}")
    if (nsteps & 1) == 0:
        if force_odd:
            nsteps += 1
        else:
            raise ValueError(
                f"Leisen-Reimer requires an odd nsteps >= {min_odd}, got even {nsteps} "
                "(pass force_odd=True to bump even nsteps to nsteps + 1)"
            )
    if nsteps < min_odd:
        raise ValueError(f"nsteps must be an odd integer >= {min_odd}, got {nsteps}")
    return <Py_ssize_t>nsteps


cdef void _raise_status_error(
    int status,
    str model_label,
    Py_ssize_t idx,
    double bad_p,
    Py_ssize_t nsteps,
    double S0,
    double K,
    double r,
    double T,
    double sigma,
    double q,
) except *:
    prefix = f"at index {idx}: " if idx >= 0 else ""
    if status == V07_ERR_INVALID_PROB:
        raise ValueError(
            f"{prefix}{model_label} risk-neutral probability p={bad_p} outside (0, 1) "
            f"for nsteps={nsteps} (S0={S0}, K={K}, r={r}, T={T}, sigma={sigma}, q={q})"
        )
    if status == V07_ERR_OVERFLOW:
        raise ValueError(
            f"{prefix}{model_label} numerical overflow "
            f"(S0={S0}, K={K}, r={r}, T={T}, sigma={sigma}, q={q}, nsteps={nsteps})"
        )
    if status == V07_ERR_DEGENERATE:
        raise ValueError(
            f"{prefix}{model_label} degenerate tree parameters "
            f"(S0={S0}, K={K}, r={r}, T={T}, sigma={sigma}, q={q}, nsteps={nsteps})"
        )
    raise ValueError(
        f"{prefix}{model_label} invalid input parameters "
        f"(S0={S0}, K={K}, r={r}, T={T}, sigma={sigma}, q={q}, nsteps={nsteps})"
    )


cdef tuple _prepare_batch_arrays(callput, S, K, r, T, sigma, q):
    cp_raw = np.asarray(callput)
    cdef bint is_int8 = (cp_raw.dtype == np.int8)
    if is_int8:
        cp_arr = np.ascontiguousarray(cp_raw, dtype=np.int8)
    else:
        cp_arr = np.ascontiguousarray(cp_raw, dtype=np.int64)

    S_arr = np.ascontiguousarray(S, dtype=np.float64)
    K_arr = np.ascontiguousarray(K, dtype=np.float64)
    r_arr = np.ascontiguousarray(r, dtype=np.float64)
    T_arr = np.ascontiguousarray(T, dtype=np.float64)
    sigma_arr = np.ascontiguousarray(sigma, dtype=np.float64)
    q_arr = np.ascontiguousarray(q, dtype=np.float64)

    if (
        cp_arr.ndim != 1
        or S_arr.ndim != 1
        or K_arr.ndim != 1
        or r_arr.ndim != 1
        or T_arr.ndim != 1
        or sigma_arr.ndim != 1
        or q_arr.ndim != 1
    ):
        raise ValueError("All batch input arrays must be 1D")

    cdef Py_ssize_t n_opts = S_arr.shape[0]
    if (
        cp_arr.shape[0] != n_opts
        or K_arr.shape[0] != n_opts
        or r_arr.shape[0] != n_opts
        or T_arr.shape[0] != n_opts
        or sigma_arr.shape[0] != n_opts
        or q_arr.shape[0] != n_opts
    ):
        raise ValueError("All batch input arrays must have identical length")

    return (is_int8, cp_arr, S_arr, K_arr, r_arr, T_arr, sigma_arr, q_arr)


# =============================================================================
# Typed Batch Runners (Single GIL Release, Zero Per-Option Allocations)
# =============================================================================

cdef cnp.ndarray[cnp.float64_t, ndim=1] _run_batch_crr_typed(
    const int_cp_t[::1] callput,
    const double[::1] S,
    const double[::1] K,
    const double[::1] r,
    const double[::1] T,
    const double[::1] sigma,
    const double[::1] q,
    Py_ssize_t nsteps,
    bint is_american,
    bint use_bbs,
    bint use_pruning,
):
    cdef Py_ssize_t n_opts = S.shape[0]
    cdef cnp.ndarray[cnp.float64_t, ndim=1] out = np.empty(n_opts, dtype=np.float64)
    cdef double[::1] out_view = out
    cdef Py_ssize_t stride = nsteps + 1
    cdef double* buf = _alloc_workspace(nsteps)
    cdef double* V_buf = buf
    cdef double* S_even_buf = buf + stride
    cdef double* S_odd_buf = buf + 2 * stride
    cdef Py_ssize_t i
    cdef int status = V07_OK
    cdef int err_code = V07_OK
    cdef Py_ssize_t err_idx = -1
    cdef double last_p = 0.0
    cdef double err_p = 0.0
    cdef double price = 0.0

    try:
        with nogil:
            for i in range(n_opts):
                status = _price_single_crr_nogil(
                    <int>callput[i], S[i], K[i], r[i], T[i], sigma[i], q[i],
                    nsteps, is_american, use_bbs, use_pruning,
                    V_buf, S_even_buf, S_odd_buf, &price, &last_p
                )
                if status != V07_OK:
                    err_code = status
                    err_idx = i
                    err_p = last_p
                    break
                out_view[i] = price
    finally:
        free(buf)

    if err_code != V07_OK:
        _raise_status_error(
            err_code, "CRR+BBS" if use_bbs else "CRR", err_idx, err_p, nsteps,
            S[err_idx], K[err_idx], r[err_idx], T[err_idx], sigma[err_idx], q[err_idx]
        )
    return out


cdef cnp.ndarray[cnp.float64_t, ndim=1] _run_batch_general_typed(
    int model_kind,
    const int_cp_t[::1] callput,
    const double[::1] S,
    const double[::1] K,
    const double[::1] r,
    const double[::1] T,
    const double[::1] sigma,
    const double[::1] q,
    Py_ssize_t nsteps,
    bint is_american,
    bint use_bbs,
    bint use_richardson,
    bint use_pruning,
):
    cdef Py_ssize_t n_opts = S.shape[0]
    cdef cnp.ndarray[cnp.float64_t, ndim=1] out = np.empty(n_opts, dtype=np.float64)
    cdef double[::1] out_view = out
    cdef Py_ssize_t stride = nsteps + 1
    cdef Py_ssize_t n_half = (((nsteps - 2) // 2) | 1) if use_richardson else 1
    cdef double* buf = _alloc_workspace(nsteps)
    cdef double* V_buf = buf
    cdef double* d_pow_buf = buf + stride
    cdef double* ratio_pow_buf = buf + 2 * stride
    cdef Py_ssize_t i
    cdef int status = V07_OK
    cdef int err_code = V07_OK
    cdef Py_ssize_t err_idx = -1
    cdef double price = 0.0

    try:
        with nogil:
            if use_richardson:
                for i in range(n_opts):
                    status = _price_single_lr_richardson_nogil(
                        <int>callput[i], S[i], K[i], r[i], T[i], sigma[i], q[i],
                        nsteps, n_half, is_american, use_pruning,
                        V_buf, d_pow_buf, ratio_pow_buf, &price
                    )
                    if status != V07_OK:
                        err_code = status
                        err_idx = i
                        break
                    out_view[i] = price
            else:
                for i in range(n_opts):
                    status = _price_single_general_nogil(
                        model_kind, <int>callput[i], S[i], K[i], r[i], T[i], sigma[i], q[i],
                        nsteps, is_american, use_bbs, use_pruning,
                        V_buf, d_pow_buf, ratio_pow_buf, &price
                    )
                    if status != V07_OK:
                        err_code = status
                        err_idx = i
                        break
                    out_view[i] = price
    finally:
        free(buf)

    if err_code != V07_OK:
        if model_kind == MODEL_TIAN:
            label = "Tian+BBS" if use_bbs else "Tian"
        elif use_richardson:
            label = "LR+Richardson"
        elif use_bbs:
            label = "LR+BBS"
        else:
            label = "LR"
        _raise_status_error(
            err_code, label, err_idx, 0.0, nsteps,
            S[err_idx], K[err_idx], r[err_idx], T[err_idx], sigma[err_idx], q[err_idx]
        )
    return out


# =============================================================================
# Public Scalar APIs
# =============================================================================

def price_crr_pruned(
    int callput,
    double S0,
    double K,
    double r,
    double time,
    double vola,
    double divrate=0.0,
    double borrow_cost=0.0,
    int nsteps=100,
    str exercise="american",
    bint use_pruning=True,
):
    """Price a single option with boundary-pruned CRR."""
    cdef Py_ssize_t n_steps = _validate_nsteps_crr_or_tian(nsteps, False)
    cdef bint is_american = _parse_exercise(exercise)
    if not (isfinite(divrate) and isfinite(borrow_cost)):
        raise ValueError("divrate and borrow_cost must be finite")
    cdef double q = divrate + borrow_cost

    cdef double stack_buf[3075]
    cdef double* buf = NULL
    cdef double* V_buf
    cdef double* S_even_buf
    cdef double* S_odd_buf
    cdef Py_ssize_t stride = n_steps + 1
    cdef double out_price = 0.0
    cdef double bad_p = 0.0
    cdef int status = V07_OK

    if n_steps <= _STACK_NSTEPS_LIMIT:
        V_buf = stack_buf
        S_even_buf = stack_buf + stride
        S_odd_buf = stack_buf + 2 * stride
        with nogil:
            status = _price_single_crr_nogil(
                callput, S0, K, r, time, vola, q,
                n_steps, is_american, False, use_pruning,
                V_buf, S_even_buf, S_odd_buf, &out_price, &bad_p
            )
    else:
        buf = _alloc_workspace(n_steps)
        try:
            V_buf = buf
            S_even_buf = buf + stride
            S_odd_buf = buf + 2 * stride
            with nogil:
                status = _price_single_crr_nogil(
                    callput, S0, K, r, time, vola, q,
                    n_steps, is_american, False, use_pruning,
                    V_buf, S_even_buf, S_odd_buf, &out_price, &bad_p
                )
        finally:
            free(buf)

    if status != V07_OK:
        _raise_status_error(status, "CRR", -1, bad_p, n_steps, S0, K, r, time, vola, q)
    return out_price


def price_crr_bbs_pruned(
    int callput,
    double S0,
    double K,
    double r,
    double time,
    double vola,
    double divrate=0.0,
    double borrow_cost=0.0,
    int nsteps=100,
    str exercise="american",
    bint use_pruning=True,
):
    """Price a single option with boundary-pruned CRR + BBS."""
    cdef Py_ssize_t n_steps = _validate_nsteps_crr_or_tian(nsteps, True)
    cdef bint is_american = _parse_exercise(exercise)
    if not (isfinite(divrate) and isfinite(borrow_cost)):
        raise ValueError("divrate and borrow_cost must be finite")
    cdef double q = divrate + borrow_cost

    cdef double stack_buf[3075]
    cdef double* buf = NULL
    cdef double* V_buf
    cdef double* S_even_buf
    cdef double* S_odd_buf
    cdef Py_ssize_t stride = n_steps + 1
    cdef double out_price = 0.0
    cdef double bad_p = 0.0
    cdef int status = V07_OK

    if n_steps <= _STACK_NSTEPS_LIMIT:
        V_buf = stack_buf
        S_even_buf = stack_buf + stride
        S_odd_buf = stack_buf + 2 * stride
        with nogil:
            status = _price_single_crr_nogil(
                callput, S0, K, r, time, vola, q,
                n_steps, is_american, True, use_pruning,
                V_buf, S_even_buf, S_odd_buf, &out_price, &bad_p
            )
    else:
        buf = _alloc_workspace(n_steps)
        try:
            V_buf = buf
            S_even_buf = buf + stride
            S_odd_buf = buf + 2 * stride
            with nogil:
                status = _price_single_crr_nogil(
                    callput, S0, K, r, time, vola, q,
                    n_steps, is_american, True, use_pruning,
                    V_buf, S_even_buf, S_odd_buf, &out_price, &bad_p
                )
        finally:
            free(buf)

    if status != V07_OK:
        _raise_status_error(status, "CRR+BBS", -1, bad_p, n_steps, S0, K, r, time, vola, q)
    return out_price


def price_tian_pruned(
    int callput,
    double S0,
    double K,
    double r,
    double time,
    double vola,
    double divrate=0.0,
    double borrow_cost=0.0,
    int nsteps=100,
    str exercise="american",
    bint use_bbs=False,
    bint use_pruning=True,
):
    """Price a single option with boundary-pruned Tian (plain or BBS)."""
    cdef Py_ssize_t n_steps = _validate_nsteps_crr_or_tian(nsteps, use_bbs)
    cdef bint is_american = _parse_exercise(exercise)
    if not (isfinite(divrate) and isfinite(borrow_cost)):
        raise ValueError("divrate and borrow_cost must be finite")
    cdef double q = divrate + borrow_cost

    cdef double stack_buf[3075]
    cdef double* buf = NULL
    cdef double* V_buf
    cdef double* d_pow_buf
    cdef double* ratio_pow_buf
    cdef Py_ssize_t stride = n_steps + 1
    cdef double out_price = 0.0
    cdef int status = V07_OK

    if n_steps <= _STACK_NSTEPS_LIMIT:
        V_buf = stack_buf
        d_pow_buf = stack_buf + stride
        ratio_pow_buf = stack_buf + 2 * stride
        with nogil:
            status = _price_single_general_nogil(
                MODEL_TIAN, callput, S0, K, r, time, vola, q,
                n_steps, is_american, use_bbs, use_pruning,
                V_buf, d_pow_buf, ratio_pow_buf, &out_price
            )
    else:
        buf = _alloc_workspace(n_steps)
        try:
            V_buf = buf
            d_pow_buf = buf + stride
            ratio_pow_buf = buf + 2 * stride
            with nogil:
                status = _price_single_general_nogil(
                    MODEL_TIAN, callput, S0, K, r, time, vola, q,
                    n_steps, is_american, use_bbs, use_pruning,
                    V_buf, d_pow_buf, ratio_pow_buf, &out_price
                )
        finally:
            free(buf)

    if status != V07_OK:
        _raise_status_error(
            status, "Tian+BBS" if use_bbs else "Tian", -1, 0.0,
            n_steps, S0, K, r, time, vola, q
        )
    return out_price


def price_lr_pruned(
    int callput,
    double S0,
    double K,
    double r,
    double time,
    double vola,
    double divrate=0.0,
    double borrow_cost=0.0,
    int nsteps=101,
    str exercise="american",
    bint use_bbs=False,
    bint force_odd=False,
    bint use_pruning=True,
):
    """Price a single option with boundary-pruned Leisen-Reimer (plain or BBS)."""
    cdef int min_odd = 3 if use_bbs else 1
    cdef Py_ssize_t n_steps = _validate_nsteps_lr(nsteps, force_odd, min_odd)
    cdef bint is_american = _parse_exercise(exercise)
    if not (isfinite(divrate) and isfinite(borrow_cost)):
        raise ValueError("divrate and borrow_cost must be finite")
    cdef double q = divrate + borrow_cost

    cdef double stack_buf[3075]
    cdef double* buf = NULL
    cdef double* V_buf
    cdef double* d_pow_buf
    cdef double* ratio_pow_buf
    cdef Py_ssize_t stride = n_steps + 1
    cdef double out_price = 0.0
    cdef int status = V07_OK

    if n_steps <= _STACK_NSTEPS_LIMIT:
        V_buf = stack_buf
        d_pow_buf = stack_buf + stride
        ratio_pow_buf = stack_buf + 2 * stride
        with nogil:
            status = _price_single_general_nogil(
                MODEL_LR, callput, S0, K, r, time, vola, q,
                n_steps, is_american, use_bbs, use_pruning,
                V_buf, d_pow_buf, ratio_pow_buf, &out_price
            )
    else:
        buf = _alloc_workspace(n_steps)
        try:
            V_buf = buf
            d_pow_buf = buf + stride
            ratio_pow_buf = buf + 2 * stride
            with nogil:
                status = _price_single_general_nogil(
                    MODEL_LR, callput, S0, K, r, time, vola, q,
                    n_steps, is_american, use_bbs, use_pruning,
                    V_buf, d_pow_buf, ratio_pow_buf, &out_price
                )
        finally:
            free(buf)

    if status != V07_OK:
        _raise_status_error(
            status, "LR+BBS" if use_bbs else "LR", -1, 0.0,
            n_steps, S0, K, r, time, vola, q
        )
    return out_price


def price_lr_richardson_pruned(
    int callput,
    double S0,
    double K,
    double r,
    double time,
    double vola,
    double divrate=0.0,
    double borrow_cost=0.0,
    int nsteps=101,
    str exercise="american",
    bint force_odd=False,
    bint use_pruning=True,
):
    """Price a single option with boundary-pruned LR + Richardson extrapolation."""
    cdef Py_ssize_t n_steps = _validate_nsteps_lr(nsteps, force_odd, 3)
    cdef Py_ssize_t n_half = ((n_steps - 2) // 2) | 1
    cdef bint is_american = _parse_exercise(exercise)
    if not (isfinite(divrate) and isfinite(borrow_cost)):
        raise ValueError("divrate and borrow_cost must be finite")
    cdef double q = divrate + borrow_cost

    cdef double stack_buf[3075]
    cdef double* buf = NULL
    cdef double* V_buf
    cdef double* d_pow_buf
    cdef double* ratio_pow_buf
    cdef Py_ssize_t stride = n_steps + 1
    cdef double out_price = 0.0
    cdef int status = V07_OK

    if n_steps <= _STACK_NSTEPS_LIMIT:
        V_buf = stack_buf
        d_pow_buf = stack_buf + stride
        ratio_pow_buf = stack_buf + 2 * stride
        with nogil:
            status = _price_single_lr_richardson_nogil(
                callput, S0, K, r, time, vola, q,
                n_steps, n_half, is_american, use_pruning,
                V_buf, d_pow_buf, ratio_pow_buf, &out_price
            )
    else:
        buf = _alloc_workspace(n_steps)
        try:
            V_buf = buf
            d_pow_buf = buf + stride
            ratio_pow_buf = buf + 2 * stride
            with nogil:
                status = _price_single_lr_richardson_nogil(
                    callput, S0, K, r, time, vola, q,
                    n_steps, n_half, is_american, use_pruning,
                    V_buf, d_pow_buf, ratio_pow_buf, &out_price
                )
        finally:
            free(buf)

    if status != V07_OK:
        _raise_status_error(
            status, "LR+Richardson", -1, 0.0,
            n_steps, S0, K, r, time, vola, q
        )
    return out_price


def price_lr_bbs_pruned(
    int callput,
    double S0,
    double K,
    double r,
    double time,
    double vola,
    double divrate=0.0,
    double borrow_cost=0.0,
    int nsteps=101,
    str exercise="american",
    bint force_odd=False,
    bint use_pruning=True,
):
    """Convenience ablation wrapper calling price_lr_pruned(..., use_bbs=True)."""
    return price_lr_pruned(
        callput, S0, K, r, time, vola,
        divrate=divrate, borrow_cost=borrow_cost,
        nsteps=nsteps, exercise=exercise, use_bbs=True,
        force_odd=force_odd, use_pruning=use_pruning,
    )


# =============================================================================
# Public Batch APIs and Unified Dispatcher
# =============================================================================

def price_batch_crr_pruned(
    callput,
    S,
    K,
    r,
    T,
    sigma,
    q,
    int nsteps=100,
    str exercise="american",
    bint use_pruning=True,
):
    """Batch-price options with boundary-pruned CRR in a single nogil loop."""
    cdef Py_ssize_t n_steps = _validate_nsteps_crr_or_tian(nsteps, False)
    cdef bint is_american = _parse_exercise(exercise)
    is_int8, cp_arr, S_arr, K_arr, r_arr, T_arr, sigma_arr, q_arr = _prepare_batch_arrays(
        callput, S, K, r, T, sigma, q
    )
    if S_arr.shape[0] == 0:
        return np.empty(0, dtype=np.float64)
    if is_int8:
        return _run_batch_crr_typed[cnp.int8_t](
            cp_arr, S_arr, K_arr, r_arr, T_arr, sigma_arr, q_arr,
            n_steps, is_american, False, use_pruning
        )
    return _run_batch_crr_typed[cnp.int64_t](
        cp_arr, S_arr, K_arr, r_arr, T_arr, sigma_arr, q_arr,
        n_steps, is_american, False, use_pruning
    )


def price_batch_crr_bbs_pruned(
    callput,
    S,
    K,
    r,
    T,
    sigma,
    q,
    int nsteps=100,
    str exercise="american",
    bint use_pruning=True,
):
    """Batch-price options with boundary-pruned CRR + BBS in a single nogil loop."""
    cdef Py_ssize_t n_steps = _validate_nsteps_crr_or_tian(nsteps, True)
    cdef bint is_american = _parse_exercise(exercise)
    is_int8, cp_arr, S_arr, K_arr, r_arr, T_arr, sigma_arr, q_arr = _prepare_batch_arrays(
        callput, S, K, r, T, sigma, q
    )
    if S_arr.shape[0] == 0:
        return np.empty(0, dtype=np.float64)
    if is_int8:
        return _run_batch_crr_typed[cnp.int8_t](
            cp_arr, S_arr, K_arr, r_arr, T_arr, sigma_arr, q_arr,
            n_steps, is_american, True, use_pruning
        )
    return _run_batch_crr_typed[cnp.int64_t](
        cp_arr, S_arr, K_arr, r_arr, T_arr, sigma_arr, q_arr,
        n_steps, is_american, True, use_pruning
    )


def price_batch_tian_pruned(
    callput,
    S,
    K,
    r,
    T,
    sigma,
    q,
    int nsteps=100,
    str exercise="american",
    bint use_bbs=False,
    bint use_pruning=True,
):
    """Batch-price options with boundary-pruned Tian (plain or BBS)."""
    cdef Py_ssize_t n_steps = _validate_nsteps_crr_or_tian(nsteps, use_bbs)
    cdef bint is_american = _parse_exercise(exercise)
    is_int8, cp_arr, S_arr, K_arr, r_arr, T_arr, sigma_arr, q_arr = _prepare_batch_arrays(
        callput, S, K, r, T, sigma, q
    )
    if S_arr.shape[0] == 0:
        return np.empty(0, dtype=np.float64)
    if is_int8:
        return _run_batch_general_typed[cnp.int8_t](
            MODEL_TIAN, cp_arr, S_arr, K_arr, r_arr, T_arr, sigma_arr, q_arr,
            n_steps, is_american, use_bbs, False, use_pruning
        )
    return _run_batch_general_typed[cnp.int64_t](
        MODEL_TIAN, cp_arr, S_arr, K_arr, r_arr, T_arr, sigma_arr, q_arr,
        n_steps, is_american, use_bbs, False, use_pruning
    )


def price_batch_lr_pruned(
    callput,
    S,
    K,
    r,
    T,
    sigma,
    q,
    int nsteps=101,
    str exercise="american",
    bint use_bbs=False,
    bint force_odd=False,
    bint use_pruning=True,
):
    """Batch-price options with boundary-pruned Leisen-Reimer (plain or BBS)."""
    cdef int min_odd = 3 if use_bbs else 1
    cdef Py_ssize_t n_steps = _validate_nsteps_lr(nsteps, force_odd, min_odd)
    cdef bint is_american = _parse_exercise(exercise)
    is_int8, cp_arr, S_arr, K_arr, r_arr, T_arr, sigma_arr, q_arr = _prepare_batch_arrays(
        callput, S, K, r, T, sigma, q
    )
    if S_arr.shape[0] == 0:
        return np.empty(0, dtype=np.float64)
    if is_int8:
        return _run_batch_general_typed[cnp.int8_t](
            MODEL_LR, cp_arr, S_arr, K_arr, r_arr, T_arr, sigma_arr, q_arr,
            n_steps, is_american, use_bbs, False, use_pruning
        )
    return _run_batch_general_typed[cnp.int64_t](
        MODEL_LR, cp_arr, S_arr, K_arr, r_arr, T_arr, sigma_arr, q_arr,
        n_steps, is_american, use_bbs, False, use_pruning
    )


def price_batch_lr_richardson_pruned(
    callput,
    S,
    K,
    r,
    T,
    sigma,
    q,
    int nsteps=101,
    str exercise="american",
    bint force_odd=False,
    bint use_pruning=True,
):
    """Batch-price options with boundary-pruned LR + Richardson extrapolation."""
    cdef Py_ssize_t n_steps = _validate_nsteps_lr(nsteps, force_odd, 3)
    cdef bint is_american = _parse_exercise(exercise)
    is_int8, cp_arr, S_arr, K_arr, r_arr, T_arr, sigma_arr, q_arr = _prepare_batch_arrays(
        callput, S, K, r, T, sigma, q
    )
    if S_arr.shape[0] == 0:
        return np.empty(0, dtype=np.float64)
    if is_int8:
        return _run_batch_general_typed[cnp.int8_t](
            MODEL_LR, cp_arr, S_arr, K_arr, r_arr, T_arr, sigma_arr, q_arr,
            n_steps, is_american, False, True, use_pruning
        )
    return _run_batch_general_typed[cnp.int64_t](
        MODEL_LR, cp_arr, S_arr, K_arr, r_arr, T_arr, sigma_arr, q_arr,
        n_steps, is_american, False, True, use_pruning
    )


def price_batch_lr_bbs_pruned(
    callput,
    S,
    K,
    r,
    T,
    sigma,
    q,
    int nsteps=101,
    str exercise="american",
    bint force_odd=False,
    bint use_pruning=True,
):
    """Batch-price options with boundary-pruned LR + BBS (ablation)."""
    return price_batch_lr_pruned(
        callput, S, K, r, T, sigma, q,
        nsteps=nsteps, exercise=exercise, use_bbs=True,
        force_odd=force_odd, use_pruning=use_pruning,
    )


def price_batch_pruned(
    callput,
    S,
    K,
    r,
    T,
    sigma,
    q,
    int nsteps=101,
    str model="lr",
    str exercise="american",
    bint force_odd=False,
    bint use_pruning=True,
):
    """Unified dispatcher supporting crr, crr_bbs, tian, tian_bbs, lr, lr_richardson, lr_bbs."""
    if model == "crr":
        return price_batch_crr_pruned(
            callput, S, K, r, T, sigma, q,
            nsteps=nsteps, exercise=exercise, use_pruning=use_pruning,
        )
    if model == "crr_bbs":
        return price_batch_crr_bbs_pruned(
            callput, S, K, r, T, sigma, q,
            nsteps=nsteps, exercise=exercise, use_pruning=use_pruning,
        )
    if model == "tian":
        return price_batch_tian_pruned(
            callput, S, K, r, T, sigma, q,
            nsteps=nsteps, exercise=exercise, use_bbs=False, use_pruning=use_pruning,
        )
    if model == "tian_bbs":
        return price_batch_tian_pruned(
            callput, S, K, r, T, sigma, q,
            nsteps=nsteps, exercise=exercise, use_bbs=True, use_pruning=use_pruning,
        )
    if model == "lr":
        return price_batch_lr_pruned(
            callput, S, K, r, T, sigma, q,
            nsteps=nsteps, exercise=exercise, use_bbs=False,
            force_odd=force_odd, use_pruning=use_pruning,
        )
    if model == "lr_richardson":
        return price_batch_lr_richardson_pruned(
            callput, S, K, r, T, sigma, q,
            nsteps=nsteps, exercise=exercise,
            force_odd=force_odd, use_pruning=use_pruning,
        )
    if model == "lr_bbs":
        return price_batch_lr_bbs_pruned(
            callput, S, K, r, T, sigma, q,
            nsteps=nsteps, exercise=exercise,
            force_odd=force_odd, use_pruning=use_pruning,
        )
    raise ValueError(
        f"Unsupported model {model!r}. Choose from 'crr', 'crr_bbs', 'tian', "
        "'tian_bbs', 'lr', 'lr_richardson', 'lr_bbs'."
    )


# =============================================================================
# Non-Hot Diagnostics: Boundary Curve Extraction and Pruning Telemetry
# =============================================================================

cdef inline void _record_boundary_point(
    bint is_call,
    double K,
    Py_ssize_t step,
    Py_ssize_t kstar,
    const double* s_ptr,
    double s_base,
    const double* ratio_pow,
    bint is_crr,
    cnp.int32_t* k_star_out,
    double* s_low_out,
    double* s_high_out,
    double* s_mid_out,
    double nan_val,
) noexcept nogil:
    """Record k_star and bracket (S_low, S_high, S_mid) at step n."""
    cdef double s_lo, s_hi, s_mid
    if not is_call:
        if 0 <= kstar <= step:
            k_star_out[step] = <cnp.int32_t>kstar
            s_lo = s_ptr[kstar] if is_crr else (s_base * ratio_pow[kstar])
            s_low_out[step] = s_lo
            if kstar < step:
                s_hi = s_ptr[kstar + 1] if is_crr else (s_base * ratio_pow[kstar + 1])
                s_high_out[step] = s_hi
                s_mid = 0.5 * (s_lo + s_hi)
                if s_mid > K:
                    s_mid = K
                s_mid_out[step] = s_mid
            else:
                s_high_out[step] = nan_val
                s_mid_out[step] = nan_val
        else:
            k_star_out[step] = -1
            s_low_out[step] = nan_val
            s_high_out[step] = nan_val
            s_mid_out[step] = nan_val
    else:
        if 0 <= kstar <= step:
            k_star_out[step] = <cnp.int32_t>kstar
            s_hi = s_ptr[kstar] if is_crr else (s_base * ratio_pow[kstar])
            s_high_out[step] = s_hi
            if kstar > 0:
                s_lo = s_ptr[kstar - 1] if is_crr else (s_base * ratio_pow[kstar - 1])
                s_low_out[step] = s_lo
                s_mid = 0.5 * (s_lo + s_hi)
                if s_mid < K:
                    s_mid = K
                s_mid_out[step] = s_mid
            else:
                s_low_out[step] = nan_val
                s_mid_out[step] = nan_val
        else:
            k_star_out[step] = <cnp.int32_t>(step + 1)
            s_low_out[step] = nan_val
            s_high_out[step] = nan_val
            s_mid_out[step] = nan_val


def extract_exercise_boundary(
    int callput,
    double S0,
    double K,
    double r,
    double time,
    double vola,
    double divrate=0.0,
    double borrow_cost=0.0,
    int nsteps=200,
    str model="crr",
    bint use_bbs=False,
    bint force_odd=False,
):
    """Extract the American early-exercise boundary S*(t_n) across steps 0..N-1."""
    cdef int model_kind
    cdef Py_ssize_t n_steps
    if model == "crr":
        model_kind = MODEL_CRR
        n_steps = _validate_nsteps_crr_or_tian(nsteps, use_bbs)
    elif model == "tian":
        model_kind = MODEL_TIAN
        n_steps = _validate_nsteps_crr_or_tian(nsteps, use_bbs)
    elif model == "lr":
        model_kind = MODEL_LR
        n_steps = _validate_nsteps_lr(nsteps, force_odd, 3 if use_bbs else 1)
    else:
        raise ValueError(
            f"Unsupported model {model!r}. Choose from 'crr', 'tian', 'lr'."
        )

    if not (
        isfinite(S0)
        and isfinite(K)
        and isfinite(r)
        and isfinite(time)
        and isfinite(vola)
        and isfinite(divrate)
        and isfinite(borrow_cost)
    ):
        raise ValueError("All numeric inputs must be finite")
    if S0 <= 0.0 or K <= 0.0 or time < 0.0 or vola < 0.0:
        raise ValueError("Invalid domain: require S0 > 0, K > 0, time >= 0, vola >= 0")

    cdef double q = divrate + borrow_cost
    cdef bint is_call = callput >= 0
    cdef double nan_val = float("nan")

    cdef cnp.ndarray[cnp.float64_t, ndim=1] time_arr = np.empty(n_steps, dtype=np.float64)
    cdef cnp.ndarray[cnp.float64_t, ndim=1] tau_arr = np.empty(n_steps, dtype=np.float64)
    cdef cnp.ndarray[cnp.int32_t, ndim=1] k_star_arr = np.empty(n_steps, dtype=np.int32)
    cdef cnp.ndarray[cnp.float64_t, ndim=1] s_low_arr = np.full(n_steps, nan_val, dtype=np.float64)
    cdef cnp.ndarray[cnp.float64_t, ndim=1] s_high_arr = np.full(n_steps, nan_val, dtype=np.float64)
    cdef cnp.ndarray[cnp.float64_t, ndim=1] s_mid_arr = np.full(n_steps, nan_val, dtype=np.float64)

    cdef double[::1] time_view = time_arr
    cdef double[::1] tau_view = tau_arr
    cdef cnp.int32_t[::1] kstar_view = k_star_arr
    cdef double[::1] s_low_view = s_low_arr
    cdef double[::1] s_high_view = s_high_arr
    cdef double[::1] s_mid_view = s_mid_arr

    cdef Py_ssize_t n
    if time == 0.0:
        for n in range(n_steps):
            time_view[n] = 0.0
            tau_view[n] = 0.0
            kstar_view[n] = <cnp.int32_t>(n + 1) if is_call else -1
        return {
            "price": float(_max0((S0 - K) if is_call else (K - S0))),
            "time": time_arr,
            "time_to_expiry": tau_arr,
            "k_star": k_star_arr,
            "S_star_low": s_low_arr,
            "S_star_high": s_high_arr,
            "S_star_mid": s_mid_arr,
        }

    if vola <= 0.0:
        raise ValueError("vola must be > 0 when time > 0")

    cdef double dt = time / (<double>n_steps)
    for n in range(n_steps):
        time_view[n] = (<double>n) * dt
        tau_view[n] = time - time_view[n]

    cdef double vol_dt = 0.0
    cdef double u, d, g, p, qp, disc, w_u, w_d
    cdef double log_S0 = log(S0)
    cdef double log_K = log(K)
    cdef double log_u, log_d, log_ratio, abs_lu, abs_ld, max_abs_log
    cdef int p_status
    cdef bint is_crr = (model_kind == MODEL_CRR)

    if is_crr:
        vol_dt = vola * sqrt(dt)
        u = exp(vol_dt)
        if not isfinite(u):
            raise ValueError("CRR overflow in u")
        d = 1.0 / u
        g = expm1((r - q) * dt) + 1.0
        p = (g - d) / (u - d)
        if not (p > 0.0 and p < 1.0):
            raise ValueError(f"CRR probability p={p} outside (0, 1)")
        qp = 1.0 - p
        log_u = vol_dt
        log_d = -vol_dt
    elif model_kind == MODEL_TIAN:
        p_status = tian_params_c(r, q, vola, dt, &u, &d, &p)
        if p_status != 0:
            raise ValueError(f"Tian parameter computation failed (status={p_status})")
        qp = 1.0 - p
        log_u = log(u)
        log_d = log(d)
    else:
        p_status = lr_params_c(S0, K, r, q, vola, time, <int>n_steps, &u, &d, &p, &qp)
        if p_status != 0:
            raise ValueError(f"LR parameter computation failed (status={p_status})")
        log_u = log(u)
        log_d = log(d)

    disc = exp(-r * dt)
    w_u = disc * p
    w_d = disc * qp
    log_ratio = log_u - log_d
    if not (isfinite(disc) and isfinite(w_u) and isfinite(w_d)):
        raise ValueError("Numerical overflow in discount weights")

    abs_lu = fabs(log_u)
    abs_ld = fabs(log_d)
    max_abs_log = abs_lu if abs_lu > abs_ld else abs_ld
    cdef Py_ssize_t n_top = (n_steps - 1) if use_bbs else n_steps
    if (
        ((<double>n_steps) * max_abs_log + fabs(log_S0) >= 650.0)
        or ((<double>n_steps) * fabs(log_ratio) >= 650.0)
    ):
        raise ValueError("Tree spot range exceeds float64 table limit for boundary extraction")

    cdef Py_ssize_t stride = n_steps + 1
    cdef double* buf = _alloc_workspace(n_steps)
    cdef double* V = buf
    cdef double* A = buf + stride
    cdef double* B = buf + 2 * stride
    cdef double* s_ptr = NULL
    cdef double s_base = 0.0
    cdef double cont, intr, v_right, v_left, price_val
    cdef Py_ssize_t step, step2, offset, k, j, kstar, new_kstar, stopped_at
    cdef bint merton_no_ex = _is_merton_no_exercise(is_call, r, q)
    cdef bint do_prune = (not merton_no_ex) and _can_prune_american(
        is_call, r, q, dt, u, d, p, qp
    )

    try:
        with nogil:
            if is_crr:
                _fill_crr_spot_tables(S0, u, d, vol_dt, n_top, A, B)
            else:
                _fill_general_spot_tables(S0, u, d, log_d, log_ratio, n_top, A, B)

            if merton_no_ex:
                # Pure European path: no node exercises at any step.
                if use_bbs:
                    if is_crr:
                        _init_crr_bbs_layer_nm1(
                            is_call, False, K, r, q, vola, dt, disc, vol_dt,
                            log_S0, log_K, n_steps, A, V
                        )
                    else:
                        _init_general_bbs_layer_nm1(
                            is_call, False, K, r, q, vola, dt, disc,
                            log_S0, log_K, log_d, log_ratio, n_steps, A, B, V
                        )
                    for step in range(n_steps - 2, -1, -1):
                        for j in range(step + 1):
                            V[j] = w_u * V[j + 1] + w_d * V[j]
                else:
                    if is_crr:
                        for k in range(n_steps + 1):
                            V[k] = _max0((A[k] - K) if is_call else (K - A[k]))
                    else:
                        s_base = A[n_steps]
                        for k in range(n_steps + 1):
                            V[k] = _max0(
                                (s_base * B[k] - K) if is_call else (K - s_base * B[k])
                            )
                    for step in range(n_steps - 1, -1, -1):
                        for j in range(step + 1):
                            V[j] = w_u * V[j + 1] + w_d * V[j]
                for step in range(n_steps):
                    kstar_view[step] = <cnp.int32_t>(step + 1) if is_call else -1
            elif not do_prune:
                # Unpruned fallback with boundary recording.
                if use_bbs:
                    if is_crr:
                        kstar = _init_crr_bbs_layer_nm1(
                            is_call, True, K, r, q, vola, dt, disc, vol_dt,
                            log_S0, log_K, n_steps, A, V
                        )
                        s_ptr = A
                    else:
                        kstar = _init_general_bbs_layer_nm1(
                            is_call, True, K, r, q, vola, dt, disc,
                            log_S0, log_K, log_d, log_ratio, n_steps, A, B, V
                        )
                        s_base = A[n_steps - 1]
                    _record_boundary_point(
                        is_call, K, n_steps - 1, kstar, s_ptr, s_base, B, is_crr,
                        &kstar_view[0], &s_low_view[0], &s_high_view[0], &s_mid_view[0], nan_val
                    )
                    step = n_steps - 2
                else:
                    if is_crr:
                        for k in range(n_steps + 1):
                            V[k] = _max0((A[k] - K) if is_call else (K - A[k]))
                    else:
                        s_base = A[n_steps]
                        for k in range(n_steps + 1):
                            V[k] = _max0(
                                (s_base * B[k] - K) if is_call else (K - s_base * B[k])
                            )
                    step = n_steps - 1

                while step >= 0:
                    if is_crr:
                        offset = n_top - step
                        s_ptr = (A + (offset >> 1)) if (offset & 1) == 0 else (B + (offset >> 1))
                    else:
                        s_base = A[step]
                    if is_call:
                        kstar = step + 1
                        for k in range(step + 1):
                            cont = w_u * V[k + 1] + w_d * V[k]
                            intr = (s_ptr[k] - K) if is_crr else (s_base * B[k] - K)
                            if intr > cont:
                                V[k] = intr
                                if kstar == step + 1:
                                    kstar = k
                            else:
                                V[k] = cont
                    else:
                        kstar = -1
                        for k in range(step + 1):
                            cont = w_u * V[k + 1] + w_d * V[k]
                            intr = (K - s_ptr[k]) if is_crr else (K - s_base * B[k])
                            if intr > cont:
                                V[k] = intr
                                kstar = k
                            else:
                                V[k] = cont
                    _record_boundary_point(
                        is_call, K, step, kstar, s_ptr, s_base, B, is_crr,
                        &kstar_view[0], &s_low_view[0], &s_high_view[0], &s_mid_view[0], nan_val
                    )
                    step -= 1
            else:
                # Pruned 3-zone path with exact boundary recording.
                if use_bbs:
                    if is_crr:
                        kstar = _init_crr_bbs_layer_nm1(
                            is_call, True, K, r, q, vola, dt, disc, vol_dt,
                            log_S0, log_K, n_steps, A, V
                        )
                        s_ptr = A
                    else:
                        kstar = _init_general_bbs_layer_nm1(
                            is_call, True, K, r, q, vola, dt, disc,
                            log_S0, log_K, log_d, log_ratio, n_steps, A, B, V
                        )
                        s_base = A[n_steps - 1]
                else:
                    step = n_steps - 1
                    if is_crr:
                        for k in range(n_steps + 1):
                            V[k] = _max0((A[k] - K) if is_call else (K - A[k]))
                        offset = n_top - step
                        s_ptr = (A + (offset >> 1)) if (offset & 1) == 0 else (B + (offset >> 1))
                    else:
                        s_base = A[n_steps]
                        for k in range(n_steps + 1):
                            V[k] = _max0(
                                (s_base * B[k] - K) if is_call else (K - s_base * B[k])
                            )
                        s_base = A[step]
                    if is_call:
                        kstar = n_steps
                        for k in range(step + 1):
                            cont = w_u * V[k + 1] + w_d * V[k]
                            intr = (s_ptr[k] - K) if is_crr else (s_base * B[k] - K)
                            if intr > cont:
                                V[k] = intr
                                if kstar == n_steps:
                                    kstar = k
                            else:
                                V[k] = cont
                    else:
                        kstar = -1
                        for k in range(step + 1):
                            cont = w_u * V[k + 1] + w_d * V[k]
                            intr = (K - s_ptr[k]) if is_crr else (K - s_base * B[k])
                            if intr > cont:
                                V[k] = intr
                                kstar = k
                            else:
                                V[k] = cont

                _record_boundary_point(
                    is_call, K, n_steps - 1, kstar, s_ptr, s_base, B, is_crr,
                    &kstar_view[0], &s_low_view[0], &s_high_view[0], &s_mid_view[0], nan_val
                )

                for step in range(n_steps - 2, -1, -1):
                    if not is_call:
                        if kstar < 0 and not use_bbs:
                            for step2 in range(step, -1, -1):
                                for j in range(step2 + 1):
                                    V[j] = w_u * V[j + 1] + w_d * V[j]
                                kstar_view[step2] = -1
                            break
                        if is_crr:
                            offset = n_top - step
                            s_ptr = (A + (offset >> 1)) if (offset & 1) == 0 else (B + (offset >> 1))
                        else:
                            s_base = A[step]

                        if kstar >= 1:
                            V[kstar - 1] = (
                                (K - s_ptr[kstar - 1])
                                if is_crr
                                else (K - s_base * B[kstar - 1])
                            )
                        new_kstar = (kstar - 1) if kstar >= 0 else -1

                        k = kstar if kstar >= 0 else 0
                        while k <= step:
                            cont = w_u * V[k + 1] + w_d * V[k]
                            intr = (K - s_ptr[k]) if is_crr else (K - s_base * B[k])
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
                        if kstar > step + 1 and not use_bbs:
                            for step2 in range(step, -1, -1):
                                for j in range(step2 + 1):
                                    V[j] = w_u * V[j + 1] + w_d * V[j]
                                kstar_view[step2] = <cnp.int32_t>(step2 + 1)
                            break
                        if is_crr:
                            offset = n_top - step
                            s_ptr = (A + (offset >> 1)) if (offset & 1) == 0 else (B + (offset >> 1))
                        else:
                            s_base = A[step]

                        k = (kstar - 1) if kstar <= step else step
                        new_kstar = kstar if kstar <= step else (step + 1)
                        v_right = V[k + 1]
                        if kstar <= step:
                            V[kstar] = (
                                (s_ptr[kstar] - K)
                                if is_crr
                                else (s_base * B[kstar] - K)
                            )

                        stopped_at = -1
                        v_left = 0.0
                        while k >= 0:
                            v_left = V[k]
                            cont = w_u * v_right + w_d * v_left
                            intr = (s_ptr[k] - K) if is_crr else (s_base * B[k] - K)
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

                    _record_boundary_point(
                        is_call, K, step, kstar, s_ptr, s_base, B, is_crr,
                        &kstar_view[0], &s_low_view[0], &s_high_view[0], &s_mid_view[0], nan_val
                    )

            price_val = V[0]
    finally:
        free(buf)

    return {
        "price": float(price_val),
        "time": time_arr,
        "time_to_expiry": tau_arr,
        "k_star": k_star_arr,
        "S_star_low": s_low_arr,
        "S_star_high": s_high_arr,
        "S_star_mid": s_mid_arr,
    }


cdef int _stats_single_nogil(
    int model_kind,
    int callput,
    double S0,
    double K,
    double r,
    double T,
    double sigma,
    double q,
    Py_ssize_t nsteps,
    bint use_bbs,
    double* V,
    double* A,
    double* B,
    long long* total_nodes_out,
    long long* cont_evals_out,
    long long* intr_evals_out,
    long long* deep_ex_skipped_out,
    long long* euro_tail_nodes_out,
    long long* fallback_count_out,
    double* out_bad_p,
) noexcept nogil:
    """Collect exact Section 2.5 pruning telemetry counters for one American contract."""
    cdef int p_status
    cdef bint is_call = callput >= 0
    cdef bint is_crr = (model_kind == MODEL_CRR)
    cdef bint merton_no_ex, do_prune, use_tables
    cdef double dt, vol_dt, u, d, g, p, qp, disc, w_u, w_d
    cdef double log_S0, log_K, log_u, log_d, log_ratio, abs_lu, abs_ld, max_abs_log
    cdef double s_base = 0.0
    cdef double* s_ptr = NULL
    cdef double cont, intr, v_right, v_left, dummy_price
    cdef Py_ssize_t n_top, step, step2, offset, k, j, kstar, new_kstar, stopped_at
    cdef long long opt_nodes

    if not (
        isfinite(S0)
        and isfinite(K)
        and isfinite(r)
        and isfinite(T)
        and isfinite(sigma)
        and isfinite(q)
    ):
        return V07_ERR_INVALID_INPUT
    if S0 <= 0.0 or K <= 0.0 or T < 0.0 or sigma < 0.0:
        return V07_ERR_INVALID_INPUT

    if T == 0.0:
        return V07_OK
    if sigma <= 0.0:
        return V07_ERR_INVALID_INPUT

    opt_nodes = (
        (<long long>(nsteps - 1)) * (<long long>nsteps) // 2
        if use_bbs
        else (<long long>nsteps) * (<long long>(nsteps + 1)) // 2
    )
    total_nodes_out[0] += opt_nodes

    dt = T / (<double>nsteps)
    vol_dt = sigma * sqrt(dt)

    if is_crr:
        u = exp(vol_dt)
        if not isfinite(u):
            return V07_ERR_OVERFLOW
        d = 1.0 / u
        g = expm1((r - q) * dt) + 1.0
        if not isfinite(g):
            return V07_ERR_OVERFLOW
        p = (g - d) / (u - d)
        if not (p > 0.0 and p < 1.0):
            out_bad_p[0] = p
            return V07_ERR_INVALID_PROB
        qp = 1.0 - p
        log_u = vol_dt
        log_d = -vol_dt
    elif model_kind == MODEL_TIAN:
        p_status = tian_params_c(r, q, sigma, dt, &u, &d, &p)
        if p_status != 0:
            return V07_ERR_INVALID_INPUT if p_status == 1 else V07_ERR_DEGENERATE
        qp = 1.0 - p
        log_u = log(u)
        log_d = log(d)
    else:
        p_status = lr_params_c(S0, K, r, q, sigma, T, <int>nsteps, &u, &d, &p, &qp)
        if p_status != 0:
            return V07_ERR_INVALID_INPUT if p_status == 1 else V07_ERR_DEGENERATE
        log_u = log(u)
        log_d = log(d)

    disc = exp(-r * dt)
    w_u = disc * p
    w_d = disc * qp
    log_S0 = log(S0)
    log_K = log(K)
    log_ratio = log_u - log_d
    if not (isfinite(disc) and isfinite(w_u) and isfinite(w_d)):
        return V07_ERR_OVERFLOW

    merton_no_ex = _is_merton_no_exercise(is_call, r, q)
    if merton_no_ex:
        cont_evals_out[0] += opt_nodes
        euro_tail_nodes_out[0] += opt_nodes
        return V07_OK

    n_top = (nsteps - 1) if use_bbs else nsteps
    abs_lu = fabs(log_u)
    abs_ld = fabs(log_d)
    max_abs_log = abs_lu if abs_lu > abs_ld else abs_ld
    if is_crr:
        use_tables = ((<double>n_top) * vol_dt + fabs(log_S0) < 650.0)
    else:
        use_tables = (
            ((<double>nsteps) * max_abs_log + fabs(log_S0) < 650.0)
            and ((<double>nsteps) * fabs(log_ratio) < 650.0)
        )

    do_prune = use_tables and _can_prune_american(is_call, r, q, dt, u, d, p, qp)
    if not do_prune:
        fallback_count_out[0] += 1
        cont_evals_out[0] += opt_nodes
        intr_evals_out[0] += opt_nodes
        return V07_OK

    if is_crr:
        _fill_crr_spot_tables(S0, u, d, vol_dt, n_top, A, B)
    else:
        _fill_general_spot_tables(S0, u, d, log_d, log_ratio, n_top, A, B)

    if use_bbs:
        if is_crr:
            kstar = _init_crr_bbs_layer_nm1(
                is_call, True, K, r, q, sigma, dt, disc, vol_dt,
                log_S0, log_K, nsteps, A, V
            )
        else:
            kstar = _init_general_bbs_layer_nm1(
                is_call, True, K, r, q, sigma, dt, disc,
                log_S0, log_K, log_d, log_ratio, nsteps, A, B, V
            )
    else:
        step = nsteps - 1
        if is_crr:
            for k in range(nsteps + 1):
                V[k] = _max0((A[k] - K) if is_call else (K - A[k]))
            offset = n_top - step
            s_ptr = (A + (offset >> 1)) if (offset & 1) == 0 else (B + (offset >> 1))
        else:
            s_base = A[nsteps]
            for k in range(nsteps + 1):
                V[k] = _max0((s_base * B[k] - K) if is_call else (K - s_base * B[k]))
            s_base = A[step]

        if is_call:
            kstar = nsteps
            for k in range(step + 1):
                cont = w_u * V[k + 1] + w_d * V[k]
                intr = (s_ptr[k] - K) if is_crr else (s_base * B[k] - K)
                if intr > cont:
                    V[k] = intr
                    if kstar == nsteps:
                        kstar = k
                else:
                    V[k] = cont
        else:
            kstar = -1
            for k in range(step + 1):
                cont = w_u * V[k + 1] + w_d * V[k]
                intr = (K - s_ptr[k]) if is_crr else (K - s_base * B[k])
                if intr > cont:
                    V[k] = intr
                    kstar = k
                else:
                    V[k] = cont
        cont_evals_out[0] += <long long>(step + 1)
        intr_evals_out[0] += <long long>(step + 1)

    for step in range(nsteps - 2, -1, -1):
        if not is_call:
            if kstar < 0 and not use_bbs:
                for step2 in range(step, -1, -1):
                    cont_evals_out[0] += <long long>(step2 + 1)
                    euro_tail_nodes_out[0] += <long long>(step2 + 1)
                break
            if is_crr:
                offset = n_top - step
                s_ptr = (A + (offset >> 1)) if (offset & 1) == 0 else (B + (offset >> 1))
            else:
                s_base = A[step]

            if kstar >= 1:
                V[kstar - 1] = (
                    (K - s_ptr[kstar - 1]) if is_crr else (K - s_base * B[kstar - 1])
                )
                deep_ex_skipped_out[0] += <long long>kstar
            new_kstar = (kstar - 1) if kstar >= 0 else -1

            k = kstar if kstar >= 0 else 0
            while k <= step:
                cont = w_u * V[k + 1] + w_d * V[k]
                intr = (K - s_ptr[k]) if is_crr else (K - s_base * B[k])
                cont_evals_out[0] += 1
                intr_evals_out[0] += 1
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
            cont_evals_out[0] += <long long>(step + 1 - k)
            kstar = new_kstar
        else:
            if kstar > step + 1 and not use_bbs:
                for step2 in range(step, -1, -1):
                    cont_evals_out[0] += <long long>(step2 + 1)
                    euro_tail_nodes_out[0] += <long long>(step2 + 1)
                break
            if is_crr:
                offset = n_top - step
                s_ptr = (A + (offset >> 1)) if (offset & 1) == 0 else (B + (offset >> 1))
            else:
                s_base = A[step]

            k = (kstar - 1) if kstar <= step else step
            new_kstar = kstar if kstar <= step else (step + 1)
            v_right = V[k + 1]
            if kstar <= step:
                V[kstar] = (s_ptr[kstar] - K) if is_crr else (s_base * B[kstar] - K)
                deep_ex_skipped_out[0] += <long long>(step - kstar + 1)

            stopped_at = -1
            v_left = 0.0
            while k >= 0:
                v_left = V[k]
                cont = w_u * v_right + w_d * v_left
                intr = (s_ptr[k] - K) if is_crr else (s_base * B[k] - K)
                cont_evals_out[0] += 1
                intr_evals_out[0] += 1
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
                cont_evals_out[0] += <long long>stopped_at

            kstar = new_kstar

    return V07_OK


cdef dict _run_batch_stats_typed(
    int model_kind,
    str model_label,
    const int_cp_t[::1] callput,
    const double[::1] S,
    const double[::1] K,
    const double[::1] r,
    const double[::1] T,
    const double[::1] sigma,
    const double[::1] q,
    Py_ssize_t nsteps,
    bint use_bbs,
):
    cdef Py_ssize_t n_opts = S.shape[0]
    cdef Py_ssize_t stride = nsteps + 1
    cdef double* buf = _alloc_workspace(nsteps)
    cdef double* V_buf = buf
    cdef double* A_buf = buf + stride
    cdef double* B_buf = buf + 2 * stride
    cdef Py_ssize_t i
    cdef int status = V07_OK
    cdef int err_code = V07_OK
    cdef Py_ssize_t err_idx = -1
    cdef double last_p = 0.0
    cdef double err_p = 0.0

    cdef long long total_nodes = 0
    cdef long long cont_evals = 0
    cdef long long intr_evals = 0
    cdef long long deep_ex_skipped = 0
    cdef long long euro_tail_nodes = 0
    cdef long long fallback_count = 0

    try:
        with nogil:
            for i in range(n_opts):
                status = _stats_single_nogil(
                    model_kind, <int>callput[i],
                    S[i], K[i], r[i], T[i], sigma[i], q[i],
                    nsteps, use_bbs, V_buf, A_buf, B_buf,
                    &total_nodes, &cont_evals, &intr_evals,
                    &deep_ex_skipped, &euro_tail_nodes, &fallback_count,
                    &last_p,
                )
                if status != V07_OK:
                    err_code = status
                    err_idx = i
                    err_p = last_p
                    break
    finally:
        free(buf)

    if err_code != V07_OK:
        _raise_status_error(
            err_code, model_label, err_idx, err_p, nsteps,
            S[err_idx], K[err_idx], r[err_idx], T[err_idx], sigma[err_idx], q[err_idx]
        )

    cdef double cont_skip_pct = (
        100.0 * (<double>deep_ex_skipped) / (<double>total_nodes)
        if total_nodes > 0
        else 0.0
    )
    cdef double intr_skip_pct = (
        100.0 * (<double>(total_nodes - intr_evals)) / (<double>total_nodes)
        if total_nodes > 0
        else 0.0
    )
    return {
        "total_nodes": int(total_nodes),
        "cont_evals": int(cont_evals),
        "intr_evals": int(intr_evals),
        "deep_ex_skipped": int(deep_ex_skipped),
        "euro_tail_nodes": int(euro_tail_nodes),
        "cont_skip_pct": float(cont_skip_pct),
        "intr_skip_pct": float(intr_skip_pct),
        "unpruned_fallback_count": int(fallback_count),
    }


def batch_pruning_stats(
    callput,
    S,
    K,
    r,
    T,
    sigma,
    q,
    int nsteps=101,
    str model="crr",
    bint use_bbs=False,
    bint force_odd=False,
):
    """Compute exact node-level pruning telemetry counters over a batch."""
    cdef int model_kind
    cdef Py_ssize_t n_steps
    if model == "crr":
        model_kind = MODEL_CRR
        n_steps = _validate_nsteps_crr_or_tian(nsteps, use_bbs)
    elif model == "tian":
        model_kind = MODEL_TIAN
        n_steps = _validate_nsteps_crr_or_tian(nsteps, use_bbs)
    elif model == "lr":
        model_kind = MODEL_LR
        n_steps = _validate_nsteps_lr(nsteps, force_odd, 3 if use_bbs else 1)
    else:
        raise ValueError(
            f"Unsupported model {model!r}. Choose from 'crr', 'tian', 'lr'."
        )

    is_int8, cp_arr, S_arr, K_arr, r_arr, T_arr, sigma_arr, q_arr = _prepare_batch_arrays(
        callput, S, K, r, T, sigma, q
    )
    if S_arr.shape[0] == 0:
        return {
            "total_nodes": 0,
            "cont_evals": 0,
            "intr_evals": 0,
            "deep_ex_skipped": 0,
            "euro_tail_nodes": 0,
            "cont_skip_pct": 0.0,
            "intr_skip_pct": 0.0,
            "unpruned_fallback_count": 0,
        }

    label = f"{model.upper()}+BBS" if use_bbs else model.upper()
    if is_int8:
        return _run_batch_stats_typed[cnp.int8_t](
            model_kind, label, cp_arr, S_arr, K_arr, r_arr, T_arr, sigma_arr, q_arr,
            n_steps, use_bbs
        )
    return _run_batch_stats_typed[cnp.int64_t](
        model_kind, label, cp_arr, S_arr, K_arr, r_arr, T_arr, sigma_arr, q_arr,
        n_steps, use_bbs
    )
