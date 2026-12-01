# cython: language_level=3
# cython: boundscheck=False
# cython: wraparound=False
# cython: cdivision=True
# cython: nonecheck=False
# cython: initializedcheck=False
"""Compiled Cython module for Tian (1993) third-moment-matching binomial tree.

Supports both plain Tian and Tian + Terminal Black-Scholes (Tian + BBS) for
American and European calls and puts, with scalar and contiguous NumPy batch
APIs and C-level nogil kernels exported via v05_tian.pxd.
"""

from libc.math cimport erfc, exp, expm1, fabs, isfinite, log, sqrt
from libc.stdlib cimport free, malloc

import numpy as np
cimport numpy as cnp

cdef double INV_SQRT2 = 0.707106781186547524400844362104849039

ctypedef fused int_cp_t:
    cnp.int8_t
    cnp.int64_t


cdef inline double _max0(double x) noexcept nogil:
    """NaN-propagating max(x, 0.0) without C99 fmax."""
    return 0.0 if x < 0.0 else x


cdef inline double _max2(double val, double lb) noexcept nogil:
    """NaN-propagating lower-bound clamp max(val, lb) without C99 fmax."""
    return lb if val < lb else val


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
    """Hardened 1-step Black-Scholes using pre-hoisted loop invariants.

    Uses OTM-leg erfc + put-call parity branching strictly on F_disc >= K_disc
    (never on d1 >= 0) to prevent catastrophic cancellation when
    0 <= d1 < 0.5 * sigma * sqrt(dt).
    """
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
            K_disc_dt * 0.5 * erfc(d2 * INV_SQRT2)
            - F_disc * 0.5 * erfc(d1 * INV_SQRT2)
        )
        if xi < 0.0:
            return put_val
        return _max0((F_disc - K_disc_dt) + put_val)
    else:
        call_val = _max0(
            F_disc * 0.5 * erfc(-d1 * INV_SQRT2)
            - K_disc_dt * 0.5 * erfc(-d2 * INV_SQRT2)
        )
        if xi > 0.0:
            return call_val
        return _max0((K_disc_dt - F_disc) + call_val)


cdef double bs_price_c(
    double xi,
    double S,
    double K,
    double r,
    double q,
    double sigma,
    double T,
) noexcept nogil:
    """Hardened inline Black-Scholes price with OTM-leg erfc + put-call parity."""
    cdef double disc_r, disc_q, K_disc, vol_T, inv_vol_T, drift_T, log_s_over_k

    if T <= 0.0:
        return _max0(xi * (S - K))

    disc_r = exp(-r * T)
    K_disc = K * disc_r
    if not isfinite(S):
        if S != S:
            return S
        if S > 0.0:
            return S if xi > 0.0 else 0.0
        return 0.0 if xi > 0.0 else K_disc
    if S <= 0.0:
        return 0.0 if xi > 0.0 else K_disc

    disc_q = exp(-q * T)
    vol_T = sigma * sqrt(T)
    if vol_T <= 1e-12:
        return _max0(xi * (S * disc_q - K_disc))

    inv_vol_T = 1.0 / vol_T
    drift_T = (r - q + 0.5 * sigma * sigma) * T
    log_s_over_k = log(S) - log(K)
    return _bs_price_hoisted_c(
        xi, S, log_s_over_k, disc_q, K_disc, vol_T, inv_vol_T, drift_T
    )


cdef int tian_params_c(
    double r,
    double q,
    double sigma,
    double dt,
    double* u_out,
    double* d_out,
    double* p_out,
) noexcept nogil:
    """Cancellation-free Tian (1993) third-moment-matching tree parameters.

    Uses w = expm1(sigma^2 * dt) to eliminate catastrophic subtraction in both
    tiny-w and large-w regimes, and checks float64 finiteness/ordering bounds.
    """
    cdef double sig2_dt, M, w, r4, sw, s, one_plus_w, two_plus_w_plus_s
    cdef double u, d, denom_factor, p

    if not (isfinite(r) and isfinite(q) and isfinite(sigma) and isfinite(dt)):
        return STATUS_INVALID_INPUT
    if sigma <= 0.0 or dt <= 0.0:
        return STATUS_INVALID_INPUT

    sig2_dt = sigma * sigma * dt
    if not isfinite(sig2_dt) or sig2_dt <= 0.0:
        return STATUS_DEGENERATE_TREE

    M = exp((r - q) * dt)
    w = expm1(sig2_dt)
    if not (isfinite(M) and M > 0.0 and isfinite(w) and w > 0.0):
        return STATUS_DEGENERATE_TREE

    r4 = sqrt(w + 4.0)
    sw = sqrt(w)
    s = sw * r4
    one_plus_w = 1.0 + w
    two_plus_w_plus_s = 2.0 + w + s

    u = 0.5 * M * one_plus_w * two_plus_w_plus_s
    d = (2.0 * M * one_plus_w) / two_plus_w_plus_s
    denom_factor = one_plus_w * r4
    p = 2.0 / (denom_factor * (denom_factor + sw * (3.0 + w)))

    if not (
        isfinite(u)
        and isfinite(d)
        and isfinite(p)
        and d > 0.0
        and u > d
        and p > 0.0
        and p < 1.0
    ):
        return STATUS_DEGENERATE_TREE

    u_out[0] = u
    d_out[0] = d
    p_out[0] = p
    return STATUS_OK


cdef int _tian_fallback_call_c(
    double S0,
    double K,
    double r,
    double T,
    double sigma,
    double q,
    int nsteps,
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
    """Overflow-safe numeraire-scaled Call fallback W[k] = V[k] / S_{n,k}.

    When max node spot can exceed float64 range (e^709), scaling by S_{n,k}
    keeps W[k] bounded in [0, 1] using exact weights w_up = disc * p * u and
    w_dn = disc * qp * d (which sum to exp(-q * dt)).
    """
    cdef double w_up = disc * p * u
    cdef double w_dn = disc * qp * d
    cdef double disc_q_dt, vol_dt, inv_vol_dt, drift_dt
    cdef double l0, dl, log_s_over_k, k_over_s, intr_w, w_bs, cont
    cdef Py_ssize_t n_init, start_step, n, k

    dl = log_u - log_d

    if use_bbs:
        n_init = <Py_ssize_t>(nsteps - 1)
        disc_q_dt = exp(-q * dt)
        vol_dt = sigma * sqrt(dt)
        inv_vol_dt = (1.0 / vol_dt) if vol_dt > 1e-12 else 0.0
        drift_dt = (r - q + 0.5 * sigma * sigma) * dt
        l0 = (log_S0 - log_K) + n_init * log_d

        for k in range(n_init + 1):
            log_s_over_k = l0 + k * dl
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
                W[k] = _max2(w_bs, intr_w)
            else:
                W[k] = w_bs
        start_step = n_init - 1
    else:
        n_init = <Py_ssize_t>nsteps
        l0 = (log_S0 - log_K) + n_init * log_d
        for k in range(n_init + 1):
            log_s_over_k = l0 + k * dl
            if log_s_over_k <= 0.0:
                W[k] = 0.0
            elif log_s_over_k > 650.0:
                W[k] = 1.0
            else:
                W[k] = 1.0 - exp(-log_s_over_k)
        start_step = n_init - 1

    if is_american:
        for n in range(start_step, -1, -1):
            l0 = (log_S0 - log_K) + n * log_d
            for k in range(n + 1):
                cont = w_up * W[k + 1] + w_dn * W[k]
                log_s_over_k = l0 + k * dl
                if log_s_over_k <= 0.0:
                    W[k] = cont
                elif log_s_over_k > 650.0:
                    W[k] = _max2(cont, 1.0)
                else:
                    intr_w = 1.0 - exp(-log_s_over_k)
                    W[k] = _max2(cont, intr_w)
    else:
        for n in range(start_step, -1, -1):
            for k in range(n + 1):
                W[k] = w_up * W[k + 1] + w_dn * W[k]

    price_out[0] = S0 * W[0]
    return STATUS_OK


cdef int _tian_fallback_put_c(
    double S0,
    double K,
    double r,
    double T,
    double sigma,
    double q,
    int nsteps,
    bint is_american,
    bint use_bbs,
    double disc_p,
    double disc_q,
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
        n_init = <Py_ssize_t>(nsteps - 1)
        disc_q_dt = exp(-q * dt)
        vol_dt = sigma * sqrt(dt)
        inv_vol_dt = (1.0 / vol_dt) if vol_dt > 1e-12 else 0.0
        drift_dt = (r - q + 0.5 * sigma * sigma) * dt
        l0 = (log_S0 - log_K) + n_init * log_d

        for k in range(n_init + 1):
            log_s_over_k = l0 + k * dl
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
                V[k] = _max2(v_bs, intr)
            else:
                V[k] = v_bs
        start_step = n_init - 1
    else:
        n_init = <Py_ssize_t>nsteps
        l0 = (log_S0 - log_K) + n_init * log_d
        for k in range(n_init + 1):
            log_s_over_k = l0 + k * dl
            if log_s_over_k >= 0.0:
                V[k] = 0.0
            elif log_s_over_k < -650.0:
                V[k] = K
            else:
                V[k] = K * (1.0 - exp(log_s_over_k))
        start_step = n_init - 1

    if is_american:
        for n in range(start_step, -1, -1):
            l0 = (log_S0 - log_K) + n * log_d
            for k in range(n + 1):
                cont = disc_p * V[k + 1] + disc_q * V[k]
                log_s_over_k = l0 + k * dl
                if log_s_over_k >= 0.0:
                    V[k] = cont
                elif log_s_over_k < -650.0:
                    V[k] = _max2(cont, K)
                else:
                    intr = K * (1.0 - exp(log_s_over_k))
                    V[k] = _max2(cont, intr)
    else:
        for n in range(start_step, -1, -1):
            for k in range(n + 1):
                V[k] = disc_p * V[k + 1] + disc_q * V[k]

    price_out[0] = V[0]
    return STATUS_OK


cdef int tian_price_single_c(
    int callput,
    double S0,
    double K,
    double r,
    double T,
    double sigma,
    double q,
    int nsteps,
    bint is_american,
    bint use_bbs,
    double* V,
    double* d_pow,
    double* ratio_pow,
    double* price_out,
) noexcept nogil:
    """Single-option Tian (or Tian + BBS) backward induction kernel.

    Caller provides three flat reusable workspace buffers V, d_pow, ratio_pow
    each of length >= nsteps + 1. Uses chunked re-anchored multiplication
    (re-anchoring every 64 nodes) and unit-stride s_base * ratio_pow[k].
    """
    cdef int status
    cdef double dt, u, d, p, qp, disc, disc_p, disc_q, xi
    cdef double log_S0, log_K, log_u, log_d, log_ratio, ratio
    cdef double abs_lu, abs_ld, max_abs_log
    cdef double cur_d, cur_r, s_base, s_node, cont, intr, v_bs
    cdef double disc_q_dt, K_disc_dt, vol_dt, inv_vol_dt, drift_dt, l0
    cdef Py_ssize_t i, n, k, n_init, start_step
    cdef bint use_tables

    if callput != 1 and callput != -1:
        return STATUS_INVALID_INPUT
    if not (
        isfinite(S0)
        and isfinite(K)
        and isfinite(r)
        and isfinite(T)
        and isfinite(sigma)
        and isfinite(q)
    ):
        return STATUS_INVALID_INPUT
    if S0 <= 0.0 or K <= 0.0 or T <= 0.0 or sigma <= 0.0:
        return STATUS_INVALID_INPUT
    if nsteps < 1 or (use_bbs and nsteps < 2):
        return STATUS_INVALID_INPUT

    dt = T / (<double>nsteps)
    status = tian_params_c(r, q, sigma, dt, &u, &d, &p)
    if status != STATUS_OK:
        return status

    qp = 1.0 - p
    disc = exp(-r * dt)
    if not isfinite(disc):
        return STATUS_DEGENERATE_TREE
    disc_p = disc * p
    disc_q = disc * qp
    xi = 1.0 if callput > 0 else -1.0

    log_S0 = log(S0)
    log_K = log(K)
    log_u = log(u)
    log_d = log(d)
    log_ratio = log_u - log_d

    abs_lu = fabs(log_u)
    abs_ld = fabs(log_d)
    max_abs_log = abs_lu if abs_lu > abs_ld else abs_ld
    use_tables = (
        ((<double>nsteps) * max_abs_log + fabs(log_S0) < 650.0)
        and ((<double>nsteps) * fabs(log_ratio) < 650.0)
    )

    if not use_tables:
        if callput > 0:
            return _tian_fallback_call_c(
                S0, K, r, T, sigma, q, nsteps, is_american, use_bbs,
                u, d, p, qp, dt, disc, log_S0, log_K, log_u, log_d, V, price_out
            )
        else:
            return _tian_fallback_put_c(
                S0, K, r, T, sigma, q, nsteps, is_american, use_bbs,
                disc_p, disc_q, dt, disc, log_S0, log_K, log_u, log_d, V, price_out
            )

    # Populate d_pow[i] = S0 * d^i and ratio_pow[i] = (u / d)^i using
    # chunked re-anchored multiplication (re-anchor via exp every 64 nodes).
    ratio = u / d
    cur_d = S0
    cur_r = 1.0
    d_pow[0] = cur_d
    ratio_pow[0] = cur_r
    for i in range(1, (<Py_ssize_t>nsteps) + 1):
        if (i & 63) == 0:
            cur_d = S0 * exp((<double>i) * log_d)
            cur_r = exp((<double>i) * log_ratio)
        else:
            cur_d *= d
            cur_r *= ratio
        d_pow[i] = cur_d
        ratio_pow[i] = cur_r

    if use_bbs:
        n_init = <Py_ssize_t>(nsteps - 1)
        s_base = d_pow[n_init]
        disc_q_dt = exp(-q * dt)
        K_disc_dt = K * disc
        vol_dt = sigma * sqrt(dt)
        inv_vol_dt = (1.0 / vol_dt) if vol_dt > 1e-12 else 0.0
        drift_dt = (r - q + 0.5 * sigma * sigma) * dt
        l0 = (log_S0 - log_K) + (<double>n_init) * log_d

        if is_american:
            for k in range(n_init + 1):
                s_node = s_base * ratio_pow[k]
                v_bs = _bs_price_hoisted_c(
                    xi, s_node, l0 + (<double>k) * log_ratio,
                    disc_q_dt, K_disc_dt, vol_dt, inv_vol_dt, drift_dt
                )
                intr = _max0(xi * (s_node - K))
                V[k] = _max2(v_bs, intr)
        else:
            for k in range(n_init + 1):
                s_node = s_base * ratio_pow[k]
                V[k] = _bs_price_hoisted_c(
                    xi, s_node, l0 + (<double>k) * log_ratio,
                    disc_q_dt, K_disc_dt, vol_dt, inv_vol_dt, drift_dt
                )
        start_step = n_init - 1
    else:
        n_init = <Py_ssize_t>nsteps
        s_base = d_pow[n_init]
        if callput > 0:
            for k in range(n_init + 1):
                V[k] = _max0(s_base * ratio_pow[k] - K)
        else:
            for k in range(n_init + 1):
                V[k] = _max0(K - s_base * ratio_pow[k])
        start_step = n_init - 1

    if is_american:
        if callput > 0:
            for n in range(start_step, -1, -1):
                s_base = d_pow[n]
                for k in range(n + 1):
                    cont = disc_p * V[k + 1] + disc_q * V[k]
                    intr = s_base * ratio_pow[k] - K
                    V[k] = intr if cont < intr else cont
        else:
            for n in range(start_step, -1, -1):
                s_base = d_pow[n]
                for k in range(n + 1):
                    cont = disc_p * V[k + 1] + disc_q * V[k]
                    intr = K - s_base * ratio_pow[k]
                    V[k] = intr if cont < intr else cont
    else:
        for n in range(start_step, -1, -1):
            for k in range(n + 1):
                V[k] = disc_p * V[k + 1] + disc_q * V[k]

    price_out[0] = V[0]
    return STATUS_OK


cdef cnp.ndarray[cnp.float64_t, ndim=1] _run_batch_tian_typed(
    const int_cp_t[::1] callput,
    const double[::1] S,
    const double[::1] K,
    const double[::1] r,
    const double[::1] T,
    const double[::1] sigma,
    const double[::1] q,
    int nsteps,
    bint is_american,
    bint use_bbs,
):
    cdef Py_ssize_t n_opts = S.shape[0]
    cdef cnp.ndarray[cnp.float64_t, ndim=1] out = np.empty(n_opts, dtype=np.float64)
    cdef double[::1] out_view = out
    cdef Py_ssize_t buf_len = (<Py_ssize_t>nsteps) + 1
    cdef double* V = NULL
    cdef double* d_pow = NULL
    cdef double* ratio_pow = NULL
    cdef Py_ssize_t i
    cdef int status = STATUS_OK
    cdef int err_code = STATUS_OK
    cdef Py_ssize_t err_idx = -1
    cdef double price = 0.0

    V = <double*>malloc(buf_len * sizeof(double))
    d_pow = <double*>malloc(buf_len * sizeof(double))
    ratio_pow = <double*>malloc(buf_len * sizeof(double))
    if V == NULL or d_pow == NULL or ratio_pow == NULL:
        if V != NULL:
            free(V)
        if d_pow != NULL:
            free(d_pow)
        if ratio_pow != NULL:
            free(ratio_pow)
        raise MemoryError("Failed to allocate Tian workspace buffers")

    try:
        with nogil:
            for i in range(n_opts):
                status = tian_price_single_c(
                    <int>callput[i],
                    S[i],
                    K[i],
                    r[i],
                    T[i],
                    sigma[i],
                    q[i],
                    nsteps,
                    is_american,
                    use_bbs,
                    V,
                    d_pow,
                    ratio_pow,
                    &price,
                )
                if status != STATUS_OK:
                    err_code = status
                    err_idx = i
                    break
                out_view[i] = price
    finally:
        free(V)
        free(d_pow)
        free(ratio_pow)

    if err_code != STATUS_OK:
        if err_code == STATUS_INVALID_INPUT:
            raise ValueError(
                f"Invalid input at index {err_idx}: callput={int(callput[err_idx])}, "
                f"S={S[err_idx]}, K={K[err_idx]}, r={r[err_idx]}, T={T[err_idx]}, "
                f"sigma={sigma[err_idx]}, q={q[err_idx]}"
            )
        raise ValueError(
            f"Degenerate Tian tree parameters (status={err_code}) at index {err_idx}: "
            f"r={r[err_idx]}, q={q[err_idx]}, sigma={sigma[err_idx]}, "
            f"T={T[err_idx]}, nsteps={nsteps}"
        )

    return out


def tian_params(double r, double q, double sigma, double dt):
    """Return cancellation-free Tian (u, d, p) for one step dt.

    Raises ValueError on invalid or degenerate/overflowing inputs.
    """
    cdef double u = 0.0
    cdef double d = 0.0
    cdef double p = 0.0
    cdef int status = tian_params_c(r, q, sigma, dt, &u, &d, &p)
    if status == STATUS_INVALID_INPUT:
        raise ValueError(
            f"Invalid Tian parameters: r={r}, q={q}, sigma={sigma}, dt={dt}"
        )
    if status != STATUS_OK:
        raise ValueError(
            f"Degenerate Tian parameters (status={status}): "
            f"r={r}, q={q}, sigma={sigma}, dt={dt}"
        )
    return (u, d, p)


def tian_price(
    int callput,
    double S0,
    double K,
    double r,
    double T,
    double sigma,
    double q=0.0,
    int nsteps=100,
    str exercise="american",
    bint use_bbs=False,
):
    """Price a single option using Tian (1993) or Tian + Terminal Black-Scholes."""
    cdef bint is_american
    if exercise == "american":
        is_american = True
    elif exercise == "european":
        is_american = False
    else:
        raise ValueError(f"exercise must be 'american' or 'european', got {exercise!r}")

    if nsteps < 1:
        raise ValueError(f"nsteps must be >= 1, got {nsteps}")
    if use_bbs and nsteps < 2:
        raise ValueError(f"use_bbs=True requires nsteps >= 2, got {nsteps}")

    cdef Py_ssize_t buf_len = (<Py_ssize_t>nsteps) + 1
    cdef double* V = <double*>malloc(buf_len * sizeof(double))
    cdef double* d_pow = <double*>malloc(buf_len * sizeof(double))
    cdef double* ratio_pow = <double*>malloc(buf_len * sizeof(double))
    cdef double price = 0.0
    cdef int status

    if V == NULL or d_pow == NULL or ratio_pow == NULL:
        if V != NULL:
            free(V)
        if d_pow != NULL:
            free(d_pow)
        if ratio_pow != NULL:
            free(ratio_pow)
        raise MemoryError("Failed to allocate Tian workspace buffers")

    try:
        with nogil:
            status = tian_price_single_c(
                callput, S0, K, r, T, sigma, q, nsteps,
                is_american, use_bbs, V, d_pow, ratio_pow, &price
            )
    finally:
        free(V)
        free(d_pow)
        free(ratio_pow)

    if status == STATUS_INVALID_INPUT:
        raise ValueError(
            f"Invalid input: callput={callput}, S0={S0}, K={K}, r={r}, "
            f"T={T}, sigma={sigma}, q={q}, nsteps={nsteps}"
        )
    if status != STATUS_OK:
        raise ValueError(
            f"Degenerate Tian tree (status={status}): r={r}, q={q}, "
            f"sigma={sigma}, T={T}, nsteps={nsteps}"
        )
    return price


def price_batch_tian(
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
):
    """Price a 1D batch of options using Tian (1993) or Tian + BBS."""
    cdef bint is_american
    if exercise == "american":
        is_american = True
    elif exercise == "european":
        is_american = False
    else:
        raise ValueError(f"exercise must be 'american' or 'european', got {exercise!r}")

    if nsteps < 1:
        raise ValueError(f"nsteps must be >= 1, got {nsteps}")
    if use_bbs and nsteps < 2:
        raise ValueError(f"use_bbs=True requires nsteps >= 2, got {nsteps}")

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

    if n_opts == 0:
        return np.empty(0, dtype=np.float64)

    if is_int8:
        return _run_batch_tian_typed[cnp.int8_t](
            cp_arr, S_arr, K_arr, r_arr, T_arr, sigma_arr, q_arr,
            nsteps, is_american, use_bbs
        )
    return _run_batch_tian_typed[cnp.int64_t](
        cp_arr, S_arr, K_arr, r_arr, T_arr, sigma_arr, q_arr,
        nsteps, is_american, use_bbs
    )


def price_batch_tian_bbs(
    callput,
    S,
    K,
    r,
    T,
    sigma,
    q,
    int nsteps=100,
    str exercise="american",
):
    """Convenience wrapper calling price_batch_tian(..., use_bbs=True)."""
    return price_batch_tian(
        callput, S, K, r, T, sigma, q,
        nsteps=nsteps, exercise=exercise, use_bbs=True
    )
