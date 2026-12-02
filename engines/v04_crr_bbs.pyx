# cython: language_level=3
# cython: boundscheck=False
# cython: wraparound=False
# cython: cdivision=True
# cython: nonecheck=False
# cython: initializedcheck=False
"""Step 5: Compiled single-core CRR + Terminal Black-Scholes (Broadie-Detemple BBS).

Skips discrete payoff evaluation at expiry layer N and initializes penultimate
layer N - 1 directly with the exact 1-step Black-Scholes-Merton formula (plus
early-exercise check for American options) using:
  - Unit-stride parity-split workspace (V, S_even, S_odd) of 3*N - 1 doubles
  - Outward multiplicative lattice fill with overflow pre-checks
  - Centered d1(k) = d1_center + (2*k - (N - 1)) and 3-range branch-free
    layer N - 1 split ([0, k_lo), [k_lo, k_hi], (k_hi, N))
  - Inlined nogil C libm erfc() OTM + put-call parity kernel
  - NaN-propagating ternary clamps everywhere
  - Branch-hoisted in-place backward induction from step N - 2 down to 0
"""

from libc.math cimport ceil, erfc, exp, expm1, floor, isfinite, log, sqrt
from libc.stdint cimport SIZE_MAX
from libc.stdlib cimport free, malloc

import numpy as np

from v04_crr_bbs cimport (
    BBS_ERR_INVALID_INPUT,
    BBS_ERR_INVALID_PROB,
    BBS_ERR_OVERFLOW,
    BBS_OK,
    _bs_from_d1_d2_nogil,
    _max0,
)

cdef Py_ssize_t _STACK_NSTEPS_LIMIT = 1024


cdef double* _alloc_workspace(Py_ssize_t nsteps) except NULL:
    """Allocate a contiguous (3*nsteps - 1) double workspace with size_t guards."""
    cdef size_t n_u = <size_t>nsteps
    if n_u > (SIZE_MAX // sizeof(double) + 1) // 3:
        raise MemoryError(f"nsteps={nsteps} is too large to allocate workspace")
    cdef size_t nbytes = (n_u * 3 - 1) * sizeof(double)
    cdef double* buf = <double*>malloc(nbytes)
    if buf == NULL:
        raise MemoryError(f"failed to allocate {nbytes} bytes for BBS workspace")
    return buf


cdef double _bs_one_step_nogil(
    double xi,
    double S,
    double K,
    double r,
    double q,
    double sigma,
    double dt,
) noexcept nogil:
    """Inlined-kernel 1-step Black-Scholes-Merton value under nogil."""
    cdef double S_q, K_r, vol_dt, d1, d2
    if dt == 0.0:
        return _max0(xi * (S - K))
    S_q = S * exp(-q * dt)
    K_r = K * exp(-r * dt)
    vol_dt = sigma * sqrt(dt)
    if vol_dt <= 1e-12:
        return _max0(xi * (S_q - K_r))
    d1 = ((log(S) - log(K)) + (r - q + 0.5 * sigma * sigma) * dt) / vol_dt
    d2 = d1 - vol_dt
    return _bs_from_d1_d2_nogil(xi, S_q, K_r, d1, d2)


cdef int _crr_bbs_single_nogil(
    signed char callput,
    double S0,
    double K,
    double r,
    double T,
    double sigma,
    double q,
    Py_ssize_t nsteps,
    bint is_american,
    double* V,
    double* S_even,
    double* S_odd,
    double* out_price,
    double* out_bad_p,
) noexcept nogil:
    """Core single-contract CRR-BBS kernel executed completely without the GIL."""
    cdef bint is_call
    cdef double dt, vol_dt, u, d, g, p, disc, disc_q, K_r, w_u, w_d
    cdef double log_S0, log_K, cur_up, cur_dn
    cdef double d1_center, d1, v_bs, intr, cont, k_lo_d, k_hi_d
    cdef double* s_ptr
    cdef Py_ssize_t nm1, idx_center, m, idx_up, idx_dn
    cdef Py_ssize_t k_lo, k_hi, k, step, offset

    # 1. Finiteness and base domain checks BEFORE any short-circuit.
    if not (
        isfinite(S0)
        and isfinite(K)
        and isfinite(r)
        and isfinite(T)
        and isfinite(sigma)
        and isfinite(q)
    ):
        return BBS_ERR_INVALID_INPUT
    if S0 <= 0.0 or K <= 0.0 or T < 0.0 or sigma < 0.0 or nsteps < 2:
        return BBS_ERR_INVALID_INPUT

    is_call = callput >= 0

    # 2. Zero-maturity short-circuit (exact intrinsic value).
    if T == 0.0:
        intr = (S0 - K) if is_call else (K - S0)
        out_price[0] = _max0(intr)
        return BBS_OK

    # 3. Strict positive volatility required for T > 0.
    if sigma <= 0.0:
        return BBS_ERR_INVALID_INPUT

    # 4. CRR lattice parameters and overflow/no-arbitrage guards.
    dt = T / <double>nsteps
    vol_dt = sigma * sqrt(dt)
    u = exp(vol_dt)
    if not isfinite(u):
        return BBS_ERR_OVERFLOW
    d = 1.0 / u
    if not (u > d):
        return BBS_ERR_INVALID_INPUT

    g = expm1((r - q) * dt) + 1.0
    if not isfinite(g):
        return BBS_ERR_OVERFLOW
    p = (g - d) / (u - d)
    if not (p > 0.0 and p < 1.0):
        out_bad_p[0] = p
        return BBS_ERR_INVALID_PROB

    disc = exp(-r * dt)
    disc_q = exp(-q * dt)
    K_r = K * disc
    w_u = disc * p
    w_d = disc * (1.0 - p)
    if not (
        isfinite(disc)
        and isfinite(disc_q)
        and isfinite(K_r)
        and isfinite(w_u)
        and isfinite(w_d)
    ):
        return BBS_ERR_OVERFLOW

    # 5. Overflow pre-check before touching the lattice.
    nm1 = nsteps - 1
    log_S0 = log(S0)
    log_K = log(K)
    if not (isfinite(log_S0) and isfinite(log_K)):
        return BBS_ERR_INVALID_INPUT
    if (log_S0 + <double>nm1 * vol_dt) > 700.0:
        return BBS_ERR_OVERFLOW

    # 6. Outward multiplicative fill of parity-split underlying lattice
    # for layers 0 .. N - 1 (exponents -(N - 1) .. +(N - 1)).
    idx_center = nm1
    if (idx_center & 1) == 0:
        S_even[idx_center >> 1] = S0
    else:
        S_odd[idx_center >> 1] = S0

    cur_up = S0
    cur_dn = S0
    for m in range(1, nsteps):
        cur_up *= u
        cur_dn *= d
        idx_up = idx_center + m
        idx_dn = idx_center - m
        if (idx_up & 1) == 0:
            S_even[idx_up >> 1] = cur_up
            S_even[idx_dn >> 1] = cur_dn
        else:
            S_odd[idx_up >> 1] = cur_up
            S_odd[idx_dn >> 1] = cur_dn

    if not isfinite(cur_up) or not isfinite(cur_up * disc_q):
        return BBS_ERR_OVERFLOW

    # 7. Penultimate layer N - 1 initialization (all N spots live in S_even[0..N-1]).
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
                V[k] = intr if v_bs < intr else v_bs
        else:
            for k in range(nsteps):
                v_bs = _max0(K_r - S_even[k] * disc_q)
                intr = K - S_even[k]
                V[k] = intr if v_bs < intr else v_bs
    else:
        # Centered d1: d1(k) = d1_center + (2*k - (nsteps - 1)), avoiding catastrophic
        # subtraction near ATM for large N.
        d1_center = ((log_S0 - log_K) + (r - q + 0.5 * sigma * sigma) * dt) / vol_dt

        # Split layer N - 1 into 3 branch-free ranges:
        #   [0, k_lo)      : left tail  (d1(k) < -12.0, zero erfc calls)
        #   [k_lo, k_hi]   : active band (-12.0 <= d1(k) and d2(k) <= +12.0)
        #   (k_hi, nsteps) : right tail (d2(k) > +12.0, zero erfc calls)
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
                V[k] = _max0(S_even[k] - K)
            for k in range(k_lo, k_hi + 1):
                d1 = d1_center + <double>(2 * k - nm1)
                v_bs = _bs_from_d1_d2_nogil(
                    1.0, S_even[k] * disc_q, K_r, d1, d1 - vol_dt
                )
                intr = S_even[k] - K
                V[k] = intr if v_bs < intr else v_bs
            for k in range(k_hi + 1, nsteps):
                v_bs = _max0(S_even[k] * disc_q - K_r)
                intr = S_even[k] - K
                V[k] = intr if v_bs < intr else v_bs
        else:
            for k in range(0, k_lo):
                v_bs = _max0(K_r - S_even[k] * disc_q)
                intr = K - S_even[k]
                V[k] = intr if v_bs < intr else v_bs
            for k in range(k_lo, k_hi + 1):
                d1 = d1_center + <double>(2 * k - nm1)
                v_bs = _bs_from_d1_d2_nogil(
                    -1.0, S_even[k] * disc_q, K_r, d1, d1 - vol_dt
                )
                intr = K - S_even[k]
                V[k] = intr if v_bs < intr else v_bs
            for k in range(k_hi + 1, nsteps):
                V[k] = _max0(K - S_even[k])

    # 8. Branch-hoisted in-place backward induction from N - 2 down to 0.
    if not is_american:
        for step in range(nsteps - 2, -1, -1):
            for k in range(step + 1):
                V[k] = w_u * V[k + 1] + w_d * V[k]
    elif is_call:
        for step in range(nsteps - 2, -1, -1):
            offset = nm1 - step
            if (offset & 1) == 0:
                s_ptr = S_even + (offset >> 1)
            else:
                s_ptr = S_odd + (offset >> 1)
            for k in range(step + 1):
                cont = w_u * V[k + 1] + w_d * V[k]
                intr = s_ptr[k] - K
                V[k] = intr if cont < intr else cont
    else:
        for step in range(nsteps - 2, -1, -1):
            offset = nm1 - step
            if (offset & 1) == 0:
                s_ptr = S_even + (offset >> 1)
            else:
                s_ptr = S_odd + (offset >> 1)
            for k in range(step + 1):
                cont = w_u * V[k + 1] + w_d * V[k]
                intr = K - s_ptr[k]
                V[k] = intr if cont < intr else cont

    if not isfinite(V[0]):
        return BBS_ERR_OVERFLOW

    out_price[0] = V[0]
    return BBS_OK


cdef Py_ssize_t _validate_nsteps_bbs(object nsteps) except -1:
    """Validate nsteps is an integer (not bool) >= 2 and convert to Py_ssize_t."""
    if isinstance(nsteps, (bool, np.bool_)) or not isinstance(nsteps, (int, np.integer)):
        raise TypeError(f"nsteps must be an integer, got {type(nsteps).__name__}")
    cdef Py_ssize_t n = <Py_ssize_t>int(nsteps)
    if n < 2:
        raise ValueError(f"BBS requires nsteps >= 2, got {n}")
    return n


cdef bint _validate_exercise(object exercise) except -1:
    """Validate exercise style and return True for american, False for european."""
    if exercise == "american":
        return True
    if exercise == "european":
        return False
    raise ValueError(
        f"exercise must be 'american' or 'european', got {exercise!r}"
    )


cdef void _raise_bbs_error(
    int status,
    Py_ssize_t idx,
    double p_val,
    Py_ssize_t nsteps,
    double S0,
    double K,
    double r,
    double time,
    double vola,
    double q,
) except *:
    """Raise a descriptive ValueError for a failed BBS status code."""
    prefix = f"at row={idx}: " if idx >= 0 else ""
    if status == BBS_ERR_INVALID_PROB:
        raise ValueError(
            f"{prefix}risk-neutral probability {p_val} outside (0, 1) "
            f"for nsteps={nsteps} (S0={S0}, K={K}, r={r}, T={time}, "
            f"sigma={vola}, q={q}); increase nsteps"
        )
    if status == BBS_ERR_OVERFLOW:
        raise ValueError(
            f"{prefix}numerical overflow during CRR-BBS pricing "
            f"(S0={S0}, K={K}, r={r}, T={time}, sigma={vola}, q={q}, nsteps={nsteps})"
        )
    raise ValueError(
        f"{prefix}invalid CRR-BBS input parameters "
        f"(S0={S0}, K={K}, r={r}, T={time}, sigma={vola}, q={q}, nsteps={nsteps})"
    )


cdef object _coerce_callput_1d(object val):
    """Coerce scalar or 1D integer callput to contiguous int8 without wraparound."""
    if isinstance(val, (bool, np.bool_, str, bytes, float, np.floating)):
        raise TypeError(
            f"callput must be an integer or 1D integer array, got {type(val).__name__}"
        )
    if isinstance(val, (int, np.integer)):
        return np.array([1 if val >= 0 else -1], dtype=np.int8)

    raw = np.asarray(val)
    if not np.issubdtype(raw.dtype, np.integer):
        raise TypeError(
            f"callput must have an integer dtype, got {raw.dtype}"
        )
    if raw.ndim == 0:
        raw = raw.reshape(1)
    elif raw.ndim != 1:
        raise ValueError(
            f"callput must be a scalar or 1D integer array, got {raw.ndim}D"
        )
    if raw.dtype == np.int8 and raw.flags.c_contiguous:
        return raw
    return np.ascontiguousarray(
        np.where(raw >= 0, np.int8(1), np.int8(-1)),
        dtype=np.int8,
    )


cdef object _coerce_float64_1d(object val, str name):
    """Coerce scalar or 1D real numeric input to contiguous float64."""
    if isinstance(val, (bool, np.bool_, str, bytes)):
        raise TypeError(
            f"{name} must be a real number or 1D numeric array, got {type(val).__name__}"
        )
    raw = np.asarray(val)
    if raw.dtype.kind not in ("f", "i", "u"):
        raise TypeError(
            f"{name} must have a real numeric dtype, got {raw.dtype}"
        )
    if raw.ndim == 0:
        raw = raw.reshape(1)
    elif raw.ndim != 1:
        raise ValueError(
            f"{name} must be a scalar or 1D numeric array, got {raw.ndim}D"
        )
    if raw.dtype == np.float64 and raw.flags.c_contiguous:
        return raw
    return np.ascontiguousarray(raw, dtype=np.float64)


def bs_one_step(
    object callput,
    double S,
    double K,
    double r,
    double q,
    double sigma,
    double dt,
):
    """Verification hook for the shared inlined 1-step Black-Scholes-Merton kernel.

    Parameters
    ----------
    callput : int
        >= 0 for a call, < 0 for a put (bool and float rejected with TypeError).
    S, K, r, q, sigma, dt : float
        Finite spot (> 0), strike (> 0), risk-free rate, continuous yield,
        volatility (>= 0), and time step (>= 0).

    Returns
    -------
    float
        Exact 1-step Black-Scholes-Merton price from the shared nogil kernel.
    """
    if isinstance(callput, (bool, np.bool_)) or not isinstance(callput, (int, np.integer)):
        raise TypeError(
            f"callput must be an integer (+1 call, -1 put), got {type(callput).__name__}"
        )
    if not (
        isfinite(S)
        and isfinite(K)
        and isfinite(r)
        and isfinite(q)
        and isfinite(sigma)
        and isfinite(dt)
    ):
        raise ValueError(
            f"all numeric inputs must be finite (S={S}, K={K}, r={r}, q={q}, "
            f"sigma={sigma}, dt={dt})"
        )
    if S <= 0.0 or K <= 0.0 or sigma < 0.0 or dt < 0.0:
        raise ValueError(
            f"invalid domain: require S > 0, K > 0, sigma >= 0, dt >= 0 "
            f"(got S={S}, K={K}, sigma={sigma}, dt={dt})"
        )
    cdef double xi = 1.0 if callput >= 0 else -1.0
    cdef double res
    with nogil:
        res = _bs_one_step_nogil(xi, S, K, r, q, sigma, dt)
    return res


def crr_bbs(
    object callput,
    double S0,
    double K,
    double r,
    double time,
    double vola,
    double divrate=0.0,
    double borrow_cost=0.0,
    object nsteps=100,
    str exercise="american",
):
    """Price a single European or American option with compiled CRR + Terminal BS (BBS).

    Parameters
    ----------
    callput : int
        +1 for a call, -1 for a put (non-negative treated as call).
    S0 : float
        Initial underlying price (> 0).
    K : float
        Strike price (> 0).
    r : float
        Continuously compounded risk-free interest rate.
    time : float
        Time to expiration in years (>= 0).
    vola : float
        Annualized volatility (> 0 when time > 0).
    divrate : float, default 0.0
        Continuous dividend yield.
    borrow_cost : float, default 0.0
        Continuous borrow cost added to divrate to form total yield q.
    nsteps : int, default 100
        Number of binomial time steps N (>= 2).
    exercise : {"american", "european"}, default "american"
        Exercise style.

    Returns
    -------
    float
        Option price.
    """
    if isinstance(callput, (bool, np.bool_)) or not isinstance(callput, (int, np.integer)):
        raise TypeError(
            f"callput must be an integer (+1 call, -1 put), got {type(callput).__name__}"
        )
    cdef signed char cp_norm = 1 if callput >= 0 else -1
    cdef Py_ssize_t n_steps = _validate_nsteps_bbs(nsteps)
    cdef bint is_american = _validate_exercise(exercise)

    if not (isfinite(divrate) and isfinite(borrow_cost)):
        raise ValueError(
            f"divrate and borrow_cost must be finite, got divrate={divrate}, "
            f"borrow_cost={borrow_cost}"
        )
    cdef double q = divrate + borrow_cost

    cdef double stack_buf[3071]
    cdef double* buf = NULL
    cdef double* V_buf
    cdef double* S_even_buf
    cdef double* S_odd_buf
    cdef double out_price = 0.0
    cdef double out_bad_p = 0.0
    cdef int status = BBS_OK

    if n_steps <= _STACK_NSTEPS_LIMIT:
        V_buf = stack_buf
        S_even_buf = stack_buf + n_steps
        S_odd_buf = stack_buf + 2 * n_steps
        with nogil:
            status = _crr_bbs_single_nogil(
                cp_norm,
                S0,
                K,
                r,
                time,
                vola,
                q,
                n_steps,
                is_american,
                V_buf,
                S_even_buf,
                S_odd_buf,
                &out_price,
                &out_bad_p,
            )
    else:
        buf = _alloc_workspace(n_steps)
        try:
            V_buf = buf
            S_even_buf = buf + n_steps
            S_odd_buf = buf + 2 * n_steps
            with nogil:
                status = _crr_bbs_single_nogil(
                    cp_norm,
                    S0,
                    K,
                    r,
                    time,
                    vola,
                    q,
                    n_steps,
                    is_american,
                    V_buf,
                    S_even_buf,
                    S_odd_buf,
                    &out_price,
                    &out_bad_p,
                )
        finally:
            free(buf)

    if status != BBS_OK:
        _raise_bbs_error(status, -1, out_bad_p, n_steps, S0, K, r, time, vola, q)

    return out_price


def price_batch_crr_bbs(
    callput,
    S,
    K,
    r,
    T,
    sigma,
    q,
    object nsteps=100,
    str exercise="american",
):
    """Price a batch of options using compiled CRR-BBS in a single nogil loop.

    Reuses a single flat O(N) workspace of (3*nsteps - 1) doubles across all M
    contracts with length-1 broadcasting and zero per-option allocations.

    Returns
    -------
    numpy.ndarray
        Contiguous 1D float64 array of option prices of length M.
    """
    cdef Py_ssize_t n_steps = _validate_nsteps_bbs(nsteps)
    cdef bint is_american = _validate_exercise(exercise)

    cp_arr = _coerce_callput_1d(callput)
    S_arr = _coerce_float64_1d(S, "S")
    K_arr = _coerce_float64_1d(K, "K")
    r_arr = _coerce_float64_1d(r, "r")
    T_arr = _coerce_float64_1d(T, "T")
    sigma_arr = _coerce_float64_1d(sigma, "sigma")
    q_arr = _coerce_float64_1d(q, "q")

    cdef Py_ssize_t[7] lengths
    lengths[0] = cp_arr.shape[0]
    lengths[1] = S_arr.shape[0]
    lengths[2] = K_arr.shape[0]
    lengths[3] = r_arr.shape[0]
    lengths[4] = T_arr.shape[0]
    lengths[5] = sigma_arr.shape[0]
    lengths[6] = q_arr.shape[0]

    cdef bint has_zero = False
    cdef Py_ssize_t M = 1
    cdef Py_ssize_t idx_l, L
    for idx_l in range(7):
        L = lengths[idx_l]
        if L == 0:
            has_zero = True
        elif L > 1:
            if M == 1:
                M = L
            elif M != L:
                raise ValueError(
                    f"batch input length mismatch: conflicting lengths {M} and {L}"
                )

    if has_zero:
        if M > 1:
            raise ValueError(
                f"cannot broadcast empty input with array of length {M}"
            )
        return np.empty(0, dtype=np.float64)

    cdef const signed char[::1] cp_view = cp_arr
    cdef const double[::1] S_view = S_arr
    cdef const double[::1] K_view = K_arr
    cdef const double[::1] r_view = r_arr
    cdef const double[::1] T_view = T_arr
    cdef const double[::1] sigma_view = sigma_arr
    cdef const double[::1] q_view = q_arr

    out = np.empty(M, dtype=np.float64)
    cdef double[::1] out_view = out

    cdef const signed char* cp_ptr = &cp_view[0]
    cdef const double* s_ptr_in = &S_view[0]
    cdef const double* k_ptr_in = &K_view[0]
    cdef const double* r_ptr_in = &r_view[0]
    cdef const double* t_ptr_in = &T_view[0]
    cdef const double* sig_ptr_in = &sigma_view[0]
    cdef const double* q_ptr_in = &q_view[0]
    cdef double* out_ptr = &out_view[0]

    cdef Py_ssize_t cp_step = 0 if cp_view.shape[0] == 1 else 1
    cdef Py_ssize_t s_step = 0 if S_view.shape[0] == 1 else 1
    cdef Py_ssize_t k_step = 0 if K_view.shape[0] == 1 else 1
    cdef Py_ssize_t r_step = 0 if r_view.shape[0] == 1 else 1
    cdef Py_ssize_t t_step = 0 if T_view.shape[0] == 1 else 1
    cdef Py_ssize_t sig_step = 0 if sigma_view.shape[0] == 1 else 1
    cdef Py_ssize_t q_step = 0 if q_view.shape[0] == 1 else 1

    cdef double* buf = _alloc_workspace(n_steps)
    cdef double* V_buf = buf
    cdef double* S_even_buf = buf + n_steps
    cdef double* S_odd_buf = buf + 2 * n_steps

    cdef Py_ssize_t i
    cdef int status = BBS_OK
    cdef int err_status = BBS_OK
    cdef Py_ssize_t err_idx = -1
    cdef double last_p = 0.0
    cdef double err_p = 0.0

    try:
        with nogil:
            for i in range(M):
                status = _crr_bbs_single_nogil(
                    cp_ptr[i * cp_step],
                    s_ptr_in[i * s_step],
                    k_ptr_in[i * k_step],
                    r_ptr_in[i * r_step],
                    t_ptr_in[i * t_step],
                    sig_ptr_in[i * sig_step],
                    q_ptr_in[i * q_step],
                    n_steps,
                    is_american,
                    V_buf,
                    S_even_buf,
                    S_odd_buf,
                    &out_ptr[i],
                    &last_p,
                )
                if status != BBS_OK:
                    err_status = status
                    err_idx = i
                    err_p = last_p
                    break
    finally:
        free(buf)

    if err_status != BBS_OK:
        _raise_bbs_error(
            err_status,
            err_idx,
            err_p,
            n_steps,
            s_ptr_in[err_idx * s_step],
            k_ptr_in[err_idx * k_step],
            r_ptr_in[err_idx * r_step],
            t_ptr_in[err_idx * t_step],
            sig_ptr_in[err_idx * sig_step],
            q_ptr_in[err_idx * q_step],
        )

    return out
