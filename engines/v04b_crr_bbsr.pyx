# cython: language_level=3
# cython: boundscheck=False
# cython: wraparound=False
# cython: cdivision=True
# cython: nonecheck=False
# cython: initializedcheck=False
"""Step 5b: Compiled single-core Broadie-Detemple BBSR (Richardson extrapolation).

Computes two-point Richardson extrapolation on top of v04_crr_bbs:
    V_BBSR(N) = max(lower_bound, 2 * V_BBS(N) - V_BBS(N / 2))
for even N >= 4, reusing the exact compiled _crr_bbs_single_nogil kernel from
v04_crr_bbs.pxd and a single flat (3*N - 1) double workspace with zero GIL
re-acquisition and NaN-propagating ternary lower-bound clamps.
"""

from libc.math cimport isfinite
from libc.stdint cimport SIZE_MAX
from libc.stdlib cimport free, malloc

import numpy as np

from v04_crr_bbs cimport (
    BBS_ERR_INVALID_INPUT,
    BBS_ERR_INVALID_PROB,
    BBS_ERR_OVERFLOW,
    BBS_OK,
    _clamp_lower,
    _crr_bbs_single_nogil,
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
        raise MemoryError(f"failed to allocate {nbytes} bytes for BBSR workspace")
    return buf


cdef int _crr_bbsr_single_nogil(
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
    Py_ssize_t* out_bad_n,
) noexcept nogil:
    """Single-contract Broadie-Detemple BBSR under nogil reusing one workspace."""
    cdef double v_full = 0.0
    cdef double v_half = 0.0
    cdef double raw_val, lb, val
    cdef Py_ssize_t n_half = nsteps >> 1
    cdef int status

    status = _crr_bbs_single_nogil(
        callput,
        S0,
        K,
        r,
        T,
        sigma,
        q,
        nsteps,
        is_american,
        V,
        S_even,
        S_odd,
        &v_full,
        out_bad_p,
    )
    if status != BBS_OK:
        out_bad_n[0] = nsteps
        return status

    status = _crr_bbs_single_nogil(
        callput,
        S0,
        K,
        r,
        T,
        sigma,
        q,
        n_half,
        is_american,
        V,
        S_even,
        S_odd,
        &v_half,
        out_bad_p,
    )
    if status != BBS_OK:
        out_bad_n[0] = n_half
        return status

    raw_val = 2.0 * v_full - v_half
    if not isfinite(raw_val):
        out_bad_n[0] = nsteps
        return BBS_ERR_OVERFLOW

    if is_american:
        lb = _max0((S0 - K) if callput >= 0 else (K - S0))
    else:
        lb = 0.0

    val = _clamp_lower(raw_val, lb)
    if not isfinite(val):
        out_bad_n[0] = nsteps
        return BBS_ERR_OVERFLOW

    out_price[0] = val
    return BBS_OK


cdef Py_ssize_t _validate_nsteps_bbsr(object nsteps) except -1:
    """Validate nsteps is an even integer (not bool) >= 4."""
    if isinstance(nsteps, (bool, np.bool_)) or not isinstance(nsteps, (int, np.integer)):
        raise TypeError(f"nsteps must be an integer, got {type(nsteps).__name__}")
    cdef Py_ssize_t n = <Py_ssize_t>int(nsteps)
    if n < 4 or (n & 1) != 0:
        raise ValueError(f"BBSR requires an even integer nsteps >= 4, got {n}")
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


cdef void _raise_bbsr_error(
    int status,
    Py_ssize_t idx,
    double p_val,
    Py_ssize_t failed_nsteps,
    double S0,
    double K,
    double r,
    double time,
    double vola,
    double q,
) except *:
    """Raise a descriptive ValueError for a failed BBSR status code."""
    prefix = f"at row={idx}: " if idx >= 0 else ""
    if status == BBS_ERR_INVALID_PROB:
        raise ValueError(
            f"{prefix}risk-neutral probability {p_val} outside (0, 1) "
            f"for nsteps={failed_nsteps} (S0={S0}, K={K}, r={r}, T={time}, "
            f"sigma={vola}, q={q}); increase nsteps"
        )
    if status == BBS_ERR_OVERFLOW:
        raise ValueError(
            f"{prefix}numerical overflow during CRR-BBSR pricing "
            f"(S0={S0}, K={K}, r={r}, T={time}, sigma={vola}, q={q}, "
            f"nsteps={failed_nsteps})"
        )
    raise ValueError(
        f"{prefix}invalid CRR-BBSR input parameters "
        f"(S0={S0}, K={K}, r={r}, T={time}, sigma={vola}, q={q}, "
        f"nsteps={failed_nsteps})"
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


def crr_bbsr(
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
    """Price a single European or American option with compiled Broadie-Detemple BBSR.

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
        Even integer number of binomial time steps N (>= 4).
    exercise : {"american", "european"}, default "american"
        Exercise style.

    Returns
    -------
    float
        Richardson-extrapolated option price.
    """
    if isinstance(callput, (bool, np.bool_)) or not isinstance(callput, (int, np.integer)):
        raise TypeError(
            f"callput must be an integer (+1 call, -1 put), got {type(callput).__name__}"
        )
    cdef signed char cp_norm = 1 if callput >= 0 else -1
    cdef Py_ssize_t n_steps = _validate_nsteps_bbsr(nsteps)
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
    cdef Py_ssize_t bad_n = n_steps
    cdef int status = BBS_OK

    if n_steps <= _STACK_NSTEPS_LIMIT:
        V_buf = stack_buf
        S_even_buf = stack_buf + n_steps
        S_odd_buf = stack_buf + 2 * n_steps
        with nogil:
            status = _crr_bbsr_single_nogil(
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
                &bad_n,
            )
    else:
        buf = _alloc_workspace(n_steps)
        try:
            V_buf = buf
            S_even_buf = buf + n_steps
            S_odd_buf = buf + 2 * n_steps
            with nogil:
                status = _crr_bbsr_single_nogil(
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
                    &bad_n,
                )
        finally:
            free(buf)

    if status != BBS_OK:
        _raise_bbsr_error(status, -1, out_bad_p, bad_n, S0, K, r, time, vola, q)

    return out_price


def price_batch_crr_bbsr(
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
    """Price a batch of options using compiled CRR-BBSR in a single nogil loop.

    Reuses one flat O(N) workspace of (3*nsteps - 1) doubles across both the
    N-step and (N/2)-step BBS evaluations for all M contracts.

    Returns
    -------
    numpy.ndarray
        Contiguous 1D float64 array of option prices of length M.
    """
    cdef Py_ssize_t n_steps = _validate_nsteps_bbsr(nsteps)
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
    cdef Py_ssize_t last_bad_n = n_steps
    cdef Py_ssize_t err_bad_n = n_steps

    try:
        with nogil:
            for i in range(M):
                status = _crr_bbsr_single_nogil(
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
                    &last_bad_n,
                )
                if status != BBS_OK:
                    err_status = status
                    err_idx = i
                    err_p = last_p
                    err_bad_n = last_bad_n
                    break
    finally:
        free(buf)

    if err_status != BBS_OK:
        _raise_bbsr_error(
            err_status,
            err_idx,
            err_p,
            err_bad_n,
            s_ptr_in[err_idx * s_step],
            k_ptr_in[err_idx * k_step],
            r_ptr_in[err_idx * r_step],
            t_ptr_in[err_idx * t_step],
            sig_ptr_in[err_idx * sig_step],
            q_ptr_in[err_idx * q_step],
        )

    return out
