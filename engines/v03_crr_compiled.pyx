# cython: language_level=3
# cython: boundscheck=False
# cython: wraparound=False
# cython: cdivision=True
# cython: initializedcheck=False
# cython: nonecheck=False
"""Step 4: Compiled single-core naive CRR binomial tree pricer (Cython).

Isolates pure single-core compilation speedup over v01_crr_pure_python.py by
porting the exact naive 1D CRR backward-induction loop into compiled Cython
code with:
  - Outward multiplicative parity-split underlying lattice (S_even, S_odd)
  - Branch-hoisted in-place 1D backward induction using NaN-propagating
    ternaries only
  - Single-call nogil batch wrapper reusing one flat O(N) double* workspace
"""

from libc.math cimport exp, sqrt, isfinite
from libc.stdint cimport SIZE_MAX
from libc.stdlib cimport malloc, free

import numpy as np


cdef enum CrrStatus:
    CRR_OK = 0
    CRR_ERR_INVALID_INPUT = -1
    CRR_ERR_INVALID_PROB = -2
    CRR_ERR_OVERFLOW = -3


cdef Py_ssize_t _STACK_NSTEPS_LIMIT = 1024


cdef double* _alloc_workspace(Py_ssize_t nsteps) except NULL:
    """Allocate a contiguous (3*nsteps + 2) double workspace with size_t guards."""
    cdef size_t n_u = <size_t>nsteps
    if n_u > (SIZE_MAX // sizeof(double) - 2) // 3:
        raise MemoryError(f"nsteps={nsteps} is too large to allocate workspace")
    cdef size_t nbytes = (n_u * 3 + 2) * sizeof(double)
    cdef double* buf = <double*>malloc(nbytes)
    if buf == NULL:
        raise MemoryError(f"failed to allocate {nbytes} bytes for CRR workspace")
    return buf


cdef int _crr_single_nogil(
    signed char callput,
    double S0,
    double K,
    double r,
    double time,
    double vola,
    double q,
    Py_ssize_t nsteps,
    bint is_american,
    double* V,
    double* S_even,
    double* S_odd,
    double* out_price,
    double* out_p,
) noexcept nogil:
    """Core single-contract naive CRR kernel executed completely without the GIL."""
    cdef bint is_call
    cdef double dt, u, d, growth, p, disc, p_u, p_d
    cdef double cur_up, cur_dn, cont, intrinsic
    cdef double* s_ptr
    cdef Py_ssize_t m, idx_up, idx_dn, step, offset, k

    # 1. Finiteness and base domain checks BEFORE any short-circuit.
    if not (
        isfinite(S0)
        and isfinite(K)
        and isfinite(r)
        and isfinite(time)
        and isfinite(vola)
        and isfinite(q)
    ):
        return CRR_ERR_INVALID_INPUT
    if S0 <= 0.0 or K < 0.0 or time < 0.0 or vola < 0.0:
        return CRR_ERR_INVALID_INPUT

    is_call = callput >= 0

    # 2. Zero-maturity short-circuit (exact intrinsic value).
    if time == 0.0:
        intrinsic = (S0 - K) if is_call else (K - S0)
        out_price[0] = 0.0 if intrinsic < 0.0 else intrinsic
        return CRR_OK

    # 3. Strict positive volatility required for time > 0.
    if vola <= 0.0:
        return CRR_ERR_INVALID_INPUT

    # 4. CRR lattice step factors and overflow/degeneracy guards.
    dt = time / <double>nsteps
    u = exp(vola * sqrt(dt))
    if not isfinite(u):
        return CRR_ERR_OVERFLOW
    d = 1.0 / u
    if not (u > d):
        return CRR_ERR_INVALID_INPUT

    # 5. Growth factor and risk-neutral probability p in (0, 1).
    growth = exp((r - q) * dt)
    if not isfinite(growth):
        return CRR_ERR_OVERFLOW
    p = (growth - d) / (u - d)
    if not (p > 0.0 and p < 1.0):
        out_p[0] = p
        return CRR_ERR_INVALID_PROB

    # 6. Discounted risk-neutral weights and overflow guard.
    disc = exp(-r * dt)
    p_u = disc * p
    p_d = disc * (1.0 - p)
    if not (isfinite(disc) and isfinite(p_u) and isfinite(p_d)):
        return CRR_ERR_OVERFLOW

    # 7. Outward multiplicative fill of parity-split underlying lattice.
    # Center exponent m = 0 sits at lattice index nsteps.
    if (nsteps & 1) == 0:
        S_even[nsteps >> 1] = S0
    else:
        S_odd[nsteps >> 1] = S0

    cur_up = S0
    cur_dn = S0
    for m in range(1, nsteps + 1):
        cur_up *= u
        cur_dn *= d
        idx_up = nsteps + m
        idx_dn = nsteps - m
        if (idx_up & 1) == 0:
            S_even[idx_up >> 1] = cur_up
            S_even[idx_dn >> 1] = cur_dn
        else:
            S_odd[idx_up >> 1] = cur_up
            S_odd[idx_dn >> 1] = cur_dn

    if not isfinite(cur_up):
        return CRR_ERR_OVERFLOW

    # 8. Terminal payoffs at step N (offset = 0, even -> S_even[0..nsteps]).
    # Uses NaN-propagating ternaries strictly.
    if is_call:
        for k in range(nsteps + 1):
            intrinsic = S_even[k] - K
            V[k] = 0.0 if intrinsic < 0.0 else intrinsic
    else:
        for k in range(nsteps + 1):
            intrinsic = K - S_even[k]
            V[k] = 0.0 if intrinsic < 0.0 else intrinsic

    # 9. Branch-hoisted in-place 1D backward induction from N-1 down to 0.
    if not is_american:
        for step in range(nsteps - 1, -1, -1):
            for k in range(step + 1):
                V[k] = p_u * V[k + 1] + p_d * V[k]
    elif is_call:
        for step in range(nsteps - 1, -1, -1):
            offset = nsteps - step
            if (offset & 1) == 0:
                s_ptr = S_even + (offset >> 1)
            else:
                s_ptr = S_odd + (offset >> 1)
            for k in range(step + 1):
                cont = p_u * V[k + 1] + p_d * V[k]
                intrinsic = s_ptr[k] - K
                V[k] = intrinsic if cont < intrinsic else cont
    else:
        for step in range(nsteps - 1, -1, -1):
            offset = nsteps - step
            if (offset & 1) == 0:
                s_ptr = S_even + (offset >> 1)
            else:
                s_ptr = S_odd + (offset >> 1)
            for k in range(step + 1):
                cont = p_u * V[k + 1] + p_d * V[k]
                intrinsic = K - s_ptr[k]
                V[k] = intrinsic if cont < intrinsic else cont

    if not isfinite(V[0]):
        return CRR_ERR_OVERFLOW

    out_price[0] = V[0]
    return CRR_OK


cdef Py_ssize_t _validate_nsteps(object nsteps) except -1:
    """Validate nsteps is an integer (not bool) >= 1 and convert to Py_ssize_t."""
    if isinstance(nsteps, (bool, np.bool_)) or not isinstance(nsteps, (int, np.integer)):
        raise TypeError(f"nsteps must be an integer, got {type(nsteps).__name__}")
    cdef Py_ssize_t n = <Py_ssize_t>int(nsteps)
    if n < 1:
        raise ValueError(f"nsteps must be at least 1, got {n}")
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


cdef void _raise_crr_error(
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
    """Raise a descriptive ValueError for a failed _crr_single_nogil status code."""
    prefix = f"at batch index {idx}: " if idx >= 0 else ""
    if status == CRR_ERR_INVALID_PROB:
        raise ValueError(
            f"{prefix}risk-neutral probability {p_val} outside (0, 1) "
            f"for nsteps={nsteps} (S0={S0}, K={K}, r={r}, T={time}, "
            f"sigma={vola}, q={q}); increase nsteps"
        )
    if status == CRR_ERR_OVERFLOW:
        raise ValueError(
            f"{prefix}numerical overflow during CRR pricing "
            f"(S0={S0}, K={K}, r={r}, T={time}, sigma={vola}, q={q}, nsteps={nsteps})"
        )
    raise ValueError(
        f"{prefix}invalid CRR input parameters "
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


def crr_compiled(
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
    """Price a single European or American option with compiled naive CRR.

    Parameters
    ----------
    callput : int
        +1 for a call, -1 for a put (non-negative treated as call).
    S0 : float
        Initial underlying price.
    K : float
        Strike price.
    r : float
        Continuously compounded risk-free interest rate.
    time : float
        Time to expiration in years.
    vola : float
        Annualized volatility (sigma).
    divrate : float, default 0.0
        Continuous dividend yield.
    borrow_cost : float, default 0.0
        Continuous borrow cost added to divrate to form total yield q.
    nsteps : int, default 100
        Number of binomial time steps N (>= 1).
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
    cdef Py_ssize_t n_steps = _validate_nsteps(nsteps)
    cdef bint is_american = _validate_exercise(exercise)

    if not (isfinite(divrate) and isfinite(borrow_cost)):
        raise ValueError(
            f"divrate and borrow_cost must be finite, got divrate={divrate}, "
            f"borrow_cost={borrow_cost}"
        )
    cdef double q = divrate + borrow_cost

    cdef double stack_buf[3074]
    cdef double* buf = NULL
    cdef double* V_buf
    cdef double* S_even_buf
    cdef double* S_odd_buf
    cdef double out_price = 0.0
    cdef double out_p = 0.0
    cdef int status = CRR_OK

    if n_steps <= _STACK_NSTEPS_LIMIT:
        V_buf = stack_buf
        S_even_buf = stack_buf + (n_steps + 1)
        S_odd_buf = stack_buf + (2 * n_steps + 2)
        with nogil:
            status = _crr_single_nogil(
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
                &out_p,
            )
    else:
        buf = _alloc_workspace(n_steps)
        try:
            V_buf = buf
            S_even_buf = buf + (n_steps + 1)
            S_odd_buf = buf + (2 * n_steps + 2)
            with nogil:
                status = _crr_single_nogil(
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
                    &out_p,
                )
        finally:
            free(buf)

    if status != CRR_OK:
        _raise_crr_error(status, -1, out_p, n_steps, S0, K, r, time, vola, q)

    return out_price


def price_batch_compiled(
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
    """Price a batch of options in a single nogil Cython call reusing one O(N) workspace.

    Each parameter may be a 1D array of length M or a broadcastable scalar /
    length-1 array. Empty batches (length 0 combined only with length 0 or 1)
    return an empty float64 array of shape (0,).

    Returns
    -------
    numpy.ndarray
        Contiguous 1D float64 array of option prices of length M.
    """
    cdef Py_ssize_t n_steps = _validate_nsteps(nsteps)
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
    cdef double* S_even_buf = buf + (n_steps + 1)
    cdef double* S_odd_buf = buf + (2 * n_steps + 2)

    cdef Py_ssize_t i
    cdef int status = CRR_OK
    cdef int err_status = CRR_OK
    cdef Py_ssize_t err_idx = -1
    cdef double last_p = 0.0
    cdef double err_p = 0.0

    try:
        with nogil:
            for i in range(M):
                status = _crr_single_nogil(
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
                if status != CRR_OK:
                    err_status = status
                    err_idx = i
                    err_p = last_p
                    break
    finally:
        free(buf)

    if err_status != CRR_OK:
        _raise_crr_error(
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
