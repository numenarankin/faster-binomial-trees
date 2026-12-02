# cython: language_level=3
"""Cython declaration header for v04_crr_bbs (Broadie-Detemple Terminal BS).

Exports the shared status enum, NaN-propagating clamp helpers, inlined 1-step
Black-Scholes primitives, and the single-option CRR-BBS nogil kernel so
v04b_crr_bbsr.pyx shares the exact compiled math without duplicating code or
re-acquiring the GIL.
"""

from libc.math cimport erfc

cdef enum BbsStatus:
    BBS_OK = 0
    BBS_ERR_INVALID_INPUT = -1
    BBS_ERR_INVALID_PROB = -2
    BBS_ERR_OVERFLOW = -3


cdef inline double _max0(double x) noexcept nogil:
    # NaN-propagating lower zero clamp: returns NaN when x is NaN.
    return 0.0 if x < 0.0 else x


cdef inline double _clamp_lower(double val, double lb) noexcept nogil:
    # NaN-propagating lower bound clamp: returns val when val is NaN.
    return lb if val < lb else val


cdef inline double _bs_from_d1_d2_nogil(
    double xi,
    double S_q,
    double K_r,
    double d1,
    double d2,
) noexcept nogil:
    cdef double INV_SQRT_2 = 0.70710678118654752440
    cdef double otm
    if d1 < -12.0:
        return 0.0 if xi > 0.0 else _max0(K_r - S_q)
    if d2 > 12.0:
        return _max0(S_q - K_r) if xi > 0.0 else 0.0
    if S_q >= K_r:
        otm = _max0(
            K_r * 0.5 * erfc(d2 * INV_SQRT_2)
            - S_q * 0.5 * erfc(d1 * INV_SQRT_2)
        )
        return (S_q - K_r) + otm if xi > 0.0 else otm
    else:
        otm = _max0(
            S_q * 0.5 * erfc(-d1 * INV_SQRT_2)
            - K_r * 0.5 * erfc(-d2 * INV_SQRT_2)
        )
        return otm if xi > 0.0 else (K_r - S_q) + otm


cdef double _bs_one_step_nogil(
    double xi,
    double S,
    double K,
    double r,
    double q,
    double sigma,
    double dt,
) noexcept nogil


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
) noexcept nogil
