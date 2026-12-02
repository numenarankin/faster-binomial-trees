# cython: language_level=3
"""Cython declaration header for v05_tian (Tian 1993 moment-matching binomial tree).

Exports C-level nogil parameter, Black-Scholes, and single-option pricing
kernels for direct cimport reuse in downstream steps (Steps 7 and 8).
"""

cdef enum:
    STATUS_OK = 0
    STATUS_INVALID_INPUT = 1
    STATUS_DEGENERATE_TREE = 2

cdef int tian_params_c(
    double r,
    double q,
    double sigma,
    double dt,
    double* u_out,
    double* d_out,
    double* p_out,
) noexcept nogil

cdef double bs_price_c(
    double xi,
    double S,
    double K,
    double r,
    double q,
    double sigma,
    double T,
) noexcept nogil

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
) noexcept nogil
