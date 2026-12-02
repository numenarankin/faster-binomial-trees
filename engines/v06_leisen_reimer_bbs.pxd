# cython: language_level=3
"""Cython declaration header for v06_leisen_reimer_bbs (Leisen-Reimer 1996).

Exports C-level nogil Peizer-Pratt Method 2 tail evaluation, joint 2-branch
stabilized LR parameterization, and single-option pricing kernels for direct
cimport reuse in downstream steps (Steps 7 and 8).
"""

cdef enum:
    STATUS_OK = 0
    STATUS_INVALID_INPUT = 1
    STATUS_DEGENERATE_TREE = 2

cdef void pp_method2_tail_c(
    double z,
    int nsteps,
    double* h_out,
    double* one_minus_h_out,
    double* log_h_out,
    double* log_1mh_out,
    double* alpha_out,
) noexcept nogil

cdef int lr_params_c(
    double S0,
    double K,
    double r,
    double q,
    double sigma,
    double T,
    int nsteps,
    double* u_out,
    double* d_out,
    double* p_out,
    double* qp_out,
) noexcept nogil

cdef int lr_price_single_c(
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
