# cython: language_level=3
# cython: boundscheck=False
# cython: wraparound=False
# cython: cdivision=True
# cython: nonecheck=False
# cython: initializedcheck=False
"""Step 14 (v14): Combined Stacked Leisen-Reimer + Richardson Engine.

Integrates all four Wave 1 enhancements onto the verified Step 8/9 plain
Leisen-Reimer + generalized Richardson baseline (`v09_batch_parallel_lr`):
  - Step 10 (`v10`): Per-contract adaptive odd-N doubling ladder with
    Lagrange-optimal "l2" / "uniform" stopping, O(1) analytic short-circuits
    (Merton/European BS, perpetual immediate-exercise certificate, Kim-Jacka +
    Merton-sandwich EEP bound), unclamped step-0 root-continuation Richardson
    guard, and rung-0 Peizer-Pratt saturation Tian latch.
  - Step 11 (`v11`): Chen-Joshi dynamic OTM tolerance truncation + exact
    zero-payoff cone trimming with O(1) analytic terminal strike-crossing
    locator and adaptive-coupled tolerance law c_eff(tol, otm_eps, mode).
  - Step 12 (`v12`): Hybrid-core thread budgeting (default cap 14 Compute-Tile
    cores when omp_get_max_threads() >= 18 and OMP_NUM_THREADS is unset),
    O(n) zero-transcendental bucketed LPT counting sort (16-bucket adaptive /
    8-bucket fixed-N), per-thread region-scoped MXCSR FTZ/DAZ save/enable/restore,
    and AVX2 FMA contraction via -ffp-contract=fast (strictly no -ffast-math).
  - Step 13 (`v13`): K-step register fusion (fuse_k in {1, 2, 3, 4}, default 4)
    in European/Merton, Permanent Cone Exit, and active American Zone 3 sweeps,
    paired with a runtime-certified O(K^2) stack boundary triangle and a uniform
    K-double zero sentinel halo invariant.

All clamps use NaN-propagating ternaries (strictly zero C99 fmax).
"""

import math
import os

from libc.math cimport HUGE_VAL, NAN, ceil, exp, fabs, floor, isfinite, log, sqrt
from libc.stdint cimport int8_t, int32_t, uint32_t
from libc.stdlib cimport free, getenv, malloc
from openmp cimport omp_get_max_threads

import numpy as np
cimport numpy as cnp

from v04_crr_bbs cimport _bs_from_d1_d2_nogil
from v05_tian cimport tian_params_c
from v06_leisen_reimer_bbs cimport lr_params_c

cdef long long _PARALLEL_WORK_THRESHOLD = 65536
cdef Py_ssize_t _MAX_ALLOWED_N = 65535

cdef enum:
    REASON_INVALID = 0
    REASON_DEGENERATE = 1
    REASON_MERTON_BS = 2
    REASON_PERPETUAL_EX = 3
    REASON_EEP_BOUND = 4
    REASON_CONVERGED = 5
    REASON_HIT_NMAX = 6
    REASON_FIXED_N = 7

_REASON_NAMES = (
    "invalid",
    "degenerate",
    "merton_bs",
    "perpetual_ex",
    "eep_bound",
    "converged",
    "hit_nmax",
    "fixed_n",
)

cdef enum OtmEpsMode:
    OTM_EPS_ZERO = 0
    OTM_EPS_FIXED = 1
    OTM_EPS_INV_N2 = 2
    OTM_EPS_INV_N3 = 3


cdef extern from *:
    """
    #include <stdint.h>
    #include <stddef.h>
    #include <omp.h>

    #if defined(__GNUC__) || defined(__clang__)
      #define V14_NOINLINE __attribute__((noinline))
    #else
      #define V14_NOINLINE
    #endif

    #if defined(__SSE__) || defined(__x86_64__) || defined(_M_X64)
      #include <xmmintrin.h>
      #if defined(__SSE3__) || defined(__AVX__)
        #include <pmmintrin.h>
      #endif
      #ifndef _MM_FLUSH_ZERO_ON
        #define _MM_FLUSH_ZERO_ON 0x8000u
      #endif
      #ifndef _MM_DENORMALS_ZERO_ON
        #define _MM_DENORMALS_ZERO_ON 0x0040u
      #endif
      #define V14_HAS_MXCSR 1
      static inline uint32_t v14_mxcsr_get(void) {
          return (uint32_t)_mm_getcsr();
      }
      static inline uint32_t v14_mxcsr_enable_ftz_daz(void) {
          uint32_t saved = (uint32_t)_mm_getcsr();
          uint32_t mask = (uint32_t)_MM_FLUSH_ZERO_ON;
      #if defined(__SSE3__) || defined(__AVX__)
          mask |= (uint32_t)_MM_DENORMALS_ZERO_ON;
      #endif
          _mm_setcsr((unsigned int)(saved | mask));
          return saved;
      }
      static inline void v14_mxcsr_restore(uint32_t saved) {
          _mm_setcsr((unsigned int)saved);
      }
    #else
      #define V14_HAS_MXCSR 0
      static inline uint32_t v14_mxcsr_get(void) { return 0u; }
      static inline uint32_t v14_mxcsr_enable_ftz_daz(void) { return 0u; }
      static inline void v14_mxcsr_restore(uint32_t saved) { (void)saved; }
    #endif

    #ifndef V14_FP_CONTRACT_FAST
      #define V14_FP_CONTRACT_FAST 0
    #endif

    typedef struct {
        const signed char* cp_ptr;
        const double* S_ptr;
        const double* K_ptr;
        const double* r_ptr;
        const double* T_ptr;
        const double* sig_ptr;
        const double* q_ptr;
        Py_ssize_t nsteps;
        Py_ssize_t n_half;
        Py_ssize_t n_min;
        Py_ssize_t n_max;
        double tol;
        double l2_n_ref;
        double kappa_dv;
        double otm_c_eff;
        int is_american;
        int use_boundary;
        int use_adaptive;
        int tol_mode_id;
        int use_analytic_sc;
        int use_root_cont_guard;
        int pp_plateau_fallback;
        int use_truncation;
        int otm_eps_mode_id;
        int fuse_k;
        int min_fuse_len;
        int fuse_zone3;
    } V14BatchCtx;

    typedef double (*v14_eval_fn)(
        Py_ssize_t orig_idx,
        const V14BatchCtx* ctx,
        double* V,
        double* d_pow,
        double* ratio_pow,
        int* n_used_out,
        signed char* reason_out,
        int* pp_fb_out
    );

    static V14_NOINLINE int v14_serial_dispatch(
        Py_ssize_t n,
        const Py_ssize_t* order,
        const V14BatchCtx* ctx,
        v14_eval_fn eval_fn,
        double* ws_d,
        Py_ssize_t sub_len,
        double* out_ptr,
        int32_t* n_used_ptr,
        int8_t* reason_ptr,
        int use_ftz_daz
    ) {
        uint32_t saved_mxcsr = 0u;
        double* V_loc = ws_d;
        double* d_loc = ws_d + sub_len;
        double* r_loc = ws_d + 2 * sub_len;
        int local_n_used = 0;
        int local_pp_fb = 0;
        int total_pp_fb = 0;
        signed char local_reason = 0;
        Py_ssize_t k;

        if (use_ftz_daz) {
            saved_mxcsr = v14_mxcsr_enable_ftz_daz();
        }
        for (k = 0; k < n; ++k) {
            Py_ssize_t idx = (order != NULL) ? order[k] : k;
            local_pp_fb = 0;
            out_ptr[idx] = eval_fn(
                idx, ctx, V_loc, d_loc, r_loc,
                &local_n_used, &local_reason, &local_pp_fb
            );
            if (n_used_ptr != NULL) {
                n_used_ptr[idx] = (int32_t)local_n_used;
                reason_ptr[idx] = (int8_t)local_reason;
            }
            total_pp_fb += local_pp_fb;
        }
        if (use_ftz_daz) {
            v14_mxcsr_restore(saved_mxcsr);
        }
        return total_pp_fb;
    }

    static inline int v14_omp_dispatch(
        Py_ssize_t n,
        const Py_ssize_t* order,
        const V14BatchCtx* ctx,
        v14_eval_fn eval_fn,
        double* ws_d,
        Py_ssize_t stride_d,
        Py_ssize_t sub_len,
        double* out_ptr,
        int32_t* n_used_ptr,
        int8_t* reason_ptr,
        int n_slots,
        int sched_id,
        int chunk_size,
        int use_ftz_daz
    ) {
        int total_pp_fb = 0;
        #pragma omp parallel num_threads(n_slots) reduction(+:total_pp_fb)
        {
            uint32_t saved_mxcsr = 0u;
            if (use_ftz_daz) {
                saved_mxcsr = v14_mxcsr_enable_ftz_daz();
            }
            int tid = omp_get_thread_num();
            double* base = ws_d + (Py_ssize_t)tid * stride_d;
            double* V_loc = base;
            double* d_loc = base + sub_len;
            double* r_loc = base + 2 * sub_len;
            int local_n_used = 0;
            int local_pp_fb = 0;
            signed char local_reason = 0;
            Py_ssize_t k;

            if (sched_id == 1) {
                #pragma omp for schedule(dynamic, chunk_size) nowait
                for (k = 0; k < n; ++k) {
                    Py_ssize_t idx = (order != NULL) ? order[k] : k;
                    local_pp_fb = 0;
                    out_ptr[idx] = eval_fn(
                        idx, ctx, V_loc, d_loc, r_loc,
                        &local_n_used, &local_reason, &local_pp_fb
                    );
                    if (n_used_ptr != NULL) {
                        n_used_ptr[idx] = (int32_t)local_n_used;
                        reason_ptr[idx] = (int8_t)local_reason;
                    }
                    total_pp_fb += local_pp_fb;
                }
            } else if (sched_id == 0) {
                #pragma omp for schedule(guided, chunk_size) nowait
                for (k = 0; k < n; ++k) {
                    Py_ssize_t idx = (order != NULL) ? order[k] : k;
                    local_pp_fb = 0;
                    out_ptr[idx] = eval_fn(
                        idx, ctx, V_loc, d_loc, r_loc,
                        &local_n_used, &local_reason, &local_pp_fb
                    );
                    if (n_used_ptr != NULL) {
                        n_used_ptr[idx] = (int32_t)local_n_used;
                        reason_ptr[idx] = (int8_t)local_reason;
                    }
                    total_pp_fb += local_pp_fb;
                }
            } else {
                #pragma omp for schedule(static, chunk_size) nowait
                for (k = 0; k < n; ++k) {
                    Py_ssize_t idx = (order != NULL) ? order[k] : k;
                    local_pp_fb = 0;
                    out_ptr[idx] = eval_fn(
                        idx, ctx, V_loc, d_loc, r_loc,
                        &local_n_used, &local_reason, &local_pp_fb
                    );
                    if (n_used_ptr != NULL) {
                        n_used_ptr[idx] = (int32_t)local_n_used;
                        reason_ptr[idx] = (int8_t)local_reason;
                    }
                    total_pp_fb += local_pp_fb;
                }
            }

            if (use_ftz_daz) {
                v14_mxcsr_restore(saved_mxcsr);
            }
        }
        return total_pp_fb;
    }

    static inline void v14_probe_mxcsr_omp(
        int requested,
        int use_ftz_daz,
        int* actual_out,
        uint32_t* before_arr,
        uint32_t* during_arr,
        uint32_t* after_arr
    ) {
        int actual_local = 0;
        #pragma omp parallel num_threads(requested)
        {
            int tid = omp_get_thread_num();
            if (tid == 0) {
                actual_local = omp_get_num_threads();
            }
            uint32_t b = v14_mxcsr_get();
            uint32_t saved = b;
            if (use_ftz_daz) {
                saved = v14_mxcsr_enable_ftz_daz();
            }
            uint32_t d = v14_mxcsr_get();
            #pragma omp barrier
            if (use_ftz_daz) {
                v14_mxcsr_restore(saved);
            }
            uint32_t a = v14_mxcsr_get();
            if (tid < requested) {
                before_arr[tid] = b;
                during_arr[tid] = d;
                after_arr[tid] = a;
            }
        }
        *actual_out = actual_local;
    }
    """
    int V14_HAS_MXCSR
    int V14_FP_CONTRACT_FAST
    ctypedef struct V14BatchCtx:
        const signed char* cp_ptr
        const double* S_ptr
        const double* K_ptr
        const double* r_ptr
        const double* T_ptr
        const double* sig_ptr
        const double* q_ptr
        Py_ssize_t nsteps
        Py_ssize_t n_half
        Py_ssize_t n_min
        Py_ssize_t n_max
        double tol
        double l2_n_ref
        double kappa_dv
        double otm_c_eff
        int is_american
        int use_boundary
        int use_adaptive
        int tol_mode_id
        int use_analytic_sc
        int use_root_cont_guard
        int pp_plateau_fallback
        int use_truncation
        int otm_eps_mode_id
        int fuse_k
        int min_fuse_len
        int fuse_zone3
    ctypedef double (*v14_eval_fn)(
        Py_ssize_t orig_idx,
        const V14BatchCtx* ctx,
        double* V,
        double* d_pow,
        double* ratio_pow,
        int* n_used_out,
        signed char* reason_out,
        int* pp_fb_out,
    ) noexcept nogil
    uint32_t v14_mxcsr_get() noexcept nogil
    uint32_t v14_mxcsr_enable_ftz_daz() noexcept nogil
    void v14_mxcsr_restore(uint32_t saved) noexcept nogil
    int v14_serial_dispatch(
        Py_ssize_t n,
        const Py_ssize_t* order,
        const V14BatchCtx* ctx,
        v14_eval_fn eval_fn,
        double* ws_d,
        Py_ssize_t sub_len,
        double* out_ptr,
        int32_t* n_used_ptr,
        int8_t* reason_ptr,
        int use_ftz_daz,
    ) noexcept nogil
    int v14_omp_dispatch(
        Py_ssize_t n,
        const Py_ssize_t* order,
        const V14BatchCtx* ctx,
        v14_eval_fn eval_fn,
        double* ws_d,
        Py_ssize_t stride_d,
        Py_ssize_t sub_len,
        double* out_ptr,
        int32_t* n_used_ptr,
        int8_t* reason_ptr,
        int n_slots,
        int sched_id,
        int chunk_size,
        int use_ftz_daz,
    ) noexcept nogil
    void v14_probe_mxcsr_omp(
        int requested,
        int use_ftz_daz,
        int* actual_out,
        uint32_t* before_arr,
        uint32_t* during_arr,
        uint32_t* after_arr,
    ) noexcept nogil


# =============================================================================
# NaN-Propagating Clamps & Shared Scalar Primitives
# =============================================================================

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


cdef inline bint _is_merton_no_exercise(bint is_call, double r, double q) noexcept nogil:
    if is_call:
        return q <= 0.0 and r >= 0.0
    return r <= 0.0 and q >= 0.0


cdef inline bint _is_perpetual_immediate_exercise(
    bint is_call,
    double S0,
    double K,
    double r,
    double q,
    double sigma,
) noexcept nogil:
    """Exact perpetual American immediate-exercise certificate with underflow/overflow guards."""
    cdef double sig2, inv_sig2, b, two_r_inv, disc_arg, d
    cdef double denom, beta_plus, beta_minus, s_star

    if is_call:
        if not (q > 0.0 and r >= 0.0):
            return False
    else:
        if not (r > 0.0 and q >= 0.0):
            return False

    sig2 = sigma * sigma
    if not (sig2 > 0.0 and isfinite(sig2)):
        return False

    inv_sig2 = 1.0 / sig2
    b = (r - q) * inv_sig2 - 0.5
    two_r_inv = (2.0 * r) * inv_sig2
    disc_arg = b * b + two_r_inv
    if not (
        isfinite(inv_sig2)
        and isfinite(b)
        and isfinite(two_r_inv)
        and isfinite(disc_arg)
        and disc_arg >= 0.0
    ):
        return False

    d = sqrt(disc_arg)
    if not isfinite(d):
        return False

    if is_call:
        if b <= 0.0:
            beta_plus = -b + d
        else:
            denom = b + d
            if not (denom > 0.0 and isfinite(denom)):
                return False
            beta_plus = two_r_inv / denom
        if not (isfinite(beta_plus) and beta_plus > 1.0 + 1e-12):
            return False
        s_star = K * (beta_plus / (beta_plus - 1.0))
        if not (isfinite(s_star) and s_star > 0.0):
            return False
        return S0 >= s_star * (1.0 + 1e-12)
    else:
        if b >= 0.0:
            beta_minus = -(b + d)
        else:
            denom = d - b
            if not (denom > 0.0 and isfinite(denom)):
                return False
            beta_minus = -two_r_inv / denom
        if not (isfinite(beta_minus) and beta_minus < -1e-12):
            return False
        s_star = K * (beta_minus / (beta_minus - 1.0))
        if not (isfinite(s_star) and s_star > 0.0):
            return False
        return S0 <= s_star * (1.0 - 1e-12)


cdef inline double _compute_eep_upper_bound(
    bint is_call,
    double S0,
    double K,
    double r,
    double q,
    double sigma,
    double T,
    double v_eu,
) noexcept nogil:
    """Rigorous min(Merton-sandwich, Kim-Jacka) early-exercise premium upper bound (r >= 0, q >= 0)."""
    cdef double v_ub, b_merton, b_kim = HUGE_VAL, k_eff, v_kim, b_kim_cand

    if not isfinite(v_eu):
        return NAN

    if is_call:
        v_ub = _bs_exact_nogil(1.0, S0, K, r, 0.0, sigma, T)
    else:
        v_ub = _bs_exact_nogil(-1.0, S0, K, 0.0, q, sigma, T)
    b_merton = _max0(v_ub - v_eu)

    if is_call and r >= q and q > 0.0:
        k_eff = (r / q) * K
        if k_eff > 0.0 and isfinite(k_eff):
            v_kim = _bs_exact_nogil(1.0, S0, k_eff, r, 0.0, sigma, T)
            b_kim_cand = (q * T) * v_kim
            if isfinite(b_kim_cand) and b_kim_cand >= 0.0:
                b_kim = b_kim_cand
    elif (not is_call) and q >= r and r > 0.0:
        k_eff = (r / q) * K
        if k_eff > 0.0 and isfinite(k_eff):
            v_kim = _bs_exact_nogil(-1.0, S0, k_eff, 0.0, q, sigma, T)
            b_kim_cand = (q * T) * v_kim
            if isfinite(b_kim_cand) and b_kim_cand >= 0.0:
                b_kim = b_kim_cand

    if isfinite(b_merton):
        if isfinite(b_kim) and b_kim < b_merton:
            return b_kim
        return b_merton
    if isfinite(b_kim):
        return b_kim
    return NAN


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


# =============================================================================
# Step 11 + Step 14 Adaptive-Coupled OTM Tolerance & Halo Initialization
# =============================================================================

cdef inline double _compute_otm_c_eff_nogil(
    bint use_adaptive,
    bint use_truncation,
    int otm_eps_mode_id,
    double otm_eps,
    double otm_eta,
    double tol,
    int tol_mode_id,
    double l2_n_ref,
    Py_ssize_t n_min,
    Py_ssize_t n_max,
) noexcept nogil:
    """Compute adaptive-coupled OTM numerator c_eff guaranteeing <= otm_eta * thresh_k."""
    cdef Py_ssize_t n0, n1, n2
    cdef double tau_first, denom, coupled

    if (not use_truncation) or otm_eps_mode_id == OTM_EPS_ZERO or otm_eps <= 0.0:
        return 0.0
    if (not use_adaptive) or otm_eps_mode_id == OTM_EPS_FIXED:
        return otm_eps

    n0 = n_min
    n1 = 2 * n0 + 1
    if n1 > n_max:
        n1 = n_max
    n2 = 2 * n1 + 1
    if n2 > n_max:
        n2 = n_max

    if tol_mode_id == 0:
        tau_first = (tol / l2_n_ref) * (<double>n2)
    else:
        tau_first = tol

    if otm_eps_mode_id == OTM_EPS_INV_N2:
        denom = 1.0 / (<double>(n1 - n0))
        if n2 > n1:
            denom += 1.0 / (<double>(n2 - n1))
    else:
        denom = 1.0 / ((<double>n0) * (<double>(n1 - n0)))
        if n2 > n1:
            denom += 1.0 / ((<double>n1) * (<double>(n2 - n1)))

    coupled = (otm_eta * tau_first) / denom
    return otm_eps if otm_eps < coupled else coupled


cdef inline double _compute_otm_eps_nogil(
    double otm_c_eff,
    int eps_mode,
    Py_ssize_t nsteps,
    double S0,
    double K,
    double r,
    double T,
) noexcept nogil:
    """Effective per-step OTM tolerance with micro-scale cap and negative-rate cancellation."""
    cdef double n_d, eps_val, scale_cap, rate_scale
    if eps_mode == OTM_EPS_ZERO or otm_c_eff <= 0.0:
        return 0.0
    n_d = <double>nsteps
    if eps_mode == OTM_EPS_INV_N2:
        eps_val = otm_c_eff / (n_d * n_d)
        scale_cap = 1e-6 * (S0 if S0 < K else K)
        if eps_val > scale_cap:
            eps_val = scale_cap
    elif eps_mode == OTM_EPS_INV_N3:
        eps_val = otm_c_eff / (n_d * n_d * n_d)
        scale_cap = 1e-6 * (S0 if S0 < K else K)
        if eps_val > scale_cap:
            eps_val = scale_cap
    else:
        eps_val = otm_c_eff

    if r < 0.0:
        rate_scale = exp(r * T)
        if isfinite(rate_scale) and rate_scale > 0.0:
            eps_val *= rate_scale
        else:
            eps_val = 0.0
    return eps_val


cdef inline Py_ssize_t _init_terminal_put_otm_halo_nogil(
    double K,
    double log_S0,
    double log_K,
    double log_d,
    double log_ratio,
    Py_ssize_t nsteps,
    double eps_eff,
    int halo_w,
    const double* d_pow,
    const double* ratio_pow,
    double* V,
) noexcept nogil:
    """Fill non-zero terminal put payoffs [0..k_hi], trim <= eps_eff, write K-double zero halo."""
    cdef double s_base = d_pow[nsteps]
    cdef double k_cross_d
    cdef Py_ssize_t k_hi, k, halo_end

    if log_ratio > 0.0:
        k_cross_d = floor((log_K - log_S0 - (<double>nsteps) * log_d) / log_ratio)
        if k_cross_d < 0.0:
            k_hi = -1
        elif k_cross_d >= <double>nsteps:
            k_hi = nsteps
        else:
            k_hi = <Py_ssize_t>k_cross_d
        while k_hi < nsteps and (K - s_base * ratio_pow[k_hi + 1]) > 0.0:
            k_hi += 1
        while k_hi >= 0 and (K - s_base * ratio_pow[k_hi]) <= 0.0:
            k_hi -= 1
    else:
        k_hi = nsteps
        while k_hi >= 0 and (K - s_base * ratio_pow[k_hi]) <= 0.0:
            k_hi -= 1

    while k_hi >= 0 and (K - s_base * ratio_pow[k_hi]) <= eps_eff:
        k_hi -= 1

    if k_hi < 0:
        return -1

    for k in range(k_hi + 1):
        V[k] = K - s_base * ratio_pow[k]
    halo_end = k_hi + halo_w
    if halo_end > nsteps:
        halo_end = nsteps
    for k in range(k_hi + 1, halo_end + 1):
        V[k] = 0.0
    return k_hi


cdef inline Py_ssize_t _init_terminal_call_otm_halo_nogil(
    double K,
    double log_S0,
    double log_K,
    double log_d,
    double log_ratio,
    Py_ssize_t nsteps,
    double eps_eff,
    int halo_w,
    const double* d_pow,
    const double* ratio_pow,
    double* V,
) noexcept nogil:
    """Fill non-zero terminal call payoffs [k_lo..nsteps], trim <= eps_eff, write K-double zero halo."""
    cdef double s_base = d_pow[nsteps]
    cdef double k_cross_d
    cdef Py_ssize_t k_lo, k, halo_lo

    if log_ratio > 0.0:
        k_cross_d = ceil((log_K - log_S0 - (<double>nsteps) * log_d) / log_ratio)
        if k_cross_d <= 0.0:
            k_lo = 0
        elif k_cross_d > <double>nsteps:
            k_lo = nsteps + 1
        else:
            k_lo = <Py_ssize_t>k_cross_d
        while k_lo > 0 and (s_base * ratio_pow[k_lo - 1] - K) > 0.0:
            k_lo -= 1
        while k_lo <= nsteps and (s_base * ratio_pow[k_lo] - K) <= 0.0:
            k_lo += 1
    else:
        k_lo = 0
        while k_lo <= nsteps and (s_base * ratio_pow[k_lo] - K) <= 0.0:
            k_lo += 1

    while k_lo <= nsteps and (s_base * ratio_pow[k_lo] - K) <= eps_eff:
        k_lo += 1

    if k_lo > nsteps:
        return nsteps + 1

    for k in range(k_lo, nsteps + 1):
        V[k] = s_base * ratio_pow[k] - K
    halo_lo = k_lo - halo_w
    if halo_lo < 0:
        halo_lo = 0
    for k in range(halo_lo, k_lo):
        V[k] = 0.0
    return k_lo


# =============================================================================
# Step 13 K-Step Register-Fused Continuation Sweeps
# =============================================================================

cdef inline bint _compute_fused_weights_nogil(
    double w_u,
    double w_d,
    int fuse_k,
    double* w0_out,
    double* w1_out,
    double* w2_out,
    double* w3_out,
    double* w4_out,
) noexcept nogil:
    """Compute exact K-step binomial stencil weights with subnormal/overflow guard."""
    cdef long double wu_ld, wd_ld, wd2_ld, wu2_ld
    cdef double w0 = 0.0, w1 = 0.0, w2 = 0.0, w3 = 0.0, w4 = 0.0

    if not (
        fuse_k >= 2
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

    if fuse_k == 4:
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
    elif fuse_k == 3:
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
    int fuse_k,
    double w0,
    double w1,
    double w2,
    double w3,
    double w4,
) noexcept nogil:
    if fuse_k == 4:
        _fuse4_sweep_nogil(V, j_lo, j_hi, w0, w1, w2, w3, w4)
    elif fuse_k == 3:
        _fuse3_sweep_nogil(V, j_lo, j_hi, w0, w1, w2, w3)
    else:
        _fuse2_sweep_nogil(V, j_lo, j_hi, w0, w1, w2)


cdef inline void _pure_cont_tail_otm_fused_nogil(
    double* V,
    Py_ssize_t m,
    bint is_call,
    bint use_truncation,
    double eps_eff,
    Py_ssize_t k_hi,
    Py_ssize_t k_lo,
    int halo_w,
    double w_u,
    double w_d,
    bint can_fuse,
    int fuse_k,
    double w0,
    double w1,
    double w2,
    double w3,
    double w4,
) noexcept nogil:
    """Advance pure continuation layer m down to layer 0 with OTM halo + K-step fusion."""
    cdef Py_ssize_t upper_k, lo_k, j, h, halo_end, halo_lo

    if not is_call:
        if can_fuse:
            while m >= fuse_k:
                upper_k = m - fuse_k
                if use_truncation and k_hi < upper_k:
                    upper_k = k_hi
                if upper_k < 0:
                    V[0] = 0.0
                    return
                _fuse_dispatch_sweep_nogil(V, 0, upper_k + 1, fuse_k, w0, w1, w2, w3, w4)
                m -= fuse_k
                if use_truncation and m > 0:
                    k_hi = upper_k
                    while k_hi >= 0 and V[k_hi] <= eps_eff:
                        k_hi -= 1
                    halo_end = k_hi + halo_w
                    if halo_end > m:
                        halo_end = m
                    for h in range(k_hi + 1, halo_end + 1):
                        V[h] = 0.0
        while m > 0:
            m -= 1
            upper_k = m if (not use_truncation or m < k_hi) else k_hi
            if upper_k < 0:
                V[0] = 0.0
                return
            for j in range(upper_k + 1):
                V[j] = w_u * V[j + 1] + w_d * V[j]
            if use_truncation and m > 0:
                k_hi = upper_k
                while k_hi >= 0 and V[k_hi] <= eps_eff:
                    k_hi -= 1
                if k_hi + 1 <= m:
                    V[k_hi + 1] = 0.0
    else:
        if can_fuse:
            while m >= fuse_k:
                lo_k = (k_lo - fuse_k) if (use_truncation and k_lo > fuse_k) else 0
                if lo_k > m - fuse_k:
                    V[0] = 0.0
                    return
                _fuse_dispatch_sweep_nogil(V, lo_k, m - fuse_k + 1, fuse_k, w0, w1, w2, w3, w4)
                m -= fuse_k
                if use_truncation and m > 0:
                    k_lo = lo_k
                    while k_lo <= m and V[k_lo] <= eps_eff:
                        k_lo += 1
                    halo_lo = k_lo - halo_w
                    if halo_lo < 0:
                        halo_lo = 0
                    for h in range(halo_lo, k_lo):
                        V[h] = 0.0
        while m > 0:
            m -= 1
            lo_k = (k_lo - 1) if (use_truncation and k_lo > 0) else 0
            if lo_k > m:
                V[0] = 0.0
                return
            for j in range(lo_k, m + 1):
                V[j] = w_u * V[j + 1] + w_d * V[j]
            if use_truncation and m > 0:
                k_lo = lo_k
                while k_lo <= m and V[k_lo] <= eps_eff:
                    k_lo += 1
                if k_lo > 0:
                    V[k_lo - 1] = 0.0


# =============================================================================
# Stacked Single-Tree Kernel (Plain LR/Tian + OTM + K-Step Fusion + cont0)
# =============================================================================

cdef double _price_log_space_single_stacked_nogil(
    bint is_call,
    double K,
    double w_u,
    double w_d,
    double log_S0,
    double log_u,
    double log_d,
    Py_ssize_t nsteps,
    bint is_american,
    bint can_fuse,
    int fuse_k,
    double w0,
    double w1,
    double w2,
    double w3,
    double w4,
    double* V,
    double* cont0_out,
) noexcept nogil:
    """Unclamped log-space plain tree evaluation with fused European tail and cont0 capture."""
    cdef double dl = log_u - log_d
    cdef double l0_s, intr, cont
    cdef Py_ssize_t step, k

    l0_s = log_S0 + (<double>nsteps) * log_d
    if is_call:
        for k in range(nsteps + 1):
            V[k] = _max0(exp(l0_s + (<double>k) * dl) - K)
    else:
        for k in range(nsteps + 1):
            V[k] = _max0(K - exp(l0_s + (<double>k) * dl))

    if is_american:
        if is_call:
            for step in range(nsteps - 1, 0, -1):
                l0_s = log_S0 + (<double>step) * log_d
                for k in range(step + 1):
                    cont = w_u * V[k + 1] + w_d * V[k]
                    intr = exp(l0_s + (<double>k) * dl) - K
                    V[k] = intr if cont < intr else cont
            cont = w_u * V[1] + w_d * V[0]
            cont0_out[0] = cont
            intr = exp(log_S0) - K
            V[0] = intr if cont < intr else cont
        else:
            for step in range(nsteps - 1, 0, -1):
                l0_s = log_S0 + (<double>step) * log_d
                for k in range(step + 1):
                    cont = w_u * V[k + 1] + w_d * V[k]
                    intr = K - exp(l0_s + (<double>k) * dl)
                    V[k] = intr if cont < intr else cont
            cont = w_u * V[1] + w_d * V[0]
            cont0_out[0] = cont
            intr = K - exp(log_S0)
            V[0] = intr if cont < intr else cont
    else:
        _pure_cont_tail_otm_fused_nogil(
            V, nsteps, is_call, False, 0.0, nsteps, 0, 1,
            w_u, w_d, can_fuse, fuse_k, w0, w1, w2, w3, w4,
        )
        cont0_out[0] = V[0]

    return V[0]


cdef inline double _stacked_tree_single_nogil(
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
    bint force_tian,
    bint check_pp_plateau,
    bint use_truncation,
    int otm_eps_mode_id,
    double otm_c_eff,
    int fuse_k,
    int min_fuse_len,
    bint fuse_zone3,
    double* V,
    double* d_pow,
    double* ratio_pow,
    double* cont0_out,
    int* used_tian_out,
) noexcept nogil:
    """Single-contract stacked plain LR/Tian tree with OTM halo, K-step fusion, and cont0."""
    cdef int p_status, halo_w
    cdef bint is_call = callput > 0
    cdef bint eff_american, do_prune, can_fuse, can_otm_euro, tri_ok
    cdef double xi = 1.0 if is_call else -1.0
    cdef double dt, u = 0.0, d = 0.0, p = 0.0, qp = 0.0
    cdef double u_t = 0.0, d_t = 0.0, p_t = 0.0, log_u_t, log_d_t, max_log_t
    cdef double disc, w_u, w_d, eps_eff
    cdef double w0 = 0.0, w1 = 0.0, w2 = 0.0, w3 = 0.0, w4 = 0.0
    cdef double log_S0, log_K, log_u, log_d, log_ratio, max_log_s, min_log_s
    cdef double s_base, cont, intr, v_res, v_right, v_left
    cdef double tri[10]
    cdef Py_ssize_t eff_min_fuse, m, step, k, j, jj, h
    cdef Py_ssize_t kstar, new_kstar, stopped_at
    cdef Py_ssize_t k_hi, k_lo, upper, upper_k, lo, lo_k, lim, halo_end, halo_lo
    cdef Py_ssize_t k0, base, k_cur, new_k, j_hi, s, t, idx, r_idx, j_w_lo, j_w_hi

    cont0_out[0] = NAN
    used_tian_out[0] = 0

    dt = T / (<double>nsteps)
    if force_tian:
        p_status = tian_params_c(r, q, sigma, dt, &u, &d, &p)
        if p_status != 0:
            return NAN
        qp = 1.0 - p
        used_tian_out[0] = 1
    else:
        p_status = lr_params_c(S0, K, r, q, sigma, T, <int>nsteps, &u, &d, &p, &qp)
        if p_status != 0:
            p_status = tian_params_c(r, q, sigma, dt, &u, &d, &p)
            if p_status != 0:
                return NAN
            qp = 1.0 - p
            used_tian_out[0] = 1
        elif check_pp_plateau and (p < 1e-6 or qp < 1e-6):
            p_status = tian_params_c(r, q, sigma, dt, &u_t, &d_t, &p_t)
            if p_status == 0:
                log_u_t = log(u_t)
                log_d_t = log(d_t)
                if isfinite(log_u_t) and isfinite(log_d_t):
                    max_log_t = log(S0) + (<double>nsteps) * (log_u_t if log_u_t > 0.0 else 0.0)
                    if log(S0) + (<double>nsteps) * log_d_t > max_log_t:
                        max_log_t = log(S0) + (<double>nsteps) * log_d_t
                    if max_log_t <= 700.0:
                        u = u_t
                        d = d_t
                        p = p_t
                        qp = 1.0 - p_t
                        used_tian_out[0] = 2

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
    can_fuse = _compute_fused_weights_nogil(w_u, w_d, fuse_k, &w0, &w1, &w2, &w3, &w4)
    halo_w = fuse_k if can_fuse else 1
    eff_min_fuse = min_fuse_len if min_fuse_len >= fuse_k else fuse_k

    # Exit path 2: Log-space fallback
    min_log_s = log_S0 + (<double>nsteps) * log_d
    if (<double>nsteps) * fabs(log_ratio) > 680.0 or min_log_s < -680.0:
        v_res = _price_log_space_single_stacked_nogil(
            is_call, K, w_u, w_d, log_S0, log_u, log_d, nsteps, eff_american,
            can_fuse, fuse_k, w0, w1, w2, w3, w4, V, cont0_out,
        )
        return v_res if isfinite(v_res) else NAN

    eps_eff = (
        _compute_otm_eps_nogil(otm_c_eff, otm_eps_mode_id, nsteps, S0, K, r, T)
        if use_truncation
        else 0.0
    )

    _fill_general_spot_tables(S0, log_S0, u, d, log_d, log_ratio, nsteps, d_pow, ratio_pow)

    # Exit path 1: European or Merton no-exercise pure continuation
    if not eff_american:
        can_otm_euro = (
            use_truncation
            and (d > 0.0 and u > d and w_u >= 0.0 and w_d >= 0.0)
            and not (is_american and q < 0.0)
        )
        if can_otm_euro:
            if is_call:
                k_lo = _init_terminal_call_otm_halo_nogil(
                    K, log_S0, log_K, log_d, log_ratio, nsteps, eps_eff, halo_w,
                    d_pow, ratio_pow, V,
                )
                if k_lo > nsteps:
                    cont0_out[0] = 0.0
                    return _max0(S0 - K) if is_american else 0.0
                _pure_cont_tail_otm_fused_nogil(
                    V, nsteps, True, True, eps_eff, 0, k_lo, halo_w,
                    w_u, w_d, can_fuse, fuse_k, w0, w1, w2, w3, w4,
                )
            else:
                k_hi = _init_terminal_put_otm_halo_nogil(
                    K, log_S0, log_K, log_d, log_ratio, nsteps, eps_eff, halo_w,
                    d_pow, ratio_pow, V,
                )
                if k_hi < 0:
                    cont0_out[0] = 0.0
                    return _max0(K - S0) if is_american else 0.0
                _pure_cont_tail_otm_fused_nogil(
                    V, nsteps, False, True, eps_eff, k_hi, 0, halo_w,
                    w_u, w_d, can_fuse, fuse_k, w0, w1, w2, w3, w4,
                )
        else:
            s_base = d_pow[nsteps]
            if is_call:
                for k in range(nsteps + 1):
                    V[k] = _max0(s_base * ratio_pow[k] - K)
            else:
                for k in range(nsteps + 1):
                    V[k] = _max0(K - s_base * ratio_pow[k])
            _pure_cont_tail_otm_fused_nogil(
                V, nsteps, is_call, False, 0.0, nsteps, 0, 1,
                w_u, w_d, can_fuse, fuse_k, w0, w1, w2, w3, w4,
            )

        cont0_out[0] = V[0]
        if not isfinite(V[0]):
            return NAN
        if is_american:
            return _clamp_lower(V[0], _max0(xi * (S0 - K)))
        return V[0]

    do_prune = use_boundary and _can_prune_american(is_call, r, q, dt, u, d, p, qp)

    # Exit path 3: Unpruned American fallback
    if not do_prune:
        s_base = d_pow[nsteps]
        if is_call:
            for k in range(nsteps + 1):
                V[k] = _max0(s_base * ratio_pow[k] - K)
            for step in range(nsteps - 1, 0, -1):
                s_base = d_pow[step]
                for k in range(step + 1):
                    cont = w_u * V[k + 1] + w_d * V[k]
                    intr = s_base * ratio_pow[k] - K
                    V[k] = intr if cont < intr else cont
            s_base = d_pow[0]
            cont = w_u * V[1] + w_d * V[0]
            cont0_out[0] = cont
            intr = s_base * ratio_pow[0] - K
            V[0] = intr if cont < intr else cont
        else:
            for k in range(nsteps + 1):
                V[k] = _max0(K - s_base * ratio_pow[k])
            for step in range(nsteps - 1, 0, -1):
                s_base = d_pow[step]
                for k in range(step + 1):
                    cont = w_u * V[k + 1] + w_d * V[k]
                    intr = K - s_base * ratio_pow[k]
                    V[k] = intr if cont < intr else cont
            s_base = d_pow[0]
            cont = w_u * V[1] + w_d * V[0]
            cont0_out[0] = cont
            intr = K - s_base * ratio_pow[0]
            V[0] = intr if cont < intr else cont
        return V[0] if isfinite(V[0]) else NAN

    # --- Primary Pruned American 3-Zone + OTM Halo + K-Step Fusion ---
    if not is_call:
        if use_truncation:
            k_hi = _init_terminal_put_otm_halo_nogil(
                K, log_S0, log_K, log_d, log_ratio, nsteps, eps_eff, halo_w,
                d_pow, ratio_pow, V,
            )
            if k_hi < 0:
                cont0_out[0] = 0.0
                return _max0(K - S0)
        else:
            s_base = d_pow[nsteps]
            for k in range(nsteps + 1):
                V[k] = _max0(K - s_base * ratio_pow[k])
            k_hi = nsteps

        step = nsteps - 1
        s_base = d_pow[step]
        kstar = -1
        upper = step if (not use_truncation or step < k_hi) else k_hi
        if step == 0:
            if upper < 0:
                cont0_out[0] = 0.0
                V[0] = _max0(K - S0)
            else:
                cont = w_u * V[1] + w_d * V[0]
                cont0_out[0] = cont
                intr = K - s_base * ratio_pow[0]
                V[0] = intr if intr > cont else cont
            if not isfinite(V[0]):
                return NAN
            return _clamp_lower(V[0], _max0(K - S0))

        for k in range(upper + 1):
            cont = w_u * V[k + 1] + w_d * V[k]
            intr = K - s_base * ratio_pow[k]
            if intr > cont:
                V[k] = intr
                kstar = k
            else:
                V[k] = cont

        if use_truncation:
            k_hi = upper
            while k_hi > kstar and k_hi >= 0 and V[k_hi] <= eps_eff:
                k_hi -= 1
            halo_end = k_hi + halo_w
            if halo_end > step:
                halo_end = step
            for h in range(k_hi + 1, halo_end + 1):
                V[h] = 0.0

        m = step
        while m > 0:
            if kstar < 0:
                _pure_cont_tail_otm_fused_nogil(
                    V, m, False, use_truncation, eps_eff, k_hi, 0, halo_w,
                    w_u, w_d, can_fuse, fuse_k, w0, w1, w2, w3, w4,
                )
                cont0_out[0] = V[0]
                break

            if can_fuse and fuse_zone3 and m > fuse_k:
                k0 = kstar
                upper_k = m - fuse_k
                if use_truncation and k_hi < upper_k:
                    upper_k = k_hi
                if (upper_k - (k0 + 2) + 1) >= eff_min_fuse:
                    base = k0 - fuse_k
                    for r_idx in range(fuse_k + 2):
                        tri[fuse_k + r_idx] = V[k0 + r_idx]
                    k_cur = k0
                    tri_ok = True

                    for s in range(1, fuse_k + 1):
                        t = m - s
                        j_hi = k0 + 1 + (fuse_k - s)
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
                            V, k0 + 2, upper_k + 1, fuse_k, w0, w1, w2, w3, w4
                        )
                        j_w_lo = k_cur if k_cur >= 0 else 0
                        for jj in range(j_w_lo, k0 + 2):
                            V[jj] = tri[jj - base]
                        kstar = k_cur
                        m -= fuse_k
                        if use_truncation:
                            k_hi = upper_k
                            while k_hi > kstar and k_hi >= 0 and V[k_hi] <= eps_eff:
                                k_hi -= 1
                            halo_end = k_hi + halo_w
                            if halo_end > m:
                                halo_end = m
                            for h in range(k_hi + 1, halo_end + 1):
                                V[h] = 0.0
                        continue

            step = m - 1
            if step == 0:
                if kstar >= 1:
                    s_base = d_pow[0]
                    V[0] = K - s_base * ratio_pow[0]
                    cont0_out[0] = -(S0 * exp(-q * dt) - K * disc)
                else:
                    upper = 0 if (not use_truncation or 0 <= k_hi) else k_hi
                    if upper < 0:
                        V[0] = 0.0
                        cont0_out[0] = 0.0
                    else:
                        s_base = d_pow[0]
                        cont = w_u * V[1] + w_d * V[0]
                        cont0_out[0] = cont
                        intr = K - s_base * ratio_pow[0]
                        V[0] = intr if intr > cont else cont
                m = 0
                break

            s_base = d_pow[step]
            if kstar >= 1:
                V[kstar - 1] = K - s_base * ratio_pow[kstar - 1]
            new_kstar = kstar - 1

            upper = step if (not use_truncation or step < k_hi) else k_hi
            if upper < 0:
                V[0] = 0.0
                cont0_out[0] = 0.0
                break

            k = kstar
            while k <= upper:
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

            for j in range(k, upper + 1):
                V[j] = w_u * V[j + 1] + w_d * V[j]

            if use_truncation:
                k_hi = upper
                while k_hi > new_kstar and k_hi >= 0 and V[k_hi] <= eps_eff:
                    k_hi -= 1
                halo_end = k_hi + halo_w
                if halo_end > step:
                    halo_end = step
                for h in range(k_hi + 1, halo_end + 1):
                    V[h] = 0.0

            kstar = new_kstar
            m = step
    else:
        if use_truncation:
            k_lo = _init_terminal_call_otm_halo_nogil(
                K, log_S0, log_K, log_d, log_ratio, nsteps, eps_eff, halo_w,
                d_pow, ratio_pow, V,
            )
            if k_lo > nsteps:
                cont0_out[0] = 0.0
                return _max0(S0 - K)
        else:
            s_base = d_pow[nsteps]
            for k in range(nsteps + 1):
                V[k] = _max0(s_base * ratio_pow[k] - K)
            k_lo = 0

        step = nsteps - 1
        s_base = d_pow[step]
        kstar = nsteps
        lo = (k_lo - 1) if (use_truncation and k_lo > 0) else 0
        if step == 0:
            if lo > 0:
                cont0_out[0] = 0.0
                V[0] = _max0(S0 - K)
            else:
                cont = w_u * V[1] + w_d * V[0]
                cont0_out[0] = cont
                intr = s_base * ratio_pow[0] - K
                V[0] = intr if intr > cont else cont
            if not isfinite(V[0]):
                return NAN
            return _clamp_lower(V[0], _max0(S0 - K))

        for k in range(lo, step + 1):
            cont = w_u * V[k + 1] + w_d * V[k]
            intr = s_base * ratio_pow[k] - K
            if intr > cont:
                V[k] = intr
                if kstar == nsteps:
                    kstar = k
            else:
                V[k] = cont

        if use_truncation:
            k_lo = lo
            lim = kstar if kstar <= step + 1 else (step + 1)
            while k_lo < lim and V[k_lo] <= eps_eff:
                k_lo += 1
            halo_lo = k_lo - halo_w
            if halo_lo < 0:
                halo_lo = 0
            for h in range(halo_lo, k_lo):
                V[h] = 0.0

        m = step
        while m > 0:
            if kstar > m:
                _pure_cont_tail_otm_fused_nogil(
                    V, m, True, use_truncation, eps_eff, 0, k_lo, halo_w,
                    w_u, w_d, can_fuse, fuse_k, w0, w1, w2, w3, w4,
                )
                cont0_out[0] = V[0]
                break

            if can_fuse and fuse_zone3 and m > fuse_k:
                k0 = kstar
                base = k0 - fuse_k - 1
                lo_k = (k_lo - fuse_k) if (use_truncation and k_lo > fuse_k) else 0
                if (base - lo_k) >= eff_min_fuse:
                    for r_idx in range(fuse_k + 2):
                        tri[r_idx] = V[base + r_idx]
                    k_cur = k0
                    tri_ok = True

                    for s in range(1, fuse_k + 1):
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
                            V, lo_k, base, fuse_k, w0, w1, w2, w3, w4
                        )
                        j_w_hi = k_cur if k_cur <= (m - fuse_k) else (m - fuse_k)
                        for jj in range(base, j_w_hi + 1):
                            V[jj] = tri[jj - base]
                        kstar = k_cur
                        m -= fuse_k
                        if use_truncation:
                            k_lo = lo_k
                            lim = kstar if kstar <= m + 1 else (m + 1)
                            while k_lo < lim and V[k_lo] <= eps_eff:
                                k_lo += 1
                            halo_lo = k_lo - halo_w
                            if halo_lo < 0:
                                halo_lo = 0
                            for h in range(halo_lo, k_lo):
                                V[h] = 0.0
                        continue

            step = m - 1
            if step == 0:
                if kstar <= 0:
                    s_base = d_pow[0]
                    V[0] = s_base * ratio_pow[0] - K
                    cont0_out[0] = S0 * exp(-q * dt) - K * disc
                else:
                    lo = (k_lo - 1) if (use_truncation and k_lo > 0) else 0
                    if lo > 0:
                        V[0] = 0.0
                        cont0_out[0] = 0.0
                    else:
                        s_base = d_pow[0]
                        cont = w_u * V[1] + w_d * V[0]
                        cont0_out[0] = cont
                        intr = s_base * ratio_pow[0] - K
                        V[0] = intr if intr > cont else cont
                m = 0
                break

            s_base = d_pow[step]
            k = (kstar - 1) if kstar <= step else step
            new_kstar = kstar if kstar <= step else (step + 1)
            lo = (k_lo - 1) if (use_truncation and k_lo > 0) else 0
            if lo > step:
                V[0] = 0.0
                cont0_out[0] = 0.0
                break

            v_right = V[k + 1]
            if kstar <= step:
                V[kstar] = s_base * ratio_pow[kstar] - K

            stopped_at = -1
            v_left = 0.0
            while k >= lo:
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

            if stopped_at >= 1 and lo < stopped_at:
                for j in range(lo, stopped_at - 1):
                    V[j] = w_u * V[j + 1] + w_d * V[j]
                V[stopped_at - 1] = w_u * v_left + w_d * V[stopped_at - 1]

            if use_truncation:
                k_lo = lo
                lim = new_kstar if new_kstar <= step + 1 else (step + 1)
                while k_lo < lim and V[k_lo] <= eps_eff:
                    k_lo += 1
                halo_lo = k_lo - halo_w
                if halo_lo < 0:
                    halo_lo = 0
                for h in range(halo_lo, k_lo):
                    V[h] = 0.0

            kstar = new_kstar
            m = step

    if not isfinite(V[0]):
        return NAN
    return _clamp_lower(V[0], _max0(xi * (S0 - K)))


# =============================================================================
# Dual-Mode Richardson Driver (Adaptive Odd-N Ladder & Fixed-N Ablation)
# =============================================================================

cdef inline double _stacked_richardson_single_nogil(
    signed char callput,
    double S0,
    double K,
    double r,
    double T,
    double sigma,
    double q,
    const V14BatchCtx* ctx,
    double* V,
    double* d_pow,
    double* ratio_pow,
    int* n_used_out,
    signed char* reason_out,
    int* pp_fb_out,
) noexcept nogil:
    """Unified adaptive odd-N and fixed-N Richardson driver for one contract."""
    cdef bint is_call = callput > 0
    cdef bint is_american = ctx.is_american != 0
    cdef bint use_boundary = ctx.use_boundary != 0
    cdef bint use_truncation = ctx.use_truncation != 0
    cdef bint fuse_zone3 = ctx.fuse_zone3 != 0
    cdef double xi = 1.0 if is_call else -1.0
    cdef double intr, v_eu, eep_ub, sc_thresh, mu
    cdef double v_h, v_n, dummy_c0 = 0.0
    cdef double n_d, nh_d, np_d, n2, nh2, np2, raw
    cdef Py_ssize_t n_cur, n_prev, n_next, n_first_check
    cdef int rung = 0, used_tian = 0, dummy_tian = 0
    cdef bint force_tian = False
    cdef double v_cur, v_prev = 0.0, c0_cur = 0.0, c0_prev = 0.0
    cdef double r_cur = 0.0, r_prev = 0.0, r_cont = 0.0
    cdef double dv, dr, rc_err, proxy, thresh

    pp_fb_out[0] = 0
    if not _is_valid_row(S0, K, r, T, sigma, q):
        n_used_out[0] = 0
        reason_out[0] = REASON_INVALID
        return NAN

    if T == 0.0 or sigma == 0.0:
        n_used_out[0] = 0
        reason_out[0] = REASON_DEGENERATE
        return _price_degenerate_nogil(callput, S0, K, r, T, q, is_american)

    intr = _max0(xi * (S0 - K))

    # --- Fixed-N Ablation Mode (use_adaptive=False) ---
    if ctx.use_adaptive == 0:
        # Evaluate n_half first so synthetic LR failures latch Tian consistently
        v_h = _stacked_tree_single_nogil(
            callput, S0, K, r, T, sigma, q, ctx.n_half,
            is_american, use_boundary, False, False,
            use_truncation, ctx.otm_eps_mode_id, ctx.otm_c_eff,
            ctx.fuse_k, ctx.min_fuse_len, fuse_zone3,
            V, d_pow, ratio_pow, &dummy_c0, &used_tian,
        )
        if not isfinite(v_h):
            n_used_out[0] = <int>ctx.nsteps
            reason_out[0] = REASON_INVALID
            return NAN

        force_tian = used_tian != 0
        v_n = _stacked_tree_single_nogil(
            callput, S0, K, r, T, sigma, q, ctx.nsteps,
            is_american, use_boundary, force_tian, False,
            use_truncation, ctx.otm_eps_mode_id, ctx.otm_c_eff,
            ctx.fuse_k, ctx.min_fuse_len, fuse_zone3,
            V, d_pow, ratio_pow, &dummy_c0, &used_tian,
        )
        if not isfinite(v_n):
            n_used_out[0] = <int>ctx.nsteps
            reason_out[0] = REASON_INVALID
            return NAN

        if (not force_tian) and (used_tian != 0):
            v_h = _stacked_tree_single_nogil(
                callput, S0, K, r, T, sigma, q, ctx.n_half,
                is_american, use_boundary, True, False,
                use_truncation, ctx.otm_eps_mode_id, ctx.otm_c_eff,
                ctx.fuse_k, ctx.min_fuse_len, fuse_zone3,
                V, d_pow, ratio_pow, &dummy_c0, &dummy_tian,
            )
            if not isfinite(v_h):
                n_used_out[0] = <int>ctx.nsteps
                reason_out[0] = REASON_INVALID
                return NAN

        n_d = <double>ctx.nsteps
        nh_d = <double>ctx.n_half
        n_used_out[0] = <int>ctx.nsteps
        reason_out[0] = REASON_FIXED_N
        if is_american:
            raw = (n_d * v_n - nh_d * v_h) / (n_d - nh_d)
            return _clamp_lower(raw, intr)
        else:
            n2 = n_d * n_d
            nh2 = nh_d * nh_d
            raw = (n2 * v_n - nh2 * v_h) / (n2 - nh2)
            return _max0(raw)

    # --- Adaptive Odd-N Stacked Mode (use_adaptive=True) ---
    mu = ctx.tol / ctx.l2_n_ref
    n_first_check = 4 * ctx.n_min + 3
    if n_first_check > ctx.n_max:
        n_first_check = ctx.n_max

    if ctx.use_analytic_sc != 0:
        if (not is_american) or _is_merton_no_exercise(is_call, r, q):
            n_used_out[0] = 0
            reason_out[0] = REASON_MERTON_BS
            return _bs_exact_nogil(xi, S0, K, r, q, sigma, T)

        if _is_perpetual_immediate_exercise(is_call, S0, K, r, q, sigma):
            n_used_out[0] = 0
            reason_out[0] = REASON_PERPETUAL_EX
            return intr

        if r >= 0.0 and q >= 0.0:
            v_eu = _bs_exact_nogil(xi, S0, K, r, q, sigma, T)
            eep_ub = _compute_eep_upper_bound(is_call, S0, K, r, q, sigma, T, v_eu)
            sc_thresh = (mu * (<double>n_first_check)) if ctx.tol_mode_id == 0 else ctx.tol
            if isfinite(v_eu) and isfinite(eep_ub) and eep_ub <= sc_thresh:
                n_used_out[0] = 0
                reason_out[0] = REASON_EEP_BOUND
                return _clamp_lower(v_eu, intr)

    n_cur = ctx.n_min
    n_prev = 0
    while True:
        v_cur = _stacked_tree_single_nogil(
            callput, S0, K, r, T, sigma, q, n_cur,
            is_american, use_boundary, force_tian,
            (rung == 0 and is_american and ctx.pp_plateau_fallback != 0),
            use_truncation, ctx.otm_eps_mode_id, ctx.otm_c_eff,
            ctx.fuse_k, ctx.min_fuse_len, fuse_zone3,
            V, d_pow, ratio_pow, &c0_cur, &used_tian,
        )
        if not isfinite(v_cur):
            if rung >= 1 and isfinite(v_prev):
                n_used_out[0] = <int>n_prev
                reason_out[0] = REASON_HIT_NMAX
                return r_prev if (rung >= 2 and isfinite(r_prev)) else v_prev
            if sigma * sqrt(T) <= 1e-12:
                v_cur = _price_degenerate_nogil(callput, S0, K, r, T, q, is_american)
                if isfinite(v_cur):
                    pp_fb_out[0] = 0
                    n_used_out[0] = 0
                    reason_out[0] = REASON_DEGENERATE
                    return v_cur
            n_used_out[0] = <int>n_cur
            reason_out[0] = REASON_INVALID
            return NAN

        if rung == 0 and used_tian != 0:
            force_tian = True
            if used_tian == 2:
                pp_fb_out[0] = 1
        elif rung >= 1 and (not force_tian) and used_tian != 0:
            force_tian = True
            v_prev = _stacked_tree_single_nogil(
                callput, S0, K, r, T, sigma, q, n_prev,
                is_american, use_boundary, True, False,
                use_truncation, ctx.otm_eps_mode_id, ctx.otm_c_eff,
                ctx.fuse_k, ctx.min_fuse_len, fuse_zone3,
                V, d_pow, ratio_pow, &c0_prev, &dummy_tian,
            )
            if not isfinite(v_prev):
                n_used_out[0] = <int>n_cur
                reason_out[0] = REASON_INVALID
                return NAN
            rung = 1

        if rung >= 1:
            n_d = <double>n_cur
            np_d = <double>n_prev
            if is_american:
                r_cur = _clamp_lower((n_d * v_cur - np_d * v_prev) / (n_d - np_d), intr)
                r_cont = (n_d * c0_cur - np_d * c0_prev) / (n_d - np_d)
            else:
                n2 = n_d * n_d
                np2 = np_d * np_d
                r_cur = _max0((n2 * v_cur - np2 * v_prev) / (n2 - np2))

            if rung >= 2:
                dv = fabs(v_cur - v_prev)
                dr = fabs(r_cur - r_prev)
                proxy = dr if dr >= ctx.kappa_dv * dv else (ctx.kappa_dv * dv)
                if (
                    is_american
                    and ctx.use_root_cont_guard != 0
                    and intr > 0.0
                    and v_cur <= intr + 1e-12
                    and isfinite(r_cont)
                ):
                    rc_err = _max0(r_cont - intr)
                    if rc_err > proxy:
                        proxy = rc_err
                thresh = (mu * n_d) if ctx.tol_mode_id == 0 else ctx.tol
                if proxy <= thresh:
                    n_used_out[0] = <int>n_cur
                    reason_out[0] = REASON_CONVERGED
                    return r_cur

        if n_cur >= ctx.n_max:
            n_used_out[0] = <int>n_cur
            reason_out[0] = REASON_HIT_NMAX
            return r_cur if rung >= 1 else v_cur

        v_prev = v_cur
        c0_prev = c0_cur
        r_prev = r_cur
        n_prev = n_cur
        n_next = 2 * n_cur + 1
        n_cur = ctx.n_max if n_next > ctx.n_max else n_next
        rung += 1


cdef double _v14_eval_cb(
    Py_ssize_t orig_idx,
    const V14BatchCtx* ctx,
    double* V,
    double* d_pow,
    double* ratio_pow,
    int* n_used_out,
    signed char* reason_out,
    int* pp_fb_out,
) noexcept nogil:
    return _stacked_richardson_single_nogil(
        ctx.cp_ptr[orig_idx],
        ctx.S_ptr[orig_idx],
        ctx.K_ptr[orig_idx],
        ctx.r_ptr[orig_idx],
        ctx.T_ptr[orig_idx],
        ctx.sig_ptr[orig_idx],
        ctx.q_ptr[orig_idx],
        ctx,
        V,
        d_pow,
        ratio_pow,
        n_used_out,
        reason_out,
        pp_fb_out,
    )


# =============================================================================
# Hybrid-Core Thread Budgeting & Dual-Mode O(n) Bucketed LPT Counting Sort
# =============================================================================

cdef inline bint _has_valid_positive_omp_env() noexcept nogil:
    """Return True if OMP_NUM_THREADS starts with a strict positive integer token."""
    cdef const char* raw = getenv("OMP_NUM_THREADS")
    cdef Py_ssize_t i = 0
    cdef long long val = 0
    cdef bint has_digit = False
    cdef int ch

    if raw == NULL:
        return False

    while (
        raw[i] == 32
        or raw[i] == 9
        or raw[i] == 10
        or raw[i] == 13
        or raw[i] == 11
        or raw[i] == 12
    ):
        i += 1

    if raw[i] == 43:  # '+'
        i += 1

    while raw[i] >= 48 and raw[i] <= 57:  # '0'..'9'
        has_digit = True
        if val < 1000000:
            val = val * 10 + (<int>raw[i] - 48)
        i += 1

    if not has_digit or val <= 0:
        return False

    while (
        raw[i] == 32
        or raw[i] == 9
        or raw[i] == 10
        or raw[i] == 13
        or raw[i] == 11
        or raw[i] == 12
    ):
        i += 1

    ch = <int>raw[i]
    return ch == 0 or ch == 44  # '\0' or ','


cdef inline int _resolve_hybrid_threads(int num_threads) noexcept nogil:
    """Resolve OpenMP thread count with Meteor Lake hybrid-core safety cap."""
    cdef int max_t
    if num_threads > 0:
        return num_threads
    max_t = omp_get_max_threads()
    if max_t < 1:
        max_t = 1
    if _has_valid_positive_omp_env():
        return max_t
    if max_t >= 18:
        return 14
    return max_t


cdef inline unsigned char _lpt_bucket_adaptive_nogil(
    signed char callput,
    double S,
    double K,
    double r,
    double T,
    double sigma,
    double q,
    Py_ssize_t n_max,
    bint is_american,
    bint use_boundary,
    bint use_analytic_sc,
) noexcept nogil:
    """O(1) zero-transcendental 16-bucket adaptive LPT cost classifier (0..15)."""
    cdef bint is_call
    cdef double s2, diff
    cdef int b

    # Bucket 0: invalid, degenerate, or O(1) European / Merton BS short-circuit
    if not _is_valid_row(S, K, r, T, sigma, q) or T == 0.0 or sigma == 0.0:
        return 0

    is_call = callput > 0
    if use_analytic_sc and ((not is_american) or _is_merton_no_exercise(is_call, r, q)):
        return 0

    # Bucket 15: extreme log-space fallback proxy
    if sigma * sigma * T * (<double>n_max) > 100000.0:
        return 15

    # Buckets 1..14 via 4-comparison binary search over 13 thresholds
    s2 = T * T * T * sigma * sigma
    if not isfinite(s2):
        b = 14
    elif s2 < 4.0e-3:
        if s2 < 6.4e-5:
            if s2 < 4.0e-6:
                b = 1 if s2 < 1.0e-6 else 2
            else:
                b = 3 if s2 < 1.6e-5 else 4
        else:
            if s2 < 1.0e-3:
                b = 5 if s2 < 2.5e-4 else 6
            else:
                b = 7
    else:
        if s2 < 2.5e-1:
            if s2 < 6.4e-2:
                b = 8 if s2 < 1.6e-2 else 9
            else:
                b = 10
        else:
            if s2 < 1.0:
                b = 11 if s2 < 0.5 else 12
            else:
                b = 13 if s2 < 2.0 else 14

    # Deep-OTM demotion
    if (is_call and K > 1.25 * S) or ((not is_call) and S > 1.25 * K):
        b = (b - 2) if b > 3 else 1

    # Unpruned / non-straddling boost
    if (not use_boundary) or r < 0.0 or q < 0.0:
        b = (b + 1) if b < 14 else 14
    elif is_call and q > r and S > K:
        diff = S - K
        if diff * diff > 4.0 * K * K * sigma * sigma * T:
            b = (b + 1) if b < 14 else 14

    return <unsigned char>b


cdef inline unsigned char _lpt_bucket_fixed_n_nogil(
    signed char callput,
    double S,
    double K,
    double r,
    double T,
    double sigma,
    double q,
    Py_ssize_t nsteps,
    bint is_american,
    bint use_boundary,
) noexcept nogil:
    """O(1) zero-transcendental 8-bucket fixed-N LPT cost classifier (0..7, v12 parity)."""
    cdef bint is_call, eff_american
    cdef double dt, diff

    if not _is_valid_row(S, K, r, T, sigma, q) or T == 0.0 or sigma == 0.0:
        return 0

    if sigma * sigma * T * (<double>nsteps) > 100000.0:
        return 7

    is_call = callput > 0
    eff_american = is_american and not (
        use_boundary and _is_merton_no_exercise(is_call, r, q)
    )
    if not eff_american:
        return 5

    if not use_boundary:
        return 6
    if r < 0.0 or q < 0.0:
        return 6
    dt = T / (<double>nsteps)
    if (is_call and q * dt < 1e-12) or ((not is_call) and r * dt < 1e-12):
        return 6
    if is_call and (q > r) and (S > K):
        diff = S - K
        if diff * diff > 4.0 * K * K * sigma * sigma * T:
            return 6

    if is_call and q < r:
        return 5

    if is_call:
        return 4 if S <= 1.15 * K else 3
    if S > 1.15 * K:
        return 4
    if S >= 0.85 * K:
        return 3
    return 2


cdef inline void _build_lpt_order_adaptive_nogil(
    Py_ssize_t n,
    const signed char* cp_ptr,
    const double* S_ptr,
    const double* K_ptr,
    const double* r_ptr,
    const double* T_ptr,
    const double* sig_ptr,
    const double* q_ptr,
    Py_ssize_t n_max,
    bint is_american,
    bint use_boundary,
    bint use_analytic_sc,
    unsigned char* buckets,
    Py_ssize_t* order,
    Py_ssize_t* counts_out,
) noexcept nogil:
    """Stable O(n + 16) counting sort into descending adaptive LPT priority 15 -> 0."""
    cdef Py_ssize_t counts[16]
    cdef Py_ssize_t offsets[16]
    cdef Py_ssize_t i, acc
    cdef int b
    cdef unsigned char bk

    for b in range(16):
        counts[b] = 0

    for i in range(n):
        bk = _lpt_bucket_adaptive_nogil(
            cp_ptr[i], S_ptr[i], K_ptr[i], r_ptr[i], T_ptr[i],
            sig_ptr[i], q_ptr[i], n_max, is_american, use_boundary, use_analytic_sc,
        )
        buckets[i] = bk
        counts[bk] += 1

    acc = 0
    for b in range(15, -1, -1):
        offsets[b] = acc
        acc += counts[b]

    for i in range(n):
        bk = buckets[i]
        order[offsets[bk]] = i
        offsets[bk] += 1

    if counts_out != NULL:
        for b in range(16):
            counts_out[b] = counts[b]


cdef inline void _build_lpt_order_fixed_n_nogil(
    Py_ssize_t n,
    const signed char* cp_ptr,
    const double* S_ptr,
    const double* K_ptr,
    const double* r_ptr,
    const double* T_ptr,
    const double* sig_ptr,
    const double* q_ptr,
    Py_ssize_t nsteps,
    bint is_american,
    bint use_boundary,
    unsigned char* buckets,
    Py_ssize_t* order,
    Py_ssize_t* counts_out,
) noexcept nogil:
    """Stable O(n + 8) counting sort into descending fixed-N LPT priority 7 -> 0."""
    cdef Py_ssize_t counts[8]
    cdef Py_ssize_t offsets[8]
    cdef Py_ssize_t i, acc
    cdef int b
    cdef unsigned char bk

    for b in range(8):
        counts[b] = 0

    for i in range(n):
        bk = _lpt_bucket_fixed_n_nogil(
            cp_ptr[i], S_ptr[i], K_ptr[i], r_ptr[i], T_ptr[i],
            sig_ptr[i], q_ptr[i], nsteps, is_american, use_boundary,
        )
        buckets[i] = bk
        counts[bk] += 1

    acc = 0
    for b in range(7, -1, -1):
        offsets[b] = acc
        acc += counts[b]

    for i in range(n):
        bk = buckets[i]
        order[offsets[bk]] = i
        offsets[bk] += 1

    if counts_out != NULL:
        for b in range(8):
            counts_out[b] = counts[b]


# =============================================================================
# Separate Serial Diagnostic Telemetry Kernel (Zero Impact on Hot Path)
# =============================================================================

cdef struct StackedTelAccum:
    long long total_v09_equiv_nodes
    long long total_v14_nodes
    long long total_active_equiv_nodes
    long long total_fused_equiv_nodes
    long long n_early_zero_exits
    long long n_supersteps_zone3
    long long n_supersteps_cone_exit
    long long n_supersteps_european
    long long n_boundary_guard_fallbacks
    long long n_weight_guarded


cdef inline void _pure_cont_tail_tel_nogil(
    double* V,
    Py_ssize_t m,
    bint is_call,
    bint is_cone_exit,
    bint use_truncation,
    double eps_eff,
    Py_ssize_t k_hi,
    Py_ssize_t k_lo,
    int halo_w,
    double w_u,
    double w_d,
    bint can_fuse,
    int fuse_k,
    double w0,
    double w1,
    double w2,
    double w3,
    double w4,
    StackedTelAccum* acc,
) noexcept nogil:
    cdef Py_ssize_t upper_k, lo_k, j, h, halo_end, halo_lo, width, s_i
    cdef long long v09_step_nodes

    if not is_call:
        if can_fuse:
            while m >= fuse_k:
                v09_step_nodes = 0
                for s_i in range(1, fuse_k + 1):
                    v09_step_nodes += (m - s_i) + 1
                acc.total_v09_equiv_nodes += v09_step_nodes

                upper_k = m - fuse_k
                if use_truncation and k_hi < upper_k:
                    upper_k = k_hi
                if upper_k < 0:
                    acc.n_early_zero_exits += 1
                    V[0] = 0.0
                    return
                width = upper_k + 1
                _fuse_dispatch_sweep_nogil(V, 0, width, fuse_k, w0, w1, w2, w3, w4)
                acc.total_v14_nodes += width
                acc.total_active_equiv_nodes += (<long long>width) * (<long long>fuse_k)
                acc.total_fused_equiv_nodes += (<long long>width) * (<long long>fuse_k)
                if is_cone_exit:
                    acc.n_supersteps_cone_exit += 1
                else:
                    acc.n_supersteps_european += 1
                m -= fuse_k
                if use_truncation and m > 0:
                    k_hi = upper_k
                    while k_hi >= 0 and V[k_hi] <= eps_eff:
                        k_hi -= 1
                    halo_end = k_hi + halo_w
                    if halo_end > m:
                        halo_end = m
                    for h in range(k_hi + 1, halo_end + 1):
                        V[h] = 0.0
        while m > 0:
            m -= 1
            acc.total_v09_equiv_nodes += m + 1
            upper_k = m if (not use_truncation or m < k_hi) else k_hi
            if upper_k < 0:
                acc.n_early_zero_exits += 1
                V[0] = 0.0
                return
            width = upper_k + 1
            for j in range(width):
                V[j] = w_u * V[j + 1] + w_d * V[j]
            acc.total_v14_nodes += width
            acc.total_active_equiv_nodes += width
            if use_truncation and m > 0:
                k_hi = upper_k
                while k_hi >= 0 and V[k_hi] <= eps_eff:
                    k_hi -= 1
                if k_hi + 1 <= m:
                    V[k_hi + 1] = 0.0
    else:
        if can_fuse:
            while m >= fuse_k:
                v09_step_nodes = 0
                for s_i in range(1, fuse_k + 1):
                    v09_step_nodes += (m - s_i) + 1
                acc.total_v09_equiv_nodes += v09_step_nodes

                lo_k = (k_lo - fuse_k) if (use_truncation and k_lo > fuse_k) else 0
                if lo_k > m - fuse_k:
                    acc.n_early_zero_exits += 1
                    V[0] = 0.0
                    return
                width = (m - fuse_k + 1) - lo_k
                _fuse_dispatch_sweep_nogil(V, lo_k, m - fuse_k + 1, fuse_k, w0, w1, w2, w3, w4)
                acc.total_v14_nodes += width
                acc.total_active_equiv_nodes += (<long long>width) * (<long long>fuse_k)
                acc.total_fused_equiv_nodes += (<long long>width) * (<long long>fuse_k)
                if is_cone_exit:
                    acc.n_supersteps_cone_exit += 1
                else:
                    acc.n_supersteps_european += 1
                m -= fuse_k
                if use_truncation and m > 0:
                    k_lo = lo_k
                    while k_lo <= m and V[k_lo] <= eps_eff:
                        k_lo += 1
                    halo_lo = k_lo - halo_w
                    if halo_lo < 0:
                        halo_lo = 0
                    for h in range(halo_lo, k_lo):
                        V[h] = 0.0
        while m > 0:
            m -= 1
            acc.total_v09_equiv_nodes += m + 1
            lo_k = (k_lo - 1) if (use_truncation and k_lo > 0) else 0
            if lo_k > m:
                acc.n_early_zero_exits += 1
                V[0] = 0.0
                return
            width = (m + 1) - lo_k
            for j in range(lo_k, m + 1):
                V[j] = w_u * V[j + 1] + w_d * V[j]
            acc.total_v14_nodes += width
            acc.total_active_equiv_nodes += width
            if use_truncation and m > 0:
                k_lo = lo_k
                while k_lo <= m and V[k_lo] <= eps_eff:
                    k_lo += 1
                if k_lo > 0:
                    V[k_lo - 1] = 0.0


cdef inline double _stacked_tree_single_tel_nogil(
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
    bint force_tian,
    bint check_pp_plateau,
    bint use_truncation,
    int otm_eps_mode_id,
    double otm_c_eff,
    int fuse_k,
    int min_fuse_len,
    bint fuse_zone3,
    double* V,
    double* d_pow,
    double* ratio_pow,
    double* cont0_out,
    int* used_tian_out,
    StackedTelAccum* acc,
) noexcept nogil:
    """Telemetry-instrumented mirror of _stacked_tree_single_nogil (serial diagnostic only)."""
    cdef int p_status, halo_w
    cdef bint is_call = callput > 0
    cdef bint eff_american, do_prune, can_fuse, can_otm_euro, tri_ok
    cdef double xi = 1.0 if is_call else -1.0
    cdef double dt, u = 0.0, d = 0.0, p = 0.0, qp = 0.0
    cdef double u_t = 0.0, d_t = 0.0, p_t = 0.0, log_u_t, log_d_t, max_log_t
    cdef double disc, w_u, w_d, eps_eff
    cdef double w0 = 0.0, w1 = 0.0, w2 = 0.0, w3 = 0.0, w4 = 0.0
    cdef double log_S0, log_K, log_u, log_d, log_ratio, max_log_s, min_log_s
    cdef double s_base, cont, intr, v_res, v_right, v_left
    cdef double tri[10]
    cdef Py_ssize_t eff_min_fuse, m, step, k, j, jj, h, width
    cdef Py_ssize_t kstar, new_kstar, stopped_at
    cdef Py_ssize_t k_hi, k_lo, upper, upper_k, lo, lo_k, lim, halo_end, halo_lo
    cdef Py_ssize_t k0, base, k_cur, new_k, j_hi, s, t, idx, r_idx, j_w_lo, j_w_hi
    cdef long long full_tri_nodes, tri_work

    cont0_out[0] = NAN
    used_tian_out[0] = 0

    dt = T / (<double>nsteps)
    if force_tian:
        p_status = tian_params_c(r, q, sigma, dt, &u, &d, &p)
        if p_status != 0:
            return NAN
        qp = 1.0 - p
        used_tian_out[0] = 1
    else:
        p_status = lr_params_c(S0, K, r, q, sigma, T, <int>nsteps, &u, &d, &p, &qp)
        if p_status != 0:
            p_status = tian_params_c(r, q, sigma, dt, &u, &d, &p)
            if p_status != 0:
                return NAN
            qp = 1.0 - p
            used_tian_out[0] = 1
        elif check_pp_plateau and (p < 1e-6 or qp < 1e-6):
            p_status = tian_params_c(r, q, sigma, dt, &u_t, &d_t, &p_t)
            if p_status == 0:
                log_u_t = log(u_t)
                log_d_t = log(d_t)
                if isfinite(log_u_t) and isfinite(log_d_t):
                    max_log_t = log(S0) + (<double>nsteps) * (log_u_t if log_u_t > 0.0 else 0.0)
                    if log(S0) + (<double>nsteps) * log_d_t > max_log_t:
                        max_log_t = log(S0) + (<double>nsteps) * log_d_t
                    if max_log_t <= 700.0:
                        u = u_t
                        d = d_t
                        p = p_t
                        qp = 1.0 - p_t
                        used_tian_out[0] = 2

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
    can_fuse = _compute_fused_weights_nogil(w_u, w_d, fuse_k, &w0, &w1, &w2, &w3, &w4)
    if fuse_k >= 2 and not can_fuse:
        acc.n_weight_guarded += 1
    halo_w = fuse_k if can_fuse else 1
    eff_min_fuse = min_fuse_len if min_fuse_len >= fuse_k else fuse_k

    full_tri_nodes = ((<long long>nsteps) * (<long long>(nsteps + 1))) // 2

    min_log_s = log_S0 + (<double>nsteps) * log_d
    if (<double>nsteps) * fabs(log_ratio) > 680.0 or min_log_s < -680.0:
        v_res = _price_log_space_single_stacked_nogil(
            is_call, K, w_u, w_d, log_S0, log_u, log_d, nsteps, eff_american,
            can_fuse, fuse_k, w0, w1, w2, w3, w4, V, cont0_out,
        )
        acc.total_v09_equiv_nodes += full_tri_nodes
        acc.total_v14_nodes += full_tri_nodes
        acc.total_active_equiv_nodes += full_tri_nodes
        return v_res if isfinite(v_res) else NAN

    eps_eff = (
        _compute_otm_eps_nogil(otm_c_eff, otm_eps_mode_id, nsteps, S0, K, r, T)
        if use_truncation
        else 0.0
    )

    _fill_general_spot_tables(S0, log_S0, u, d, log_d, log_ratio, nsteps, d_pow, ratio_pow)

    if not eff_american:
        can_otm_euro = (
            use_truncation
            and (d > 0.0 and u > d and w_u >= 0.0 and w_d >= 0.0)
            and not (is_american and q < 0.0)
        )
        if can_otm_euro:
            if is_call:
                k_lo = _init_terminal_call_otm_halo_nogil(
                    K, log_S0, log_K, log_d, log_ratio, nsteps, eps_eff, halo_w,
                    d_pow, ratio_pow, V,
                )
                if k_lo > nsteps:
                    acc.total_v09_equiv_nodes += full_tri_nodes
                    acc.n_early_zero_exits += 1
                    cont0_out[0] = 0.0
                    return _max0(S0 - K) if is_american else 0.0
                _pure_cont_tail_tel_nogil(
                    V, nsteps, True, False, True, eps_eff, 0, k_lo, halo_w,
                    w_u, w_d, can_fuse, fuse_k, w0, w1, w2, w3, w4, acc,
                )
            else:
                k_hi = _init_terminal_put_otm_halo_nogil(
                    K, log_S0, log_K, log_d, log_ratio, nsteps, eps_eff, halo_w,
                    d_pow, ratio_pow, V,
                )
                if k_hi < 0:
                    acc.total_v09_equiv_nodes += full_tri_nodes
                    acc.n_early_zero_exits += 1
                    cont0_out[0] = 0.0
                    return _max0(K - S0) if is_american else 0.0
                _pure_cont_tail_tel_nogil(
                    V, nsteps, False, False, True, eps_eff, k_hi, 0, halo_w,
                    w_u, w_d, can_fuse, fuse_k, w0, w1, w2, w3, w4, acc,
                )
        else:
            s_base = d_pow[nsteps]
            if is_call:
                for k in range(nsteps + 1):
                    V[k] = _max0(s_base * ratio_pow[k] - K)
            else:
                for k in range(nsteps + 1):
                    V[k] = _max0(K - s_base * ratio_pow[k])
            _pure_cont_tail_tel_nogil(
                V, nsteps, is_call, False, False, 0.0, nsteps, 0, 1,
                w_u, w_d, can_fuse, fuse_k, w0, w1, w2, w3, w4, acc,
            )
        cont0_out[0] = V[0]
        if not isfinite(V[0]):
            return NAN
        if is_american:
            return _clamp_lower(V[0], _max0(xi * (S0 - K)))
        return V[0]

    do_prune = use_boundary and _can_prune_american(is_call, r, q, dt, u, d, p, qp)

    if not do_prune:
        acc.total_v09_equiv_nodes += full_tri_nodes
        acc.total_v14_nodes += full_tri_nodes
        acc.total_active_equiv_nodes += full_tri_nodes
        s_base = d_pow[nsteps]
        if is_call:
            for k in range(nsteps + 1):
                V[k] = _max0(s_base * ratio_pow[k] - K)
            for step in range(nsteps - 1, 0, -1):
                s_base = d_pow[step]
                for k in range(step + 1):
                    cont = w_u * V[k + 1] + w_d * V[k]
                    intr = s_base * ratio_pow[k] - K
                    V[k] = intr if cont < intr else cont
            s_base = d_pow[0]
            cont = w_u * V[1] + w_d * V[0]
            cont0_out[0] = cont
            intr = s_base * ratio_pow[0] - K
            V[0] = intr if cont < intr else cont
        else:
            for k in range(nsteps + 1):
                V[k] = _max0(K - s_base * ratio_pow[k])
            for step in range(nsteps - 1, 0, -1):
                s_base = d_pow[step]
                for k in range(step + 1):
                    cont = w_u * V[k + 1] + w_d * V[k]
                    intr = K - s_base * ratio_pow[k]
                    V[k] = intr if cont < intr else cont
            s_base = d_pow[0]
            cont = w_u * V[1] + w_d * V[0]
            cont0_out[0] = cont
            intr = K - s_base * ratio_pow[0]
            V[0] = intr if cont < intr else cont
        return V[0] if isfinite(V[0]) else NAN

    if not is_call:
        if use_truncation:
            k_hi = _init_terminal_put_otm_halo_nogil(
                K, log_S0, log_K, log_d, log_ratio, nsteps, eps_eff, halo_w,
                d_pow, ratio_pow, V,
            )
            if k_hi < 0:
                acc.total_v09_equiv_nodes += full_tri_nodes
                acc.n_early_zero_exits += 1
                cont0_out[0] = 0.0
                return _max0(K - S0)
        else:
            s_base = d_pow[nsteps]
            for k in range(nsteps + 1):
                V[k] = _max0(K - s_base * ratio_pow[k])
            k_hi = nsteps

        step = nsteps - 1
        s_base = d_pow[step]
        kstar = -1
        upper = step if (not use_truncation or step < k_hi) else k_hi
        acc.total_v09_equiv_nodes += step + 1
        if step == 0:
            if upper < 0:
                acc.n_early_zero_exits += 1
                cont0_out[0] = 0.0
                V[0] = _max0(K - S0)
            else:
                cont = w_u * V[1] + w_d * V[0]
                cont0_out[0] = cont
                intr = K - s_base * ratio_pow[0]
                V[0] = intr if intr > cont else cont
                acc.total_v14_nodes += 1
                acc.total_active_equiv_nodes += 1
            if not isfinite(V[0]):
                return NAN
            return _clamp_lower(V[0], _max0(K - S0))

        for k in range(upper + 1):
            cont = w_u * V[k + 1] + w_d * V[k]
            intr = K - s_base * ratio_pow[k]
            if intr > cont:
                V[k] = intr
                kstar = k
            else:
                V[k] = cont
        acc.total_v14_nodes += upper + 1
        acc.total_active_equiv_nodes += upper + 1

        if use_truncation:
            k_hi = upper
            while k_hi > kstar and k_hi >= 0 and V[k_hi] <= eps_eff:
                k_hi -= 1
            halo_end = k_hi + halo_w
            if halo_end > step:
                halo_end = step
            for h in range(k_hi + 1, halo_end + 1):
                V[h] = 0.0

        m = step
        while m > 0:
            if kstar < 0:
                _pure_cont_tail_tel_nogil(
                    V, m, False, True, use_truncation, eps_eff, k_hi, 0, halo_w,
                    w_u, w_d, can_fuse, fuse_k, w0, w1, w2, w3, w4, acc,
                )
                cont0_out[0] = V[0]
                break

            if can_fuse and fuse_zone3 and m > fuse_k:
                k0 = kstar
                upper_k = m - fuse_k
                if use_truncation and k_hi < upper_k:
                    upper_k = k_hi
                if (upper_k - (k0 + 2) + 1) >= eff_min_fuse:
                    base = k0 - fuse_k
                    for r_idx in range(fuse_k + 2):
                        tri[fuse_k + r_idx] = V[k0 + r_idx]
                    k_cur = k0
                    tri_ok = True
                    tri_work = 0

                    for s in range(1, fuse_k + 1):
                        t = m - s
                        j_hi = k0 + 1 + (fuse_k - s)
                        if k_cur < 0:
                            for jj in range(0, j_hi + 1):
                                idx = jj - base
                                tri[idx] = w_u * tri[idx + 1] + w_d * tri[idx]
                            tri_work += j_hi + 1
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
                            tri_work += (j_hi - k_cur + 1)
                            k_cur = new_k

                    if tri_ok:
                        width = (upper_k + 1) - (k0 + 2)
                        _fuse_dispatch_sweep_nogil(
                            V, k0 + 2, upper_k + 1, fuse_k, w0, w1, w2, w3, w4
                        )
                        j_w_lo = k_cur if k_cur >= 0 else 0
                        for jj in range(j_w_lo, k0 + 2):
                            V[jj] = tri[jj - base]
                        for s in range(1, fuse_k + 1):
                            t = m - s
                            if t >= k0:
                                acc.total_v09_equiv_nodes += (t - k0 + 1)
                            else:
                                acc.total_v09_equiv_nodes += t + 1
                        acc.total_v14_nodes += width + tri_work
                        acc.total_active_equiv_nodes += (<long long>width) * (<long long>fuse_k) + tri_work
                        acc.total_fused_equiv_nodes += (<long long>width) * (<long long>fuse_k)
                        acc.n_supersteps_zone3 += 1
                        kstar = k_cur
                        m -= fuse_k
                        if use_truncation:
                            k_hi = upper_k
                            while k_hi > kstar and k_hi >= 0 and V[k_hi] <= eps_eff:
                                k_hi -= 1
                            halo_end = k_hi + halo_w
                            if halo_end > m:
                                halo_end = m
                            for h in range(k_hi + 1, halo_end + 1):
                                V[h] = 0.0
                        continue
                    else:
                        acc.n_boundary_guard_fallbacks += 1

            step = m - 1
            if step == 0:
                acc.total_v09_equiv_nodes += 1
                acc.total_v14_nodes += 1
                acc.total_active_equiv_nodes += 1
                if kstar >= 1:
                    s_base = d_pow[0]
                    V[0] = K - s_base * ratio_pow[0]
                    cont0_out[0] = -(S0 * exp(-q * dt) - K * disc)
                else:
                    upper = 0 if (not use_truncation or 0 <= k_hi) else k_hi
                    if upper < 0:
                        acc.n_early_zero_exits += 1
                        V[0] = 0.0
                        cont0_out[0] = 0.0
                    else:
                        s_base = d_pow[0]
                        cont = w_u * V[1] + w_d * V[0]
                        cont0_out[0] = cont
                        intr = K - s_base * ratio_pow[0]
                        V[0] = intr if intr > cont else cont
                m = 0
                break

            s_base = d_pow[step]
            if kstar >= 1:
                V[kstar - 1] = K - s_base * ratio_pow[kstar - 1]
            new_kstar = kstar - 1

            acc.total_v09_equiv_nodes += (step - kstar + 1) if step >= kstar else 1
            upper = step if (not use_truncation or step < k_hi) else k_hi
            if upper < 0:
                acc.n_early_zero_exits += 1
                V[0] = 0.0
                cont0_out[0] = 0.0
                break

            k = kstar
            while k <= upper:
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

            for j in range(k, upper + 1):
                V[j] = w_u * V[j + 1] + w_d * V[j]

            width = (upper - kstar + 1) if upper >= kstar else 0
            acc.total_v14_nodes += width
            acc.total_active_equiv_nodes += width

            if use_truncation:
                k_hi = upper
                while k_hi > new_kstar and k_hi >= 0 and V[k_hi] <= eps_eff:
                    k_hi -= 1
                halo_end = k_hi + halo_w
                if halo_end > step:
                    halo_end = step
                for h in range(k_hi + 1, halo_end + 1):
                    V[h] = 0.0

            kstar = new_kstar
            m = step
    else:
        if use_truncation:
            k_lo = _init_terminal_call_otm_halo_nogil(
                K, log_S0, log_K, log_d, log_ratio, nsteps, eps_eff, halo_w,
                d_pow, ratio_pow, V,
            )
            if k_lo > nsteps:
                acc.total_v09_equiv_nodes += full_tri_nodes
                acc.n_early_zero_exits += 1
                cont0_out[0] = 0.0
                return _max0(S0 - K)
        else:
            s_base = d_pow[nsteps]
            for k in range(nsteps + 1):
                V[k] = _max0(s_base * ratio_pow[k] - K)
            k_lo = 0

        step = nsteps - 1
        s_base = d_pow[step]
        kstar = nsteps
        lo = (k_lo - 1) if (use_truncation and k_lo > 0) else 0
        acc.total_v09_equiv_nodes += step + 1
        if step == 0:
            if lo > 0:
                acc.n_early_zero_exits += 1
                cont0_out[0] = 0.0
                V[0] = _max0(S0 - K)
            else:
                cont = w_u * V[1] + w_d * V[0]
                cont0_out[0] = cont
                intr = s_base * ratio_pow[0] - K
                V[0] = intr if intr > cont else cont
                acc.total_v14_nodes += 1
                acc.total_active_equiv_nodes += 1
            if not isfinite(V[0]):
                return NAN
            return _clamp_lower(V[0], _max0(S0 - K))

        for k in range(lo, step + 1):
            cont = w_u * V[k + 1] + w_d * V[k]
            intr = s_base * ratio_pow[k] - K
            if intr > cont:
                V[k] = intr
                if kstar == nsteps:
                    kstar = k
            else:
                V[k] = cont
        width = (step + 1) - lo
        acc.total_v14_nodes += width
        acc.total_active_equiv_nodes += width

        if use_truncation:
            k_lo = lo
            lim = kstar if kstar <= step + 1 else (step + 1)
            while k_lo < lim and V[k_lo] <= eps_eff:
                k_lo += 1
            halo_lo = k_lo - halo_w
            if halo_lo < 0:
                halo_lo = 0
            for h in range(halo_lo, k_lo):
                V[h] = 0.0

        m = step
        while m > 0:
            if kstar > m:
                _pure_cont_tail_tel_nogil(
                    V, m, True, True, use_truncation, eps_eff, 0, k_lo, halo_w,
                    w_u, w_d, can_fuse, fuse_k, w0, w1, w2, w3, w4, acc,
                )
                cont0_out[0] = V[0]
                break

            if can_fuse and fuse_zone3 and m > fuse_k:
                k0 = kstar
                base = k0 - fuse_k - 1
                lo_k = (k_lo - fuse_k) if (use_truncation and k_lo > fuse_k) else 0
                if (base - lo_k) >= eff_min_fuse:
                    for r_idx in range(fuse_k + 2):
                        tri[r_idx] = V[base + r_idx]
                    k_cur = k0
                    tri_ok = True
                    tri_work = 0

                    for s in range(1, fuse_k + 1):
                        t = m - s
                        if k_cur > t + 1:
                            for idx in range(0, t - base + 1):
                                tri[idx] = w_u * tri[idx + 1] + w_d * tri[idx]
                            tri_work += t - base + 1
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
                            tri_work += (k - base + 1)
                            k_cur = new_k

                    if tri_ok:
                        width = base - lo_k
                        _fuse_dispatch_sweep_nogil(
                            V, lo_k, base, fuse_k, w0, w1, w2, w3, w4
                        )
                        j_w_hi = k_cur if k_cur <= (m - fuse_k) else (m - fuse_k)
                        for jj in range(base, j_w_hi + 1):
                            V[jj] = tri[jj - base]
                        for s in range(1, fuse_k + 1):
                            t = m - s
                            acc.total_v09_equiv_nodes += (k0 if k0 <= t else t) + 1
                        acc.total_v14_nodes += width + tri_work
                        acc.total_active_equiv_nodes += (<long long>width) * (<long long>fuse_k) + tri_work
                        acc.total_fused_equiv_nodes += (<long long>width) * (<long long>fuse_k)
                        acc.n_supersteps_zone3 += 1
                        kstar = k_cur
                        m -= fuse_k
                        if use_truncation:
                            k_lo = lo_k
                            lim = kstar if kstar <= m + 1 else (m + 1)
                            while k_lo < lim and V[k_lo] <= eps_eff:
                                k_lo += 1
                            halo_lo = k_lo - halo_w
                            if halo_lo < 0:
                                halo_lo = 0
                            for h in range(halo_lo, k_lo):
                                V[h] = 0.0
                        continue
                    else:
                        acc.n_boundary_guard_fallbacks += 1

            step = m - 1
            if step == 0:
                acc.total_v09_equiv_nodes += 1
                acc.total_v14_nodes += 1
                acc.total_active_equiv_nodes += 1
                if kstar <= 0:
                    s_base = d_pow[0]
                    V[0] = s_base * ratio_pow[0] - K
                    cont0_out[0] = S0 * exp(-q * dt) - K * disc
                else:
                    lo = (k_lo - 1) if (use_truncation and k_lo > 0) else 0
                    if lo > 0:
                        acc.n_early_zero_exits += 1
                        V[0] = 0.0
                        cont0_out[0] = 0.0
                    else:
                        s_base = d_pow[0]
                        cont = w_u * V[1] + w_d * V[0]
                        cont0_out[0] = cont
                        intr = s_base * ratio_pow[0] - K
                        V[0] = intr if intr > cont else cont
                m = 0
                break

            s_base = d_pow[step]
            k = (kstar - 1) if kstar <= step else step
            new_kstar = kstar if kstar <= step else (step + 1)
            acc.total_v09_equiv_nodes += k + 1
            lo = (k_lo - 1) if (use_truncation and k_lo > 0) else 0
            if lo > step:
                acc.n_early_zero_exits += 1
                V[0] = 0.0
                cont0_out[0] = 0.0
                break

            v_right = V[k + 1]
            if kstar <= step:
                V[kstar] = s_base * ratio_pow[kstar] - K

            stopped_at = -1
            v_left = 0.0
            while k >= lo:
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

            if stopped_at >= 1 and lo < stopped_at:
                for j in range(lo, stopped_at - 1):
                    V[j] = w_u * V[j + 1] + w_d * V[j]
                V[stopped_at - 1] = w_u * v_left + w_d * V[stopped_at - 1]

            width = ((kstar - 1) if kstar <= step else step) - lo + 1
            if width > 0:
                acc.total_v14_nodes += width
                acc.total_active_equiv_nodes += width

            if use_truncation:
                k_lo = lo
                lim = new_kstar if new_kstar <= step + 1 else (step + 1)
                while k_lo < lim and V[k_lo] <= eps_eff:
                    k_lo += 1
                halo_lo = k_lo - halo_w
                if halo_lo < 0:
                    halo_lo = 0
                for h in range(halo_lo, k_lo):
                    V[h] = 0.0

            kstar = new_kstar
            m = step

    if not isfinite(V[0]):
        return NAN
    return _clamp_lower(V[0], _max0(xi * (S0 - K)))


cdef inline double _stacked_richardson_tel_nogil(
    signed char callput,
    double S0,
    double K,
    double r,
    double T,
    double sigma,
    double q,
    const V14BatchCtx* ctx,
    double* V,
    double* d_pow,
    double* ratio_pow,
    int* n_used_out,
    signed char* reason_out,
    int* pp_fb_out,
    StackedTelAccum* acc,
) noexcept nogil:
    """Telemetry-instrumented mirror of _stacked_richardson_single_nogil."""
    cdef bint is_call = callput > 0
    cdef bint is_american = ctx.is_american != 0
    cdef bint use_boundary = ctx.use_boundary != 0
    cdef bint use_truncation = ctx.use_truncation != 0
    cdef bint fuse_zone3 = ctx.fuse_zone3 != 0
    cdef double xi = 1.0 if is_call else -1.0
    cdef double intr, v_eu, eep_ub, sc_thresh, mu
    cdef double v_h, v_n, dummy_c0 = 0.0
    cdef double n_d, nh_d, np_d, n2, nh2, np2, raw
    cdef Py_ssize_t n_cur, n_prev, n_next, n_first_check
    cdef int rung = 0, used_tian = 0, dummy_tian = 0
    cdef bint force_tian = False
    cdef double v_cur, v_prev = 0.0, c0_cur = 0.0, c0_prev = 0.0
    cdef double r_cur = 0.0, r_prev = 0.0, r_cont = 0.0
    cdef double dv, dr, rc_err, proxy, thresh

    pp_fb_out[0] = 0
    if not _is_valid_row(S0, K, r, T, sigma, q):
        n_used_out[0] = 0
        reason_out[0] = REASON_INVALID
        return NAN

    if T == 0.0 or sigma == 0.0:
        n_used_out[0] = 0
        reason_out[0] = REASON_DEGENERATE
        return _price_degenerate_nogil(callput, S0, K, r, T, q, is_american)

    intr = _max0(xi * (S0 - K))

    if ctx.use_adaptive == 0:
        v_h = _stacked_tree_single_tel_nogil(
            callput, S0, K, r, T, sigma, q, ctx.n_half,
            is_american, use_boundary, False, False,
            use_truncation, ctx.otm_eps_mode_id, ctx.otm_c_eff,
            ctx.fuse_k, ctx.min_fuse_len, fuse_zone3,
            V, d_pow, ratio_pow, &dummy_c0, &used_tian, acc,
        )
        if not isfinite(v_h):
            n_used_out[0] = <int>ctx.nsteps
            reason_out[0] = REASON_INVALID
            return NAN

        force_tian = used_tian != 0
        v_n = _stacked_tree_single_tel_nogil(
            callput, S0, K, r, T, sigma, q, ctx.nsteps,
            is_american, use_boundary, force_tian, False,
            use_truncation, ctx.otm_eps_mode_id, ctx.otm_c_eff,
            ctx.fuse_k, ctx.min_fuse_len, fuse_zone3,
            V, d_pow, ratio_pow, &dummy_c0, &used_tian, acc,
        )
        if not isfinite(v_n):
            n_used_out[0] = <int>ctx.nsteps
            reason_out[0] = REASON_INVALID
            return NAN

        if (not force_tian) and (used_tian != 0):
            v_h = _stacked_tree_single_tel_nogil(
                callput, S0, K, r, T, sigma, q, ctx.n_half,
                is_american, use_boundary, True, False,
                use_truncation, ctx.otm_eps_mode_id, ctx.otm_c_eff,
                ctx.fuse_k, ctx.min_fuse_len, fuse_zone3,
                V, d_pow, ratio_pow, &dummy_c0, &dummy_tian, acc,
            )
            if not isfinite(v_h):
                n_used_out[0] = <int>ctx.nsteps
                reason_out[0] = REASON_INVALID
                return NAN

        n_d = <double>ctx.nsteps
        nh_d = <double>ctx.n_half
        n_used_out[0] = <int>ctx.nsteps
        reason_out[0] = REASON_FIXED_N
        if is_american:
            raw = (n_d * v_n - nh_d * v_h) / (n_d - nh_d)
            return _clamp_lower(raw, intr)
        else:
            n2 = n_d * n_d
            nh2 = nh_d * nh_d
            raw = (n2 * v_n - nh2 * v_h) / (n2 - nh2)
            return _max0(raw)

    mu = ctx.tol / ctx.l2_n_ref
    n_first_check = 4 * ctx.n_min + 3
    if n_first_check > ctx.n_max:
        n_first_check = ctx.n_max

    if ctx.use_analytic_sc != 0:
        if (not is_american) or _is_merton_no_exercise(is_call, r, q):
            n_used_out[0] = 0
            reason_out[0] = REASON_MERTON_BS
            return _bs_exact_nogil(xi, S0, K, r, q, sigma, T)

        if _is_perpetual_immediate_exercise(is_call, S0, K, r, q, sigma):
            n_used_out[0] = 0
            reason_out[0] = REASON_PERPETUAL_EX
            return intr

        if r >= 0.0 and q >= 0.0:
            v_eu = _bs_exact_nogil(xi, S0, K, r, q, sigma, T)
            eep_ub = _compute_eep_upper_bound(is_call, S0, K, r, q, sigma, T, v_eu)
            sc_thresh = (mu * (<double>n_first_check)) if ctx.tol_mode_id == 0 else ctx.tol
            if isfinite(v_eu) and isfinite(eep_ub) and eep_ub <= sc_thresh:
                n_used_out[0] = 0
                reason_out[0] = REASON_EEP_BOUND
                return _clamp_lower(v_eu, intr)

    n_cur = ctx.n_min
    n_prev = 0
    while True:
        v_cur = _stacked_tree_single_tel_nogil(
            callput, S0, K, r, T, sigma, q, n_cur,
            is_american, use_boundary, force_tian,
            (rung == 0 and is_american and ctx.pp_plateau_fallback != 0),
            use_truncation, ctx.otm_eps_mode_id, ctx.otm_c_eff,
            ctx.fuse_k, ctx.min_fuse_len, fuse_zone3,
            V, d_pow, ratio_pow, &c0_cur, &used_tian, acc,
        )
        if not isfinite(v_cur):
            if rung >= 1 and isfinite(v_prev):
                n_used_out[0] = <int>n_prev
                reason_out[0] = REASON_HIT_NMAX
                return r_prev if (rung >= 2 and isfinite(r_prev)) else v_prev
            if sigma * sqrt(T) <= 1e-12:
                v_cur = _price_degenerate_nogil(callput, S0, K, r, T, q, is_american)
                if isfinite(v_cur):
                    pp_fb_out[0] = 0
                    n_used_out[0] = 0
                    reason_out[0] = REASON_DEGENERATE
                    return v_cur
            n_used_out[0] = <int>n_cur
            reason_out[0] = REASON_INVALID
            return NAN

        if rung == 0 and used_tian != 0:
            force_tian = True
            if used_tian == 2:
                pp_fb_out[0] = 1
        elif rung >= 1 and (not force_tian) and used_tian != 0:
            force_tian = True
            v_prev = _stacked_tree_single_tel_nogil(
                callput, S0, K, r, T, sigma, q, n_prev,
                is_american, use_boundary, True, False,
                use_truncation, ctx.otm_eps_mode_id, ctx.otm_c_eff,
                ctx.fuse_k, ctx.min_fuse_len, fuse_zone3,
                V, d_pow, ratio_pow, &c0_prev, &dummy_tian, acc,
            )
            if not isfinite(v_prev):
                n_used_out[0] = <int>n_cur
                reason_out[0] = REASON_INVALID
                return NAN
            rung = 1

        if rung >= 1:
            n_d = <double>n_cur
            np_d = <double>n_prev
            if is_american:
                r_cur = _clamp_lower((n_d * v_cur - np_d * v_prev) / (n_d - np_d), intr)
                r_cont = (n_d * c0_cur - np_d * c0_prev) / (n_d - np_d)
            else:
                n2 = n_d * n_d
                np2 = np_d * np_d
                r_cur = _max0((n2 * v_cur - np2 * v_prev) / (n2 - np2))

            if rung >= 2:
                dv = fabs(v_cur - v_prev)
                dr = fabs(r_cur - r_prev)
                proxy = dr if dr >= ctx.kappa_dv * dv else (ctx.kappa_dv * dv)
                if (
                    is_american
                    and ctx.use_root_cont_guard != 0
                    and intr > 0.0
                    and v_cur <= intr + 1e-12
                    and isfinite(r_cont)
                ):
                    rc_err = _max0(r_cont - intr)
                    if rc_err > proxy:
                        proxy = rc_err
                thresh = (mu * n_d) if ctx.tol_mode_id == 0 else ctx.tol
                if proxy <= thresh:
                    n_used_out[0] = <int>n_cur
                    reason_out[0] = REASON_CONVERGED
                    return r_cur

        if n_cur >= ctx.n_max:
            n_used_out[0] = <int>n_cur
            reason_out[0] = REASON_HIT_NMAX
            return r_cur if rung >= 1 else v_cur

        v_prev = v_cur
        c0_prev = c0_cur
        r_prev = r_cur
        n_prev = n_cur
        n_next = 2 * n_cur + 1
        n_cur = ctx.n_max if n_next > ctx.n_max else n_next
        rung += 1


# =============================================================================
# Upfront Input Validation, Broadcasting & Stats Assembly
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


cdef int _parse_otm_eps_mode(str otm_eps_mode) except -1:
    if otm_eps_mode == "zero":
        return OTM_EPS_ZERO
    if otm_eps_mode == "fixed":
        return OTM_EPS_FIXED
    if otm_eps_mode == "inv_n2":
        return OTM_EPS_INV_N2
    if otm_eps_mode == "inv_n3":
        return OTM_EPS_INV_N3
    raise ValueError(
        f"otm_eps_mode must be 'zero', 'fixed', 'inv_n2', or 'inv_n3', got {otm_eps_mode!r}"
    )


cdef int _validate_stacked_params(
    double tol,
    int nsteps,
    str exercise,
    bint use_adaptive,
    int fuse_k,
    str tol_mode,
    double l2_n_ref,
    int n_min,
    int n_max,
    double kappa_dv,
    str otm_eps_mode,
    double otm_eps,
    double otm_eta,
    int min_fuse_len,
    bint* is_american_out,
    int* tol_mode_id_out,
    int* otm_mode_id_out,
) except -1:
    if not (isfinite(tol) and tol > 0.0):
        raise ValueError(f"tol must be finite and > 0.0, got {tol!r}")
    if exercise == "american":
        is_american_out[0] = True
    elif exercise == "european":
        is_american_out[0] = False
    else:
        raise ValueError(f"exercise must be 'american' or 'european', got {exercise!r}")
    if tol_mode == "l2":
        tol_mode_id_out[0] = 0
    elif tol_mode == "uniform":
        tol_mode_id_out[0] = 1
    else:
        raise ValueError(f"tol_mode must be 'l2' or 'uniform', got {tol_mode!r}")
    if not (isfinite(l2_n_ref) and l2_n_ref > 0.0):
        raise ValueError(f"l2_n_ref must be finite and > 0.0, got {l2_n_ref!r}")
    if not (isfinite(kappa_dv) and kappa_dv >= 0.0):
        raise ValueError(f"kappa_dv must be finite and >= 0.0, got {kappa_dv!r}")
    if fuse_k < 1 or fuse_k > 4:
        raise ValueError(f"fuse_k must be in {{1, 2, 3, 4}}, got {fuse_k}")
    if min_fuse_len < 1:
        raise ValueError(f"min_fuse_len must be >= 1, got {min_fuse_len}")
    otm_mode_id_out[0] = _parse_otm_eps_mode(otm_eps_mode)
    if not (isfinite(otm_eps) and otm_eps >= 0.0):
        raise ValueError(f"otm_eps must be finite and >= 0.0, got {otm_eps!r}")
    if not (isfinite(otm_eta) and otm_eta > 0.0 and otm_eta <= 1.0):
        raise ValueError(f"otm_eta must be finite in (0.0, 1.0], got {otm_eta!r}")
    if use_adaptive:
        if n_min < 3 or (n_min & 1) == 0:
            raise ValueError(f"n_min must be an odd integer >= 3, got {n_min}")
        if n_max < 2 * n_min + 1 or (n_max & 1) == 0 or n_max > _MAX_ALLOWED_N:
            raise ValueError(
                f"n_max must be an odd integer in [{2 * n_min + 1}, {_MAX_ALLOWED_N}], got {n_max}"
            )
    else:
        if nsteps < 3 or (nsteps & 1) == 0 or nsteps > _MAX_ALLOWED_N:
            raise ValueError(
                f"nsteps must be an odd integer in [3, {_MAX_ALLOWED_N}], got {nsteps}"
            )
    return 0


cdef dict _build_batch_stats(
    cnp.ndarray n_used_arr,
    cnp.ndarray reason_arr,
    Py_ssize_t n,
    bint use_adaptive,
    int nsteps,
    int n_half,
    int n_min,
    int n_max,
    int total_pp_fb,
    double otm_c_eff,
    int eff_threads,
    int eff_chunk,
):
    cdef dict n_used_hist = {}
    cdef dict reason_counts = {name: 0 for name in _REASON_NAMES}
    cdef double mean_n_used = 0.0
    cdef double mean_n_tree = 0.0
    cdef double total_work_units = 0.0
    cdef double effective_n = 0.0
    cdef double w_opt
    cdef int n_u, cnt, n_step, n_next_step, r_int
    cdef Py_ssize_t n_tree

    if n == 0:
        return {
            "n_used": n_used_arr,
            "stop_reason": reason_arr,
            "n_used_histogram": n_used_hist,
            "reason_counts": reason_counts,
            "mean_n_used": 0.0,
            "mean_n_tree": 0.0,
            "total_work_units": 0.0,
            "effective_n": 0.0,
            "n_hit_nmax": 0,
            "n_pp_plateau_fallbacks": 0,
            "otm_c_eff": float(otm_c_eff),
            "effective_threads": int(eff_threads),
            "effective_chunk_size": int(eff_chunk),
        }

    uniq_n, cnt_n = np.unique(n_used_arr, return_counts=True)
    for k_val, v_val in zip(uniq_n, cnt_n):
        n_used_hist[int(k_val)] = int(v_val)

    uniq_r, cnt_r = np.unique(reason_arr, return_counts=True)
    for r_val, rc_val in zip(uniq_r, cnt_r):
        r_int = int(r_val)
        if 0 <= r_int < len(_REASON_NAMES):
            reason_counts[_REASON_NAMES[r_int]] = int(rc_val)

    mean_n_used = float(np.mean(n_used_arr))
    tree_mask = n_used_arr > 0
    n_tree = <Py_ssize_t>int(np.sum(tree_mask))
    if n_tree > 0:
        mean_n_tree = float(np.mean(n_used_arr[tree_mask]))

    if use_adaptive:
        for n_u, cnt in n_used_hist.items():
            if n_u <= 0:
                continue
            w_opt = 0.0
            n_step = n_min
            while True:
                w_opt += (<double>n_step) * (<double>n_step)
                if n_step >= n_u:
                    break
                n_next_step = 2 * n_step + 1
                n_step = n_max if n_next_step > n_max else n_next_step
            total_work_units += w_opt * (<double>cnt)
    else:
        total_work_units = (<double>reason_counts["fixed_n"]) * (
            (<double>nsteps) * (<double>nsteps) + (<double>n_half) * (<double>n_half)
        )

    if total_work_units > 0.0:
        effective_n = math.sqrt((total_work_units / (<double>n)) / 1.25)

    return {
        "n_used": n_used_arr,
        "stop_reason": reason_arr,
        "n_used_histogram": n_used_hist,
        "reason_counts": reason_counts,
        "mean_n_used": mean_n_used,
        "mean_n_tree": mean_n_tree,
        "total_work_units": total_work_units,
        "effective_n": effective_n,
        "n_hit_nmax": int(reason_counts["hit_nmax"]),
        "n_pp_plateau_fallbacks": int(total_pp_fb if use_adaptive else 0),
        "otm_c_eff": float(otm_c_eff),
        "effective_threads": int(eff_threads),
        "effective_chunk_size": int(eff_chunk),
    }


# =============================================================================
# Public Python API
# =============================================================================

def price_batch_stacked_lr_richardson(
    callput,
    S,
    K,
    r,
    T,
    sigma,
    q,
    double tol=1e-4,
    int nsteps=51,
    str exercise="american",
    bint use_adaptive=True,
    bint use_truncation=True,
    bint use_lpt=True,
    bint use_ftz_daz=True,
    int fuse_k=4,
    str tol_mode="l2",
    double l2_n_ref=100.0,
    int n_min=7,
    int n_max=2047,
    double kappa_dv=0.25,
    bint use_boundary=True,
    bint use_analytic_short_circuit=True,
    bint use_root_cont_guard=True,
    bint pp_plateau_fallback=True,
    str otm_eps_mode="inv_n2",
    double otm_eps=1e-4,
    double otm_eta=0.03,
    int min_fuse_len=8,
    bint fuse_zone3=True,
    bint parallel=True,
    int num_threads=0,
    str schedule="dynamic",
    int chunk_size=0,
    bint return_stats=False,
):
    """Combined stacked Leisen-Reimer + Richardson batch pricer (v10 + v11 + v12 + v13)."""
    cdef bint is_american = True
    cdef int tol_mode_id = 0
    cdef int otm_mode_id = OTM_EPS_INV_N2
    cdef int sched_id = 1

    _validate_stacked_params(
        tol, nsteps, exercise, use_adaptive, fuse_k,
        tol_mode, l2_n_ref, n_min, n_max, kappa_dv,
        otm_eps_mode, otm_eps, otm_eta, min_fuse_len,
        &is_american, &tol_mode_id, &otm_mode_id,
    )
    sched_id = _parse_schedule(schedule)
    if chunk_size < 0:
        raise ValueError(f"chunk_size must be >= 0, got {chunk_size}")
    if num_threads < 0:
        raise ValueError(f"num_threads must be >= 0, got {num_threads}")

    cdef int eff_chunk = chunk_size if chunk_size > 0 else (4 if use_adaptive else 16)
    cdef Py_ssize_t n_half_sz = <Py_ssize_t>(((nsteps - 2) // 2) | 1) if not use_adaptive else 0
    cdef double otm_c_eff = _compute_otm_c_eff_nogil(
        use_adaptive, use_truncation, otm_mode_id, otm_eps, otm_eta,
        tol, tol_mode_id, l2_n_ref, <Py_ssize_t>n_min, <Py_ssize_t>n_max,
    )

    n_obj, cp_arr, S_arr, K_arr, r_arr, T_arr, sig_arr, q_arr = _coerce_and_broadcast_inputs(
        callput, S, K, r, T, sigma, q
    )
    cdef Py_ssize_t n = <Py_ssize_t>n_obj
    cdef cnp.ndarray[cnp.float64_t, ndim=1] out_arr = np.empty(n, dtype=np.float64)
    cdef cnp.ndarray[cnp.int32_t, ndim=1] n_used_arr
    cdef cnp.ndarray[cnp.int8_t, ndim=1] reason_arr

    cdef int n_slots = _resolve_hybrid_threads(num_threads) if parallel else 1

    if n == 0:
        if return_stats:
            n_used_arr = np.empty(0, dtype=np.int32)
            reason_arr = np.empty(0, dtype=np.int8)
            return out_arr, _build_batch_stats(
                n_used_arr, reason_arr, 0, use_adaptive, nsteps, <int>n_half_sz,
                n_min, n_max, 0, otm_c_eff, 1, eff_chunk,
            )
        return out_arr

    cdef const signed char* cp_ptr = <const signed char*>cnp.PyArray_DATA(cp_arr)
    cdef const double* S_ptr = <const double*>cnp.PyArray_DATA(S_arr)
    cdef const double* K_ptr = <const double*>cnp.PyArray_DATA(K_arr)
    cdef const double* r_ptr = <const double*>cnp.PyArray_DATA(r_arr)
    cdef const double* T_ptr = <const double*>cnp.PyArray_DATA(T_arr)
    cdef const double* sig_ptr = <const double*>cnp.PyArray_DATA(sig_arr)
    cdef const double* q_ptr = <const double*>cnp.PyArray_DATA(q_arr)
    cdef double* out_ptr = <double*>cnp.PyArray_DATA(out_arr)
    cdef int32_t* n_used_ptr = NULL
    cdef int8_t* reason_ptr = NULL

    if return_stats:
        n_used_arr = np.empty(n, dtype=np.int32)
        reason_arr = np.empty(n, dtype=np.int8)
        n_used_ptr = <int32_t*>cnp.PyArray_DATA(n_used_arr)
        reason_ptr = <int8_t*>cnp.PyArray_DATA(reason_arr)

    cdef Py_ssize_t n_first_check, max_n_ws, sub_len, stride_d
    cdef size_t bytes_d_slot
    cdef long long total_work
    cdef bint use_omp
    cdef int eff_slots, total_pp_fb = 0
    cdef double* ws_d = NULL
    cdef Py_ssize_t* order = NULL
    cdef unsigned char* buckets = NULL
    cdef V14BatchCtx ctx

    if use_adaptive:
        n_first_check = 4 * (<Py_ssize_t>n_min) + 3
        if n_first_check > <Py_ssize_t>n_max:
            n_first_check = <Py_ssize_t>n_max
        total_work = (<long long>n) * (<long long>n_first_check) * (<long long>n_first_check)
        max_n_ws = <Py_ssize_t>n_max
    else:
        total_work = (<long long>n) * (
            (<long long>nsteps) * (<long long>nsteps)
            + (<long long>n_half_sz) * (<long long>n_half_sz)
        )
        max_n_ws = <Py_ssize_t>nsteps

    use_omp = (
        parallel
        and (n_slots > 1)
        and (n >= 2)
        and (total_work >= _PARALLEL_WORK_THRESHOLD)
    )
    eff_slots = n_slots if use_omp else 1

    # Anti-4K-aliasing + 128-byte cache-line-aligned per-thread workspace
    sub_len = max_n_ws + 1
    if (sub_len & 511) == 0:
        sub_len += 8
    bytes_d_slot = (((<size_t>(3 * sub_len)) * sizeof(double) + 127) & (~(<size_t>127)))
    stride_d = <Py_ssize_t>(bytes_d_slot // sizeof(double))

    ctx.cp_ptr = cp_ptr
    ctx.S_ptr = S_ptr
    ctx.K_ptr = K_ptr
    ctx.r_ptr = r_ptr
    ctx.T_ptr = T_ptr
    ctx.sig_ptr = sig_ptr
    ctx.q_ptr = q_ptr
    ctx.nsteps = <Py_ssize_t>nsteps
    ctx.n_half = n_half_sz
    ctx.n_min = <Py_ssize_t>n_min
    ctx.n_max = <Py_ssize_t>n_max
    ctx.tol = tol
    ctx.l2_n_ref = l2_n_ref
    ctx.kappa_dv = kappa_dv
    ctx.otm_c_eff = otm_c_eff
    ctx.is_american = 1 if is_american else 0
    ctx.use_boundary = 1 if use_boundary else 0
    ctx.use_adaptive = 1 if use_adaptive else 0
    ctx.tol_mode_id = tol_mode_id
    ctx.use_analytic_sc = 1 if use_analytic_short_circuit else 0
    ctx.use_root_cont_guard = 1 if use_root_cont_guard else 0
    ctx.pp_plateau_fallback = 1 if pp_plateau_fallback else 0
    ctx.use_truncation = 1 if use_truncation else 0
    ctx.otm_eps_mode_id = otm_mode_id
    ctx.fuse_k = fuse_k
    ctx.min_fuse_len = min_fuse_len
    ctx.fuse_zone3 = 1 if fuse_zone3 else 0

    try:
        ws_d = <double*>malloc((<size_t>eff_slots) * bytes_d_slot)
        if ws_d == NULL:
            raise MemoryError("Failed to allocate thread workspace for v14")
        if use_omp and use_lpt:
            order = <Py_ssize_t*>malloc((<size_t>n) * sizeof(Py_ssize_t))
            buckets = <unsigned char*>malloc((<size_t>n) * sizeof(unsigned char))
            if order == NULL or buckets == NULL:
                raise MemoryError("Failed to allocate LPT buffers for v14")

        with nogil:
            if use_omp:
                if use_lpt:
                    if use_adaptive:
                        _build_lpt_order_adaptive_nogil(
                            n, cp_ptr, S_ptr, K_ptr, r_ptr, T_ptr, sig_ptr, q_ptr,
                            <Py_ssize_t>n_max, is_american, use_boundary,
                            use_analytic_short_circuit, buckets, order, NULL,
                        )
                    else:
                        _build_lpt_order_fixed_n_nogil(
                            n, cp_ptr, S_ptr, K_ptr, r_ptr, T_ptr, sig_ptr, q_ptr,
                            <Py_ssize_t>nsteps, is_american, use_boundary,
                            buckets, order, NULL,
                        )
                total_pp_fb = v14_omp_dispatch(
                    n,
                    order if use_lpt else NULL,
                    &ctx,
                    _v14_eval_cb,
                    ws_d,
                    stride_d,
                    sub_len,
                    out_ptr,
                    n_used_ptr,
                    reason_ptr,
                    n_slots,
                    sched_id,
                    eff_chunk,
                    1 if use_ftz_daz else 0,
                )
            else:
                total_pp_fb = v14_serial_dispatch(
                    n,
                    NULL,
                    &ctx,
                    _v14_eval_cb,
                    ws_d,
                    sub_len,
                    out_ptr,
                    n_used_ptr,
                    reason_ptr,
                    1 if use_ftz_daz else 0,
                )
    finally:
        free(ws_d)
        free(order)
        free(buckets)

    if return_stats:
        return out_arr, _build_batch_stats(
            n_used_arr, reason_arr, n, use_adaptive, nsteps, <int>n_half_sz,
            n_min, n_max, total_pp_fb, otm_c_eff, eff_slots, eff_chunk,
        )
    return out_arr


def price_single_stacked_lr_richardson(
    object callput,
    double S,
    double K,
    double r,
    double T,
    double sigma,
    double q=0.0,
    double tol=1e-4,
    int nsteps=51,
    str exercise="american",
    bint use_adaptive=True,
    bint use_truncation=True,
    bint use_ftz_daz=True,
    int fuse_k=4,
    str tol_mode="l2",
    double l2_n_ref=100.0,
    int n_min=7,
    int n_max=2047,
    double kappa_dv=0.25,
    bint use_boundary=True,
    bint use_analytic_short_circuit=True,
    bint use_root_cont_guard=True,
    bint pp_plateau_fallback=True,
    str otm_eps_mode="inv_n2",
    double otm_eps=1e-4,
    double otm_eta=0.03,
    int min_fuse_len=8,
    bint fuse_zone3=True,
):
    """Scalar wrapper invoking the exact same nogil kernel and MXCSR lifecycle as batch."""
    if isinstance(callput, (bool, np.bool_)) or not isinstance(callput, (int, np.integer)):
        raise ValueError(
            f"callput must be an integer strictly in {{-1, +1}}, got {callput!r}"
        )
    cdef int cp_int = int(callput)
    if cp_int != 1 and cp_int != -1:
        raise ValueError(f"callput must be strictly +1 or -1, got {callput!r}")

    cdef bint is_american = True
    cdef int tol_mode_id = 0
    cdef int otm_mode_id = OTM_EPS_INV_N2

    _validate_stacked_params(
        tol, nsteps, exercise, use_adaptive, fuse_k,
        tol_mode, l2_n_ref, n_min, n_max, kappa_dv,
        otm_eps_mode, otm_eps, otm_eta, min_fuse_len,
        &is_american, &tol_mode_id, &otm_mode_id,
    )

    cdef Py_ssize_t n_half_sz = <Py_ssize_t>(((nsteps - 2) // 2) | 1) if not use_adaptive else 0
    cdef double otm_c_eff = _compute_otm_c_eff_nogil(
        use_adaptive, use_truncation, otm_mode_id, otm_eps, otm_eta,
        tol, tol_mode_id, l2_n_ref, <Py_ssize_t>n_min, <Py_ssize_t>n_max,
    )
    cdef Py_ssize_t max_n_ws = <Py_ssize_t>n_max if use_adaptive else <Py_ssize_t>nsteps
    cdef Py_ssize_t sub_len = max_n_ws + 1
    if (sub_len & 511) == 0:
        sub_len += 8

    cdef signed char cp_val = <signed char>cp_int
    cdef double res = 0.0
    cdef double* ws_d = NULL
    cdef V14BatchCtx ctx

    ctx.cp_ptr = &cp_val
    ctx.S_ptr = &S
    ctx.K_ptr = &K
    ctx.r_ptr = &r
    ctx.T_ptr = &T
    ctx.sig_ptr = &sigma
    ctx.q_ptr = &q
    ctx.nsteps = <Py_ssize_t>nsteps
    ctx.n_half = n_half_sz
    ctx.n_min = <Py_ssize_t>n_min
    ctx.n_max = <Py_ssize_t>n_max
    ctx.tol = tol
    ctx.l2_n_ref = l2_n_ref
    ctx.kappa_dv = kappa_dv
    ctx.otm_c_eff = otm_c_eff
    ctx.is_american = 1 if is_american else 0
    ctx.use_boundary = 1 if use_boundary else 0
    ctx.use_adaptive = 1 if use_adaptive else 0
    ctx.tol_mode_id = tol_mode_id
    ctx.use_analytic_sc = 1 if use_analytic_short_circuit else 0
    ctx.use_root_cont_guard = 1 if use_root_cont_guard else 0
    ctx.pp_plateau_fallback = 1 if pp_plateau_fallback else 0
    ctx.use_truncation = 1 if use_truncation else 0
    ctx.otm_eps_mode_id = otm_mode_id
    ctx.fuse_k = fuse_k
    ctx.min_fuse_len = min_fuse_len
    ctx.fuse_zone3 = 1 if fuse_zone3 else 0

    try:
        ws_d = <double*>malloc((<size_t>(3 * sub_len)) * sizeof(double))
        if ws_d == NULL:
            raise MemoryError("Failed to allocate workspace for price_single_stacked_lr_richardson")
        with nogil:
            v14_serial_dispatch(
                1,
                NULL,
                &ctx,
                _v14_eval_cb,
                ws_d,
                sub_len,
                &res,
                NULL,
                NULL,
                1 if use_ftz_daz else 0,
            )
    finally:
        free(ws_d)

    return float(res)


def v14_runtime_info():
    """Return compile-time and runtime capabilities for Step 14."""
    cdef int max_t = omp_get_max_threads()
    if max_t < 1:
        max_t = 1
    cdef int default_t = _resolve_hybrid_threads(0)
    cdef uint32_t mxcsr = v14_mxcsr_get()
    env_val = os.environ.get("OMP_NUM_THREADS")
    return {
        "has_mxcsr": bool(V14_HAS_MXCSR),
        "fp_contract_fast": bool(V14_FP_CONTRACT_FAST),
        "omp_max_threads": int(max_t),
        "omp_num_threads_env": env_val,
        "default_hybrid_threads": int(default_t),
        "host_mxcsr": int(mxcsr),
        "host_mxcsr_hex": hex(mxcsr),
    }


def probe_mxcsr_lifecycle(int num_threads=0, bint use_ftz_daz=True):
    """Execute a lightweight OpenMP region recording each thread's MXCSR lifecycle."""
    if num_threads < 0:
        raise ValueError(f"num_threads must be >= 0, got {num_threads}")

    cdef int requested = _resolve_hybrid_threads(num_threads)
    cdef int actual = 0
    cdef uint32_t host_before = 0
    cdef uint32_t host_after = 0
    cdef uint32_t* before_arr = NULL
    cdef uint32_t* during_arr = NULL
    cdef uint32_t* after_arr = NULL
    cdef int t

    try:
        before_arr = <uint32_t*>malloc((<size_t>requested) * sizeof(uint32_t))
        during_arr = <uint32_t*>malloc((<size_t>requested) * sizeof(uint32_t))
        after_arr = <uint32_t*>malloc((<size_t>requested) * sizeof(uint32_t))
        if before_arr == NULL or during_arr == NULL or after_arr == NULL:
            raise MemoryError("Failed to allocate MXCSR probe buffers")

        with nogil:
            host_before = v14_mxcsr_get()
            v14_probe_mxcsr_omp(
                requested,
                1 if use_ftz_daz else 0,
                &actual,
                before_arr,
                during_arr,
                after_arr,
            )
            host_after = v14_mxcsr_get()

        w_before = [int(before_arr[t]) for t in range(actual)]
        w_during = [int(during_arr[t]) for t in range(actual)]
        w_after = [int(after_arr[t]) for t in range(actual)]
    finally:
        free(before_arr)
        free(during_arr)
        free(after_arr)

    return {
        "requested_threads": int(requested),
        "actual_threads": int(actual),
        "host_before": int(host_before),
        "host_after": int(host_after),
        "worker_before": w_before,
        "worker_during": w_during,
        "worker_after": w_after,
    }


def inspect_lpt_buckets(
    callput,
    S,
    K,
    r,
    T,
    sigma,
    q,
    int nsteps=51,
    str exercise="american",
    bint use_adaptive=True,
    int n_max=2047,
    bint use_boundary=True,
    bint use_analytic_short_circuit=True,
):
    """Return LPT bucket counts (0..15 adaptive or 0..7 fixed-N), buckets, and descending order."""
    cdef bint is_american
    if exercise == "american":
        is_american = True
    elif exercise == "european":
        is_american = False
    else:
        raise ValueError(f"exercise must be 'american' or 'european', got {exercise!r}")
    if use_adaptive:
        if n_max < 3 or (n_max & 1) == 0 or n_max > _MAX_ALLOWED_N:
            raise ValueError(f"n_max must be an odd integer in [3, {_MAX_ALLOWED_N}], got {n_max}")
    else:
        if nsteps < 1 or (nsteps & 1) == 0 or nsteps > _MAX_ALLOWED_N:
            raise ValueError(f"nsteps must be an odd integer in [1, {_MAX_ALLOWED_N}], got {nsteps}")

    n_obj, cp_arr, S_arr, K_arr, r_arr, T_arr, sig_arr, q_arr = _coerce_and_broadcast_inputs(
        callput, S, K, r, T, sigma, q
    )
    cdef Py_ssize_t n = <Py_ssize_t>n_obj
    cdef int num_buckets = 16 if use_adaptive else 8
    cdef str mode_name = "adaptive_16" if use_adaptive else "fixed_8"

    if n == 0:
        zero_counts = [0] * num_buckets
        return {
            "n_total": 0,
            "mode": mode_name,
            "num_buckets": num_buckets,
            "bucket_counts": list(zero_counts),
            "counts": list(zero_counts),
            "buckets": np.empty(0, dtype=np.uint8),
            "order": np.empty(0, dtype=np.int64),
        }

    cdef cnp.ndarray[cnp.uint8_t, ndim=1] buckets_arr = np.empty(n, dtype=np.uint8)
    cdef cnp.ndarray[cnp.intp_t, ndim=1] order_arr = np.empty(n, dtype=np.intp)
    cdef Py_ssize_t counts[16]
    cdef const signed char* cp_ptr = <const signed char*>cnp.PyArray_DATA(cp_arr)
    cdef const double* S_ptr = <const double*>cnp.PyArray_DATA(S_arr)
    cdef const double* K_ptr = <const double*>cnp.PyArray_DATA(K_arr)
    cdef const double* r_ptr = <const double*>cnp.PyArray_DATA(r_arr)
    cdef const double* T_ptr = <const double*>cnp.PyArray_DATA(T_arr)
    cdef const double* sig_ptr = <const double*>cnp.PyArray_DATA(sig_arr)
    cdef const double* q_ptr = <const double*>cnp.PyArray_DATA(q_arr)
    cdef unsigned char* b_ptr = <unsigned char*>cnp.PyArray_DATA(buckets_arr)
    cdef Py_ssize_t* o_ptr = <Py_ssize_t*>cnp.PyArray_DATA(order_arr)
    cdef int b

    for b in range(16):
        counts[b] = 0

    with nogil:
        if use_adaptive:
            _build_lpt_order_adaptive_nogil(
                n, cp_ptr, S_ptr, K_ptr, r_ptr, T_ptr, sig_ptr, q_ptr,
                <Py_ssize_t>n_max, is_american, use_boundary,
                use_analytic_short_circuit, b_ptr, o_ptr, counts,
            )
        else:
            _build_lpt_order_fixed_n_nogil(
                n, cp_ptr, S_ptr, K_ptr, r_ptr, T_ptr, sig_ptr, q_ptr,
                <Py_ssize_t>nsteps, is_american, use_boundary,
                b_ptr, o_ptr, counts,
            )

    counts_list = [int(counts[b]) for b in range(num_buckets)]
    return {
        "n_total": int(n),
        "mode": mode_name,
        "num_buckets": num_buckets,
        "bucket_counts": list(counts_list),
        "counts": list(counts_list),
        "buckets": buckets_arr,
        "order": np.asarray(order_arr, dtype=np.int64),
    }


def batch_stacked_telemetry(
    callput,
    S,
    K,
    r,
    T,
    sigma,
    q,
    double tol=1e-4,
    int nsteps=51,
    str exercise="american",
    bint use_adaptive=True,
    bint use_truncation=True,
    int fuse_k=4,
    str tol_mode="l2",
    double l2_n_ref=100.0,
    int n_min=7,
    int n_max=2047,
    double kappa_dv=0.25,
    bint use_boundary=True,
    bint use_analytic_short_circuit=True,
    bint use_root_cont_guard=True,
    bint pp_plateau_fallback=True,
    str otm_eps_mode="inv_n2",
    double otm_eps=1e-4,
    double otm_eta=0.03,
    int min_fuse_len=8,
    bint fuse_zone3=True,
):
    """Serial diagnostic telemetry kernel reporting adaptive, OTM, and fusion counters."""
    cdef bint is_american = True
    cdef int tol_mode_id = 0
    cdef int otm_mode_id = OTM_EPS_INV_N2

    _validate_stacked_params(
        tol, nsteps, exercise, use_adaptive, fuse_k,
        tol_mode, l2_n_ref, n_min, n_max, kappa_dv,
        otm_eps_mode, otm_eps, otm_eta, min_fuse_len,
        &is_american, &tol_mode_id, &otm_mode_id,
    )

    cdef Py_ssize_t n_half_sz = <Py_ssize_t>(((nsteps - 2) // 2) | 1) if not use_adaptive else 0
    cdef double otm_c_eff = _compute_otm_c_eff_nogil(
        use_adaptive, use_truncation, otm_mode_id, otm_eps, otm_eta,
        tol, tol_mode_id, l2_n_ref, <Py_ssize_t>n_min, <Py_ssize_t>n_max,
    )

    n_obj, cp_arr, S_arr, K_arr, r_arr, T_arr, sig_arr, q_arr = _coerce_and_broadcast_inputs(
        callput, S, K, r, T, sigma, q
    )
    cdef Py_ssize_t n = <Py_ssize_t>n_obj
    cdef cnp.ndarray[cnp.int32_t, ndim=1] n_used_arr = np.empty(n, dtype=np.int32)
    cdef cnp.ndarray[cnp.int8_t, ndim=1] reason_arr = np.empty(n, dtype=np.int8)

    if n == 0:
        base_stats = _build_batch_stats(
            n_used_arr, reason_arr, 0, use_adaptive, nsteps, <int>n_half_sz,
            n_min, n_max, 0, otm_c_eff, 1, 1,
        )
        return {
            "n_total": 0,
            "n_used_histogram": base_stats["n_used_histogram"],
            "reason_counts": base_stats["reason_counts"],
            "mean_n_used": 0.0,
            "mean_n_tree": 0.0,
            "effective_n": 0.0,
            "n_pp_plateau_fallbacks": 0,
            "n_hit_nmax": 0,
            "otm_c_eff": float(otm_c_eff),
            "total_v09_equiv_nodes": 0,
            "total_v14_nodes": 0,
            "node_ratio_vs_v09": 0.0,
            "n_early_zero_exits": 0,
            "n_supersteps_zone3": 0,
            "n_supersteps_cone_exit": 0,
            "n_supersteps_european": 0,
            "n_boundary_guard_fallbacks": 0,
            "n_weight_guarded": 0,
            "fused_node_fraction": 0.0,
        }

    cdef const signed char* cp_ptr = <const signed char*>cnp.PyArray_DATA(cp_arr)
    cdef const double* S_ptr = <const double*>cnp.PyArray_DATA(S_arr)
    cdef const double* K_ptr = <const double*>cnp.PyArray_DATA(K_arr)
    cdef const double* r_ptr = <const double*>cnp.PyArray_DATA(r_arr)
    cdef const double* T_ptr = <const double*>cnp.PyArray_DATA(T_arr)
    cdef const double* sig_ptr = <const double*>cnp.PyArray_DATA(sig_arr)
    cdef const double* q_ptr = <const double*>cnp.PyArray_DATA(q_arr)
    cdef int32_t* n_used_ptr = <int32_t*>cnp.PyArray_DATA(n_used_arr)
    cdef int8_t* reason_ptr = <int8_t*>cnp.PyArray_DATA(reason_arr)

    cdef Py_ssize_t max_n_ws = <Py_ssize_t>n_max if use_adaptive else <Py_ssize_t>nsteps
    cdef Py_ssize_t sub_len = max_n_ws + 1
    if (sub_len & 511) == 0:
        sub_len += 8

    cdef double* ws_d = NULL
    cdef V14BatchCtx ctx
    cdef StackedTelAccum acc
    cdef Py_ssize_t i
    cdef int local_n_used = 0, local_pp_fb = 0, total_pp_fb = 0
    cdef signed char local_reason = 0

    acc.total_v09_equiv_nodes = 0
    acc.total_v14_nodes = 0
    acc.total_active_equiv_nodes = 0
    acc.total_fused_equiv_nodes = 0
    acc.n_early_zero_exits = 0
    acc.n_supersteps_zone3 = 0
    acc.n_supersteps_cone_exit = 0
    acc.n_supersteps_european = 0
    acc.n_boundary_guard_fallbacks = 0
    acc.n_weight_guarded = 0

    ctx.cp_ptr = cp_ptr
    ctx.S_ptr = S_ptr
    ctx.K_ptr = K_ptr
    ctx.r_ptr = r_ptr
    ctx.T_ptr = T_ptr
    ctx.sig_ptr = sig_ptr
    ctx.q_ptr = q_ptr
    ctx.nsteps = <Py_ssize_t>nsteps
    ctx.n_half = n_half_sz
    ctx.n_min = <Py_ssize_t>n_min
    ctx.n_max = <Py_ssize_t>n_max
    ctx.tol = tol
    ctx.l2_n_ref = l2_n_ref
    ctx.kappa_dv = kappa_dv
    ctx.otm_c_eff = otm_c_eff
    ctx.is_american = 1 if is_american else 0
    ctx.use_boundary = 1 if use_boundary else 0
    ctx.use_adaptive = 1 if use_adaptive else 0
    ctx.tol_mode_id = tol_mode_id
    ctx.use_analytic_sc = 1 if use_analytic_short_circuit else 0
    ctx.use_root_cont_guard = 1 if use_root_cont_guard else 0
    ctx.pp_plateau_fallback = 1 if pp_plateau_fallback else 0
    ctx.use_truncation = 1 if use_truncation else 0
    ctx.otm_eps_mode_id = otm_mode_id
    ctx.fuse_k = fuse_k
    ctx.min_fuse_len = min_fuse_len
    ctx.fuse_zone3 = 1 if fuse_zone3 else 0

    try:
        ws_d = <double*>malloc((<size_t>(3 * sub_len)) * sizeof(double))
        if ws_d == NULL:
            raise MemoryError("Failed to allocate workspace for batch_stacked_telemetry")
        with nogil:
            for i in range(n):
                local_pp_fb = 0
                _stacked_richardson_tel_nogil(
                    cp_ptr[i], S_ptr[i], K_ptr[i], r_ptr[i], T_ptr[i],
                    sig_ptr[i], q_ptr[i], &ctx,
                    ws_d, ws_d + sub_len, ws_d + 2 * sub_len,
                    &local_n_used, &local_reason, &local_pp_fb, &acc,
                )
                n_used_ptr[i] = <int32_t>local_n_used
                reason_ptr[i] = <int8_t>local_reason
                total_pp_fb += local_pp_fb
    finally:
        free(ws_d)

    base_stats = _build_batch_stats(
        n_used_arr, reason_arr, n, use_adaptive, nsteps, <int>n_half_sz,
        n_min, n_max, total_pp_fb, otm_c_eff, 1, 1,
    )
    cdef double node_ratio = (
        (<double>acc.total_v14_nodes) / (<double>acc.total_v09_equiv_nodes)
        if acc.total_v09_equiv_nodes > 0
        else 0.0
    )
    cdef double fused_frac = (
        (<double>acc.total_fused_equiv_nodes) / (<double>acc.total_active_equiv_nodes)
        if acc.total_active_equiv_nodes > 0
        else 0.0
    )
    return {
        "n_total": int(n),
        "n_used_histogram": base_stats["n_used_histogram"],
        "reason_counts": base_stats["reason_counts"],
        "mean_n_used": base_stats["mean_n_used"],
        "mean_n_tree": base_stats["mean_n_tree"],
        "effective_n": base_stats["effective_n"],
        "n_pp_plateau_fallbacks": base_stats["n_pp_plateau_fallbacks"],
        "n_hit_nmax": base_stats["n_hit_nmax"],
        "otm_c_eff": float(otm_c_eff),
        "total_v09_equiv_nodes": int(acc.total_v09_equiv_nodes),
        "total_v14_nodes": int(acc.total_v14_nodes),
        "node_ratio_vs_v09": float(node_ratio),
        "n_early_zero_exits": int(acc.n_early_zero_exits),
        "n_supersteps_zone3": int(acc.n_supersteps_zone3),
        "n_supersteps_cone_exit": int(acc.n_supersteps_cone_exit),
        "n_supersteps_european": int(acc.n_supersteps_european),
        "n_boundary_guard_fallbacks": int(acc.n_boundary_guard_fallbacks),
        "n_weight_guarded": int(acc.n_weight_guarded),
        "fused_node_fraction": float(fused_frac),
    }


def count_lr_fallbacks(
    callput,
    S,
    K,
    r,
    T,
    sigma,
    q,
    int nsteps=51,
):
    """Return LR fallback and non-straddling (u <= 1 or d >= 1) telemetry counts."""
    if nsteps < 1 or (nsteps & 1) == 0:
        raise ValueError(f"Leisen-Reimer requires an odd nsteps >= 1, got {nsteps}")

    n_obj, cp_arr, S_arr, K_arr, r_arr, T_arr, sig_arr, q_arr = _coerce_and_broadcast_inputs(
        callput, S, K, r, T, sigma, q
    )
    cdef Py_ssize_t n = <Py_ssize_t>n_obj
    if n == 0:
        return {
            "n_total": 0,
            "n_valid": 0,
            "n_lr_ok": 0,
            "n_lr_fallbacks": 0,
            "n_non_straddling": 0,
            "n_degenerate_or_invalid": 0,
        }

    cdef const double* S_ptr = <const double*>cnp.PyArray_DATA(S_arr)
    cdef const double* K_ptr = <const double*>cnp.PyArray_DATA(K_arr)
    cdef const double* r_ptr = <const double*>cnp.PyArray_DATA(r_arr)
    cdef const double* T_ptr = <const double*>cnp.PyArray_DATA(T_arr)
    cdef const double* sig_ptr = <const double*>cnp.PyArray_DATA(sig_arr)
    cdef const double* q_ptr = <const double*>cnp.PyArray_DATA(q_arr)

    cdef Py_ssize_t i
    cdef Py_ssize_t n_valid = 0, n_lr_ok = 0, n_fallbacks = 0, n_non_straddle = 0
    cdef double s_i, k_i, r_i, t_i, sig_i, q_i
    cdef double u = 0.0, d = 0.0, p = 0.0, qp = 0.0
    cdef int p_status

    with nogil:
        for i in range(n):
            s_i = S_ptr[i]
            k_i = K_ptr[i]
            r_i = r_ptr[i]
            t_i = T_ptr[i]
            sig_i = sig_ptr[i]
            q_i = q_ptr[i]
            if not _is_valid_row(s_i, k_i, r_i, t_i, sig_i, q_i) or t_i == 0.0 or sig_i == 0.0:
                continue
            n_valid += 1
            p_status = lr_params_c(s_i, k_i, r_i, q_i, sig_i, t_i, nsteps, &u, &d, &p, &qp)
            if p_status == 0:
                n_lr_ok += 1
                if not (d < 1.0 and u > 1.0):
                    n_non_straddle += 1
            else:
                n_fallbacks += 1

    return {
        "n_total": int(n),
        "n_valid": int(n_valid),
        "n_lr_ok": int(n_lr_ok),
        "n_lr_fallbacks": int(n_fallbacks),
        "n_non_straddling": int(n_non_straddle),
        "n_degenerate_or_invalid": int(n - n_valid),
    }
