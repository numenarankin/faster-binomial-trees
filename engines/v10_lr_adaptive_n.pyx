# cython: language_level=3
# cython: boundscheck=False
# cython: wraparound=False
# cython: cdivision=True
# cython: nonecheck=False
# cython: initializedcheck=False
"""Step 10: Per-Contract Adaptive N on Parallel Leisen-Reimer + Richardson (Cython + OpenMP).

Implements `v10_lr_adaptive_n` building directly on `v09_batch_parallel_lr`:
  - Zero-waste geometric odd-N doubling ladder N_{k+1} = 2 * N_k + 1 reusing
    V(N_{k-1}) identically as canonical N_half = ((N - 2) // 2) | 1
  - Exact generalized Richardson extrapolation for American (order 1) and
    European (order 2) options on both full doublings and capped non-Mersenne n_max
  - Three O(1) analytic short-circuits (toggleable via use_analytic_short_circuit):
      1. Exact European / Merton no-exercise Black-Scholes
      2. Exact perpetual American immediate-exercise certificate (S >= S*_inf or S <= S*_inf)
      3. Rigorous Kim-Jacka + Merton-sandwich early-exercise premium upper bound
  - Three American stopping-trap guards:
      1. Mandatory 3-point minimum (first check at rung k >= 2, N_2 = 4 * n_min + 3)
         + dual-residual proxy max(|R_k - R_{k-1}|, kappa_dv * |V_k - V_{k-1}|)
      2. Unclamped step-0 root continuation Richardson guard (use_root_cont_guard)
         captured explicitly on all 6 exit paths of the tree kernel
      3. Rung-0 Peizer-Pratt saturation plateau Tian fallback (pp_plateau_fallback)
         checked before backward induction and latched across all subsequent rungs
  - Lagrange-optimal L2 chain-RMSE stopping (tol_mode="l2") and uniform per-contract
    stopping (tol_mode="uniform")
  - Anti-4K-aliasing per-thread workspaces padded to 128-byte boundaries
  - LPT descending cost-sorted job queue (NaN/Inf-safe C qsort on T * sigma * sqrt(T))
    with OpenMP dynamic/guided/static scheduling
  - NaN-propagating ternary clamps throughout (strictly zero C99 fmax/fmin)
"""

import math

from cython.parallel cimport prange, threadid
from libc.math cimport HUGE_VAL, NAN, exp, fabs, isfinite, log, sqrt
from libc.stdint cimport SIZE_MAX
from libc.stdlib cimport free, malloc, qsort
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

_REASON_NAMES = (
    "invalid",
    "degenerate",
    "merton_bs",
    "perpetual_ex",
    "eep_bound",
    "converged",
    "hit_nmax",
)


cdef struct JobEntry:
    double key
    Py_ssize_t orig_idx


cdef int _cmp_job_desc(const void* pa, const void* pb) noexcept nogil:
    """Deterministic descending comparator on finite keys, tie-breaking on orig_idx ascending."""
    cdef const JobEntry* a = <const JobEntry*>pa
    cdef const JobEntry* b = <const JobEntry*>pb
    if a.key > b.key:
        return -1
    if a.key < b.key:
        return 1
    if a.orig_idx < b.orig_idx:
        return -1
    if a.orig_idx > b.orig_idx:
        return 1
    return 0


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
# Extended Plain Leisen-Reimer Single-Tree Kernel (Captures cont0 & used_tian)
# =============================================================================

cdef double _price_log_space_single_ext_nogil(
    bint is_call,
    double K,
    double w_u,
    double w_d,
    double log_S0,
    double log_u,
    double log_d,
    Py_ssize_t nsteps,
    bint is_american,
    double* V,
    double* cont0_out,
) noexcept nogil:
    """Unclamped log-space plain tree evaluation capturing step-0 continuation."""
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
        for step in range(nsteps - 1, -1, -1):
            for k in range(step + 1):
                V[k] = w_u * V[k + 1] + w_d * V[k]
        cont0_out[0] = V[0]

    return V[0]


cdef inline double _lr_price_single_ext_nogil(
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
    double* V,
    double* d_pow,
    double* ratio_pow,
    double* cont0_out,
    int* used_tian_out,
) noexcept nogil:
    """Single-contract plain LR/Tian kernel returning V[0], unclamped cont0, and Tian status.

    used_tian_out[0]:
      0 = Leisen-Reimer
      1 = Tian (forced or lr_params_c failure)
      2 = Tian (rung-0 Peizer-Pratt saturation plateau min(p, qp) < 1e-6)
    """
    cdef int p_status
    cdef bint is_call = callput > 0
    cdef bint eff_american, do_prune
    cdef double xi = 1.0 if is_call else -1.0
    cdef double dt, u = 0.0, d = 0.0, p = 0.0, qp = 0.0
    cdef double disc, w_u, w_d
    cdef double log_S0, log_K, log_u, log_d, log_ratio, max_log_s, min_log_s
    cdef double s_base, cont, intr, v_res, v_right, v_left
    cdef Py_ssize_t step, step2, k, j, kstar, new_kstar, stopped_at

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
            p_status = tian_params_c(r, q, sigma, dt, &u, &d, &p)
            if p_status != 0:
                return NAN
            qp = 1.0 - p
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

    # True spot overflow check
    max_log_s = log_S0 + (<double>nsteps) * (log_u if log_u > 0.0 else 0.0)
    if log_S0 + (<double>nsteps) * log_d > max_log_s:
        max_log_s = log_S0 + (<double>nsteps) * log_d
    if max_log_s > 700.0:
        return NAN

    eff_american = is_american and not (use_boundary and _is_merton_no_exercise(is_call, r, q))

    # Exit Path (b): log-space fallback when (u/d)^N overflows or min spot underflows
    min_log_s = log_S0 + (<double>nsteps) * log_d
    if (<double>nsteps) * fabs(log_ratio) > 680.0 or min_log_s < -680.0:
        v_res = _price_log_space_single_ext_nogil(
            is_call, K, w_u, w_d, log_S0, log_u, log_d, nsteps, eff_american, V, cont0_out
        )
        return v_res if isfinite(v_res) else NAN

    _fill_general_spot_tables(S0, log_S0, u, d, log_d, log_ratio, nsteps, d_pow, ratio_pow)

    # Exit Path (a): European or Merton no-exercise pure continuation
    if not eff_american:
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
        cont0_out[0] = V[0]
        return V[0] if isfinite(V[0]) else NAN

    do_prune = use_boundary and _can_prune_american(is_call, r, q, dt, u, d, p, qp)

    # Exit Path (c): Unpruned American path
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

    # --- Pruned American 3-Zone Path (plain LR, use_bbs=False, nsteps >= 3) ---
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
        # American Put: steps nsteps - 2 down to 1
        for step in range(nsteps - 2, 0, -1):
            if kstar < 0:
                # Exit Path (d): Permanent Cone Exit (plain tree, not use_bbs)
                for step2 in range(step, -1, -1):
                    for j in range(step2 + 1):
                        V[j] = w_u * V[j + 1] + w_d * V[j]
                cont0_out[0] = V[0]
                return V[0] if isfinite(V[0]) else NAN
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

        # American Put: step == 0 (kstar in {-1, 0, 1})
        if kstar < 0:
            # Exit Path (d) at step == 0
            V[0] = w_u * V[1] + w_d * V[0]
            cont0_out[0] = V[0]
        elif kstar >= 1:
            # Exit Path (e): step == 0 Zone 1 (both step-1 children exercised)
            s_base = d_pow[0]
            V[0] = K - s_base * ratio_pow[0]
            cont0_out[0] = xi * (S0 * exp(-q * dt) - K * disc)
        else:
            # Exit Path (f): step == 0 non-Zone-1 (kstar == 0)
            s_base = d_pow[0]
            cont = w_u * V[1] + w_d * V[0]
            cont0_out[0] = cont
            intr = K - s_base * ratio_pow[0]
            V[0] = intr if intr > cont else cont
    else:
        # American Call: steps nsteps - 2 down to 1
        for step in range(nsteps - 2, 0, -1):
            if kstar > step + 1:
                # Exit Path (d): Permanent Cone Exit (plain tree, not use_bbs)
                for step2 in range(step, -1, -1):
                    for j in range(step2 + 1):
                        V[j] = w_u * V[j + 1] + w_d * V[j]
                cont0_out[0] = V[0]
                return V[0] if isfinite(V[0]) else NAN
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

        # American Call: step == 0 (kstar in {0, 1, 2})
        if kstar > 1:
            # Exit Path (d) at step == 0
            V[0] = w_u * V[1] + w_d * V[0]
            cont0_out[0] = V[0]
        elif kstar <= 0:
            # Exit Path (e): step == 0 Zone 1 (both step-1 children exercised)
            s_base = d_pow[0]
            V[0] = s_base * ratio_pow[0] - K
            cont0_out[0] = xi * (S0 * exp(-q * dt) - K * disc)
        else:
            # Exit Path (f): step == 0 non-Zone-1 (kstar == 1)
            s_base = d_pow[0]
            cont = w_u * V[1] + w_d * V[0]
            cont0_out[0] = cont
            intr = s_base * ratio_pow[0] - K
            V[0] = intr if intr > cont else cont

    return V[0] if isfinite(V[0]) else NAN


# =============================================================================
# Adaptive Odd-N Doubling Richardson Driver (Single Contract, nogil)
# =============================================================================

cdef inline double _adaptive_lr_richardson_single_nogil(
    signed char callput,
    double S0,
    double K,
    double r,
    double T,
    double sigma,
    double q,
    bint is_american,
    bint use_boundary,
    double tol,
    int tol_mode_id,
    double l2_n_ref,
    double kappa_dv,
    Py_ssize_t n_min,
    Py_ssize_t n_max,
    bint use_analytic_short_circuit,
    bint use_root_cont_guard,
    bint pp_plateau_fallback,
    double* V,
    double* d_pow,
    double* ratio_pow,
    int* n_used_out,
    signed char* reason_out,
    int* pp_fb_flag_out,
) noexcept nogil:
    """Per-contract adaptive odd-N Leisen-Reimer + Richardson driver."""
    cdef bint is_call = callput > 0
    cdef double xi = 1.0 if is_call else -1.0
    cdef double intr, v_eu, eep_ub, sc_thresh, mu
    cdef Py_ssize_t n_cur, n_prev, n_next, n_first_check
    cdef int rung = 0, used_tian = 0, dummy_tian = 0
    cdef bint force_tian = False
    cdef double v_cur, v_prev = 0.0, c0_cur = 0.0, c0_prev = 0.0
    cdef double r_cur = 0.0, r_prev = 0.0, r_cont = 0.0
    cdef double dv, dr, rc_err, proxy, thresh, n_d, np_d, n2, np2

    pp_fb_flag_out[0] = 0
    if not _is_valid_row(S0, K, r, T, sigma, q):
        n_used_out[0] = 0
        reason_out[0] = REASON_INVALID
        return NAN

    if T == 0.0 or sigma == 0.0:
        n_used_out[0] = 0
        reason_out[0] = REASON_DEGENERATE
        return _price_degenerate_nogil(callput, S0, K, r, T, q, is_american)

    intr = _max0(xi * (S0 - K))
    mu = tol / l2_n_ref
    n_first_check = 4 * n_min + 3
    if n_first_check > n_max:
        n_first_check = n_max

    if use_analytic_short_circuit:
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
            sc_thresh = (mu * (<double>n_first_check)) if tol_mode_id == 0 else tol
            if isfinite(v_eu) and isfinite(eep_ub) and eep_ub <= sc_thresh:
                n_used_out[0] = 0
                reason_out[0] = REASON_EEP_BOUND
                return _clamp_lower(v_eu, intr)

    # Adaptive odd-N doubling ladder: N_0 -> 2*N_0 + 1 -> ... -> n_max
    n_cur = n_min
    n_prev = 0
    while True:
        v_cur = _lr_price_single_ext_nogil(
            callput, S0, K, r, T, sigma, q, n_cur, is_american, use_boundary,
            force_tian,
            (rung == 0 and is_american and pp_plateau_fallback),
            V, d_pow, ratio_pow, &c0_cur, &used_tian,
        )
        if not isfinite(v_cur):
            if sigma * sqrt(T) <= 1e-12:
                v_cur = _price_degenerate_nogil(callput, S0, K, r, T, q, is_american)
                if isfinite(v_cur):
                    pp_fb_flag_out[0] = 0
                    n_used_out[0] = 0
                    reason_out[0] = REASON_DEGENERATE
                    return v_cur
            n_used_out[0] = <int>n_cur
            reason_out[0] = REASON_INVALID
            return NAN

        # Latch Tian across all subsequent rungs if rung 0 used Tian (never mix LR and Tian)
        if rung == 0 and used_tian != 0:
            force_tian = True
            if used_tian == 2:
                pp_fb_flag_out[0] = 1
        elif rung >= 1 and (not force_tian) and used_tian != 0:
            # Defensive guard for synthetic inputs where lr_params_c fails at rung >= 1:
            # re-evaluate n_prev under Tian so Richardson never mixes LR and Tian schemes.
            force_tian = True
            v_prev = _lr_price_single_ext_nogil(
                callput, S0, K, r, T, sigma, q, n_prev, is_american, use_boundary,
                True, False, V, d_pow, ratio_pow, &c0_prev, &dummy_tian,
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
                proxy = dr if dr >= kappa_dv * dv else (kappa_dv * dv)
                if (
                    is_american
                    and use_root_cont_guard
                    and intr > 0.0
                    and v_cur <= intr + 1e-12
                    and isfinite(r_cont)
                ):
                    rc_err = _max0(r_cont - intr)
                    if rc_err > proxy:
                        proxy = rc_err
                thresh = (mu * n_d) if tol_mode_id == 0 else tol
                if proxy <= thresh:
                    n_used_out[0] = <int>n_cur
                    reason_out[0] = REASON_CONVERGED
                    return r_cur

        if n_cur >= n_max:
            n_used_out[0] = <int>n_cur
            reason_out[0] = REASON_HIT_NMAX
            return r_cur if rung >= 1 else v_cur

        v_prev = v_cur
        c0_prev = c0_cur
        r_prev = r_cur
        n_prev = n_cur
        n_next = 2 * n_cur + 1
        n_cur = n_max if n_next > n_max else n_next
        rung += 1


# =============================================================================
# Upfront Validation, Broadcasting & Telemetry Helpers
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


cdef int _validate_common_params(
    double tol,
    str exercise,
    str tol_mode,
    double l2_n_ref,
    int n_min,
    int n_max,
    double kappa_dv,
    bint* is_american_out,
    int* tol_mode_id_out,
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
    if n_min < 3 or (n_min & 1) == 0:
        raise ValueError(f"n_min must be an odd integer >= 3, got {n_min}")
    if n_max < 2 * n_min + 1 or (n_max & 1) == 0 or n_max > _MAX_ALLOWED_N:
        raise ValueError(
            f"n_max must be an odd integer in [{2 * n_min + 1}, {_MAX_ALLOWED_N}], got {n_max}"
        )
    return 0


cdef int _parse_schedule(str schedule) except -1:
    if schedule == "dynamic":
        return 0
    if schedule == "guided":
        return 1
    if schedule == "static":
        return 2
    raise ValueError(f"schedule must be 'dynamic', 'guided', or 'static', got {schedule!r}")


cdef dict _build_batch_stats(
    cnp.ndarray n_used_arr,
    cnp.ndarray reason_arr,
    Py_ssize_t n,
    int n_min,
    int n_max,
    int total_pp_fb,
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
        "n_pp_plateau_fallbacks": int(total_pp_fb),
    }


# =============================================================================
# Public Python API
# =============================================================================

def price_batch_adaptive_lr_richardson(
    callput,
    S,
    K,
    r,
    T,
    sigma,
    q,
    double tol=1e-4,
    str exercise="american",
    str tol_mode="l2",
    double l2_n_ref=100.0,
    int n_min=7,
    int n_max=2047,
    double kappa_dv=0.25,
    bint use_boundary=True,
    bint use_analytic_short_circuit=True,
    bint use_root_cont_guard=True,
    bint pp_plateau_fallback=True,
    bint sort_by_cost=True,
    bint parallel=True,
    int num_threads=0,
    str schedule="dynamic",
    int chunksize=4,
    bint return_stats=False,
):
    """Price a batch of options via per-contract adaptive odd-N LR + Richardson.

    Parameters
    ----------
    callput, S, K, r, T, sigma, q : scalar or 1D array-like
        Contract inputs (strictly broadcastable, callput in {-1, +1}).
    tol : float, default 1e-4
        Target dollar tolerance (> 0, finite).
    exercise : {"american", "european"}, default "american"
    tol_mode : {"l2", "uniform"}, default "l2"
        "l2": Lagrange-optimal chain RMSE stopping proxy <= (tol / l2_n_ref) * N_k.
        "uniform": Uniform per-contract cap proxy <= tol.
    l2_n_ref : float, default 100.0
        Reference step scale mapping tol to mu = tol / l2_n_ref in "l2" mode.
    n_min : int, default 7
        Starting odd step count on the doubling ladder (odd, >= 3).
    n_max : int, default 2047
        Maximum odd step count (odd, >= 2 * n_min + 1, <= 65535).
    kappa_dv : float, default 0.25
        Anti-zero-crossing weight on |V(N_k) - V(N_{k-1})|.
    use_boundary : bool, default True
        Enable Step 7 3-zone boundary pruning and lazy materialization.
    use_analytic_short_circuit : bool, default True
        Enable O(1) European/Merton BS, perpetual immediate-exercise, and
        Kim-Jacka / Merton-sandwich early-exercise upper bound short-circuits.
    use_root_cont_guard : bool, default True
        Enable unclamped step-0 continuation Richardson guard against false
        immediate-exercise collapse at coarse N.
    pp_plateau_fallback : bool, default True
        Route active American contracts with min(p, qp) < 1e-6 at rung 0
        to cancellation-free Tian parameterization before backward induction
        and latch Tian across all subsequent rungs.
    sort_by_cost : bool, default True
        Sort jobs descending by T * sigma * sqrt(T) (LPT) before OpenMP prange.
    parallel : bool, default True
    num_threads : int, default 0
        0 uses omp_get_max_threads(); positive integer pins OpenMP thread count.
    schedule : {"dynamic", "guided", "static"}, default "dynamic"
    chunksize : int, default 4
        OpenMP chunksize for dynamic scheduling (must be >= 1).
    return_stats : bool, default False
        If False, returns 1D float64 ndarray of prices.
        If True, returns (prices, stats_dict).
    """
    cdef bint is_american = True
    cdef int tol_mode_id = 0
    cdef int sched_id = 0

    _validate_common_params(
        tol, exercise, tol_mode, l2_n_ref, n_min, n_max, kappa_dv,
        &is_american, &tol_mode_id,
    )
    sched_id = _parse_schedule(schedule)
    if chunksize < 1:
        raise ValueError(f"chunksize must be >= 1, got {chunksize}")
    if num_threads < 0:
        raise ValueError(f"num_threads must be >= 0, got {num_threads}")

    n_obj, cp_arr, S_arr, K_arr, r_arr, T_arr, sig_arr, q_arr = _coerce_and_broadcast_inputs(
        callput, S, K, r, T, sigma, q
    )
    cdef Py_ssize_t n = <Py_ssize_t>n_obj
    cdef cnp.ndarray[cnp.float64_t, ndim=1] out_arr = np.empty(n, dtype=np.float64)
    cdef cnp.ndarray[cnp.int32_t, ndim=1] n_used_arr
    cdef cnp.ndarray[cnp.int8_t, ndim=1] reason_arr

    if n == 0:
        if return_stats:
            n_used_arr = np.empty(0, dtype=np.int32)
            reason_arr = np.empty(0, dtype=np.int8)
            return out_arr, _build_batch_stats(n_used_arr, reason_arr, 0, n_min, n_max, 0)
        return out_arr

    cdef const cnp.int8_t* cp_ptr = <const cnp.int8_t*>cnp.PyArray_DATA(cp_arr)
    cdef const double* S_ptr = <const double*>cnp.PyArray_DATA(S_arr)
    cdef const double* K_ptr = <const double*>cnp.PyArray_DATA(K_arr)
    cdef const double* r_ptr = <const double*>cnp.PyArray_DATA(r_arr)
    cdef const double* T_ptr = <const double*>cnp.PyArray_DATA(T_arr)
    cdef const double* sig_ptr = <const double*>cnp.PyArray_DATA(sig_arr)
    cdef const double* q_ptr = <const double*>cnp.PyArray_DATA(q_arr)
    cdef double* out_ptr = <double*>cnp.PyArray_DATA(out_arr)

    cdef cnp.int32_t* n_used_ptr = NULL
    cdef cnp.int8_t* reason_ptr = NULL
    if return_stats:
        n_used_arr = np.empty(n, dtype=np.int32)
        reason_arr = np.empty(n, dtype=np.int8)
        n_used_ptr = <cnp.int32_t*>cnp.PyArray_DATA(n_used_arr)
        reason_ptr = <cnp.int8_t*>cnp.PyArray_DATA(reason_arr)

    cdef Py_ssize_t n_min_sz = <Py_ssize_t>n_min
    cdef Py_ssize_t n_max_sz = <Py_ssize_t>n_max
    cdef Py_ssize_t n_first_check = 4 * n_min_sz + 3
    if n_first_check > n_max_sz:
        n_first_check = n_max_sz

    cdef int n_slots, eff_slots
    cdef long long min_batch_work
    cdef bint use_omp

    if not parallel:
        n_slots = 1
    elif num_threads > 0:
        n_slots = num_threads
    else:
        n_slots = omp_get_max_threads()
        if n_slots < 1:
            n_slots = 1

    min_batch_work = (<long long>n) * (<long long>n_first_check) * (<long long>n_first_check)
    use_omp = (
        parallel
        and (n_slots > 1)
        and (n >= 2)
        and (min_batch_work >= _PARALLEL_WORK_THRESHOLD)
    )
    eff_slots = n_slots if use_omp else 1

    # Per-thread workspace: 3 arrays (V, d_pow, ratio_pow) with anti-4K-aliasing stride
    # and 128-byte slot padding to eliminate false sharing.
    cdef Py_ssize_t sub_len = (n_max_sz + 1 + 7) & (~(<Py_ssize_t>7))
    if (((<size_t>sub_len) * sizeof(double)) & (<size_t>4095)) == 0:
        sub_len += 8
    cdef size_t bytes_d_slot = (((<size_t>(3 * sub_len)) * sizeof(double) + 127) & (~(<size_t>127)))
    cdef Py_ssize_t stride_d = <Py_ssize_t>(bytes_d_slot // sizeof(double))

    if (<size_t>eff_slots) > SIZE_MAX // bytes_d_slot:
        raise MemoryError("Thread workspace size overflow in v10")

    cdef double* ws_d = <double*>malloc((<size_t>eff_slots) * bytes_d_slot)
    if ws_d == NULL:
        raise MemoryError("Failed to allocate thread workspace for v10")

    cdef JobEntry* jobs = NULL
    cdef Py_ssize_t j, orig_idx
    cdef double raw_key, t_i, sig_i
    cdef int tid, local_n_used, local_pp_fb
    cdef signed char local_reason
    cdef int total_pp_fb = 0

    try:
        if sort_by_cost and n >= 2:
            if (<size_t>n) > SIZE_MAX // sizeof(JobEntry):
                raise MemoryError("Job queue allocation size overflow in v10")
            jobs = <JobEntry*>malloc((<size_t>n) * sizeof(JobEntry))
            if jobs == NULL:
                raise MemoryError("Failed to allocate LPT job queue for v10")

        with nogil:
            if jobs != NULL:
                for j in range(n):
                    jobs[j].orig_idx = j
                    t_i = T_ptr[j]
                    sig_i = sig_ptr[j]
                    if (
                        _is_valid_row(S_ptr[j], K_ptr[j], r_ptr[j], t_i, sig_i, q_ptr[j])
                        and t_i > 0.0
                        and sig_i > 0.0
                    ):
                        raw_key = t_i * sig_i * sqrt(t_i)
                        if isfinite(raw_key):
                            jobs[j].key = raw_key
                        else:
                            jobs[j].key = 1e300
                    else:
                        jobs[j].key = -1.0
                qsort(jobs, <size_t>n, sizeof(JobEntry), _cmp_job_desc)

            if use_omp:
                if sched_id == 0:
                    for j in prange(n, schedule="dynamic", chunksize=chunksize, num_threads=n_slots):
                        tid = threadid()
                        orig_idx = jobs[j].orig_idx if jobs != NULL else j
                        local_n_used = 0
                        local_reason = 0
                        local_pp_fb = 0
                        out_ptr[orig_idx] = _adaptive_lr_richardson_single_nogil(
                            cp_ptr[orig_idx], S_ptr[orig_idx], K_ptr[orig_idx], r_ptr[orig_idx],
                            T_ptr[orig_idx], sig_ptr[orig_idx], q_ptr[orig_idx],
                            is_american, use_boundary, tol, tol_mode_id, l2_n_ref, kappa_dv,
                            n_min_sz, n_max_sz, use_analytic_short_circuit, use_root_cont_guard,
                            pp_plateau_fallback,
                            ws_d + (<Py_ssize_t>tid) * stride_d,
                            ws_d + (<Py_ssize_t>tid) * stride_d + sub_len,
                            ws_d + (<Py_ssize_t>tid) * stride_d + 2 * sub_len,
                            &local_n_used, &local_reason, &local_pp_fb,
                        )
                        if n_used_ptr != NULL:
                            n_used_ptr[orig_idx] = local_n_used
                            reason_ptr[orig_idx] = local_reason
                        total_pp_fb += local_pp_fb
                elif sched_id == 1:
                    for j in prange(n, schedule="guided", num_threads=n_slots):
                        tid = threadid()
                        orig_idx = jobs[j].orig_idx if jobs != NULL else j
                        local_n_used = 0
                        local_reason = 0
                        local_pp_fb = 0
                        out_ptr[orig_idx] = _adaptive_lr_richardson_single_nogil(
                            cp_ptr[orig_idx], S_ptr[orig_idx], K_ptr[orig_idx], r_ptr[orig_idx],
                            T_ptr[orig_idx], sig_ptr[orig_idx], q_ptr[orig_idx],
                            is_american, use_boundary, tol, tol_mode_id, l2_n_ref, kappa_dv,
                            n_min_sz, n_max_sz, use_analytic_short_circuit, use_root_cont_guard,
                            pp_plateau_fallback,
                            ws_d + (<Py_ssize_t>tid) * stride_d,
                            ws_d + (<Py_ssize_t>tid) * stride_d + sub_len,
                            ws_d + (<Py_ssize_t>tid) * stride_d + 2 * sub_len,
                            &local_n_used, &local_reason, &local_pp_fb,
                        )
                        if n_used_ptr != NULL:
                            n_used_ptr[orig_idx] = local_n_used
                            reason_ptr[orig_idx] = local_reason
                        total_pp_fb += local_pp_fb
                else:
                    for j in prange(n, schedule="static", num_threads=n_slots):
                        tid = threadid()
                        orig_idx = jobs[j].orig_idx if jobs != NULL else j
                        local_n_used = 0
                        local_reason = 0
                        local_pp_fb = 0
                        out_ptr[orig_idx] = _adaptive_lr_richardson_single_nogil(
                            cp_ptr[orig_idx], S_ptr[orig_idx], K_ptr[orig_idx], r_ptr[orig_idx],
                            T_ptr[orig_idx], sig_ptr[orig_idx], q_ptr[orig_idx],
                            is_american, use_boundary, tol, tol_mode_id, l2_n_ref, kappa_dv,
                            n_min_sz, n_max_sz, use_analytic_short_circuit, use_root_cont_guard,
                            pp_plateau_fallback,
                            ws_d + (<Py_ssize_t>tid) * stride_d,
                            ws_d + (<Py_ssize_t>tid) * stride_d + sub_len,
                            ws_d + (<Py_ssize_t>tid) * stride_d + 2 * sub_len,
                            &local_n_used, &local_reason, &local_pp_fb,
                        )
                        if n_used_ptr != NULL:
                            n_used_ptr[orig_idx] = local_n_used
                            reason_ptr[orig_idx] = local_reason
                        total_pp_fb += local_pp_fb
            else:
                for j in range(n):
                    orig_idx = jobs[j].orig_idx if jobs != NULL else j
                    local_n_used = 0
                    local_reason = 0
                    local_pp_fb = 0
                    out_ptr[orig_idx] = _adaptive_lr_richardson_single_nogil(
                        cp_ptr[orig_idx], S_ptr[orig_idx], K_ptr[orig_idx], r_ptr[orig_idx],
                        T_ptr[orig_idx], sig_ptr[orig_idx], q_ptr[orig_idx],
                        is_american, use_boundary, tol, tol_mode_id, l2_n_ref, kappa_dv,
                        n_min_sz, n_max_sz, use_analytic_short_circuit, use_root_cont_guard,
                        pp_plateau_fallback,
                        ws_d,
                        ws_d + sub_len,
                        ws_d + 2 * sub_len,
                        &local_n_used, &local_reason, &local_pp_fb,
                    )
                    if n_used_ptr != NULL:
                        n_used_ptr[orig_idx] = local_n_used
                        reason_ptr[orig_idx] = local_reason
                    total_pp_fb += local_pp_fb
    finally:
        if jobs != NULL:
            free(jobs)
        free(ws_d)

    if return_stats:
        return out_arr, _build_batch_stats(n_used_arr, reason_arr, n, n_min, n_max, total_pp_fb)
    return out_arr


def price_single_adaptive_lr_richardson(
    callput,
    double S,
    double K,
    double r,
    double T,
    double sigma,
    double q=0.0,
    double tol=1e-4,
    str exercise="american",
    str tol_mode="l2",
    double l2_n_ref=100.0,
    int n_min=7,
    int n_max=2047,
    double kappa_dv=0.25,
    bint use_boundary=True,
    bint use_analytic_short_circuit=True,
    bint use_root_cont_guard=True,
    bint pp_plateau_fallback=True,
    bint return_stats=False,
):
    """Scalar wrapper invoking _adaptive_lr_richardson_single_nogil directly."""
    cdef bint is_american = True
    cdef int tol_mode_id = 0
    cdef int cp_int

    if isinstance(callput, (bool, np.bool_)):
        raise ValueError(f"callput must be +1 or -1, got bool {callput!r}")
    if isinstance(callput, (float, np.floating)):
        raise ValueError(f"callput must be integer +1 or -1, got float {callput!r}")
    try:
        cp_int = int(callput)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"callput must be +1 or -1, got {callput!r}") from exc
    if cp_int != callput or (cp_int != 1 and cp_int != -1):
        raise ValueError(f"callput must be +1 or -1, got {callput!r}")

    _validate_common_params(
        tol, exercise, tol_mode, l2_n_ref, n_min, n_max, kappa_dv,
        &is_american, &tol_mode_id,
    )

    cdef Py_ssize_t n_min_sz = <Py_ssize_t>n_min
    cdef Py_ssize_t n_max_sz = <Py_ssize_t>n_max
    cdef Py_ssize_t sub_len = (n_max_sz + 1 + 7) & (~(<Py_ssize_t>7))
    if (((<size_t>sub_len) * sizeof(double)) & (<size_t>4095)) == 0:
        sub_len += 8

    cdef double* ws_d = <double*>malloc((<size_t>(3 * sub_len)) * sizeof(double))
    if ws_d == NULL:
        raise MemoryError("Failed to allocate workspace for price_single_adaptive_lr_richardson")

    cdef double res
    cdef int local_n_used = 0
    cdef int local_pp_fb = 0
    cdef signed char local_reason = 0

    try:
        with nogil:
            res = _adaptive_lr_richardson_single_nogil(
                <signed char>cp_int, S, K, r, T, sigma, q,
                is_american, use_boundary, tol, tol_mode_id, l2_n_ref, kappa_dv,
                n_min_sz, n_max_sz, use_analytic_short_circuit, use_root_cont_guard,
                pp_plateau_fallback,
                ws_d,
                ws_d + sub_len,
                ws_d + 2 * sub_len,
                &local_n_used, &local_reason, &local_pp_fb,
            )
    finally:
        free(ws_d)

    if return_stats:
        return float(res), {
            "n_used": int(local_n_used),
            "stop_reason": int(local_reason),
            "stop_reason_name": _REASON_NAMES[local_reason] if 0 <= local_reason < len(_REASON_NAMES) else "unknown",
            "pp_plateau_fallback": bool(local_pp_fb),
        }
    return float(res)


def adaptive_n_summary(dict stats):
    """Format a concise human-readable telemetry summary from a return_stats dict."""
    n_used_arr = stats.get("n_used")
    n_total = int(len(n_used_arr)) if n_used_arr is not None else int(sum(stats.get("n_used_histogram", {}).values()))
    hist = stats.get("n_used_histogram", {})
    reasons = stats.get("reason_counts", {})
    mean_n = float(stats.get("mean_n_used", 0.0))
    mean_n_tree = float(stats.get("mean_n_tree", 0.0))
    eff_n = float(stats.get("effective_n", 0.0))
    work = float(stats.get("total_work_units", 0.0))
    n_hit = int(stats.get("n_hit_nmax", 0))
    n_pp = int(stats.get("n_pp_plateau_fallbacks", 0))

    hist_str = ", ".join(f"N={k}:{v}" for k, v in sorted(hist.items()))
    reason_str = ", ".join(f"{k}={v}" for k, v in reasons.items() if v > 0)
    if not reason_str:
        reason_str = "none"
    if not hist_str:
        hist_str = "empty"

    return (
        f"Adaptive-N Summary (n={n_total}): "
        f"mean_N={mean_n:.1f}, mean_N_tree={mean_n_tree:.1f}, eff_N={eff_n:.1f}, "
        f"work={work:.0f}, hit_nmax={n_hit}, pp_fallbacks={n_pp} | "
        f"reasons=[{reason_str}] | hist=[{hist_str}]"
    )
