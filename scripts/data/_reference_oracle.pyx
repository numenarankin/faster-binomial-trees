# cython: language_level=3, boundscheck=False, wraparound=False, cdivision=True, nonecheck=False, initializedcheck=False
"""Compiled Cython + OpenMP reference pricing oracle for Step 2.

Implements:
  - Analytical Black-Scholes-Merton using libc.math.erfc (bsm_european_batch)
  - Primary lattice-independent oracle: Quadratic-Graded Rannacher Crank-Nicolson
    + exact 1-pass Brennan-Schwartz LCP PDE solver with Richardson extrapolation
    (pde_cn_bs_batch, pde_cn_bs_richardson_batch, pde_cn_bs_richardson_scalar)
  - Cross-validator 1: Plain stabilized Leisen-Reimer (NO BBS) + generalized
    Richardson extrapolation (lr_plain_batch, lr_plain_richardson_batch)
  - Cross-validator 2: Cancellation-free Tian (1993) + BBSR (tian_bbsr_batch)
"""

from cython.parallel cimport prange
from libc.math cimport erfc, exp, expm1, fabs, floor, isfinite, log, sqrt
from libc.stdlib cimport free, malloc
from openmp cimport omp_get_max_threads

import numpy as np
cimport numpy as cnp

cdef double INV_SQRT2 = 0.707106781186547524400844362104849039


cdef inline double _norm_cdf(double x) noexcept nogil:
    return 0.5 * erfc(-x * INV_SQRT2)


cdef inline double _bsm_price_c(
    int callput,
    double S,
    double K,
    double r,
    double q,
    double sigma,
    double tau,
) noexcept nogil:
    cdef double disc_r, disc_q, F_disc, K_disc, xi, intr, v, d1, d2, put_val, call_val
    xi = 1.0 if callput >= 0 else -1.0
    if tau <= 0.0:
        intr = xi * (S - K)
        return 0.0 if intr < 0.0 else intr

    disc_r = exp(-r * tau)
    disc_q = exp(-q * tau)
    F_disc = S * disc_q
    K_disc = K * disc_r
    v = sigma * sqrt(tau)
    if v < 1e-12:
        intr = xi * (F_disc - K_disc)
        return 0.0 if intr < 0.0 else intr

    d1 = (log(S / K) + (r - q + 0.5 * sigma * sigma) * tau) / v
    d2 = d1 - v

    # Compute the OTM side directly and use put-call parity for the ITM side
    # to avoid deep-ITM catastrophic cancellation.
    if F_disc >= K_disc:
        put_val = K_disc * _norm_cdf(-d2) - F_disc * _norm_cdf(-d1)
        put_val = 0.0 if put_val < 0.0 else put_val
        if callput < 0:
            return put_val
        call_val = (F_disc - K_disc) + put_val
        return 0.0 if call_val < 0.0 else call_val
    else:
        call_val = F_disc * _norm_cdf(d1) - K_disc * _norm_cdf(d2)
        call_val = 0.0 if call_val < 0.0 else call_val
        if callput >= 0:
            return call_val
        put_val = (K_disc - F_disc) + call_val
        return 0.0 if put_val < 0.0 else put_val


cdef inline double _pde_domain_half_width(
    double S0,
    double K,
    double r,
    double q,
    double sigma,
    double T,
) noexcept nogil:
    cdef double x0 = log(S0 / K)
    cdef double mu = r - q - 0.5 * sigma * sigma
    cdef double sd = sigma * sqrt(T)
    cdef double drift_pad = fabs(mu) * T
    cdef double L = 6.5 * sd + drift_pad
    cdef double L2 = fabs(x0) + 4.5 * sd + drift_pad
    if L2 > L:
        L = L2
    if 0.05 > L:
        L = 0.05
    return L


cdef inline void _pde_substep_nogil(
    int callput,
    int is_american,
    double K,
    double r,
    double q,
    double L,
    double c_L,
    double c_C,
    double c_U,
    double dtau,
    double theta,
    double tau_next,
    Py_ssize_t nx,
    double* V,
    const double* g,
    double* rhs,
    double* d_tilde,
    double* b_tilde,
) noexcept nogil:
    cdef Py_ssize_t n_int = nx - 1
    cdef Py_ssize_t j
    cdef double a_L = -theta * dtau * c_L
    cdef double a_C = 1.0 - theta * dtau * c_C
    cdef double a_U = -theta * dtau * c_U
    cdef double one_m_th = 1.0 - theta
    cdef double b_L = one_m_th * dtau * c_L
    cdef double b_C = 1.0 + one_m_th * dtau * c_C
    cdef double b_U = one_m_th * dtau * c_U
    cdef double v_lo, v_hi, eu_bnd, intr_bnd, lam, val

    # Dirichlet boundary conditions at tau_next
    if callput < 0:
        v_hi = 0.0
        eu_bnd = K * exp(-r * tau_next) - K * exp(-L - q * tau_next)
        if is_american:
            intr_bnd = K - K * exp(-L)
            v_lo = intr_bnd if eu_bnd < intr_bnd else eu_bnd
        else:
            v_lo = eu_bnd
    else:
        v_lo = 0.0
        eu_bnd = K * exp(L - q * tau_next) - K * exp(-r * tau_next)
        if is_american:
            intr_bnd = K * exp(L) - K
            v_hi = intr_bnd if eu_bnd < intr_bnd else eu_bnd
        else:
            v_hi = eu_bnd

    # Explicit RHS for interior nodes j = 0..n_int-1 (spatial node i = j + 1)
    if theta == 1.0:
        for j in range(n_int):
            rhs[j] = V[j + 1]
    else:
        for j in range(n_int):
            rhs[j] = b_L * V[j] + b_C * V[j + 1] + b_U * V[j + 2]

    rhs[0] -= a_L * v_lo
    rhs[n_int - 1] -= a_U * v_hi

    # Exact 1-pass Brennan-Schwartz Thomas sweep
    if callput < 0:
        # Put: exercise region on the left -> eliminate backward, solve forward
        d_tilde[n_int - 1] = a_C
        b_tilde[n_int - 1] = rhs[n_int - 1]
        for j in range(n_int - 2, -1, -1):
            lam = a_U / d_tilde[j + 1]
            d_tilde[j] = a_C - lam * a_L
            b_tilde[j] = rhs[j] - lam * b_tilde[j + 1]

        val = b_tilde[0] / d_tilde[0]
        if is_american:
            val = g[1] if val < g[1] else val
        V[1] = val

        for j in range(1, n_int):
            val = (b_tilde[j] - a_L * V[j]) / d_tilde[j]
            if is_american:
                val = g[j + 1] if val < g[j + 1] else val
            V[j + 1] = val
    else:
        # Call: exercise region on the right -> eliminate forward, solve backward
        d_tilde[0] = a_C
        b_tilde[0] = rhs[0]
        for j in range(1, n_int):
            lam = a_L / d_tilde[j - 1]
            d_tilde[j] = a_C - lam * a_U
            b_tilde[j] = rhs[j] - lam * b_tilde[j - 1]

        val = b_tilde[n_int - 1] / d_tilde[n_int - 1]
        if is_american:
            val = g[n_int] if val < g[n_int] else val
        V[n_int] = val

        for j in range(n_int - 2, -1, -1):
            val = (b_tilde[j] - a_U * V[j + 2]) / d_tilde[j]
            if is_american:
                val = g[j + 1] if val < g[j + 1] else val
            V[j + 1] = val

    # Update boundary nodes for the next timestep's explicit RHS
    V[0] = v_lo
    V[nx] = v_hi


cdef double _pde_cn_bs_single_nogil(
    int callput,
    double S0,
    double K,
    double r,
    double q,
    double sigma,
    double T,
    Py_ssize_t nx,
    Py_ssize_t m_steps,
    int is_american,
    int* status_out,
) noexcept nogil:
    """Solve 1 contract with Quadratic-Graded Rannacher CN + Brennan-Schwartz PDE."""
    cdef double L = _pde_domain_half_width(S0, K, r, q, sigma, T)
    if L > 600.0:
        status_out[0] = 2  # domain overflow
        return 0.0

    cdef Py_ssize_t n_nodes = nx + 1
    cdef Py_ssize_t n_int = nx - 1
    cdef double* buf = <double*>malloc((2 * n_nodes + 3 * n_int) * sizeof(double))
    if buf == NULL:
        status_out[0] = 1  # alloc failed
        return 0.0

    cdef double* V = buf
    cdef double* g = buf + n_nodes
    cdef double* rhs = buf + 2 * n_nodes
    cdef double* d_tilde = rhs + n_int
    cdef double* b_tilde = d_tilde + n_int

    cdef double dx = (2.0 * L) / <double>nx
    cdef double sig2 = sigma * sigma
    cdef double mu = r - q - 0.5 * sig2
    cdef double inv_dx = 1.0 / dx
    cdef double inv_dx2 = inv_dx * inv_dx
    cdef double c_L, c_C, c_U

    # Spatial stencil with M-matrix Peclet guard
    if fabs(mu) * dx < sig2:
        c_L = 0.5 * sig2 * inv_dx2 - 0.5 * mu * inv_dx
        c_C = -sig2 * inv_dx2 - r
        c_U = 0.5 * sig2 * inv_dx2 + 0.5 * mu * inv_dx
    elif mu >= 0.0:
        c_L = 0.5 * sig2 * inv_dx2
        c_C = -sig2 * inv_dx2 - mu * inv_dx - r
        c_U = 0.5 * sig2 * inv_dx2 + mu * inv_dx
    else:
        c_L = 0.5 * sig2 * inv_dx2 - mu * inv_dx
        c_C = -sig2 * inv_dx2 + mu * inv_dx - r
        c_U = 0.5 * sig2 * inv_dx2

    # Terminal payoff g(x_i) on symmetric grid [-L, +L]
    cdef Py_ssize_t i, m
    cdef double xi_sign = 1.0 if callput >= 0 else -1.0
    cdef double x_i, payoff
    for i in range(n_nodes):
        x_i = -L + (<double>i) * dx
        payoff = xi_sign * K * expm1(x_i)
        if payoff < 0.0:
            payoff = 0.0
        g[i] = payoff
        V[i] = payoff

    # Quadratic-graded time grid: tau_m = T * (m / M)^2
    cdef double inv_M = 1.0 / <double>m_steps
    cdef double tau_prev = 0.0
    cdef double tau_curr, dtau, half_dtau, frac

    # Rannacher startup: 4 fully implicit half-steps covering intervals m=0 and m=1
    for m in range(2):
        frac = (<double>(m + 1)) * inv_M
        tau_curr = T * frac * frac
        dtau = tau_curr - tau_prev
        half_dtau = 0.5 * dtau
        _pde_substep_nogil(
            callput, is_american, K, r, q, L, c_L, c_C, c_U,
            half_dtau, 1.0, tau_prev + half_dtau,
            nx, V, g, rhs, d_tilde, b_tilde,
        )
        _pde_substep_nogil(
            callput, is_american, K, r, q, L, c_L, c_C, c_U,
            half_dtau, 1.0, tau_curr,
            nx, V, g, rhs, d_tilde, b_tilde,
        )
        tau_prev = tau_curr

    # Crank-Nicolson body: intervals m = 2 .. M - 1 landing on exact tau_M = T
    for m in range(2, m_steps):
        if m == m_steps - 1:
            tau_curr = T
        else:
            frac = (<double>(m + 1)) * inv_M
            tau_curr = T * frac * frac
        dtau = tau_curr - tau_prev
        _pde_substep_nogil(
            callput, is_american, K, r, q, L, c_L, c_C, c_U,
            dtau, 0.5, tau_curr,
            nx, V, g, rhs, d_tilde, b_tilde,
        )
        tau_prev = tau_curr

    # 4-point Lagrange cubic interpolation at x0 = log(S0 / K)
    cdef double x0 = log(S0 / K)
    cdef double pos = (x0 + L) * inv_dx
    cdef Py_ssize_t i_lo = <Py_ssize_t>floor(pos)
    if i_lo < 1:
        i_lo = 1
    elif i_lo > nx - 2:
        i_lo = nx - 2

    cdef double t = pos - <double>i_lo
    cdef double tm1 = t - 1.0
    cdef double tm2 = t - 2.0
    cdef double tp1 = t + 1.0
    cdef double w_m1 = (t * tm1 * tm2) / (-6.0)
    cdef double w_0 = (tp1 * tm1 * tm2) * 0.5
    cdef double w_p1 = (tp1 * t * tm2) * (-0.5)
    cdef double w_p2 = (tp1 * t * tm1) / 6.0

    cdef double price = (
        w_m1 * V[i_lo - 1]
        + w_0 * V[i_lo]
        + w_p1 * V[i_lo + 1]
        + w_p2 * V[i_lo + 2]
    )
    if is_american:
        payoff = xi_sign * (S0 - K)
        if payoff > 0.0 and price < payoff:
            price = payoff

    free(buf)
    status_out[0] = 0
    return price


cdef inline double _clamp_american_arb(
    int callput,
    double S0,
    double K,
    double r,
    double q,
    double sigma,
    double T,
    double val,
    int* clamped_flag,
) noexcept nogil:
    cdef double xi = 1.0 if callput >= 0 else -1.0
    cdef double intr = xi * (S0 - K)
    intr = 0.0 if intr < 0.0 else intr
    cdef double bsm_eu = _bsm_price_c(callput, S0, K, r, q, sigma, T)
    cdef double lb = intr if bsm_eu < intr else bsm_eu
    cdef double ub = S0 if callput >= 0 else K
    cdef double out = val
    if out < lb:
        out = lb
        clamped_flag[0] = 1
    elif out > ub:
        out = ub
        clamped_flag[0] = 1
    else:
        clamped_flag[0] = 0
    return out


cdef inline void _pp2_pair_nogil(
    double z,
    Py_ssize_t nsteps,
    double* h_out,
    double* hbar_out,
) noexcept nogil:
    """Stabilized Peizer-Pratt Method 2 inversion returning (h, 1 - h)."""
    cdef double nf = <double>nsteps
    cdef double denom = nf + (1.0 / 3.0) + 0.1 / (nf + 1.0)
    cdef double c = z / denom
    cdef double x = c * c * (nf + (1.0 / 6.0))
    cdef double E = exp(-x)
    cdef double neg_em1 = -expm1(-x)
    neg_em1 = 0.0 if neg_em1 < 0.0 else neg_em1
    cdef double s = sqrt(neg_em1)
    cdef double t_large = 0.5 * (1.0 + s)
    cdef double t_small = (0.5 * E) / (1.0 + s)
    if z >= 0.0:
        h_out[0] = t_large
        hbar_out[0] = t_small
    else:
        h_out[0] = t_small
        hbar_out[0] = t_large


cdef double _tian_bbs_single_nogil(
    int callput,
    double S0,
    double K,
    double r,
    double q,
    double sigma,
    double T,
    Py_ssize_t nsteps,
    int is_american,
    int* status_out,
) noexcept nogil:
    """Cancellation-free Tian (1993) tree with Terminal Black-Scholes at layer N - 1."""
    cdef double dt = T / <double>nsteps
    cdef double eps = expm1(sigma * sigma * dt)
    cdef double V_fac = 1.0 + eps
    cdef double w = sqrt(eps * (eps + 4.0))
    cdef double M_drift = exp((r - q) * dt)
    cdef double u = 0.5 * M_drift * V_fac * (V_fac + 1.0 + w)
    # Zero-cancellation exact Tian d and p (Audit Fix A.2)
    cdef double d = (2.0 * M_drift * V_fac) / (V_fac + 1.0 + w)
    cdef double p = 0.5 - (eps * (eps + 3.0)) / (2.0 * V_fac * w)
    cdef double q_p = 1.0 - p
    cdef double disc = exp(-r * dt)
    cdef double w_u = disc * p
    cdef double w_d = disc * q_p
    cdef double log_u = log(u)
    cdef double log_d = log(d)
    cdef double log_S0 = log(S0)
    cdef Py_ssize_t nm1 = nsteps - 1
    cdef double nm1_f = <double>nm1
    cdef int use_fast = (
        fabs(nm1_f * log_d) < 600.0
        and fabs(log_S0 + nm1_f * log_d) < 600.0
        and fabs(nm1_f * (log_u - log_d)) < 600.0
    )

    cdef Py_ssize_t alloc_len = (nsteps + (2 * nsteps if use_fast else 0))
    cdef double* buf = <double*>malloc(alloc_len * sizeof(double))
    if buf == NULL:
        status_out[0] = 1
        return 0.0

    cdef double* V = buf
    cdef double* base_d = NULL
    cdef double* pow_ratio = NULL
    cdef double log_ratio = log_u - log_d
    cdef Py_ssize_t k, step
    if use_fast:
        base_d = buf + nsteps
        pow_ratio = base_d + nsteps
        for k in range(nsteps):
            base_d[k] = S0 * exp((<double>k) * log_d)
            pow_ratio[k] = exp((<double>k) * log_ratio)

    cdef double xi = 1.0 if callput >= 0 else -1.0
    cdef double s_node, v_bs, intr, cont, b_n

    # Initialize layer N - 1 with exact one-step BSM (+ early exercise if American)
    if use_fast:
        b_n = base_d[nm1]
        for k in range(nsteps):
            s_node = b_n * pow_ratio[k]
            v_bs = _bsm_price_c(callput, s_node, K, r, q, sigma, dt)
            if is_american:
                intr = xi * (s_node - K)
                V[k] = intr if v_bs < intr else v_bs
            else:
                V[k] = v_bs
    else:
        for k in range(nsteps):
            s_node = exp(log_S0 + (<double>k) * log_u + (<double>(nm1 - k)) * log_d)
            v_bs = _bsm_price_c(callput, s_node, K, r, q, sigma, dt)
            if is_american:
                intr = xi * (s_node - K)
                V[k] = intr if v_bs < intr else v_bs
            else:
                V[k] = v_bs

    # Backward induction from step N - 2 down to 0
    for step in range(nsteps - 2, -1, -1):
        if is_american:
            if use_fast:
                b_n = base_d[step]
                for k in range(step + 1):
                    cont = w_u * V[k + 1] + w_d * V[k]
                    intr = xi * (b_n * pow_ratio[k] - K)
                    V[k] = intr if cont < intr else cont
            else:
                for k in range(step + 1):
                    cont = w_u * V[k + 1] + w_d * V[k]
                    s_node = exp(log_S0 + (<double>k) * log_u + (<double>(step - k)) * log_d)
                    intr = xi * (s_node - K)
                    V[k] = intr if cont < intr else cont
        else:
            for k in range(step + 1):
                V[k] = w_u * V[k + 1] + w_d * V[k]

    cdef double result = V[0]
    free(buf)
    status_out[0] = 0
    return result


cdef double _lr_plain_single_nogil(
    int callput,
    double S0,
    double K,
    double r,
    double q,
    double sigma,
    double T,
    Py_ssize_t nsteps,
    int is_american,
    int* fallback_flag,
    int* status_out,
) noexcept nogil:
    """Plain stabilized Leisen-Reimer (NO BBS) with Tian+BBS fallback if degenerate."""
    cdef double v_tot = sigma * sqrt(T)
    cdef double log_S0 = log(S0)
    cdef double log_K = log(K)
    cdef double log_ratio_sk = log_S0 - log_K
    cdef double drift_T = (r - q) * T
    cdef double half_var_T = 0.5 * sigma * sigma * T
    cdef double d1 = ((log_ratio_sk + drift_T) + half_var_T) / v_tot
    cdef double d2 = ((log_ratio_sk + drift_T) - half_var_T) / v_tot
    cdef double p, pbar, pp, ppbar
    _pp2_pair_nogil(d2, nsteps, &p, &pbar)
    _pp2_pair_nogil(d1, nsteps, &pp, &ppbar)

    cdef double dt = T / <double>nsteps
    cdef double R = exp((r - q) * dt)
    cdef double u = 0.0
    cdef double d = 0.0
    cdef int degenerate = (
        p < 1e-12 or pbar < 1e-12 or pp < 1e-12 or ppbar < 1e-12
    )
    if not degenerate:
        u = R * (pp / p)
        d = R * (ppbar / pbar)
        if (not isfinite(u)) or (not isfinite(d)) or d <= 0.0 or u <= d:
            degenerate = 1

    if degenerate:
        fallback_flag[0] = 1
        return _tian_bbs_single_nogil(
            callput, S0, K, r, q, sigma, T, nsteps, is_american, status_out
        )

    fallback_flag[0] = 0
    cdef double disc = exp(-r * dt)
    cdef double w_u = disc * p
    cdef double w_d = disc * pbar
    cdef double log_u = (r - q) * dt + (log(pp) - log(p))
    cdef double log_d = (r - q) * dt + (log(ppbar) - log(pbar))
    cdef double nf = <double>nsteps
    cdef int use_fast = (
        fabs(nf * log_d) < 600.0
        and fabs(log_S0 + nf * log_d) < 600.0
        and fabs(nf * (log_u - log_d)) < 600.0
    )

    cdef Py_ssize_t np1 = nsteps + 1
    cdef Py_ssize_t alloc_len = np1 + (2 * np1 if use_fast else 0)
    cdef double* buf = <double*>malloc(alloc_len * sizeof(double))
    if buf == NULL:
        status_out[0] = 1
        return 0.0

    cdef double* V = buf
    cdef double* base_d = NULL
    cdef double* pow_ratio = NULL
    cdef double log_ratio = log_u - log_d
    cdef Py_ssize_t k, step
    if use_fast:
        base_d = buf + np1
        pow_ratio = base_d + np1
        for k in range(np1):
            base_d[k] = S0 * exp((<double>k) * log_d)
            pow_ratio[k] = exp((<double>k) * log_ratio)

    cdef double xi = 1.0 if callput >= 0 else -1.0
    cdef double s_node, intr, cont, b_n

    # Terminal payoff at step N (plain LR: NO BBS at N - 1)
    if use_fast:
        b_n = base_d[nsteps]
        for k in range(np1):
            intr = xi * (b_n * pow_ratio[k] - K)
            V[k] = 0.0 if intr < 0.0 else intr
    else:
        for k in range(np1):
            s_node = exp(log_S0 + (<double>k) * log_u + (<double>(nsteps - k)) * log_d)
            intr = xi * (s_node - K)
            V[k] = 0.0 if intr < 0.0 else intr

    # Backward induction from step N - 1 down to 0
    for step in range(nsteps - 1, -1, -1):
        if is_american:
            if use_fast:
                b_n = base_d[step]
                for k in range(step + 1):
                    cont = w_u * V[k + 1] + w_d * V[k]
                    intr = xi * (b_n * pow_ratio[k] - K)
                    V[k] = intr if cont < intr else cont
            else:
                for k in range(step + 1):
                    cont = w_u * V[k + 1] + w_d * V[k]
                    s_node = exp(log_S0 + (<double>k) * log_u + (<double>(step - k)) * log_d)
                    intr = xi * (s_node - K)
                    V[k] = intr if cont < intr else cont
        else:
            for k in range(step + 1):
                V[k] = w_u * V[k + 1] + w_d * V[k]

    cdef double result = V[0]
    free(buf)
    status_out[0] = 0
    return result


# ---------------------------------------------------------------------------
# Python input normalization and validation helpers
# ---------------------------------------------------------------------------

def _validate_batch_inputs(callput, S, K, r, T, sigma, q):
    cp_arr = np.ascontiguousarray(callput, dtype=np.int8)
    S_arr = np.ascontiguousarray(S, dtype=np.float64)
    K_arr = np.ascontiguousarray(K, dtype=np.float64)
    r_arr = np.ascontiguousarray(r, dtype=np.float64)
    T_arr = np.ascontiguousarray(T, dtype=np.float64)
    sig_arr = np.ascontiguousarray(sigma, dtype=np.float64)
    q_arr = np.ascontiguousarray(q, dtype=np.float64)

    for name, arr in (
        ("callput", cp_arr),
        ("S", S_arr),
        ("K", K_arr),
        ("r", r_arr),
        ("T", T_arr),
        ("sigma", sig_arr),
        ("q", q_arr),
    ):
        if arr.ndim != 1:
            raise ValueError(f"{name} must be 1D, got shape {arr.shape}")

    n = len(S_arr)
    if not (
        len(cp_arr) == n
        and len(K_arr) == n
        and len(r_arr) == n
        and len(T_arr) == n
        and len(sig_arr) == n
        and len(q_arr) == n
    ):
        raise ValueError("All input arrays must have the same length")

    if n > 0:
        if not np.all((cp_arr == 1) | (cp_arr == -1)):
            raise ValueError("callput must contain only +1 or -1")
        for name, arr in (
            ("S", S_arr),
            ("K", K_arr),
            ("r", r_arr),
            ("T", T_arr),
            ("sigma", sig_arr),
            ("q", q_arr),
        ):
            if not np.all(np.isfinite(arr)):
                raise ValueError(f"{name} contains non-finite values")
        for name, arr in (("S", S_arr), ("K", K_arr), ("T", T_arr), ("sigma", sig_arr)):
            if not np.all(arr > 0.0):
                raise ValueError(f"{name} must be strictly positive")

    return cp_arr, S_arr, K_arr, r_arr, T_arr, sig_arr, q_arr


def _validate_exercise(exercise: str) -> int:
    if exercise == "american":
        return 1
    if exercise == "european":
        return 0
    raise ValueError(f"exercise must be 'american' or 'european', got {exercise!r}")


def _resolve_threads(int n_threads) -> int:
    if n_threads < 0:
        raise ValueError(f"n_threads must be >= 0, got {n_threads}")
    cdef int t = n_threads if n_threads > 0 else omp_get_max_threads()
    if t < 1:
        t = 1
    return t


# ---------------------------------------------------------------------------
# Public Python API
# ---------------------------------------------------------------------------

def bsm_european_batch(callput, S, K, r, T, sigma, q):
    """Exact analytical European BSM prices using libc.math.erfc."""
    cp_arr, S_arr, K_arr, r_arr, T_arr, sig_arr, q_arr = _validate_batch_inputs(
        callput, S, K, r, T, sigma, q
    )
    cdef Py_ssize_t n = len(S_arr)
    out = np.empty(n, dtype=np.float64)
    if n == 0:
        return out

    cdef const cnp.int8_t[::1] cp_v = cp_arr
    cdef const double[::1] S_v = S_arr
    cdef const double[::1] K_v = K_arr
    cdef const double[::1] r_v = r_arr
    cdef const double[::1] T_v = T_arr
    cdef const double[::1] sig_v = sig_arr
    cdef const double[::1] q_v = q_arr
    cdef double[::1] out_v = out
    cdef Py_ssize_t i

    with nogil:
        for i in range(n):
            out_v[i] = _bsm_price_c(
                cp_v[i], S_v[i], K_v[i], r_v[i], q_v[i], sig_v[i], T_v[i]
            )
    return out


def pde_peclet_stats(S, K, r, T, sigma, q, int nx=2000):
    """Compute max cell Peclet number and M-matrix violation count across a batch."""
    if nx < 20 or (nx % 2) != 0:
        raise ValueError(f"nx must be an even integer >= 20, got {nx}")
    S_arr = np.ascontiguousarray(S, dtype=np.float64)
    K_arr = np.ascontiguousarray(K, dtype=np.float64)
    r_arr = np.ascontiguousarray(r, dtype=np.float64)
    T_arr = np.ascontiguousarray(T, dtype=np.float64)
    sig_arr = np.ascontiguousarray(sigma, dtype=np.float64)
    q_arr = np.ascontiguousarray(q, dtype=np.float64)
    cdef Py_ssize_t n = len(S_arr)
    cdef const double[::1] S_v = S_arr
    cdef const double[::1] K_v = K_arr
    cdef const double[::1] r_v = r_arr
    cdef const double[::1] T_v = T_arr
    cdef const double[::1] sig_v = sig_arr
    cdef const double[::1] q_v = q_arr
    cdef double max_pe = 0.0
    cdef double max_L = 0.0
    cdef Py_ssize_t violations = 0
    cdef Py_ssize_t i
    cdef double L, dx, sig2, mu, pe

    with nogil:
        for i in range(n):
            L = _pde_domain_half_width(S_v[i], K_v[i], r_v[i], q_v[i], sig_v[i], T_v[i])
            dx = (2.0 * L) / <double>nx
            sig2 = sig_v[i] * sig_v[i]
            mu = r_v[i] - q_v[i] - 0.5 * sig2
            pe = fabs(mu) * dx / sig2
            if pe > max_pe:
                max_pe = pe
            if L > max_L:
                max_L = L
            if pe >= 1.0:
                violations += 1
    return {"max_peclet": max_pe, "peclet_violations": int(violations), "max_L": max_L}


def pde_cn_bs_batch(
    callput,
    S,
    K,
    r,
    T,
    sigma,
    q,
    int nx=4000,
    int m_steps=800,
    str exercise="american",
    int n_threads=0,
):
    """Single-grid Quadratic-Graded Rannacher CN + Brennan-Schwartz PDE batch."""
    if nx < 20 or (nx % 2) != 0:
        raise ValueError(f"nx must be an even integer >= 20, got {nx}")
    if m_steps < 4:
        raise ValueError(f"m_steps must be >= 4, got {m_steps}")
    cdef int is_american = _validate_exercise(exercise)
    cdef int resolved_threads = _resolve_threads(n_threads)
    cp_arr, S_arr, K_arr, r_arr, T_arr, sig_arr, q_arr = _validate_batch_inputs(
        callput, S, K, r, T, sigma, q
    )
    cdef Py_ssize_t n = len(S_arr)
    out = np.empty(n, dtype=np.float64)
    if n == 0:
        return out

    status_arr = np.zeros(n, dtype=np.int8)
    cdef const cnp.int8_t[::1] cp_v = cp_arr
    cdef const double[::1] S_v = S_arr
    cdef const double[::1] K_v = K_arr
    cdef const double[::1] r_v = r_arr
    cdef const double[::1] T_v = T_arr
    cdef const double[::1] sig_v = sig_arr
    cdef const double[::1] q_v = q_arr
    cdef double[::1] out_v = out
    cdef cnp.int8_t[::1] st_v = status_arr
    cdef Py_ssize_t i
    cdef int st = 0

    with nogil:
        for i in prange(n, schedule="dynamic", num_threads=resolved_threads):
            st = 0
            out_v[i] = _pde_cn_bs_single_nogil(
                cp_v[i], S_v[i], K_v[i], r_v[i], q_v[i], sig_v[i], T_v[i],
                nx, m_steps, is_american, &st,
            )
            st_v[i] = <cnp.int8_t>st

    if np.any(status_arr == 1):
        raise MemoryError("Scratch buffer allocation failed inside _reference_oracle")
    if np.any(status_arr == 2):
        raise ValueError("PDE spatial domain half-width L exceeded 600.0")
    return out


def pde_cn_bs_richardson_batch(
    callput,
    S,
    K,
    r,
    T,
    sigma,
    q,
    int nx_coarse=2000,
    int m_coarse=400,
    str exercise="american",
    int n_threads=0,
):
    """Primary oracle: (4*V(2*nx, 2*m) - V(nx, m))/3 with American arbitrage clamp.

    Returns (prices_float64, clamp_count).
    """
    if nx_coarse < 20 or (nx_coarse % 2) != 0:
        raise ValueError(f"nx_coarse must be an even integer >= 20, got {nx_coarse}")
    if m_coarse < 4:
        raise ValueError(f"m_coarse must be >= 4, got {m_coarse}")
    cdef int is_american = _validate_exercise(exercise)
    cdef int resolved_threads = _resolve_threads(n_threads)
    cp_arr, S_arr, K_arr, r_arr, T_arr, sig_arr, q_arr = _validate_batch_inputs(
        callput, S, K, r, T, sigma, q
    )
    cdef Py_ssize_t n = len(S_arr)
    out = np.empty(n, dtype=np.float64)
    if n == 0:
        return out, 0

    status_arr = np.zeros(n, dtype=np.int8)
    clamp_arr = np.zeros(n, dtype=np.int8)
    cdef const cnp.int8_t[::1] cp_v = cp_arr
    cdef const double[::1] S_v = S_arr
    cdef const double[::1] K_v = K_arr
    cdef const double[::1] r_v = r_arr
    cdef const double[::1] T_v = T_arr
    cdef const double[::1] sig_v = sig_arr
    cdef const double[::1] q_v = q_arr
    cdef double[::1] out_v = out
    cdef cnp.int8_t[::1] st_v = status_arr
    cdef cnp.int8_t[::1] cl_v = clamp_arr
    cdef Py_ssize_t i
    cdef Py_ssize_t nx_fine = 2 * nx_coarse
    cdef Py_ssize_t m_fine = 2 * m_coarse
    cdef double v_coarse, v_fine, v_rich
    cdef int st1 = 0, st2 = 0, cl = 0

    with nogil:
        for i in prange(n, schedule="dynamic", num_threads=resolved_threads):
            st1 = 0
            st2 = 0
            cl = 0
            v_coarse = _pde_cn_bs_single_nogil(
                cp_v[i], S_v[i], K_v[i], r_v[i], q_v[i], sig_v[i], T_v[i],
                nx_coarse, m_coarse, is_american, &st1,
            )
            if st1 == 0:
                v_fine = _pde_cn_bs_single_nogil(
                    cp_v[i], S_v[i], K_v[i], r_v[i], q_v[i], sig_v[i], T_v[i],
                    nx_fine, m_fine, is_american, &st2,
                )
            else:
                v_fine = 0.0
            st_v[i] = <cnp.int8_t>(st1 if st1 != 0 else st2)
            if st_v[i] == 0:
                v_rich = (4.0 * v_fine - v_coarse) / 3.0
                if is_american:
                    v_rich = _clamp_american_arb(
                        cp_v[i], S_v[i], K_v[i], r_v[i], q_v[i], sig_v[i], T_v[i],
                        v_rich, &cl,
                    )
                out_v[i] = v_rich
                cl_v[i] = <cnp.int8_t>cl

    if np.any(status_arr == 1):
        raise MemoryError("Scratch buffer allocation failed inside _reference_oracle")
    if np.any(status_arr == 2):
        raise ValueError("PDE spatial domain half-width L exceeded 600.0")
    return out, int(np.sum(clamp_arr))


def pde_cn_bs_richardson_scalar(
    int callput,
    double S,
    double K,
    double r,
    double T,
    double sigma,
    double q,
    int nx_coarse=2000,
    int m_coarse=400,
    str exercise="american",
):
    """Scalar wrapper for unit tests and single-contract diagnostics."""
    prices, _ = pde_cn_bs_richardson_batch(
        np.array([callput], dtype=np.int8),
        np.array([S], dtype=np.float64),
        np.array([K], dtype=np.float64),
        np.array([r], dtype=np.float64),
        np.array([T], dtype=np.float64),
        np.array([sigma], dtype=np.float64),
        np.array([q], dtype=np.float64),
        nx_coarse=nx_coarse,
        m_coarse=m_coarse,
        exercise=exercise,
        n_threads=1,
    )
    return float(prices[0])


def lr_plain_batch(
    callput,
    S,
    K,
    r,
    T,
    sigma,
    q,
    int nsteps=5001,
    str exercise="american",
    int n_threads=0,
):
    """Plain stabilized Leisen-Reimer (NO BBS). Returns (prices_float64, fallback_count)."""
    if nsteps < 3 or (nsteps % 2) == 0:
        raise ValueError(f"nsteps must be an odd integer >= 3, got {nsteps}")
    cdef int is_american = _validate_exercise(exercise)
    cdef int resolved_threads = _resolve_threads(n_threads)
    cp_arr, S_arr, K_arr, r_arr, T_arr, sig_arr, q_arr = _validate_batch_inputs(
        callput, S, K, r, T, sigma, q
    )
    cdef Py_ssize_t n = len(S_arr)
    out = np.empty(n, dtype=np.float64)
    if n == 0:
        return out, 0

    status_arr = np.zeros(n, dtype=np.int8)
    fb_arr = np.zeros(n, dtype=np.int8)
    cdef const cnp.int8_t[::1] cp_v = cp_arr
    cdef const double[::1] S_v = S_arr
    cdef const double[::1] K_v = K_arr
    cdef const double[::1] r_v = r_arr
    cdef const double[::1] T_v = T_arr
    cdef const double[::1] sig_v = sig_arr
    cdef const double[::1] q_v = q_arr
    cdef double[::1] out_v = out
    cdef cnp.int8_t[::1] st_v = status_arr
    cdef cnp.int8_t[::1] fb_v = fb_arr
    cdef Py_ssize_t i
    cdef int st = 0, fb = 0

    with nogil:
        for i in prange(n, schedule="dynamic", num_threads=resolved_threads):
            st = 0
            fb = 0
            out_v[i] = _lr_plain_single_nogil(
                cp_v[i], S_v[i], K_v[i], r_v[i], q_v[i], sig_v[i], T_v[i],
                nsteps, is_american, &fb, &st,
            )
            st_v[i] = <cnp.int8_t>st
            fb_v[i] = <cnp.int8_t>fb

    if np.any(status_arr != 0):
        raise MemoryError("Scratch buffer allocation failed inside _reference_oracle")
    return out, int(np.sum(fb_arr))


def lr_plain_richardson_batch(
    callput,
    S,
    K,
    r,
    T,
    sigma,
    q,
    n_coarse=None,
    n_fine=None,
    str exercise="american",
    int n_threads=0,
):
    """Generalized Richardson on plain LR with canonical N_half = ((N - 2) // 2) | 1.

    Uses exact generalized weights:
      - American: (n_fine * V_fine - n_coarse * V_coarse) / (n_fine - n_coarse)
      - European: (n_fine^2 * V_fine - n_coarse^2 * V_coarse) / (n_fine^2 - n_coarse^2)

    Returns (prices_float64, total_fallback_count).
    """
    cdef int nc_val
    cdef int nf_val
    if n_fine is None and n_coarse is None:
        nf_val = 5001
        nc_val = ((nf_val - 2) // 2) | 1
    elif n_fine is not None and n_coarse is None:
        nf_val = int(n_fine)
        if nf_val < 7 or (nf_val % 2) == 0:
            raise ValueError(f"n_fine must be an odd integer >= 7, got {nf_val}")
        nc_val = ((nf_val - 2) // 2) | 1
    elif n_coarse is not None and n_fine is None:
        nc_val = int(n_coarse)
        if nc_val < 3 or (nc_val % 2) == 0:
            raise ValueError(f"n_coarse must be an odd integer >= 3, got {nc_val}")
        nf_val = 2 * nc_val + 1
    else:
        nc_val = int(n_coarse)
        nf_val = int(n_fine)
        if nc_val < 3 or (nc_val % 2) == 0:
            raise ValueError(f"n_coarse must be an odd integer >= 3, got {nc_val}")
        if nf_val < 5 or (nf_val % 2) == 0:
            raise ValueError(f"n_fine must be an odd integer >= 5, got {nf_val}")
        if nf_val <= nc_val:
            raise ValueError(f"n_fine ({nf_val}) must be greater than n_coarse ({nc_val})")

    cdef int is_american = _validate_exercise(exercise)
    cdef int resolved_threads = _resolve_threads(n_threads)
    cp_arr, S_arr, K_arr, r_arr, T_arr, sig_arr, q_arr = _validate_batch_inputs(
        callput, S, K, r, T, sigma, q
    )
    cdef Py_ssize_t n = len(S_arr)
    out = np.empty(n, dtype=np.float64)
    if n == 0:
        return out, 0

    status_arr = np.zeros(n, dtype=np.int8)
    fb_arr = np.zeros(n, dtype=np.int8)
    cdef const cnp.int8_t[::1] cp_v = cp_arr
    cdef const double[::1] S_v = S_arr
    cdef const double[::1] K_v = K_arr
    cdef const double[::1] r_v = r_arr
    cdef const double[::1] T_v = T_arr
    cdef const double[::1] sig_v = sig_arr
    cdef const double[::1] q_v = q_arr
    cdef double[::1] out_v = out
    cdef cnp.int8_t[::1] st_v = status_arr
    cdef cnp.int8_t[::1] fb_v = fb_arr
    cdef Py_ssize_t i
    cdef double nf_d = <double>nf_val
    cdef double nc_d = <double>nc_val
    cdef double denom_am = nf_d - nc_d
    cdef double nf2 = nf_d * nf_d
    cdef double nc2 = nc_d * nc_d
    cdef double denom_eu = nf2 - nc2
    cdef double vc, vf, vr
    cdef int st1 = 0, st2 = 0, fb1 = 0, fb2 = 0, cl = 0

    with nogil:
        for i in prange(n, schedule="dynamic", num_threads=resolved_threads):
            st1 = 0
            st2 = 0
            fb1 = 0
            fb2 = 0
            cl = 0
            vc = _lr_plain_single_nogil(
                cp_v[i], S_v[i], K_v[i], r_v[i], q_v[i], sig_v[i], T_v[i],
                nc_val, is_american, &fb1, &st1,
            )
            if st1 == 0:
                vf = _lr_plain_single_nogil(
                    cp_v[i], S_v[i], K_v[i], r_v[i], q_v[i], sig_v[i], T_v[i],
                    nf_val, is_american, &fb2, &st2,
                )
            else:
                vf = 0.0
            st_v[i] = <cnp.int8_t>(st1 if st1 != 0 else st2)
            fb_v[i] = <cnp.int8_t>(fb1 + fb2)
            if st_v[i] == 0:
                if is_american:
                    vr = (nf_d * vf - nc_d * vc) / denom_am
                    vr = _clamp_american_arb(
                        cp_v[i], S_v[i], K_v[i], r_v[i], q_v[i], sig_v[i], T_v[i],
                        vr, &cl,
                    )
                else:
                    vr = (nf2 * vf - nc2 * vc) / denom_eu
                out_v[i] = vr

    if np.any(status_arr != 0):
        raise MemoryError("Scratch buffer allocation failed inside _reference_oracle")
    return out, int(np.sum(fb_arr))


def tian_bbsr_batch(
    callput,
    S,
    K,
    r,
    T,
    sigma,
    q,
    int n_coarse=2500,
    str exercise="american",
    int n_threads=0,
):
    """Cancellation-free Tian (1993) BBSR: 2*Tian_BBS(2*n_coarse) - Tian_BBS(n_coarse)."""
    if n_coarse < 2:
        raise ValueError(f"n_coarse must be >= 2, got {n_coarse}")
    cdef int n_fine = 2 * n_coarse
    cdef int is_american = _validate_exercise(exercise)
    cdef int resolved_threads = _resolve_threads(n_threads)
    cp_arr, S_arr, K_arr, r_arr, T_arr, sig_arr, q_arr = _validate_batch_inputs(
        callput, S, K, r, T, sigma, q
    )
    cdef Py_ssize_t n = len(S_arr)
    out = np.empty(n, dtype=np.float64)
    if n == 0:
        return out

    status_arr = np.zeros(n, dtype=np.int8)
    cdef const cnp.int8_t[::1] cp_v = cp_arr
    cdef const double[::1] S_v = S_arr
    cdef const double[::1] K_v = K_arr
    cdef const double[::1] r_v = r_arr
    cdef const double[::1] T_v = T_arr
    cdef const double[::1] sig_v = sig_arr
    cdef const double[::1] q_v = q_arr
    cdef double[::1] out_v = out
    cdef cnp.int8_t[::1] st_v = status_arr
    cdef Py_ssize_t i
    cdef double vc, vf, vr
    cdef int st1 = 0, st2 = 0, cl = 0

    with nogil:
        for i in prange(n, schedule="dynamic", num_threads=resolved_threads):
            st1 = 0
            st2 = 0
            cl = 0
            vc = _tian_bbs_single_nogil(
                cp_v[i], S_v[i], K_v[i], r_v[i], q_v[i], sig_v[i], T_v[i],
                n_coarse, is_american, &st1,
            )
            if st1 == 0:
                vf = _tian_bbs_single_nogil(
                    cp_v[i], S_v[i], K_v[i], r_v[i], q_v[i], sig_v[i], T_v[i],
                    n_fine, is_american, &st2,
                )
            else:
                vf = 0.0
            st_v[i] = <cnp.int8_t>(st1 if st1 != 0 else st2)
            if st_v[i] == 0:
                vr = 2.0 * vf - vc
                if is_american:
                    vr = _clamp_american_arb(
                        cp_v[i], S_v[i], K_v[i], r_v[i], q_v[i], sig_v[i], T_v[i],
                        vr, &cl,
                    )
                out_v[i] = vr

    if np.any(status_arr != 0):
        raise MemoryError("Scratch buffer allocation failed inside _reference_oracle")
    return out


def pp2_pair_scalar(double z, int nsteps):
    """Diagnostic wrapper returning stabilized Peizer-Pratt (h, 1 - h)."""
    if nsteps < 1 or (nsteps % 2) == 0:
        raise ValueError(f"nsteps must be a positive odd integer, got {nsteps}")
    cdef double h = 0.0
    cdef double hbar = 0.0
    _pp2_pair_nogil(z, nsteps, &h, &hbar)
    return h, hbar


def tian_params_scalar(double r, double q, double sigma, double dt):
    """Diagnostic wrapper returning cancellation-free Tian (u, d, p)."""
    if dt <= 0.0 or sigma <= 0.0:
        raise ValueError("dt and sigma must be strictly positive")
    cdef double eps = expm1(sigma * sigma * dt)
    cdef double V_fac = 1.0 + eps
    cdef double w = sqrt(eps * (eps + 4.0))
    cdef double M_drift = exp((r - q) * dt)
    cdef double u = 0.5 * M_drift * V_fac * (V_fac + 1.0 + w)
    cdef double d = (2.0 * M_drift * V_fac) / (V_fac + 1.0 + w)
    cdef double p = 0.5 - (eps * (eps + 3.0)) / (2.0 * V_fac * w)
    return u, d, p
