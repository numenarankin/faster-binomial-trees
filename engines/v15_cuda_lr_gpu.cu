/*
 * Step 15 (v15): Multi-Tier CUDA FP64 Batch Pricer for Leisen-Reimer + Richardson
 *
 * Targets NVIDIA H100 SXM5 (sm_90, 1x and 8x multi-GPU on Modal) with full
 * compatibility for A100 (sm_80) and Ada/L4 (sm_89).
 *
 * Architecture:
 *   - Strict IEEE-754 FP64 throughout (no --use_fast_math; NaN-propagating clamps).
 *   - Tier 0: Coalesced SoA pre-pass for validation, degenerate handling, optional O(1)
 *     analytic short-circuits (European/Merton BS, perpetual American certificate,
 *     Kim-Jacka/Merton-sandwich bound), and homogeneous queue compaction (Calls, Puts,
 *     European, Log-space) to eliminate warp divergence.
 *   - Tier 1 (N <= 511, $0.01 & $0.001 workhorse): 1 warp (32 lanes) per option,
 *     register-tiled (VT in {2, 4, 8, 16}), 0 shared memory, 0 __syncthreads(),
 *     1-double-per-lane multiplicative spot tracking (re-anchored every 64 steps),
 *     lane-0 LR parameter broadcast, __ballot_sync Permanent Cone Exit into
 *     4-step register-fused binomial stencil, and single-launch Richardson.
 *   - Tier 2 (511 < N <= 4095, $0.0001 target): 1 cooperative multi-warp block per
 *     option (128 or 256 threads), 512 bytes double-buffered inter-warp halo,
 *     single fused __syncthreads_or per American step, and 1 barrier per 4 steps
 *     after Permanent Cone Exit.
 *   - Tier 3 (N > 4095 & extreme log-space fallback): Dynamic shared-memory block
 *     kernels leveraging H100's 228 KiB SMEM/SM.
 *   - Rung-Synchronous Adaptive-N (Step 10 + Step 15): Uniform-N GPU stream compaction
 *     over the odd-N doubling ladder reusing cached V(N_{k-1}) with zero wasted work.
 *   - Multi-GPU (up to 8x H100): Persistent per-GPU pinned staging buffers, reusable
 *     device workspaces, and std::thread asynchronous multi-GPU sharding.
 */

#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <algorithm>
#include <mutex>
#include <thread>
#include <vector>

// =============================================================================
// Constants and ABI Status Codes
// =============================================================================

static constexpr double V15_INV_SQRT2 = 0.707106781186547524400844362104849039;
static constexpr double V15_LN2 = 0.693147180559945309417232121458176568;
static constexpr double V15_LN4 = 1.386294361119890618834464242916353136;

static constexpr int32_t ABI_OK = 0;
static constexpr int32_t ABI_ERR_INVALID_CALLPUT = -1;
static constexpr int32_t ABI_ERR_INVALID_NSTEPS = -2;
static constexpr int32_t ABI_ERR_NULL_PTR = -3;
static constexpr int32_t ABI_ERR_CUDA = -4;
static constexpr int32_t ABI_ERR_NO_GPU = -5;
static constexpr int32_t ABI_ERR_INVALID_ARG = -6;

static constexpr int MAX_GPUS = 16;
static constexpr size_t MULTI_GPU_MIN_BATCH = 65536;
static constexpr int QUEUE_PUT_AMER = 0;
static constexpr int QUEUE_CALL_AMER = 1;
static constexpr int QUEUE_PUT_EURO = 2;
static constexpr int QUEUE_CALL_EURO = 3;
static constexpr int QUEUE_LOGSPACE = 4;
static constexpr int NUM_QUEUES = 5;

#define V15_CUDA_CHECK(call)                                             \
    do {                                                                 \
        cudaError_t _err = (call);                                       \
        if (_err != cudaSuccess) {                                       \
            fprintf(stderr, "v15 CUDA error at %s:%d: %s\n",             \
                    __FILE__, __LINE__, cudaGetErrorString(_err));       \
            return ABI_ERR_CUDA;                                         \
        }                                                                \
    } while (0)

// =============================================================================
// Device Math Primitives (Exact IEEE-754 FP64 Parity with v06 / v09 / v10)
// =============================================================================

__device__ __forceinline__ double max0_nan(double x) {
    return (x < 0.0) ? 0.0 : x;
}

__device__ __forceinline__ double clamp_lower_nan(double val, double lb) {
    return (val < lb) ? lb : val;
}

__device__ __forceinline__ bool is_valid_row_dev(
    double S, double K, double r, double T, double sigma, double q) {
    if (!(isfinite(S) && isfinite(K) && isfinite(r) &&
          isfinite(T) && isfinite(sigma) && isfinite(q))) {
        return false;
    }
    return (S > 0.0 && K > 0.0 && T >= 0.0 && sigma >= 0.0);
}

__device__ __forceinline__ double price_degenerate_dev(
    bool is_call, double S, double K, double r, double T, double q, bool is_american) {
    const double xi = is_call ? 1.0 : -1.0;
    if (T == 0.0) {
        return max0_nan(xi * (S - K));
    }
    const double fT = xi * (S * exp(-q * T) - K * exp(-r * T));
    if (!is_american) {
        return max0_nan(fT);
    }
    double best = max0_nan(xi * (S - K));
    if (fT > best) best = fT;

    if (r != q && q != 0.0) {
        const double ratio = (r * K) / (q * S);
        if (ratio > 0.0 && isfinite(ratio)) {
            const double t_star = log(ratio) / (r - q);
            if (t_star > 0.0 && t_star < T) {
                const double ft = xi * (S * exp(-q * t_star) - K * exp(-r * t_star));
                if (ft > best) best = ft;
            }
        }
    }
    return best;
}

__device__ __forceinline__ double bs_from_d1_d2_dev(
    double xi, double F_disc, double K_disc, double d1, double d2) {
    if (d2 > 12.0) {
        return (xi > 0.0) ? max0_nan(F_disc - K_disc) : 0.0;
    }
    if (d1 < -12.0) {
        return (xi < 0.0) ? max0_nan(K_disc - F_disc) : 0.0;
    }
    if (F_disc >= K_disc) {
        const double put_val = max0_nan(
            K_disc * 0.5 * erfc(d2 * V15_INV_SQRT2) -
            F_disc * 0.5 * erfc(d1 * V15_INV_SQRT2));
        if (xi < 0.0) return put_val;
        return max0_nan((F_disc - K_disc) + put_val);
    } else {
        const double call_val = max0_nan(
            F_disc * 0.5 * erfc(-d1 * V15_INV_SQRT2) -
            K_disc * 0.5 * erfc(-d2 * V15_INV_SQRT2));
        if (xi > 0.0) return call_val;
        return max0_nan((K_disc - F_disc) + call_val);
    }
}

__device__ __forceinline__ double bs_exact_dev(
    bool is_call, double S, double K, double r, double q, double sigma, double T) {
    const double xi = is_call ? 1.0 : -1.0;
    if (T <= 0.0) return max0_nan(xi * (S - K));
    const double disc_r = exp(-r * T);
    const double disc_q = exp(-q * T);
    const double F_disc = S * disc_q;
    const double K_disc = K * disc_r;
    const double vol_T = sigma * sqrt(T);
    if (vol_T <= 1e-12) return max0_nan(xi * (F_disc - K_disc));
    const double d1 = (log(S / K) + (r - q + 0.5 * sigma * sigma) * T) / vol_T;
    const double d2 = d1 - vol_T;
    return bs_from_d1_d2_dev(xi, F_disc, K_disc, d1, d2);
}

__device__ __forceinline__ bool is_merton_no_exercise_dev(bool is_call, double r, double q) {
    return is_call ? (q <= 0.0 && r >= 0.0) : (r <= 0.0 && q >= 0.0);
}

__device__ __forceinline__ bool can_prune_american_dev(
    bool is_call, double r, double q, double dt, double u, double d, double p, double qp) {
    if (r < 0.0 || q < 0.0) return false;
    if (!(d > 0.0 && d < 1.0 && u > 1.0)) return false;
    if (!(p > 0.0 && p < 1.0 && qp > 0.0 && qp < 1.0)) return false;
    if (is_call) {
        if (q * dt < 1e-12 || q * dt * (u - 1.0) < 1e-12) return false;
    } else {
        if (r * dt < 1e-12 || r * dt * (1.0 - 1.0 / u) < 1e-12) return false;
    }
    return true;
}

__device__ __forceinline__ void pp_method2_tail_dev(
    double z, int nsteps,
    double& h_out, double& one_minus_h_out,
    double& log_h_out, double& log_1mh_out, double& alpha_out) {
    const double n_d = static_cast<double>(nsteps);
    const double denom = n_d + (1.0 / 3.0) + 0.1 / (n_d + 1.0);
    const double c = z / denom;
    const double alpha = c * c * (n_d + (1.0 / 6.0));
    alpha_out = alpha;

    double big, small, log_big, log_small;
    if (alpha == 0.0) {
        big = 0.5;
        small = 0.5;
        log_big = -V15_LN2;
        log_small = -V15_LN2;
    } else if (alpha < 700.0) {
        const double e_alpha = exp(-alpha);
        double one_minus_e = -expm1(-alpha);
        if (one_minus_e < 0.0) one_minus_e = 0.0;
        const double s = sqrt(one_minus_e);
        const double one_plus_s = 1.0 + s;
        big = 0.5 * one_plus_s;
        small = e_alpha / (2.0 * one_plus_s);
        log_big = log(big);
        log_small = -alpha - log(2.0 * one_plus_s);
    } else {
        big = 1.0;
        small = 0.0;
        log_big = 0.0;
        log_small = -alpha - V15_LN4;
    }

    if (z >= 0.0) {
        h_out = big;
        one_minus_h_out = small;
        log_h_out = log_big;
        log_1mh_out = log_small;
    } else {
        h_out = small;
        one_minus_h_out = big;
        log_h_out = log_small;
        log_1mh_out = log_big;
    }
}

__device__ __forceinline__ bool lr_params_dev(
    double S0, double K, double r, double q, double sigma, double T, int nsteps,
    double& u_out, double& d_out, double& p_out, double& qp_out) {
    if (nsteps < 1 || (nsteps & 1) == 0) return false;
    if (!(isfinite(S0) && isfinite(K) && isfinite(r) &&
          isfinite(q) && isfinite(sigma) && isfinite(T))) {
        return false;
    }
    if (S0 <= 0.0 || K <= 0.0 || sigma <= 0.0 || T <= 0.0) return false;

    const double dt = T / static_cast<double>(nsteps);
    const double nu = sigma * sqrt(T);
    if (!isfinite(nu) || nu <= 0.0) return false;

    const double d1 = (log(S0 / K) + (r - q + 0.5 * sigma * sigma) * T) / nu;
    const double d2 = d1 - nu;
    if (!(isfinite(d1) && isfinite(d2))) return false;

    double p, qp, log_p, log_qp, alpha2;
    double p1, qp1, log_p1, log_qp1, alpha1;
    pp_method2_tail_dev(d2, nsteps, p, qp, log_p, log_qp, alpha2);
    pp_method2_tail_dev(d1, nsteps, p1, qp1, log_p1, log_qp1, alpha1);

    const double M = exp((r - q) * dt);
    if (!(isfinite(M) && M > 0.0)) return false;

    double u, d;
    if (alpha1 < 700.0 && alpha2 < 700.0 &&
        p > 0.0 && qp > 0.0 && p1 > 0.0 && qp1 > 0.0) {
        u = M * (p1 / p);
        d = M * (qp1 / qp);
    } else {
        u = M * exp(log_p1 - log_p);
        d = M * exp(log_qp1 - log_qp);
        if (qp == 0.0 && p >= qp) {
            p = 1.0;
            qp = 0.0;
        } else if (p == 0.0 && qp >= p) {
            p = 0.0;
            qp = 1.0;
        }
    }

    if (!(isfinite(u) && isfinite(d) && isfinite(p) && isfinite(qp) &&
          d > 0.0 && u > d && p >= 0.0 && p <= 1.0 && qp >= 0.0 && qp <= 1.0)) {
        return false;
    }

    u_out = u;
    d_out = d;
    p_out = p;
    qp_out = qp;
    return true;
}

__device__ __forceinline__ bool tian_params_dev(
    double r, double q, double sigma, double dt,
    double& u_out, double& d_out, double& p_out, double& qp_out) {
    if (!(isfinite(r) && isfinite(q) && isfinite(sigma) && isfinite(dt))) return false;
    if (sigma <= 0.0 || dt <= 0.0) return false;
    const double sig2_dt = sigma * sigma * dt;
    if (!isfinite(sig2_dt) || sig2_dt <= 0.0) return false;

    const double M = exp((r - q) * dt);
    const double w = expm1(sig2_dt);
    if (!(isfinite(M) && M > 0.0 && isfinite(w) && w > 0.0)) return false;

    const double r4 = sqrt(w + 4.0);
    const double sw = sqrt(w);
    const double s = sw * r4;
    const double one_plus_w = 1.0 + w;
    const double two_plus_w_plus_s = 2.0 + w + s;

    const double u = 0.5 * M * one_plus_w * two_plus_w_plus_s;
    const double d = (2.0 * M * one_plus_w) / two_plus_w_plus_s;
    const double denom_factor = one_plus_w * r4;
    const double p = 2.0 / (denom_factor * (denom_factor + sw * (3.0 + w)));
    const double qp = 1.0 - p;

    if (!(isfinite(u) && isfinite(d) && isfinite(p) && isfinite(qp) &&
          d > 0.0 && u > d && p > 0.0 && p < 1.0)) {
        return false;
    }
    u_out = u;
    d_out = d;
    p_out = p;
    qp_out = qp;
    return true;
}

struct TreeSetup {
    double w_u;
    double w_d;
    double inv_d;
    double ratio;
    double log_S0;
    double log_d;
    double log_ratio;
    double K;
    bool ok;
    bool need_logspace;
    bool allow_cone_exit;
};

__device__ __forceinline__ TreeSetup build_tree_setup_dev(
    bool is_call, double S0, double K, double r, double T, double sigma, double q,
    int nsteps, bool use_boundary, bool force_tian) {
    TreeSetup ts{};
    ts.K = K;
    ts.ok = false;
    ts.need_logspace = false;
    ts.allow_cone_exit = false;

    const double dt = T / static_cast<double>(nsteps);
    double u = 0.0, d = 0.0, p = 0.0, qp = 0.0;
    bool got = false;
    if (!force_tian) {
        got = lr_params_dev(S0, K, r, q, sigma, T, nsteps, u, d, p, qp);
    }
    if (!got) {
        got = tian_params_dev(r, q, sigma, dt, u, d, p, qp);
        if (!got) return ts;
    }

    const double disc = exp(-r * dt);
    const double w_u = disc * p;
    const double w_d = disc * qp;
    if (!(isfinite(disc) && isfinite(w_u) && isfinite(w_d))) return ts;

    const double log_S0 = log(S0);
    const double log_u = log(u);
    const double log_d = log(d);
    const double log_ratio = log_u - log_d;
    if (!(isfinite(log_S0) && isfinite(log_u) && isfinite(log_d) && isfinite(log_ratio))) {
        return ts;
    }

    const double n_f = static_cast<double>(nsteps);
    double max_log_s = log_S0 + n_f * ((log_u > 0.0) ? log_u : 0.0);
    const double cand = log_S0 + n_f * log_d;
    if (cand > max_log_s) max_log_s = cand;
    if (max_log_s > 700.0) return ts;

    const double min_log_s = log_S0 + n_f * log_d;
    ts.w_u = w_u;
    ts.w_d = w_d;
    ts.inv_d = 1.0 / d;
    ts.ratio = u / d;
    ts.log_S0 = log_S0;
    ts.log_d = log_d;
    ts.log_ratio = log_ratio;
    ts.allow_cone_exit = use_boundary && can_prune_american_dev(is_call, r, q, dt, u, d, p, qp);

    if (n_f * fabs(log_ratio) > 680.0 || min_log_s < -680.0 || !isfinite(ts.inv_d) || !isfinite(ts.ratio)) {
        ts.need_logspace = true;
    }
    ts.ok = true;
    return ts;
}

__device__ __forceinline__ double combine_richardson_dev(
    bool is_call, double S0, double K, double v_n, double v_h,
    int nsteps, int n_half, bool is_american) {
    if (!(isfinite(v_n) && isfinite(v_h))) return NAN;
    const double n_d = static_cast<double>(nsteps);
    const double nh_d = static_cast<double>(n_half);
    if (is_american) {
        const double raw = (n_d * v_n - nh_d * v_h) / (n_d - nh_d);
        const double xi = is_call ? 1.0 : -1.0;
        const double lb = max0_nan(xi * (S0 - K));
        return clamp_lower_nan(raw, lb);
    } else {
        const double n2 = n_d * n_d;
        const double nh2 = nh_d * nh_d;
        const double raw = (n2 * v_n - nh2 * v_h) / (n2 - nh2);
        return max0_nan(raw);
    }
}

// Optional O(1) Perpetual American immediate-exercise & Kim-Jacka / Merton-sandwich
// short-circuit certificate (from Step 10 plan).
__device__ __forceinline__ bool try_analytic_short_circuit_dev(
    bool is_call, double S, double K, double r, double T, double sigma, double q,
    bool is_american, double sc_thresh, double& price_out) {
    if (!is_american || is_merton_no_exercise_dev(is_call, r, q)) {
        price_out = bs_exact_dev(is_call, S, K, r, q, sigma, T);
        return true;
    }

    // Perpetual American boundary certificate (r > 0, q > 0 for calls; r > 0, q >= 0 for puts).
    const double sig2 = sigma * sigma;
    if (sig2 > 0.0 && r > 0.0) {
        const double b = r - q;
        const double a = 0.5 - b / sig2;
        const double disc_root = sqrt(a * a + 2.0 * r / sig2);
        if (is_call && q > 0.0) {
            const double y1 = a + disc_root;
            if (y1 > 1.0 && isfinite(y1)) {
                const double s_star_inf = K * (y1 / (y1 - 1.0));
                if (S >= s_star_inf) {
                    price_out = max0_nan(S - K);
                    return true;
                }
            }
        } else if (!is_call && q >= 0.0) {
            const double y2 = a - disc_root;
            if (y2 < 0.0 && isfinite(y2)) {
                const double s_star_inf = K * (y2 / (y2 - 1.0));
                if (S <= s_star_inf) {
                    price_out = max0_nan(K - S);
                    return true;
                }
            }
        }
    }

    // Tight early-exercise premium upper bound (Merton sandwich):
    // For call (q > 0): EEP <= S * (1 - exp(-q*T)) (and <= BS_put_div_cap).
    // For put  (r > 0): EEP <= K * (1 - exp(-r*T)).
    if (sc_thresh > 0.0 && r >= 0.0 && q >= 0.0) {
        const double eep_ub = is_call ? (S * (-expm1(-q * T))) : (K * (-expm1(-r * T)));
        if (isfinite(eep_ub) && eep_ub <= sc_thresh) {
            const double v_bs = bs_exact_dev(is_call, S, K, r, q, sigma, T);
            const double xi = is_call ? 1.0 : -1.0;
            price_out = clamp_lower_nan(v_bs, max0_nan(xi * (S - K)));
            return true;
        }
    }
    return false;
}

// =============================================================================
// Tier 0: Coalesced Pre-Pass Classification & Homogeneous Queue Compaction
// =============================================================================

__global__ void classify_and_compact_kernel(
    const int8_t* __restrict__ cp,
    const double* __restrict__ S,
    const double* __restrict__ K,
    const double* __restrict__ r,
    const double* __restrict__ T,
    const double* __restrict__ sigma,
    const double* __restrict__ q,
    double* __restrict__ out,
    uint32_t* __restrict__ queue_indices,
    uint32_t* __restrict__ queue_counts,
    int* __restrict__ invalid_cp_flag,
    size_t n,
    size_t queue_stride,
    int nsteps,
    bool is_american,
    bool use_boundary,
    bool use_analytic_short_circuit,
    double sc_thresh) {
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    const int8_t c = cp[idx];
    if (c != 1 && c != -1) {
        atomicExch(invalid_cp_flag, 1);
        out[idx] = NAN;
        return;
    }
    const bool is_call = (c > 0);
    const double s0 = S[idx];
    const double k0 = K[idx];
    const double r0 = r[idx];
    const double t0 = T[idx];
    const double sig0 = sigma[idx];
    const double q0 = q[idx];

    if (!is_valid_row_dev(s0, k0, r0, t0, sig0, q0)) {
        out[idx] = NAN;
        return;
    }
    if (t0 == 0.0 || sig0 == 0.0) {
        out[idx] = price_degenerate_dev(is_call, s0, k0, r0, t0, q0, is_american);
        return;
    }

    if (use_analytic_short_circuit) {
        double sc_price = 0.0;
        if (try_analytic_short_circuit_dev(
                is_call, s0, k0, r0, t0, sig0, q0, is_american, sc_thresh, sc_price)) {
            out[idx] = sc_price;
            return;
        }
    }

    // Check log-space overflow at fine grid N so Tier 1/2 stay overflow-free.
    const TreeSetup ts = build_tree_setup_dev(
        is_call, s0, k0, r0, t0, sig0, q0, nsteps, use_boundary, false);
    if (!ts.ok) {
        out[idx] = NAN;
        return;
    }

    int qid;
    if (ts.need_logspace) {
        qid = QUEUE_LOGSPACE;
    } else {
        const bool eff_american =
            is_american && !(use_boundary && is_merton_no_exercise_dev(is_call, r0, q0));
        if (eff_american) {
            qid = is_call ? QUEUE_CALL_AMER : QUEUE_PUT_AMER;
        } else {
            qid = is_call ? QUEUE_CALL_EURO : QUEUE_PUT_EURO;
        }
    }

    const uint32_t pos = atomicAdd(&queue_counts[qid], 1u);
    queue_indices[static_cast<size_t>(qid) * queue_stride + pos] = static_cast<uint32_t>(idx);
}

// =============================================================================
// Tier 1 (N <= 511): Warp-Per-Option Register-Tiled __shfl_down_sync Kernel
//   - 0 shared memory, 0 __syncthreads()
//   - 1 double per thread for spot tracking (s_base *= inv_d, 64-step re-anchor)
//   - In-place forward register update (zero r_next[VT] buffer!)
//   - 4-step binomial stencil fusion on European / Permanent Cone Exit
// =============================================================================

template <int VT>
__device__ __forceinline__ void rollback_warp_fused4(
    double v[VT], int start_step, double w_u, double w_d, int lane_id) {
    const unsigned mask = 0xffffffffu;
    const double w_u2 = w_u * w_u;
    const double w_d2 = w_d * w_d;
    const double w_ud = w_u * w_d;

    int step = start_step;

    if constexpr (VT >= 4) {
        if (step >= 3) {
            const double c0 = w_d2 * w_d2;
            const double c1 = 4.0 * w_ud * w_d2;
            const double c2 = 6.0 * w_u2 * w_d2;
            const double c3 = 4.0 * w_u2 * w_ud;
            const double c4 = w_u2 * w_u2;

            while (step >= 3) {
                double r0 = __shfl_down_sync(mask, v[0], 1);
                double r1 = __shfl_down_sync(mask, v[1], 1);
                double r2 = __shfl_down_sync(mask, v[2], 1);
                double r3 = __shfl_down_sync(mask, v[3], 1);
                if (lane_id == 31) {
                    r0 = 0.0;
                    r1 = 0.0;
                    r2 = 0.0;
                    r3 = 0.0;
                }

                #pragma unroll
                for (int i = 0; i < VT; ++i) {
                    const double x0 = v[i];
                    const double x1 = (i + 1 < VT) ? v[i + 1] : r0;
                    const double x2 = (i + 2 < VT) ? v[i + 2] : ((i + 2 == VT) ? r0 : r1);
                    const double x3 = (i + 3 < VT) ? v[i + 3]
                                      : ((i + 3 == VT) ? r0 : ((i + 3 == VT + 1) ? r1 : r2));
                    const double x4 = (i + 4 < VT) ? v[i + 4]
                                      : ((i + 4 == VT)     ? r0
                                      : ((i + 4 == VT + 1) ? r1
                                      : ((i + 4 == VT + 2) ? r2 : r3)));
                    const double p01 = fma(c1, x1, c0 * x0);
                    const double p23 = fma(c3, x3, c2 * x2);
                    v[i] = fma(c4, x4, p01 + p23);
                }
                step -= 4;
            }
        }
    }

    if constexpr (VT >= 2) {
        if (step >= 1) {
            const double w_ud2 = w_ud + w_ud;
            while (step >= 1) {
                double r0 = __shfl_down_sync(mask, v[0], 1);
                double r1 = __shfl_down_sync(mask, v[1], 1);
                if (lane_id == 31) {
                    r0 = 0.0;
                    r1 = 0.0;
                }
                #pragma unroll
                for (int i = 0; i < VT; ++i) {
                    const double x0 = v[i];
                    const double x1 = (i + 1 < VT) ? v[i + 1] : r0;
                    const double x2 = (i + 2 < VT) ? v[i + 2] : ((i + 2 == VT) ? r0 : r1);
                    v[i] = fma(w_u2, x2, fma(w_ud2, x1, w_d2 * x0));
                }
                step -= 2;
            }
        }
    }

    while (step >= 0) {
        double r0 = __shfl_down_sync(mask, v[0], 1);
        if (lane_id == 31) r0 = 0.0;
        #pragma unroll
        for (int i = 0; i < VT; ++i) {
            const double x1 = (i + 1 < VT) ? v[i + 1] : r0;
            v[i] = fma(w_u, x1, w_d * v[i]);
        }
        step -= 1;
    }
}

template <bool IS_CALL, bool IS_AMERICAN, int VT>
__device__ __forceinline__ double price_warp_tree_dev(
    double S0, double K, double r, double T, double sigma, double q,
    int nsteps, bool use_boundary, bool force_tian, int lane_id) {
    const unsigned mask = 0xffffffffu;

    // Lane 0 computes Peizer-Pratt parameterization (saves 31/32 SFU calls) and broadcasts.
    TreeSetup ts{};
    int status_flags = 0;
    if (lane_id == 0) {
        ts = build_tree_setup_dev(
            IS_CALL, S0, K, r, T, sigma, q, nsteps, use_boundary, force_tian);
        status_flags = (ts.ok ? 1 : 0) | (ts.need_logspace ? 2 : 0) |
                       (ts.allow_cone_exit ? 4 : 0);
    }
    status_flags = __shfl_sync(mask, status_flags, 0);
    if ((status_flags & 1) == 0 || (status_flags & 2) != 0) {
        return NAN;
    }
    const bool allow_cone_exit = (status_flags & 4) != 0;

    const double w_u = __shfl_sync(mask, ts.w_u, 0);
    const double w_d = __shfl_sync(mask, ts.w_d, 0);
    const double inv_d = __shfl_sync(mask, ts.inv_d, 0);
    const double ratio = __shfl_sync(mask, ts.ratio, 0);
    const double log_S0 = __shfl_sync(mask, ts.log_S0, 0);
    const double log_d = __shfl_sync(mask, ts.log_d, 0);
    const double log_ratio = __shfl_sync(mask, ts.log_ratio, 0);

    const int k0 = lane_id * VT;
    double v[VT];

    // Terminal payoffs at step = nsteps.
    double s_base = (k0 <= nsteps)
                        ? exp(log_S0 + static_cast<double>(nsteps) * log_d +
                              static_cast<double>(k0) * log_ratio)
                        : 0.0;
    {
        double s_cur = s_base;
        #pragma unroll
        for (int i = 0; i < VT; ++i) {
            if (k0 + i <= nsteps) {
                const double intr = IS_CALL ? (s_cur - K) : (K - s_cur);
                v[i] = max0_nan(intr);
            } else {
                v[i] = 0.0;
            }
            s_cur *= ratio;
        }
    }

    if constexpr (!IS_AMERICAN) {
        rollback_warp_fused4<VT>(v, nsteps - 1, w_u, w_d, lane_id);
        return isfinite(v[0]) ? v[0] : NAN;
    } else {
        for (int step = nsteps - 1; step >= 0; --step) {
            double v_right = __shfl_down_sync(mask, v[0], 1);
            if (lane_id == 31) v_right = 0.0;

            if (k0 <= step) {
                if ((step & 63) == 0) {
                    s_base = exp(log_S0 + static_cast<double>(step) * log_d +
                                 static_cast<double>(k0) * log_ratio);
                } else {
                    s_base *= inv_d;
                }
            }

            double s_cur = s_base;
            bool lane_ex = false;
            #pragma unroll
            for (int i = 0; i < VT; ++i) {
                const double x1 = (i + 1 < VT) ? v[i + 1] : v_right;
                const double cont = fma(w_u, x1, w_d * v[i]);
                if (k0 + i <= step) {
                    const double intr = IS_CALL ? (s_cur - K) : (K - s_cur);
                    if (intr > cont) {
                        v[i] = intr;
                        lane_ex = true;
                    } else {
                        v[i] = cont;
                    }
                } else {
                    v[i] = 0.0;
                }
                s_cur *= ratio;
            }

            if (allow_cone_exit && step > 0) {
                if (__ballot_sync(mask, lane_ex) == 0u) {
                    rollback_warp_fused4<VT>(v, step - 1, w_u, w_d, lane_id);
                    break;
                }
            }
        }
        return isfinite(v[0]) ? v[0] : NAN;
    }
}

template <bool IS_CALL, bool IS_AMERICAN, int VT, int VT_HALF, bool USE_RICHARDSON>
__global__ void __launch_bounds__(256)
lr_warp_batch_kernel(
    const uint32_t* __restrict__ indices,
    uint32_t count,
    const double* __restrict__ S,
    const double* __restrict__ K,
    const double* __restrict__ r,
    const double* __restrict__ T,
    const double* __restrict__ sigma,
    const double* __restrict__ q,
    double* __restrict__ out,
    int nsteps,
    int n_half,
    bool use_boundary) {
    const int warp_in_block = threadIdx.x >> 5;
    const int lane_id = threadIdx.x & 31;
    const int warps_per_block = blockDim.x >> 5;
    const uint32_t work_id = blockIdx.x * static_cast<uint32_t>(warps_per_block) +
                             static_cast<uint32_t>(warp_in_block);
    if (work_id >= count) return;

    const uint32_t opt_idx = indices[work_id];
    const double s0 = S[opt_idx];
    const double k0 = K[opt_idx];
    const double r0 = r[opt_idx];
    const double t0 = T[opt_idx];
    const double sig0 = sigma[opt_idx];
    const double q0 = q[opt_idx];

    const double v_n = price_warp_tree_dev<IS_CALL, IS_AMERICAN, VT>(
        s0, k0, r0, t0, sig0, q0, nsteps, use_boundary, false, lane_id);

    if constexpr (!USE_RICHARDSON) {
        if (lane_id == 0) out[opt_idx] = v_n;
    } else {
        const double v_h = price_warp_tree_dev<IS_CALL, IS_AMERICAN, VT_HALF>(
            s0, k0, r0, t0, sig0, q0, n_half, use_boundary, false, lane_id);
        if (lane_id == 0) {
            out[opt_idx] = combine_richardson_dev(
                IS_CALL, s0, k0, v_n, v_h, nsteps, n_half, IS_AMERICAN);
        }
    }
}

// =============================================================================
// Tier 2 (511 < N <= 4095): Cooperative Multi-Warp Block-Per-Option Kernel
//   - 1 block = 1 option (128 or 256 threads = 4 or 8 warps)
//   - Double-buffered warp_halo[2][WARPS][4] (512 bytes SMEM)
//   - Single fused __syncthreads_or per American step
//   - 1 __syncthreads() per 4 timesteps after Permanent Cone Exit!
// =============================================================================

template <int WARPS_PER_BLOCK, int VT>
__device__ __forceinline__ void rollback_block_fused4(
    double v[VT],
    double warp_halo[2][WARPS_PER_BLOCK][4],
    int& parity,
    int start_step,
    double w_u,
    double w_d,
    int warp_id,
    int lane_id) {
    const unsigned mask = 0xffffffffu;
    const double w_u2 = w_u * w_u;
    const double w_d2 = w_d * w_d;
    const double w_ud = w_u * w_d;

    int step = start_step;

    if (step >= 3) {
        const double c0 = w_d2 * w_d2;
        const double c1 = 4.0 * w_ud * w_d2;
        const double c2 = 6.0 * w_u2 * w_d2;
        const double c3 = 4.0 * w_u2 * w_ud;
        const double c4 = w_u2 * w_u2;

        while (step >= 3) {
            if (lane_id == 0) {
                warp_halo[parity][warp_id][0] = v[0];
                warp_halo[parity][warp_id][1] = v[1];
                warp_halo[parity][warp_id][2] = v[2];
                warp_halo[parity][warp_id][3] = v[3];
            }
            __syncthreads();

            double r0 = __shfl_down_sync(mask, v[0], 1);
            double r1 = __shfl_down_sync(mask, v[1], 1);
            double r2 = __shfl_down_sync(mask, v[2], 1);
            double r3 = __shfl_down_sync(mask, v[3], 1);
            if (lane_id == 31) {
                if (warp_id + 1 < WARPS_PER_BLOCK) {
                    r0 = warp_halo[parity][warp_id + 1][0];
                    r1 = warp_halo[parity][warp_id + 1][1];
                    r2 = warp_halo[parity][warp_id + 1][2];
                    r3 = warp_halo[parity][warp_id + 1][3];
                } else {
                    r0 = 0.0;
                    r1 = 0.0;
                    r2 = 0.0;
                    r3 = 0.0;
                }
            }
            parity ^= 1;

            #pragma unroll
            for (int i = 0; i < VT; ++i) {
                const double x0 = v[i];
                const double x1 = (i + 1 < VT) ? v[i + 1] : r0;
                const double x2 = (i + 2 < VT) ? v[i + 2] : ((i + 2 == VT) ? r0 : r1);
                const double x3 = (i + 3 < VT) ? v[i + 3]
                                  : ((i + 3 == VT) ? r0 : ((i + 3 == VT + 1) ? r1 : r2));
                const double x4 = (i + 4 < VT) ? v[i + 4]
                                  : ((i + 4 == VT)     ? r0
                                  : ((i + 4 == VT + 1) ? r1
                                  : ((i + 4 == VT + 2) ? r2 : r3)));
                const double p01 = fma(c1, x1, c0 * x0);
                const double p23 = fma(c3, x3, c2 * x2);
                v[i] = fma(c4, x4, p01 + p23);
            }
            step -= 4;
        }
    }

    while (step >= 0) {
        if (lane_id == 0) {
            warp_halo[parity][warp_id][0] = v[0];
        }
        __syncthreads();

        double r0 = __shfl_down_sync(mask, v[0], 1);
        if (lane_id == 31) {
            r0 = (warp_id + 1 < WARPS_PER_BLOCK) ? warp_halo[parity][warp_id + 1][0] : 0.0;
        }
        parity ^= 1;

        #pragma unroll
        for (int i = 0; i < VT; ++i) {
            const double x1 = (i + 1 < VT) ? v[i + 1] : r0;
            v[i] = fma(w_u, x1, w_d * v[i]);
        }
        step -= 1;
    }
}

template <bool IS_CALL, bool IS_AMERICAN, int WARPS_PER_BLOCK, int VT>
__device__ __forceinline__ double price_block_tree_dev(
    double S0, double K, double r, double T, double sigma, double q,
    int nsteps, bool use_boundary, bool force_tian,
    double warp_halo[2][WARPS_PER_BLOCK][4],
    TreeSetup& shared_ts) {
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane_id = tid & 31;
    const unsigned mask = 0xffffffffu;

    if (tid == 0) {
        shared_ts = build_tree_setup_dev(
            IS_CALL, S0, K, r, T, sigma, q, nsteps, use_boundary, force_tian);
    }
    __syncthreads();

    const TreeSetup ts = shared_ts;
    if (!ts.ok || ts.need_logspace) return NAN;

    const double w_u = ts.w_u;
    const double w_d = ts.w_d;
    const double inv_d = ts.inv_d;
    const double ratio = ts.ratio;
    const double log_S0 = ts.log_S0;
    const double log_d = ts.log_d;
    const double log_ratio = ts.log_ratio;
    const bool allow_cone_exit = ts.allow_cone_exit;

    const int k0 = tid * VT;
    double v[VT];

    double s_base = (k0 <= nsteps)
                        ? exp(log_S0 + static_cast<double>(nsteps) * log_d +
                              static_cast<double>(k0) * log_ratio)
                        : 0.0;
    {
        double s_cur = s_base;
        #pragma unroll
        for (int i = 0; i < VT; ++i) {
            if (k0 + i <= nsteps) {
                const double intr = IS_CALL ? (s_cur - K) : (K - s_cur);
                v[i] = max0_nan(intr);
            } else {
                v[i] = 0.0;
            }
            s_cur *= ratio;
        }
    }

    int parity = 0;

    if constexpr (!IS_AMERICAN) {
        rollback_block_fused4<WARPS_PER_BLOCK, VT>(
            v, warp_halo, parity, nsteps - 1, w_u, w_d, warp_id, lane_id);
        return isfinite(v[0]) ? v[0] : NAN;
    } else {
        // Publish initial terminal halo for step = nsteps - 1.
        if (lane_id == 0) {
            warp_halo[0][warp_id][0] = v[0];
        }
        __syncthreads();

        for (int step = nsteps - 1; step >= 0; --step) {
            double v_right = __shfl_down_sync(mask, v[0], 1);
            if (lane_id == 31) {
                v_right = (warp_id + 1 < WARPS_PER_BLOCK)
                              ? warp_halo[parity][warp_id + 1][0]
                              : 0.0;
            }

            bool lane_ex = false;
            if (k0 <= step) {
                if ((step & 63) == 0) {
                    s_base = exp(log_S0 + static_cast<double>(step) * log_d +
                                 static_cast<double>(k0) * log_ratio);
                } else {
                    s_base *= inv_d;
                }

                double s_cur = s_base;
                #pragma unroll
                for (int i = 0; i < VT; ++i) {
                    const double x1 = (i + 1 < VT) ? v[i + 1] : v_right;
                    const double cont = fma(w_u, x1, w_d * v[i]);
                    if (k0 + i <= step) {
                        const double intr = IS_CALL ? (s_cur - K) : (K - s_cur);
                        if (intr > cont) {
                            v[i] = intr;
                            lane_ex = true;
                        } else {
                            v[i] = cont;
                        }
                    } else {
                        v[i] = 0.0;
                    }
                    s_cur *= ratio;
                }
            } else {
                #pragma unroll
                for (int i = 0; i < VT; ++i) v[i] = 0.0;
            }

            const int next_parity = parity ^ 1;
            if (lane_id == 0) {
                warp_halo[next_parity][warp_id][0] = v[0];
            }

            // Single hardware fused barrier + block-wide cone-exit OR predicate!
            const int any_ex = __syncthreads_or(lane_ex ? 1 : 0);
            parity = next_parity;

            if (allow_cone_exit && any_ex == 0 && step > 0) {
                rollback_block_fused4<WARPS_PER_BLOCK, VT>(
                    v, warp_halo, parity, step - 1, w_u, w_d, warp_id, lane_id);
                break;
            }
        }
        return isfinite(v[0]) ? v[0] : NAN;
    }
}

template <bool IS_CALL, bool IS_AMERICAN, int WARPS_PER_BLOCK, int VT, bool USE_RICHARDSON>
__global__ void __launch_bounds__(WARPS_PER_BLOCK * 32)
lr_block_batch_kernel(
    const uint32_t* __restrict__ indices,
    uint32_t count,
    const double* __restrict__ S,
    const double* __restrict__ K,
    const double* __restrict__ r,
    const double* __restrict__ T,
    const double* __restrict__ sigma,
    const double* __restrict__ q,
    double* __restrict__ out,
    int nsteps,
    int n_half,
    bool use_boundary) {
    if (blockIdx.x >= count) return;
    __shared__ double warp_halo[2][WARPS_PER_BLOCK][4];
    __shared__ TreeSetup shared_ts;

    const uint32_t opt_idx = indices[blockIdx.x];
    const double s0 = S[opt_idx];
    const double k0 = K[opt_idx];
    const double r0 = r[opt_idx];
    const double t0 = T[opt_idx];
    const double sig0 = sigma[opt_idx];
    const double q0 = q[opt_idx];

    const double v_n = price_block_tree_dev<IS_CALL, IS_AMERICAN, WARPS_PER_BLOCK, VT>(
        s0, k0, r0, t0, sig0, q0, nsteps, use_boundary, false, warp_halo, shared_ts);

    if constexpr (!USE_RICHARDSON) {
        if (threadIdx.x == 0) out[opt_idx] = v_n;
    } else {
        __syncthreads();
        const double v_h = price_block_tree_dev<IS_CALL, IS_AMERICAN, WARPS_PER_BLOCK, VT>(
            s0, k0, r0, t0, sig0, q0, n_half, use_boundary, false, warp_halo, shared_ts);
        if (threadIdx.x == 0) {
            out[opt_idx] = combine_richardson_dev(
                IS_CALL, s0, k0, v_n, v_h, nsteps, n_half, IS_AMERICAN);
        }
    }
}

// =============================================================================
// Tier 3 (N > 4095) & Log-Space Overflow Fallback Kernel (Dynamic SMEM)
// =============================================================================

__device__ __forceinline__ double price_smem_tree_dev(
    bool is_call, bool is_american,
    double S0, double K, double r, double T, double sigma, double q,
    int nsteps, bool use_boundary, bool force_logspace,
    double* smem_a, double* smem_b, TreeSetup& shared_ts) {
    const int tid = threadIdx.x;
    const int bsz = blockDim.x;

    if (tid == 0) {
        shared_ts = build_tree_setup_dev(
            is_call, S0, K, r, T, sigma, q, nsteps, use_boundary, false);
    }
    __syncthreads();

    const TreeSetup ts = shared_ts;
    if (!ts.ok) return NAN;

    const bool use_log = force_logspace || ts.need_logspace;
    double* rd = smem_a;
    double* wr = smem_b;

    const double l0_n = ts.log_S0 + static_cast<double>(nsteps) * ts.log_d;
    for (int k = tid; k <= nsteps; k += bsz) {
        const double s_node = exp(l0_n + static_cast<double>(k) * ts.log_ratio);
        const double intr = is_call ? (s_node - K) : (K - s_node);
        rd[k] = max0_nan(intr);
    }
    __syncthreads();

    const bool eff_american =
        is_american && !(use_boundary && is_merton_no_exercise_dev(is_call, r, q));

    for (int step = nsteps - 1; step >= 0; --step) {
        const double l0_s = ts.log_S0 + static_cast<double>(step) * ts.log_d;
        for (int k = tid; k <= step; k += bsz) {
            const double cont = fma(ts.w_u, rd[k + 1], ts.w_d * rd[k]);
            if (eff_american) {
                const double s_node = exp(l0_s + static_cast<double>(k) * ts.log_ratio);
                const double intr = is_call ? (s_node - K) : (K - s_node);
                wr[k] = (intr > cont) ? intr : cont;
            } else {
                wr[k] = cont;
            }
        }
        __syncthreads();
        double* tmp = rd;
        rd = wr;
        wr = tmp;
        (void)use_log;
    }

    return isfinite(rd[0]) ? rd[0] : NAN;
}

__global__ void lr_smem_fallback_kernel(
    const uint32_t* __restrict__ indices,
    uint32_t count,
    const int8_t* __restrict__ cp,
    const double* __restrict__ S,
    const double* __restrict__ K,
    const double* __restrict__ r,
    const double* __restrict__ T,
    const double* __restrict__ sigma,
    const double* __restrict__ q,
    double* __restrict__ out,
    int nsteps,
    int n_half,
    bool is_american,
    bool use_boundary,
    bool use_richardson,
    bool force_logspace) {
    if (blockIdx.x >= count) return;
    extern __shared__ double smem[];
    __shared__ TreeSetup shared_ts;

    double* buf_a = smem;
    double* buf_b = smem + (nsteps + 1);

    const uint32_t opt_idx = indices[blockIdx.x];
    const bool is_call = (cp[opt_idx] > 0);
    const double s0 = S[opt_idx];
    const double k0 = K[opt_idx];
    const double r0 = r[opt_idx];
    const double t0 = T[opt_idx];
    const double sig0 = sigma[opt_idx];
    const double q0 = q[opt_idx];

    const double v_n = price_smem_tree_dev(
        is_call, is_american, s0, k0, r0, t0, sig0, q0,
        nsteps, use_boundary, force_logspace, buf_a, buf_b, shared_ts);

    if (!use_richardson) {
        if (threadIdx.x == 0) out[opt_idx] = v_n;
    } else {
        __syncthreads();
        const double v_h = price_smem_tree_dev(
            is_call, is_american, s0, k0, r0, t0, sig0, q0,
            n_half, use_boundary, force_logspace, buf_a, buf_b, shared_ts);
        if (threadIdx.x == 0) {
            out[opt_idx] = combine_richardson_dev(
                is_call, s0, k0, v_n, v_h, nsteps, n_half, is_american);
        }
    }
}

// =============================================================================
// Rung-Synchronous Adaptive-N Kernel (Step 10 + Step 15 Stacked GPU Mode)
//   - Evaluates a uniform odd-N rung across all currently active contracts
//   - Reuses cached V(N_{k-1}) from d_prev_v and R(N_{k-1}) from d_prev_r
//   - Compacts only unconverged contract IDs into d_next_active (0 warp divergence!)
// =============================================================================

template <bool IS_CALL, int VT>
__global__ void __launch_bounds__(256)
lr_adaptive_rung_warp_kernel(
    const uint32_t* __restrict__ active_in,
    uint32_t count,
    const double* __restrict__ S,
    const double* __restrict__ K,
    const double* __restrict__ r,
    const double* __restrict__ T,
    const double* __restrict__ sigma,
    const double* __restrict__ q,
    double* __restrict__ prev_v,
    double* __restrict__ prev_r,
    double* __restrict__ out,
    int32_t* __restrict__ n_used_out,
    uint32_t* __restrict__ active_out,
    uint32_t* __restrict__ next_count,
    int n_cur,
    int n_prev,
    bool is_first_rung,
    bool is_last_rung,
    double tol,
    bool use_boundary) {
    const int warp_in_block = threadIdx.x >> 5;
    const int lane_id = threadIdx.x & 31;
    const int warps_per_block = blockDim.x >> 5;
    const uint32_t work_id = blockIdx.x * static_cast<uint32_t>(warps_per_block) +
                             static_cast<uint32_t>(warp_in_block);
    if (work_id >= count) return;

    const uint32_t opt_idx = active_in[work_id];
    const double s0 = S[opt_idx];
    const double k0 = K[opt_idx];
    const double r0 = r[opt_idx];
    const double t0 = T[opt_idx];
    const double sig0 = sigma[opt_idx];
    const double q0 = q[opt_idx];

    const double v_cur = price_warp_tree_dev<IS_CALL, true, VT>(
        s0, k0, r0, t0, sig0, q0, n_cur, use_boundary, false, lane_id);

    if (lane_id != 0) return;

    if (!isfinite(v_cur)) {
        out[opt_idx] = NAN;
        if (n_used_out) n_used_out[opt_idx] = n_cur;
        return;
    }

    if (is_first_rung) {
        prev_v[opt_idx] = v_cur;
        prev_r[opt_idx] = NAN;
        if (is_last_rung) {
            out[opt_idx] = v_cur;
            if (n_used_out) n_used_out[opt_idx] = n_cur;
        } else {
            const uint32_t pos = atomicAdd(next_count, 1u);
            active_out[pos] = opt_idx;
        }
        return;
    }

    const double v_p = prev_v[opt_idx];
    const double r_p = prev_r[opt_idx];
    const double r_cur = combine_richardson_dev(
        IS_CALL, s0, k0, v_cur, v_p, n_cur, n_prev, true);

    bool converged = is_last_rung;
    if (!converged && isfinite(r_p)) {
        const double err_r = fabs(r_cur - r_p);
        const double err_v = 0.25 * fabs(v_cur - v_p);
        const double est = (err_r > err_v) ? err_r : err_v;
        if (est <= tol) {
            converged = true;
        }
    }

    if (converged) {
        out[opt_idx] = r_cur;
        if (n_used_out) n_used_out[opt_idx] = n_cur;
    } else {
        prev_v[opt_idx] = v_cur;
        prev_r[opt_idx] = r_cur;
        const uint32_t pos = atomicAdd(next_count, 1u);
        active_out[pos] = opt_idx;
    }
}

template <bool IS_CALL, int WARPS_PER_BLOCK, int VT>
__global__ void __launch_bounds__(WARPS_PER_BLOCK * 32)
lr_adaptive_rung_block_kernel(
    const uint32_t* __restrict__ active_in,
    uint32_t count,
    const double* __restrict__ S,
    const double* __restrict__ K,
    const double* __restrict__ r,
    const double* __restrict__ T,
    const double* __restrict__ sigma,
    const double* __restrict__ q,
    double* __restrict__ prev_v,
    double* __restrict__ prev_r,
    double* __restrict__ out,
    int32_t* __restrict__ n_used_out,
    uint32_t* __restrict__ active_out,
    uint32_t* __restrict__ next_count,
    int n_cur,
    int n_prev,
    bool is_last_rung,
    double tol,
    bool use_boundary) {
    if (blockIdx.x >= count) return;
    __shared__ double warp_halo[2][WARPS_PER_BLOCK][4];
    __shared__ TreeSetup shared_ts;

    const uint32_t opt_idx = active_in[blockIdx.x];
    const double s0 = S[opt_idx];
    const double k0 = K[opt_idx];
    const double r0 = r[opt_idx];
    const double t0 = T[opt_idx];
    const double sig0 = sigma[opt_idx];
    const double q0 = q[opt_idx];

    const double v_cur = price_block_tree_dev<IS_CALL, true, WARPS_PER_BLOCK, VT>(
        s0, k0, r0, t0, sig0, q0, n_cur, use_boundary, false, warp_halo, shared_ts);

    if (threadIdx.x != 0) return;

    if (!isfinite(v_cur)) {
        out[opt_idx] = NAN;
        if (n_used_out) n_used_out[opt_idx] = n_cur;
        return;
    }

    const double v_p = prev_v[opt_idx];
    const double r_p = prev_r[opt_idx];
    const double r_cur = combine_richardson_dev(
        IS_CALL, s0, k0, v_cur, v_p, n_cur, n_prev, true);

    bool converged = is_last_rung;
    if (!converged && isfinite(r_p)) {
        const double err_r = fabs(r_cur - r_p);
        const double err_v = 0.25 * fabs(v_cur - v_p);
        const double est = (err_r > err_v) ? err_r : err_v;
        if (est <= tol) converged = true;
    }

    if (converged) {
        out[opt_idx] = r_cur;
        if (n_used_out) n_used_out[opt_idx] = n_cur;
    } else {
        prev_v[opt_idx] = v_cur;
        prev_r[opt_idx] = r_cur;
        const uint32_t pos = atomicAdd(next_count, 1u);
        active_out[pos] = opt_idx;
    }
}

// =============================================================================
// Host Kernel Dispatchers (Tier 1 / Tier 2 / Tier 3 Selection)
// =============================================================================

template <bool IS_CALL, bool IS_AMERICAN, bool USE_RICHARDSON>
static int32_t launch_homogeneous_queue(
    const uint32_t* d_indices,
    uint32_t count,
    const int8_t* d_cp,
    const double* d_S,
    const double* d_K,
    const double* d_r,
    const double* d_T,
    const double* d_sigma,
    const double* d_q,
    double* d_out,
    int nsteps,
    int n_half,
    bool use_boundary,
    cudaStream_t stream) {
    if (count == 0) return ABI_OK;

    if (nsteps <= 63) {
        constexpr int BLOCK = 256;
        constexpr int WARPS = BLOCK / 32;
        const uint32_t grid = (count + WARPS - 1) / WARPS;
        lr_warp_batch_kernel<IS_CALL, IS_AMERICAN, 2, 2, USE_RICHARDSON>
            <<<grid, BLOCK, 0, stream>>>(
                d_indices, count, d_S, d_K, d_r, d_T, d_sigma, d_q, d_out,
                nsteps, n_half, use_boundary);
    } else if (nsteps <= 127) {
        constexpr int BLOCK = 256;
        constexpr int WARPS = BLOCK / 32;
        const uint32_t grid = (count + WARPS - 1) / WARPS;
        lr_warp_batch_kernel<IS_CALL, IS_AMERICAN, 4, 2, USE_RICHARDSON>
            <<<grid, BLOCK, 0, stream>>>(
                d_indices, count, d_S, d_K, d_r, d_T, d_sigma, d_q, d_out,
                nsteps, n_half, use_boundary);
    } else if (nsteps <= 255) {
        constexpr int BLOCK = 256;
        constexpr int WARPS = BLOCK / 32;
        const uint32_t grid = (count + WARPS - 1) / WARPS;
        lr_warp_batch_kernel<IS_CALL, IS_AMERICAN, 8, 4, USE_RICHARDSON>
            <<<grid, BLOCK, 0, stream>>>(
                d_indices, count, d_S, d_K, d_r, d_T, d_sigma, d_q, d_out,
                nsteps, n_half, use_boundary);
    } else if (nsteps <= 511) {
        constexpr int BLOCK = 128;
        constexpr int WARPS = BLOCK / 32;
        const uint32_t grid = (count + WARPS - 1) / WARPS;
        lr_warp_batch_kernel<IS_CALL, IS_AMERICAN, 16, 8, USE_RICHARDSON>
            <<<grid, BLOCK, 0, stream>>>(
                d_indices, count, d_S, d_K, d_r, d_T, d_sigma, d_q, d_out,
                nsteps, n_half, use_boundary);
    } else if (nsteps <= 1023) {
        lr_block_batch_kernel<IS_CALL, IS_AMERICAN, 4, 8, USE_RICHARDSON>
            <<<count, 128, 0, stream>>>(
                d_indices, count, d_S, d_K, d_r, d_T, d_sigma, d_q, d_out,
                nsteps, n_half, use_boundary);
    } else if (nsteps <= 2047) {
        lr_block_batch_kernel<IS_CALL, IS_AMERICAN, 8, 8, USE_RICHARDSON>
            <<<count, 256, 0, stream>>>(
                d_indices, count, d_S, d_K, d_r, d_T, d_sigma, d_q, d_out,
                nsteps, n_half, use_boundary);
    } else if (nsteps <= 4095) {
        lr_block_batch_kernel<IS_CALL, IS_AMERICAN, 8, 16, USE_RICHARDSON>
            <<<count, 256, 0, stream>>>(
                d_indices, count, d_S, d_K, d_r, d_T, d_sigma, d_q, d_out,
                nsteps, n_half, use_boundary);
    } else {
        const size_t smem_bytes = 2 * static_cast<size_t>(nsteps + 1) * sizeof(double);
        V15_CUDA_CHECK(cudaFuncSetAttribute(
            lr_smem_fallback_kernel,
            cudaFuncAttributeMaxDynamicSharedMemorySize,
            static_cast<int>(smem_bytes)));
        lr_smem_fallback_kernel<<<count, 256, smem_bytes, stream>>>(
            d_indices, count, d_cp, d_S, d_K, d_r, d_T, d_sigma, d_q, d_out,
            nsteps, n_half, IS_AMERICAN, use_boundary, USE_RICHARDSON, false);
    }

    V15_CUDA_CHECK(cudaGetLastError());
    return ABI_OK;
}

// =============================================================================
// Persistent Per-GPU Device & Pinned Host Context Pool
// =============================================================================

struct GpuContext {
    std::mutex mtx;
    int device_id = -1;
    bool initialized = false;
    cudaStream_t stream = nullptr;

    size_t cap = 0;
    int8_t* d_cp = nullptr;
    double* d_S = nullptr;
    double* d_K = nullptr;
    double* d_r = nullptr;
    double* d_T = nullptr;
    double* d_sigma = nullptr;
    double* d_q = nullptr;
    double* d_out = nullptr;
    uint32_t* d_queues = nullptr;      // NUM_QUEUES * cap
    uint32_t* d_qcounts = nullptr;     // NUM_QUEUES
    int* d_invalid_cp = nullptr;       // 1 int

    // Adaptive-N scratch buffers (lazily allocated if adaptive mode used).
    size_t adapt_cap = 0;
    double* d_prev_v = nullptr;
    double* d_prev_r = nullptr;
    int32_t* d_n_used = nullptr;
    uint32_t* d_active_a = nullptr;
    uint32_t* d_active_b = nullptr;
    uint32_t* d_next_count = nullptr;

    // Pinned host staging buffers for zero-stall DMA transfers.
    int8_t* h_cp = nullptr;
    double* h_S = nullptr;
    double* h_K = nullptr;
    double* h_r = nullptr;
    double* h_T = nullptr;
    double* h_sigma = nullptr;
    double* h_q = nullptr;
    double* h_out = nullptr;
    uint32_t* h_qcounts = nullptr;
    int* h_invalid_cp = nullptr;

    int32_t ensure_init(int dev) {
        V15_CUDA_CHECK(cudaSetDevice(dev));
        if (!initialized) {
            device_id = dev;
            V15_CUDA_CHECK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
            V15_CUDA_CHECK(cudaMalloc(&d_qcounts, NUM_QUEUES * sizeof(uint32_t)));
            V15_CUDA_CHECK(cudaMalloc(&d_invalid_cp, sizeof(int)));
            V15_CUDA_CHECK(cudaMalloc(&d_next_count, sizeof(uint32_t)));
            V15_CUDA_CHECK(cudaMallocHost(&h_qcounts, NUM_QUEUES * sizeof(uint32_t)));
            V15_CUDA_CHECK(cudaMallocHost(&h_invalid_cp, sizeof(int)));
            initialized = true;
        }
        return ABI_OK;
    }

    int32_t ensure_capacity(size_t n) {
        if (n <= cap) return ABI_OK;
        const size_t new_cap = std::max(n, std::max<size_t>(16384, cap * 2));

        if (d_cp) cudaFree(d_cp);
        if (d_S) cudaFree(d_S);
        if (d_K) cudaFree(d_K);
        if (d_r) cudaFree(d_r);
        if (d_T) cudaFree(d_T);
        if (d_sigma) cudaFree(d_sigma);
        if (d_q) cudaFree(d_q);
        if (d_out) cudaFree(d_out);
        if (d_queues) cudaFree(d_queues);

        if (h_cp) cudaFreeHost(h_cp);
        if (h_S) cudaFreeHost(h_S);
        if (h_K) cudaFreeHost(h_K);
        if (h_r) cudaFreeHost(h_r);
        if (h_T) cudaFreeHost(h_T);
        if (h_sigma) cudaFreeHost(h_sigma);
        if (h_q) cudaFreeHost(h_q);
        if (h_out) cudaFreeHost(h_out);

        V15_CUDA_CHECK(cudaMalloc(&d_cp, new_cap * sizeof(int8_t)));
        V15_CUDA_CHECK(cudaMalloc(&d_S, new_cap * sizeof(double)));
        V15_CUDA_CHECK(cudaMalloc(&d_K, new_cap * sizeof(double)));
        V15_CUDA_CHECK(cudaMalloc(&d_r, new_cap * sizeof(double)));
        V15_CUDA_CHECK(cudaMalloc(&d_T, new_cap * sizeof(double)));
        V15_CUDA_CHECK(cudaMalloc(&d_sigma, new_cap * sizeof(double)));
        V15_CUDA_CHECK(cudaMalloc(&d_q, new_cap * sizeof(double)));
        V15_CUDA_CHECK(cudaMalloc(&d_out, new_cap * sizeof(double)));
        V15_CUDA_CHECK(cudaMalloc(&d_queues, static_cast<size_t>(NUM_QUEUES) * new_cap * sizeof(uint32_t)));

        V15_CUDA_CHECK(cudaMallocHost(&h_cp, new_cap * sizeof(int8_t)));
        V15_CUDA_CHECK(cudaMallocHost(&h_S, new_cap * sizeof(double)));
        V15_CUDA_CHECK(cudaMallocHost(&h_K, new_cap * sizeof(double)));
        V15_CUDA_CHECK(cudaMallocHost(&h_r, new_cap * sizeof(double)));
        V15_CUDA_CHECK(cudaMallocHost(&h_T, new_cap * sizeof(double)));
        V15_CUDA_CHECK(cudaMallocHost(&h_sigma, new_cap * sizeof(double)));
        V15_CUDA_CHECK(cudaMallocHost(&h_q, new_cap * sizeof(double)));
        V15_CUDA_CHECK(cudaMallocHost(&h_out, new_cap * sizeof(double)));

        cap = new_cap;
        return ABI_OK;
    }

    int32_t ensure_adaptive_capacity(size_t n) {
        if (n <= adapt_cap) return ABI_OK;
        const size_t new_cap = std::max(n, std::max<size_t>(16384, adapt_cap * 2));

        if (d_prev_v) cudaFree(d_prev_v);
        if (d_prev_r) cudaFree(d_prev_r);
        if (d_n_used) cudaFree(d_n_used);
        if (d_active_a) cudaFree(d_active_a);
        if (d_active_b) cudaFree(d_active_b);

        V15_CUDA_CHECK(cudaMalloc(&d_prev_v, new_cap * sizeof(double)));
        V15_CUDA_CHECK(cudaMalloc(&d_prev_r, new_cap * sizeof(double)));
        V15_CUDA_CHECK(cudaMalloc(&d_n_used, new_cap * sizeof(int32_t)));
        V15_CUDA_CHECK(cudaMalloc(&d_active_a, new_cap * sizeof(uint32_t)));
        V15_CUDA_CHECK(cudaMalloc(&d_active_b, new_cap * sizeof(uint32_t)));

        adapt_cap = new_cap;
        return ABI_OK;
    }
};

static GpuContext g_ctxs[MAX_GPUS];

// =============================================================================
// Single-GPU Execution Core (Fixed-N Plain LR and LR + Richardson)
// =============================================================================

static int32_t run_fixed_n_on_gpu(
    int gpu_id,
    const int8_t* cp,
    const double* S,
    const double* K,
    const double* r,
    const double* T,
    const double* sigma,
    const double* q,
    double* out,
    size_t n,
    int nsteps,
    bool is_american,
    bool use_boundary,
    bool use_richardson,
    bool use_analytic_short_circuit,
    double* kernel_ms_out) {
    if (n == 0) {
        if (kernel_ms_out) *kernel_ms_out = 0.0;
        return ABI_OK;
    }

    GpuContext& ctx = g_ctxs[gpu_id];
    std::lock_guard<std::mutex> lock(ctx.mtx);

    int32_t st = ctx.ensure_init(gpu_id);
    if (st != ABI_OK) return st;
    st = ctx.ensure_capacity(n);
    if (st != ABI_OK) return st;

    const size_t bytes_f64 = n * sizeof(double);
    const size_t bytes_i8 = n * sizeof(int8_t);

    memcpy(ctx.h_cp, cp, bytes_i8);
    memcpy(ctx.h_S, S, bytes_f64);
    memcpy(ctx.h_K, K, bytes_f64);
    memcpy(ctx.h_r, r, bytes_f64);
    memcpy(ctx.h_T, T, bytes_f64);
    memcpy(ctx.h_sigma, sigma, bytes_f64);
    memcpy(ctx.h_q, q, bytes_f64);

    V15_CUDA_CHECK(cudaMemcpyAsync(ctx.d_cp, ctx.h_cp, bytes_i8, cudaMemcpyHostToDevice, ctx.stream));
    V15_CUDA_CHECK(cudaMemcpyAsync(ctx.d_S, ctx.h_S, bytes_f64, cudaMemcpyHostToDevice, ctx.stream));
    V15_CUDA_CHECK(cudaMemcpyAsync(ctx.d_K, ctx.h_K, bytes_f64, cudaMemcpyHostToDevice, ctx.stream));
    V15_CUDA_CHECK(cudaMemcpyAsync(ctx.d_r, ctx.h_r, bytes_f64, cudaMemcpyHostToDevice, ctx.stream));
    V15_CUDA_CHECK(cudaMemcpyAsync(ctx.d_T, ctx.h_T, bytes_f64, cudaMemcpyHostToDevice, ctx.stream));
    V15_CUDA_CHECK(cudaMemcpyAsync(ctx.d_sigma, ctx.h_sigma, bytes_f64, cudaMemcpyHostToDevice, ctx.stream));
    V15_CUDA_CHECK(cudaMemcpyAsync(ctx.d_q, ctx.h_q, bytes_f64, cudaMemcpyHostToDevice, ctx.stream));
    V15_CUDA_CHECK(cudaMemsetAsync(ctx.d_qcounts, 0, NUM_QUEUES * sizeof(uint32_t), ctx.stream));
    V15_CUDA_CHECK(cudaMemsetAsync(ctx.d_invalid_cp, 0, sizeof(int), ctx.stream));

    cudaEvent_t ev_start = nullptr, ev_stop = nullptr;
    if (kernel_ms_out) {
        V15_CUDA_CHECK(cudaEventCreate(&ev_start));
        V15_CUDA_CHECK(cudaEventCreate(&ev_stop));
        V15_CUDA_CHECK(cudaEventRecord(ev_start, ctx.stream));
    }

    // Tier 0: classify and compact into homogeneous queues.
    {
        const uint32_t block = 256;
        const uint32_t grid = static_cast<uint32_t>((n + block - 1) / block);
        classify_and_compact_kernel<<<grid, block, 0, ctx.stream>>>(
            ctx.d_cp, ctx.d_S, ctx.d_K, ctx.d_r, ctx.d_T, ctx.d_sigma, ctx.d_q,
            ctx.d_out, ctx.d_queues, ctx.d_qcounts, ctx.d_invalid_cp,
            n, ctx.cap, nsteps, is_american, use_boundary,
            use_analytic_short_circuit, 0.0);
        V15_CUDA_CHECK(cudaGetLastError());
    }

    V15_CUDA_CHECK(cudaMemcpyAsync(
        ctx.h_qcounts, ctx.d_qcounts, NUM_QUEUES * sizeof(uint32_t),
        cudaMemcpyDeviceToHost, ctx.stream));
    V15_CUDA_CHECK(cudaMemcpyAsync(
        ctx.h_invalid_cp, ctx.d_invalid_cp, sizeof(int),
        cudaMemcpyDeviceToHost, ctx.stream));
    V15_CUDA_CHECK(cudaStreamSynchronize(ctx.stream));

    if (*(ctx.h_invalid_cp) != 0) {
        if (ev_start) cudaEventDestroy(ev_start);
        if (ev_stop) cudaEventDestroy(ev_stop);
        return ABI_ERR_INVALID_CALLPUT;
    }

    const int n_half = use_richardson ? (((nsteps - 2) / 2) | 1) : 0;

    auto dispatch_all = [&](auto rich_tag) -> int32_t {
        constexpr bool R = decltype(rich_tag)::value;
        int32_t rcode = launch_homogeneous_queue<false, true, R>(
            ctx.d_queues + static_cast<size_t>(QUEUE_PUT_AMER) * ctx.cap,
            ctx.h_qcounts[QUEUE_PUT_AMER],
            ctx.d_cp, ctx.d_S, ctx.d_K, ctx.d_r, ctx.d_T, ctx.d_sigma, ctx.d_q, ctx.d_out,
            nsteps, n_half, use_boundary, ctx.stream);
        if (rcode != ABI_OK) return rcode;

        rcode = launch_homogeneous_queue<true, true, R>(
            ctx.d_queues + static_cast<size_t>(QUEUE_CALL_AMER) * ctx.cap,
            ctx.h_qcounts[QUEUE_CALL_AMER],
            ctx.d_cp, ctx.d_S, ctx.d_K, ctx.d_r, ctx.d_T, ctx.d_sigma, ctx.d_q, ctx.d_out,
            nsteps, n_half, use_boundary, ctx.stream);
        if (rcode != ABI_OK) return rcode;

        rcode = launch_homogeneous_queue<false, false, R>(
            ctx.d_queues + static_cast<size_t>(QUEUE_PUT_EURO) * ctx.cap,
            ctx.h_qcounts[QUEUE_PUT_EURO],
            ctx.d_cp, ctx.d_S, ctx.d_K, ctx.d_r, ctx.d_T, ctx.d_sigma, ctx.d_q, ctx.d_out,
            nsteps, n_half, use_boundary, ctx.stream);
        if (rcode != ABI_OK) return rcode;

        rcode = launch_homogeneous_queue<true, false, R>(
            ctx.d_queues + static_cast<size_t>(QUEUE_CALL_EURO) * ctx.cap,
            ctx.h_qcounts[QUEUE_CALL_EURO],
            ctx.d_cp, ctx.d_S, ctx.d_K, ctx.d_r, ctx.d_T, ctx.d_sigma, ctx.d_q, ctx.d_out,
            nsteps, n_half, use_boundary, ctx.stream);
        if (rcode != ABI_OK) return rcode;

        if (ctx.h_qcounts[QUEUE_LOGSPACE] > 0) {
            const size_t smem_bytes = 2 * static_cast<size_t>(nsteps + 1) * sizeof(double);
            V15_CUDA_CHECK(cudaFuncSetAttribute(
                lr_smem_fallback_kernel,
                cudaFuncAttributeMaxDynamicSharedMemorySize,
                static_cast<int>(smem_bytes)));
            lr_smem_fallback_kernel<<<ctx.h_qcounts[QUEUE_LOGSPACE], 256, smem_bytes, ctx.stream>>>(
                ctx.d_queues + static_cast<size_t>(QUEUE_LOGSPACE) * ctx.cap,
                ctx.h_qcounts[QUEUE_LOGSPACE],
                ctx.d_cp, ctx.d_S, ctx.d_K, ctx.d_r, ctx.d_T, ctx.d_sigma, ctx.d_q, ctx.d_out,
                nsteps, n_half, is_american, use_boundary, R, true);
            V15_CUDA_CHECK(cudaGetLastError());
        }
        return ABI_OK;
    };

    if (use_richardson) {
        st = dispatch_all(std::true_type{});
    } else {
        st = dispatch_all(std::false_type{});
    }
    if (st != ABI_OK) {
        if (ev_start) cudaEventDestroy(ev_start);
        if (ev_stop) cudaEventDestroy(ev_stop);
        return st;
    }

    if (kernel_ms_out) {
        V15_CUDA_CHECK(cudaEventRecord(ev_stop, ctx.stream));
    }

    V15_CUDA_CHECK(cudaMemcpyAsync(
        ctx.h_out, ctx.d_out, bytes_f64, cudaMemcpyDeviceToHost, ctx.stream));
    V15_CUDA_CHECK(cudaStreamSynchronize(ctx.stream));

    if (kernel_ms_out) {
        float ms = 0.0f;
        V15_CUDA_CHECK(cudaEventElapsedTime(&ms, ev_start, ev_stop));
        *kernel_ms_out = static_cast<double>(ms);
        cudaEventDestroy(ev_start);
        cudaEventDestroy(ev_stop);
    }

    memcpy(out, ctx.h_out, bytes_f64);
    return ABI_OK;
}

// =============================================================================
// Single-GPU Rung-Synchronous Adaptive-N Driver (Step 10 + Step 15)
// =============================================================================

template <bool IS_CALL>
static int32_t run_adaptive_queue(
    GpuContext& ctx,
    const uint32_t* d_init_queue,
    uint32_t init_count,
    int n_min,
    int n_max,
    double tol,
    bool use_boundary) {
    if (init_count == 0) return ABI_OK;

    // Build odd-N doubling ladder: n_0, 2*n_0+1, ... <= n_max.
    std::vector<int> rungs;
    int cur = n_min;
    while (cur < n_max) {
        rungs.push_back(cur);
        cur = 2 * cur + 1;
    }
    if (rungs.empty() || rungs.back() != n_max) {
        rungs.push_back(n_max);
    }

    const uint32_t* cur_in = d_init_queue;
    uint32_t* cur_out = ctx.d_active_a;
    uint32_t active_n = init_count;
    uint32_t h_next = 0;

    for (size_t ri = 0; ri < rungs.size() && active_n > 0; ++ri) {
        const int n_cur = rungs[ri];
        const int n_prev = (ri > 0) ? rungs[ri - 1] : 0;
        const bool is_first = (ri == 0);
        const bool is_last = (ri + 1 == rungs.size());

        V15_CUDA_CHECK(cudaMemsetAsync(ctx.d_next_count, 0, sizeof(uint32_t), ctx.stream));

        if (n_cur <= 63) {
            constexpr int WARPS = 8;
            const uint32_t grid = (active_n + WARPS - 1) / WARPS;
            lr_adaptive_rung_warp_kernel<IS_CALL, 2><<<grid, 256, 0, ctx.stream>>>(
                cur_in, active_n, ctx.d_S, ctx.d_K, ctx.d_r, ctx.d_T, ctx.d_sigma, ctx.d_q,
                ctx.d_prev_v, ctx.d_prev_r, ctx.d_out, ctx.d_n_used,
                cur_out, ctx.d_next_count, n_cur, n_prev, is_first, is_last, tol, use_boundary);
        } else if (n_cur <= 127) {
            constexpr int WARPS = 8;
            const uint32_t grid = (active_n + WARPS - 1) / WARPS;
            lr_adaptive_rung_warp_kernel<IS_CALL, 4><<<grid, 256, 0, ctx.stream>>>(
                cur_in, active_n, ctx.d_S, ctx.d_K, ctx.d_r, ctx.d_T, ctx.d_sigma, ctx.d_q,
                ctx.d_prev_v, ctx.d_prev_r, ctx.d_out, ctx.d_n_used,
                cur_out, ctx.d_next_count, n_cur, n_prev, is_first, is_last, tol, use_boundary);
        } else if (n_cur <= 255) {
            constexpr int WARPS = 8;
            const uint32_t grid = (active_n + WARPS - 1) / WARPS;
            lr_adaptive_rung_warp_kernel<IS_CALL, 8><<<grid, 256, 0, ctx.stream>>>(
                cur_in, active_n, ctx.d_S, ctx.d_K, ctx.d_r, ctx.d_T, ctx.d_sigma, ctx.d_q,
                ctx.d_prev_v, ctx.d_prev_r, ctx.d_out, ctx.d_n_used,
                cur_out, ctx.d_next_count, n_cur, n_prev, is_first, is_last, tol, use_boundary);
        } else if (n_cur <= 511) {
            constexpr int WARPS = 4;
            const uint32_t grid = (active_n + WARPS - 1) / WARPS;
            lr_adaptive_rung_warp_kernel<IS_CALL, 16><<<grid, 128, 0, ctx.stream>>>(
                cur_in, active_n, ctx.d_S, ctx.d_K, ctx.d_r, ctx.d_T, ctx.d_sigma, ctx.d_q,
                ctx.d_prev_v, ctx.d_prev_r, ctx.d_out, ctx.d_n_used,
                cur_out, ctx.d_next_count, n_cur, n_prev, is_first, is_last, tol, use_boundary);
        } else if (n_cur <= 1023) {
            lr_adaptive_rung_block_kernel<IS_CALL, 4, 8><<<active_n, 128, 0, ctx.stream>>>(
                cur_in, active_n, ctx.d_S, ctx.d_K, ctx.d_r, ctx.d_T, ctx.d_sigma, ctx.d_q,
                ctx.d_prev_v, ctx.d_prev_r, ctx.d_out, ctx.d_n_used,
                cur_out, ctx.d_next_count, n_cur, n_prev, is_last, tol, use_boundary);
        } else if (n_cur <= 2047) {
            lr_adaptive_rung_block_kernel<IS_CALL, 8, 8><<<active_n, 256, 0, ctx.stream>>>(
                cur_in, active_n, ctx.d_S, ctx.d_K, ctx.d_r, ctx.d_T, ctx.d_sigma, ctx.d_q,
                ctx.d_prev_v, ctx.d_prev_r, ctx.d_out, ctx.d_n_used,
                cur_out, ctx.d_next_count, n_cur, n_prev, is_last, tol, use_boundary);
        } else {
            lr_adaptive_rung_block_kernel<IS_CALL, 8, 16><<<active_n, 256, 0, ctx.stream>>>(
                cur_in, active_n, ctx.d_S, ctx.d_K, ctx.d_r, ctx.d_T, ctx.d_sigma, ctx.d_q,
                ctx.d_prev_v, ctx.d_prev_r, ctx.d_out, ctx.d_n_used,
                cur_out, ctx.d_next_count, n_cur, n_prev, is_last, tol, use_boundary);
        }
        V15_CUDA_CHECK(cudaGetLastError());

        if (!is_last) {
            V15_CUDA_CHECK(cudaMemcpyAsync(
                &h_next, ctx.d_next_count, sizeof(uint32_t), cudaMemcpyDeviceToHost, ctx.stream));
            V15_CUDA_CHECK(cudaStreamSynchronize(ctx.stream));
            active_n = h_next;
            cur_in = cur_out;
            cur_out = (cur_out == ctx.d_active_a) ? ctx.d_active_b : ctx.d_active_a;
        }
    }
    return ABI_OK;
}

static int32_t run_adaptive_on_gpu(
    int gpu_id,
    const int8_t* cp,
    const double* S,
    const double* K,
    const double* r,
    const double* T,
    const double* sigma,
    const double* q,
    double* out,
    int32_t* n_used_out,
    size_t n,
    int n_min,
    int n_max,
    double tol,
    bool is_american,
    bool use_boundary,
    bool use_analytic_short_circuit,
    double* kernel_ms_out) {
    if (n == 0) {
        if (kernel_ms_out) *kernel_ms_out = 0.0;
        return ABI_OK;
    }

    GpuContext& ctx = g_ctxs[gpu_id];
    std::lock_guard<std::mutex> lock(ctx.mtx);

    int32_t st = ctx.ensure_init(gpu_id);
    if (st != ABI_OK) return st;
    st = ctx.ensure_capacity(n);
    if (st != ABI_OK) return st;
    st = ctx.ensure_adaptive_capacity(n);
    if (st != ABI_OK) return st;

    const size_t bytes_f64 = n * sizeof(double);
    const size_t bytes_i8 = n * sizeof(int8_t);

    memcpy(ctx.h_cp, cp, bytes_i8);
    memcpy(ctx.h_S, S, bytes_f64);
    memcpy(ctx.h_K, K, bytes_f64);
    memcpy(ctx.h_r, r, bytes_f64);
    memcpy(ctx.h_T, T, bytes_f64);
    memcpy(ctx.h_sigma, sigma, bytes_f64);
    memcpy(ctx.h_q, q, bytes_f64);

    V15_CUDA_CHECK(cudaMemcpyAsync(ctx.d_cp, ctx.h_cp, bytes_i8, cudaMemcpyHostToDevice, ctx.stream));
    V15_CUDA_CHECK(cudaMemcpyAsync(ctx.d_S, ctx.h_S, bytes_f64, cudaMemcpyHostToDevice, ctx.stream));
    V15_CUDA_CHECK(cudaMemcpyAsync(ctx.d_K, ctx.h_K, bytes_f64, cudaMemcpyHostToDevice, ctx.stream));
    V15_CUDA_CHECK(cudaMemcpyAsync(ctx.d_r, ctx.h_r, bytes_f64, cudaMemcpyHostToDevice, ctx.stream));
    V15_CUDA_CHECK(cudaMemcpyAsync(ctx.d_T, ctx.h_T, bytes_f64, cudaMemcpyHostToDevice, ctx.stream));
    V15_CUDA_CHECK(cudaMemcpyAsync(ctx.d_sigma, ctx.h_sigma, bytes_f64, cudaMemcpyHostToDevice, ctx.stream));
    V15_CUDA_CHECK(cudaMemcpyAsync(ctx.d_q, ctx.h_q, bytes_f64, cudaMemcpyHostToDevice, ctx.stream));
    V15_CUDA_CHECK(cudaMemsetAsync(ctx.d_qcounts, 0, NUM_QUEUES * sizeof(uint32_t), ctx.stream));
    V15_CUDA_CHECK(cudaMemsetAsync(ctx.d_invalid_cp, 0, sizeof(int), ctx.stream));
    V15_CUDA_CHECK(cudaMemsetAsync(ctx.d_n_used, 0, n * sizeof(int32_t), ctx.stream));

    cudaEvent_t ev_start = nullptr, ev_stop = nullptr;
    if (kernel_ms_out) {
        V15_CUDA_CHECK(cudaEventCreate(&ev_start));
        V15_CUDA_CHECK(cudaEventCreate(&ev_stop));
        V15_CUDA_CHECK(cudaEventRecord(ev_start, ctx.stream));
    }

    const double sc_thresh = use_analytic_short_circuit ? (0.5 * tol) : 0.0;
    {
        const uint32_t block = 256;
        const uint32_t grid = static_cast<uint32_t>((n + block - 1) / block);
        classify_and_compact_kernel<<<grid, block, 0, ctx.stream>>>(
            ctx.d_cp, ctx.d_S, ctx.d_K, ctx.d_r, ctx.d_T, ctx.d_sigma, ctx.d_q,
            ctx.d_out, ctx.d_queues, ctx.d_qcounts, ctx.d_invalid_cp,
            n, ctx.cap, n_max, is_american, use_boundary,
            use_analytic_short_circuit, sc_thresh);
        V15_CUDA_CHECK(cudaGetLastError());
    }

    V15_CUDA_CHECK(cudaMemcpyAsync(
        ctx.h_qcounts, ctx.d_qcounts, NUM_QUEUES * sizeof(uint32_t),
        cudaMemcpyDeviceToHost, ctx.stream));
    V15_CUDA_CHECK(cudaMemcpyAsync(
        ctx.h_invalid_cp, ctx.d_invalid_cp, sizeof(int),
        cudaMemcpyDeviceToHost, ctx.stream));
    V15_CUDA_CHECK(cudaStreamSynchronize(ctx.stream));

    if (*(ctx.h_invalid_cp) != 0) {
        if (ev_start) cudaEventDestroy(ev_start);
        if (ev_stop) cudaEventDestroy(ev_stop);
        return ABI_ERR_INVALID_CALLPUT;
    }

    st = run_adaptive_queue<false>(
        ctx,
        ctx.d_queues + static_cast<size_t>(QUEUE_PUT_AMER) * ctx.cap,
        ctx.h_qcounts[QUEUE_PUT_AMER],
        n_min, n_max, tol, use_boundary);
    if (st == ABI_OK) {
        st = run_adaptive_queue<true>(
            ctx,
            ctx.d_queues + static_cast<size_t>(QUEUE_CALL_AMER) * ctx.cap,
            ctx.h_qcounts[QUEUE_CALL_AMER],
            n_min, n_max, tol, use_boundary);
    }
    if (st == ABI_OK && ctx.h_qcounts[QUEUE_PUT_EURO] > 0) {
        const int nh = ((n_min - 2) / 2) | 1;
        st = launch_homogeneous_queue<false, false, true>(
            ctx.d_queues + static_cast<size_t>(QUEUE_PUT_EURO) * ctx.cap,
            ctx.h_qcounts[QUEUE_PUT_EURO],
            ctx.d_cp, ctx.d_S, ctx.d_K, ctx.d_r, ctx.d_T, ctx.d_sigma, ctx.d_q, ctx.d_out,
            n_min, nh, use_boundary, ctx.stream);
    }
    if (st == ABI_OK && ctx.h_qcounts[QUEUE_CALL_EURO] > 0) {
        const int nh = ((n_min - 2) / 2) | 1;
        st = launch_homogeneous_queue<true, false, true>(
            ctx.d_queues + static_cast<size_t>(QUEUE_CALL_EURO) * ctx.cap,
            ctx.h_qcounts[QUEUE_CALL_EURO],
            ctx.d_cp, ctx.d_S, ctx.d_K, ctx.d_r, ctx.d_T, ctx.d_sigma, ctx.d_q, ctx.d_out,
            n_min, nh, use_boundary, ctx.stream);
    }
    if (st == ABI_OK && ctx.h_qcounts[QUEUE_LOGSPACE] > 0) {
        const int nh = ((n_max - 2) / 2) | 1;
        const size_t smem_bytes = 2 * static_cast<size_t>(n_max + 1) * sizeof(double);
        V15_CUDA_CHECK(cudaFuncSetAttribute(
            lr_smem_fallback_kernel,
            cudaFuncAttributeMaxDynamicSharedMemorySize,
            static_cast<int>(smem_bytes)));
        lr_smem_fallback_kernel<<<ctx.h_qcounts[QUEUE_LOGSPACE], 256, smem_bytes, ctx.stream>>>(
            ctx.d_queues + static_cast<size_t>(QUEUE_LOGSPACE) * ctx.cap,
            ctx.h_qcounts[QUEUE_LOGSPACE],
            ctx.d_cp, ctx.d_S, ctx.d_K, ctx.d_r, ctx.d_T, ctx.d_sigma, ctx.d_q, ctx.d_out,
            n_max, nh, is_american, use_boundary, true, true);
        V15_CUDA_CHECK(cudaGetLastError());
    }
    if (st != ABI_OK) {
        if (ev_start) cudaEventDestroy(ev_start);
        if (ev_stop) cudaEventDestroy(ev_stop);
        return st;
    }

    if (kernel_ms_out) {
        V15_CUDA_CHECK(cudaEventRecord(ev_stop, ctx.stream));
    }

    V15_CUDA_CHECK(cudaMemcpyAsync(
        ctx.h_out, ctx.d_out, bytes_f64, cudaMemcpyDeviceToHost, ctx.stream));
    if (n_used_out) {
        V15_CUDA_CHECK(cudaMemcpyAsync(
            n_used_out, ctx.d_n_used, n * sizeof(int32_t), cudaMemcpyDeviceToHost, ctx.stream));
    }
    V15_CUDA_CHECK(cudaStreamSynchronize(ctx.stream));

    if (kernel_ms_out) {
        float ms = 0.0f;
        V15_CUDA_CHECK(cudaEventElapsedTime(&ms, ev_start, ev_stop));
        *kernel_ms_out = static_cast<double>(ms);
        cudaEventDestroy(ev_start);
        cudaEventDestroy(ev_stop);
    }

    memcpy(out, ctx.h_out, bytes_f64);
    return ABI_OK;
}

// =============================================================================
// Multi-GPU Dispatcher (1x to 8x H100 Sharding)
// =============================================================================

static int resolve_gpu_count(int requested_gpus, size_t n) {
    int dev_count = 0;
    if (cudaGetDeviceCount(&dev_count) != cudaSuccess || dev_count <= 0) {
        return 0;
    }
    dev_count = std::min(dev_count, MAX_GPUS);
    int target = (requested_gpus > 0) ? std::min(requested_gpus, dev_count) : dev_count;
    if (n < MULTI_GPU_MIN_BATCH && requested_gpus == 0) {
        target = 1;
    }
    return std::max(1, std::min<int>(target, static_cast<int>(n)));
}

static int32_t run_fixed_n_multigpu(
    const int8_t* cp,
    const double* S,
    const double* K,
    const double* r,
    const double* T,
    const double* sigma,
    const double* q,
    double* out,
    size_t n,
    int nsteps,
    bool is_american,
    bool use_boundary,
    bool use_richardson,
    bool use_analytic_short_circuit,
    int num_gpus,
    double* kernel_ms_out) {
    if (n == 0) {
        if (kernel_ms_out) *kernel_ms_out = 0.0;
        return ABI_OK;
    }
    if (!cp || !S || !K || !r || !T || !sigma || !q || !out) {
        return ABI_ERR_NULL_PTR;
    }
    if (use_richardson) {
        if (nsteps < 3 || (nsteps & 1) == 0) return ABI_ERR_INVALID_NSTEPS;
    } else {
        if (nsteps < 1 || (nsteps & 1) == 0) return ABI_ERR_INVALID_NSTEPS;
    }

    const int eff_gpus = resolve_gpu_count(num_gpus, n);
    if (eff_gpus <= 0) return ABI_ERR_NO_GPU;

    if (eff_gpus == 1) {
        return run_fixed_n_on_gpu(
            0, cp, S, K, r, T, sigma, q, out, n, nsteps,
            is_american, use_boundary, use_richardson,
            use_analytic_short_circuit, kernel_ms_out);
    }

    std::vector<std::thread> workers;
    std::vector<int32_t> statuses(eff_gpus, ABI_OK);
    std::vector<double> gpu_ms(eff_gpus, 0.0);
    workers.reserve(eff_gpus);

    const size_t base_chunk = n / static_cast<size_t>(eff_gpus);
    const size_t rem = n % static_cast<size_t>(eff_gpus);

    size_t offset = 0;
    for (int g = 0; g < eff_gpus; ++g) {
        const size_t len = base_chunk + (static_cast<size_t>(g) < rem ? 1 : 0);
        const size_t off_g = offset;
        offset += len;

        workers.emplace_back([&, g, off_g, len]() {
            statuses[g] = run_fixed_n_on_gpu(
                g,
                cp + off_g, S + off_g, K + off_g, r + off_g,
                T + off_g, sigma + off_g, q + off_g, out + off_g,
                len, nsteps, is_american, use_boundary, use_richardson,
                use_analytic_short_circuit,
                kernel_ms_out ? &gpu_ms[g] : nullptr);
        });
    }
    for (auto& th : workers) th.join();

    double max_ms = 0.0;
    for (int g = 0; g < eff_gpus; ++g) {
        if (statuses[g] != ABI_OK) return statuses[g];
        if (gpu_ms[g] > max_ms) max_ms = gpu_ms[g];
    }
    if (kernel_ms_out) *kernel_ms_out = max_ms;
    return ABI_OK;
}

// =============================================================================
// C ABI Exports
// =============================================================================

extern "C" {

int32_t v15_cuda_device_count() {
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess) return 0;
    return count;
}

int32_t v15_cuda_device_info(
    int32_t device_id,
    char* name_buf,
    int32_t name_buf_len,
    int32_t* major_out,
    int32_t* minor_out,
    int32_t* sm_count_out,
    uint64_t* total_mem_bytes_out) {
    cudaDeviceProp prop{};
    if (cudaGetDeviceProperties(&prop, device_id) != cudaSuccess) {
        return ABI_ERR_CUDA;
    }
    if (name_buf && name_buf_len > 0) {
        strncpy(name_buf, prop.name, static_cast<size_t>(name_buf_len - 1));
        name_buf[name_buf_len - 1] = '\0';
    }
    if (major_out) *major_out = prop.major;
    if (minor_out) *minor_out = prop.minor;
    if (sm_count_out) *sm_count_out = prop.multiProcessorCount;
    if (total_mem_bytes_out) *total_mem_bytes_out = static_cast<uint64_t>(prop.totalGlobalMem);
    return ABI_OK;
}

int32_t v15_price_batch_lr(
    const int8_t* cp,
    const double* S,
    const double* K,
    const double* r,
    const double* T,
    const double* sigma,
    const double* q,
    double* out,
    size_t n,
    int32_t nsteps,
    uint8_t is_american,
    uint8_t use_boundary,
    uint8_t use_analytic_short_circuit,
    int32_t num_gpus,
    double* kernel_ms_out) {
    return run_fixed_n_multigpu(
        cp, S, K, r, T, sigma, q, out, n, nsteps,
        is_american != 0, use_boundary != 0, false,
        use_analytic_short_circuit != 0, num_gpus, kernel_ms_out);
}

int32_t v15_price_batch_lr_richardson(
    const int8_t* cp,
    const double* S,
    const double* K,
    const double* r,
    const double* T,
    const double* sigma,
    const double* q,
    double* out,
    size_t n,
    int32_t nsteps,
    uint8_t is_american,
    uint8_t use_boundary,
    uint8_t use_analytic_short_circuit,
    int32_t num_gpus,
    double* kernel_ms_out) {
    return run_fixed_n_multigpu(
        cp, S, K, r, T, sigma, q, out, n, nsteps,
        is_american != 0, use_boundary != 0, true,
        use_analytic_short_circuit != 0, num_gpus, kernel_ms_out);
}

int32_t v15_price_batch_adaptive_lr_richardson(
    const int8_t* cp,
    const double* S,
    const double* K,
    const double* r,
    const double* T,
    const double* sigma,
    const double* q,
    double* out,
    int32_t* n_used_out,
    size_t n,
    int32_t n_min,
    int32_t n_max,
    double tol,
    uint8_t is_american,
    uint8_t use_boundary,
    uint8_t use_analytic_short_circuit,
    int32_t num_gpus,
    double* kernel_ms_out) {
    if (n == 0) {
        if (kernel_ms_out) *kernel_ms_out = 0.0;
        return ABI_OK;
    }
    if (!cp || !S || !K || !r || !T || !sigma || !q || !out) {
        return ABI_ERR_NULL_PTR;
    }
    if (n_min < 7 || (n_min & 1) == 0 || n_max < n_min || (n_max & 1) == 0 || n_max > 4095) {
        return ABI_ERR_INVALID_NSTEPS;
    }
    if (!(isfinite(tol) && tol > 0.0)) {
        return ABI_ERR_INVALID_ARG;
    }

    const int eff_gpus = resolve_gpu_count(num_gpus, n);
    if (eff_gpus <= 0) return ABI_ERR_NO_GPU;

    if (eff_gpus == 1) {
        return run_adaptive_on_gpu(
            0, cp, S, K, r, T, sigma, q, out, n_used_out, n,
            n_min, n_max, tol, is_american != 0, use_boundary != 0,
            use_analytic_short_circuit != 0, kernel_ms_out);
    }

    std::vector<std::thread> workers;
    std::vector<int32_t> statuses(eff_gpus, ABI_OK);
    std::vector<double> gpu_ms(eff_gpus, 0.0);
    workers.reserve(eff_gpus);

    const size_t base_chunk = n / static_cast<size_t>(eff_gpus);
    const size_t rem = n % static_cast<size_t>(eff_gpus);

    size_t offset = 0;
    for (int g = 0; g < eff_gpus; ++g) {
        const size_t len = base_chunk + (static_cast<size_t>(g) < rem ? 1 : 0);
        const size_t off_g = offset;
        offset += len;

        workers.emplace_back([&, g, off_g, len]() {
            statuses[g] = run_adaptive_on_gpu(
                g,
                cp + off_g, S + off_g, K + off_g, r + off_g,
                T + off_g, sigma + off_g, q + off_g, out + off_g,
                n_used_out ? (n_used_out + off_g) : nullptr,
                len, n_min, n_max, tol, is_american != 0, use_boundary != 0,
                use_analytic_short_circuit != 0,
                kernel_ms_out ? &gpu_ms[g] : nullptr);
        });
    }
    for (auto& th : workers) th.join();

    double max_ms = 0.0;
    for (int g = 0; g < eff_gpus; ++g) {
        if (statuses[g] != ABI_OK) return statuses[g];
        if (gpu_ms[g] > max_ms) max_ms = gpu_ms[g];
    }
    if (kernel_ms_out) *kernel_ms_out = max_ms;
    return ABI_OK;
}

}  // extern "C"
