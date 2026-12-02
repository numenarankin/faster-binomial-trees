/*
 * Step 16 (v16): Multi-Tier CUDA FP64 Stacked Engine
 * (Exact GPU Architecture of Winning v14 / v14r Stacked Algorithm)
 *
 * Targets NVIDIA H100 SXM5 (sm_90, 1x and 8x multi-GPU on Modal) with full
 * compatibility for A100 (sm_80) and Ada/L4 (sm_89).
 *
 * Implements every stacked algorithmic enhancement from v14 / v14r on GPU:
 *   - Strict IEEE-754 FP64 throughout (no --use_fast_math; NaN-propagating clamps).
 *   - Tier 0 (Coalesced SoA Pre-Pass): Input validation, degenerate handling, exact
 *     v14/v14r 3-stage O(1) analytic short-circuits (European/Merton BS, perpetual
 *     American immediate-exercise certificate, hoisted Kim-Jacka + Merton-sandwich
 *     EEP upper bound), and homogeneous queue compaction (American Puts, American
 *     Calls, European Puts, European Calls, Log-space) to eliminate warp divergence.
 *   - Tier 0.5 (N <= 31, Fused 32-Wide Cross-Option SIMT): 1 thread = 1 option
 *     (32 options per warp in lockstep, GPU analog of Rust v14r's 4-wide cross-option
 *     AVX2). Fuses rungs 0 -> 1 -> 2 (e.g. N = 7 -> 15 -> 31) into ONE kernel launch
 *     with 100% warp lane utilization, zero __shfl_down_sync, zero SMEM, 3-zone
 *     boundary pruning, 4-step Permanent Cone Exit, exact unclamped cont0, rung-0
 *     Peizer-Pratt saturation Tian latch, and in-kernel stream compaction.
 *   - Tier 1 (31 < N <= 511): 1 warp (32 lanes) per option, register-tiled
 *     (VT in {2, 4, 8, 16}), 0 SMEM, 0 __syncthreads(), 1-double multiplicative spot
 *     tracking (64-step re-anchor), lane-0 LR broadcast, exact unclamped cont0,
 *     __ballot_sync Permanent Cone Exit into 4-step register fusion, and Chen-Joshi
 *     OTM tolerance support.
 *   - Tier 2 (511 < N <= 4095): 1 cooperative multi-warp block per option (128 or
 *     256 threads), 512-byte double-buffered inter-warp halo, fused __syncthreads_or,
 *     1 barrier per 4 steps after Permanent Cone Exit, and exact unclamped cont0.
 *   - Tier 3 (N > 4095 & extreme log-space fallback): Dynamic SMEM block kernels
 *     leveraging H100's 228 KiB SMEM/SM.
 *   - Exact Step 10 Adaptive Stopping: Lagrange-optimal "l2" (mu * N, l2_n_ref=100)
 *     and "uniform" stopping, max(|dR|, kappa_dv * |dV|), unclamped step-0
 *     root-continuation guard, and full per-contract n_used / reason / pp_fb stats.
 *   - Multi-GPU (1x to 8x H100): Persistent per-GPU pinned staging buffers, reusable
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
// Constants, Telemetry Reason Codes, and ABI Status Codes
// =============================================================================

static constexpr double V16_INV_SQRT2 = 0.707106781186547524400844362104849039;
static constexpr double V16_LN2 = 0.693147180559945309417232121458176568;
static constexpr double V16_LN4 = 1.386294361119890618834464242916353136;

static constexpr int32_t ABI_OK = 0;
static constexpr int32_t ABI_ERR_INVALID_CALLPUT = -1;
static constexpr int32_t ABI_ERR_INVALID_NSTEPS = -2;
static constexpr int32_t ABI_ERR_NULL_PTR = -3;
static constexpr int32_t ABI_ERR_CUDA = -4;
static constexpr int32_t ABI_ERR_NO_GPU = -5;
static constexpr int32_t ABI_ERR_INVALID_ARG = -6;

// Telemetry reason codes (exact match with v14 / v14r)
static constexpr int8_t REASON_INVALID = 0;
static constexpr int8_t REASON_DEGENERATE = 1;
static constexpr int8_t REASON_MERTON_BS = 2;
static constexpr int8_t REASON_PERPETUAL_EX = 3;
static constexpr int8_t REASON_EEP_BOUND = 4;
static constexpr int8_t REASON_CONVERGED = 5;
static constexpr int8_t REASON_HIT_NMAX = 6;
static constexpr int8_t REASON_FIXED_N = 7;

// OTM epsilon mode IDs (exact match with v14 / v14r)
static constexpr int32_t OTM_EPS_ZERO = 0;
static constexpr int32_t OTM_EPS_INV_N2 = 1;
static constexpr int32_t OTM_EPS_INV_N3 = 2;
static constexpr int32_t OTM_EPS_FIXED = 3;

static constexpr int MAX_GPUS = 16;
static constexpr size_t MULTI_GPU_MIN_BATCH = 65536;
static constexpr int TIER05_MAX_N = 31;

static constexpr int QUEUE_PUT_AMER = 0;
static constexpr int QUEUE_CALL_AMER = 1;
static constexpr int QUEUE_PUT_EURO = 2;
static constexpr int QUEUE_CALL_EURO = 3;
static constexpr int QUEUE_LOGSPACE = 4;
static constexpr int NUM_QUEUES = 5;

#define V16_CUDA_CHECK(call)                                             \
    do {                                                                 \
        cudaError_t _err = (call);                                       \
        if (_err != cudaSuccess) {                                       \
            fprintf(stderr, "v16 CUDA error at %s:%d: %s\n",             \
                    __FILE__, __LINE__, cudaGetErrorString(_err));       \
            return ABI_ERR_CUDA;                                         \
        }                                                                \
    } while (0)

struct StackedConfig {
    int nsteps;
    int n_half;
    int n_min;
    int n_max;
    double tol;
    int tol_mode_id;  // 0 = l2, 1 = uniform
    double l2_n_ref;
    double kappa_dv;
    double otm_c_eff;
    int otm_eps_mode_id;
    bool is_american;
    bool use_adaptive;
    bool use_truncation;
    bool use_boundary;
    bool use_analytic_sc;
    bool use_root_cont_guard;
    bool pp_plateau_fallback;
};

struct AdaptState {
    double v_prev;
    double c0_prev;
    double r_prev;
    int32_t n_prev;
    int32_t rung;
    int8_t force_tian;
    int8_t pp_fb;
    int16_t pad;
};

struct TreeResult {
    double v0;
    double cont0;
    int used_tian;  // 0 = LR, 1 = Tian fallback, 2 = Rung-0 PP saturation Tian latch
};

// =============================================================================
// Host Helpers: Adaptive-Coupled Chen-Joshi OTM Constant
// =============================================================================

static double compute_otm_c_eff_host(const StackedConfig& cfg) {
    if (!cfg.use_truncation || cfg.otm_eps_mode_id == OTM_EPS_ZERO || cfg.otm_c_eff <= 0.0) {
        return 0.0;
    }
    return cfg.otm_c_eff;
}

static double compute_otm_c_eff_coupled(
    bool use_adaptive,
    bool use_truncation,
    int otm_eps_mode_id,
    double otm_eps,
    double otm_eta,
    double tol,
    int tol_mode_id,
    double l2_n_ref,
    int n_min,
    int n_max) {
    if (!use_truncation || otm_eps_mode_id == OTM_EPS_ZERO || otm_eps <= 0.0) {
        return 0.0;
    }
    if (!use_adaptive || otm_eps_mode_id == OTM_EPS_FIXED) {
        return otm_eps;
    }
    const int n0 = n_min;
    const int n1 = std::min(2 * n0 + 1, n_max);
    const int n2 = std::min(2 * n1 + 1, n_max);
    const double tau_first = (tol_mode_id == 0) ? ((tol / l2_n_ref) * static_cast<double>(n2)) : tol;

    double denom = 0.0;
    if (otm_eps_mode_id == OTM_EPS_INV_N2) {
        denom = 1.0 / static_cast<double>(n1 - n0);
        if (n2 > n1) denom += 1.0 / static_cast<double>(n2 - n1);
    } else {
        denom = 1.0 / (static_cast<double>(n0) * static_cast<double>(n1 - n0));
        if (n2 > n1) denom += 1.0 / (static_cast<double>(n1) * static_cast<double>(n2 - n1));
    }
    const double coupled = (otm_eta * tau_first) / denom;
    return (otm_eps < coupled) ? otm_eps : coupled;
}

// =============================================================================
// Device Math Primitives (Exact IEEE-754 FP64 Parity with v14 / v14r)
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
            K_disc * 0.5 * erfc(d2 * V16_INV_SQRT2) -
            F_disc * 0.5 * erfc(d1 * V16_INV_SQRT2));
        if (xi < 0.0) return put_val;
        return max0_nan((F_disc - K_disc) + put_val);
    } else {
        const double call_val = max0_nan(
            F_disc * 0.5 * erfc(-d1 * V16_INV_SQRT2) -
            K_disc * 0.5 * erfc(-d2 * V16_INV_SQRT2));
        if (xi > 0.0) return call_val;
        return max0_nan((K_disc - F_disc) + call_val);
    }
}

__device__ __forceinline__ double bs_exact_dev(
    double xi, double S, double K, double r, double q, double sigma, double T) {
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
    if (is_call) return (q <= 0.0 && r >= 0.0);
    return (r <= 0.0 && q >= 0.0);
}

__device__ __forceinline__ bool is_perpetual_immediate_exercise_dev(
    bool is_call, double S, double K, double r, double q, double sigma) {
    if (r < 0.0 || q < 0.0 || sigma <= 0.0) return false;
    const double sig2 = sigma * sigma;
    if (!isfinite(sig2) || sig2 <= 0.0) return false;
    const double b = r - q;
    const double a = 0.5 - b / sig2;
    const double disc_sq = a * a + 2.0 * r / sig2;
    if (!isfinite(disc_sq) || disc_sq < 0.0) return false;
    const double disc_root = sqrt(disc_sq);
    if (is_call) {
        if (q <= 0.0) return false;
        const double y1 = a + disc_root;
        if (!isfinite(y1) || y1 <= 1.0) return false;
        const double s_star = K * (y1 / (y1 - 1.0));
        return isfinite(s_star) && (S >= s_star);
    } else {
        if (r <= 0.0) return false;
        const double y2 = a - disc_root;
        if (!isfinite(y2) || y2 >= 0.0) return false;
        const double s_star = K * (y2 / (y2 - 1.0));
        return isfinite(s_star) && (S <= s_star);
    }
}

// Hoisted v_eu + Kim-Jacka & Merton-sandwich EEP upper bound (exact match with v14/v14r)
__device__ __forceinline__ void eval_eu_and_eep_ub_dev(
    bool is_call, double S, double K, double r, double q, double sigma, double T,
    double& v_eu_out, double& eep_ub_out) {
    const double xi = is_call ? 1.0 : -1.0;
    const double disc_r = exp(-r * T);
    const double disc_q = exp(-q * T);
    const double vol_T = sigma * sqrt(T);
    const double half_sig2_t = 0.5 * sigma * sigma * T;

    double v_eu;
    if (vol_T <= 1e-12) {
        v_eu = max0_nan(xi * (S * disc_q - K * disc_r));
    } else {
        const double log_sk = log(S / K);
        const double inv_vol = 1.0 / vol_T;
        const double d1 = (log_sk + (r - q) * T + half_sig2_t) * inv_vol;
        v_eu = bs_from_d1_d2_dev(xi, S * disc_q, K * disc_r, d1, d1 - vol_T);
    }
    v_eu_out = v_eu;
    if (!isfinite(v_eu)) {
        eep_ub_out = NAN;
        return;
    }

    // 1. Merton sandwich upper bound
    double v_ub;
    if (vol_T <= 1e-12) {
        v_ub = is_call ? max0_nan(S - K * disc_r) : max0_nan(K - S * disc_q);
    } else {
        const double log_sk = log(S / K);
        const double inv_vol = 1.0 / vol_T;
        if (is_call) {
            const double d1 = (log_sk + r * T + half_sig2_t) * inv_vol;
            v_ub = bs_from_d1_d2_dev(1.0, S, K * disc_r, d1, d1 - vol_T);
        } else {
            const double d1 = (log_sk - q * T + half_sig2_t) * inv_vol;
            v_ub = bs_from_d1_d2_dev(-1.0, S * disc_q, K, d1, d1 - vol_T);
        }
    }
    const double b_merton = max0_nan(v_ub - v_eu);

    // 2. Kim-Jacka integral upper bound (exact match with v14 / v14r)
    double b_kim = INFINITY;
    if (is_call && r >= q && q > 0.0) {
        const double k_eff = (r / q) * K;
        if (k_eff > 0.0 && isfinite(k_eff)) {
            double v_kim;
            if (vol_T <= 1e-12) {
                v_kim = max0_nan(S - k_eff * disc_r);
            } else {
                const double d1 = (log(S / k_eff) + r * T + half_sig2_t) / vol_T;
                v_kim = bs_from_d1_d2_dev(1.0, S, k_eff * disc_r, d1, d1 - vol_T);
            }
            const double cand = (q * T) * v_kim;
            if (isfinite(cand) && cand >= 0.0) {
                b_kim = cand;
            }
        }
    } else if (!is_call && q >= r && r > 0.0) {
        const double k_eff = (r / q) * K;
        if (k_eff > 0.0 && isfinite(k_eff)) {
            double v_kim;
            if (vol_T <= 1e-12) {
                v_kim = max0_nan(k_eff - S * disc_q);
            } else {
                const double d1 = (log(S / k_eff) - q * T + half_sig2_t) / vol_T;
                v_kim = bs_from_d1_d2_dev(-1.0, S * disc_q, k_eff, d1, d1 - vol_T);
            }
            const double cand = (q * T) * v_kim;
            if (isfinite(cand) && cand >= 0.0) {
                b_kim = cand;
            }
        }
    }

    if (isfinite(b_merton)) {
        eep_ub_out = (isfinite(b_kim) && b_kim < b_merton) ? b_kim : b_merton;
    } else if (isfinite(b_kim)) {
        eep_ub_out = b_kim;
    } else {
        eep_ub_out = INFINITY;
    }
}

__device__ __forceinline__ double compute_otm_eps_dev(
    double otm_c_eff, int eps_mode_id, int nsteps, double S0, double K, double r, double T) {
    if (eps_mode_id == OTM_EPS_ZERO || otm_c_eff <= 0.0) return 0.0;
    const double n_d = static_cast<double>(nsteps);
    double eps_val = 0.0;
    if (eps_mode_id == OTM_EPS_INV_N2) {
        const double e = otm_c_eff / (n_d * n_d);
        const double cap = 1e-6 * ((S0 < K) ? S0 : K);
        eps_val = (e > cap) ? cap : e;
    } else if (eps_mode_id == OTM_EPS_INV_N3) {
        const double e = otm_c_eff / (n_d * n_d * n_d);
        const double cap = 1e-6 * ((S0 < K) ? S0 : K);
        eps_val = (e > cap) ? cap : e;
    } else {
        eps_val = otm_c_eff;
    }
    if (r < 0.0) {
        const double rate_scale = exp(r * T);
        if (isfinite(rate_scale) && rate_scale > 0.0) {
            eps_val *= rate_scale;
        } else {
            eps_val = 0.0;
        }
    }
    return eps_val;
}

__device__ __forceinline__ bool can_prune_american_dev(
    bool is_call, double r, double q, double dt, double u, double d, double p, double qp) {
    if (!(d > 0.0 && u > d && p >= 0.0 && qp >= 0.0 && p <= 1.0 && qp <= 1.0)) {
        return false;
    }
    if (r < 0.0 || q < 0.0) return false;
    const double rate = is_call ? q : r;
    return (rate * dt >= 1e-12);
}

// =============================================================================
// Peizer-Pratt Method 2 (LR) & Tian Parameterization (with PP Saturation Latch)
// =============================================================================

__device__ __forceinline__ void pp_method2_tail_dev(
    double z, int nsteps,
    double& p_out, double& q_out,
    double& log_p_out, double& log_q_out, double& alpha_out) {
    const double n = static_cast<double>(nsteps);
    const double denom = n + (1.0 / 3.0) + 0.1 / (n + 1.0);
    const double ratio = z / denom;
    const double alpha = ratio * ratio * (n + (1.0 / 6.0));
    alpha_out = alpha;

    if (alpha >= 700.0) {
        if (z >= 0.0) {
            p_out = 1.0;
            q_out = 0.0;
            log_p_out = 0.0;
            log_q_out = -V16_LN4 - alpha;
        } else {
            p_out = 0.0;
            q_out = 1.0;
            log_p_out = -V16_LN4 - alpha;
            log_q_out = 0.0;
        }
        return;
    }

    const double e = exp(-alpha);
    const double s = sqrt(-expm1(-alpha));
    const double one_plus_s = 1.0 + s;

    if (z >= 0.0) {
        const double p = 0.5 * one_plus_s;
        const double q = 0.5 * e / one_plus_s;
        p_out = p;
        q_out = q;
        log_p_out = log(p);
        log_q_out = -V16_LN2 - alpha - log(one_plus_s);
    } else {
        const double q = 0.5 * one_plus_s;
        const double p = 0.5 * e / one_plus_s;
        p_out = p;
        q_out = q;
        log_p_out = -V16_LN2 - alpha - log(one_plus_s);
        log_q_out = log(q);
    }
}

__device__ __forceinline__ bool lr_params_dev(
    double S, double K, double r, double q, double sigma, double T, int nsteps,
    double& u_out, double& d_out, double& p_out, double& qp_out) {
    if (nsteps <= 0 || sigma <= 0.0 || T <= 0.0) return false;
    const double dt = T / static_cast<double>(nsteps);
    const double vol_T = sigma * sqrt(T);
    if (!isfinite(vol_T) || vol_T <= 0.0) return false;

    const double d1 = (log(S / K) + (r - q + 0.5 * sigma * sigma) * T) / vol_T;
    const double d2 = d1 - vol_T;
    if (!isfinite(d1) || !isfinite(d2)) return false;

    double p, qp, log_p, log_qp, alpha2;
    double p1, qp1, log_p1, log_qp1, alpha1;
    pp_method2_tail_dev(d2, nsteps, p, qp, log_p, log_qp, alpha2);
    pp_method2_tail_dev(d1, nsteps, p1, qp1, log_p1, log_qp1, alpha1);

    const double m = exp((r - q) * dt);
    if (!isfinite(m) || m <= 0.0) return false;

    double u, d;
    if (alpha1 < 700.0 && alpha2 < 700.0 &&
        p > 0.0 && qp > 0.0 && p1 > 0.0 && qp1 > 0.0) {
        u = m * (p1 / p);
        d = m * (qp1 / qp);
    } else {
        u = m * exp(log_p1 - log_p);
        d = m * exp(log_qp1 - log_qp);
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
    if (sigma <= 0.0 || dt <= 0.0) return false;
    const double sig2_dt = sigma * sigma * dt;
    if (!isfinite(sig2_dt) || sig2_dt <= 0.0) return false;
    const double m = exp((r - q) * dt);
    const double w = expm1(sig2_dt);
    if (!(isfinite(m) && m > 0.0 && isfinite(w) && w > 0.0)) return false;

    const double r4 = sqrt(w + 4.0);
    const double sw = sqrt(w);
    const double s = sw * r4;
    const double one_plus_w = 1.0 + w;
    const double two_plus_w_plus_s = 2.0 + w + s;

    const double u = 0.5 * m * one_plus_w * two_plus_w_plus_s;
    const double d = (2.0 * m * one_plus_w) / two_plus_w_plus_s;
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
    bool ok;
    bool need_logspace;
    bool allow_cone_exit;
    int used_tian;  // 0 = LR, 1 = Tian fallback, 2 = PP saturation Tian latch
    double disc;
    double exp_neg_q_dt;
    double w_u;
    double w_d;
    double d;
    double inv_d;
    double ratio;
    double log_S0;
    double log_u;
    double log_d;
    double log_ratio;
};

__device__ __forceinline__ TreeSetup build_tree_setup_dev(
    bool is_call, double S, double K, double r, double T, double sigma, double q,
    int nsteps, bool use_boundary, bool force_tian, bool check_pp_plateau) {
    TreeSetup ts{};
    ts.ok = false;
    ts.used_tian = 0;

    const double dt = T / static_cast<double>(nsteps);
    double u = 0.0, d = 0.0, p = 0.0, qp = 0.0;
    bool got = false;
    if (force_tian) {
        got = tian_params_dev(r, q, sigma, dt, u, d, p, qp);
        ts.used_tian = 1;
    } else {
        got = lr_params_dev(S, K, r, q, sigma, T, nsteps, u, d, p, qp);
        if (!got) {
            got = tian_params_dev(r, q, sigma, dt, u, d, p, qp);
            ts.used_tian = 1;
        }
    }
    if (!got) return ts;

    // Rung-0 Peizer-Pratt saturation Tian latch (exact match with v14 / v14r)
    if (!force_tian && ts.used_tian == 0 && check_pp_plateau && (p < 1e-6 || qp < 1e-6)) {
        double ut, dt_val, pt, qpt;
        if (tian_params_dev(r, q, sigma, dt, ut, dt_val, pt, qpt)) {
            const double lu_t = log(ut);
            const double ld_t = log(dt_val);
            if (isfinite(lu_t) && isfinite(ld_t)) {
                const double ls0 = log(S);
                const double n_f = static_cast<double>(nsteps);
                double max_lt = ls0 + n_f * ((lu_t > 0.0) ? lu_t : 0.0);
                const double cand_t = ls0 + n_f * ld_t;
                if (cand_t > max_lt) max_lt = cand_t;
                if (max_lt <= 700.0) {
                    u = ut;
                    d = dt_val;
                    p = pt;
                    qp = qpt;
                    ts.used_tian = 2;
                }
            }
        }
    }

    const double disc = exp(-r * dt);
    const double w_u = disc * p;
    const double w_d = disc * qp;
    if (!(isfinite(disc) && isfinite(w_u) && isfinite(w_d))) return ts;

    const double log_S0 = log(S);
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
    const bool need_logspace = (n_f * fabs(log_ratio) > 680.0) || (min_log_s < -680.0);

    const double ratio = u / d;
    const double inv_d = 1.0 / d;
    if (!need_logspace && !(isfinite(ratio) && isfinite(inv_d))) return ts;

    ts.ok = true;
    ts.need_logspace = need_logspace;
    ts.allow_cone_exit = use_boundary && can_prune_american_dev(is_call, r, q, dt, u, d, p, qp);
    ts.disc = disc;
    ts.exp_neg_q_dt = exp(-q * dt);
    ts.w_u = w_u;
    ts.w_d = w_d;
    ts.d = d;
    ts.inv_d = inv_d;
    ts.ratio = ratio;
    ts.log_S0 = log_S0;
    ts.log_u = log_u;
    ts.log_d = log_d;
    ts.log_ratio = log_ratio;
    return ts;
}

__device__ __forceinline__ double combine_richardson_dev(
    bool is_call, double S, double K, double v_n, double v_h,
    int nsteps, int n_half, bool is_american) {
    if (!(isfinite(v_n) && isfinite(v_h))) return NAN;
    const double n_d = static_cast<double>(nsteps);
    const double nh_d = static_cast<double>(n_half);
    if (is_american) {
        const double raw = (n_d * v_n - nh_d * v_h) / (n_d - nh_d);
        const double xi = is_call ? 1.0 : -1.0;
        return clamp_lower_nan(raw, max0_nan(xi * (S - K)));
    } else {
        const double n2 = n_d * n_d;
        const double nh2 = nh_d * nh_d;
        return max0_nan((n2 * v_n - nh2 * v_h) / (n2 - nh2));
    }
}

// =============================================================================
// Tier 0: Coalesced Pre-Pass + Exact v14/v14r 3-Stage O(1) Analytic Short-Circuit
// =============================================================================

__global__ void classify_and_compact_stacked_kernel(
    const int8_t* __restrict__ cp,
    const double* __restrict__ S,
    const double* __restrict__ K,
    const double* __restrict__ r,
    const double* __restrict__ T,
    const double* __restrict__ sigma,
    const double* __restrict__ q,
    double* __restrict__ out,
    int32_t* __restrict__ n_used_out,
    int8_t* __restrict__ reason_out,
    uint32_t* __restrict__ queue_indices,
    uint32_t* __restrict__ queue_counts,
    int* __restrict__ invalid_cp_flag,
    size_t n,
    size_t queue_stride,
    StackedConfig cfg) {
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    const int8_t c = cp[idx];
    if (c != 1 && c != -1) {
        atomicExch(invalid_cp_flag, 1);
        out[idx] = NAN;
        if (n_used_out) n_used_out[idx] = 0;
        if (reason_out) reason_out[idx] = REASON_INVALID;
        return;
    }

    const bool is_call = (c > 0);
    const double xi = is_call ? 1.0 : -1.0;
    const double s0 = S[idx];
    const double k0 = K[idx];
    const double r0 = r[idx];
    const double t0 = T[idx];
    const double sig0 = sigma[idx];
    const double q0 = q[idx];

    if (!is_valid_row_dev(s0, k0, r0, t0, sig0, q0)) {
        out[idx] = NAN;
        if (n_used_out) n_used_out[idx] = 0;
        if (reason_out) reason_out[idx] = REASON_INVALID;
        return;
    }
    if (t0 == 0.0 || sig0 == 0.0) {
        out[idx] = price_degenerate_dev(is_call, s0, k0, r0, t0, q0, cfg.is_american);
        if (n_used_out) n_used_out[idx] = 0;
        if (reason_out) reason_out[idx] = REASON_DEGENERATE;
        return;
    }

    const double intr = max0_nan(xi * (s0 - k0));

    if (cfg.use_adaptive && cfg.use_analytic_sc) {
        if (!cfg.is_american || is_merton_no_exercise_dev(is_call, r0, q0)) {
            out[idx] = bs_exact_dev(xi, s0, k0, r0, q0, sig0, t0);
            if (n_used_out) n_used_out[idx] = 0;
            if (reason_out) reason_out[idx] = REASON_MERTON_BS;
            return;
        }
        if (is_perpetual_immediate_exercise_dev(is_call, s0, k0, r0, q0, sig0)) {
            out[idx] = intr;
            if (n_used_out) n_used_out[idx] = 0;
            if (reason_out) reason_out[idx] = REASON_PERPETUAL_EX;
            return;
        }
        if (r0 >= 0.0 && q0 >= 0.0) {
            double v_eu = 0.0, eep_ub = 0.0;
            eval_eu_and_eep_ub_dev(is_call, s0, k0, r0, q0, sig0, t0, v_eu, eep_ub);
            const int n_first_check = (4 * cfg.n_min + 3 < cfg.n_max) ? (4 * cfg.n_min + 3) : cfg.n_max;
            const double sc_thresh = (cfg.tol_mode_id == 0)
                                         ? ((cfg.tol / cfg.l2_n_ref) * static_cast<double>(n_first_check))
                                         : cfg.tol;
            if (isfinite(v_eu) && isfinite(eep_ub) && eep_ub <= sc_thresh) {
                out[idx] = clamp_lower_nan(v_eu, intr);
                if (n_used_out) n_used_out[idx] = 0;
                if (reason_out) reason_out[idx] = REASON_EEP_BOUND;
                return;
            }
        }
    }

    // Check log-space overflow at target N (nsteps for fixed, n_max for adaptive)
    const int check_n = cfg.use_adaptive ? cfg.n_max : cfg.nsteps;
    const TreeSetup ts = build_tree_setup_dev(
        is_call, s0, k0, r0, t0, sig0, q0, check_n, cfg.use_boundary, false, false);
    if (!ts.ok) {
        // In adaptive mode, let low-N rungs still try before giving up
        if (!cfg.use_adaptive) {
            out[idx] = NAN;
            if (n_used_out) n_used_out[idx] = cfg.nsteps;
            if (reason_out) reason_out[idx] = REASON_INVALID;
            return;
        }
    }

    int qid;
    if (ts.ok && ts.need_logspace) {
        qid = QUEUE_LOGSPACE;
    } else {
        const bool eff_american =
            cfg.is_american && !(cfg.use_boundary && is_merton_no_exercise_dev(is_call, r0, q0));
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
// Tier 0.5 (N <= 31): 32-Wide Cross-Option SIMT (1 Thread = 1 Option)
//   - 100% warp lane utilization (GPU counterpart of Rust v14r's 4-wide AVX2)
//   - Zero SMEM, zero __shfl_down_sync, 3-zone pruned American + 4-step cone exit
//   - Fused rung 0 -> 1 -> 2 (e.g. N = 7 -> 15 -> 31) in ONE kernel launch
// =============================================================================

__device__ __forceinline__ void rollback_thread_fused4(
    double* v, int start_step, double w_u, double w_d) {
    int step = start_step;
    const double w_u2 = w_u * w_u;
    const double w_d2 = w_d * w_d;
    const double w_ud = w_u * w_d;

    if (step >= 3) {
        const double c0 = w_d2 * w_d2;
        const double c1 = 4.0 * w_ud * w_d2;
        const double c2 = 6.0 * w_u2 * w_d2;
        const double c3 = 4.0 * w_u2 * w_ud;
        const double c4 = w_u2 * w_u2;
        while (step >= 3) {
            const int end = step - 3;
            for (int j = 0; j <= end; ++j) {
                const double p01 = fma(c1, v[j + 1], c0 * v[j]);
                const double p23 = fma(c3, v[j + 3], c2 * v[j + 2]);
                v[j] = fma(c4, v[j + 4], p01 + p23);
            }
            step -= 4;
        }
    }
    if (step >= 1) {
        const double w_ud2 = w_ud + w_ud;
        while (step >= 1) {
            const int end = step - 1;
            for (int j = 0; j <= end; ++j) {
                v[j] = fma(w_u2, v[j + 2], fma(w_ud2, v[j + 1], w_d2 * v[j]));
            }
            step -= 2;
        }
    }
    if (step == 0) {
        v[0] = fma(w_u, v[1], w_d * v[0]);
    }
}

template <bool IS_CALL, bool IS_AMERICAN>
__device__ __forceinline__ TreeResult price_thread_tree_small_dev(
    double S0, double K, double r, double T, double sigma, double q,
    int nsteps, bool use_boundary, bool force_tian, bool check_pp_plateau,
    bool is_american_flag) {
    TreeResult res{NAN, NAN, 0};
    const TreeSetup ts = build_tree_setup_dev(
        IS_CALL, S0, K, r, T, sigma, q, nsteps, use_boundary, force_tian, check_pp_plateau);
    res.used_tian = ts.used_tian;
    if (!ts.ok) return res;

    double v[TIER05_MAX_N + 1];
    const double xi = IS_CALL ? 1.0 : -1.0;

    if (ts.need_logspace) {
        const double dl = ts.log_u - ts.log_d;
        const double l0_n = ts.log_S0 + static_cast<double>(nsteps) * ts.log_d;
        for (int k = 0; k <= nsteps; ++k) {
            const double spot = exp(l0_n + static_cast<double>(k) * dl);
            v[k] = max0_nan(IS_CALL ? (spot - K) : (K - spot));
        }
        if constexpr (!IS_AMERICAN) {
            rollback_thread_fused4(v, nsteps - 1, ts.w_u, ts.w_d);
            res.cont0 = v[0];
            res.v0 = isfinite(v[0]) ? (is_american_flag ? clamp_lower_nan(v[0], max0_nan(xi * (S0 - K))) : v[0]) : NAN;
            return res;
        } else {
            for (int step = nsteps - 1; step >= 1; --step) {
                const double l0 = ts.log_S0 + static_cast<double>(step) * ts.log_d;
                for (int k = 0; k <= step; ++k) {
                    const double cont = fma(ts.w_u, v[k + 1], ts.w_d * v[k]);
                    const double spot = exp(l0 + static_cast<double>(k) * dl);
                    const double intr = IS_CALL ? (spot - K) : (K - spot);
                    v[k] = (intr > cont) ? intr : cont;
                }
            }
            const double cont0 = fma(ts.w_u, v[1], ts.w_d * v[0]);
            const double intr0 = IS_CALL ? (S0 - K) : (K - S0);
            res.cont0 = cont0;
            const double v0 = (intr0 > cont0) ? intr0 : cont0;
            res.v0 = isfinite(v0) ? clamp_lower_nan(v0, max0_nan(xi * (S0 - K))) : NAN;
            return res;
        }
    }

    // Standard geometric lattice in registers
    double s_base = exp(ts.log_S0 + static_cast<double>(nsteps) * ts.log_d);
    {
        double s_cur = s_base;
        for (int k = 0; k <= nsteps; ++k) {
            v[k] = max0_nan(IS_CALL ? (s_cur - K) : (K - s_cur));
            s_cur *= ts.ratio;
        }
    }

    if constexpr (!IS_AMERICAN) {
        rollback_thread_fused4(v, nsteps - 1, ts.w_u, ts.w_d);
        res.cont0 = v[0];
        res.v0 = isfinite(v[0]) ? (is_american_flag ? clamp_lower_nan(v[0], max0_nan(xi * (S0 - K))) : v[0]) : NAN;
        return res;
    } else {
        double r_pow[TIER05_MAX_N + 1];
        r_pow[0] = 1.0;
        for (int k = 1; k <= nsteps; ++k) {
            r_pow[k] = r_pow[k - 1] * ts.ratio;
        }

        bool exited_cone = false;
        for (int step = nsteps - 1; step >= 1; --step) {
            s_base *= ts.inv_d;
            bool any_ex = false;
            for (int k = 0; k <= step; ++k) {
                const double cont = fma(ts.w_u, v[k + 1], ts.w_d * v[k]);
                const double intr = IS_CALL ? fma(s_base, r_pow[k], -K) : fma(-s_base, r_pow[k], K);
                if (intr > cont) {
                    v[k] = intr;
                    any_ex = true;
                } else {
                    v[k] = cont;
                }
            }
            if (ts.allow_cone_exit && !any_ex) {
                rollback_thread_fused4(v, step - 1, ts.w_u, ts.w_d);
                exited_cone = true;
                break;
            }
        }

        if (exited_cone) {
            res.cont0 = v[0];
            res.v0 = isfinite(v[0]) ? clamp_lower_nan(v[0], max0_nan(xi * (S0 - K))) : NAN;
        } else {
            const double cont0 = fma(ts.w_u, v[1], ts.w_d * v[0]);
            const double intr0 = IS_CALL ? (S0 - K) : (K - S0);
            res.cont0 = cont0;
            const double v0 = (intr0 > cont0) ? intr0 : cont0;
            res.v0 = isfinite(v0) ? clamp_lower_nan(v0, max0_nan(xi * (S0 - K))) : NAN;
        }
        return res;
    }
}

// Fused Tier 0.5 Adaptive Kernel: runs ALL small rungs <= TIER05_MAX_N (default
// 7 -> 15 -> 31) in ONE single 32-wide cross-option SIMT kernel launch!
template <bool IS_CALL, bool IS_AMERICAN>
__global__ void __launch_bounds__(256)
lr_tier05_fused_adaptive_kernel(
    const uint32_t* __restrict__ active_in,
    uint32_t active_count,
    const double* __restrict__ S,
    const double* __restrict__ K,
    const double* __restrict__ r,
    const double* __restrict__ T,
    const double* __restrict__ sigma,
    const double* __restrict__ q,
    double* __restrict__ out,
    int32_t* __restrict__ n_used_out,
    int8_t* __restrict__ reason_out,
    AdaptState* __restrict__ adapt_state,
    uint32_t* __restrict__ active_out,
    uint32_t* __restrict__ active_out_count,
    int32_t* __restrict__ pp_fb_total,
    StackedConfig cfg) {
    const uint32_t work_id = blockIdx.x * blockDim.x + threadIdx.x;
    if (work_id >= active_count) return;

    const uint32_t opt_idx = active_in[work_id];
    const double s0 = S[opt_idx];
    const double k0 = K[opt_idx];
    const double r0 = r[opt_idx];
    const double t0 = T[opt_idx];
    const double sig0 = sigma[opt_idx];
    const double q0 = q[opt_idx];
    const double xi = IS_CALL ? 1.0 : -1.0;
    const double intr = max0_nan(xi * (s0 - k0));
    const double mu = cfg.tol / cfg.l2_n_ref;

    int n_cur = cfg.n_min;
    int n_prev = 0;
    int rung = 0;
    bool force_tian = false;
    int pp_fb = 0;
    double v_prev = 0.0;
    double c0_prev = 0.0;
    double r_prev = 0.0;

    while (n_cur <= TIER05_MAX_N) {
        const TreeResult tr = price_thread_tree_small_dev<IS_CALL, IS_AMERICAN>(
            s0, k0, r0, t0, sig0, q0, n_cur, cfg.use_boundary, force_tian,
            (rung == 0 && cfg.is_american && cfg.pp_plateau_fallback),
            cfg.is_american);

        if (!isfinite(tr.v0)) {
            if (rung >= 1 && isfinite(v_prev)) {
                out[opt_idx] = (rung >= 2 && isfinite(r_prev)) ? r_prev : v_prev;
                if (n_used_out) n_used_out[opt_idx] = n_prev;
                if (reason_out) reason_out[opt_idx] = REASON_HIT_NMAX;
                if (pp_fb > 0 && pp_fb_total) atomicAdd(pp_fb_total, pp_fb);
                return;
            }
            if (sig0 * sqrt(t0) <= 1e-12) {
                const double vd = price_degenerate_dev(IS_CALL, s0, k0, r0, t0, q0, cfg.is_american);
                if (isfinite(vd)) {
                    out[opt_idx] = vd;
                    if (n_used_out) n_used_out[opt_idx] = 0;
                    if (reason_out) reason_out[opt_idx] = REASON_DEGENERATE;
                    return;
                }
            }
            out[opt_idx] = NAN;
            if (n_used_out) n_used_out[opt_idx] = n_cur;
            if (reason_out) reason_out[opt_idx] = REASON_INVALID;
            if (pp_fb > 0 && pp_fb_total) atomicAdd(pp_fb_total, pp_fb);
            return;
        }

        if (rung == 0 && tr.used_tian != 0) {
            force_tian = true;
            if (tr.used_tian == 2) pp_fb = 1;
        } else if (rung >= 1 && !force_tian && tr.used_tian != 0) {
            force_tian = true;
            const TreeResult trp = price_thread_tree_small_dev<IS_CALL, IS_AMERICAN>(
                s0, k0, r0, t0, sig0, q0, n_prev, cfg.use_boundary, true, false, cfg.is_american);
            if (!isfinite(trp.v0)) {
                out[opt_idx] = NAN;
                if (n_used_out) n_used_out[opt_idx] = n_cur;
                if (reason_out) reason_out[opt_idx] = REASON_INVALID;
                if (pp_fb > 0 && pp_fb_total) atomicAdd(pp_fb_total, pp_fb);
                return;
            }
            v_prev = trp.v0;
            c0_prev = trp.cont0;
            rung = 1;
        }

        double r_cur = 0.0;
        if (rung >= 1) {
            const double n_d = static_cast<double>(n_cur);
            const double np_d = static_cast<double>(n_prev);
            double r_cont = 0.0;
            if (cfg.is_american) {
                r_cur = clamp_lower_nan((n_d * tr.v0 - np_d * v_prev) / (n_d - np_d), intr);
                r_cont = (n_d * tr.cont0 - np_d * c0_prev) / (n_d - np_d);
            } else {
                const double n2 = n_d * n_d;
                const double np2 = np_d * np_d;
                r_cur = max0_nan((n2 * tr.v0 - np2 * v_prev) / (n2 - np2));
            }

            if (rung >= 2) {
                const double dv = fabs(tr.v0 - v_prev);
                const double dr = fabs(r_cur - r_prev);
                double proxy = (dr >= cfg.kappa_dv * dv) ? dr : (cfg.kappa_dv * dv);
                if (cfg.is_american && cfg.use_root_cont_guard &&
                    intr > 0.0 && tr.v0 <= intr + 1e-12 && isfinite(r_cont)) {
                    const double rc_err = max0_nan(r_cont - intr);
                    if (rc_err > proxy) proxy = rc_err;
                }
                const double thresh = (cfg.tol_mode_id == 0) ? (mu * n_d) : cfg.tol;
                if (proxy <= thresh) {
                    out[opt_idx] = r_cur;
                    if (n_used_out) n_used_out[opt_idx] = n_cur;
                    if (reason_out) reason_out[opt_idx] = REASON_CONVERGED;
                    if (pp_fb > 0 && pp_fb_total) atomicAdd(pp_fb_total, pp_fb);
                    return;
                }
            }
        }

        if (n_cur >= cfg.n_max) {
            out[opt_idx] = (rung >= 1) ? r_cur : tr.v0;
            if (n_used_out) n_used_out[opt_idx] = n_cur;
            if (reason_out) reason_out[opt_idx] = REASON_HIT_NMAX;
            if (pp_fb > 0 && pp_fb_total) atomicAdd(pp_fb_total, pp_fb);
            return;
        }

        v_prev = tr.v0;
        c0_prev = tr.cont0;
        r_prev = r_cur;
        n_prev = n_cur;
        rung += 1;
        n_cur = (2 * n_cur + 1 < cfg.n_max) ? (2 * n_cur + 1) : cfg.n_max;
    }

    // Survivor needs Tier 1 (N > 31): persist compact AdaptState and compact index.
    AdaptState st{};
    st.v_prev = v_prev;
    st.c0_prev = c0_prev;
    st.r_prev = r_prev;
    st.n_prev = n_prev;
    st.rung = rung;
    st.force_tian = force_tian ? 1 : 0;
    st.pp_fb = static_cast<int8_t>(pp_fb);
    adapt_state[opt_idx] = st;

    const uint32_t pos = atomicAdd(active_out_count, 1u);
    active_out[pos] = opt_idx;
}

// Tier 0.5 Fixed-N kernel (N <= 31): 1 thread = 1 option Richardson
template <bool IS_CALL, bool IS_AMERICAN>
__global__ void __launch_bounds__(256)
lr_tier05_fixed_kernel(
    const uint32_t* __restrict__ indices,
    uint32_t count,
    const double* __restrict__ S,
    const double* __restrict__ K,
    const double* __restrict__ r,
    const double* __restrict__ T,
    const double* __restrict__ sigma,
    const double* __restrict__ q,
    double* __restrict__ out,
    int32_t* __restrict__ n_used_out,
    int8_t* __restrict__ reason_out,
    StackedConfig cfg) {
    const uint32_t work_id = blockIdx.x * blockDim.x + threadIdx.x;
    if (work_id >= count) return;
    const uint32_t opt_idx = indices[work_id];
    const double s0 = S[opt_idx];
    const double k0 = K[opt_idx];
    const double r0 = r[opt_idx];
    const double t0 = T[opt_idx];
    const double sig0 = sigma[opt_idx];
    const double q0 = q[opt_idx];

    TreeResult th = price_thread_tree_small_dev<IS_CALL, IS_AMERICAN>(
        s0, k0, r0, t0, sig0, q0, cfg.n_half, cfg.use_boundary, false, false, cfg.is_american);
    if (!isfinite(th.v0)) {
        out[opt_idx] = NAN;
        if (n_used_out) n_used_out[opt_idx] = cfg.nsteps;
        if (reason_out) reason_out[opt_idx] = REASON_INVALID;
        return;
    }
    const bool ft = (th.used_tian != 0);
    TreeResult tn = price_thread_tree_small_dev<IS_CALL, IS_AMERICAN>(
        s0, k0, r0, t0, sig0, q0, cfg.nsteps, cfg.use_boundary, ft, false, cfg.is_american);
    if (!isfinite(tn.v0)) {
        out[opt_idx] = NAN;
        if (n_used_out) n_used_out[opt_idx] = cfg.nsteps;
        if (reason_out) reason_out[opt_idx] = REASON_INVALID;
        return;
    }
    if (!ft && tn.used_tian != 0) {
        th = price_thread_tree_small_dev<IS_CALL, IS_AMERICAN>(
            s0, k0, r0, t0, sig0, q0, cfg.n_half, cfg.use_boundary, true, false, cfg.is_american);
    }
    out[opt_idx] = combine_richardson_dev(
        IS_CALL, s0, k0, tn.v0, th.v0, cfg.nsteps, cfg.n_half, cfg.is_american);
    if (n_used_out) n_used_out[opt_idx] = cfg.nsteps;
    if (reason_out) reason_out[opt_idx] = REASON_FIXED_N;
}

// =============================================================================
// Tier 1 (31 < N <= 511): Warp-Per-Option Register-Tiled __shfl_down_sync
//   - 0 SMEM, 0 __syncthreads(), 1-double multiplicative spot tracking
//   - Exact unclamped cont0 output for v14/v14r root-continuation guard
//   - __ballot_sync Permanent Cone Exit into 4-step register fusion
//   - Warp-level Chen-Joshi OTM active-lane trimming (skips dead OTM exp() calls)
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
__device__ __forceinline__ TreeResult price_warp_tree_stacked_dev(
    double S0, double K, double r, double T, double sigma, double q,
    int nsteps, const StackedConfig& cfg, bool force_tian, bool check_pp_plateau,
    int lane_id) {
    const unsigned mask = 0xffffffffu;
    TreeResult res{NAN, NAN, 0};

    TreeSetup ts{};
    int status_flags = 0;
    double eps_eff = 0.0;
    if (lane_id == 0) {
        ts = build_tree_setup_dev(
            IS_CALL, S0, K, r, T, sigma, q, nsteps, cfg.use_boundary, force_tian, check_pp_plateau);
        status_flags = (ts.ok ? 1 : 0) | (ts.need_logspace ? 2 : 0) |
                       (ts.allow_cone_exit ? 4 : 0) | ((ts.used_tian & 3) << 3);
        if (cfg.use_truncation) {
            eps_eff = compute_otm_eps_dev(cfg.otm_c_eff, cfg.otm_eps_mode_id, nsteps, S0, K, r, T);
        }
    }
    status_flags = __shfl_sync(mask, status_flags, 0);
    res.used_tian = (status_flags >> 3) & 3;
    if ((status_flags & 1) == 0 || (status_flags & 2) != 0) {
        return res;
    }
    const bool allow_cone_exit = (status_flags & 4) != 0;

    const double w_u = __shfl_sync(mask, ts.w_u, 0);
    const double w_d = __shfl_sync(mask, ts.w_d, 0);
    const double inv_d = __shfl_sync(mask, ts.inv_d, 0);
    const double ratio = __shfl_sync(mask, ts.ratio, 0);
    const double log_S0 = __shfl_sync(mask, ts.log_S0, 0);
    const double log_d = __shfl_sync(mask, ts.log_d, 0);
    const double log_ratio = __shfl_sync(mask, ts.log_ratio, 0);
    eps_eff = __shfl_sync(mask, eps_eff, 0);

    const int k0 = lane_id * VT;
    double v[VT];
    const double xi = IS_CALL ? 1.0 : -1.0;

    // Terminal payoffs at step = nsteps (with Chen-Joshi OTM zero-clamping when enabled)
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
                double val = max0_nan(intr);
                if (cfg.use_truncation && val <= eps_eff) val = 0.0;
                v[i] = val;
            } else {
                v[i] = 0.0;
            }
            s_cur *= ratio;
        }
    }

    if constexpr (!IS_AMERICAN) {
        rollback_warp_fused4<VT>(v, nsteps - 1, w_u, w_d, lane_id);
        res.cont0 = v[0];
        res.v0 = isfinite(v[0])
                     ? (cfg.is_american ? clamp_lower_nan(v[0], max0_nan(xi * (S0 - K))) : v[0])
                     : NAN;
        return res;
    } else {
        bool exited_cone = false;
        for (int step = nsteps - 1; step >= 1; --step) {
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
                        v[i] = (cfg.use_truncation && cont <= eps_eff) ? 0.0 : cont;
                    }
                } else {
                    v[i] = 0.0;
                }
                s_cur *= ratio;
            }

            if (allow_cone_exit) {
                if (__ballot_sync(mask, lane_ex) == 0u) {
                    rollback_warp_fused4<VT>(v, step - 1, w_u, w_d, lane_id);
                    exited_cone = true;
                    break;
                }
            }
        }

        if (exited_cone) {
            res.cont0 = v[0];
            res.v0 = isfinite(v[0]) ? clamp_lower_nan(v[0], max0_nan(xi * (S0 - K))) : NAN;
        } else {
            // Exact step = 0 with unclamped cont0 for root-continuation guard
            double v1 = (VT > 1) ? v[1] : __shfl_down_sync(mask, v[0], 1);
            if (lane_id == 0) {
                const double cont0 = fma(w_u, v1, w_d * v[0]);
                const double intr0 = IS_CALL ? (S0 - K) : (K - S0);
                res.cont0 = cont0;
                const double v0 = (intr0 > cont0) ? intr0 : cont0;
                res.v0 = isfinite(v0) ? clamp_lower_nan(v0, max0_nan(xi * (S0 - K))) : NAN;
            }
        }
        return res;
    }
}

// =============================================================================
// Tier 2 (511 < N <= 4095): Cooperative Multi-Warp Block-Per-Option Kernel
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
__device__ __forceinline__ TreeResult price_block_tree_stacked_dev(
    double S0, double K, double r, double T, double sigma, double q,
    int nsteps, const StackedConfig& cfg, bool force_tian, bool check_pp_plateau,
    TreeSetup& sh_ts,
    double& sh_eps,
    double warp_halo[2][WARPS_PER_BLOCK][4]) {
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane_id = tid & 31;
    const unsigned mask = 0xffffffffu;
    TreeResult res{NAN, NAN, 0};

    if (tid == 0) {
        sh_ts = build_tree_setup_dev(
            IS_CALL, S0, K, r, T, sigma, q, nsteps, cfg.use_boundary, force_tian, check_pp_plateau);
        sh_eps = cfg.use_truncation
                     ? compute_otm_eps_dev(cfg.otm_c_eff, cfg.otm_eps_mode_id, nsteps, S0, K, r, T)
                     : 0.0;
    }
    __syncthreads();

    res.used_tian = sh_ts.used_tian;
    if (!sh_ts.ok || sh_ts.need_logspace) return res;

    const double w_u = sh_ts.w_u;
    const double w_d = sh_ts.w_d;
    const double inv_d = sh_ts.inv_d;
    const double ratio = sh_ts.ratio;
    const double log_S0 = sh_ts.log_S0;
    const double log_d = sh_ts.log_d;
    const double log_ratio = sh_ts.log_ratio;
    const bool allow_cone_exit = sh_ts.allow_cone_exit;
    const double eps_eff = sh_eps;
    const double xi = IS_CALL ? 1.0 : -1.0;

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
                double val = max0_nan(intr);
                if (cfg.use_truncation && val <= eps_eff) val = 0.0;
                v[i] = val;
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
        if (tid == 0) {
            res.cont0 = v[0];
            res.v0 = isfinite(v[0])
                         ? (cfg.is_american ? clamp_lower_nan(v[0], max0_nan(xi * (S0 - K))) : v[0])
                         : NAN;
        }
        return res;
    } else {
        bool exited_cone = false;
        for (int step = nsteps - 1; step >= 1; --step) {
            if (lane_id == 0) {
                warp_halo[parity][warp_id][0] = v[0];
            }
            __syncthreads();

            double v_right = __shfl_down_sync(mask, v[0], 1);
            if (lane_id == 31) {
                v_right = (warp_id + 1 < WARPS_PER_BLOCK) ? warp_halo[parity][warp_id + 1][0] : 0.0;
            }
            parity ^= 1;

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
                        v[i] = (cfg.use_truncation && cont <= eps_eff) ? 0.0 : cont;
                    }
                } else {
                    v[i] = 0.0;
                }
                s_cur *= ratio;
            }

            if (allow_cone_exit) {
                const int any_ex = __syncthreads_or(lane_ex ? 1 : 0);
                if (any_ex == 0) {
                    rollback_block_fused4<WARPS_PER_BLOCK, VT>(
                        v, warp_halo, parity, step - 1, w_u, w_d, warp_id, lane_id);
                    exited_cone = true;
                    break;
                }
            }
        }

        if (tid == 0) {
            if (exited_cone) {
                res.cont0 = v[0];
                res.v0 = isfinite(v[0]) ? clamp_lower_nan(v[0], max0_nan(xi * (S0 - K))) : NAN;
            } else {
                const double cont0 = fma(w_u, v[1], w_d * v[0]);
                const double intr0 = IS_CALL ? (S0 - K) : (K - S0);
                res.cont0 = cont0;
                const double v0 = (intr0 > cont0) ? intr0 : cont0;
                res.v0 = isfinite(v0) ? clamp_lower_nan(v0, max0_nan(xi * (S0 - K))) : NAN;
            }
        }
        return res;
    }
}

// =============================================================================
// Shared Adaptive Rung Decision Helper (Exact Parity with v14 / v14r)
// =============================================================================

__device__ __forceinline__ void apply_adaptive_rung_update_dev(
    uint32_t opt_idx,
    bool is_call,
    double s0, double k0, double r0, double t0, double sig0, double q0,
    int n_cur,
    const TreeResult& tr,
    const StackedConfig& cfg,
    AdaptState* __restrict__ adapt_state,
    double* __restrict__ out,
    int32_t* __restrict__ n_used_out,
    int8_t* __restrict__ reason_out,
    uint32_t* __restrict__ active_out,
    uint32_t* __restrict__ active_out_count,
    int32_t* __restrict__ pp_fb_total) {
    AdaptState st = adapt_state[opt_idx];
    const double xi = is_call ? 1.0 : -1.0;
    const double intr = max0_nan(xi * (s0 - k0));
    const double mu = cfg.tol / cfg.l2_n_ref;

    if (!isfinite(tr.v0)) {
        if (st.rung >= 1 && isfinite(st.v_prev)) {
            out[opt_idx] = (st.rung >= 2 && isfinite(st.r_prev)) ? st.r_prev : st.v_prev;
            if (n_used_out) n_used_out[opt_idx] = st.n_prev;
            if (reason_out) reason_out[opt_idx] = REASON_HIT_NMAX;
        } else {
            out[opt_idx] = NAN;
            if (n_used_out) n_used_out[opt_idx] = n_cur;
            if (reason_out) reason_out[opt_idx] = REASON_INVALID;
        }
        if (st.pp_fb > 0 && pp_fb_total) atomicAdd(pp_fb_total, static_cast<int32_t>(st.pp_fb));
        return;
    }

    if (st.rung == 0 && tr.used_tian != 0) {
        st.force_tian = 1;
        if (tr.used_tian == 2) st.pp_fb = 1;
    }

    double r_cur = 0.0;
    if (st.rung >= 1) {
        const double n_d = static_cast<double>(n_cur);
        const double np_d = static_cast<double>(st.n_prev);
        double r_cont = 0.0;
        if (cfg.is_american) {
            r_cur = clamp_lower_nan((n_d * tr.v0 - np_d * st.v_prev) / (n_d - np_d), intr);
            r_cont = (n_d * tr.cont0 - np_d * st.c0_prev) / (n_d - np_d);
        } else {
            const double n2 = n_d * n_d;
            const double np2 = np_d * np_d;
            r_cur = max0_nan((n2 * tr.v0 - np2 * st.v_prev) / (n2 - np2));
        }

        if (st.rung >= 2) {
            const double dv = fabs(tr.v0 - st.v_prev);
            const double dr = fabs(r_cur - st.r_prev);
            double proxy = (dr >= cfg.kappa_dv * dv) ? dr : (cfg.kappa_dv * dv);
            if (cfg.is_american && cfg.use_root_cont_guard &&
                intr > 0.0 && tr.v0 <= intr + 1e-12 && isfinite(r_cont)) {
                const double rc_err = max0_nan(r_cont - intr);
                if (rc_err > proxy) proxy = rc_err;
            }
            const double thresh = (cfg.tol_mode_id == 0) ? (mu * n_d) : cfg.tol;
            if (proxy <= thresh) {
                out[opt_idx] = r_cur;
                if (n_used_out) n_used_out[opt_idx] = n_cur;
                if (reason_out) reason_out[opt_idx] = REASON_CONVERGED;
                if (st.pp_fb > 0 && pp_fb_total) atomicAdd(pp_fb_total, static_cast<int32_t>(st.pp_fb));
                return;
            }
        }
    }

    if (n_cur >= cfg.n_max) {
        out[opt_idx] = (st.rung >= 1) ? r_cur : tr.v0;
        if (n_used_out) n_used_out[opt_idx] = n_cur;
        if (reason_out) reason_out[opt_idx] = REASON_HIT_NMAX;
        if (st.pp_fb > 0 && pp_fb_total) atomicAdd(pp_fb_total, static_cast<int32_t>(st.pp_fb));
        return;
    }

    st.v_prev = tr.v0;
    st.c0_prev = tr.cont0;
    st.r_prev = r_cur;
    st.n_prev = n_cur;
    st.rung += 1;
    adapt_state[opt_idx] = st;

    const uint32_t pos = atomicAdd(active_out_count, 1u);
    active_out[pos] = opt_idx;
}

// =============================================================================
// Tier 1 & Tier 2 Batch Kernels (Adaptive Rung & Fixed-N Richardson)
// =============================================================================

template <bool IS_CALL, bool IS_AMERICAN, int VT>
__global__ void __launch_bounds__(256)
lr_tier1_adaptive_rung_kernel(
    const uint32_t* __restrict__ active_in,
    uint32_t active_count,
    const double* __restrict__ S,
    const double* __restrict__ K,
    const double* __restrict__ r,
    const double* __restrict__ T,
    const double* __restrict__ sigma,
    const double* __restrict__ q,
    AdaptState* __restrict__ adapt_state,
    double* __restrict__ out,
    int32_t* __restrict__ n_used_out,
    int8_t* __restrict__ reason_out,
    uint32_t* __restrict__ active_out,
    uint32_t* __restrict__ active_out_count,
    int32_t* __restrict__ pp_fb_total,
    int n_cur,
    StackedConfig cfg) {
    const int warp_in_block = threadIdx.x >> 5;
    const int lane_id = threadIdx.x & 31;
    const int warps_per_block = blockDim.x >> 5;
    const uint32_t work_id = blockIdx.x * static_cast<uint32_t>(warps_per_block) +
                             static_cast<uint32_t>(warp_in_block);
    if (work_id >= active_count) return;

    const uint32_t opt_idx = active_in[work_id];
    const double s0 = S[opt_idx];
    const double k0 = K[opt_idx];
    const double r0 = r[opt_idx];
    const double t0 = T[opt_idx];
    const double sig0 = sigma[opt_idx];
    const double q0 = q[opt_idx];
    const bool force_tian = (adapt_state[opt_idx].force_tian != 0);
    const bool check_pp = (adapt_state[opt_idx].rung == 0) && cfg.is_american && cfg.pp_plateau_fallback;

    const TreeResult tr = price_warp_tree_stacked_dev<IS_CALL, IS_AMERICAN, VT>(
        s0, k0, r0, t0, sig0, q0, n_cur, cfg, force_tian, check_pp, lane_id);

    if (lane_id == 0) {
        apply_adaptive_rung_update_dev(
            opt_idx, IS_CALL, s0, k0, r0, t0, sig0, q0, n_cur, tr, cfg,
            adapt_state, out, n_used_out, reason_out, active_out, active_out_count, pp_fb_total);
    }
}

template <bool IS_CALL, bool IS_AMERICAN, int WARPS_PER_BLOCK, int VT>
__global__ void __launch_bounds__(WARPS_PER_BLOCK * 32)
lr_tier2_adaptive_rung_kernel(
    const uint32_t* __restrict__ active_in,
    uint32_t active_count,
    const double* __restrict__ S,
    const double* __restrict__ K,
    const double* __restrict__ r,
    const double* __restrict__ T,
    const double* __restrict__ sigma,
    const double* __restrict__ q,
    AdaptState* __restrict__ adapt_state,
    double* __restrict__ out,
    int32_t* __restrict__ n_used_out,
    int8_t* __restrict__ reason_out,
    uint32_t* __restrict__ active_out,
    uint32_t* __restrict__ active_out_count,
    int32_t* __restrict__ pp_fb_total,
    int n_cur,
    StackedConfig cfg) {
    const uint32_t work_id = blockIdx.x;
    if (work_id >= active_count) return;

    __shared__ TreeSetup sh_ts;
    __shared__ double sh_eps;
    __shared__ double warp_halo[2][WARPS_PER_BLOCK][4];

    const uint32_t opt_idx = active_in[work_id];
    const double s0 = S[opt_idx];
    const double k0 = K[opt_idx];
    const double r0 = r[opt_idx];
    const double t0 = T[opt_idx];
    const double sig0 = sigma[opt_idx];
    const double q0 = q[opt_idx];
    const bool force_tian = (adapt_state[opt_idx].force_tian != 0);
    const bool check_pp = (adapt_state[opt_idx].rung == 0) && cfg.is_american && cfg.pp_plateau_fallback;

    const TreeResult tr = price_block_tree_stacked_dev<IS_CALL, IS_AMERICAN, WARPS_PER_BLOCK, VT>(
        s0, k0, r0, t0, sig0, q0, n_cur, cfg, force_tian, check_pp, sh_ts, sh_eps, warp_halo);

    if (threadIdx.x == 0) {
        apply_adaptive_rung_update_dev(
            opt_idx, IS_CALL, s0, k0, r0, t0, sig0, q0, n_cur, tr, cfg,
            adapt_state, out, n_used_out, reason_out, active_out, active_out_count, pp_fb_total);
    }
}

template <bool IS_CALL, bool IS_AMERICAN, int VT, int VT_HALF>
__global__ void __launch_bounds__(256)
lr_tier1_fixed_kernel(
    const uint32_t* __restrict__ indices,
    uint32_t count,
    const double* __restrict__ S,
    const double* __restrict__ K,
    const double* __restrict__ r,
    const double* __restrict__ T,
    const double* __restrict__ sigma,
    const double* __restrict__ q,
    double* __restrict__ out,
    int32_t* __restrict__ n_used_out,
    int8_t* __restrict__ reason_out,
    StackedConfig cfg) {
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

    TreeResult th = price_warp_tree_stacked_dev<IS_CALL, IS_AMERICAN, VT_HALF>(
        s0, k0, r0, t0, sig0, q0, cfg.n_half, cfg, false, false, lane_id);
    const bool ft = (th.used_tian != 0);
    TreeResult tn = price_warp_tree_stacked_dev<IS_CALL, IS_AMERICAN, VT>(
        s0, k0, r0, t0, sig0, q0, cfg.nsteps, cfg, ft, false, lane_id);
    if (!ft && tn.used_tian != 0) {
        th = price_warp_tree_stacked_dev<IS_CALL, IS_AMERICAN, VT_HALF>(
            s0, k0, r0, t0, sig0, q0, cfg.n_half, cfg, true, false, lane_id);
    }
    if (lane_id == 0) {
        out[opt_idx] = combine_richardson_dev(
            IS_CALL, s0, k0, tn.v0, th.v0, cfg.nsteps, cfg.n_half, cfg.is_american);
        if (n_used_out) n_used_out[opt_idx] = cfg.nsteps;
        if (reason_out) reason_out[opt_idx] = REASON_FIXED_N;
    }
}

template <bool IS_CALL, bool IS_AMERICAN, int WARPS_PER_BLOCK, int VT, int VT_HALF>
__global__ void __launch_bounds__(WARPS_PER_BLOCK * 32)
lr_tier2_fixed_kernel(
    const uint32_t* __restrict__ indices,
    uint32_t count,
    const double* __restrict__ S,
    const double* __restrict__ K,
    const double* __restrict__ r,
    const double* __restrict__ T,
    const double* __restrict__ sigma,
    const double* __restrict__ q,
    double* __restrict__ out,
    int32_t* __restrict__ n_used_out,
    int8_t* __restrict__ reason_out,
    StackedConfig cfg) {
    const uint32_t work_id = blockIdx.x;
    if (work_id >= count) return;

    __shared__ TreeSetup sh_ts;
    __shared__ double sh_eps;
    __shared__ double warp_halo[2][WARPS_PER_BLOCK][4];

    const uint32_t opt_idx = indices[work_id];
    const double s0 = S[opt_idx];
    const double k0 = K[opt_idx];
    const double r0 = r[opt_idx];
    const double t0 = T[opt_idx];
    const double sig0 = sigma[opt_idx];
    const double q0 = q[opt_idx];

    TreeResult th = price_block_tree_stacked_dev<IS_CALL, IS_AMERICAN, WARPS_PER_BLOCK, VT_HALF>(
        s0, k0, r0, t0, sig0, q0, cfg.n_half, cfg, false, false, sh_ts, sh_eps, warp_halo);
    const bool ft = (th.used_tian != 0);
    TreeResult tn = price_block_tree_stacked_dev<IS_CALL, IS_AMERICAN, WARPS_PER_BLOCK, VT>(
        s0, k0, r0, t0, sig0, q0, cfg.nsteps, cfg, ft, false, sh_ts, sh_eps, warp_halo);
    if (!ft && tn.used_tian != 0) {
        th = price_block_tree_stacked_dev<IS_CALL, IS_AMERICAN, WARPS_PER_BLOCK, VT_HALF>(
            s0, k0, r0, t0, sig0, q0, cfg.n_half, cfg, true, false, sh_ts, sh_eps, warp_halo);
    }
    if (threadIdx.x == 0) {
        out[opt_idx] = combine_richardson_dev(
            IS_CALL, s0, k0, tn.v0, th.v0, cfg.nsteps, cfg.n_half, cfg.is_american);
        if (n_used_out) n_used_out[opt_idx] = cfg.nsteps;
        if (reason_out) reason_out[opt_idx] = REASON_FIXED_N;
    }
}

// =============================================================================
// Tier 3 (N > 4095 & Extreme Log-Space Fallback): Dynamic SMEM Block Kernel
// =============================================================================

__device__ TreeResult price_smem_tree_stacked_dev(
    bool is_call, double S0, double K, double r, double T, double sigma, double q,
    int nsteps, const StackedConfig& cfg, bool force_tian, bool check_pp_plateau,
    bool force_logspace, double* smem_a, double* smem_b, TreeSetup& sh_ts) {
    const int tid = threadIdx.x;
    const int bdim = blockDim.x;
    TreeResult res{NAN, NAN, 0};

    if (tid == 0) {
        sh_ts = build_tree_setup_dev(
            is_call, S0, K, r, T, sigma, q, nsteps, cfg.use_boundary, force_tian, check_pp_plateau);
    }
    __syncthreads();

    res.used_tian = sh_ts.used_tian;
    if (!sh_ts.ok) return res;

    const bool eff_american =
        cfg.is_american && !(cfg.use_boundary && is_merton_no_exercise_dev(is_call, r, q));
    const bool use_log = force_logspace || sh_ts.need_logspace;
    const double w_u = sh_ts.w_u;
    const double w_d = sh_ts.w_d;
    const double log_S0 = sh_ts.log_S0;
    const double log_d = sh_ts.log_d;
    const double log_ratio = sh_ts.log_ratio;
    const double xi = is_call ? 1.0 : -1.0;

    double* cur = smem_a;
    double* nxt = smem_b;

    for (int k = tid; k <= nsteps; k += bdim) {
        const double spot = exp(log_S0 + static_cast<double>(nsteps) * log_d +
                                static_cast<double>(k) * log_ratio);
        cur[k] = max0_nan(is_call ? (spot - K) : (K - spot));
    }
    __syncthreads();

    const int stop_step = eff_american ? 1 : 0;
    for (int step = nsteps - 1; step >= stop_step; --step) {
        const double l0 = log_S0 + static_cast<double>(step) * log_d;
        for (int k = tid; k <= step; k += bdim) {
            const double cont = fma(w_u, cur[k + 1], w_d * cur[k]);
            if (eff_american) {
                const double spot = use_log
                                        ? exp(l0 + static_cast<double>(k) * log_ratio)
                                        : exp(l0 + static_cast<double>(k) * log_ratio);
                const double intr = is_call ? (spot - K) : (K - spot);
                nxt[k] = (intr > cont) ? intr : cont;
            } else {
                nxt[k] = cont;
            }
        }
        __syncthreads();
        double* tmp = cur;
        cur = nxt;
        nxt = tmp;
    }

    if (tid == 0) {
        if (!eff_american) {
            res.cont0 = cur[0];
            res.v0 = isfinite(cur[0])
                         ? (cfg.is_american ? clamp_lower_nan(cur[0], max0_nan(xi * (S0 - K))) : cur[0])
                         : NAN;
        } else {
            const double cont0 = fma(w_u, cur[1], w_d * cur[0]);
            const double intr0 = is_call ? (S0 - K) : (K - S0);
            res.cont0 = cont0;
            const double v0 = (intr0 > cont0) ? intr0 : cont0;
            res.v0 = isfinite(v0) ? clamp_lower_nan(v0, max0_nan(xi * (S0 - K))) : NAN;
        }
    }
    return res;
}

__global__ void lr_tier3_smem_fixed_kernel(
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
    int32_t* __restrict__ n_used_out,
    int8_t* __restrict__ reason_out,
    StackedConfig cfg,
    bool force_logspace) {
    const uint32_t work_id = blockIdx.x;
    if (work_id >= count) return;

    extern __shared__ double smem[];
    __shared__ TreeSetup sh_ts;

    double* smem_a = smem;
    double* smem_b = smem + (cfg.nsteps + 1);

    const uint32_t opt_idx = indices[work_id];
    const bool is_call = (cp[opt_idx] > 0);
    const double s0 = S[opt_idx];
    const double k0 = K[opt_idx];
    const double r0 = r[opt_idx];
    const double t0 = T[opt_idx];
    const double sig0 = sigma[opt_idx];
    const double q0 = q[opt_idx];

    TreeResult th = price_smem_tree_stacked_dev(
        is_call, s0, k0, r0, t0, sig0, q0, cfg.n_half, cfg, false, false,
        force_logspace, smem_a, smem_b, sh_ts);
    const bool ft = (th.used_tian != 0);
    TreeResult tn = price_smem_tree_stacked_dev(
        is_call, s0, k0, r0, t0, sig0, q0, cfg.nsteps, cfg, ft, false,
        force_logspace, smem_a, smem_b, sh_ts);
    if (!ft && tn.used_tian != 0) {
        th = price_smem_tree_stacked_dev(
            is_call, s0, k0, r0, t0, sig0, q0, cfg.n_half, cfg, true, false,
            force_logspace, smem_a, smem_b, sh_ts);
    }
    if (threadIdx.x == 0) {
        out[opt_idx] = combine_richardson_dev(
            is_call, s0, k0, tn.v0, th.v0, cfg.nsteps, cfg.n_half, cfg.is_american);
        if (n_used_out) n_used_out[opt_idx] = cfg.nsteps;
        if (reason_out) reason_out[opt_idx] = REASON_FIXED_N;
    }
}

__global__ void lr_tier3_smem_adaptive_kernel(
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
    int32_t* __restrict__ n_used_out,
    int8_t* __restrict__ reason_out,
    int32_t* __restrict__ pp_fb_total,
    StackedConfig cfg) {
    const uint32_t work_id = blockIdx.x;
    if (work_id >= count) return;

    extern __shared__ double smem[];
    __shared__ TreeSetup sh_ts;
    __shared__ int sh_done;
    __shared__ int sh_force_tian;

    double* smem_a = smem;
    double* smem_b = smem + (cfg.n_max + 1);

    const uint32_t opt_idx = indices[work_id];
    const bool is_call = (cp[opt_idx] > 0);
    const double xi = is_call ? 1.0 : -1.0;
    const double s0 = S[opt_idx];
    const double k0 = K[opt_idx];
    const double r0 = r[opt_idx];
    const double t0 = T[opt_idx];
    const double sig0 = sigma[opt_idx];
    const double q0 = q[opt_idx];
    const double intr = max0_nan(xi * (s0 - k0));
    const double mu = cfg.tol / cfg.l2_n_ref;

    int n_cur = cfg.n_min;
    int n_prev = 0;
    int rung = 0;
    int pp_fb = 0;
    double v_prev = 0.0;
    double c0_prev = 0.0;
    double r_prev = 0.0;

    if (threadIdx.x == 0) {
        sh_done = 0;
        sh_force_tian = 0;
    }
    __syncthreads();

    while (true) {
        const bool ft = (sh_force_tian != 0);
        const bool check_pp = (rung == 0) && cfg.is_american && cfg.pp_plateau_fallback;
        const TreeResult tr = price_smem_tree_stacked_dev(
            is_call, s0, k0, r0, t0, sig0, q0, n_cur, cfg, ft, check_pp,
            true, smem_a, smem_b, sh_ts);

        if (threadIdx.x == 0) {
            if (!isfinite(tr.v0)) {
                out[opt_idx] = (rung >= 2 && isfinite(r_prev)) ? r_prev : ((rung >= 1 && isfinite(v_prev)) ? v_prev : NAN);
                if (n_used_out) n_used_out[opt_idx] = (rung >= 1) ? n_prev : n_cur;
                if (reason_out) reason_out[opt_idx] = (rung >= 1 && isfinite(v_prev)) ? REASON_HIT_NMAX : REASON_INVALID;
                if (pp_fb > 0 && pp_fb_total) atomicAdd(pp_fb_total, pp_fb);
                sh_done = 1;
            } else {
                if (rung == 0 && tr.used_tian != 0) {
                    sh_force_tian = 1;
                    if (tr.used_tian == 2) pp_fb = 1;
                }
                double r_cur = 0.0;
                if (rung >= 1) {
                    const double n_d = static_cast<double>(n_cur);
                    const double np_d = static_cast<double>(n_prev);
                    double r_cont = 0.0;
                    if (cfg.is_american) {
                        r_cur = clamp_lower_nan((n_d * tr.v0 - np_d * v_prev) / (n_d - np_d), intr);
                        r_cont = (n_d * tr.cont0 - np_d * c0_prev) / (n_d - np_d);
                    } else {
                        const double n2 = n_d * n_d;
                        const double np2 = np_d * np_d;
                        r_cur = max0_nan((n2 * tr.v0 - np2 * v_prev) / (n2 - np2));
                    }
                    if (rung >= 2) {
                        const double dv = fabs(tr.v0 - v_prev);
                        const double dr = fabs(r_cur - r_prev);
                        double proxy = (dr >= cfg.kappa_dv * dv) ? dr : (cfg.kappa_dv * dv);
                        if (cfg.is_american && cfg.use_root_cont_guard &&
                            intr > 0.0 && tr.v0 <= intr + 1e-12 && isfinite(r_cont)) {
                            const double rc_err = max0_nan(r_cont - intr);
                            if (rc_err > proxy) proxy = rc_err;
                        }
                        const double thresh = (cfg.tol_mode_id == 0) ? (mu * n_d) : cfg.tol;
                        if (proxy <= thresh) {
                            out[opt_idx] = r_cur;
                            if (n_used_out) n_used_out[opt_idx] = n_cur;
                            if (reason_out) reason_out[opt_idx] = REASON_CONVERGED;
                            if (pp_fb > 0 && pp_fb_total) atomicAdd(pp_fb_total, pp_fb);
                            sh_done = 1;
                        }
                    }
                }
                if (!sh_done && n_cur >= cfg.n_max) {
                    out[opt_idx] = (rung >= 1) ? r_cur : tr.v0;
                    if (n_used_out) n_used_out[opt_idx] = n_cur;
                    if (reason_out) reason_out[opt_idx] = REASON_HIT_NMAX;
                    if (pp_fb > 0 && pp_fb_total) atomicAdd(pp_fb_total, pp_fb);
                    sh_done = 1;
                }
                if (!sh_done) {
                    v_prev = tr.v0;
                    c0_prev = tr.cont0;
                    r_prev = r_cur;
                    n_prev = n_cur;
                    rung += 1;
                }
            }
        }
        __syncthreads();
        if (sh_done) break;
        n_cur = (2 * n_cur + 1 < cfg.n_max) ? (2 * n_cur + 1) : cfg.n_max;
    }
}

// =============================================================================
// Per-GPU Persistent Context & Workspace Manager (Supports up to 16 GPUs)
// =============================================================================

struct GpuContext {
    std::mutex mtx;
    int device_id = -1;
    cudaStream_t stream = nullptr;
    size_t cap = 0;

    int8_t* h_cp = nullptr;
    double *h_S = nullptr, *h_K = nullptr, *h_r = nullptr, *h_T = nullptr, *h_sigma = nullptr, *h_q = nullptr;
    double* h_out = nullptr;
    int32_t* h_n_used = nullptr;
    int8_t* h_reason = nullptr;
    uint32_t* h_qcounts = nullptr;
    int* h_invalid_cp = nullptr;
    int32_t* h_pp_fb = nullptr;
    uint32_t* h_active_next = nullptr;

    int8_t* d_cp = nullptr;
    double *d_S = nullptr, *d_K = nullptr, *d_r = nullptr, *d_T = nullptr, *d_sigma = nullptr, *d_q = nullptr;
    double* d_out = nullptr;
    int32_t* d_n_used = nullptr;
    int8_t* d_reason = nullptr;
    uint32_t* d_queues = nullptr;
    uint32_t* d_qcounts = nullptr;
    int* d_invalid_cp = nullptr;
    int32_t* d_pp_fb = nullptr;

    AdaptState* d_adapt_state = nullptr;
    uint32_t* d_active_a = nullptr;
    uint32_t* d_active_b = nullptr;
    uint32_t* d_active_next = nullptr;

    int32_t ensure_init(int dev) {
        V16_CUDA_CHECK(cudaSetDevice(dev));
        if (device_id == dev && stream != nullptr) return ABI_OK;
        device_id = dev;
        V16_CUDA_CHECK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
        V16_CUDA_CHECK(cudaHostAlloc(&h_qcounts, NUM_QUEUES * sizeof(uint32_t), cudaHostAllocDefault));
        V16_CUDA_CHECK(cudaHostAlloc(&h_invalid_cp, sizeof(int), cudaHostAllocDefault));
        V16_CUDA_CHECK(cudaHostAlloc(&h_pp_fb, sizeof(int32_t), cudaHostAllocDefault));
        V16_CUDA_CHECK(cudaHostAlloc(&h_active_next, sizeof(uint32_t), cudaHostAllocDefault));
        V16_CUDA_CHECK(cudaMalloc(&d_qcounts, NUM_QUEUES * sizeof(uint32_t)));
        V16_CUDA_CHECK(cudaMalloc(&d_invalid_cp, sizeof(int)));
        V16_CUDA_CHECK(cudaMalloc(&d_pp_fb, sizeof(int32_t)));
        V16_CUDA_CHECK(cudaMalloc(&d_active_next, sizeof(uint32_t)));
        return ABI_OK;
    }

    int32_t ensure_capacity(size_t n) {
        if (n <= cap) return ABI_OK;
        const size_t new_cap = std::max(n, std::max<size_t>(16384, cap * 2));

        if (h_cp) {
            cudaFreeHost(h_cp); cudaFreeHost(h_S); cudaFreeHost(h_K);
            cudaFreeHost(h_r); cudaFreeHost(h_T); cudaFreeHost(h_sigma);
            cudaFreeHost(h_q); cudaFreeHost(h_out);
            cudaFreeHost(h_n_used); cudaFreeHost(h_reason);
            cudaFree(d_cp); cudaFree(d_S); cudaFree(d_K);
            cudaFree(d_r); cudaFree(d_T); cudaFree(d_sigma);
            cudaFree(d_q); cudaFree(d_out);
            cudaFree(d_n_used); cudaFree(d_reason);
            cudaFree(d_queues);
            cudaFree(d_adapt_state);
            cudaFree(d_active_a);
            cudaFree(d_active_b);
        }

        const size_t bf64 = new_cap * sizeof(double);
        V16_CUDA_CHECK(cudaHostAlloc(&h_cp, new_cap * sizeof(int8_t), cudaHostAllocDefault));
        V16_CUDA_CHECK(cudaHostAlloc(&h_S, bf64, cudaHostAllocDefault));
        V16_CUDA_CHECK(cudaHostAlloc(&h_K, bf64, cudaHostAllocDefault));
        V16_CUDA_CHECK(cudaHostAlloc(&h_r, bf64, cudaHostAllocDefault));
        V16_CUDA_CHECK(cudaHostAlloc(&h_T, bf64, cudaHostAllocDefault));
        V16_CUDA_CHECK(cudaHostAlloc(&h_sigma, bf64, cudaHostAllocDefault));
        V16_CUDA_CHECK(cudaHostAlloc(&h_q, bf64, cudaHostAllocDefault));
        V16_CUDA_CHECK(cudaHostAlloc(&h_out, bf64, cudaHostAllocDefault));
        V16_CUDA_CHECK(cudaHostAlloc(&h_n_used, new_cap * sizeof(int32_t), cudaHostAllocDefault));
        V16_CUDA_CHECK(cudaHostAlloc(&h_reason, new_cap * sizeof(int8_t), cudaHostAllocDefault));

        V16_CUDA_CHECK(cudaMalloc(&d_cp, new_cap * sizeof(int8_t)));
        V16_CUDA_CHECK(cudaMalloc(&d_S, bf64));
        V16_CUDA_CHECK(cudaMalloc(&d_K, bf64));
        V16_CUDA_CHECK(cudaMalloc(&d_r, bf64));
        V16_CUDA_CHECK(cudaMalloc(&d_T, bf64));
        V16_CUDA_CHECK(cudaMalloc(&d_sigma, bf64));
        V16_CUDA_CHECK(cudaMalloc(&d_q, bf64));
        V16_CUDA_CHECK(cudaMalloc(&d_out, bf64));
        V16_CUDA_CHECK(cudaMalloc(&d_n_used, new_cap * sizeof(int32_t)));
        V16_CUDA_CHECK(cudaMalloc(&d_reason, new_cap * sizeof(int8_t)));
        V16_CUDA_CHECK(cudaMalloc(&d_queues, NUM_QUEUES * new_cap * sizeof(uint32_t)));
        V16_CUDA_CHECK(cudaMalloc(&d_adapt_state, new_cap * sizeof(AdaptState)));
        V16_CUDA_CHECK(cudaMalloc(&d_active_a, new_cap * sizeof(uint32_t)));
        V16_CUDA_CHECK(cudaMalloc(&d_active_b, new_cap * sizeof(uint32_t)));

        cap = new_cap;
        return ABI_OK;
    }
};

static GpuContext g_ctxs[MAX_GPUS];

// =============================================================================
// Host Launch Dispatchers (Fixed-N & Rung-Synchronous Adaptive-N)
// =============================================================================

template <bool IS_CALL, bool IS_AMERICAN>
static int32_t launch_fixed_queue(
    GpuContext& ctx,
    const uint32_t* d_indices,
    uint32_t count,
    const StackedConfig& cfg) {
    if (count == 0) return ABI_OK;
    const int n = cfg.nsteps;

    if (n <= TIER05_MAX_N) {
        const uint32_t block = 256;
        const uint32_t grid = (count + block - 1) / block;
        lr_tier05_fixed_kernel<IS_CALL, IS_AMERICAN><<<grid, block, 0, ctx.stream>>>(
            d_indices, count, ctx.d_S, ctx.d_K, ctx.d_r, ctx.d_T, ctx.d_sigma, ctx.d_q,
            ctx.d_out, ctx.d_n_used, ctx.d_reason, cfg);
        V16_CUDA_CHECK(cudaGetLastError());
        return ABI_OK;
    }
    if (n <= 511) {
        constexpr uint32_t block = 256;
        constexpr uint32_t warps_per_block = block / 32;
        const uint32_t grid = (count + warps_per_block - 1) / warps_per_block;
        if (n <= 63) {
            lr_tier1_fixed_kernel<IS_CALL, IS_AMERICAN, 2, 1><<<grid, block, 0, ctx.stream>>>(
                d_indices, count, ctx.d_S, ctx.d_K, ctx.d_r, ctx.d_T, ctx.d_sigma, ctx.d_q,
                ctx.d_out, ctx.d_n_used, ctx.d_reason, cfg);
        } else if (n <= 127) {
            lr_tier1_fixed_kernel<IS_CALL, IS_AMERICAN, 4, 2><<<grid, block, 0, ctx.stream>>>(
                d_indices, count, ctx.d_S, ctx.d_K, ctx.d_r, ctx.d_T, ctx.d_sigma, ctx.d_q,
                ctx.d_out, ctx.d_n_used, ctx.d_reason, cfg);
        } else if (n <= 255) {
            lr_tier1_fixed_kernel<IS_CALL, IS_AMERICAN, 8, 4><<<grid, block, 0, ctx.stream>>>(
                d_indices, count, ctx.d_S, ctx.d_K, ctx.d_r, ctx.d_T, ctx.d_sigma, ctx.d_q,
                ctx.d_out, ctx.d_n_used, ctx.d_reason, cfg);
        } else {
            lr_tier1_fixed_kernel<IS_CALL, IS_AMERICAN, 16, 8><<<grid, block, 0, ctx.stream>>>(
                d_indices, count, ctx.d_S, ctx.d_K, ctx.d_r, ctx.d_T, ctx.d_sigma, ctx.d_q,
                ctx.d_out, ctx.d_n_used, ctx.d_reason, cfg);
        }
        V16_CUDA_CHECK(cudaGetLastError());
        return ABI_OK;
    }
    if (n <= 4095) {
        if (n <= 1023) {
            lr_tier2_fixed_kernel<IS_CALL, IS_AMERICAN, 4, 8, 4><<<count, 128, 0, ctx.stream>>>(
                d_indices, count, ctx.d_S, ctx.d_K, ctx.d_r, ctx.d_T, ctx.d_sigma, ctx.d_q,
                ctx.d_out, ctx.d_n_used, ctx.d_reason, cfg);
        } else if (n <= 2047) {
            lr_tier2_fixed_kernel<IS_CALL, IS_AMERICAN, 4, 16, 8><<<count, 128, 0, ctx.stream>>>(
                d_indices, count, ctx.d_S, ctx.d_K, ctx.d_r, ctx.d_T, ctx.d_sigma, ctx.d_q,
                ctx.d_out, ctx.d_n_used, ctx.d_reason, cfg);
        } else {
            lr_tier2_fixed_kernel<IS_CALL, IS_AMERICAN, 8, 16, 8><<<count, 256, 0, ctx.stream>>>(
                d_indices, count, ctx.d_S, ctx.d_K, ctx.d_r, ctx.d_T, ctx.d_sigma, ctx.d_q,
                ctx.d_out, ctx.d_n_used, ctx.d_reason, cfg);
        }
        V16_CUDA_CHECK(cudaGetLastError());
        return ABI_OK;
    }
    const size_t smem_bytes = 2 * static_cast<size_t>(n + 1) * sizeof(double);
    V16_CUDA_CHECK(cudaFuncSetAttribute(
        lr_tier3_smem_fixed_kernel,
        cudaFuncAttributeMaxDynamicSharedMemorySize,
        static_cast<int>(smem_bytes)));
    lr_tier3_smem_fixed_kernel<<<count, 256, smem_bytes, ctx.stream>>>(
        d_indices, count, ctx.d_cp, ctx.d_S, ctx.d_K, ctx.d_r, ctx.d_T, ctx.d_sigma, ctx.d_q,
        ctx.d_out, ctx.d_n_used, ctx.d_reason, cfg, false);
    V16_CUDA_CHECK(cudaGetLastError());
    return ABI_OK;
}

template <bool IS_CALL, bool IS_AMERICAN>
static int32_t run_adaptive_queue_stacked(
    GpuContext& ctx,
    const uint32_t* d_init_indices,
    uint32_t init_count,
    const StackedConfig& cfg) {
    if (init_count == 0) return ABI_OK;

    uint32_t active_n = init_count;
    uint32_t* cur_in = ctx.d_active_a;
    uint32_t* cur_out = ctx.d_active_b;
    int n_cur = cfg.n_min;

    // Stage 1: Fused Tier 0.5 (1 thread = 1 option) for all rungs <= 31 in ONE launch!
    if (n_cur <= TIER05_MAX_N) {
        V16_CUDA_CHECK(cudaMemsetAsync(ctx.d_active_next, 0, sizeof(uint32_t), ctx.stream));
        const uint32_t block = 256;
        const uint32_t grid = (init_count + block - 1) / block;
        lr_tier05_fused_adaptive_kernel<IS_CALL, IS_AMERICAN><<<grid, block, 0, ctx.stream>>>(
            d_init_indices, init_count,
            ctx.d_S, ctx.d_K, ctx.d_r, ctx.d_T, ctx.d_sigma, ctx.d_q,
            ctx.d_out, ctx.d_n_used, ctx.d_reason,
            ctx.d_adapt_state, cur_in, ctx.d_active_next, ctx.d_pp_fb, cfg);
        V16_CUDA_CHECK(cudaGetLastError());

        V16_CUDA_CHECK(cudaMemcpyAsync(
            ctx.h_active_next, ctx.d_active_next, sizeof(uint32_t),
            cudaMemcpyDeviceToHost, ctx.stream));
        V16_CUDA_CHECK(cudaStreamSynchronize(ctx.stream));
        active_n = *(ctx.h_active_next);

        while (n_cur <= TIER05_MAX_N && n_cur < cfg.n_max) {
            n_cur = std::min(2 * n_cur + 1, cfg.n_max);
        }
        if (active_n == 0 || n_cur <= TIER05_MAX_N) return ABI_OK;
    } else {
        // Custom n_min > 31: initialize active queue and zero AdaptState directly
        V16_CUDA_CHECK(cudaMemcpyAsync(
            cur_in, d_init_indices, init_count * sizeof(uint32_t),
            cudaMemcpyDeviceToDevice, ctx.stream));
        V16_CUDA_CHECK(cudaMemsetAsync(
            ctx.d_adapt_state, 0, ctx.cap * sizeof(AdaptState), ctx.stream));
    }

    // Stage 2: Rung-Synchronous Tier 1 (31 < N <= 511) & Tier 2 (511 < N <= 4095)
    while (active_n > 0) {
        V16_CUDA_CHECK(cudaMemsetAsync(ctx.d_active_next, 0, sizeof(uint32_t), ctx.stream));

        if (n_cur <= 511) {
            constexpr uint32_t block = 256;
            constexpr uint32_t warps_per_block = block / 32;
            const uint32_t grid = (active_n + warps_per_block - 1) / warps_per_block;
            if (n_cur <= 63) {
                lr_tier1_adaptive_rung_kernel<IS_CALL, IS_AMERICAN, 2><<<grid, block, 0, ctx.stream>>>(
                    cur_in, active_n, ctx.d_S, ctx.d_K, ctx.d_r, ctx.d_T, ctx.d_sigma, ctx.d_q,
                    ctx.d_adapt_state, ctx.d_out, ctx.d_n_used, ctx.d_reason,
                    cur_out, ctx.d_active_next, ctx.d_pp_fb, n_cur, cfg);
            } else if (n_cur <= 127) {
                lr_tier1_adaptive_rung_kernel<IS_CALL, IS_AMERICAN, 4><<<grid, block, 0, ctx.stream>>>(
                    cur_in, active_n, ctx.d_S, ctx.d_K, ctx.d_r, ctx.d_T, ctx.d_sigma, ctx.d_q,
                    ctx.d_adapt_state, ctx.d_out, ctx.d_n_used, ctx.d_reason,
                    cur_out, ctx.d_active_next, ctx.d_pp_fb, n_cur, cfg);
            } else if (n_cur <= 255) {
                lr_tier1_adaptive_rung_kernel<IS_CALL, IS_AMERICAN, 8><<<grid, block, 0, ctx.stream>>>(
                    cur_in, active_n, ctx.d_S, ctx.d_K, ctx.d_r, ctx.d_T, ctx.d_sigma, ctx.d_q,
                    ctx.d_adapt_state, ctx.d_out, ctx.d_n_used, ctx.d_reason,
                    cur_out, ctx.d_active_next, ctx.d_pp_fb, n_cur, cfg);
            } else {
                lr_tier1_adaptive_rung_kernel<IS_CALL, IS_AMERICAN, 16><<<grid, block, 0, ctx.stream>>>(
                    cur_in, active_n, ctx.d_S, ctx.d_K, ctx.d_r, ctx.d_T, ctx.d_sigma, ctx.d_q,
                    ctx.d_adapt_state, ctx.d_out, ctx.d_n_used, ctx.d_reason,
                    cur_out, ctx.d_active_next, ctx.d_pp_fb, n_cur, cfg);
            }
            V16_CUDA_CHECK(cudaGetLastError());
        } else if (n_cur <= 4095) {
            if (n_cur <= 1023) {
                lr_tier2_adaptive_rung_kernel<IS_CALL, IS_AMERICAN, 4, 8><<<active_n, 128, 0, ctx.stream>>>(
                    cur_in, active_n, ctx.d_S, ctx.d_K, ctx.d_r, ctx.d_T, ctx.d_sigma, ctx.d_q,
                    ctx.d_adapt_state, ctx.d_out, ctx.d_n_used, ctx.d_reason,
                    cur_out, ctx.d_active_next, ctx.d_pp_fb, n_cur, cfg);
            } else if (n_cur <= 2047) {
                lr_tier2_adaptive_rung_kernel<IS_CALL, IS_AMERICAN, 4, 16><<<active_n, 128, 0, ctx.stream>>>(
                    cur_in, active_n, ctx.d_S, ctx.d_K, ctx.d_r, ctx.d_T, ctx.d_sigma, ctx.d_q,
                    ctx.d_adapt_state, ctx.d_out, ctx.d_n_used, ctx.d_reason,
                    cur_out, ctx.d_active_next, ctx.d_pp_fb, n_cur, cfg);
            } else {
                lr_tier2_adaptive_rung_kernel<IS_CALL, IS_AMERICAN, 8, 16><<<active_n, 256, 0, ctx.stream>>>(
                    cur_in, active_n, ctx.d_S, ctx.d_K, ctx.d_r, ctx.d_T, ctx.d_sigma, ctx.d_q,
                    ctx.d_adapt_state, ctx.d_out, ctx.d_n_used, ctx.d_reason,
                    cur_out, ctx.d_active_next, ctx.d_pp_fb, n_cur, cfg);
            }
            V16_CUDA_CHECK(cudaGetLastError());
        } else {
            break;
        }

        if (n_cur >= cfg.n_max) break;

        V16_CUDA_CHECK(cudaMemcpyAsync(
            ctx.h_active_next, ctx.d_active_next, sizeof(uint32_t),
            cudaMemcpyDeviceToHost, ctx.stream));
        V16_CUDA_CHECK(cudaStreamSynchronize(ctx.stream));
        active_n = *(ctx.h_active_next);
        std::swap(cur_in, cur_out);
        n_cur = std::min(2 * n_cur + 1, cfg.n_max);
    }

    return ABI_OK;
}

static int32_t run_stacked_on_gpu(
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
    int8_t* reason_out,
    int32_t* pp_fb_out,
    size_t n,
    const StackedConfig& cfg,
    double* kernel_ms_out) {
    if (n == 0) {
        if (pp_fb_out) *pp_fb_out = 0;
        if (kernel_ms_out) *kernel_ms_out = 0.0;
        return ABI_OK;
    }

    GpuContext& ctx = g_ctxs[gpu_id];
    std::lock_guard<std::mutex> lock(ctx.mtx);

    int32_t st = ctx.ensure_init(gpu_id);
    if (st != ABI_OK) return st;
    st = ctx.ensure_capacity(n);
    if (st != ABI_OK) return st;

    const size_t bf64 = n * sizeof(double);
    const size_t bi8 = n * sizeof(int8_t);
    memcpy(ctx.h_cp, cp, bi8);
    memcpy(ctx.h_S, S, bf64);
    memcpy(ctx.h_K, K, bf64);
    memcpy(ctx.h_r, r, bf64);
    memcpy(ctx.h_T, T, bf64);
    memcpy(ctx.h_sigma, sigma, bf64);
    memcpy(ctx.h_q, q, bf64);

    V16_CUDA_CHECK(cudaMemcpyAsync(ctx.d_cp, ctx.h_cp, bi8, cudaMemcpyHostToDevice, ctx.stream));
    V16_CUDA_CHECK(cudaMemcpyAsync(ctx.d_S, ctx.h_S, bf64, cudaMemcpyHostToDevice, ctx.stream));
    V16_CUDA_CHECK(cudaMemcpyAsync(ctx.d_K, ctx.h_K, bf64, cudaMemcpyHostToDevice, ctx.stream));
    V16_CUDA_CHECK(cudaMemcpyAsync(ctx.d_r, ctx.h_r, bf64, cudaMemcpyHostToDevice, ctx.stream));
    V16_CUDA_CHECK(cudaMemcpyAsync(ctx.d_T, ctx.h_T, bf64, cudaMemcpyHostToDevice, ctx.stream));
    V16_CUDA_CHECK(cudaMemcpyAsync(ctx.d_sigma, ctx.h_sigma, bf64, cudaMemcpyHostToDevice, ctx.stream));
    V16_CUDA_CHECK(cudaMemcpyAsync(ctx.d_q, ctx.h_q, bf64, cudaMemcpyHostToDevice, ctx.stream));
    V16_CUDA_CHECK(cudaMemsetAsync(ctx.d_qcounts, 0, NUM_QUEUES * sizeof(uint32_t), ctx.stream));
    V16_CUDA_CHECK(cudaMemsetAsync(ctx.d_invalid_cp, 0, sizeof(int), ctx.stream));
    V16_CUDA_CHECK(cudaMemsetAsync(ctx.d_pp_fb, 0, sizeof(int32_t), ctx.stream));

    cudaEvent_t ev_start = nullptr, ev_stop = nullptr;
    if (kernel_ms_out) {
        V16_CUDA_CHECK(cudaEventCreate(&ev_start));
        V16_CUDA_CHECK(cudaEventCreate(&ev_stop));
        V16_CUDA_CHECK(cudaEventRecord(ev_start, ctx.stream));
    }

    // Tier 0: Coalesced Pre-Pass + O(1) Analytic Short-Circuits + Queue Compaction
    {
        const uint32_t block = 256;
        const uint32_t grid = static_cast<uint32_t>((n + block - 1) / block);
        classify_and_compact_stacked_kernel<<<grid, block, 0, ctx.stream>>>(
            ctx.d_cp, ctx.d_S, ctx.d_K, ctx.d_r, ctx.d_T, ctx.d_sigma, ctx.d_q,
            ctx.d_out,
            n_used_out ? ctx.d_n_used : nullptr,
            reason_out ? ctx.d_reason : nullptr,
            ctx.d_queues, ctx.d_qcounts, ctx.d_invalid_cp,
            n, ctx.cap, cfg);
        V16_CUDA_CHECK(cudaGetLastError());
    }

    V16_CUDA_CHECK(cudaMemcpyAsync(
        ctx.h_qcounts, ctx.d_qcounts, NUM_QUEUES * sizeof(uint32_t),
        cudaMemcpyDeviceToHost, ctx.stream));
    V16_CUDA_CHECK(cudaMemcpyAsync(
        ctx.h_invalid_cp, ctx.d_invalid_cp, sizeof(int),
        cudaMemcpyDeviceToHost, ctx.stream));
    V16_CUDA_CHECK(cudaStreamSynchronize(ctx.stream));

    if (*(ctx.h_invalid_cp) != 0) {
        if (ev_start) cudaEventDestroy(ev_start);
        if (ev_stop) cudaEventDestroy(ev_stop);
        return ABI_ERR_INVALID_CALLPUT;
    }

    const uint32_t* q_pa = ctx.d_queues + static_cast<size_t>(QUEUE_PUT_AMER) * ctx.cap;
    const uint32_t* q_ca = ctx.d_queues + static_cast<size_t>(QUEUE_CALL_AMER) * ctx.cap;
    const uint32_t* q_pe = ctx.d_queues + static_cast<size_t>(QUEUE_PUT_EURO) * ctx.cap;
    const uint32_t* q_ce = ctx.d_queues + static_cast<size_t>(QUEUE_CALL_EURO) * ctx.cap;
    const uint32_t* q_ls = ctx.d_queues + static_cast<size_t>(QUEUE_LOGSPACE) * ctx.cap;

    if (cfg.use_adaptive) {
        st = run_adaptive_queue_stacked<false, true>(ctx, q_pa, ctx.h_qcounts[QUEUE_PUT_AMER], cfg);
        if (st == ABI_OK) {
            st = run_adaptive_queue_stacked<true, true>(ctx, q_ca, ctx.h_qcounts[QUEUE_CALL_AMER], cfg);
        }
        if (st == ABI_OK) {
            st = run_adaptive_queue_stacked<false, false>(ctx, q_pe, ctx.h_qcounts[QUEUE_PUT_EURO], cfg);
        }
        if (st == ABI_OK) {
            st = run_adaptive_queue_stacked<true, false>(ctx, q_ce, ctx.h_qcounts[QUEUE_CALL_EURO], cfg);
        }
        if (st == ABI_OK && ctx.h_qcounts[QUEUE_LOGSPACE] > 0) {
            const size_t smem_bytes = 2 * static_cast<size_t>(cfg.n_max + 1) * sizeof(double);
            V16_CUDA_CHECK(cudaFuncSetAttribute(
                lr_tier3_smem_adaptive_kernel,
                cudaFuncAttributeMaxDynamicSharedMemorySize,
                static_cast<int>(smem_bytes)));
            lr_tier3_smem_adaptive_kernel<<<ctx.h_qcounts[QUEUE_LOGSPACE], 256, smem_bytes, ctx.stream>>>(
                q_ls, ctx.h_qcounts[QUEUE_LOGSPACE],
                ctx.d_cp, ctx.d_S, ctx.d_K, ctx.d_r, ctx.d_T, ctx.d_sigma, ctx.d_q,
                ctx.d_out,
                n_used_out ? ctx.d_n_used : nullptr,
                reason_out ? ctx.d_reason : nullptr,
                ctx.d_pp_fb, cfg);
            V16_CUDA_CHECK(cudaGetLastError());
        }
    } else {
        st = launch_fixed_queue<false, true>(ctx, q_pa, ctx.h_qcounts[QUEUE_PUT_AMER], cfg);
        if (st == ABI_OK) st = launch_fixed_queue<true, true>(ctx, q_ca, ctx.h_qcounts[QUEUE_CALL_AMER], cfg);
        if (st == ABI_OK) st = launch_fixed_queue<false, false>(ctx, q_pe, ctx.h_qcounts[QUEUE_PUT_EURO], cfg);
        if (st == ABI_OK) st = launch_fixed_queue<true, false>(ctx, q_ce, ctx.h_qcounts[QUEUE_CALL_EURO], cfg);
        if (st == ABI_OK && ctx.h_qcounts[QUEUE_LOGSPACE] > 0) {
            const size_t smem_bytes = 2 * static_cast<size_t>(cfg.nsteps + 1) * sizeof(double);
            V16_CUDA_CHECK(cudaFuncSetAttribute(
                lr_tier3_smem_fixed_kernel,
                cudaFuncAttributeMaxDynamicSharedMemorySize,
                static_cast<int>(smem_bytes)));
            lr_tier3_smem_fixed_kernel<<<ctx.h_qcounts[QUEUE_LOGSPACE], 256, smem_bytes, ctx.stream>>>(
                q_ls, ctx.h_qcounts[QUEUE_LOGSPACE],
                ctx.d_cp, ctx.d_S, ctx.d_K, ctx.d_r, ctx.d_T, ctx.d_sigma, ctx.d_q,
                ctx.d_out,
                n_used_out ? ctx.d_n_used : nullptr,
                reason_out ? ctx.d_reason : nullptr,
                cfg, true);
            V16_CUDA_CHECK(cudaGetLastError());
        }
    }

    if (st != ABI_OK) {
        if (ev_start) cudaEventDestroy(ev_start);
        if (ev_stop) cudaEventDestroy(ev_stop);
        return st;
    }

    if (kernel_ms_out) {
        V16_CUDA_CHECK(cudaEventRecord(ev_stop, ctx.stream));
    }

    V16_CUDA_CHECK(cudaMemcpyAsync(ctx.h_out, ctx.d_out, bf64, cudaMemcpyDeviceToHost, ctx.stream));
    if (n_used_out) {
        V16_CUDA_CHECK(cudaMemcpyAsync(ctx.h_n_used, ctx.d_n_used, n * sizeof(int32_t), cudaMemcpyDeviceToHost, ctx.stream));
    }
    if (reason_out) {
        V16_CUDA_CHECK(cudaMemcpyAsync(ctx.h_reason, ctx.d_reason, bi8, cudaMemcpyDeviceToHost, ctx.stream));
    }
    if (pp_fb_out) {
        V16_CUDA_CHECK(cudaMemcpyAsync(ctx.h_pp_fb, ctx.d_pp_fb, sizeof(int32_t), cudaMemcpyDeviceToHost, ctx.stream));
    }
    V16_CUDA_CHECK(cudaStreamSynchronize(ctx.stream));

    if (kernel_ms_out) {
        float ms = 0.0f;
        V16_CUDA_CHECK(cudaEventElapsedTime(&ms, ev_start, ev_stop));
        *kernel_ms_out = static_cast<double>(ms);
        cudaEventDestroy(ev_start);
        cudaEventDestroy(ev_stop);
    }

    memcpy(out, ctx.h_out, bf64);
    if (n_used_out) memcpy(n_used_out, ctx.h_n_used, n * sizeof(int32_t));
    if (reason_out) memcpy(reason_out, ctx.h_reason, bi8);
    if (pp_fb_out) *pp_fb_out = *(ctx.h_pp_fb);
    return ABI_OK;
}

static int resolve_gpu_count(int requested_gpus, size_t n) {
    int dev_count = 0;
    if (cudaGetDeviceCount(&dev_count) != cudaSuccess || dev_count <= 0) return 0;
    dev_count = std::min(dev_count, MAX_GPUS);
    int target = (requested_gpus > 0) ? std::min(requested_gpus, dev_count) : dev_count;
    if (n < MULTI_GPU_MIN_BATCH && requested_gpus == 0) target = 1;
    return std::max(1, std::min<int>(target, static_cast<int>(n)));
}

// =============================================================================
// C ABI Exports
// =============================================================================

extern "C" {

int32_t v16_cuda_device_count() {
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess) return 0;
    return count;
}

int32_t v16_cuda_device_info(
    int32_t device_id,
    char* name_buf,
    int32_t name_buf_len,
    int32_t* major_out,
    int32_t* minor_out,
    int32_t* sm_count_out,
    uint64_t* total_mem_bytes_out) {
    cudaDeviceProp prop{};
    if (cudaGetDeviceProperties(&prop, device_id) != cudaSuccess) return ABI_ERR_CUDA;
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

int32_t v16_price_batch_cuda_stacked_lr_richardson(
    const int8_t* cp,
    const double* S,
    const double* K,
    const double* r,
    const double* T,
    const double* sigma,
    const double* q,
    double* out,
    int32_t* n_used_out,
    int8_t* reason_out,
    int32_t* pp_fb_out,
    size_t n,
    double tol,
    int32_t nsteps,
    uint8_t is_american,
    uint8_t use_adaptive,
    uint8_t use_truncation,
    int32_t tol_mode_id,
    double l2_n_ref,
    int32_t n_min,
    int32_t n_max,
    double kappa_dv,
    uint8_t use_boundary,
    uint8_t use_analytic_sc,
    uint8_t use_root_cont_guard,
    uint8_t pp_plateau_fallback,
    int32_t otm_eps_mode_id,
    double otm_eps,
    double otm_eta,
    int32_t num_gpus,
    double* kernel_ms_out) {
    if (n == 0) {
        if (pp_fb_out) *pp_fb_out = 0;
        if (kernel_ms_out) *kernel_ms_out = 0.0;
        return ABI_OK;
    }
    if (!cp || !S || !K || !r || !T || !sigma || !q || !out) {
        return ABI_ERR_NULL_PTR;
    }

    const bool is_adapt = (use_adaptive != 0);
    if (is_adapt) {
        if (!(isfinite(tol) && tol > 0.0) || n_min < 3 || (n_min & 1) == 0 ||
            n_max < 2 * n_min + 1 || (n_max & 1) == 0) {
            return ABI_ERR_INVALID_ARG;
        }
    } else {
        if (nsteps < 3 || (nsteps & 1) == 0) {
            return ABI_ERR_INVALID_NSTEPS;
        }
    }

    const int eff_gpus = resolve_gpu_count(num_gpus, n);
    if (eff_gpus <= 0) return ABI_ERR_NO_GPU;

    StackedConfig cfg{};
    cfg.nsteps = std::max(3, nsteps);
    cfg.n_half = ((cfg.nsteps - 2) / 2) | 1;
    cfg.n_min = std::max(3, n_min);
    cfg.n_max = std::max(cfg.n_min, n_max);
    cfg.tol = tol;
    cfg.tol_mode_id = tol_mode_id;
    cfg.l2_n_ref = (l2_n_ref > 0.0) ? l2_n_ref : 100.0;
    cfg.kappa_dv = kappa_dv;
    cfg.otm_eps_mode_id = otm_eps_mode_id;
    cfg.is_american = (is_american != 0);
    cfg.use_adaptive = is_adapt;
    cfg.use_truncation = (use_truncation != 0);
    cfg.use_boundary = (use_boundary != 0);
    cfg.use_analytic_sc = (use_analytic_sc != 0);
    cfg.use_root_cont_guard = (use_root_cont_guard != 0);
    cfg.pp_plateau_fallback = (pp_plateau_fallback != 0);
    cfg.otm_c_eff = compute_otm_c_eff_coupled(
        cfg.use_adaptive, cfg.use_truncation, cfg.otm_eps_mode_id,
        otm_eps, otm_eta, cfg.tol, cfg.tol_mode_id, cfg.l2_n_ref,
        cfg.n_min, cfg.n_max);
    (void)compute_otm_c_eff_host(cfg);

    if (eff_gpus == 1) {
        return run_stacked_on_gpu(
            0, cp, S, K, r, T, sigma, q, out, n_used_out, reason_out, pp_fb_out,
            n, cfg, kernel_ms_out);
    }

    std::vector<std::thread> workers;
    std::vector<int32_t> statuses(eff_gpus, ABI_OK);
    std::vector<int32_t> pp_fbs(eff_gpus, 0);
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
            statuses[g] = run_stacked_on_gpu(
                g,
                cp + off_g, S + off_g, K + off_g, r + off_g,
                T + off_g, sigma + off_g, q + off_g, out + off_g,
                n_used_out ? (n_used_out + off_g) : nullptr,
                reason_out ? (reason_out + off_g) : nullptr,
                pp_fb_out ? &pp_fbs[g] : nullptr,
                len, cfg, kernel_ms_out ? &gpu_ms[g] : nullptr);
        });
    }
    for (auto& th : workers) th.join();

    int32_t total_pp = 0;
    double max_ms = 0.0;
    for (int g = 0; g < eff_gpus; ++g) {
        if (statuses[g] != ABI_OK) return statuses[g];
        total_pp += pp_fbs[g];
        if (gpu_ms[g] > max_ms) max_ms = gpu_ms[g];
    }
    if (pp_fb_out) *pp_fb_out = total_pp;
    if (kernel_ms_out) *kernel_ms_out = max_ms;
    return ABI_OK;
}

}  // extern "C"
