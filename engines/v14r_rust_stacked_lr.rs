//! Step 14R (`v14r_rust_stacked_lr`): Rust Refactor of Combined Stacked Engine (`v14`).
//!
//! Zero-dependency Rust `cdylib` faithfully implementing every stacked algorithmic
//! enhancement from `v14_lr_stacked_all.pyx`:
//!   - Step 10 (`v10`): Per-contract adaptive odd-N doubling ladder (`7 -> 15 -> 31 -> ...`)
//!     with Lagrange-optimal `"l2"` / `"uniform"` stopping, O(1) analytic short-circuits
//!     (European/Merton BS, perpetual American certificate, Kim-Jacka + Merton-sandwich
//!     EEP bound with hoisted transcendentals), unclamped step-0 root-continuation guard,
//!     and rung-0 Peizer-Pratt saturation Tian latch.
//!   - Step 11 (`v11`): Chen-Joshi dynamic OTM tolerance truncation + exact zero-payoff
//!     cone trimming with O(1) analytic terminal crossing and adaptive-coupled `c_eff`.
//!   - Step 12 (`v12`): Hybrid-core thread budgeting (default 14 Compute-Tile threads on
//!     >= 18-CPU hybrid machines), O(n) zero-transcendental 16-bucket adaptive / 8-bucket
//!     fixed-N LPT counting sort, per-worker region-scoped MXCSR FTZ/DAZ save/enable/restore,
//!     and hardware AVX2 + FMA.
//!   - Step 13 (`v13`): K-step register fusion (`fuse_k in {1, 2, 3, 4}`, default 4) in
//!     European/Merton, Permanent Cone Exit, and active American Zone 3 sweeps with
//!     runtime-certified O(K^2) stack boundary triangle and K-double zero sentinel halo.
//!
//! Rust-specific performance upgrades over Cython `v14`:
//!   - Persistent `std::thread` pool with atomic fine-grained work-stealing and short
//!     spin-then-park join (eliminates OpenMP fork/join overhead on 1-10 ms batches).
//!   - Pre-allocated per-worker scratchpads with anti-4K-aliasing stride padding and
//!     reusable LPT buffers (zero malloc/free per batch).
//!   - Explicit hand-crafted AVX2 + FMA (`__m256d`) 2x-unrolled horizontal sweeps for
//!     4-step, 3-step, 2-step, and 1-step continuation loops.
//!   - Direct monomorphized kernel dispatch (zero indirect C callback overhead).
//!   - Hoisted transcendentals across `v_eu`, Merton-sandwich, and Kim-Jacka BS evaluations.

#![allow(clippy::too_many_arguments)]

#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::*;
use std::cell::UnsafeCell;
use std::mem::MaybeUninit;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Condvar, Mutex, OnceLock};
use std::thread;

extern "C" {
    fn erfc(x: f64) -> f64;
}

const INV_SQRT2: f64 = 0.707_106_781_186_547_5;
const LN2: f64 = 0.693_147_180_559_945_3;
const LN4: f64 = 1.386_294_361_119_890_6;
const PARALLEL_WORK_THRESHOLD: u64 = 65_536;

// Stop reason codes (exact parity with v14_lr_stacked_all.pyx).
const REASON_INVALID: i8 = 0;
const REASON_DEGENERATE: i8 = 1;
const REASON_MERTON_BS: i8 = 2;
const REASON_PERPETUAL_EX: i8 = 3;
const REASON_EEP_BOUND: i8 = 4;
const REASON_CONVERGED: i8 = 5;
const REASON_HIT_NMAX: i8 = 6;
const REASON_FIXED_N: i8 = 7;

// OTM epsilon modes.
const OTM_EPS_ZERO: i32 = 0;
const OTM_EPS_FIXED: i32 = 1;
const OTM_EPS_INV_N2: i32 = 2;
const OTM_EPS_INV_N3: i32 = 3;

// ABI return codes.
const ABI_OK: i32 = 0;
const ABI_ERR_INVALID_CALLPUT: i32 = -1;
const ABI_ERR_INVALID_ARG: i32 = -2;
const ABI_ERR_NULL_PTR: i32 = -3;

// MXCSR flags.
const MXCSR_FTZ: u32 = 0x8000;
const MXCSR_DAZ: u32 = 0x0040;

// =============================================================================
// Per-Thread Region-Scoped MXCSR FTZ/DAZ Guard
// =============================================================================

#[cfg(target_arch = "x86_64")]
#[inline(always)]
unsafe fn get_mxcsr() -> u32 {
    let mut val: u32 = 0;
    core::arch::asm!("stmxcsr [{}]", in(reg) &mut val, options(nostack, preserves_flags));
    val
}

#[cfg(target_arch = "x86_64")]
#[inline(always)]
unsafe fn set_mxcsr(val: u32) {
    core::arch::asm!("ldmxcsr [{}]", in(reg) &val, options(nostack, preserves_flags));
}

struct MxcsrGuard {
    active: bool,
    saved: u32,
}

impl MxcsrGuard {
    #[inline(always)]
    fn enter(enable: bool) -> Self {
        #[cfg(target_arch = "x86_64")]
        {
            if enable {
                unsafe {
                    let saved = get_mxcsr();
                    set_mxcsr(saved | MXCSR_FTZ | MXCSR_DAZ);
                    return Self {
                        active: true,
                        saved,
                    };
                }
            }
        }
        let _ = enable;
        Self {
            active: false,
            saved: 0,
        }
    }
}

impl Drop for MxcsrGuard {
    #[inline(always)]
    fn drop(&mut self) {
        #[cfg(target_arch = "x86_64")]
        if self.active {
            unsafe {
                set_mxcsr(self.saved);
            }
        }
    }
}

// =============================================================================
// NaN-Propagating Scalar Primitives & Closed-Form / Short-Circuit Math
// =============================================================================

#[inline(always)]
fn max0(x: f64) -> f64 {
    if x < 0.0 {
        0.0
    } else {
        x
    }
}

#[inline(always)]
fn clamp_lower(val: f64, lb: f64) -> f64 {
    if val < lb {
        lb
    } else {
        val
    }
}

#[inline(always)]
fn is_valid_row(s: f64, k: f64, r: f64, t: f64, sigma: f64, q: f64) -> bool {
    s.is_finite()
        && k.is_finite()
        && r.is_finite()
        && t.is_finite()
        && sigma.is_finite()
        && q.is_finite()
        && s > 0.0
        && k > 0.0
        && t >= 0.0
        && sigma >= 0.0
}

#[inline(always)]
fn price_degenerate(
    is_call: bool,
    s: f64,
    k: f64,
    r: f64,
    t: f64,
    q: f64,
    is_american: bool,
) -> f64 {
    let xi = if is_call { 1.0 } else { -1.0 };
    if t == 0.0 {
        return max0(xi * (s - k));
    }
    let f_t = xi * (s * (-q * t).exp() - k * (-r * t).exp());
    if !is_american {
        return max0(f_t);
    }
    let mut best = max0(xi * (s - k));
    if f_t > best {
        best = f_t;
    }
    if r != q && q != 0.0 {
        let ratio = (r * k) / (q * s);
        if ratio > 0.0 && ratio.is_finite() {
            let t_star = ratio.ln() / (r - q);
            if t_star > 0.0 && t_star < t {
                let ft = xi * (s * (-q * t_star).exp() - k * (-r * t_star).exp());
                if ft > best {
                    best = ft;
                }
            }
        }
    }
    best
}

#[inline(always)]
fn bs_from_d1_d2(xi: f64, f_disc: f64, k_disc: f64, d1: f64, d2: f64) -> f64 {
    if d2 > 12.0 {
        return if xi > 0.0 { max0(f_disc - k_disc) } else { 0.0 };
    }
    if d1 < -12.0 {
        return if xi < 0.0 { max0(k_disc - f_disc) } else { 0.0 };
    }
    unsafe {
        if f_disc >= k_disc {
            let put_val = max0(
                k_disc * 0.5 * erfc(d2 * INV_SQRT2) - f_disc * 0.5 * erfc(d1 * INV_SQRT2),
            );
            if xi < 0.0 {
                put_val
            } else {
                max0((f_disc - k_disc) + put_val)
            }
        } else {
            let call_val = max0(
                f_disc * 0.5 * erfc(-d1 * INV_SQRT2) - k_disc * 0.5 * erfc(-d2 * INV_SQRT2),
            );
            if xi > 0.0 {
                call_val
            } else {
                max0((k_disc - f_disc) + call_val)
            }
        }
    }
}

#[inline(always)]
fn bs_exact(xi: f64, s: f64, k: f64, r: f64, q: f64, sigma: f64, dt: f64) -> f64 {
    if dt <= 0.0 {
        return max0(xi * (s - k));
    }
    let disc_r = (-r * dt).exp();
    let disc_q = (-q * dt).exp();
    let f_disc = s * disc_q;
    let k_disc = k * disc_r;
    let vol_dt = sigma * dt.sqrt();
    if vol_dt <= 1e-12 {
        return max0(xi * (f_disc - k_disc));
    }
    let d1 = ((s / k).ln() + (r - q + 0.5 * sigma * sigma) * dt) / vol_dt;
    let d2 = d1 - vol_dt;
    bs_from_d1_d2(xi, f_disc, k_disc, d1, d2)
}

#[inline(always)]
fn is_merton_no_exercise(is_call: bool, r: f64, q: f64) -> bool {
    if is_call {
        q <= 0.0 && r >= 0.0
    } else {
        r <= 0.0 && q >= 0.0
    }
}

#[inline(always)]
fn is_perpetual_immediate_exercise(
    is_call: bool,
    s0: f64,
    k: f64,
    r: f64,
    q: f64,
    sigma: f64,
) -> bool {
    if is_call {
        if !(q > 0.0 && r >= 0.0) {
            return false;
        }
    } else if !(r > 0.0 && q >= 0.0) {
        return false;
    }

    let sig2 = sigma * sigma;
    if !(sig2 > 0.0 && sig2.is_finite()) {
        return false;
    }

    let inv_sig2 = 1.0 / sig2;
    let b = (r - q) * inv_sig2 - 0.5;
    let two_r_inv = (2.0 * r) * inv_sig2;
    let disc_arg = b * b + two_r_inv;
    if !(inv_sig2.is_finite()
        && b.is_finite()
        && two_r_inv.is_finite()
        && disc_arg.is_finite()
        && disc_arg >= 0.0)
    {
        return false;
    }

    let d = disc_arg.sqrt();
    if !d.is_finite() {
        return false;
    }

    if is_call {
        let beta_plus = if b <= 0.0 {
            -b + d
        } else {
            let denom = b + d;
            if !(denom > 0.0 && denom.is_finite()) {
                return false;
            }
            two_r_inv / denom
        };
        if !(beta_plus.is_finite() && beta_plus > 1.0 + 1e-12) {
            return false;
        }
        let s_star = k * (beta_plus / (beta_plus - 1.0));
        if !(s_star.is_finite() && s_star > 0.0) {
            return false;
        }
        s0 >= s_star * (1.0 + 1e-12)
    } else {
        let beta_minus = if b >= 0.0 {
            -(b + d)
        } else {
            let denom = d - b;
            if !(denom > 0.0 && denom.is_finite()) {
                return false;
            }
            -two_r_inv / denom
        };
        if !(beta_minus.is_finite() && beta_minus < -1e-12) {
            return false;
        }
        let s_star = k * (beta_minus / (beta_minus - 1.0));
        if !(s_star.is_finite() && s_star > 0.0) {
            return false;
        }
        s0 <= s_star * (1.0 - 1e-12)
    }
}

/// Compute European BS + rigorous min(Merton-sandwich, Kim-Jacka) EEP upper bound
/// with hoisted transcendentals (saves 2x-3x exp/log/sqrt calls vs separate BS calls).
#[inline(always)]
fn eval_eu_and_eep_ub(
    is_call: bool,
    s0: f64,
    k: f64,
    r: f64,
    q: f64,
    sigma: f64,
    t: f64,
) -> (f64, f64) {
    let xi = if is_call { 1.0 } else { -1.0 };
    let disc_r = (-r * t).exp();
    let disc_q = (-q * t).exp();
    let vol_t = sigma * t.sqrt();
    let half_sig2_t = 0.5 * sigma * sigma * t;

    let v_eu = if vol_t <= 1e-12 {
        max0(xi * (s0 * disc_q - k * disc_r))
    } else {
        let log_sk = (s0 / k).ln();
        let inv_vol = 1.0 / vol_t;
        let d1 = (log_sk + (r - q) * t + half_sig2_t) * inv_vol;
        bs_from_d1_d2(xi, s0 * disc_q, k * disc_r, d1, d1 - vol_t)
    };
    if !v_eu.is_finite() {
        return (v_eu, f64::NAN);
    }

    let v_ub = if vol_t <= 1e-12 {
        if is_call {
            max0(s0 - k * disc_r)
        } else {
            max0(k - s0 * disc_q)
        }
    } else {
        let log_sk = (s0 / k).ln();
        let inv_vol = 1.0 / vol_t;
        if is_call {
            let d1 = (log_sk + r * t + half_sig2_t) * inv_vol;
            bs_from_d1_d2(1.0, s0, k * disc_r, d1, d1 - vol_t)
        } else {
            let d1 = (log_sk - q * t + half_sig2_t) * inv_vol;
            bs_from_d1_d2(-1.0, s0 * disc_q, k, d1, d1 - vol_t)
        }
    };
    let b_merton = max0(v_ub - v_eu);

    let mut b_kim = f64::INFINITY;
    if is_call && r >= q && q > 0.0 {
        let k_eff = (r / q) * k;
        if k_eff > 0.0 && k_eff.is_finite() {
            let v_kim = if vol_t <= 1e-12 {
                max0(s0 - k_eff * disc_r)
            } else {
                let d1 = ((s0 / k_eff).ln() + r * t + half_sig2_t) / vol_t;
                bs_from_d1_d2(1.0, s0, k_eff * disc_r, d1, d1 - vol_t)
            };
            let cand = (q * t) * v_kim;
            if cand.is_finite() && cand >= 0.0 {
                b_kim = cand;
            }
        }
    } else if !is_call && q >= r && r > 0.0 {
        let k_eff = (r / q) * k;
        if k_eff > 0.0 && k_eff.is_finite() {
            let v_kim = if vol_t <= 1e-12 {
                max0(k_eff - s0 * disc_q)
            } else {
                let d1 = ((s0 / k_eff).ln() - q * t + half_sig2_t) / vol_t;
                bs_from_d1_d2(-1.0, s0 * disc_q, k_eff, d1, d1 - vol_t)
            };
            let cand = (q * t) * v_kim;
            if cand.is_finite() && cand >= 0.0 {
                b_kim = cand;
            }
        }
    }

    let ub = if b_merton.is_finite() {
        if b_kim.is_finite() && b_kim < b_merton {
            b_kim
        } else {
            b_merton
        }
    } else if b_kim.is_finite() {
        b_kim
    } else {
        f64::NAN
    };
    (v_eu, ub)
}

#[inline(always)]
fn can_prune_american(
    is_call: bool,
    r: f64,
    q: f64,
    dt: f64,
    u: f64,
    d: f64,
    p: f64,
    qp: f64,
) -> bool {
    if r < 0.0 || q < 0.0 {
        return false;
    }
    if !(d > 0.0 && d < 1.0 && u > 1.0) {
        return false;
    }
    if !(p > 0.0 && p < 1.0 && qp > 0.0 && qp < 1.0) {
        return false;
    }
    if is_call {
        if q * dt < 1e-12 || q * dt * (u - 1.0) < 1e-12 {
            return false;
        }
    } else if r * dt < 1e-12 || r * dt * (1.0 - 1.0 / u) < 1e-12 {
        return false;
    }
    true
}

// =============================================================================
// Stabilized Peizer-Pratt Method 2 (v06) + Cancellation-Free Tian (v05)
// =============================================================================

#[inline(always)]
fn pp_method2_tail(z: f64, nsteps: usize) -> (f64, f64, f64, f64, f64) {
    let n_d = nsteps as f64;
    let denom = n_d + (1.0 / 3.0) + 0.1 / (n_d + 1.0);
    let c = z / denom;
    let alpha = c * c * (n_d + (1.0 / 6.0));

    let (big, small, log_big, log_small) = if alpha == 0.0 {
        (0.5, 0.5, -LN2, -LN2)
    } else if alpha < 700.0 {
        let e_alpha = (-alpha).exp();
        let mut one_minus_e = -(-alpha).exp_m1();
        if one_minus_e < 0.0 {
            one_minus_e = 0.0;
        }
        let s = one_minus_e.sqrt();
        let one_plus_s = 1.0 + s;
        let b = 0.5 * one_plus_s;
        let sm = e_alpha / (2.0 * one_plus_s);
        let lb = b.ln();
        let lsm = -alpha - (2.0 * one_plus_s).ln();
        (b, sm, lb, lsm)
    } else {
        (1.0, 0.0, 0.0, -alpha - LN4)
    };

    if z >= 0.0 {
        (big, small, log_big, log_small, alpha)
    } else {
        (small, big, log_small, log_big, alpha)
    }
}

#[inline(always)]
fn lr_params(
    s0: f64,
    k: f64,
    r: f64,
    q: f64,
    sigma: f64,
    t: f64,
    nsteps: usize,
) -> Option<(f64, f64, f64, f64)> {
    if nsteps < 1 || (nsteps & 1) == 0 {
        return None;
    }
    let dt = t / (nsteps as f64);
    let nu = sigma * t.sqrt();
    if !nu.is_finite() || nu <= 0.0 {
        return None;
    }
    let d1 = ((s0 / k).ln() + (r - q + 0.5 * sigma * sigma) * t) / nu;
    let d2 = d1 - nu;
    if !(d1.is_finite() && d2.is_finite()) {
        return None;
    }

    let (mut p, mut qp, log_p, log_qp, alpha2) = pp_method2_tail(d2, nsteps);
    let (p1, qp1, log_p1, log_qp1, alpha1) = pp_method2_tail(d1, nsteps);

    let m = ((r - q) * dt).exp();
    if !(m.is_finite() && m > 0.0) {
        return None;
    }

    let (u, d) = if alpha1 < 700.0
        && alpha2 < 700.0
        && p > 0.0
        && qp > 0.0
        && p1 > 0.0
        && qp1 > 0.0
    {
        (m * (p1 / p), m * (qp1 / qp))
    } else {
        let u_val = m * (log_p1 - log_p).exp();
        let d_val = m * (log_qp1 - log_qp).exp();
        if qp == 0.0 && p >= qp {
            p = 1.0;
            qp = 0.0;
        } else if p == 0.0 && qp >= p {
            p = 0.0;
            qp = 1.0;
        }
        (u_val, d_val)
    };

    if !(u.is_finite()
        && d.is_finite()
        && p.is_finite()
        && qp.is_finite()
        && d > 0.0
        && u > d
        && (0.0..=1.0).contains(&p)
        && (0.0..=1.0).contains(&qp))
    {
        return None;
    }
    Some((u, d, p, qp))
}

#[inline(always)]
fn tian_params(r: f64, q: f64, sigma: f64, dt: f64) -> Option<(f64, f64, f64, f64)> {
    if !(r.is_finite() && q.is_finite() && sigma.is_finite() && dt.is_finite()) {
        return None;
    }
    if sigma <= 0.0 || dt <= 0.0 {
        return None;
    }
    let sig2_dt = sigma * sigma * dt;
    if !sig2_dt.is_finite() || sig2_dt <= 0.0 {
        return None;
    }
    let m = ((r - q) * dt).exp();
    let w = sig2_dt.exp_m1();
    if !(m.is_finite() && m > 0.0 && w.is_finite() && w > 0.0) {
        return None;
    }
    let r4 = (w + 4.0).sqrt();
    let sw = w.sqrt();
    let s = sw * r4;
    let one_plus_w = 1.0 + w;
    let two_plus_w_plus_s = 2.0 + w + s;

    let u = 0.5 * m * one_plus_w * two_plus_w_plus_s;
    let d = (2.0 * m * one_plus_w) / two_plus_w_plus_s;
    let denom_factor = one_plus_w * r4;
    let p = 2.0 / (denom_factor * (denom_factor + sw * (3.0 + w)));
    let qp = 1.0 - p;

    if !(u.is_finite()
        && d.is_finite()
        && p.is_finite()
        && qp.is_finite()
        && d > 0.0
        && u > d
        && p > 0.0
        && p < 1.0)
    {
        return None;
    }
    Some((u, d, p, qp))
}

#[inline(always)]
unsafe fn fill_general_spot_tables(
    s0: f64,
    log_s0: f64,
    u: f64,
    d: f64,
    log_d: f64,
    log_ratio: f64,
    n_top: usize,
    d_pow: *mut f64,
    ratio_pow: *mut f64,
) {
    let ratio = u / d;
    let mut cur_d = s0;
    let mut cur_r = 1.0;
    *d_pow.add(0) = cur_d;
    *ratio_pow.add(0) = cur_r;
    for i in 1..=n_top {
        if (i & 63) == 0 {
            let fi = i as f64;
            cur_d = (log_s0 + fi * log_d).exp();
            cur_r = (fi * log_ratio).exp();
        } else {
            cur_d *= d;
            cur_r *= ratio;
        }
        *d_pow.add(i) = cur_d;
        *ratio_pow.add(i) = cur_r;
    }
}

// =============================================================================
// Step 11 + Step 14 OTM Tolerance & Halo Initialization
// =============================================================================

#[inline(always)]
fn compute_otm_c_eff(
    use_adaptive: bool,
    use_truncation: bool,
    otm_eps_mode: i32,
    otm_eps: f64,
    otm_eta: f64,
    tol: f64,
    tol_mode_id: i32,
    l2_n_ref: f64,
    n_min: usize,
    n_max: usize,
) -> f64 {
    if !use_truncation || otm_eps_mode == OTM_EPS_ZERO || otm_eps <= 0.0 {
        return 0.0;
    }
    if !use_adaptive || otm_eps_mode == OTM_EPS_FIXED {
        return otm_eps;
    }

    let n0 = n_min;
    let n1 = (2 * n0 + 1).min(n_max);
    let n2 = (2 * n1 + 1).min(n_max);

    let tau_first = if tol_mode_id == 0 {
        (tol / l2_n_ref) * (n2 as f64)
    } else {
        tol
    };

    let denom = if otm_eps_mode == OTM_EPS_INV_N2 {
        let mut d = 1.0 / ((n1 - n0) as f64);
        if n2 > n1 {
            d += 1.0 / ((n2 - n1) as f64);
        }
        d
    } else {
        let mut d = 1.0 / ((n0 as f64) * ((n1 - n0) as f64));
        if n2 > n1 {
            d += 1.0 / ((n1 as f64) * ((n2 - n1) as f64));
        }
        d
    };

    let coupled = (otm_eta * tau_first) / denom;
    if otm_eps < coupled {
        otm_eps
    } else {
        coupled
    }
}

#[inline(always)]
fn compute_otm_eps(
    otm_c_eff: f64,
    eps_mode: i32,
    nsteps: usize,
    s0: f64,
    k: f64,
    r: f64,
    t: f64,
) -> f64 {
    if eps_mode == OTM_EPS_ZERO || otm_c_eff <= 0.0 {
        return 0.0;
    }
    let n_d = nsteps as f64;
    let mut eps_val = if eps_mode == OTM_EPS_INV_N2 {
        let e = otm_c_eff / (n_d * n_d);
        let cap = 1e-6 * if s0 < k { s0 } else { k };
        if e > cap { cap } else { e }
    } else if eps_mode == OTM_EPS_INV_N3 {
        let e = otm_c_eff / (n_d * n_d * n_d);
        let cap = 1e-6 * if s0 < k { s0 } else { k };
        if e > cap { cap } else { e }
    } else {
        otm_c_eff
    };

    if r < 0.0 {
        let rate_scale = (r * t).exp();
        if rate_scale.is_finite() && rate_scale > 0.0 {
            eps_val *= rate_scale;
        } else {
            eps_val = 0.0;
        }
    }
    eps_val
}

#[inline(always)]
unsafe fn init_terminal_put_otm_halo(
    k_strike: f64,
    log_s0: f64,
    log_k: f64,
    log_d: f64,
    log_ratio: f64,
    nsteps: usize,
    eps_eff: f64,
    halo_w: usize,
    d_pow: *const f64,
    ratio_pow: *const f64,
    v: *mut f64,
) -> isize {
    let s_base = *d_pow.add(nsteps);
    let mut k_hi: isize;

    if log_ratio > 0.0 {
        let k_cross_d = ((log_k - log_s0 - (nsteps as f64) * log_d) / log_ratio).floor();
        if k_cross_d < 0.0 {
            k_hi = -1;
        } else if k_cross_d >= (nsteps as f64) {
            k_hi = nsteps as isize;
        } else {
            k_hi = k_cross_d as isize;
        }
        while k_hi < (nsteps as isize)
            && (k_strike - s_base * *ratio_pow.add((k_hi + 1) as usize)) > 0.0
        {
            k_hi += 1;
        }
        while k_hi >= 0 && (k_strike - s_base * *ratio_pow.add(k_hi as usize)) <= 0.0 {
            k_hi -= 1;
        }
    } else {
        k_hi = nsteps as isize;
        while k_hi >= 0 && (k_strike - s_base * *ratio_pow.add(k_hi as usize)) <= 0.0 {
            k_hi -= 1;
        }
    }

    while k_hi >= 0 && (k_strike - s_base * *ratio_pow.add(k_hi as usize)) <= eps_eff {
        k_hi -= 1;
    }

    if k_hi < 0 {
        return -1;
    }

    let kh = k_hi as usize;
    for k in 0..=kh {
        *v.add(k) = k_strike - s_base * *ratio_pow.add(k);
    }
    let halo_end = (kh + halo_w).min(nsteps);
    for k in (kh + 1)..=halo_end {
        *v.add(k) = 0.0;
    }
    k_hi
}

#[inline(always)]
unsafe fn init_terminal_call_otm_halo(
    k_strike: f64,
    log_s0: f64,
    log_k: f64,
    log_d: f64,
    log_ratio: f64,
    nsteps: usize,
    eps_eff: f64,
    halo_w: usize,
    d_pow: *const f64,
    ratio_pow: *const f64,
    v: *mut f64,
) -> usize {
    let s_base = *d_pow.add(nsteps);
    let mut k_lo: usize;

    if log_ratio > 0.0 {
        let k_cross_d = ((log_k - log_s0 - (nsteps as f64) * log_d) / log_ratio).ceil();
        if k_cross_d <= 0.0 {
            k_lo = 0;
        } else if k_cross_d > (nsteps as f64) {
            k_lo = nsteps + 1;
        } else {
            k_lo = k_cross_d as usize;
        }
        while k_lo > 0 && (s_base * *ratio_pow.add(k_lo - 1) - k_strike) > 0.0 {
            k_lo -= 1;
        }
        while k_lo <= nsteps && (s_base * *ratio_pow.add(k_lo) - k_strike) <= 0.0 {
            k_lo += 1;
        }
    } else {
        k_lo = 0;
        while k_lo <= nsteps && (s_base * *ratio_pow.add(k_lo) - k_strike) <= 0.0 {
            k_lo += 1;
        }
    }

    while k_lo <= nsteps && (s_base * *ratio_pow.add(k_lo) - k_strike) <= eps_eff {
        k_lo += 1;
    }

    if k_lo > nsteps {
        return nsteps + 1;
    }

    for k in k_lo..=nsteps {
        *v.add(k) = s_base * *ratio_pow.add(k) - k_strike;
    }
    let halo_lo = k_lo.saturating_sub(halo_w);
    for k in halo_lo..k_lo {
        *v.add(k) = 0.0;
    }
    k_lo
}

// =============================================================================
// Explicit Hand-Crafted AVX2 + FMA Horizontal K-Step Continuation Sweeps
// =============================================================================

#[inline(always)]
fn compute_fused_weights(w_u: f64, w_d: f64, fuse_k: i32) -> Option<[f64; 5]> {
    if !(fuse_k >= 2 && (1e-70..=1e70).contains(&w_u) && (1e-70..=1e70).contains(&w_d)) {
        return None;
    }
    let wd2 = w_d * w_d;
    let wu2 = w_u * w_u;
    let res = if fuse_k == 4 {
        [
            wd2 * wd2,
            4.0 * wd2 * w_d * w_u,
            6.0 * wd2 * wu2,
            4.0 * w_d * wu2 * w_u,
            wu2 * wu2,
        ]
    } else if fuse_k == 3 {
        [
            wd2 * w_d,
            3.0 * wd2 * w_u,
            3.0 * w_d * wu2,
            wu2 * w_u,
            0.0,
        ]
    } else {
        [wd2, 2.0 * w_d * w_u, wu2, 0.0, 0.0]
    };

    for &w in &res {
        if !w.is_finite() {
            return None;
        }
    }
    Some(res)
}

#[cfg(all(target_arch = "x86_64", target_feature = "avx2", target_feature = "fma"))]
#[inline(always)]
unsafe fn step1_sweep_avx2(v: *mut f64, j_lo: usize, j_hi: usize, w_u: f64, w_d: f64) {
    let mut p = v.add(j_lo);
    let end = v.add(j_hi);
    let vwu = _mm256_set1_pd(w_u);
    let vwd = _mm256_set1_pd(w_d);

    if j_hi >= j_lo + 8 {
        let end8 = end.sub(8);
        let mut a0 = _mm256_loadu_pd(p);
        while p <= end8 {
            let a1 = _mm256_loadu_pd(p.add(1));
            let b0 = _mm256_loadu_pd(p.add(4));
            let b1 = _mm256_loadu_pd(p.add(5));
            let next_a0 = _mm256_loadu_pd(p.add(8));
            let r0 = _mm256_fmadd_pd(vwu, a1, _mm256_mul_pd(vwd, a0));
            let r1 = _mm256_fmadd_pd(vwu, b1, _mm256_mul_pd(vwd, b0));
            _mm256_storeu_pd(p, r0);
            _mm256_storeu_pd(p.add(4), r1);
            a0 = next_a0;
            p = p.add(8);
        }
    }
    if p.add(4) <= end {
        let a0 = _mm256_loadu_pd(p);
        let a1 = _mm256_loadu_pd(p.add(1));
        _mm256_storeu_pd(p, _mm256_fmadd_pd(vwu, a1, _mm256_mul_pd(vwd, a0)));
        p = p.add(4);
    }
    while p < end {
        *p = w_u.mul_add(*p.add(1), w_d * *p);
        p = p.add(1);
    }
}

#[cfg(all(target_arch = "x86_64", target_feature = "avx2", target_feature = "fma"))]
#[inline(always)]
unsafe fn fuse4_sweep_avx2(v: *mut f64, j_lo: usize, j_hi: usize, w: &[f64; 5]) {
    let mut p = v.add(j_lo);
    let end = v.add(j_hi);
    let vw0 = _mm256_set1_pd(w[0]);
    let vw1 = _mm256_set1_pd(w[1]);
    let vw2 = _mm256_set1_pd(w[2]);
    let vw3 = _mm256_set1_pd(w[3]);
    let vw4 = _mm256_set1_pd(w[4]);

    if j_hi >= j_lo + 8 {
        let end8 = end.sub(8);
        let mut a0 = _mm256_loadu_pd(p);
        while p <= end8 {
            let b0 = _mm256_loadu_pd(p.add(4));
            let b4 = _mm256_loadu_pd(p.add(8));

            let p01_a = _mm256_fmadd_pd(vw1, _mm256_loadu_pd(p.add(1)), _mm256_mul_pd(vw0, a0));
            let p23_a = _mm256_fmadd_pd(
                vw3,
                _mm256_loadu_pd(p.add(3)),
                _mm256_mul_pd(vw2, _mm256_loadu_pd(p.add(2))),
            );
            let res_a = _mm256_fmadd_pd(vw4, b0, _mm256_add_pd(p01_a, p23_a));

            let p01_b = _mm256_fmadd_pd(vw1, _mm256_loadu_pd(p.add(5)), _mm256_mul_pd(vw0, b0));
            let p23_b = _mm256_fmadd_pd(
                vw3,
                _mm256_loadu_pd(p.add(7)),
                _mm256_mul_pd(vw2, _mm256_loadu_pd(p.add(6))),
            );
            let res_b = _mm256_fmadd_pd(vw4, b4, _mm256_add_pd(p01_b, p23_b));

            _mm256_storeu_pd(p, res_a);
            _mm256_storeu_pd(p.add(4), res_b);

            a0 = b4;
            p = p.add(8);
        }
    }
    if p.add(4) <= end {
        let a0 = _mm256_loadu_pd(p);
        let a4 = _mm256_loadu_pd(p.add(4));
        let p01 = _mm256_fmadd_pd(vw1, _mm256_loadu_pd(p.add(1)), _mm256_mul_pd(vw0, a0));
        let p23 = _mm256_fmadd_pd(
            vw3,
            _mm256_loadu_pd(p.add(3)),
            _mm256_mul_pd(vw2, _mm256_loadu_pd(p.add(2))),
        );
        _mm256_storeu_pd(p, _mm256_fmadd_pd(vw4, a4, _mm256_add_pd(p01, p23)));
        p = p.add(4);
    }
    while p < end {
        let p01 = w[1].mul_add(*p.add(1), w[0] * *p);
        let p23 = w[3].mul_add(*p.add(3), w[2] * *p.add(2));
        *p = w[4].mul_add(*p.add(4), p01 + p23);
        p = p.add(1);
    }
}

#[cfg(all(target_arch = "x86_64", target_feature = "avx2", target_feature = "fma"))]
#[cold]
#[inline(never)]
unsafe fn fuse3_sweep_avx2(v: *mut f64, j_lo: usize, j_hi: usize, w: &[f64; 5]) {
    let mut p = v.add(j_lo);
    let end = v.add(j_hi);
    let vw0 = _mm256_set1_pd(w[0]);
    let vw1 = _mm256_set1_pd(w[1]);
    let vw2 = _mm256_set1_pd(w[2]);
    let vw3 = _mm256_set1_pd(w[3]);

    while p.add(4) <= end {
        let p01 = _mm256_fmadd_pd(vw1, _mm256_loadu_pd(p.add(1)), _mm256_mul_pd(vw0, _mm256_loadu_pd(p)));
        let p23 = _mm256_fmadd_pd(vw3, _mm256_loadu_pd(p.add(3)), _mm256_mul_pd(vw2, _mm256_loadu_pd(p.add(2))));
        _mm256_storeu_pd(p, _mm256_add_pd(p01, p23));
        p = p.add(4);
    }
    while p < end {
        let p01 = w[1].mul_add(*p.add(1), w[0] * *p);
        let p23 = w[3].mul_add(*p.add(3), w[2] * *p.add(2));
        *p = p01 + p23;
        p = p.add(1);
    }
}

#[cfg(all(target_arch = "x86_64", target_feature = "avx2", target_feature = "fma"))]
#[cold]
#[inline(never)]
unsafe fn fuse2_sweep_avx2(v: *mut f64, j_lo: usize, j_hi: usize, w: &[f64; 5]) {
    let mut p = v.add(j_lo);
    let end = v.add(j_hi);
    let vw0 = _mm256_set1_pd(w[0]);
    let vw1 = _mm256_set1_pd(w[1]);
    let vw2 = _mm256_set1_pd(w[2]);

    while p.add(4) <= end {
        let p01 = _mm256_fmadd_pd(vw1, _mm256_loadu_pd(p.add(1)), _mm256_mul_pd(vw0, _mm256_loadu_pd(p)));
        _mm256_storeu_pd(p, _mm256_fmadd_pd(vw2, _mm256_loadu_pd(p.add(2)), p01));
        p = p.add(4);
    }
    while p < end {
        let p01 = w[1].mul_add(*p.add(1), w[0] * *p);
        *p = w[2].mul_add(*p.add(2), p01);
        p = p.add(1);
    }
}

#[inline(always)]
unsafe fn step1_sweep(v: *mut f64, j_lo: usize, j_hi: usize, w_u: f64, w_d: f64, _use_avx2: bool) {
    if j_lo >= j_hi {
        return;
    }
    #[cfg(all(target_arch = "x86_64", target_feature = "avx2", target_feature = "fma"))]
    {
        step1_sweep_avx2(v, j_lo, j_hi, w_u, w_d);
        return;
    }
    #[cfg(not(all(target_arch = "x86_64", target_feature = "avx2", target_feature = "fma")))]
    {
        for j in j_lo..j_hi {
            *v.add(j) = w_u.mul_add(*v.add(j + 1), w_d * *v.add(j));
        }
    }
}

#[inline(always)]
unsafe fn fuse_dispatch_sweep(
    v: *mut f64,
    j_lo: usize,
    j_hi: usize,
    fuse_k: usize,
    w: &[f64; 5],
    _use_avx2: bool,
) {
    if j_lo >= j_hi {
        return;
    }
    #[cfg(all(target_arch = "x86_64", target_feature = "avx2", target_feature = "fma"))]
    {
        if fuse_k == 4 {
            fuse4_sweep_avx2(v, j_lo, j_hi, w);
        } else if fuse_k == 3 {
            fuse3_sweep_avx2(v, j_lo, j_hi, w);
        } else {
            fuse2_sweep_avx2(v, j_lo, j_hi, w);
        }
        return;
    }
    #[cfg(not(all(target_arch = "x86_64", target_feature = "avx2", target_feature = "fma")))]
    {
        if fuse_k == 4 {
            for j in j_lo..j_hi {
                let p01 = w[1].mul_add(*v.add(j + 1), w[0] * *v.add(j));
                let p23 = w[3].mul_add(*v.add(j + 3), w[2] * *v.add(j + 2));
                *v.add(j) = w[4].mul_add(*v.add(j + 4), p01 + p23);
            }
        } else if fuse_k == 3 {
            for j in j_lo..j_hi {
                let p01 = w[1].mul_add(*v.add(j + 1), w[0] * *v.add(j));
                let p23 = w[3].mul_add(*v.add(j + 3), w[2] * *v.add(j + 2));
                *v.add(j) = p01 + p23;
            }
        } else {
            for j in j_lo..j_hi {
                let p01 = w[1].mul_add(*v.add(j + 1), w[0] * *v.add(j));
                *v.add(j) = w[2].mul_add(*v.add(j + 2), p01);
            }
        }
    }
}

#[inline(never)]
unsafe fn pure_cont_tail_otm_fused(
    v: *mut f64,
    mut m: usize,
    is_call: bool,
    use_truncation: bool,
    eps_eff: f64,
    mut k_hi: isize,
    mut k_lo: usize,
    halo_w: usize,
    w_u: f64,
    w_d: f64,
    can_fuse: bool,
    fuse_k: usize,
    fw: &[f64; 5],
    use_avx2: bool,
) {
    if !is_call {
        if can_fuse {
            while m >= fuse_k {
                let mut upper_k = (m - fuse_k) as isize;
                if use_truncation && k_hi < upper_k {
                    upper_k = k_hi;
                }
                if upper_k < 0 {
                    *v.add(0) = 0.0;
                    return;
                }
                fuse_dispatch_sweep(v, 0, (upper_k + 1) as usize, fuse_k, fw, use_avx2);
                m -= fuse_k;
                if use_truncation && m > 0 {
                    k_hi = upper_k;
                    while k_hi >= 0 && *v.add(k_hi as usize) <= eps_eff {
                        k_hi -= 1;
                    }
                    let start = (k_hi + 1) as usize;
                    let halo_end = (start + halo_w - 1).min(m);
                    if start <= halo_end {
                        for h in start..=halo_end {
                            *v.add(h) = 0.0;
                        }
                    }
                }
            }
        }
        while m > 0 {
            m -= 1;
            let upper_k = if !use_truncation || (m as isize) < k_hi {
                m as isize
            } else {
                k_hi
            };
            if upper_k < 0 {
                *v.add(0) = 0.0;
                return;
            }
            step1_sweep(v, 0, (upper_k + 1) as usize, w_u, w_d, use_avx2);
            if use_truncation && m > 0 {
                k_hi = upper_k;
                while k_hi >= 0 && *v.add(k_hi as usize) <= eps_eff {
                    k_hi -= 1;
                }
                let nxt = (k_hi + 1) as usize;
                if nxt <= m {
                    *v.add(nxt) = 0.0;
                }
            }
        }
    } else {
        if can_fuse {
            while m >= fuse_k {
                let lo_k = if use_truncation && k_lo > fuse_k {
                    k_lo - fuse_k
                } else {
                    0
                };
                if lo_k > m - fuse_k {
                    *v.add(0) = 0.0;
                    return;
                }
                fuse_dispatch_sweep(v, lo_k, m - fuse_k + 1, fuse_k, fw, use_avx2);
                m -= fuse_k;
                if use_truncation && m > 0 {
                    k_lo = lo_k;
                    while k_lo <= m && *v.add(k_lo) <= eps_eff {
                        k_lo += 1;
                    }
                    let halo_lo = k_lo.saturating_sub(halo_w);
                    for h in halo_lo..k_lo {
                        *v.add(h) = 0.0;
                    }
                }
            }
        }
        while m > 0 {
            m -= 1;
            let lo_k = if use_truncation && k_lo > 0 {
                k_lo - 1
            } else {
                0
            };
            if lo_k > m {
                *v.add(0) = 0.0;
                return;
            }
            step1_sweep(v, lo_k, m + 1, w_u, w_d, use_avx2);
            if use_truncation && m > 0 {
                k_lo = lo_k;
                while k_lo <= m && *v.add(k_lo) <= eps_eff {
                    k_lo += 1;
                }
                if k_lo > 0 {
                    *v.add(k_lo - 1) = 0.0;
                }
            }
        }
    }
}

// =============================================================================
// Stacked Single-Tree Kernel (Exact Parity with v14_lr_stacked_all.pyx)
// =============================================================================

#[cold]
#[inline(never)]
unsafe fn price_log_space_single_stacked(
    is_call: bool,
    k_strike: f64,
    w_u: f64,
    w_d: f64,
    log_s0: f64,
    log_u: f64,
    log_d: f64,
    nsteps: usize,
    is_american: bool,
    can_fuse: bool,
    fuse_k: usize,
    fw: &[f64; 5],
    use_avx2: bool,
    v: *mut f64,
) -> (f64, f64) {
    let dl = log_u - log_d;
    let l0_s = log_s0 + (nsteps as f64) * log_d;
    if is_call {
        for k in 0..=nsteps {
            *v.add(k) = max0((l0_s + (k as f64) * dl).exp() - k_strike);
        }
    } else {
        for k in 0..=nsteps {
            *v.add(k) = max0(k_strike - (l0_s + (k as f64) * dl).exp());
        }
    }

    let cont0: f64;
    if is_american {
        if is_call {
            for step in (1..nsteps).rev() {
                let l0 = log_s0 + (step as f64) * log_d;
                for k in 0..=step {
                    let cont = w_u.mul_add(*v.add(k + 1), w_d * *v.add(k));
                    let intr = (l0 + (k as f64) * dl).exp() - k_strike;
                    *v.add(k) = if cont < intr { intr } else { cont };
                }
            }
            let cont = w_u.mul_add(*v.add(1), w_d * *v.add(0));
            cont0 = cont;
            let intr = log_s0.exp() - k_strike;
            *v.add(0) = if cont < intr { intr } else { cont };
        } else {
            for step in (1..nsteps).rev() {
                let l0 = log_s0 + (step as f64) * log_d;
                for k in 0..=step {
                    let cont = w_u.mul_add(*v.add(k + 1), w_d * *v.add(k));
                    let intr = k_strike - (l0 + (k as f64) * dl).exp();
                    *v.add(k) = if cont < intr { intr } else { cont };
                }
            }
            let cont = w_u.mul_add(*v.add(1), w_d * *v.add(0));
            cont0 = cont;
            let intr = k_strike - log_s0.exp();
            *v.add(0) = if cont < intr { intr } else { cont };
        }
    } else {
        pure_cont_tail_otm_fused(
            v,
            nsteps,
            is_call,
            false,
            0.0,
            nsteps as isize,
            0,
            1,
            w_u,
            w_d,
            can_fuse,
            fuse_k,
            fw,
            use_avx2,
        );
        cont0 = *v.add(0);
    }

    (*v.add(0), cont0)
}

#[derive(Clone, Copy)]
struct EvalConfig {
    nsteps: usize,
    n_half: usize,
    n_min: usize,
    n_max: usize,
    tol: f64,
    l2_n_ref: f64,
    kappa_dv: f64,
    otm_c_eff: f64,
    is_american: bool,
    use_boundary: bool,
    use_adaptive: bool,
    tol_mode_id: i32,
    use_analytic_sc: bool,
    use_root_cont_guard: bool,
    pp_plateau_fallback: bool,
    use_truncation: bool,
    otm_eps_mode_id: i32,
    fuse_k: usize,
    min_fuse_len: usize,
    fuse_zone3: bool,
    use_avx2: bool,
}

unsafe fn stacked_tree_single(
    is_call: bool,
    s0: f64,
    k_strike: f64,
    r: f64,
    t: f64,
    sigma: f64,
    q: f64,
    nsteps: usize,
    cfg: &EvalConfig,
    force_tian: bool,
    check_pp_plateau: bool,
    v: *mut f64,
    d_pow: *mut f64,
    ratio_pow: *mut f64,
) -> (f64, f64, i32) {
    let xi = if is_call { 1.0 } else { -1.0 };
    let dt = t / (nsteps as f64);

    let mut used_tian: i32 = 0;
    let (mut u, mut d, mut p, mut qp) = if force_tian {
        match tian_params(r, q, sigma, dt) {
            Some(vals) => {
                used_tian = 1;
                vals
            }
            None => return (f64::NAN, f64::NAN, 0),
        }
    } else {
        match lr_params(s0, k_strike, r, q, sigma, t, nsteps) {
            Some(vals) => vals,
            None => match tian_params(r, q, sigma, dt) {
                Some(vals) => {
                    used_tian = 1;
                    vals
                }
                None => return (f64::NAN, f64::NAN, 0),
            },
        }
    };

    if !force_tian && used_tian == 0 && check_pp_plateau && (p < 1e-6 || qp < 1e-6) {
        if let Some((u_t, d_t, p_t, qp_t)) = tian_params(r, q, sigma, dt) {
            let log_u_t = u_t.ln();
            let log_d_t = d_t.ln();
            if log_u_t.is_finite() && log_d_t.is_finite() {
                let ls0 = s0.ln();
                let mut max_log_t = ls0 + (nsteps as f64) * if log_u_t > 0.0 { log_u_t } else { 0.0 };
                let cand = ls0 + (nsteps as f64) * log_d_t;
                if cand > max_log_t {
                    max_log_t = cand;
                }
                if max_log_t <= 700.0 {
                    u = u_t;
                    d = d_t;
                    p = p_t;
                    qp = qp_t;
                    used_tian = 2;
                }
            }
        }
    }

    let disc = (-r * dt).exp();
    let w_u = disc * p;
    let w_d = disc * qp;
    if !(disc.is_finite() && w_u.is_finite() && w_d.is_finite()) {
        return (f64::NAN, f64::NAN, used_tian);
    }

    let log_s0 = s0.ln();
    let log_k = k_strike.ln();
    let log_u = u.ln();
    let log_d = d.ln();
    let log_ratio = log_u - log_d;
    if !(log_s0.is_finite()
        && log_k.is_finite()
        && log_u.is_finite()
        && log_d.is_finite()
        && log_ratio.is_finite())
    {
        return (f64::NAN, f64::NAN, used_tian);
    }

    let n_f = nsteps as f64;
    let mut max_log_s = log_s0 + n_f * if log_u > 0.0 { log_u } else { 0.0 };
    let cand = log_s0 + n_f * log_d;
    if cand > max_log_s {
        max_log_s = cand;
    }
    if max_log_s > 700.0 {
        return (f64::NAN, f64::NAN, used_tian);
    }

    let eff_american = cfg.is_american && !(cfg.use_boundary && is_merton_no_exercise(is_call, r, q));
    let (can_fuse, fw) = match compute_fused_weights(w_u, w_d, cfg.fuse_k as i32) {
        Some(w) => (true, w),
        None => (false, [0.0; 5]),
    };
    let fuse_k = cfg.fuse_k;
    let halo_w = if can_fuse { fuse_k } else { 1 };
    let eff_min_fuse = cfg.min_fuse_len.max(fuse_k);

    let min_log_s = log_s0 + n_f * log_d;
    if n_f * log_ratio.abs() > 680.0 || min_log_s < -680.0 {
        let (vres, c0) = price_log_space_single_stacked(
            is_call,
            k_strike,
            w_u,
            w_d,
            log_s0,
            log_u,
            log_d,
            nsteps,
            eff_american,
            can_fuse,
            fuse_k,
            &fw,
            cfg.use_avx2,
            v,
        );
        return (if vres.is_finite() { vres } else { f64::NAN }, c0, used_tian);
    }

    let eps_eff = if cfg.use_truncation {
        compute_otm_eps(cfg.otm_c_eff, cfg.otm_eps_mode_id, nsteps, s0, k_strike, r, t)
    } else {
        0.0
    };

    fill_general_spot_tables(s0, log_s0, u, d, log_d, log_ratio, nsteps, d_pow, ratio_pow);

    // Path 1: European / Merton no-exercise
    if !eff_american {
        let can_otm_euro = cfg.use_truncation
            && (d > 0.0 && u > d && w_u >= 0.0 && w_d >= 0.0)
            && !(cfg.is_american && q < 0.0);
        if can_otm_euro {
            if is_call {
                let k_lo = init_terminal_call_otm_halo(
                    k_strike, log_s0, log_k, log_d, log_ratio, nsteps, eps_eff, halo_w,
                    d_pow, ratio_pow, v,
                );
                if k_lo > nsteps {
                    return (if cfg.is_american { max0(s0 - k_strike) } else { 0.0 }, 0.0, used_tian);
                }
                pure_cont_tail_otm_fused(
                    v, nsteps, true, true, eps_eff, 0, k_lo, halo_w,
                    w_u, w_d, can_fuse, fuse_k, &fw, cfg.use_avx2,
                );
            } else {
                let k_hi = init_terminal_put_otm_halo(
                    k_strike, log_s0, log_k, log_d, log_ratio, nsteps, eps_eff, halo_w,
                    d_pow, ratio_pow, v,
                );
                if k_hi < 0 {
                    return (if cfg.is_american { max0(k_strike - s0) } else { 0.0 }, 0.0, used_tian);
                }
                pure_cont_tail_otm_fused(
                    v, nsteps, false, true, eps_eff, k_hi, 0, halo_w,
                    w_u, w_d, can_fuse, fuse_k, &fw, cfg.use_avx2,
                );
            }
        } else {
            let s_base = *d_pow.add(nsteps);
            if is_call {
                for k in 0..=nsteps {
                    *v.add(k) = max0(s_base * *ratio_pow.add(k) - k_strike);
                }
            } else {
                for k in 0..=nsteps {
                    *v.add(k) = max0(k_strike - s_base * *ratio_pow.add(k));
                }
            }
            pure_cont_tail_otm_fused(
                v, nsteps, is_call, false, 0.0, nsteps as isize, 0, 1,
                w_u, w_d, can_fuse, fuse_k, &fw, cfg.use_avx2,
            );
        }

        let v0 = *v.add(0);
        if !v0.is_finite() {
            return (f64::NAN, v0, used_tian);
        }
        let out_v = if cfg.is_american {
            clamp_lower(v0, max0(xi * (s0 - k_strike)))
        } else {
            v0
        };
        return (out_v, v0, used_tian);
    }

    let do_prune = cfg.use_boundary && can_prune_american(is_call, r, q, dt, u, d, p, qp);

    // Path 3: Unpruned American fallback
    if !do_prune {
        let s_base_n = *d_pow.add(nsteps);
        let cont0: f64;
        if is_call {
            for k in 0..=nsteps {
                *v.add(k) = max0(s_base_n * *ratio_pow.add(k) - k_strike);
            }
            for step in (1..nsteps).rev() {
                let s_base = *d_pow.add(step);
                for k in 0..=step {
                    let cont = w_u.mul_add(*v.add(k + 1), w_d * *v.add(k));
                    let intr = s_base * *ratio_pow.add(k) - k_strike;
                    *v.add(k) = if cont < intr { intr } else { cont };
                }
            }
            let cont = w_u.mul_add(*v.add(1), w_d * *v.add(0));
            cont0 = cont;
            let intr = *d_pow.add(0) * *ratio_pow.add(0) - k_strike;
            *v.add(0) = if cont < intr { intr } else { cont };
        } else {
            for k in 0..=nsteps {
                *v.add(k) = max0(k_strike - s_base_n * *ratio_pow.add(k));
            }
            for step in (1..nsteps).rev() {
                let s_base = *d_pow.add(step);
                for k in 0..=step {
                    let cont = w_u.mul_add(*v.add(k + 1), w_d * *v.add(k));
                    let intr = k_strike - s_base * *ratio_pow.add(k);
                    *v.add(k) = if cont < intr { intr } else { cont };
                }
            }
            let cont = w_u.mul_add(*v.add(1), w_d * *v.add(0));
            cont0 = cont;
            let intr = k_strike - *d_pow.add(0) * *ratio_pow.add(0);
            *v.add(0) = if cont < intr { intr } else { cont };
        }
        let v0 = *v.add(0);
        return (if v0.is_finite() { v0 } else { f64::NAN }, cont0, used_tian);
    }

    // Primary Path: Pruned American 3-Zone + OTM Halo + K-Step Fusion
    let mut tri = [0.0f64; 10];
    let tp = tri.as_mut_ptr();
    let mut cont0 = f64::NAN;

    if !is_call {
        let mut k_hi: isize = if cfg.use_truncation {
            let kh = init_terminal_put_otm_halo(
                k_strike, log_s0, log_k, log_d, log_ratio, nsteps, eps_eff, halo_w,
                d_pow, ratio_pow, v,
            );
            if kh < 0 {
                return (max0(k_strike - s0), 0.0, used_tian);
            }
            kh
        } else {
            let s_base = *d_pow.add(nsteps);
            for k in 0..=nsteps {
                *v.add(k) = max0(k_strike - s_base * *ratio_pow.add(k));
            }
            nsteps as isize
        };

        let step0 = nsteps - 1;
        let s_base0 = *d_pow.add(step0);
        let mut kstar: isize = -1;
        let upper0 = if !cfg.use_truncation || (step0 as isize) < k_hi {
            step0 as isize
        } else {
            k_hi
        };
        if step0 == 0 {
            if upper0 < 0 {
                cont0 = 0.0;
                *v.add(0) = max0(k_strike - s0);
            } else {
                let cont = w_u.mul_add(*v.add(1), w_d * *v.add(0));
                cont0 = cont;
                let intr = k_strike - s_base0 * *ratio_pow.add(0);
                *v.add(0) = if intr > cont { intr } else { cont };
            }
            let v0 = *v.add(0);
            if !v0.is_finite() {
                return (f64::NAN, cont0, used_tian);
            }
            return (clamp_lower(v0, max0(k_strike - s0)), cont0, used_tian);
        }

        for k in 0..=(upper0 as usize) {
            let cont = w_u.mul_add(*v.add(k + 1), w_d * *v.add(k));
            let intr = k_strike - s_base0 * *ratio_pow.add(k);
            if intr > cont {
                *v.add(k) = intr;
                kstar = k as isize;
            } else {
                *v.add(k) = cont;
            }
        }

        if cfg.use_truncation {
            k_hi = upper0;
            while k_hi > kstar && k_hi >= 0 && *v.add(k_hi as usize) <= eps_eff {
                k_hi -= 1;
            }
            let start = (k_hi + 1) as usize;
            let halo_end = (start + halo_w - 1).min(step0);
            if start <= halo_end {
                for h in start..=halo_end {
                    *v.add(h) = 0.0;
                }
            }
        }

        let mut m = step0;
        while m > 0 {
            if kstar < 0 {
                pure_cont_tail_otm_fused(
                    v, m, false, cfg.use_truncation, eps_eff, k_hi, 0, halo_w,
                    w_u, w_d, can_fuse, fuse_k, &fw, cfg.use_avx2,
                );
                cont0 = *v.add(0);
                break;
            }

            if can_fuse && cfg.fuse_zone3 && m > fuse_k {
                let k0 = kstar;
                let mut upper_k = (m - fuse_k) as isize;
                if cfg.use_truncation && k_hi < upper_k {
                    upper_k = k_hi;
                }
                if (upper_k - (k0 + 2) + 1) >= (eff_min_fuse as isize) {
                    let base = k0 - (fuse_k as isize);
                    for r_idx in 0..(fuse_k + 2) {
                        *tp.add(fuse_k + r_idx) = *v.add((k0 as usize) + r_idx);
                    }
                    let mut k_cur = k0;
                    let mut tri_ok = true;

                    for s in 1..=fuse_k {
                        let t_step = m - s;
                        let j_hi = k0 + 1 + ((fuse_k - s) as isize);
                        if k_cur < 0 {
                            for jj in 0..=j_hi {
                                let idx = (jj - base) as usize;
                                *tp.add(idx) = w_u.mul_add(*tp.add(idx + 1), w_d * *tp.add(idx));
                            }
                        } else {
                            let s_base = *d_pow.add(t_step);
                            if k_cur >= 1 {
                                let km1 = (k_cur - 1) as usize;
                                *tp.add((k_cur - 1 - base) as usize) =
                                    k_strike - s_base * *ratio_pow.add(km1);
                            }
                            let mut new_k = k_cur - 1;
                            let mut j = k_cur;
                            while j <= j_hi {
                                let idx = (j - base) as usize;
                                let cont = w_u.mul_add(*tp.add(idx + 1), w_d * *tp.add(idx));
                                let intr = k_strike - s_base * *ratio_pow.add(j as usize);
                                if intr > cont {
                                    *tp.add(idx) = intr;
                                    new_k = j;
                                    j += 1;
                                } else {
                                    *tp.add(idx) = cont;
                                    j += 1;
                                    break;
                                }
                            }
                            if new_k > k0 {
                                tri_ok = false;
                                break;
                            }
                            for jj in j..=j_hi {
                                let idx = (jj - base) as usize;
                                *tp.add(idx) = w_u.mul_add(*tp.add(idx + 1), w_d * *tp.add(idx));
                            }
                            k_cur = new_k;
                        }
                    }

                    if tri_ok {
                        fuse_dispatch_sweep(
                            v,
                            (k0 + 2) as usize,
                            (upper_k + 1) as usize,
                            fuse_k,
                            &fw,
                            cfg.use_avx2,
                        );
                        let j_w_lo = if k_cur >= 0 { k_cur } else { 0 };
                        for jj in j_w_lo..=(k0 + 1) {
                            *v.add(jj as usize) = *tp.add((jj - base) as usize);
                        }
                        kstar = k_cur;
                        m -= fuse_k;
                        if cfg.use_truncation {
                            k_hi = upper_k;
                            while k_hi > kstar && k_hi >= 0 && *v.add(k_hi as usize) <= eps_eff {
                                k_hi -= 1;
                            }
                            let start = (k_hi + 1) as usize;
                            let halo_end = (start + halo_w - 1).min(m);
                            if start <= halo_end {
                                for h in start..=halo_end {
                                    *v.add(h) = 0.0;
                                }
                            }
                        }
                        continue;
                    }
                }
            }

            let step = m - 1;
            if step == 0 {
                if kstar >= 1 {
                    let s_base = *d_pow.add(0);
                    *v.add(0) = k_strike - s_base * *ratio_pow.add(0);
                    cont0 = -(s0 * (-q * dt).exp() - k_strike * disc);
                } else {
                    let upper = if !cfg.use_truncation || 0 <= k_hi { 0 } else { k_hi };
                    if upper < 0 {
                        *v.add(0) = 0.0;
                        cont0 = 0.0;
                    } else {
                        let s_base = *d_pow.add(0);
                        let cont = w_u.mul_add(*v.add(1), w_d * *v.add(0));
                        cont0 = cont;
                        let intr = k_strike - s_base * *ratio_pow.add(0);
                        *v.add(0) = if intr > cont { intr } else { cont };
                    }
                }
                break;
            }

            let s_base = *d_pow.add(step);
            if kstar >= 1 {
                let km1 = (kstar - 1) as usize;
                *v.add(km1) = k_strike - s_base * *ratio_pow.add(km1);
            }
            let mut new_kstar = kstar - 1;
            let upper = if !cfg.use_truncation || (step as isize) < k_hi {
                step as isize
            } else {
                k_hi
            };
            if upper < 0 {
                *v.add(0) = 0.0;
                cont0 = 0.0;
                break;
            }

            let mut k = kstar;
            while k <= upper {
                let ku = k as usize;
                let cont = w_u.mul_add(*v.add(ku + 1), w_d * *v.add(ku));
                let intr = k_strike - s_base * *ratio_pow.add(ku);
                if intr > cont {
                    *v.add(ku) = intr;
                    new_kstar = k;
                    k += 1;
                } else {
                    *v.add(ku) = cont;
                    k += 1;
                    break;
                }
            }

            if k <= upper {
                step1_sweep(v, k as usize, (upper + 1) as usize, w_u, w_d, cfg.use_avx2);
            }

            if cfg.use_truncation {
                k_hi = upper;
                while k_hi > new_kstar && k_hi >= 0 && *v.add(k_hi as usize) <= eps_eff {
                    k_hi -= 1;
                }
                let start = (k_hi + 1) as usize;
                let halo_end = (start + halo_w - 1).min(step);
                if start <= halo_end {
                    for h in start..=halo_end {
                        *v.add(h) = 0.0;
                    }
                }
            }

            kstar = new_kstar;
            m = step;
        }
    } else {
        // American Call pruned 3-zone + OTM halo + K-step fusion
        let mut k_lo: usize = if cfg.use_truncation {
            let kl = init_terminal_call_otm_halo(
                k_strike, log_s0, log_k, log_d, log_ratio, nsteps, eps_eff, halo_w,
                d_pow, ratio_pow, v,
            );
            if kl > nsteps {
                return (max0(s0 - k_strike), 0.0, used_tian);
            }
            kl
        } else {
            let s_base = *d_pow.add(nsteps);
            for k in 0..=nsteps {
                *v.add(k) = max0(s_base * *ratio_pow.add(k) - k_strike);
            }
            0
        };

        let step0 = nsteps - 1;
        let s_base0 = *d_pow.add(step0);
        let mut kstar: usize = nsteps;
        let lo0 = if cfg.use_truncation && k_lo > 0 { k_lo - 1 } else { 0 };
        if step0 == 0 {
            if lo0 > 0 {
                cont0 = 0.0;
                *v.add(0) = max0(s0 - k_strike);
            } else {
                let cont = w_u.mul_add(*v.add(1), w_d * *v.add(0));
                cont0 = cont;
                let intr = s_base0 * *ratio_pow.add(0) - k_strike;
                *v.add(0) = if intr > cont { intr } else { cont };
            }
            let v0 = *v.add(0);
            if !v0.is_finite() {
                return (f64::NAN, cont0, used_tian);
            }
            return (clamp_lower(v0, max0(s0 - k_strike)), cont0, used_tian);
        }

        for k in lo0..=step0 {
            let cont = w_u.mul_add(*v.add(k + 1), w_d * *v.add(k));
            let intr = s_base0 * *ratio_pow.add(k) - k_strike;
            if intr > cont {
                *v.add(k) = intr;
                if kstar == nsteps {
                    kstar = k;
                }
            } else {
                *v.add(k) = cont;
            }
        }

        if cfg.use_truncation {
            k_lo = lo0;
            let lim = kstar.min(step0 + 1);
            while k_lo < lim && *v.add(k_lo) <= eps_eff {
                k_lo += 1;
            }
            let halo_lo = k_lo.saturating_sub(halo_w);
            for h in halo_lo..k_lo {
                *v.add(h) = 0.0;
            }
        }

        let mut m = step0;
        while m > 0 {
            if kstar > m {
                pure_cont_tail_otm_fused(
                    v, m, true, cfg.use_truncation, eps_eff, 0, k_lo, halo_w,
                    w_u, w_d, can_fuse, fuse_k, &fw, cfg.use_avx2,
                );
                cont0 = *v.add(0);
                break;
            }

            if can_fuse && cfg.fuse_zone3 && m > fuse_k {
                let k0 = kstar as isize;
                let base = k0 - (fuse_k as isize) - 1;
                let lo_k = if cfg.use_truncation && k_lo > fuse_k {
                    (k_lo - fuse_k) as isize
                } else {
                    0
                };
                if base >= lo_k && (base - lo_k) >= (eff_min_fuse as isize) {
                    let base_u = base as usize;
                    for r_idx in 0..(fuse_k + 2) {
                        *tp.add(r_idx) = *v.add(base_u + r_idx);
                    }
                    let mut k_cur = k0;
                    let mut tri_ok = true;

                    for s in 1..=fuse_k {
                        let t_step = (m - s) as isize;
                        if k_cur > t_step + 1 {
                            let lim_idx = (t_step - base) as usize;
                            for idx in 0..=lim_idx {
                                *tp.add(idx) = w_u.mul_add(*tp.add(idx + 1), w_d * *tp.add(idx));
                            }
                        } else {
                            let s_base = *d_pow.add(t_step as usize);
                            let k = if k_cur <= t_step { k_cur - 1 } else { t_step };
                            let mut new_k = if k_cur <= t_step { k_cur } else { t_step + 1 };
                            let mut v_right = *tp.add((k + 1 - base) as usize);
                            if k_cur <= t_step {
                                *tp.add((k_cur - base) as usize) =
                                    s_base * *ratio_pow.add(k_cur as usize) - k_strike;
                            }
                            let mut stopped_at = base - 1;
                            let mut v_left = 0.0;
                            let mut j = k;
                            while j >= base {
                                let idx = (j - base) as usize;
                                v_left = *tp.add(idx);
                                let cont = w_u.mul_add(v_right, w_d * v_left);
                                let intr = s_base * *ratio_pow.add(j as usize) - k_strike;
                                if intr > cont {
                                    *tp.add(idx) = intr;
                                    new_k = j;
                                    v_right = v_left;
                                    j -= 1;
                                } else {
                                    *tp.add(idx) = cont;
                                    stopped_at = j;
                                    break;
                                }
                            }
                            if new_k < k0 - (s as isize) || stopped_at < base {
                                tri_ok = false;
                                break;
                            }
                            if stopped_at > base {
                                for jj in base..(stopped_at - 1) {
                                    let idx = (jj - base) as usize;
                                    *tp.add(idx) = w_u.mul_add(*tp.add(idx + 1), w_d * *tp.add(idx));
                                }
                                let last_idx = (stopped_at - 1 - base) as usize;
                                *tp.add(last_idx) = w_u.mul_add(v_left, w_d * *tp.add(last_idx));
                            }
                            k_cur = new_k;
                        }
                    }

                    if tri_ok {
                        fuse_dispatch_sweep(v, lo_k as usize, base_u, fuse_k, &fw, cfg.use_avx2);
                        let j_w_hi = (k_cur as usize).min(m - fuse_k);
                        for jj in base_u..=j_w_hi {
                            *v.add(jj) = *tp.add(jj - base_u);
                        }
                        kstar = k_cur as usize;
                        m -= fuse_k;
                        if cfg.use_truncation {
                            k_lo = lo_k as usize;
                            let lim = kstar.min(m + 1);
                            while k_lo < lim && *v.add(k_lo) <= eps_eff {
                                k_lo += 1;
                            }
                            let halo_lo = k_lo.saturating_sub(halo_w);
                            for h in halo_lo..k_lo {
                                *v.add(h) = 0.0;
                            }
                        }
                        continue;
                    }
                }
            }

            let step = m - 1;
            if step == 0 {
                if kstar == 0 {
                    let s_base = *d_pow.add(0);
                    *v.add(0) = s_base * *ratio_pow.add(0) - k_strike;
                    cont0 = s0 * (-q * dt).exp() - k_strike * disc;
                } else {
                    let lo = if cfg.use_truncation && k_lo > 0 { k_lo - 1 } else { 0 };
                    if lo > 0 {
                        *v.add(0) = 0.0;
                        cont0 = 0.0;
                    } else {
                        let s_base = *d_pow.add(0);
                        let cont = w_u.mul_add(*v.add(1), w_d * *v.add(0));
                        cont0 = cont;
                        let intr = s_base * *ratio_pow.add(0) - k_strike;
                        *v.add(0) = if intr > cont { intr } else { cont };
                    }
                }
                break;
            }

            let s_base = *d_pow.add(step);
            let mut k: isize = if kstar <= step {
                (kstar as isize) - 1
            } else {
                step as isize
            };
            let mut new_kstar = if kstar <= step { kstar } else { step + 1 };
            let lo = if cfg.use_truncation && k_lo > 0 { k_lo - 1 } else { 0 };
            if lo > step {
                *v.add(0) = 0.0;
                cont0 = 0.0;
                break;
            }

            let mut v_right = *v.add((k + 1) as usize);
            if kstar <= step {
                *v.add(kstar) = s_base * *ratio_pow.add(kstar) - k_strike;
            }

            let mut stopped_at: isize = -1;
            let mut v_left = 0.0;
            while k >= (lo as isize) {
                let ku = k as usize;
                v_left = *v.add(ku);
                let cont = w_u.mul_add(v_right, w_d * v_left);
                let intr = s_base * *ratio_pow.add(ku) - k_strike;
                if intr > cont {
                    *v.add(ku) = intr;
                    new_kstar = ku;
                    v_right = v_left;
                    k -= 1;
                } else {
                    *v.add(ku) = cont;
                    stopped_at = k;
                    break;
                }
            }

            if stopped_at >= 1 && (lo as isize) < stopped_at {
                let stop_u = stopped_at as usize;
                if lo + 1 < stop_u {
                    step1_sweep(v, lo, stop_u - 1, w_u, w_d, cfg.use_avx2);
                }
                *v.add(stop_u - 1) = w_u.mul_add(v_left, w_d * *v.add(stop_u - 1));
            }

            if cfg.use_truncation {
                k_lo = lo;
                let lim = new_kstar.min(step + 1);
                while k_lo < lim && *v.add(k_lo) <= eps_eff {
                    k_lo += 1;
                }
                let halo_lo = k_lo.saturating_sub(halo_w);
                for h in halo_lo..k_lo {
                    *v.add(h) = 0.0;
                }
            }

            kstar = new_kstar;
            m = step;
        }
    }

    let v0 = *v.add(0);
    if !v0.is_finite() {
        return (f64::NAN, cont0, used_tian);
    }
    (clamp_lower(v0, max0(xi * (s0 - k_strike))), cont0, used_tian)
}

// =============================================================================
// Dual-Mode Richardson Driver (Adaptive Odd-N Ladder & Fixed-N Mode)
// =============================================================================

#[inline(always)]
unsafe fn stacked_richardson_single(
    callput: i8,
    s0: f64,
    k_strike: f64,
    r: f64,
    t: f64,
    sigma: f64,
    q: f64,
    cfg: &EvalConfig,
    v: *mut f64,
    d_pow: *mut f64,
    ratio_pow: *mut f64,
) -> (f64, i32, i8, i32) {
    if !is_valid_row(s0, k_strike, r, t, sigma, q) {
        return (f64::NAN, 0, REASON_INVALID, 0);
    }
    let is_call = callput > 0;
    if t == 0.0 || sigma == 0.0 {
        return (
            price_degenerate(is_call, s0, k_strike, r, t, q, cfg.is_american),
            0,
            REASON_DEGENERATE,
            0,
        );
    }

    let xi = if is_call { 1.0 } else { -1.0 };
    let intr = max0(xi * (s0 - k_strike));

    // Fixed-N mode
    if !cfg.use_adaptive {
        let (mut v_h, _, used_tian_h) = stacked_tree_single(
            is_call, s0, k_strike, r, t, sigma, q, cfg.n_half, cfg, false, false, v, d_pow, ratio_pow,
        );
        if !v_h.is_finite() {
            return (f64::NAN, cfg.nsteps as i32, REASON_INVALID, 0);
        }
        let force_tian = used_tian_h != 0;
        let (v_n, _, used_tian_n) = stacked_tree_single(
            is_call, s0, k_strike, r, t, sigma, q, cfg.nsteps, cfg, force_tian, false, v, d_pow, ratio_pow,
        );
        if !v_n.is_finite() {
            return (f64::NAN, cfg.nsteps as i32, REASON_INVALID, 0);
        }
        if !force_tian && used_tian_n != 0 {
            let (vh2, _, _) = stacked_tree_single(
                is_call, s0, k_strike, r, t, sigma, q, cfg.n_half, cfg, true, false, v, d_pow, ratio_pow,
            );
            if !vh2.is_finite() {
                return (f64::NAN, cfg.nsteps as i32, REASON_INVALID, 0);
            }
            v_h = vh2;
        }
        let n_d = cfg.nsteps as f64;
        let nh_d = cfg.n_half as f64;
        let price = if cfg.is_american {
            clamp_lower((n_d * v_n - nh_d * v_h) / (n_d - nh_d), intr)
        } else {
            let n2 = n_d * n_d;
            let nh2 = nh_d * nh_d;
            max0((n2 * v_n - nh2 * v_h) / (n2 - nh2))
        };
        return (price, cfg.nsteps as i32, REASON_FIXED_N, 0);
    }

    // Adaptive Odd-N mode
    let mu = cfg.tol / cfg.l2_n_ref;
    let n_first_check = (4 * cfg.n_min + 3).min(cfg.n_max);

    if cfg.use_analytic_sc {
        if !cfg.is_american || is_merton_no_exercise(is_call, r, q) {
            return (bs_exact(xi, s0, k_strike, r, q, sigma, t), 0, REASON_MERTON_BS, 0);
        }
        if is_perpetual_immediate_exercise(is_call, s0, k_strike, r, q, sigma) {
            return (intr, 0, REASON_PERPETUAL_EX, 0);
        }
        if r >= 0.0 && q >= 0.0 {
            let (v_eu, eep_ub) = eval_eu_and_eep_ub(is_call, s0, k_strike, r, q, sigma, t);
            let sc_thresh = if cfg.tol_mode_id == 0 {
                mu * (n_first_check as f64)
            } else {
                cfg.tol
            };
            if v_eu.is_finite() && eep_ub.is_finite() && eep_ub <= sc_thresh {
                return (clamp_lower(v_eu, intr), 0, REASON_EEP_BOUND, 0);
            }
        }
    }

    let mut n_cur = cfg.n_min;
    let mut n_prev: usize = 0;
    let mut rung: usize = 0;
    let mut force_tian = false;
    let mut pp_fb: i32 = 0;
    let mut v_prev = 0.0f64;
    let mut c0_prev = 0.0f64;
    let mut r_cur = 0.0f64;
    let mut r_prev = 0.0f64;
    let mut r_cont = 0.0f64;

    loop {
        let (v_cur, c0_cur, used_tian) = stacked_tree_single(
            is_call,
            s0,
            k_strike,
            r,
            t,
            sigma,
            q,
            n_cur,
            cfg,
            force_tian,
            rung == 0 && cfg.is_american && cfg.pp_plateau_fallback,
            v,
            d_pow,
            ratio_pow,
        );
        if !v_cur.is_finite() {
            if rung >= 1 && v_prev.is_finite() {
                let p_out = if rung >= 2 && r_prev.is_finite() {
                    r_prev
                } else {
                    v_prev
                };
                return (p_out, n_prev as i32, REASON_HIT_NMAX, pp_fb);
            }
            if sigma * t.sqrt() <= 1e-12 {
                let v_deg = price_degenerate(is_call, s0, k_strike, r, t, q, cfg.is_american);
                if v_deg.is_finite() {
                    return (v_deg, 0, REASON_DEGENERATE, 0);
                }
            }
            return (f64::NAN, n_cur as i32, REASON_INVALID, pp_fb);
        }

        if rung == 0 && used_tian != 0 {
            force_tian = true;
            if used_tian == 2 {
                pp_fb = 1;
            }
        } else if rung >= 1 && !force_tian && used_tian != 0 {
            force_tian = true;
            let (vp2, c0p2, _) = stacked_tree_single(
                is_call, s0, k_strike, r, t, sigma, q, n_prev, cfg, true, false, v, d_pow, ratio_pow,
            );
            if !vp2.is_finite() {
                return (f64::NAN, n_cur as i32, REASON_INVALID, pp_fb);
            }
            v_prev = vp2;
            c0_prev = c0p2;
            rung = 1;
        }

        if rung >= 1 {
            let n_d = n_cur as f64;
            let np_d = n_prev as f64;
            if cfg.is_american {
                r_cur = clamp_lower((n_d * v_cur - np_d * v_prev) / (n_d - np_d), intr);
                r_cont = (n_d * c0_cur - np_d * c0_prev) / (n_d - np_d);
            } else {
                let n2 = n_d * n_d;
                let np2 = np_d * np_d;
                r_cur = max0((n2 * v_cur - np2 * v_prev) / (n2 - np2));
            }

            if rung >= 2 {
                let dv = (v_cur - v_prev).abs();
                let dr = (r_cur - r_prev).abs();
                let mut proxy = if dr >= cfg.kappa_dv * dv {
                    dr
                } else {
                    cfg.kappa_dv * dv
                };
                if cfg.is_american
                    && cfg.use_root_cont_guard
                    && intr > 0.0
                    && v_cur <= intr + 1e-12
                    && r_cont.is_finite()
                {
                    let rc_err = max0(r_cont - intr);
                    if rc_err > proxy {
                        proxy = rc_err;
                    }
                }
                let thresh = if cfg.tol_mode_id == 0 {
                    mu * n_d
                } else {
                    cfg.tol
                };
                if proxy <= thresh {
                    return (r_cur, n_cur as i32, REASON_CONVERGED, pp_fb);
                }
            }
        }

        if n_cur >= cfg.n_max {
            return (
                if rung >= 1 { r_cur } else { v_cur },
                n_cur as i32,
                REASON_HIT_NMAX,
                pp_fb,
            );
        }

        v_prev = v_cur;
        c0_prev = c0_cur;
        r_prev = r_cur;
        n_prev = n_cur;
        n_cur = (2 * n_cur + 1).min(cfg.n_max);
        rung += 1;
    }
}

// =============================================================================
// O(n) Zero-Transcendental Bucketed LPT Counting Sort (16 Adaptive / 8 Fixed)
// =============================================================================

#[inline(always)]
fn lpt_bucket_adaptive(
    callput: i8,
    s: f64,
    k: f64,
    r: f64,
    t: f64,
    sigma: f64,
    q: f64,
    n_max: usize,
    is_american: bool,
    use_boundary: bool,
    use_analytic_sc: bool,
) -> u8 {
    if !is_valid_row(s, k, r, t, sigma, q) || t == 0.0 || sigma == 0.0 {
        return 0;
    }
    let is_call = callput > 0;
    if use_analytic_sc && (!is_american || is_merton_no_exercise(is_call, r, q)) {
        return 0;
    }
    if sigma * sigma * t * (n_max as f64) > 100_000.0 {
        return 15;
    }

    let s2 = t * t * t * sigma * sigma;
    let mut b: i32 = if !s2.is_finite() {
        14
    } else if s2 < 4.0e-3 {
        if s2 < 6.4e-5 {
            if s2 < 4.0e-6 {
                if s2 < 1.0e-6 { 1 } else { 2 }
            } else if s2 < 1.6e-5 {
                3
            } else {
                4
            }
        } else if s2 < 1.0e-3 {
            if s2 < 2.5e-4 { 5 } else { 6 }
        } else {
            7
        }
    } else if s2 < 2.5e-1 {
        if s2 < 6.4e-2 {
            if s2 < 1.6e-2 { 8 } else { 9 }
        } else {
            10
        }
    } else if s2 < 1.0 {
        if s2 < 0.5 { 11 } else { 12 }
    } else if s2 < 2.0 {
        13
    } else {
        14
    };

    if (is_call && k > 1.25 * s) || (!is_call && s > 1.25 * k) {
        b = if b > 3 { b - 2 } else { 1 };
    }
    if !use_boundary || r < 0.0 || q < 0.0 {
        b = (b + 1).min(14);
    } else if is_call && q > r && s > k {
        let diff = s - k;
        if diff * diff > 4.0 * k * k * sigma * sigma * t {
            b = (b + 1).min(14);
        }
    }
    b as u8
}

#[inline(always)]
fn lpt_bucket_fixed_n(
    callput: i8,
    s: f64,
    k: f64,
    r: f64,
    t: f64,
    sigma: f64,
    q: f64,
    nsteps: usize,
    is_american: bool,
    use_boundary: bool,
) -> u8 {
    if !is_valid_row(s, k, r, t, sigma, q) || t == 0.0 || sigma == 0.0 {
        return 0;
    }
    if sigma * sigma * t * (nsteps as f64) > 100_000.0 {
        return 7;
    }
    let is_call = callput > 0;
    let eff_american = is_american && !(use_boundary && is_merton_no_exercise(is_call, r, q));
    if !eff_american {
        return 5;
    }
    if !use_boundary || r < 0.0 || q < 0.0 {
        return 6;
    }
    let dt = t / (nsteps as f64);
    if (is_call && q * dt < 1e-12) || (!is_call && r * dt < 1e-12) {
        return 6;
    }
    if is_call && q > r && s > k {
        let diff = s - k;
        if diff * diff > 4.0 * k * k * sigma * sigma * t {
            return 6;
        }
    }
    if is_call && q < r {
        return 5;
    }
    if is_call {
        return if s <= 1.15 * k { 4 } else { 3 };
    }
    if s > 1.15 * k {
        return 4;
    }
    if s >= 0.85 * k {
        return 3;
    }
    2
}

// =============================================================================
// 4-Wide Cross-Option AVX2 + FMA Hybrid Engine (Rungs / Fixed-N <= 255)
// =============================================================================

const SIMD4_MAX_N: usize = 255;

#[cfg(all(target_arch = "x86_64", target_feature = "avx2", target_feature = "fma"))]
#[derive(Clone, Copy, PartialEq, Eq)]
enum Lane4Mode {
    PrunedAmerican,
    European,
}

#[cfg(all(target_arch = "x86_64", target_feature = "avx2", target_feature = "fma"))]
#[derive(Clone, Copy)]
struct Lane4Params {
    mode: Lane4Mode,
    used_tian: i32,
    s0: f64,
    k: f64,
    d: f64,
    ratio: f64,
    log_s0: f64,
    log_d: f64,
    log_ratio: f64,
    disc: f64,
    exp_neg_q_dt: f64,
    w_u: f64,
    w_d: f64,
}

#[cfg(all(target_arch = "x86_64", target_feature = "avx2", target_feature = "fma"))]
struct Simd4Workspace {
    v: Vec<__m256d>,
    d_pow: Vec<__m256d>,
    ratio_pow: Vec<__m256d>,
}

#[cfg(all(target_arch = "x86_64", target_feature = "avx2", target_feature = "fma"))]
impl Simd4Workspace {
    fn new() -> Self {
        Self {
            v: Vec::new(),
            d_pow: Vec::new(),
            ratio_pow: Vec::new(),
        }
    }

    #[inline(always)]
    unsafe fn ensure(&mut self, len: usize) {
        if self.v.len() < len {
            let z = _mm256_setzero_pd();
            self.v.resize(len, z);
            self.d_pow.resize(len, z);
            self.ratio_pow.resize(len, z);
        }
    }
}

#[cfg(all(target_arch = "x86_64", target_feature = "avx2", target_feature = "fma"))]
#[inline(always)]
fn prepare_lane4(
    is_call: bool,
    s0: f64,
    k_strike: f64,
    r: f64,
    t: f64,
    sigma: f64,
    q: f64,
    nsteps: usize,
    cfg: &EvalConfig,
    force_tian: bool,
    check_pp_plateau: bool,
) -> Option<Lane4Params> {
    if nsteps < 3 || nsteps > SIMD4_MAX_N {
        return None;
    }
    let dt = t / (nsteps as f64);
    let mut used_tian: i32 = 0;
    let (mut u, mut d, mut p, mut qp) = if force_tian {
        used_tian = 1;
        tian_params(r, q, sigma, dt)?
    } else {
        match lr_params(s0, k_strike, r, q, sigma, t, nsteps) {
            Some(vals) => vals,
            None => {
                used_tian = 1;
                tian_params(r, q, sigma, dt)?
            }
        }
    };

    if !force_tian && used_tian == 0 && check_pp_plateau && (p < 1e-6 || qp < 1e-6) {
        if let Some((u_t, d_t, p_t, qp_t)) = tian_params(r, q, sigma, dt) {
            let log_u_t = u_t.ln();
            let log_d_t = d_t.ln();
            if log_u_t.is_finite() && log_d_t.is_finite() {
                let ls0 = s0.ln();
                let mut max_log_t = ls0 + (nsteps as f64) * if log_u_t > 0.0 { log_u_t } else { 0.0 };
                let cand = ls0 + (nsteps as f64) * log_d_t;
                if cand > max_log_t {
                    max_log_t = cand;
                }
                if max_log_t <= 700.0 {
                    u = u_t;
                    d = d_t;
                    p = p_t;
                    qp = qp_t;
                    used_tian = 2;
                }
            }
        }
    }

    let disc = (-r * dt).exp();
    let w_u = disc * p;
    let w_d = disc * qp;
    if !(disc.is_finite() && w_u.is_finite() && w_d.is_finite()) {
        return None;
    }

    let log_s0 = s0.ln();
    let log_u = u.ln();
    let log_d = d.ln();
    let log_ratio = log_u - log_d;
    let ratio = u / d;
    if !(log_s0.is_finite()
        && log_u.is_finite()
        && log_d.is_finite()
        && log_ratio.is_finite()
        && ratio.is_finite())
    {
        return None;
    }

    let n_f = nsteps as f64;
    let mut max_log_s = log_s0 + n_f * if log_u > 0.0 { log_u } else { 0.0 };
    let cand = log_s0 + n_f * log_d;
    if cand > max_log_s {
        max_log_s = cand;
    }
    let min_log_s = log_s0 + n_f * log_d;
    if max_log_s > 700.0 || n_f * log_ratio.abs() > 680.0 || min_log_s < -680.0 {
        return None;
    }

    let eff_american = cfg.is_american && !(cfg.use_boundary && is_merton_no_exercise(is_call, r, q));
    let mode = if !eff_american {
        Lane4Mode::European
    } else if cfg.use_boundary && can_prune_american(is_call, r, q, dt, u, d, p, qp) {
        Lane4Mode::PrunedAmerican
    } else {
        return None;
    };

    Some(Lane4Params {
        mode,
        used_tian,
        s0,
        k: k_strike,
        d,
        ratio,
        log_s0,
        log_d,
        log_ratio,
        disc,
        exp_neg_q_dt: (-q * dt).exp(),
        w_u,
        w_d,
    })
}

#[cfg(all(target_arch = "x86_64", target_feature = "avx2", target_feature = "fma"))]
#[inline(always)]
unsafe fn rollback_pure_zone3_4w_avx2(
    v: *mut __m256d,
    start: usize,
    end: usize,
    w_u: __m256d,
    w_d: __m256d,
) {
    if start > end {
        return;
    }
    let mut p = v.add(start);
    let p_end = v.add(end);
    let mut v0 = *p;
    if end >= start + 4 {
        let p_end4 = v.add(end - 4);
        while p <= p_end4 {
            let v1 = *p.add(1);
            let v2 = *p.add(2);
            let v3 = *p.add(3);
            let v4 = *p.add(4);
            *p = _mm256_fmadd_pd(w_u, v1, _mm256_mul_pd(w_d, v0));
            *p.add(1) = _mm256_fmadd_pd(w_u, v2, _mm256_mul_pd(w_d, v1));
            *p.add(2) = _mm256_fmadd_pd(w_u, v3, _mm256_mul_pd(w_d, v2));
            *p.add(3) = _mm256_fmadd_pd(w_u, v4, _mm256_mul_pd(w_d, v3));
            v0 = v4;
            p = p.add(4);
        }
    }
    while p <= p_end {
        let v1 = *p.add(1);
        *p = _mm256_fmadd_pd(w_u, v1, _mm256_mul_pd(w_d, v0));
        v0 = v1;
        p = p.add(1);
    }
}

#[cfg(all(target_arch = "x86_64", target_feature = "avx2", target_feature = "fma"))]
#[inline(always)]
unsafe fn rollback_pure_all_steps_4w_avx2(
    v: *mut __m256d,
    start_step: usize,
    w_u: __m256d,
    w_d: __m256d,
) {
    let w_u2 = _mm256_mul_pd(w_u, w_u);
    let w_d2 = _mm256_mul_pd(w_d, w_d);
    let w_ud = _mm256_mul_pd(w_u, w_d);

    let mut step = start_step as isize;
    if step >= 3 {
        let four = _mm256_set1_pd(4.0);
        let six = _mm256_set1_pd(6.0);
        let c0 = _mm256_mul_pd(w_d2, w_d2);
        let c1 = _mm256_mul_pd(four, _mm256_mul_pd(w_ud, w_d2));
        let c2 = _mm256_mul_pd(six, _mm256_mul_pd(w_u2, w_d2));
        let c3 = _mm256_mul_pd(four, _mm256_mul_pd(w_u2, w_ud));
        let c4 = _mm256_mul_pd(w_u2, w_u2);

        while step >= 3 {
            let end = (step - 3) as usize;
            let mut p = v;
            let p_end = v.add(end);
            let mut v0 = *p;
            let mut v1 = *p.add(1);
            let mut v2 = *p.add(2);
            let mut v3 = *p.add(3);
            if end >= 2 {
                let p_end2 = v.add(end - 2);
                while p <= p_end2 {
                    let v4 = *p.add(4);
                    let v5 = *p.add(5);
                    let p01_0 = _mm256_fmadd_pd(c1, v1, _mm256_mul_pd(c0, v0));
                    let p23_0 = _mm256_fmadd_pd(c3, v3, _mm256_mul_pd(c2, v2));
                    let p01_1 = _mm256_fmadd_pd(c1, v2, _mm256_mul_pd(c0, v1));
                    let p23_1 = _mm256_fmadd_pd(c3, v4, _mm256_mul_pd(c2, v3));
                    *p = _mm256_fmadd_pd(c4, v4, _mm256_add_pd(p01_0, p23_0));
                    *p.add(1) = _mm256_fmadd_pd(c4, v5, _mm256_add_pd(p01_1, p23_1));
                    v0 = v2;
                    v1 = v3;
                    v2 = v4;
                    v3 = v5;
                    p = p.add(2);
                }
            }
            while p <= p_end {
                let v4 = *p.add(4);
                let p01 = _mm256_fmadd_pd(c1, v1, _mm256_mul_pd(c0, v0));
                let p23 = _mm256_fmadd_pd(c3, v3, _mm256_mul_pd(c2, v2));
                *p = _mm256_fmadd_pd(c4, v4, _mm256_add_pd(p01, p23));
                v0 = v1;
                v1 = v2;
                v2 = v3;
                v3 = v4;
                p = p.add(1);
            }
            step -= 4;
        }
    }

    if step >= 1 {
        let w_ud2 = _mm256_add_pd(w_ud, w_ud);
        while step >= 1 {
            let end = (step - 1) as usize;
            let mut p = v;
            let p_end = v.add(end);
            let mut v0 = *p;
            let mut v1 = *p.add(1);
            while p <= p_end {
                let v2 = *p.add(2);
                *p = _mm256_fmadd_pd(w_u2, v2, _mm256_fmadd_pd(w_ud2, v1, _mm256_mul_pd(w_d2, v0)));
                v0 = v1;
                v1 = v2;
                p = p.add(1);
            }
            step -= 2;
        }
    }

    if step == 0 {
        let v0 = *v;
        let v1 = *v.add(1);
        *v = _mm256_fmadd_pd(w_u, v1, _mm256_mul_pd(w_d, v0));
    }
}

#[cfg(all(target_arch = "x86_64", target_feature = "avx2", target_feature = "fma"))]
#[inline(always)]
unsafe fn fill_spot_tables_4w_avx2(
    p: &[Lane4Params; 4],
    nsteps: usize,
    d_pow: *mut __m256d,
    ratio_pow: *mut __m256d,
) {
    let d_vec = _mm256_set_pd(p[3].d, p[2].d, p[1].d, p[0].d);
    let r_vec = _mm256_set_pd(p[3].ratio, p[2].ratio, p[1].ratio, p[0].ratio);
    let mut cur_d = _mm256_set_pd(p[3].s0, p[2].s0, p[1].s0, p[0].s0);
    let mut cur_r = _mm256_set1_pd(1.0);
    *d_pow = cur_d;
    *ratio_pow = cur_r;

    for i in 1..=nsteps {
        if (i & 63) == 0 {
            let i_f = i as f64;
            cur_d = _mm256_set_pd(
                (p[3].log_s0 + i_f * p[3].log_d).exp(),
                (p[2].log_s0 + i_f * p[2].log_d).exp(),
                (p[1].log_s0 + i_f * p[1].log_d).exp(),
                (p[0].log_s0 + i_f * p[0].log_d).exp(),
            );
            cur_r = _mm256_set_pd(
                (i_f * p[3].log_ratio).exp(),
                (i_f * p[2].log_ratio).exp(),
                (i_f * p[1].log_ratio).exp(),
                (i_f * p[0].log_ratio).exp(),
            );
        } else {
            cur_d = _mm256_mul_pd(cur_d, d_vec);
            cur_r = _mm256_mul_pd(cur_r, r_vec);
        }
        *d_pow.add(i) = cur_d;
        *ratio_pow.add(i) = cur_r;
    }
}

/// Core 4-wide cross-option AVX2 + FMA solver returning `(v0, cont0)` with exact
/// unclamped step-0 continuation for `use_root_cont_guard` parity with Cython `v14`.
#[cfg(all(target_arch = "x86_64", target_feature = "avx2", target_feature = "fma"))]
#[inline(never)]
unsafe fn price_pack4_stacked_avx2(
    is_call: bool,
    mode: Lane4Mode,
    is_american_flag: bool,
    p: &[Lane4Params; 4],
    nsteps: usize,
    s4: &mut Simd4Workspace,
) -> ([f64; 4], [f64; 4]) {
    s4.ensure(nsteps + 1);
    let v = s4.v.as_mut_ptr();
    let d_pow = s4.d_pow.as_mut_ptr();
    let ratio_pow = s4.ratio_pow.as_mut_ptr();

    let s0_vec = _mm256_set_pd(p[3].s0, p[2].s0, p[1].s0, p[0].s0);
    let k_vec = _mm256_set_pd(p[3].k, p[2].k, p[1].k, p[0].k);
    let w_u = _mm256_set_pd(p[3].w_u, p[2].w_u, p[1].w_u, p[0].w_u);
    let w_d = _mm256_set_pd(p[3].w_d, p[2].w_d, p[1].w_d, p[0].w_d);
    let zero = _mm256_setzero_pd();

    if mode == Lane4Mode::European {
        let n_f = nsteps as f64;
        let l0 = [
            p[0].log_s0 + n_f * p[0].log_d,
            p[1].log_s0 + n_f * p[1].log_d,
            p[2].log_s0 + n_f * p[2].log_d,
            p[3].log_s0 + n_f * p[3].log_d,
        ];
        let r_vec = _mm256_set_pd(p[3].ratio, p[2].ratio, p[1].ratio, p[0].ratio);
        let mut cur_s = _mm256_set_pd(l0[3].exp(), l0[2].exp(), l0[1].exp(), l0[0].exp());
        for k in 0..=nsteps {
            if k > 0 {
                if (k & 63) == 0 {
                    let kf = k as f64;
                    cur_s = _mm256_set_pd(
                        (l0[3] + kf * p[3].log_ratio).exp(),
                        (l0[2] + kf * p[2].log_ratio).exp(),
                        (l0[1] + kf * p[1].log_ratio).exp(),
                        (l0[0] + kf * p[0].log_ratio).exp(),
                    );
                } else {
                    cur_s = _mm256_mul_pd(cur_s, r_vec);
                }
            }
            let x = if is_call {
                _mm256_sub_pd(cur_s, k_vec)
            } else {
                _mm256_sub_pd(k_vec, cur_s)
            };
            let lt0 = _mm256_cmp_pd(x, zero, _CMP_LT_OQ);
            *v.add(k) = _mm256_blendv_pd(x, zero, lt0);
        }
        rollback_pure_all_steps_4w_avx2(v, nsteps - 1, w_u, w_d);
        let mut c0 = [0.0f64; 4];
        _mm256_storeu_pd(c0.as_mut_ptr(), *v);
        let mut out = c0;
        let xi = if is_call { 1.0 } else { -1.0 };
        for l in 0..4 {
            if !out[l].is_finite() {
                out[l] = f64::NAN;
            } else if is_american_flag {
                out[l] = clamp_lower(out[l], max0(xi * (p[l].s0 - p[l].k)));
            }
        }
        return (out, c0);
    }

    fill_spot_tables_4w_avx2(p, nsteps, d_pow, ratio_pow);
    let s_base_n = *d_pow.add(nsteps);
    if is_call {
        for k in 0..=nsteps {
            let x = _mm256_fmsub_pd(s_base_n, *ratio_pow.add(k), k_vec);
            let lt0 = _mm256_cmp_pd(x, zero, _CMP_LT_OQ);
            *v.add(k) = _mm256_blendv_pd(x, zero, lt0);
        }
    } else {
        for k in 0..=nsteps {
            let x = _mm256_fnmadd_pd(s_base_n, *ratio_pow.add(k), k_vec);
            let lt0 = _mm256_cmp_pd(x, zero, _CMP_LT_OQ);
            *v.add(k) = _mm256_blendv_pd(x, zero, lt0);
        }
    }

    let mut out = [0.0f64; 4];
    let mut c0 = [0.0f64; 4];

    if !is_call {
        // 4-Wide Pruned American PUT
        let step_init = nsteps - 1;
        let s_base = *d_pow.add(step_init);
        let mut k_min: isize = -1;
        let mut any_exercised = false;
        let mut v0 = *v;
        for k in 0..=step_init {
            let v1 = *v.add(k + 1);
            let cont = _mm256_fmadd_pd(w_u, v1, _mm256_mul_pd(w_d, v0));
            let intr = _mm256_fnmadd_pd(s_base, *ratio_pow.add(k), k_vec);
            let mask = _mm256_cmp_pd(intr, cont, _CMP_GT_OQ);
            *v.add(k) = _mm256_blendv_pd(cont, intr, mask);
            let bits = _mm256_movemask_pd(mask);
            if bits == 0xF {
                k_min = k as isize;
                any_exercised = true;
            } else if bits != 0 {
                any_exercised = true;
            }
            v0 = v1;
        }

        let mut exited_cone = false;
        for step in (1..=(nsteps - 2)).rev() {
            if !any_exercised {
                rollback_pure_all_steps_4w_avx2(v, step, w_u, w_d);
                exited_cone = true;
                break;
            }
            let s_base = *d_pow.add(step);
            let mut new_k_min: isize;
            let mut new_any: bool;
            let start_k: usize;

            if k_min >= 1 {
                let km = k_min as usize;
                *v.add(km - 1) = _mm256_fnmadd_pd(s_base, *ratio_pow.add(km - 1), k_vec);
                new_k_min = k_min - 1;
                new_any = true;
                start_k = km;
            } else {
                new_k_min = -1;
                new_any = false;
                start_k = 0;
            }

            let mut k = start_k;
            if k <= step {
                let mut cur_v = *v.add(k);
                while k <= step {
                    let next_v = *v.add(k + 1);
                    let cont = _mm256_fmadd_pd(w_u, next_v, _mm256_mul_pd(w_d, cur_v));
                    let intr = _mm256_fnmadd_pd(s_base, *ratio_pow.add(k), k_vec);
                    let mask = _mm256_cmp_pd(intr, cont, _CMP_GT_OQ);
                    *v.add(k) = _mm256_blendv_pd(cont, intr, mask);
                    let bits = _mm256_movemask_pd(mask);
                    cur_v = next_v;
                    k += 1;
                    if bits == 0xF {
                        new_k_min = (k - 1) as isize;
                        new_any = true;
                    } else if bits != 0 {
                        new_any = true;
                    } else {
                        break;
                    }
                }
            }
            if k <= step {
                rollback_pure_zone3_4w_avx2(v, k, step, w_u, w_d);
            }
            k_min = new_k_min;
            any_exercised = new_any;
        }

        if exited_cone {
            _mm256_storeu_pd(c0.as_mut_ptr(), *v);
            out = c0;
        } else if !any_exercised {
            let cont_vec = _mm256_fmadd_pd(w_u, *v.add(1), _mm256_mul_pd(w_d, *v));
            _mm256_storeu_pd(c0.as_mut_ptr(), cont_vec);
            out = c0;
        } else if k_min >= 1 {
            for l in 0..4 {
                out[l] = p[l].k - p[l].s0;
                c0[l] = -(p[l].s0 * p[l].exp_neg_q_dt - p[l].k * p[l].disc);
            }
        } else {
            let cont_vec = _mm256_fmadd_pd(w_u, *v.add(1), _mm256_mul_pd(w_d, *v));
            let intr_vec = _mm256_sub_pd(k_vec, s0_vec);
            let v0_vec = _mm256_blendv_pd(cont_vec, intr_vec, _mm256_cmp_pd(intr_vec, cont_vec, _CMP_GT_OQ));
            _mm256_storeu_pd(c0.as_mut_ptr(), cont_vec);
            _mm256_storeu_pd(out.as_mut_ptr(), v0_vec);
        }
        for l in 0..4 {
            if !out[l].is_finite() {
                out[l] = f64::NAN;
            } else {
                out[l] = clamp_lower(out[l], max0(p[l].k - p[l].s0));
            }
        }
    } else {
        // 4-Wide Pruned American CALL
        let step_init = nsteps - 1;
        let s_base = *d_pow.add(step_init);
        let mut k_max: usize = nsteps;
        let mut any_exercised = false;
        let mut v0 = *v;
        for k in 0..=step_init {
            let v1 = *v.add(k + 1);
            let cont = _mm256_fmadd_pd(w_u, v1, _mm256_mul_pd(w_d, v0));
            let intr = _mm256_fmsub_pd(s_base, *ratio_pow.add(k), k_vec);
            let mask = _mm256_cmp_pd(intr, cont, _CMP_GT_OQ);
            *v.add(k) = _mm256_blendv_pd(cont, intr, mask);
            let bits = _mm256_movemask_pd(mask);
            if bits != 0 {
                any_exercised = true;
                if bits == 0xF && k_max == nsteps {
                    k_max = k;
                }
            }
            v0 = v1;
        }

        let mut exited_cone = false;
        for step in (1..=(nsteps - 2)).rev() {
            if !any_exercised {
                rollback_pure_all_steps_4w_avx2(v, step, w_u, w_d);
                exited_cone = true;
                break;
            }
            let s_base = *d_pow.add(step);
            let mut k: isize;
            let mut new_k_max: usize;
            let mut new_any: bool;

            if k_max <= step {
                k = (k_max as isize) - 1;
                new_k_max = k_max;
                new_any = true;
            } else {
                k = step as isize;
                new_k_max = step + 1;
                new_any = false;
            }

            let mut v_right = *v.add((k + 1) as usize);
            if k_max <= step {
                *v.add(k_max) = _mm256_fmsub_pd(s_base, *ratio_pow.add(k_max), k_vec);
            }

            let mut stopped_at: isize = -1;
            let mut v_left = zero;
            while k >= 0 {
                let ku = k as usize;
                v_left = *v.add(ku);
                let cont = _mm256_fmadd_pd(w_u, v_right, _mm256_mul_pd(w_d, v_left));
                let intr = _mm256_fmsub_pd(s_base, *ratio_pow.add(ku), k_vec);
                let mask = _mm256_cmp_pd(intr, cont, _CMP_GT_OQ);
                *v.add(ku) = _mm256_blendv_pd(cont, intr, mask);
                let bits = _mm256_movemask_pd(mask);
                if bits == 0xF {
                    new_k_max = ku;
                    new_any = true;
                    v_right = v_left;
                    k -= 1;
                } else if bits != 0 {
                    new_any = true;
                    v_right = v_left;
                    k -= 1;
                } else {
                    stopped_at = k;
                    break;
                }
            }
            if stopped_at >= 1 {
                let stop_u = stopped_at as usize;
                if stop_u >= 2 {
                    rollback_pure_zone3_4w_avx2(v, 0, stop_u - 2, w_u, w_d);
                }
                let last = stop_u - 1;
                *v.add(last) = _mm256_fmadd_pd(w_u, v_left, _mm256_mul_pd(w_d, *v.add(last)));
            }
            k_max = new_k_max;
            any_exercised = new_any;
        }

        if exited_cone {
            _mm256_storeu_pd(c0.as_mut_ptr(), *v);
            out = c0;
        } else if !any_exercised {
            let cont_vec = _mm256_fmadd_pd(w_u, *v.add(1), _mm256_mul_pd(w_d, *v));
            _mm256_storeu_pd(c0.as_mut_ptr(), cont_vec);
            out = c0;
        } else if k_max == 0 {
            for l in 0..4 {
                out[l] = p[l].s0 - p[l].k;
                c0[l] = p[l].s0 * p[l].exp_neg_q_dt - p[l].k * p[l].disc;
            }
        } else {
            let cont_vec = _mm256_fmadd_pd(w_u, *v.add(1), _mm256_mul_pd(w_d, *v));
            let intr_vec = _mm256_sub_pd(s0_vec, k_vec);
            let v0_vec = _mm256_blendv_pd(cont_vec, intr_vec, _mm256_cmp_pd(intr_vec, cont_vec, _CMP_GT_OQ));
            _mm256_storeu_pd(c0.as_mut_ptr(), cont_vec);
            _mm256_storeu_pd(out.as_mut_ptr(), v0_vec);
        }
        for l in 0..4 {
            if !out[l].is_finite() {
                out[l] = f64::NAN;
            } else {
                out[l] = clamp_lower(out[l], max0(p[l].s0 - p[l].k));
            }
        }
    }

    (out, c0)
}

#[cfg(all(target_arch = "x86_64", target_feature = "avx2", target_feature = "fma"))]
#[derive(Clone, Copy)]
struct AdaptSlot {
    idx: usize,
    s0: f64,
    k: f64,
    r: f64,
    t: f64,
    sigma: f64,
    q: f64,
    intr: f64,
    n_prev: usize,
    v_prev: f64,
    c0_prev: f64,
    r_prev: f64,
    rung: usize,
    force_tian: bool,
    pp_fb: i32,
}

#[cfg(all(target_arch = "x86_64", target_feature = "avx2", target_feature = "fma"))]
#[inline(always)]
unsafe fn store_result(job: &BatchJob, idx: usize, price: f64, n_used: i32, reason: i8) {
    *job.out.add(idx) = price;
    if !job.n_used_out.is_null() {
        *job.n_used_out.add(idx) = n_used;
    }
    if !job.reason_out.is_null() {
        *job.reason_out.add(idx) = reason;
    }
}

/// Finish an adaptive slot from its current `(n_cur, rung, v_prev, c0_prev, r_prev)`
/// using the horizontal 4-step fused + Chen-Joshi OTM truncated kernel.
#[cfg(all(target_arch = "x86_64", target_feature = "avx2", target_feature = "fma"))]
unsafe fn finish_adapt_slot_scalar(
    job: &BatchJob,
    is_call: bool,
    mut sl: AdaptSlot,
    mut n_cur: usize,
    v: *mut f64,
    d_pow: *mut f64,
    ratio_pow: *mut f64,
) -> usize {
    let cfg = &job.cfg;
    let mu = cfg.tol / cfg.l2_n_ref;
    loop {
        let (v_cur, c0_cur, used_tian) = stacked_tree_single(
            is_call,
            sl.s0,
            sl.k,
            sl.r,
            sl.t,
            sl.sigma,
            sl.q,
            n_cur,
            cfg,
            sl.force_tian,
            sl.rung == 0 && cfg.is_american && cfg.pp_plateau_fallback,
            v,
            d_pow,
            ratio_pow,
        );
        if !v_cur.is_finite() {
            if sl.rung >= 1 && sl.v_prev.is_finite() {
                let p_out = if sl.rung >= 2 && sl.r_prev.is_finite() {
                    sl.r_prev
                } else {
                    sl.v_prev
                };
                store_result(job, sl.idx, p_out, sl.n_prev as i32, REASON_HIT_NMAX);
                return sl.pp_fb as usize;
            }
            if sl.sigma * sl.t.sqrt() <= 1e-12 {
                let v_deg = price_degenerate(is_call, sl.s0, sl.k, sl.r, sl.t, sl.q, cfg.is_american);
                if v_deg.is_finite() {
                    store_result(job, sl.idx, v_deg, 0, REASON_DEGENERATE);
                    return 0;
                }
            }
            store_result(job, sl.idx, f64::NAN, n_cur as i32, REASON_INVALID);
            return sl.pp_fb as usize;
        }

        if sl.rung == 0 && used_tian != 0 {
            sl.force_tian = true;
            if used_tian == 2 {
                sl.pp_fb = 1;
            }
        } else if sl.rung >= 1 && !sl.force_tian && used_tian != 0 {
            sl.force_tian = true;
            let (vp2, c0p2, _) = stacked_tree_single(
                is_call, sl.s0, sl.k, sl.r, sl.t, sl.sigma, sl.q, sl.n_prev, cfg, true, false,
                v, d_pow, ratio_pow,
            );
            if !vp2.is_finite() {
                store_result(job, sl.idx, f64::NAN, n_cur as i32, REASON_INVALID);
                return sl.pp_fb as usize;
            }
            sl.v_prev = vp2;
            sl.c0_prev = c0p2;
            sl.rung = 1;
        }

        let mut r_cur = 0.0f64;
        if sl.rung >= 1 {
            let n_d = n_cur as f64;
            let np_d = sl.n_prev as f64;
            let r_cont = if cfg.is_american {
                r_cur = clamp_lower((n_d * v_cur - np_d * sl.v_prev) / (n_d - np_d), sl.intr);
                (n_d * c0_cur - np_d * sl.c0_prev) / (n_d - np_d)
            } else {
                let n2 = n_d * n_d;
                let np2 = np_d * np_d;
                r_cur = max0((n2 * v_cur - np2 * sl.v_prev) / (n2 - np2));
                0.0
            };

            if sl.rung >= 2 {
                let dv = (v_cur - sl.v_prev).abs();
                let dr = (r_cur - sl.r_prev).abs();
                let mut proxy = if dr >= cfg.kappa_dv * dv { dr } else { cfg.kappa_dv * dv };
                if cfg.is_american
                    && cfg.use_root_cont_guard
                    && sl.intr > 0.0
                    && v_cur <= sl.intr + 1e-12
                    && r_cont.is_finite()
                {
                    let rc_err = max0(r_cont - sl.intr);
                    if rc_err > proxy {
                        proxy = rc_err;
                    }
                }
                let thresh = if cfg.tol_mode_id == 0 { mu * n_d } else { cfg.tol };
                if proxy <= thresh {
                    store_result(job, sl.idx, r_cur, n_cur as i32, REASON_CONVERGED);
                    return sl.pp_fb as usize;
                }
            }
        }

        if n_cur >= cfg.n_max {
            store_result(
                job,
                sl.idx,
                if sl.rung >= 1 { r_cur } else { v_cur },
                n_cur as i32,
                REASON_HIT_NMAX,
            );
            return sl.pp_fb as usize;
        }

        sl.v_prev = v_cur;
        sl.c0_prev = c0_cur;
        sl.r_prev = r_cur;
        sl.n_prev = n_cur;
        n_cur = (2 * n_cur + 1).min(cfg.n_max);
        sl.rung += 1;
    }
}

/// Process a batch of same-side (`is_call`) adaptive slots rung-by-rung with 4-wide
/// cross-option AVX2 for `n_cur <= SIMD4_MAX_N`, compacting out converged contracts
/// at each rung and seamlessly handing any deep tail (`n_cur > SIMD4_MAX_N` or `< 4`
/// remainder) to `finish_adapt_slot_scalar`.
#[cfg(all(target_arch = "x86_64", target_feature = "avx2", target_feature = "fma"))]
unsafe fn run_adaptive_group_4w(
    job: &BatchJob,
    is_call: bool,
    slots: &mut [AdaptSlot; 64],
    mut active_len: usize,
    ws: &mut WorkerScratch,
) -> usize {
    let cfg = &job.cfg;
    let mu = cfg.tol / cfg.l2_n_ref;
    let mut local_pp = 0usize;
    let mut n_cur = cfg.n_min;

    let mut next_buf = [MaybeUninit::<AdaptSlot>::uninit(); 64];

    while active_len > 0 && n_cur <= SIMD4_MAX_N {
        let mut next_len = 0usize;
        let mut pack_slots = [0usize; 4];
        let mut pack_params = [MaybeUninit::<Lane4Params>::uninit(); 4];
        let mut pack_cnt = 0usize;
        let check_pp = cfg.is_american && cfg.pp_plateau_fallback;

        let mut eu_slots = [0usize; 4];
        let mut eu_params = [MaybeUninit::<Lane4Params>::uninit(); 4];
        let mut eu_cnt = 0usize;

        for i in 0..active_len {
            let sl = slots[i];
            let lp_opt = prepare_lane4(
                is_call,
                sl.s0,
                sl.k,
                sl.r,
                sl.t,
                sl.sigma,
                sl.q,
                n_cur,
                cfg,
                sl.force_tian,
                sl.rung == 0 && check_pp,
            );
            match lp_opt {
                Some(lp) if lp.mode == Lane4Mode::PrunedAmerican => {
                    pack_slots[pack_cnt] = i;
                    pack_params[pack_cnt].write(lp);
                    pack_cnt += 1;
                    if pack_cnt == 4 {
                        let p4 = [
                            pack_params[0].assume_init(),
                            pack_params[1].assume_init(),
                            pack_params[2].assume_init(),
                            pack_params[3].assume_init(),
                        ];
                        let (v4, c4) = price_pack4_stacked_avx2(
                            is_call,
                            Lane4Mode::PrunedAmerican,
                            cfg.is_american,
                            &p4,
                            n_cur,
                            &mut ws.simd4,
                        );
                        for l in 0..4 {
                            let mut s_item = slots[pack_slots[l]];
                            let v_cur = v4[l];
                            let c0_cur = c4[l];
                            let used_tian = p4[l].used_tian;

                            if !v_cur.is_finite() {
                                if s_item.rung >= 1 && s_item.v_prev.is_finite() {
                                    let p_out = if s_item.rung >= 2 && s_item.r_prev.is_finite() {
                                        s_item.r_prev
                                    } else {
                                        s_item.v_prev
                                    };
                                    store_result(job, s_item.idx, p_out, s_item.n_prev as i32, REASON_HIT_NMAX);
                                    local_pp += s_item.pp_fb as usize;
                                } else {
                                    let (vp, dp, rp) = ws.ensure(job.ws_max_n);
                                    local_pp += finish_adapt_slot_scalar(job, is_call, s_item, n_cur, vp, dp, rp);
                                }
                                continue;
                            }

                            if s_item.rung == 0 && used_tian != 0 {
                                s_item.force_tian = true;
                                if used_tian == 2 {
                                    s_item.pp_fb = 1;
                                }
                            } else if s_item.rung >= 1 && !s_item.force_tian && used_tian != 0 {
                                s_item.force_tian = true;
                                let (vp, dp, rp) = ws.ensure(job.ws_max_n);
                                let (vp2, c0p2, _) = stacked_tree_single(
                                    is_call, s_item.s0, s_item.k, s_item.r, s_item.t, s_item.sigma, s_item.q,
                                    s_item.n_prev, cfg, true, false, vp, dp, rp,
                                );
                                if !vp2.is_finite() {
                                    store_result(job, s_item.idx, f64::NAN, n_cur as i32, REASON_INVALID);
                                    local_pp += s_item.pp_fb as usize;
                                    continue;
                                }
                                s_item.v_prev = vp2;
                                s_item.c0_prev = c0p2;
                                s_item.rung = 1;
                            }

                            let mut r_cur = 0.0f64;
                            if s_item.rung >= 1 {
                                let n_d = n_cur as f64;
                                let np_d = s_item.n_prev as f64;
                                r_cur = clamp_lower((n_d * v_cur - np_d * s_item.v_prev) / (n_d - np_d), s_item.intr);
                                let r_cont = (n_d * c0_cur - np_d * s_item.c0_prev) / (n_d - np_d);
                                if s_item.rung >= 2 {
                                    let dv = (v_cur - s_item.v_prev).abs();
                                    let dr = (r_cur - s_item.r_prev).abs();
                                    let mut proxy = if dr >= cfg.kappa_dv * dv { dr } else { cfg.kappa_dv * dv };
                                    if cfg.use_root_cont_guard
                                        && s_item.intr > 0.0
                                        && v_cur <= s_item.intr + 1e-12
                                        && r_cont.is_finite()
                                    {
                                        let rc_err = max0(r_cont - s_item.intr);
                                        if rc_err > proxy {
                                            proxy = rc_err;
                                        }
                                    }
                                    let thresh = if cfg.tol_mode_id == 0 { mu * n_d } else { cfg.tol };
                                    if proxy <= thresh {
                                        store_result(job, s_item.idx, r_cur, n_cur as i32, REASON_CONVERGED);
                                        local_pp += s_item.pp_fb as usize;
                                        continue;
                                    }
                                }
                            }

                            if n_cur >= cfg.n_max {
                                store_result(
                                    job,
                                    s_item.idx,
                                    if s_item.rung >= 1 { r_cur } else { v_cur },
                                    n_cur as i32,
                                    REASON_HIT_NMAX,
                                );
                                local_pp += s_item.pp_fb as usize;
                                continue;
                            }

                            s_item.v_prev = v_cur;
                            s_item.c0_prev = c0_cur;
                            s_item.r_prev = r_cur;
                            s_item.n_prev = n_cur;
                            s_item.rung += 1;
                            next_buf[next_len].write(s_item);
                            next_len += 1;
                        }
                        pack_cnt = 0;
                    }
                }
                Some(lp) => {
                    // Lane4Mode::European
                    eu_slots[eu_cnt] = i;
                    eu_params[eu_cnt].write(lp);
                    eu_cnt += 1;
                    if eu_cnt == 4 {
                        let p4 = [
                            eu_params[0].assume_init(),
                            eu_params[1].assume_init(),
                            eu_params[2].assume_init(),
                            eu_params[3].assume_init(),
                        ];
                        let (v4, c4) = price_pack4_stacked_avx2(
                            is_call,
                            Lane4Mode::European,
                            cfg.is_american,
                            &p4,
                            n_cur,
                            &mut ws.simd4,
                        );
                        for l in 0..4 {
                            let mut s_item = slots[eu_slots[l]];
                            let v_cur = v4[l];
                            let c0_cur = c4[l];
                            let used_tian = p4[l].used_tian;
                            if !v_cur.is_finite() {
                                let (vp, dp, rp) = ws.ensure(job.ws_max_n);
                                local_pp += finish_adapt_slot_scalar(job, is_call, s_item, n_cur, vp, dp, rp);
                                continue;
                            }
                            if s_item.rung == 0 && used_tian != 0 {
                                s_item.force_tian = true;
                                if used_tian == 2 {
                                    s_item.pp_fb = 1;
                                }
                            }
                            let mut r_cur = 0.0f64;
                            if s_item.rung >= 1 {
                                let n_d = n_cur as f64;
                                let np_d = s_item.n_prev as f64;
                                if cfg.is_american {
                                    r_cur = clamp_lower((n_d * v_cur - np_d * s_item.v_prev) / (n_d - np_d), s_item.intr);
                                } else {
                                    let n2 = n_d * n_d;
                                    let np2 = np_d * np_d;
                                    r_cur = max0((n2 * v_cur - np2 * s_item.v_prev) / (n2 - np2));
                                }
                                if s_item.rung >= 2 {
                                    let dv = (v_cur - s_item.v_prev).abs();
                                    let dr = (r_cur - s_item.r_prev).abs();
                                    let proxy = if dr >= cfg.kappa_dv * dv { dr } else { cfg.kappa_dv * dv };
                                    let thresh = if cfg.tol_mode_id == 0 { mu * n_d } else { cfg.tol };
                                    if proxy <= thresh {
                                        store_result(job, s_item.idx, r_cur, n_cur as i32, REASON_CONVERGED);
                                        local_pp += s_item.pp_fb as usize;
                                        continue;
                                    }
                                }
                            }
                            if n_cur >= cfg.n_max {
                                store_result(
                                    job,
                                    s_item.idx,
                                    if s_item.rung >= 1 { r_cur } else { v_cur },
                                    n_cur as i32,
                                    REASON_HIT_NMAX,
                                );
                                local_pp += s_item.pp_fb as usize;
                                continue;
                            }
                            s_item.v_prev = v_cur;
                            s_item.c0_prev = c0_cur;
                            s_item.r_prev = r_cur;
                            s_item.n_prev = n_cur;
                            s_item.rung += 1;
                            next_buf[next_len].write(s_item);
                            next_len += 1;
                        }
                        eu_cnt = 0;
                    }
                }
                None => {
                    let (vp, dp, rp) = ws.ensure(job.ws_max_n);
                    local_pp += finish_adapt_slot_scalar(job, is_call, sl, n_cur, vp, dp, rp);
                }
            }
        }

        // Flush any <4 remainders via padded 4-wide AVX2 (padding unused lanes with lane 0)
        // so every contract at N <= 255 executes the exact same untruncated tree regardless of thread count.
        if pack_cnt > 0 {
            let p0 = pack_params[0].assume_init();
            let mut p4 = [p0; 4];
            for l in 1..pack_cnt {
                p4[l] = pack_params[l].assume_init();
            }
            let (v4, c4) = price_pack4_stacked_avx2(
                is_call,
                Lane4Mode::PrunedAmerican,
                cfg.is_american,
                &p4,
                n_cur,
                &mut ws.simd4,
            );
            for l in 0..pack_cnt {
                let mut s_item = slots[pack_slots[l]];
                let v_cur = v4[l];
                let c0_cur = c4[l];
                let used_tian = p4[l].used_tian;

                if !v_cur.is_finite() {
                    if s_item.rung >= 1 && s_item.v_prev.is_finite() {
                        let p_out = if s_item.rung >= 2 && s_item.r_prev.is_finite() {
                            s_item.r_prev
                        } else {
                            s_item.v_prev
                        };
                        store_result(job, s_item.idx, p_out, s_item.n_prev as i32, REASON_HIT_NMAX);
                        local_pp += s_item.pp_fb as usize;
                    } else {
                        let (vp, dp, rp) = ws.ensure(job.ws_max_n);
                        local_pp += finish_adapt_slot_scalar(job, is_call, s_item, n_cur, vp, dp, rp);
                    }
                    continue;
                }

                if s_item.rung == 0 && used_tian != 0 {
                    s_item.force_tian = true;
                    if used_tian == 2 {
                        s_item.pp_fb = 1;
                    }
                } else if s_item.rung >= 1 && !s_item.force_tian && used_tian != 0 {
                    s_item.force_tian = true;
                    let (vp, dp, rp) = ws.ensure(job.ws_max_n);
                    let (vp2, c0p2, _) = stacked_tree_single(
                        is_call, s_item.s0, s_item.k, s_item.r, s_item.t, s_item.sigma, s_item.q,
                        s_item.n_prev, cfg, true, false, vp, dp, rp,
                    );
                    if !vp2.is_finite() {
                        store_result(job, s_item.idx, f64::NAN, n_cur as i32, REASON_INVALID);
                        local_pp += s_item.pp_fb as usize;
                        continue;
                    }
                    s_item.v_prev = vp2;
                    s_item.c0_prev = c0p2;
                    s_item.rung = 1;
                }

                let mut r_cur = 0.0f64;
                if s_item.rung >= 1 {
                    let n_d = n_cur as f64;
                    let np_d = s_item.n_prev as f64;
                    r_cur = clamp_lower((n_d * v_cur - np_d * s_item.v_prev) / (n_d - np_d), s_item.intr);
                    let r_cont = (n_d * c0_cur - np_d * s_item.c0_prev) / (n_d - np_d);
                    if s_item.rung >= 2 {
                        let dv = (v_cur - s_item.v_prev).abs();
                        let dr = (r_cur - s_item.r_prev).abs();
                        let mut proxy = if dr >= cfg.kappa_dv * dv { dr } else { cfg.kappa_dv * dv };
                        if cfg.use_root_cont_guard
                            && s_item.intr > 0.0
                            && v_cur <= s_item.intr + 1e-12
                            && r_cont.is_finite()
                        {
                            let rc_err = max0(r_cont - s_item.intr);
                            if rc_err > proxy {
                                proxy = rc_err;
                            }
                        }
                        let thresh = if cfg.tol_mode_id == 0 { mu * n_d } else { cfg.tol };
                        if proxy <= thresh {
                            store_result(job, s_item.idx, r_cur, n_cur as i32, REASON_CONVERGED);
                            local_pp += s_item.pp_fb as usize;
                            continue;
                        }
                    }
                }

                if n_cur >= cfg.n_max {
                    store_result(
                        job,
                        s_item.idx,
                        if s_item.rung >= 1 { r_cur } else { v_cur },
                        n_cur as i32,
                        REASON_HIT_NMAX,
                    );
                    local_pp += s_item.pp_fb as usize;
                    continue;
                }

                s_item.v_prev = v_cur;
                s_item.c0_prev = c0_cur;
                s_item.r_prev = r_cur;
                s_item.n_prev = n_cur;
                s_item.rung += 1;
                next_buf[next_len].write(s_item);
                next_len += 1;
            }
        }
        if eu_cnt > 0 {
            let p0 = eu_params[0].assume_init();
            let mut p4 = [p0; 4];
            for l in 1..eu_cnt {
                p4[l] = eu_params[l].assume_init();
            }
            let (v4, c4) = price_pack4_stacked_avx2(
                is_call,
                Lane4Mode::European,
                cfg.is_american,
                &p4,
                n_cur,
                &mut ws.simd4,
            );
            for l in 0..eu_cnt {
                let mut s_item = slots[eu_slots[l]];
                let v_cur = v4[l];
                let c0_cur = c4[l];
                let used_tian = p4[l].used_tian;
                if !v_cur.is_finite() {
                    let (vp, dp, rp) = ws.ensure(job.ws_max_n);
                    local_pp += finish_adapt_slot_scalar(job, is_call, s_item, n_cur, vp, dp, rp);
                    continue;
                }
                if s_item.rung == 0 && used_tian != 0 {
                    s_item.force_tian = true;
                    if used_tian == 2 {
                        s_item.pp_fb = 1;
                    }
                }
                let mut r_cur = 0.0f64;
                if s_item.rung >= 1 {
                    let n_d = n_cur as f64;
                    let np_d = s_item.n_prev as f64;
                    if cfg.is_american {
                        r_cur = clamp_lower((n_d * v_cur - np_d * s_item.v_prev) / (n_d - np_d), s_item.intr);
                    } else {
                        let n2 = n_d * n_d;
                        let np2 = np_d * np_d;
                        r_cur = max0((n2 * v_cur - np2 * s_item.v_prev) / (n2 - np2));
                    }
                    if s_item.rung >= 2 {
                        let dv = (v_cur - s_item.v_prev).abs();
                        let dr = (r_cur - s_item.r_prev).abs();
                        let proxy = if dr >= cfg.kappa_dv * dv { dr } else { cfg.kappa_dv * dv };
                        let thresh = if cfg.tol_mode_id == 0 { mu * n_d } else { cfg.tol };
                        if proxy <= thresh {
                            store_result(job, s_item.idx, r_cur, n_cur as i32, REASON_CONVERGED);
                            local_pp += s_item.pp_fb as usize;
                            continue;
                        }
                    }
                }
                if n_cur >= cfg.n_max {
                    store_result(
                        job,
                        s_item.idx,
                        if s_item.rung >= 1 { r_cur } else { v_cur },
                        n_cur as i32,
                        REASON_HIT_NMAX,
                    );
                    local_pp += s_item.pp_fb as usize;
                    continue;
                }
                s_item.v_prev = v_cur;
                s_item.c0_prev = c0_cur;
                s_item.r_prev = r_cur;
                s_item.n_prev = n_cur;
                s_item.rung += 1;
                next_buf[next_len].write(s_item);
                next_len += 1;
            }
        }

        for k in 0..next_len {
            slots[k] = next_buf[k].assume_init();
        }
        active_len = next_len;
        if n_cur >= cfg.n_max {
            break;
        }
        n_cur = (2 * n_cur + 1).min(cfg.n_max);
    }

    if active_len > 0 {
        let (vp, dp, rp) = ws.ensure(job.ws_max_n);
        for i in 0..active_len {
            local_pp += finish_adapt_slot_scalar(job, is_call, slots[i], n_cur, vp, dp, rp);
        }
    }
    local_pp
}

// =============================================================================
// Persistent Worker Thread Pool with Anti-4K-Aliasing Scratchpads
// =============================================================================

struct WorkerScratch {
    buf: Vec<f64>,
    sub_len: usize,
    #[cfg(all(target_arch = "x86_64", target_feature = "avx2", target_feature = "fma"))]
    simd4: Simd4Workspace,
}

impl WorkerScratch {
    fn new() -> Self {
        Self {
            buf: Vec::new(),
            sub_len: 0,
            #[cfg(all(target_arch = "x86_64", target_feature = "avx2", target_feature = "fma"))]
            simd4: Simd4Workspace::new(),
        }
    }

    #[inline(always)]
    fn ensure(&mut self, max_n: usize) -> (*mut f64, *mut f64, *mut f64) {
        let mut sl = ((max_n + 9) + 7) & !7;
        // Anti-4K-aliasing stride padding (matching v10/v14)
        if ((sl * 8) & 4095) == 0 {
            sl += 8;
        }
        let total = 3 * sl;
        if self.buf.len() < total {
            self.buf.resize(total, 0.0);
        }
        self.sub_len = sl;
        let base = self.buf.as_mut_ptr();
        unsafe { (base, base.add(sl), base.add(2 * sl)) }
    }
}

#[repr(align(64))]
struct CachePadded<T>(T);

#[derive(Clone, Copy)]
struct BatchJob {
    cp: *const i8,
    s: *const f64,
    k: *const f64,
    r: *const f64,
    t: *const f64,
    sigma: *const f64,
    q: *const f64,
    order: *const u32,
    out: *mut f64,
    n_used_out: *mut i32,
    reason_out: *mut i8,
    n: usize,
    ws_max_n: usize,
    user_chunk: usize,
    use_ftz_daz: bool,
    cfg: EvalConfig,
    active_workers: usize,
    total_spawned: usize,
}

unsafe impl Send for BatchJob {}
unsafe impl Sync for BatchJob {}

struct PoolShared {
    next_chunk: CachePadded<AtomicUsize>,
    finished_workers: CachePadded<AtomicUsize>,
    gen_atomic: CachePadded<AtomicU64>,
    sleeping_workers: CachePadded<AtomicUsize>,
    main_sleeping: CachePadded<AtomicBool>,
    pp_fb_total: CachePadded<AtomicUsize>,
    job: UnsafeCell<MaybeUninit<BatchJob>>,
    state: Mutex<()>,
    worker_cv: Condvar,
    done_cv: Condvar,
}

unsafe impl Sync for PoolShared {}

struct ThreadPool {
    shared: &'static PoolShared,
    num_workers: Mutex<usize>,
    main_ws: Mutex<WorkerScratch>,
    main_order: Mutex<(Vec<u32>, Vec<u8>)>,
}

static GLOBAL_POOL: OnceLock<ThreadPool> = OnceLock::new();

fn get_pool() -> &'static ThreadPool {
    GLOBAL_POOL.get_or_init(|| {
        let shared: &'static PoolShared = Box::leak(Box::new(PoolShared {
            next_chunk: CachePadded(AtomicUsize::new(0)),
            finished_workers: CachePadded(AtomicUsize::new(0)),
            gen_atomic: CachePadded(AtomicU64::new(0)),
            sleeping_workers: CachePadded(AtomicUsize::new(0)),
            main_sleeping: CachePadded(AtomicBool::new(false)),
            pp_fb_total: CachePadded(AtomicUsize::new(0)),
            job: UnsafeCell::new(MaybeUninit::uninit()),
            state: Mutex::new(()),
            worker_cv: Condvar::new(),
            done_cv: Condvar::new(),
        }));
        ThreadPool {
            shared,
            num_workers: Mutex::new(0),
            main_ws: Mutex::new(WorkerScratch::new()),
            main_order: Mutex::new((Vec::new(), Vec::new())),
        }
    })
}

#[inline(always)]
fn chunk_bounds(c: usize, n: usize, user_chunk: usize, is_adapt: bool) -> (usize, usize) {
    let sz = if user_chunk > 0 {
        user_chunk
    } else if is_adapt {
        32
    } else {
        32
    };
    let start = c.saturating_mul(sz);
    (start, start.saturating_add(sz).min(n))
}

#[cfg(all(target_arch = "x86_64", target_feature = "avx2", target_feature = "fma"))]
unsafe fn execute_fixed_subblock_4w(
    job: &BatchJob,
    b_start: usize,
    b_end: usize,
    ws: &mut WorkerScratch,
) -> usize {
    let cfg = &job.cfg;
    let nsteps = cfg.nsteps;
    let n_half = cfg.n_half;
    let n_d = nsteps as f64;
    let nh_d = n_half as f64;
    let n2 = n_d * n_d;
    let nh2 = nh_d * nh_d;

    // 4 buckets: 0 = put PrunedAm, 1 = call PrunedAm, 2 = put Euro, 3 = call Euro
    let mut b_idx = [[0usize; 4]; 4];
    let mut b_s0 = [[0.0f64; 4]; 4];
    let mut b_k = [[0.0f64; 4]; 4];
    let mut b_p_h = [[MaybeUninit::<Lane4Params>::uninit(); 4]; 4];
    let mut b_p_n = [[MaybeUninit::<Lane4Params>::uninit(); 4]; 4];
    let mut b_cnt = [0usize; 4];

    for pos in b_start..b_end {
        let idx = if job.order.is_null() {
            pos
        } else {
            *job.order.add(pos) as usize
        };
        let cp = *job.cp.add(idx);
        let s0 = *job.s.add(idx);
        let k_s = *job.k.add(idx);
        let r = *job.r.add(idx);
        let t = *job.t.add(idx);
        let sig = *job.sigma.add(idx);
        let q = *job.q.add(idx);

        if !is_valid_row(s0, k_s, r, t, sig, q) {
            store_result(job, idx, f64::NAN, 0, REASON_INVALID);
            continue;
        }
        let is_call = cp > 0;
        if t == 0.0 || sig == 0.0 {
            let p_deg = price_degenerate(is_call, s0, k_s, r, t, q, cfg.is_american);
            store_result(job, idx, p_deg, 0, REASON_DEGENERATE);
            continue;
        }

        let lp_h = prepare_lane4(is_call, s0, k_s, r, t, sig, q, n_half, cfg, false, false);
        let lp_n = match lp_h {
            Some(lh) => {
                let ft = lh.used_tian != 0;
                prepare_lane4(is_call, s0, k_s, r, t, sig, q, nsteps, cfg, ft, false)
            }
            None => None,
        };

        if let (Some(lh), Some(ln)) = (lp_h, lp_n) {
            if lh.mode == ln.mode && !(lh.used_tian == 0 && ln.used_tian != 0) {
                let b = match (is_call, lh.mode) {
                    (false, Lane4Mode::PrunedAmerican) => 0,
                    (true, Lane4Mode::PrunedAmerican) => 1,
                    (false, Lane4Mode::European) => 2,
                    (true, Lane4Mode::European) => 3,
                };
                let c = b_cnt[b];
                b_idx[b][c] = idx;
                b_s0[b][c] = s0;
                b_k[b][c] = k_s;
                b_p_h[b][c].write(lh);
                b_p_n[b][c].write(ln);
                b_cnt[b] = c + 1;
                if c + 1 == 4 {
                    let ph = [
                        b_p_h[b][0].assume_init(),
                        b_p_h[b][1].assume_init(),
                        b_p_h[b][2].assume_init(),
                        b_p_h[b][3].assume_init(),
                    ];
                    let pn = [
                        b_p_n[b][0].assume_init(),
                        b_p_n[b][1].assume_init(),
                        b_p_n[b][2].assume_init(),
                        b_p_n[b][3].assume_init(),
                    ];
                    let (vh, _) = price_pack4_stacked_avx2(is_call, lh.mode, cfg.is_american, &ph, n_half, &mut ws.simd4);
                    let (vn, _) = price_pack4_stacked_avx2(is_call, lh.mode, cfg.is_american, &pn, nsteps, &mut ws.simd4);
                    let xi = if is_call { 1.0 } else { -1.0 };
                    for l in 0..4 {
                        if !(vh[l].is_finite() && vn[l].is_finite()) {
                            store_result(job, b_idx[b][l], f64::NAN, nsteps as i32, REASON_INVALID);
                        } else {
                            let price = if cfg.is_american {
                                clamp_lower((n_d * vn[l] - nh_d * vh[l]) / (n_d - nh_d), max0(xi * (b_s0[b][l] - b_k[b][l])))
                            } else {
                                max0((n2 * vn[l] - nh2 * vh[l]) / (n2 - nh2))
                            };
                            store_result(job, b_idx[b][l], price, nsteps as i32, REASON_FIXED_N);
                        }
                    }
                    b_cnt[b] = 0;
                }
                continue;
            }
        }

        // Scalar fallback for non-packable lane.
        let (vp, dp, rp) = ws.ensure(job.ws_max_n);
        let (price, n_used, reason, _) = stacked_richardson_single(
            cp, s0, k_s, r, t, sig, q, cfg, vp, dp, rp,
        );
        store_result(job, idx, price, n_used, reason);
    }

    // Flush <4 remainders per bucket via padded 4-wide AVX2.
    for b in 0..4 {
        let cnt = b_cnt[b];
        if cnt == 0 {
            continue;
        }
        let is_call = (b & 1) != 0;
        let mode = if b < 2 { Lane4Mode::PrunedAmerican } else { Lane4Mode::European };
        let ph0 = b_p_h[b][0].assume_init();
        let pn0 = b_p_n[b][0].assume_init();
        let mut ph = [ph0; 4];
        let mut pn = [pn0; 4];
        for l in 1..cnt {
            ph[l] = b_p_h[b][l].assume_init();
            pn[l] = b_p_n[b][l].assume_init();
        }
        let (vh, _) = price_pack4_stacked_avx2(is_call, mode, cfg.is_american, &ph, n_half, &mut ws.simd4);
        let (vn, _) = price_pack4_stacked_avx2(is_call, mode, cfg.is_american, &pn, nsteps, &mut ws.simd4);
        let xi = if is_call { 1.0 } else { -1.0 };
        for l in 0..cnt {
            if !(vh[l].is_finite() && vn[l].is_finite()) {
                store_result(job, b_idx[b][l], f64::NAN, nsteps as i32, REASON_INVALID);
            } else {
                let price = if cfg.is_american {
                    clamp_lower((n_d * vn[l] - nh_d * vh[l]) / (n_d - nh_d), max0(xi * (b_s0[b][l] - b_k[b][l])))
                } else {
                    max0((n2 * vn[l] - nh2 * vh[l]) / (n2 - nh2))
                };
                store_result(job, b_idx[b][l], price, nsteps as i32, REASON_FIXED_N);
            }
        }
    }
    0
}

#[cfg(all(target_arch = "x86_64", target_feature = "avx2", target_feature = "fma"))]
unsafe fn execute_adaptive_subblock_4w(
    job: &BatchJob,
    b_start: usize,
    b_end: usize,
    ws: &mut WorkerScratch,
) -> usize {
    let cfg = &job.cfg;
    let mu = cfg.tol / cfg.l2_n_ref;
    let n_first_check = (4 * cfg.n_min + 3).min(cfg.n_max);
    let sc_thresh = if cfg.tol_mode_id == 0 {
        mu * (n_first_check as f64)
    } else {
        cfg.tol
    };

    let empty_slot = AdaptSlot {
        idx: 0,
        s0: 0.0,
        k: 0.0,
        r: 0.0,
        t: 0.0,
        sigma: 0.0,
        q: 0.0,
        intr: 0.0,
        n_prev: 0,
        v_prev: 0.0,
        c0_prev: 0.0,
        r_prev: 0.0,
        rung: 0,
        force_tian: false,
        pp_fb: 0,
    };
    let mut put_slots = [empty_slot; 64];
    let mut call_slots = [empty_slot; 64];
    let mut n_puts = 0usize;
    let mut n_calls = 0usize;

    for pos in b_start..b_end {
        let idx = if job.order.is_null() {
            pos
        } else {
            *job.order.add(pos) as usize
        };
        let cp = *job.cp.add(idx);
        let s0 = *job.s.add(idx);
        let k_s = *job.k.add(idx);
        let r = *job.r.add(idx);
        let t = *job.t.add(idx);
        let sig = *job.sigma.add(idx);
        let q = *job.q.add(idx);

        if !is_valid_row(s0, k_s, r, t, sig, q) {
            store_result(job, idx, f64::NAN, 0, REASON_INVALID);
            continue;
        }
        let is_call = cp > 0;
        if t == 0.0 || sig == 0.0 {
            let p_deg = price_degenerate(is_call, s0, k_s, r, t, q, cfg.is_american);
            store_result(job, idx, p_deg, 0, REASON_DEGENERATE);
            continue;
        }
        let xi = if is_call { 1.0 } else { -1.0 };
        let intr = max0(xi * (s0 - k_s));

        if cfg.use_analytic_sc {
            if !cfg.is_american || is_merton_no_exercise(is_call, r, q) {
                store_result(job, idx, bs_exact(xi, s0, k_s, r, q, sig, t), 0, REASON_MERTON_BS);
                continue;
            }
            if is_perpetual_immediate_exercise(is_call, s0, k_s, r, q, sig) {
                store_result(job, idx, intr, 0, REASON_PERPETUAL_EX);
                continue;
            }
            if r >= 0.0 && q >= 0.0 {
                let (v_eu, eep_ub) = eval_eu_and_eep_ub(is_call, s0, k_s, r, q, sig, t);
                if v_eu.is_finite() && eep_ub.is_finite() && eep_ub <= sc_thresh {
                    store_result(job, idx, clamp_lower(v_eu, intr), 0, REASON_EEP_BOUND);
                    continue;
                }
            }
        }

        let sl = AdaptSlot {
            idx,
            s0,
            k: k_s,
            r,
            t,
            sigma: sig,
            q,
            intr,
            n_prev: 0,
            v_prev: 0.0,
            c0_prev: 0.0,
            r_prev: 0.0,
            rung: 0,
            force_tian: false,
            pp_fb: 0,
        };
        if is_call {
            call_slots[n_calls] = sl;
            n_calls += 1;
        } else {
            put_slots[n_puts] = sl;
            n_puts += 1;
        }
    }

    let mut local_pp = 0usize;
    if n_puts > 0 {
        local_pp += run_adaptive_group_4w(job, false, &mut put_slots, n_puts, ws);
    }
    if n_calls > 0 {
        local_pp += run_adaptive_group_4w(job, true, &mut call_slots, n_calls, ws);
    }
    local_pp
}

#[inline(always)]
unsafe fn execute_chunk(job: &BatchJob, start: usize, end: usize, ws: &mut WorkerScratch) -> usize {
    #[cfg(all(target_arch = "x86_64", target_feature = "avx2", target_feature = "fma"))]
    {
        if job.cfg.use_adaptive {
            let mut local_pp = 0usize;
            let mut p = start;
            while p < end {
                let b_end = (p + 64).min(end);
                local_pp += execute_adaptive_subblock_4w(job, p, b_end, ws);
                p = b_end;
            }
            return local_pp;
        }
        if job.cfg.nsteps <= SIMD4_MAX_N {
            let mut p = start;
            while p < end {
                let b_end = (p + 64).min(end);
                execute_fixed_subblock_4w(job, p, b_end, ws);
                p = b_end;
            }
            return 0;
        }
    }

    let (v_ptr, d_ptr, r_ptr) = ws.ensure(job.ws_max_n);
    let mut local_pp = 0usize;
    for pos in start..end {
        let idx = if job.order.is_null() {
            pos
        } else {
            *job.order.add(pos) as usize
        };
        let (price, n_used, reason, pp_fb) = stacked_richardson_single(
            *job.cp.add(idx),
            *job.s.add(idx),
            *job.k.add(idx),
            *job.r.add(idx),
            *job.t.add(idx),
            *job.sigma.add(idx),
            *job.q.add(idx),
            &job.cfg,
            v_ptr,
            d_ptr,
            r_ptr,
        );
        *job.out.add(idx) = price;
        if !job.n_used_out.is_null() {
            *job.n_used_out.add(idx) = n_used;
        }
        if !job.reason_out.is_null() {
            *job.reason_out.add(idx) = reason;
        }
        local_pp += pp_fb as usize;
    }
    local_pp
}

fn worker_loop(worker_id: usize, init_gen: u64, shared: &'static PoolShared) {
    let mut ws = WorkerScratch::new();
    let mut seen_gen: u64 = init_gen;

    loop {
        // Lock-free passive spin (matching libgomp) before parking on Condvar.
        let mut cur_gen = shared.gen_atomic.0.load(Ordering::Acquire);
        if cur_gen == seen_gen {
            for _ in 0..65536 {
                cur_gen = shared.gen_atomic.0.load(Ordering::Acquire);
                if cur_gen != seen_gen {
                    break;
                }
                std::hint::spin_loop();
            }
        }
        if cur_gen == seen_gen {
            shared.sleeping_workers.0.fetch_add(1, Ordering::SeqCst);
            {
                let mut g = shared.state.lock().unwrap();
                loop {
                    cur_gen = shared.gen_atomic.0.load(Ordering::SeqCst);
                    if cur_gen != seen_gen {
                        break;
                    }
                    g = shared.worker_cv.wait(g).unwrap();
                }
            }
            shared.sleeping_workers.0.fetch_sub(1, Ordering::Release);
        }

        seen_gen = cur_gen;
        let job = unsafe { (*shared.job.get()).assume_init_read() };

        if worker_id < job.active_workers {
            let _mxcsr = MxcsrGuard::enter(job.use_ftz_daz);
            let mut local_pp = 0usize;
            let is_adapt = job.cfg.use_adaptive;
            loop {
                let c = shared.next_chunk.0.fetch_add(1, Ordering::Relaxed);
                let (start, end) = chunk_bounds(c, job.n, job.user_chunk, is_adapt);
                if start >= job.n {
                    break;
                }
                local_pp += unsafe { execute_chunk(&job, start, end, &mut ws) };
            }
            drop(_mxcsr);
            if local_pp > 0 {
                shared.pp_fb_total.0.fetch_add(local_pp, Ordering::Relaxed);
            }
        }

        let done = shared.finished_workers.0.fetch_add(1, Ordering::SeqCst) + 1;
        if done == job.total_spawned && shared.main_sleeping.0.load(Ordering::SeqCst) {
            let _g = shared.state.lock().unwrap();
            shared.done_cv.notify_one();
        }
    }
}

fn ensure_workers(pool: &'static ThreadPool, needed: usize) -> usize {
    let mut cur = pool.num_workers.lock().unwrap();
    if *cur < needed {
        let init_gen = pool.shared.gen_atomic.0.load(Ordering::Acquire);
        while *cur < needed {
            let wid = *cur;
            let shared = pool.shared;
            thread::Builder::new()
                .name(format!("v14r-stack-{}", wid))
                .spawn(move || worker_loop(wid, init_gen, shared))
                .expect("failed to spawn v14r worker thread");
            *cur += 1;
        }
    }
    *cur
}

fn resolve_hybrid_threads(num_threads: i32) -> usize {
    if num_threads > 0 {
        return num_threads as usize;
    }
    let max_t = thread::available_parallelism()
        .map(|p| p.get())
        .unwrap_or(1);
    if max_t >= 18 {
        14
    } else {
        max_t
    }
}

// =============================================================================
// C ABI Exports
// =============================================================================

#[no_mangle]
pub extern "C" fn v14r_price_batch_stacked_lr_richardson(
    cp: *const i8,
    s: *const f64,
    k: *const f64,
    r: *const f64,
    t: *const f64,
    sigma: *const f64,
    q: *const f64,
    out: *mut f64,
    n_used_out: *mut i32,
    reason_out: *mut i8,
    pp_fb_out: *mut i32,
    n: usize,
    tol: f64,
    nsteps: i32,
    is_american: u8,
    use_adaptive: u8,
    use_truncation: u8,
    use_lpt: u8,
    use_ftz_daz: u8,
    fuse_k: i32,
    tol_mode_id: i32,
    l2_n_ref: f64,
    n_min: i32,
    n_max: i32,
    kappa_dv: f64,
    use_boundary: u8,
    use_analytic_sc: u8,
    use_root_cont_guard: u8,
    pp_plateau_fallback: u8,
    otm_eps_mode_id: i32,
    otm_eps: f64,
    otm_eta: f64,
    min_fuse_len: i32,
    fuse_zone3: u8,
    parallel: u8,
    num_threads: i32,
    chunk_size: i32,
) -> i32 {
    if n == 0 {
        if !pp_fb_out.is_null() {
            unsafe { *pp_fb_out = 0 };
        }
        return ABI_OK;
    }
    if cp.is_null()
        || s.is_null()
        || k.is_null()
        || r.is_null()
        || t.is_null()
        || sigma.is_null()
        || q.is_null()
        || out.is_null()
    {
        return ABI_ERR_NULL_PTR;
    }

    let is_am = is_american != 0;
    let is_adapt = use_adaptive != 0;
    let use_trunc = use_truncation != 0;
    let use_bnd = use_boundary != 0;
    let use_sc = use_analytic_sc != 0;
    let fk = fuse_k.clamp(1, 4) as usize;

    if is_adapt {
        if !(tol.is_finite() && tol > 0.0) || n_min < 3 || (n_min & 1) == 0 || n_max < 2 * n_min + 1 || (n_max & 1) == 0 {
            return ABI_ERR_INVALID_ARG;
        }
    } else if nsteps < 3 || (nsteps & 1) == 0 {
        return ABI_ERR_INVALID_ARG;
    }

    // Strict callput validation in {-1, +1}.
    let cp_slice = unsafe { std::slice::from_raw_parts(cp, n) };
    for &c in cp_slice {
        if c != 1 && c != -1 {
            return ABI_ERR_INVALID_CALLPUT;
        }
    }

    let nsteps_u = nsteps.max(3) as usize;
    let n_half_u = ((nsteps_u - 2) / 2) | 1;
    let n_min_u = n_min.max(3) as usize;
    let n_max_u = n_max.max(n_min).max(3) as usize;

    let otm_c_eff = compute_otm_c_eff(
        is_adapt,
        use_trunc,
        otm_eps_mode_id,
        otm_eps,
        otm_eta,
        tol,
        tol_mode_id,
        l2_n_ref,
        n_min_u,
        n_max_u,
    );

    #[cfg(target_arch = "x86_64")]
    let use_avx2 = std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma");
    #[cfg(not(target_arch = "x86_64"))]
    let use_avx2 = false;

    let cfg = EvalConfig {
        nsteps: nsteps_u,
        n_half: n_half_u,
        n_min: n_min_u,
        n_max: n_max_u,
        tol,
        l2_n_ref,
        kappa_dv,
        otm_c_eff,
        is_american: is_am,
        use_boundary: use_bnd,
        use_adaptive: is_adapt,
        tol_mode_id,
        use_analytic_sc: use_sc,
        use_root_cont_guard: use_root_cont_guard != 0,
        pp_plateau_fallback: pp_plateau_fallback != 0,
        use_truncation: use_trunc,
        otm_eps_mode_id,
        fuse_k: fk,
        min_fuse_len: min_fuse_len.max(1) as usize,
        fuse_zone3: fuse_zone3 != 0,
        use_avx2,
    };

    let n_slots = if parallel == 0 {
        1
    } else {
        resolve_hybrid_threads(num_threads)
    };
    let est_n = if is_adapt {
        (4 * n_min_u + 3).min(n_max_u) as u64
    } else {
        nsteps_u as u64
    };
    let total_work = (n as u64).saturating_mul(est_n * est_n);
    let use_threads = parallel != 0 && n_slots > 1 && n >= 2 && total_work >= PARALLEL_WORK_THRESHOLD;

    let pool = get_pool();
    let mut order_guard = pool.main_order.lock().unwrap();
    let order_ptr: *const u32 = if use_threads && use_lpt != 0 {
        let (ref mut order, ref mut buckets) = *order_guard;
        order.resize(n, 0);
        buckets.resize(n, 0);
        let s_sl = unsafe { std::slice::from_raw_parts(s, n) };
        let k_sl = unsafe { std::slice::from_raw_parts(k, n) };
        let r_sl = unsafe { std::slice::from_raw_parts(r, n) };
        let t_sl = unsafe { std::slice::from_raw_parts(t, n) };
        let sig_sl = unsafe { std::slice::from_raw_parts(sigma, n) };
        let q_sl = unsafe { std::slice::from_raw_parts(q, n) };

        if is_adapt {
            let mut counts = [0usize; 16];
            for i in 0..n {
                let b = lpt_bucket_adaptive(
                    cp_slice[i], s_sl[i], k_sl[i], r_sl[i], t_sl[i], sig_sl[i], q_sl[i],
                    n_max_u, is_am, use_bnd, use_sc,
                );
                buckets[i] = b;
                counts[b as usize] += 1;
            }
            let mut offsets = [0usize; 16];
            let mut acc = 0usize;
            for b in (0..16).rev() {
                offsets[b] = acc;
                acc += counts[b];
            }
            for i in 0..n {
                let b = buckets[i] as usize;
                order[offsets[b]] = i as u32;
                offsets[b] += 1;
            }
        } else {
            let mut counts = [0usize; 8];
            for i in 0..n {
                let b = lpt_bucket_fixed_n(
                    cp_slice[i], s_sl[i], k_sl[i], r_sl[i], t_sl[i], sig_sl[i], q_sl[i],
                    nsteps_u, is_am, use_bnd,
                );
                buckets[i] = b;
                counts[b as usize] += 1;
            }
            let mut offsets = [0usize; 8];
            let mut acc = 0usize;
            for b in (0..8).rev() {
                offsets[b] = acc;
                acc += counts[b];
            }
            for i in 0..n {
                let b = buckets[i] as usize;
                order[offsets[b]] = i as u32;
                offsets[b] += 1;
            }
        }
        order.as_ptr()
    } else {
        std::ptr::null()
    };

    let ws_max_n = if is_adapt { n_max_u } else { nsteps_u };
    let user_chunk = if chunk_size > 0 { chunk_size as usize } else { 0 };

    let mut main_ws = pool.main_ws.lock().unwrap();

    if !use_threads {
        let job = BatchJob {
            cp,
            s,
            k,
            r,
            t,
            sigma,
            q,
            order: std::ptr::null(),
            out,
            n_used_out,
            reason_out,
            n,
            ws_max_n,
            user_chunk,
            use_ftz_daz: use_ftz_daz != 0,
            cfg,
            active_workers: 0,
            total_spawned: 0,
        };
        let _mxcsr = MxcsrGuard::enter(job.use_ftz_daz);
        let pp = unsafe { execute_chunk(&job, 0, n, &mut main_ws) };
        drop(_mxcsr);
        if !pp_fb_out.is_null() {
            unsafe { *pp_fb_out = pp as i32 };
        }
        return ABI_OK;
    }

    let eff_threads = n_slots.min(n);
    let active_workers = eff_threads - 1;
    let total_spawned = ensure_workers(pool, active_workers);

    let job = BatchJob {
        cp,
        s,
        k,
        r,
        t,
        sigma,
        q,
        order: order_ptr,
        out,
        n_used_out,
        reason_out,
        n,
        ws_max_n,
        user_chunk,
        use_ftz_daz: use_ftz_daz != 0,
        cfg,
        active_workers,
        total_spawned,
    };

    let shared = pool.shared;
    shared.next_chunk.0.store(0, Ordering::Relaxed);
    shared.finished_workers.0.store(0, Ordering::Relaxed);
    shared.pp_fb_total.0.store(0, Ordering::Relaxed);
    unsafe {
        *shared.job.get() = MaybeUninit::new(job);
    }

    let new_gen = shared.gen_atomic.0.load(Ordering::Relaxed).wrapping_add(1);
    shared.gen_atomic.0.store(new_gen, Ordering::SeqCst);
    if shared.sleeping_workers.0.load(Ordering::SeqCst) > 0 {
        let _g = shared.state.lock().unwrap();
        shared.worker_cv.notify_all();
    }

    // Main thread acts as worker #0 with region-scoped MXCSR FTZ/DAZ.
    let mut main_pp = 0usize;
    {
        let _mxcsr = MxcsrGuard::enter(job.use_ftz_daz);
        loop {
            let c = shared.next_chunk.0.fetch_add(1, Ordering::Relaxed);
            let (start, end) = chunk_bounds(c, n, user_chunk, is_adapt);
            if start >= n {
                break;
            }
            main_pp += unsafe { execute_chunk(&job, start, end, &mut main_ws) };
        }
    }

    if shared.finished_workers.0.load(Ordering::Acquire) < total_spawned {
        for _ in 0..65536 {
            if shared.finished_workers.0.load(Ordering::Acquire) == total_spawned {
                break;
            }
            std::hint::spin_loop();
        }
    }
    if shared.finished_workers.0.load(Ordering::Acquire) < total_spawned {
        shared.main_sleeping.0.store(true, Ordering::SeqCst);
        {
            let mut g = shared.state.lock().unwrap();
            while shared.finished_workers.0.load(Ordering::SeqCst) < total_spawned {
                g = shared.done_cv.wait(g).unwrap();
            }
        }
        shared.main_sleeping.0.store(false, Ordering::Release);
    }

    let total_pp = main_pp + shared.pp_fb_total.0.load(Ordering::Relaxed);
    if !pp_fb_out.is_null() {
        unsafe { *pp_fb_out = total_pp as i32 };
    }
    ABI_OK
}

#[no_mangle]
pub extern "C" fn v14r_runtime_info(
    has_avx2_out: *mut u8,
    default_threads_out: *mut i32,
    mxcsr_out: *mut u32,
) {
    #[cfg(target_arch = "x86_64")]
    unsafe {
        if !has_avx2_out.is_null() {
            *has_avx2_out = if std::is_x86_feature_detected!("avx2")
                && std::is_x86_feature_detected!("fma")
            {
                1
            } else {
                0
            };
        }
        if !mxcsr_out.is_null() {
            *mxcsr_out = get_mxcsr();
        }
    }
    if !default_threads_out.is_null() {
        unsafe {
            *default_threads_out = resolve_hybrid_threads(0) as i32;
        }
    }
}
