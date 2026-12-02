//! Step 10: Multi-Core 4-Wide AVX2 Cross-Option SIMD Leisen-Reimer Batch Pricer (Rust).
//!
//! Standalone zero-dependency `cdylib` implementation of parallel Leisen-Reimer (1996)
//! with generalized two-point Richardson extrapolation and 3-zone early-exercise boundary
//! pruning, using explicit 4-wide AVX2 + FMA (`__m256d`) cross-option vectorization.
//!
//! Architecture highlights:
//! - Stabilized 2-branch rationalized + log-space Peizer-Pratt Method 2 parameterization
//!   (exact parity with v06/v09, with Tian fallback on synthetic extremes).
//! - Explicit 4-wide cross-option AVX2 + FMA (`__m256d`): 4 adjacent options of the same
//!   type (calls or puts) advance in lockstep inside 32-byte-aligned L1-resident workspaces.
//! - Lockstep 3-zone early-exercise boundary pruning:
//!     * Zone 1 (all 4 lanes deep-ITM exercised): skipped completely with single-node
//!       lazy boundary materialization.
//!     * Zone 2 (transition band between `k_min` and `k_max`): 4-wide AVX2 FMA +
//!       `_mm256_cmp_pd(_CMP_GT_OQ)` + `_mm256_blendv_pd` + `_mm256_movemask_pd`.
//!     * Zone 3 (all 4 lanes pure continuation): 4x-unrolled register-pipelined AVX2 FMA
//!       loop cutting memory loads in half, plus Permanent Cone Exit once all 4 lanes leave
//!       the exercise region.
//! - Generalized two-point Richardson extrapolation (`N` and `N_half = ((N - 2) / 2) | 1`)
//!   computed back-to-back inside the same 4-wide pack and thread-local L1 scratchpad.
//! - Persistent `std::thread` pool with atomic work-stealing and thread-local workspaces
//!   (zero thread-spawn and zero heap-allocation overhead on repeated batches).

#![allow(clippy::too_many_arguments)]

#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::*;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Condvar, Mutex, OnceLock};
use std::thread;

const LN2: f64 = 0.693_147_180_559_945_3;
const LN4: f64 = 1.386_294_361_119_890_6;
const PARALLEL_WORK_THRESHOLD: u64 = 65_536;

// Status codes returned across the C ABI boundary.
const ABI_OK: i32 = 0;
const ABI_ERR_INVALID_CALLPUT: i32 = -1;
const ABI_ERR_INVALID_NSTEPS: i32 = -2;
const ABI_ERR_NULL_PTR: i32 = -3;

// =============================================================================
// Scalar Helpers (Exact Parity with v06 / v09)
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
                let f_star = xi * (s * (-q * t_star).exp() - k * (-r * t_star).exp());
                if f_star > best {
                    best = f_star;
                }
            }
        }
    }
    best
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
    if !(s0.is_finite()
        && k.is_finite()
        && r.is_finite()
        && q.is_finite()
        && sigma.is_finite()
        && t.is_finite())
    {
        return None;
    }
    if s0 <= 0.0 || k <= 0.0 || sigma <= 0.0 || t <= 0.0 {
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

// =============================================================================
// Prepared Contract Metadata for Fast 4-Wide Dispatch
// =============================================================================

#[derive(Clone, Copy)]
enum LaneMode {
    PrunedAmerican,
    UnprunedAmerican,
    European,
    FallbackScalar,
}

#[derive(Clone, Copy)]
struct LaneParams {
    mode: LaneMode,
    s0: f64,
    k: f64,
    d: f64,
    ratio: f64,
    log_s0: f64,
    log_d: f64,
    log_ratio: f64,
    w_u: f64,
    w_d: f64,
}

impl LaneParams {
    #[inline(always)]
    fn fallback() -> Self {
        Self {
            mode: LaneMode::FallbackScalar,
            s0: 0.0,
            k: 0.0,
            d: 1.0,
            ratio: 1.0,
            log_s0: 0.0,
            log_d: 0.0,
            log_ratio: 0.0,
            w_u: 0.0,
            w_d: 0.0,
        }
    }
}

#[inline(always)]
fn prepare_lane(
    is_call: bool,
    s0: f64,
    k: f64,
    r: f64,
    t: f64,
    sigma: f64,
    q: f64,
    nsteps: usize,
    is_american: bool,
    use_boundary: bool,
) -> LaneParams {
    if !is_valid_row(s0, k, r, t, sigma, q) || t == 0.0 || sigma == 0.0 {
        return LaneParams::fallback();
    }
    let dt = t / (nsteps as f64);
    let (u, d, p, qp) = match lr_params(s0, k, r, q, sigma, t, nsteps) {
        Some(v) => v,
        None => match tian_params(r, q, sigma, dt) {
            Some(v) => v,
            None => return LaneParams::fallback(),
        },
    };

    let disc = (-r * dt).exp();
    let w_u = disc * p;
    let w_d = disc * qp;
    if !(disc.is_finite() && w_u.is_finite() && w_d.is_finite()) {
        return LaneParams::fallback();
    }

    let log_s0 = s0.ln();
    let log_u = u.ln();
    let log_d = d.ln();
    let log_ratio = log_u - log_d;
    if !(log_s0.is_finite() && log_u.is_finite() && log_d.is_finite() && log_ratio.is_finite()) {
        return LaneParams::fallback();
    }

    let n_f = nsteps as f64;
    let mut max_log_s = log_s0 + n_f * if log_u > 0.0 { log_u } else { 0.0 };
    let cand = log_s0 + n_f * log_d;
    if cand > max_log_s {
        max_log_s = cand;
    }
    if max_log_s > 700.0 {
        return LaneParams::fallback();
    }

    let min_log_s = log_s0 + n_f * log_d;
    if n_f * log_ratio.abs() > 680.0 || min_log_s < -680.0 {
        return LaneParams::fallback();
    }

    let ratio = u / d;
    if !ratio.is_finite() {
        return LaneParams::fallback();
    }

    let eff_american = is_american && !(use_boundary && is_merton_no_exercise(is_call, r, q));
    let mode = if !eff_american {
        LaneMode::European
    } else if use_boundary && can_prune_american(is_call, r, q, dt, u, d, p, qp) {
        LaneMode::PrunedAmerican
    } else {
        LaneMode::UnprunedAmerican
    };

    LaneParams {
        mode,
        s0,
        k,
        d,
        ratio,
        log_s0,
        log_d,
        log_ratio,
        w_u,
        w_d,
    }
}

// =============================================================================
// Scalar Fallback Kernel (Exact Parity for Remainder / Extreme Rows)
// =============================================================================

struct ScalarWorkspace {
    v: Vec<f64>,
    d_pow: Vec<f64>,
    ratio_pow: Vec<f64>,
}

impl ScalarWorkspace {
    fn new() -> Self {
        Self {
            v: Vec::new(),
            d_pow: Vec::new(),
            ratio_pow: Vec::new(),
        }
    }

    #[inline(always)]
    fn ensure(&mut self, len: usize) {
        if self.v.len() < len {
            self.v.resize(len, 0.0);
            self.d_pow.resize(len, 0.0);
            self.ratio_pow.resize(len, 0.0);
        }
    }
}

fn price_log_space_scalar(
    is_call: bool,
    k_strike: f64,
    w_u: f64,
    w_d: f64,
    log_s0: f64,
    log_u: f64,
    log_d: f64,
    nsteps: usize,
    is_american: bool,
    v: &mut [f64],
) -> f64 {
    let dl = log_u - log_d;
    let l0_s = log_s0 + (nsteps as f64) * log_d;
    if is_call {
        for k in 0..=nsteps {
            v[k] = max0((l0_s + (k as f64) * dl).exp() - k_strike);
        }
    } else {
        for k in 0..=nsteps {
            v[k] = max0(k_strike - (l0_s + (k as f64) * dl).exp());
        }
    }

    if is_american {
        if is_call {
            for step in (0..nsteps).rev() {
                let l0 = log_s0 + (step as f64) * log_d;
                for k in 0..=step {
                    let cont = w_u.mul_add(v[k + 1], w_d * v[k]);
                    let intr = (l0 + (k as f64) * dl).exp() - k_strike;
                    v[k] = if cont < intr { intr } else { cont };
                }
            }
        } else {
            for step in (0..nsteps).rev() {
                let l0 = log_s0 + (step as f64) * log_d;
                for k in 0..=step {
                    let cont = w_u.mul_add(v[k + 1], w_d * v[k]);
                    let intr = k_strike - (l0 + (k as f64) * dl).exp();
                    v[k] = if cont < intr { intr } else { cont };
                }
            }
        }
    } else {
        for step in (0..nsteps).rev() {
            for k in 0..=step {
                v[k] = w_u.mul_add(v[k + 1], w_d * v[k]);
            }
        }
    }

    v[0]
}

fn price_single_scalar(
    is_call: bool,
    s0: f64,
    k_strike: f64,
    r: f64,
    t: f64,
    sigma: f64,
    q: f64,
    nsteps: usize,
    is_american: bool,
    use_boundary: bool,
    ws: &mut ScalarWorkspace,
) -> f64 {
    if !is_valid_row(s0, k_strike, r, t, sigma, q) {
        return f64::NAN;
    }
    if t == 0.0 || sigma == 0.0 {
        return price_degenerate(is_call, s0, k_strike, r, t, q, is_american);
    }

    let dt = t / (nsteps as f64);
    let (u, d, p, qp) = match lr_params(s0, k_strike, r, q, sigma, t, nsteps) {
        Some(v) => v,
        None => match tian_params(r, q, sigma, dt) {
            Some(v) => v,
            None => return f64::NAN,
        },
    };

    let disc = (-r * dt).exp();
    let w_u = disc * p;
    let w_d = disc * qp;
    if !(disc.is_finite() && w_u.is_finite() && w_d.is_finite()) {
        return f64::NAN;
    }

    let log_s0 = s0.ln();
    let log_u = u.ln();
    let log_d = d.ln();
    let log_ratio = log_u - log_d;
    if !(log_s0.is_finite() && log_u.is_finite() && log_d.is_finite() && log_ratio.is_finite()) {
        return f64::NAN;
    }

    let n_f = nsteps as f64;
    let mut max_log_s = log_s0 + n_f * if log_u > 0.0 { log_u } else { 0.0 };
    let cand = log_s0 + n_f * log_d;
    if cand > max_log_s {
        max_log_s = cand;
    }
    if max_log_s > 700.0 {
        return f64::NAN;
    }

    ws.ensure(nsteps + 1);
    let v = &mut ws.v[..=nsteps];
    let d_pow = &mut ws.d_pow[..=nsteps];
    let ratio_pow = &mut ws.ratio_pow[..=nsteps];

    let eff_american = is_american && !(use_boundary && is_merton_no_exercise(is_call, r, q));
    let min_log_s = log_s0 + n_f * log_d;
    if n_f * log_ratio.abs() > 680.0 || min_log_s < -680.0 {
        let val = price_log_space_scalar(
            is_call,
            k_strike,
            w_u,
            w_d,
            log_s0,
            log_u,
            log_d,
            nsteps,
            eff_american,
            v,
        );
        return if val.is_finite() { val } else { f64::NAN };
    }

    // Fill chunked 64-node re-anchored spot tables.
    let ratio = u / d;
    let mut cur_d = s0;
    let mut cur_r = 1.0;
    d_pow[0] = cur_d;
    ratio_pow[0] = cur_r;
    for i in 1..=nsteps {
        if (i & 63) == 0 {
            cur_d = (log_s0 + (i as f64) * log_d).exp();
            cur_r = ((i as f64) * log_ratio).exp();
        } else {
            cur_d *= d;
            cur_r *= ratio;
        }
        d_pow[i] = cur_d;
        ratio_pow[i] = cur_r;
    }

    // Terminal payoffs.
    let s_base_n = d_pow[nsteps];
    if is_call {
        for k in 0..=nsteps {
            v[k] = max0(s_base_n * ratio_pow[k] - k_strike);
        }
    } else {
        for k in 0..=nsteps {
            v[k] = max0(k_strike - s_base_n * ratio_pow[k]);
        }
    }

    if !eff_american {
        for step in (0..nsteps).rev() {
            for j in 0..=step {
                v[j] = w_u.mul_add(v[j + 1], w_d * v[j]);
            }
        }
        return if v[0].is_finite() { v[0] } else { f64::NAN };
    }

    let do_prune = use_boundary && can_prune_american(is_call, r, q, dt, u, d, p, qp);
    if !do_prune {
        if is_call {
            for step in (0..nsteps).rev() {
                let s_base = d_pow[step];
                for k in 0..=step {
                    let cont = w_u.mul_add(v[k + 1], w_d * v[k]);
                    let intr = s_base * ratio_pow[k] - k_strike;
                    v[k] = if cont < intr { intr } else { cont };
                }
            }
        } else {
            for step in (0..nsteps).rev() {
                let s_base = d_pow[step];
                for k in 0..=step {
                    let cont = w_u.mul_add(v[k + 1], w_d * v[k]);
                    let intr = k_strike - s_base * ratio_pow[k];
                    v[k] = if cont < intr { intr } else { cont };
                }
            }
        }
        return if v[0].is_finite() { v[0] } else { f64::NAN };
    }

    // Pruned 3-zone American scalar path.
    if !is_call {
        let step_init = nsteps - 1;
        let s_base = d_pow[step_init];
        let mut kstar: isize = -1;
        for k in 0..=step_init {
            let cont = w_u.mul_add(v[k + 1], w_d * v[k]);
            let intr = k_strike - s_base * ratio_pow[k];
            if intr > cont {
                v[k] = intr;
                kstar = k as isize;
            } else {
                v[k] = cont;
            }
        }

        if nsteps >= 2 {
            for step in (0..=(nsteps - 2)).rev() {
                if kstar < 0 {
                    for step2 in (0..=step).rev() {
                        for j in 0..=step2 {
                            v[j] = w_u.mul_add(v[j + 1], w_d * v[j]);
                        }
                    }
                    break;
                }
                let s_base = d_pow[step];
                let ks = kstar as usize;
                if ks >= 1 {
                    v[ks - 1] = k_strike - s_base * ratio_pow[ks - 1];
                }
                let mut new_kstar = kstar - 1;
                let mut k = ks;
                while k <= step {
                    let cont = w_u.mul_add(v[k + 1], w_d * v[k]);
                    let intr = k_strike - s_base * ratio_pow[k];
                    if intr > cont {
                        v[k] = intr;
                        new_kstar = k as isize;
                        k += 1;
                    } else {
                        v[k] = cont;
                        k += 1;
                        break;
                    }
                }
                for j in k..=step {
                    v[j] = w_u.mul_add(v[j + 1], w_d * v[j]);
                }
                kstar = new_kstar;
            }
        }
    } else {
        let step_init = nsteps - 1;
        let s_base = d_pow[step_init];
        let mut kstar: usize = nsteps;
        for k in 0..=step_init {
            let cont = w_u.mul_add(v[k + 1], w_d * v[k]);
            let intr = s_base * ratio_pow[k] - k_strike;
            if intr > cont {
                v[k] = intr;
                if kstar == nsteps {
                    kstar = k;
                }
            } else {
                v[k] = cont;
            }
        }

        if nsteps >= 2 {
            for step in (0..=(nsteps - 2)).rev() {
                if kstar > step + 1 {
                    for step2 in (0..=step).rev() {
                        for j in 0..=step2 {
                            v[j] = w_u.mul_add(v[j + 1], w_d * v[j]);
                        }
                    }
                    break;
                }
                let s_base = d_pow[step];
                let mut k: isize = if kstar <= step {
                    (kstar as isize) - 1
                } else {
                    step as isize
                };
                let mut new_kstar = if kstar <= step { kstar } else { step + 1 };

                let mut v_right = v[(k + 1) as usize];
                if kstar <= step {
                    v[kstar] = s_base * ratio_pow[kstar] - k_strike;
                }

                let mut stopped_at: isize = -1;
                let mut v_left = 0.0;
                while k >= 0 {
                    let ku = k as usize;
                    v_left = v[ku];
                    let cont = w_u.mul_add(v_right, w_d * v_left);
                    let intr = s_base * ratio_pow[ku] - k_strike;
                    if intr > cont {
                        v[ku] = intr;
                        new_kstar = ku;
                        v_right = v_left;
                        k -= 1;
                    } else {
                        v[ku] = cont;
                        stopped_at = k;
                        break;
                    }
                }

                if stopped_at >= 1 {
                    let stop_u = stopped_at as usize;
                    for j in 0..(stop_u - 1) {
                        v[j] = w_u.mul_add(v[j + 1], w_d * v[j]);
                    }
                    v[stop_u - 1] = w_u.mul_add(v_left, w_d * v[stop_u - 1]);
                }
                kstar = new_kstar;
            }
        }
    }

    if v[0].is_finite() {
        v[0]
    } else {
        f64::NAN
    }
}

#[inline(always)]
fn combine_richardson(
    is_call: bool,
    s0: f64,
    k: f64,
    v_n: f64,
    v_h: f64,
    nsteps: usize,
    n_half: usize,
    is_american: bool,
) -> f64 {
    if !(v_n.is_finite() && v_h.is_finite()) {
        return f64::NAN;
    }
    let n_d = nsteps as f64;
    let nh_d = n_half as f64;
    if is_american {
        let raw = (n_d * v_n - nh_d * v_h) / (n_d - nh_d);
        let xi = if is_call { 1.0 } else { -1.0 };
        let lb = max0(xi * (s0 - k));
        clamp_lower(raw, lb)
    } else {
        let n2 = n_d * n_d;
        let nh2 = nh_d * nh_d;
        let raw = (n2 * v_n - nh2 * v_h) / (n2 - nh2);
        max0(raw)
    }
}

fn price_single_richardson_scalar(
    is_call: bool,
    s0: f64,
    k: f64,
    r: f64,
    t: f64,
    sigma: f64,
    q: f64,
    nsteps: usize,
    n_half: usize,
    is_american: bool,
    use_boundary: bool,
    ws: &mut ScalarWorkspace,
) -> f64 {
    if !is_valid_row(s0, k, r, t, sigma, q) {
        return f64::NAN;
    }
    if t == 0.0 || sigma == 0.0 {
        return price_degenerate(is_call, s0, k, r, t, q, is_american);
    }
    let v_n = price_single_scalar(
        is_call,
        s0,
        k,
        r,
        t,
        sigma,
        q,
        nsteps,
        is_american,
        use_boundary,
        ws,
    );
    if !v_n.is_finite() {
        return f64::NAN;
    }
    let v_h = price_single_scalar(
        is_call,
        s0,
        k,
        r,
        t,
        sigma,
        q,
        n_half,
        is_american,
        use_boundary,
        ws,
    );
    combine_richardson(is_call, s0, k, v_n, v_h, nsteps, n_half, is_american)
}

// =============================================================================
// 4-Wide AVX2 + FMA Cross-Option SIMD Kernels (`__m256d`)
// =============================================================================

#[cfg(target_arch = "x86_64")]
struct SimdWorkspace {
    v: Vec<__m256d>,
    d_pow: Vec<__m256d>,
    ratio_pow: Vec<__m256d>,
    scalar: ScalarWorkspace,
}

#[cfg(target_arch = "x86_64")]
impl SimdWorkspace {
    fn new() -> Self {
        Self {
            v: Vec::new(),
            d_pow: Vec::new(),
            ratio_pow: Vec::new(),
            scalar: ScalarWorkspace::new(),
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

/// Pure 4x-unrolled register-pipelined continuation rollback on `v[start..=end]`:
/// `v[j] = w_u * v[j + 1] + w_d * v[j]` for `j = start ..= end`.
/// Loads each element of `v` only once and keeps 4 independent FMA chains in flight.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[inline]
unsafe fn rollback_pure_zone3_avx2(
    v: *mut __m256d,
    start: usize,
    end: usize,
    w_u: __m256d,
    w_d: __m256d,
) {
    if start > end {
        return;
    }
    let mut j = start;
    let mut v0 = *v.add(j);
    while j + 4 <= end {
        let v1 = *v.add(j + 1);
        let v2 = *v.add(j + 2);
        let v3 = *v.add(j + 3);
        let v4 = *v.add(j + 4);
        *v.add(j) = _mm256_fmadd_pd(w_u, v1, _mm256_mul_pd(w_d, v0));
        *v.add(j + 1) = _mm256_fmadd_pd(w_u, v2, _mm256_mul_pd(w_d, v1));
        *v.add(j + 2) = _mm256_fmadd_pd(w_u, v3, _mm256_mul_pd(w_d, v2));
        *v.add(j + 3) = _mm256_fmadd_pd(w_u, v4, _mm256_mul_pd(w_d, v3));
        v0 = v4;
        j += 4;
    }
    while j <= end {
        let v1 = *v.add(j + 1);
        *v.add(j) = _mm256_fmadd_pd(w_u, v1, _mm256_mul_pd(w_d, v0));
        v0 = v1;
        j += 1;
    }
}

/// 4-timestep-fused (with 2-step and 1-step tail) pure European / Permanent Cone Exit
/// rollback from `start_step` down to `0`.
///
/// Fuses groups of 4 timesteps `(step, step - 1, step - 2, step - 3)` into a single
/// 5-point binomial stencil:
///   `V_new[j] = c0*V[j] + c1*V[j+1] + c2*V[j+2] + c3*V[j+3] + c4*V[j+4]`
/// using a balanced pairwise FMA tree (15 ymm registers, zero spills), cutting L1/L2
/// load/store traffic by 4x relative to 1-step rollback.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[inline]
unsafe fn rollback_pure_all_steps_avx2(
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
            let mut j = 0usize;
            let mut v0 = *v.add(0);
            let mut v1 = *v.add(1);
            let mut v2 = *v.add(2);
            let mut v3 = *v.add(3);
            while j + 2 <= end {
                let v4 = *v.add(j + 4);
                let v5 = *v.add(j + 5);

                let p01_0 = _mm256_fmadd_pd(c1, v1, _mm256_mul_pd(c0, v0));
                let p23_0 = _mm256_fmadd_pd(c3, v3, _mm256_mul_pd(c2, v2));
                let p01_1 = _mm256_fmadd_pd(c1, v2, _mm256_mul_pd(c0, v1));
                let p23_1 = _mm256_fmadd_pd(c3, v4, _mm256_mul_pd(c2, v3));

                *v.add(j) = _mm256_fmadd_pd(c4, v4, _mm256_add_pd(p01_0, p23_0));
                *v.add(j + 1) = _mm256_fmadd_pd(c4, v5, _mm256_add_pd(p01_1, p23_1));

                v0 = v2;
                v1 = v3;
                v2 = v4;
                v3 = v5;
                j += 2;
            }
            while j <= end {
                let v4 = *v.add(j + 4);
                let p01 = _mm256_fmadd_pd(c1, v1, _mm256_mul_pd(c0, v0));
                let p23 = _mm256_fmadd_pd(c3, v3, _mm256_mul_pd(c2, v2));
                *v.add(j) = _mm256_fmadd_pd(c4, v4, _mm256_add_pd(p01, p23));
                v0 = v1;
                v1 = v2;
                v2 = v3;
                v3 = v4;
                j += 1;
            }
            step -= 4;
        }
    }

    if step >= 1 {
        let w_ud2 = _mm256_add_pd(w_ud, w_ud);
        while step >= 1 {
            let end = (step - 1) as usize;
            let mut j = 0usize;
            let mut v0 = *v.add(0);
            let mut v1 = *v.add(1);
            while j <= end {
                let v2 = *v.add(j + 2);
                *v.add(j) =
                    _mm256_fmadd_pd(w_u2, v2, _mm256_fmadd_pd(w_ud2, v1, _mm256_mul_pd(w_d2, v0)));
                v0 = v1;
                v1 = v2;
                j += 1;
            }
            step -= 2;
        }
    }
    if step == 0 {
        let v0 = *v.add(0);
        let v1 = *v.add(1);
        *v.add(0) = _mm256_fmadd_pd(w_u, v1, _mm256_mul_pd(w_d, v0));
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[inline]
unsafe fn fill_spot_tables_avx2(
    p: &[LaneParams; 4],
    nsteps: usize,
    d_pow: *mut __m256d,
    ratio_pow: *mut __m256d,
) {
    let d_vec = _mm256_set_pd(p[3].d, p[2].d, p[1].d, p[0].d);
    let r_vec = _mm256_set_pd(p[3].ratio, p[2].ratio, p[1].ratio, p[0].ratio);

    let mut cur_d = _mm256_set_pd(p[3].s0, p[2].s0, p[1].s0, p[0].s0);
    let mut cur_r = _mm256_set1_pd(1.0);
    *d_pow.add(0) = cur_d;
    *ratio_pow.add(0) = cur_r;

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

/// Core 4-wide AVX2 + FMA solver for 4 options sharing the same `is_call` and `mode`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn price_pack4_avx2(
    is_call: bool,
    mode: LaneMode,
    p: &[LaneParams; 4],
    nsteps: usize,
    ws: &mut SimdWorkspace,
) -> [f64; 4] {
    ws.ensure(nsteps + 1);
    let v = ws.v.as_mut_ptr();
    let d_pow = ws.d_pow.as_mut_ptr();
    let ratio_pow = ws.ratio_pow.as_mut_ptr();

    let k_vec = _mm256_set_pd(p[3].k, p[2].k, p[1].k, p[0].k);
    let w_u = _mm256_set_pd(p[3].w_u, p[2].w_u, p[1].w_u, p[0].w_u);
    let w_d = _mm256_set_pd(p[3].w_d, p[2].w_d, p[1].w_d, p[0].w_d);
    let zero = _mm256_setzero_pd();

    if matches!(mode, LaneMode::European) {
        // Pure European / Merton shortcut: avoid building d_pow/ratio_pow tables completely.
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
        if nsteps >= 1 {
            rollback_pure_all_steps_avx2(v, nsteps - 1, w_u, w_d);
        }
        let mut out = [0.0f64; 4];
        _mm256_storeu_pd(out.as_mut_ptr(), *v.add(0));
        for x in &mut out {
            if !x.is_finite() {
                *x = f64::NAN;
            }
        }
        return out;
    }

    fill_spot_tables_avx2(p, nsteps, d_pow, ratio_pow);

    // Terminal payoffs at step = nsteps (NaN-propagating max0).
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

    match mode {
        LaneMode::European => {
            if nsteps >= 1 {
                rollback_pure_all_steps_avx2(v, nsteps - 1, w_u, w_d);
            }
        }
        LaneMode::UnprunedAmerican => {
            if is_call {
                for step in (0..nsteps).rev() {
                    let s_base = *d_pow.add(step);
                    let mut v0 = *v.add(0);
                    for k in 0..=step {
                        let v1 = *v.add(k + 1);
                        let cont = _mm256_fmadd_pd(w_u, v1, _mm256_mul_pd(w_d, v0));
                        let intr = _mm256_fmsub_pd(s_base, *ratio_pow.add(k), k_vec);
                        let mask = _mm256_cmp_pd(cont, intr, _CMP_LT_OQ);
                        *v.add(k) = _mm256_blendv_pd(cont, intr, mask);
                        v0 = v1;
                    }
                }
            } else {
                for step in (0..nsteps).rev() {
                    let s_base = *d_pow.add(step);
                    let mut v0 = *v.add(0);
                    for k in 0..=step {
                        let v1 = *v.add(k + 1);
                        let cont = _mm256_fmadd_pd(w_u, v1, _mm256_mul_pd(w_d, v0));
                        let intr = _mm256_fnmadd_pd(s_base, *ratio_pow.add(k), k_vec);
                        let mask = _mm256_cmp_pd(cont, intr, _CMP_LT_OQ);
                        *v.add(k) = _mm256_blendv_pd(cont, intr, mask);
                        v0 = v1;
                    }
                }
            }
        }
        LaneMode::PrunedAmerican => {
            if !is_call {
                // =============================================================
                // 4-Wide AVX2 3-Zone Pruned American PUT
                // =============================================================
                let step_init = nsteps - 1;
                let s_base = *d_pow.add(step_init);
                let mut k_min: isize = -1;
                let mut any_exercised = false;
                let mut v0 = *v.add(0);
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

                if nsteps >= 2 {
                    for step in (0..=(nsteps - 2)).rev() {
                        if !any_exercised {
                            // Permanent Cone Exit across all 4 lanes!
                            rollback_pure_all_steps_avx2(v, step, w_u, w_d);
                            break;
                        }

                        let s_base = *d_pow.add(step);
                        let mut new_k_min: isize;
                        let mut new_any: bool;
                        let start_k: usize;

                        if k_min >= 1 {
                            let km = k_min as usize;
                            // Zone 1: skip 0..(km - 1); lazily materialize boundary (km - 1).
                            *v.add(km - 1) = _mm256_fnmadd_pd(s_base, *ratio_pow.add(km - 1), k_vec);
                            new_k_min = k_min - 1;
                            new_any = true;
                            start_k = km;
                        } else {
                            new_k_min = -1;
                            new_any = false;
                            start_k = 0;
                        }

                        // Zone 2: 4-wide transition band starting at start_k.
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

                        // Zone 3: pure branchless 4x-unrolled AVX2 continuation.
                        if k <= step {
                            rollback_pure_zone3_avx2(v, k, step, w_u, w_d);
                        }

                        k_min = new_k_min;
                        any_exercised = new_any;
                    }
                }
            } else {
                // =============================================================
                // 4-Wide AVX2 3-Zone Pruned American CALL
                // =============================================================
                let step_init = nsteps - 1;
                let s_base = *d_pow.add(step_init);
                let mut k_max: usize = nsteps;
                let mut any_exercised = false;
                let mut v0 = *v.add(0);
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

                if nsteps >= 2 {
                    for step in (0..=(nsteps - 2)).rev() {
                        if !any_exercised {
                            // Permanent Cone Exit across all 4 lanes!
                            rollback_pure_all_steps_avx2(v, step, w_u, w_d);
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

                        // Save right child BEFORE lazily materializing V[k_max].
                        let mut v_right = *v.add((k + 1) as usize);
                        if k_max <= step {
                            *v.add(k_max) = _mm256_fmsub_pd(s_base, *ratio_pow.add(k_max), k_vec);
                        }

                        // Zone 2: scan downward from k to 0 until bits == 0.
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

                        // Zone 3: pure branchless 4x-unrolled AVX2 continuation on 0..stopped_at.
                        if stopped_at >= 1 {
                            let stop_u = stopped_at as usize;
                            if stop_u >= 2 {
                                rollback_pure_zone3_avx2(v, 0, stop_u - 2, w_u, w_d);
                            }
                            let last = stop_u - 1;
                            *v.add(last) = _mm256_fmadd_pd(w_u, v_left, _mm256_mul_pd(w_d, *v.add(last)));
                        }

                        k_max = new_k_max;
                        any_exercised = new_any;
                    }
                }
            }
        }
        LaneMode::FallbackScalar => unreachable!(),
    }

    let mut out = [0.0f64; 4];
    _mm256_storeu_pd(out.as_mut_ptr(), *v.add(0));
    for x in &mut out {
        if !x.is_finite() {
            *x = f64::NAN;
        }
    }
    out
}

#[cfg(target_arch = "x86_64")]
#[inline(always)]
fn modes_match(p: &[LaneParams; 4]) -> Option<LaneMode> {
    match (p[0].mode, p[1].mode, p[2].mode, p[3].mode) {
        (
            LaneMode::PrunedAmerican,
            LaneMode::PrunedAmerican,
            LaneMode::PrunedAmerican,
            LaneMode::PrunedAmerican,
        ) => Some(LaneMode::PrunedAmerican),
        (
            LaneMode::European,
            LaneMode::European,
            LaneMode::European,
            LaneMode::European,
        ) => Some(LaneMode::European),
        (
            LaneMode::UnprunedAmerican,
            LaneMode::UnprunedAmerican,
            LaneMode::UnprunedAmerican,
            LaneMode::UnprunedAmerican,
        ) => Some(LaneMode::UnprunedAmerican),
        _ => None,
    }
}

// =============================================================================
// Job Execution Engine (Packs of 4 Same-Type Options)
// =============================================================================

#[derive(Clone, Copy)]
struct BatchInputs {
    s: *const f64,
    k: *const f64,
    r: *const f64,
    t: *const f64,
    sigma: *const f64,
    q: *const f64,
    out: *mut f64,
    indices: *const u32,
    n_calls: usize,
    n_total: usize,
    nsteps: usize,
    n_half: usize,
    is_american: bool,
    use_boundary: bool,
    use_richardson: bool,
    use_avx2: bool,
}

unsafe impl Send for BatchInputs {}
unsafe impl Sync for BatchInputs {}

#[derive(Clone, Copy)]
struct PackDesc {
    offset: usize,
    len: u8,
    is_call: bool,
}

#[inline(always)]
unsafe fn process_pack(
    job: &BatchInputs,
    pack: PackDesc,
    #[cfg(target_arch = "x86_64")] ws: &mut SimdWorkspace,
    #[cfg(not(target_arch = "x86_64"))] ws: &mut ScalarWorkspace,
) {
    let idx_ptr = job.indices.add(pack.offset);
    let len = pack.len as usize;

    #[cfg(target_arch = "x86_64")]
    if len == 4 && job.use_avx2 {
        let i0 = *idx_ptr.add(0) as usize;
        let i1 = *idx_ptr.add(1) as usize;
        let i2 = *idx_ptr.add(2) as usize;
        let i3 = *idx_ptr.add(3) as usize;
        let idxs = [i0, i1, i2, i3];

        let p_n = [
            prepare_lane(
                pack.is_call,
                *job.s.add(i0),
                *job.k.add(i0),
                *job.r.add(i0),
                *job.t.add(i0),
                *job.sigma.add(i0),
                *job.q.add(i0),
                job.nsteps,
                job.is_american,
                job.use_boundary,
            ),
            prepare_lane(
                pack.is_call,
                *job.s.add(i1),
                *job.k.add(i1),
                *job.r.add(i1),
                *job.t.add(i1),
                *job.sigma.add(i1),
                *job.q.add(i1),
                job.nsteps,
                job.is_american,
                job.use_boundary,
            ),
            prepare_lane(
                pack.is_call,
                *job.s.add(i2),
                *job.k.add(i2),
                *job.r.add(i2),
                *job.t.add(i2),
                *job.sigma.add(i2),
                *job.q.add(i2),
                job.nsteps,
                job.is_american,
                job.use_boundary,
            ),
            prepare_lane(
                pack.is_call,
                *job.s.add(i3),
                *job.k.add(i3),
                *job.r.add(i3),
                *job.t.add(i3),
                *job.sigma.add(i3),
                *job.q.add(i3),
                job.nsteps,
                job.is_american,
                job.use_boundary,
            ),
        ];

        if !job.use_richardson {
            if let Some(mode_n) = modes_match(&p_n) {
                let res = price_pack4_avx2(pack.is_call, mode_n, &p_n, job.nsteps, ws);
                *job.out.add(i0) = res[0];
                *job.out.add(i1) = res[1];
                *job.out.add(i2) = res[2];
                *job.out.add(i3) = res[3];
                return;
            }
        } else {
            let p_h = [
                prepare_lane(
                    pack.is_call,
                    *job.s.add(i0),
                    *job.k.add(i0),
                    *job.r.add(i0),
                    *job.t.add(i0),
                    *job.sigma.add(i0),
                    *job.q.add(i0),
                    job.n_half,
                    job.is_american,
                    job.use_boundary,
                ),
                prepare_lane(
                    pack.is_call,
                    *job.s.add(i1),
                    *job.k.add(i1),
                    *job.r.add(i1),
                    *job.t.add(i1),
                    *job.sigma.add(i1),
                    *job.q.add(i1),
                    job.n_half,
                    job.is_american,
                    job.use_boundary,
                ),
                prepare_lane(
                    pack.is_call,
                    *job.s.add(i2),
                    *job.k.add(i2),
                    *job.r.add(i2),
                    *job.t.add(i2),
                    *job.sigma.add(i2),
                    *job.q.add(i2),
                    job.n_half,
                    job.is_american,
                    job.use_boundary,
                ),
                prepare_lane(
                    pack.is_call,
                    *job.s.add(i3),
                    *job.k.add(i3),
                    *job.r.add(i3),
                    *job.t.add(i3),
                    *job.sigma.add(i3),
                    *job.q.add(i3),
                    job.n_half,
                    job.is_american,
                    job.use_boundary,
                ),
            ];
            if let (Some(mode_n), Some(mode_h)) = (modes_match(&p_n), modes_match(&p_h)) {
                let v_n = price_pack4_avx2(pack.is_call, mode_n, &p_n, job.nsteps, ws);
                let v_h = price_pack4_avx2(pack.is_call, mode_h, &p_h, job.n_half, ws);
                for lane in 0..4 {
                    let idx = idxs[lane];
                    *job.out.add(idx) = combine_richardson(
                        pack.is_call,
                        p_n[lane].s0,
                        p_n[lane].k,
                        v_n[lane],
                        v_h[lane],
                        job.nsteps,
                        job.n_half,
                        job.is_american,
                    );
                }
                return;
            }
        }
    }

    // Scalar fallback for remainder (< 4) or heterogeneous/degenerate/overflow packs.
    #[cfg(target_arch = "x86_64")]
    let sws = &mut ws.scalar;
    #[cfg(not(target_arch = "x86_64"))]
    let sws = ws;

    for m in 0..len {
        let idx = *idx_ptr.add(m) as usize;
        let price = if job.use_richardson {
            price_single_richardson_scalar(
                pack.is_call,
                *job.s.add(idx),
                *job.k.add(idx),
                *job.r.add(idx),
                *job.t.add(idx),
                *job.sigma.add(idx),
                *job.q.add(idx),
                job.nsteps,
                job.n_half,
                job.is_american,
                job.use_boundary,
                sws,
            )
        } else {
            price_single_scalar(
                pack.is_call,
                *job.s.add(idx),
                *job.k.add(idx),
                *job.r.add(idx),
                *job.t.add(idx),
                *job.sigma.add(idx),
                *job.q.add(idx),
                job.nsteps,
                job.is_american,
                job.use_boundary,
                sws,
            )
        };
        *job.out.add(idx) = price;
    }
}

#[inline(always)]
fn pack_at(pack_id: usize, n_call_packs: usize, n_calls: usize, n_total: usize) -> PackDesc {
    if pack_id < n_call_packs {
        let offset = pack_id * 4;
        let rem = n_calls - offset;
        PackDesc {
            offset,
            len: if rem >= 4 { 4 } else { rem as u8 },
            is_call: true,
        }
    } else {
        let put_pack = pack_id - n_call_packs;
        let offset = n_calls + put_pack * 4;
        let rem = n_total - offset;
        PackDesc {
            offset,
            len: if rem >= 4 { 4 } else { rem as u8 },
            is_call: false,
        }
    }
}

// =============================================================================
// Persistent Zero-Spawn Thread Pool with Atomic Work-Stealing
// =============================================================================

struct ActiveJob {
    inputs: BatchInputs,
    n_call_packs: usize,
    n_packs: usize,
    chunk_size: usize,
    active_workers: usize,
}

struct PoolShared {
    next_pack: AtomicUsize,
    finished_workers: AtomicUsize,
    state: Mutex<PoolState>,
    worker_cv: Condvar,
    done_cv: Condvar,
}

struct PoolState {
    generation: u64,
    job: Option<ActiveJob>,
}

struct ThreadPool {
    shared: &'static PoolShared,
    num_workers: Mutex<usize>,
    // Main-thread reusable scratch buffers (zero malloc across calls!).
    main_indices: Mutex<Vec<u32>>,
    #[cfg(target_arch = "x86_64")]
    main_ws: Mutex<SimdWorkspace>,
    #[cfg(not(target_arch = "x86_64"))]
    main_ws: Mutex<ScalarWorkspace>,
}

static GLOBAL_POOL: OnceLock<ThreadPool> = OnceLock::new();

fn get_pool() -> &'static ThreadPool {
    GLOBAL_POOL.get_or_init(|| {
        let shared: &'static PoolShared = Box::leak(Box::new(PoolShared {
            next_pack: AtomicUsize::new(0),
            finished_workers: AtomicUsize::new(0),
            state: Mutex::new(PoolState {
                generation: 0,
                job: None,
            }),
            worker_cv: Condvar::new(),
            done_cv: Condvar::new(),
        }));
        ThreadPool {
            shared,
            num_workers: Mutex::new(0),
            main_indices: Mutex::new(Vec::new()),
            #[cfg(target_arch = "x86_64")]
            main_ws: Mutex::new(SimdWorkspace::new()),
            #[cfg(not(target_arch = "x86_64"))]
            main_ws: Mutex::new(ScalarWorkspace::new()),
        }
    })
}

fn worker_loop(worker_id: usize, shared: &'static PoolShared) {
    #[cfg(target_arch = "x86_64")]
    let mut ws = SimdWorkspace::new();
    #[cfg(not(target_arch = "x86_64"))]
    let mut ws = ScalarWorkspace::new();

    let mut seen_gen: u64 = 0;

    loop {
        let job_opt = {
            let mut st = shared.state.lock().unwrap();
            while st.generation == seen_gen {
                st = shared.worker_cv.wait(st).unwrap();
            }
            seen_gen = st.generation;
            match &st.job {
                Some(j) if worker_id < j.active_workers => Some((
                    j.inputs,
                    j.n_call_packs,
                    j.n_packs,
                    j.chunk_size,
                    j.active_workers,
                )),
                _ => None,
            }
        };

        if let Some((inputs, n_call_packs, n_packs, chunk_size, active_workers)) = job_opt {
            loop {
                let start = shared.next_pack.fetch_add(chunk_size, Ordering::Relaxed);
                if start >= n_packs {
                    break;
                }
                let end = (start + chunk_size).min(n_packs);
                for pid in start..end {
                    let pack = pack_at(pid, n_call_packs, inputs.n_calls, inputs.n_total);
                    unsafe {
                        process_pack(&inputs, pack, &mut ws);
                    }
                }
            }

            let done = shared.finished_workers.fetch_add(1, Ordering::AcqRel) + 1;
            if done == active_workers {
                let _g = shared.state.lock().unwrap();
                shared.done_cv.notify_one();
            }
        }
    }
}

fn ensure_workers(pool: &'static ThreadPool, needed_workers: usize) {
    let mut cur = pool.num_workers.lock().unwrap();
    while *cur < needed_workers {
        let wid = *cur;
        let shared = pool.shared;
        thread::Builder::new()
            .name(format!("v10-simd-{}", wid))
            .spawn(move || worker_loop(wid, shared))
            .expect("failed to spawn v10 worker thread");
        *cur += 1;
    }
}

fn run_batch(
    cp: *const i8,
    s: *const f64,
    k: *const f64,
    r: *const f64,
    t: *const f64,
    sigma: *const f64,
    q: *const f64,
    out: *mut f64,
    n: usize,
    nsteps: usize,
    is_american: bool,
    use_boundary: bool,
    use_richardson: bool,
    parallel: bool,
    num_threads: i32,
) -> i32 {
    if n == 0 {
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
    if use_richardson {
        if nsteps < 3 || (nsteps & 1) == 0 {
            return ABI_ERR_INVALID_NSTEPS;
        }
    } else if nsteps < 1 || (nsteps & 1) == 0 {
        return ABI_ERR_INVALID_NSTEPS;
    }

    let pool = get_pool();
    let mut indices_guard = pool.main_indices.lock().unwrap();
    indices_guard.clear();
    indices_guard.resize(n, 0);

    // Single-pass partition into [calls..., puts...] preserving relative strike order,
    // while strictly validating callput in {-1, +1}.
    let cp_slice = unsafe { std::slice::from_raw_parts(cp, n) };
    let mut n_calls: usize = 0;
    for &c in cp_slice {
        if c == 1 {
            n_calls += 1;
        } else if c != -1 {
            return ABI_ERR_INVALID_CALLPUT;
        }
    }
    let mut call_pos: usize = 0;
    let mut put_pos: usize = n_calls;
    for (i, &c) in cp_slice.iter().enumerate() {
        if c == 1 {
            indices_guard[call_pos] = i as u32;
            call_pos += 1;
        } else {
            indices_guard[put_pos] = i as u32;
            put_pos += 1;
        }
    }

    let n_puts = n - n_calls;
    let n_call_packs = (n_calls + 3) / 4;
    let n_put_packs = (n_puts + 3) / 4;
    let n_packs = n_call_packs + n_put_packs;
    let n_half = if use_richardson {
        ((nsteps - 2) / 2) | 1
    } else {
        0
    };

    #[cfg(target_arch = "x86_64")]
    let use_avx2 = std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma");
    #[cfg(not(target_arch = "x86_64"))]
    let use_avx2 = false;

    let n_slots: usize = if !parallel {
        1
    } else if num_threads > 0 {
        num_threads as usize
    } else {
        thread::available_parallelism()
            .map(|p| p.get())
            .unwrap_or(1)
    };

    let work_per_opt = (nsteps as u64) * (nsteps as u64)
        + if use_richardson {
            (n_half as u64) * (n_half as u64)
        } else {
            0
        };
    let total_work = (n as u64).saturating_mul(work_per_opt);
    let use_threads = parallel && n_slots > 1 && n_packs >= 2 && total_work >= PARALLEL_WORK_THRESHOLD;

    let inputs = BatchInputs {
        s,
        k,
        r,
        t,
        sigma,
        q,
        out,
        indices: indices_guard.as_ptr(),
        n_calls,
        n_total: n,
        nsteps,
        n_half,
        is_american,
        use_boundary,
        use_richardson,
        use_avx2,
    };

    let mut main_ws = pool.main_ws.lock().unwrap();

    if !use_threads {
        for pid in 0..n_packs {
            let pack = pack_at(pid, n_call_packs, n_calls, n);
            unsafe {
                process_pack(&inputs, pack, &mut main_ws);
            }
        }
        return ABI_OK;
    }

    let eff_threads = n_slots.min(n_packs);
    let active_workers = eff_threads - 1;
    ensure_workers(pool, active_workers);

    // Choose work-stealing chunk size: fine enough to balance Calls vs Puts, coarse enough
    // to eliminate atomic contention.
    let target_chunks = eff_threads * 16;
    let chunk_size = (n_packs / target_chunks).clamp(1, 16);

    let shared = pool.shared;
    shared.next_pack.store(0, Ordering::Relaxed);
    shared.finished_workers.store(0, Ordering::Relaxed);

    {
        let mut st = shared.state.lock().unwrap();
        st.job = Some(ActiveJob {
            inputs,
            n_call_packs,
            n_packs,
            chunk_size,
            active_workers,
        });
        st.generation = st.generation.wrapping_add(1);
        shared.worker_cv.notify_all();
    }

    // Main thread participates as worker #0.
    loop {
        let start = shared.next_pack.fetch_add(chunk_size, Ordering::Relaxed);
        if start >= n_packs {
            break;
        }
        let end = (start + chunk_size).min(n_packs);
        for pid in start..end {
            let pack = pack_at(pid, n_call_packs, n_calls, n);
            unsafe {
                process_pack(&inputs, pack, &mut main_ws);
            }
        }
    }

    // Brief spin before condvar wait to minimize sub-millisecond join latency.
    for _ in 0..512 {
        if shared.finished_workers.load(Ordering::Acquire) == active_workers {
            break;
        }
        std::hint::spin_loop();
    }
    if shared.finished_workers.load(Ordering::Acquire) < active_workers {
        let mut st = shared.state.lock().unwrap();
        while shared.finished_workers.load(Ordering::Acquire) < active_workers {
            st = shared.done_cv.wait(st).unwrap();
        }
    }

    // Clear raw pointers before releasing indices_guard.
    {
        let mut st = shared.state.lock().unwrap();
        st.job = None;
    }

    ABI_OK
}

// =============================================================================
// C ABI Exports
// =============================================================================

#[no_mangle]
pub extern "C" fn v10_price_batch_lr(
    cp: *const i8,
    s: *const f64,
    k: *const f64,
    r: *const f64,
    t: *const f64,
    sigma: *const f64,
    q: *const f64,
    out: *mut f64,
    n: usize,
    nsteps: usize,
    is_american: u8,
    use_boundary: u8,
    parallel: u8,
    num_threads: i32,
) -> i32 {
    run_batch(
        cp,
        s,
        k,
        r,
        t,
        sigma,
        q,
        out,
        n,
        nsteps,
        is_american != 0,
        use_boundary != 0,
        false,
        parallel != 0,
        num_threads,
    )
}

#[no_mangle]
pub extern "C" fn v10_price_batch_lr_richardson(
    cp: *const i8,
    s: *const f64,
    k: *const f64,
    r: *const f64,
    t: *const f64,
    sigma: *const f64,
    q: *const f64,
    out: *mut f64,
    n: usize,
    nsteps: usize,
    is_american: u8,
    use_boundary: u8,
    parallel: u8,
    num_threads: i32,
) -> i32 {
    run_batch(
        cp,
        s,
        k,
        r,
        t,
        sigma,
        q,
        out,
        n,
        nsteps,
        is_american != 0,
        use_boundary != 0,
        true,
        parallel != 0,
        num_threads,
    )
}

#[no_mangle]
pub extern "C" fn v10_has_avx2_fma() -> u8 {
    #[cfg(target_arch = "x86_64")]
    {
        if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma") {
            1
        } else {
            0
        }
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        0
    }
}
