"""Standard CRR binomial tree compiled in Python via Numba @njit (no Cython).

Implements the exact same naive 1D CRR backward induction as v01_crr_pure_python.py
and v03_crr_compiled.pyx, compiled to native machine code using Numba LLVM JIT:
  - crr_numba: single-option scalar entry point
  - price_batch_numba: single-core @njit batch pricer (apples-to-apples vs. v03)
  - price_batch_numba_parallel: multi-core @njit(parallel=True) + prange batch pricer
"""

import math
from numba import njit, prange
import numpy as np


@njit(cache=True)
def _crr_single_numba(
    callput: int,
    S0: float,
    K: float,
    r: float,
    time: float,
    vola: float,
    q: float,
    nsteps: int,
    is_american: bool,
    V: np.ndarray,
    S_even: np.ndarray,
    S_odd: np.ndarray,
) -> float:
    if time == 0.0:
        intr = (S0 - K) if callput >= 0 else (K - S0)
        return intr if intr > 0.0 else 0.0

    dt = time / nsteps
    u = math.exp(vola * math.sqrt(dt))
    d = 1.0 / u
    p = (math.exp((r - q) * dt) - d) / (u - d)
    disc = math.exp(-r * dt)
    p_u = disc * p
    p_d = disc * (1.0 - p)
    is_call = callput >= 0

    # Outward multiplicative fill of parity-split underlying lattice (unit-stride)
    if (nsteps & 1) == 0:
        S_even[nsteps >> 1] = S0
    else:
        S_odd[nsteps >> 1] = S0

    cur_up = S0
    cur_dn = S0
    for m in range(1, nsteps + 1):
        cur_up *= u
        cur_dn *= d
        idx_up = nsteps + m
        idx_dn = nsteps - m
        if (idx_up & 1) == 0:
            S_even[idx_up >> 1] = cur_up
            S_even[idx_dn >> 1] = cur_dn
        else:
            S_odd[idx_up >> 1] = cur_up
            S_odd[idx_dn >> 1] = cur_dn

    # Terminal payoffs at step N (even parity -> S_even[0..nsteps])
    if is_call:
        for k in range(nsteps + 1):
            intr = S_even[k] - K
            V[k] = intr if intr > 0.0 else 0.0
    else:
        for k in range(nsteps + 1):
            intr = K - S_even[k]
            V[k] = intr if intr > 0.0 else 0.0

    # In-place 1D backward induction from N-1 down to 0
    if not is_american:
        for step in range(nsteps - 1, -1, -1):
            for k in range(step + 1):
                V[k] = p_u * V[k + 1] + p_d * V[k]
    elif is_call:
        for step in range(nsteps - 1, -1, -1):
            offset = nsteps - step
            base = offset >> 1
            if (offset & 1) == 0:
                for k in range(step + 1):
                    cont = p_u * V[k + 1] + p_d * V[k]
                    intr = S_even[base + k] - K
                    V[k] = intr if intr > cont else cont
            else:
                for k in range(step + 1):
                    cont = p_u * V[k + 1] + p_d * V[k]
                    intr = S_odd[base + k] - K
                    V[k] = intr if intr > cont else cont
    else:
        for step in range(nsteps - 1, -1, -1):
            offset = nsteps - step
            base = offset >> 1
            if (offset & 1) == 0:
                for k in range(step + 1):
                    cont = p_u * V[k + 1] + p_d * V[k]
                    intr = K - S_even[base + k]
                    V[k] = intr if intr > cont else cont
            else:
                for k in range(step + 1):
                    cont = p_u * V[k + 1] + p_d * V[k]
                    intr = K - S_odd[base + k]
                    V[k] = intr if intr > cont else cont

    return V[0]


@njit(cache=True)
def _batch_kernel_serial(
    callput: np.ndarray,
    S: np.ndarray,
    K: np.ndarray,
    r: np.ndarray,
    T: np.ndarray,
    sigma: np.ndarray,
    q: np.ndarray,
    nsteps: int,
    is_american: bool,
) -> np.ndarray:
    n = S.shape[0]
    out = np.empty(n, dtype=np.float64)
    V = np.empty(nsteps + 1, dtype=np.float64)
    S_even = np.empty(nsteps + 1, dtype=np.float64)
    S_odd = np.empty(nsteps, dtype=np.float64)
    for i in range(n):
        out[i] = _crr_single_numba(
            int(callput[i]),
            S[i],
            K[i],
            r[i],
            T[i],
            sigma[i],
            q[i],
            nsteps,
            is_american,
            V,
            S_even,
            S_odd,
        )
    return out


@njit(parallel=True, cache=True)
def _batch_kernel_parallel(
    callput: np.ndarray,
    S: np.ndarray,
    K: np.ndarray,
    r: np.ndarray,
    T: np.ndarray,
    sigma: np.ndarray,
    q: np.ndarray,
    nsteps: int,
    is_american: bool,
) -> np.ndarray:
    n = S.shape[0]
    out = np.empty(n, dtype=np.float64)
    for i in prange(n):
        V = np.empty(nsteps + 1, dtype=np.float64)
        S_even = np.empty(nsteps + 1, dtype=np.float64)
        S_odd = np.empty(nsteps, dtype=np.float64)
        out[i] = _crr_single_numba(
            int(callput[i]),
            S[i],
            K[i],
            r[i],
            T[i],
            sigma[i],
            q[i],
            nsteps,
            is_american,
            V,
            S_even,
            S_odd,
        )
    return out


def _validate_exercise(exercise: str) -> bool:
    if exercise == "american":
        return True
    if exercise == "european":
        return False
    raise ValueError(f"exercise must be 'american' or 'european', got {exercise!r}")


def crr_numba(
    callput: int,
    S0: float,
    K: float,
    r: float,
    time: float,
    vola: float,
    divrate: float = 0.0,
    borrow_cost: float = 0.0,
    nsteps: int = 100,
    exercise: str = "american",
) -> float:
    """Price a single European or American option with Numba-compiled CRR."""
    if nsteps < 1:
        raise ValueError(f"nsteps must be >= 1, got {nsteps}")
    is_american = _validate_exercise(exercise)
    V = np.empty(nsteps + 1, dtype=np.float64)
    S_even = np.empty(nsteps + 1, dtype=np.float64)
    S_odd = np.empty(nsteps, dtype=np.float64)
    return float(
        _crr_single_numba(
            int(callput),
            float(S0),
            float(K),
            float(r),
            float(time),
            float(vola),
            float(divrate + borrow_cost),
            int(nsteps),
            is_american,
            V,
            S_even,
            S_odd,
        )
    )


def price_batch_numba(
    callput,
    S,
    K,
    r,
    T,
    sigma,
    q,
    nsteps: int = 100,
    exercise: str = "american",
) -> np.ndarray:
    """Single-core Numba @njit CRR batch pricer (pure Python syntax, no Cython)."""
    if nsteps < 1:
        raise ValueError(f"nsteps must be >= 1, got {nsteps}")
    is_american = _validate_exercise(exercise)
    cp_arr = np.ascontiguousarray(callput, dtype=np.int64)
    S_arr = np.ascontiguousarray(S, dtype=np.float64)
    K_arr = np.ascontiguousarray(K, dtype=np.float64)
    r_arr = np.ascontiguousarray(r, dtype=np.float64)
    T_arr = np.ascontiguousarray(T, dtype=np.float64)
    sig_arr = np.ascontiguousarray(sigma, dtype=np.float64)
    q_arr = np.ascontiguousarray(q, dtype=np.float64)
    return _batch_kernel_serial(
        cp_arr, S_arr, K_arr, r_arr, T_arr, sig_arr, q_arr, int(nsteps), is_american
    )


def price_batch_numba_parallel(
    callput,
    S,
    K,
    r,
    T,
    sigma,
    q,
    nsteps: int = 100,
    exercise: str = "american",
) -> np.ndarray:
    """Multi-core Numba @njit(parallel=True) + prange CRR batch pricer."""
    if nsteps < 1:
        raise ValueError(f"nsteps must be >= 1, got {nsteps}")
    is_american = _validate_exercise(exercise)
    cp_arr = np.ascontiguousarray(callput, dtype=np.int64)
    S_arr = np.ascontiguousarray(S, dtype=np.float64)
    K_arr = np.ascontiguousarray(K, dtype=np.float64)
    r_arr = np.ascontiguousarray(r, dtype=np.float64)
    T_arr = np.ascontiguousarray(T, dtype=np.float64)
    sig_arr = np.ascontiguousarray(sigma, dtype=np.float64)
    q_arr = np.ascontiguousarray(q, dtype=np.float64)
    return _batch_kernel_parallel(
        cp_arr, S_arr, K_arr, r_arr, T_arr, sig_arr, q_arr, int(nsteps), is_american
    )
