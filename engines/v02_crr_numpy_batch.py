"""Step 3: Vectorized 2D batch NumPy CRR binomial tree pricer.

Implements:
- crr_numpy_single: zero-allocation 1D per-layer NumPy CRR using precomputed
  contiguous signed intrinsic sub-lattices (I_even, I_odd).
- price_batch_numpy_1d: sequential batch wrapper over crr_numpy_single.
- price_batch_numpy: 2D batch-vectorized NumPy CRR with node-major (N + 1, B)
  C-contiguous layout, preallocated flat backing buffers reused across chunks,
  and L2-cache-calibrated memory-bounded chunking (default 2.0 MiB).
"""

from __future__ import annotations

import math
from typing import Sequence

import numpy as np


_OVERFLOW_EXP_LIMIT = 700.0
_SMALL_LOG_U_THRESHOLD = 1e-6


def _validate_nsteps(nsteps: object) -> int:
    """Validate binomial step count N >= 1, rejecting booleans and non-integers."""
    if isinstance(nsteps, (bool, np.bool_)) or not isinstance(
        nsteps, (int, np.integer)
    ):
        raise ValueError(f"nsteps must be an integer >= 1, got {nsteps!r}")
    n_val = int(nsteps)
    if n_val < 1:
        raise ValueError(f"nsteps must be >= 1, got {n_val}")
    return n_val


def _validate_exercise(exercise: object) -> str:
    """Validate exercise style is 'american' or 'european'."""
    if not isinstance(exercise, str) or exercise not in ("american", "european"):
        raise ValueError(
            f"exercise must be 'american' or 'european', got {exercise!r}"
        )
    return exercise


def _validate_chunk_size(chunk_size: object) -> int | None:
    """Validate optional explicit chunk_size >= 1, rejecting booleans."""
    if chunk_size is None:
        return None
    if isinstance(chunk_size, (bool, np.bool_)) or not isinstance(
        chunk_size, (int, np.integer)
    ):
        raise ValueError(
            f"chunk_size must be a positive integer or None, got {chunk_size!r}"
        )
    c_val = int(chunk_size)
    if c_val < 1:
        raise ValueError(f"chunk_size must be >= 1, got {c_val}")
    return c_val


def _validate_max_memory_mb(max_memory_mb: object) -> float:
    """Validate memory budget in binary MiB: finite, positive, numeric, non-bool."""
    if isinstance(max_memory_mb, (bool, np.bool_)) or not isinstance(
        max_memory_mb, (int, float, np.integer, np.floating)
    ):
        raise ValueError(
            f"max_memory_mb must be a finite positive number, got {max_memory_mb!r}"
        )
    mem_val = float(max_memory_mb)
    if not math.isfinite(mem_val) or mem_val <= 0.0:
        raise ValueError(
            f"max_memory_mb must be finite and > 0, got {max_memory_mb!r}"
        )
    return mem_val


def _validate_scalar_float(
    value: object, name: str, *, positive: bool = False
) -> float:
    """Coerce a scalar parameter to finite float, rejecting booleans and non-numeric values."""
    if isinstance(value, (bool, np.bool_)):
        raise ValueError(f"{name} must be a finite numeric value, not bool")
    try:
        fval = float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a finite numeric value") from exc
    if not math.isfinite(fval):
        raise ValueError(f"{name} must be finite, got {fval}")
    if positive and fval <= 0.0:
        raise ValueError(f"{name} must be positive, got {fval}")
    return fval


def _coerce_1d_float_array(
    raw: object, name: str, *, positive: bool = False
) -> np.ndarray:
    """Strictly coerce a 1D batch input into a contiguous float64 array."""
    try:
        raw_arr = np.asarray(raw)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must contain finite numeric values") from exc

    if raw_arr.dtype == np.bool_ or raw_arr.dtype.kind in (
        "b",
        "U",
        "S",
        "c",
        "m",
        "M",
        "V",
    ):
        raise ValueError(f"{name} must contain finite numeric values")

    if raw_arr.ndim != 1:
        raise ValueError(f"{name} must be a 1D array, got {raw_arr.ndim}D")

    if raw_arr.dtype == object:
        for idx, item in enumerate(raw_arr):
            if item is None or isinstance(item, (bool, np.bool_, str, bytes)):
                raise ValueError(
                    f"{name} must contain finite numeric values "
                    f"(invalid value at contract index {idx})"
                )

    try:
        arr = np.ascontiguousarray(raw_arr, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must contain finite numeric values") from exc

    if arr.size > 0:
        non_finite = ~np.isfinite(arr)
        if np.any(non_finite):
            idx = int(np.flatnonzero(non_finite)[0])
            raise ValueError(
                f"{name} contains non-finite value {arr[idx]} at contract index {idx}"
            )
        if positive:
            non_pos = arr <= 0.0
            if np.any(non_pos):
                idx = int(np.flatnonzero(non_pos)[0])
                raise ValueError(
                    f"{name} must be positive, got {arr[idx]} at contract index {idx}"
                )

    return arr


def _validate_batch_inputs(
    callput: Sequence[int] | np.ndarray,
    S: Sequence[float] | np.ndarray,
    K: Sequence[float] | np.ndarray,
    r: Sequence[float] | np.ndarray,
    T: Sequence[float] | np.ndarray,
    sigma: Sequence[float] | np.ndarray,
    q: Sequence[float] | np.ndarray,
) -> tuple[
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
]:
    """Validate and coerce all 7 batch input arrays to equal-length contiguous float64."""
    cp_arr = _coerce_1d_float_array(callput, "callput", positive=False)
    S_arr = _coerce_1d_float_array(S, "S", positive=True)
    K_arr = _coerce_1d_float_array(K, "K", positive=True)
    r_arr = _coerce_1d_float_array(r, "r", positive=False)
    T_arr = _coerce_1d_float_array(T, "T", positive=True)
    sigma_arr = _coerce_1d_float_array(sigma, "sigma", positive=True)
    q_arr = _coerce_1d_float_array(q, "q", positive=False)

    n_opts = S_arr.shape[0]
    for name, arr in (
        ("callput", cp_arr),
        ("K", K_arr),
        ("r", r_arr),
        ("T", T_arr),
        ("sigma", sigma_arr),
        ("q", q_arr),
    ):
        if arr.shape[0] != n_opts:
            raise ValueError(
                f"array length mismatch: {name} has length {arr.shape[0]}, "
                f"expected {n_opts}"
            )

    return cp_arr, S_arr, K_arr, r_arr, T_arr, sigma_arr, q_arr


def _format_bad_p_message(
    p_val: float,
    T_val: float,
    r_val: float,
    q_val: float,
    sigma_val: float,
    idx: int | None = None,
) -> str:
    """Format an informative ValueError message when p is outside (0, 1)."""
    loc = f" at contract index {idx}" if idx is not None else ""
    try:
        ratio = (r_val - q_val) / sigma_val
        crit = T_val * (ratio * ratio)
        if math.isfinite(crit):
            min_n = int(math.floor(crit)) + 1
            return (
                f"risk-neutral probability p={p_val} outside (0, 1){loc}; "
                f"increase nsteps to at least {min_n}"
            )
    except (OverflowError, ZeroDivisionError):
        pass
    return f"risk-neutral probability p={p_val} outside (0, 1){loc}; increase nsteps"


def _compute_chunk_size(
    n_opts: int,
    nsteps: int,
    exercise: str,
    max_memory_mb: float = 2.0,
) -> int:
    """Compute exact MiB-bounded chunk size B using 8*(4N+3) (American) or 16*(N+1) (European)."""
    n_opts_i = int(n_opts)
    nsteps_i = _validate_nsteps(nsteps)
    exercise_s = _validate_exercise(exercise)
    mem_mb = _validate_max_memory_mb(max_memory_mb)

    if n_opts_i <= 0:
        return 1

    bytes_per_opt = (
        8 * (4 * nsteps_i + 3) if exercise_s == "american" else 16 * (nsteps_i + 1)
    )
    budget_bytes = int(mem_mb * 1024 * 1024)
    return max(1, min(n_opts_i, budget_bytes // bytes_per_opt))


def crr_numpy_single(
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
    """Price one European or American option with zero-alloc 1D NumPy CRR."""
    nsteps_i = _validate_nsteps(nsteps)
    exercise_s = _validate_exercise(exercise)

    cp_f = _validate_scalar_float(callput, "callput", positive=False)
    S0_f = _validate_scalar_float(S0, "S0", positive=True)
    K_f = _validate_scalar_float(K, "K", positive=True)
    r_f = _validate_scalar_float(r, "r", positive=False)
    time_f = _validate_scalar_float(time, "time", positive=True)
    vola_f = _validate_scalar_float(vola, "vola", positive=True)
    div_f = _validate_scalar_float(divrate, "divrate", positive=False)
    borrow_f = _validate_scalar_float(borrow_cost, "borrow_cost", positive=False)

    q_f = div_f + borrow_f
    dt = time_f / nsteps_i
    log_u = vola_f * math.sqrt(dt)
    drift_dt = (r_f - q_f) * dt
    neg_r_dt = -r_f * dt

    n_log_u = nsteps_i * log_u
    max_exp_arg = max(n_log_u, math.log(S0_f) + n_log_u)
    if (
        not math.isfinite(max_exp_arg)
        or not math.isfinite(drift_dt)
        or not math.isfinite(neg_r_dt)
        or max_exp_arg > _OVERFLOW_EXP_LIMIT
        or abs(drift_dt) > _OVERFLOW_EXP_LIMIT
        or abs(neg_r_dt) > _OVERFLOW_EXP_LIMIT
    ):
        raise OverflowError(
            f"CRR exponential overflow (max_exp_arg={max_exp_arg:.2f}, "
            f"drift_dt={drift_dt:.2f}, r_dt={-neg_r_dt:.2f})"
        )

    u = math.exp(log_u)
    d = 1.0 / u
    disc = math.exp(neg_r_dt)

    if log_u >= _SMALL_LOG_U_THRESHOLD:
        denom = u - d
        if denom <= 0.0:
            raise ValueError("degenerate CRR lattice (u <= d)")
        p = (math.exp(drift_dt) - d) / denom
    else:
        denom = 2.0 * math.sinh(log_u)
        if denom <= 0.0:
            raise ValueError("degenerate CRR lattice (2*sinh(log_u) <= 0)")
        p = (math.expm1(drift_dt) - math.expm1(-log_u)) / denom

    if not math.isfinite(p) or p <= 0.0 or p >= 1.0:
        raise ValueError(_format_bad_p_message(p, time_f, r_f, q_f, vola_f))

    w_up = disc * p
    w_dn = disc * (1.0 - p)
    xi = 1.0 if cp_f >= 0.0 else -1.0
    is_american = exercise_s == "american"

    exponents_even = np.arange(-nsteps_i, nsteps_i + 1, 2, dtype=np.float64)
    V = np.empty(nsteps_i + 1, dtype=np.float64)
    tmp = np.empty(nsteps_i + 1, dtype=np.float64)

    if is_american:
        I_even = np.empty(nsteps_i + 1, dtype=np.float64)
        I_odd = np.empty(nsteps_i, dtype=np.float64)

        np.multiply(exponents_even, log_u, out=I_even)
        np.exp(I_even, out=I_even)
        np.multiply(I_even, S0_f, out=I_even)
        np.multiply(I_even[:-1], u, out=I_odd)

        np.subtract(I_even, K_f, out=I_even)
        np.multiply(I_even, xi, out=I_even)
        np.subtract(I_odd, K_f, out=I_odd)
        np.multiply(I_odd, xi, out=I_odd)

        np.maximum(I_even, 0.0, out=V)

        for step in range(nsteps_i - 1, -1, -1):
            n_nodes = step + 1
            v_lo = V[:n_nodes]
            v_hi = V[1 : n_nodes + 1]
            t_buf = tmp[:n_nodes]

            np.multiply(v_hi, w_up, out=t_buf)
            np.multiply(v_lo, w_dn, out=v_lo)
            np.add(v_lo, t_buf, out=v_lo)

            diff = nsteps_i - step
            off = diff >> 1
            i_layer = (
                I_even[off : off + n_nodes]
                if (diff & 1) == 0
                else I_odd[off : off + n_nodes]
            )
            np.maximum(v_lo, i_layer, out=v_lo)
    else:
        np.multiply(exponents_even, log_u, out=tmp)
        np.exp(tmp, out=tmp)
        np.multiply(tmp, S0_f, out=tmp)
        np.subtract(tmp, K_f, out=V)
        np.multiply(V, xi, out=V)
        np.maximum(V, 0.0, out=V)

        for step in range(nsteps_i - 1, -1, -1):
            n_nodes = step + 1
            v_lo = V[:n_nodes]
            v_hi = V[1 : n_nodes + 1]
            t_buf = tmp[:n_nodes]

            np.multiply(v_hi, w_up, out=t_buf)
            np.multiply(v_lo, w_dn, out=v_lo)
            np.add(v_lo, t_buf, out=v_lo)

    return float(V[0])


def price_batch_numpy_1d(
    callput: Sequence[int] | np.ndarray,
    S: Sequence[float] | np.ndarray,
    K: Sequence[float] | np.ndarray,
    r: Sequence[float] | np.ndarray,
    T: Sequence[float] | np.ndarray,
    sigma: Sequence[float] | np.ndarray,
    q: Sequence[float] | np.ndarray,
    nsteps: int = 100,
    exercise: str = "american",
) -> np.ndarray:
    """Price a batch sequentially using 1D per-layer NumPy (crr_numpy_single)."""
    nsteps_i = _validate_nsteps(nsteps)
    exercise_s = _validate_exercise(exercise)

    cp_arr, S_arr, K_arr, r_arr, T_arr, sigma_arr, q_arr = _validate_batch_inputs(
        callput, S, K, r, T, sigma, q
    )
    n_opts = S_arr.shape[0]
    if n_opts == 0:
        return np.empty(0, dtype=np.float64)

    out = np.empty(n_opts, dtype=np.float64)
    for i in range(n_opts):
        out[i] = crr_numpy_single(
            cp_arr[i],
            S_arr[i],
            K_arr[i],
            r_arr[i],
            T_arr[i],
            sigma_arr[i],
            divrate=q_arr[i],
            nsteps=nsteps_i,
            exercise=exercise_s,
        )
    return out


def price_batch_numpy(
    callput: Sequence[int] | np.ndarray,
    S: Sequence[float] | np.ndarray,
    K: Sequence[float] | np.ndarray,
    r: Sequence[float] | np.ndarray,
    T: Sequence[float] | np.ndarray,
    sigma: Sequence[float] | np.ndarray,
    q: Sequence[float] | np.ndarray,
    nsteps: int = 100,
    exercise: str = "american",
    *,
    chunk_size: int | None = None,
    max_memory_mb: float = 2.0,
) -> np.ndarray:
    """Price a batch of options using 2D chunked node-major NumPy CRR.

    Parameters
    ----------
    callput : 1D array-like of finite numeric values (+1 call, -1 put; >= 0 treated as call)
    S, K, r, T, sigma, q : 1D array-like of float64, identical length M
    nsteps : int, default 100
        Number of binomial time steps N >= 1.
    exercise : {"american", "european"}, default "american"
    chunk_size : int or None, default None
        Explicit contracts per chunk B. If None, derived from max_memory_mb.
    max_memory_mb : float, default 2.0
        Target chunk working-set buffer cap in binary MiB (1 MiB = 1024^2 bytes)
        when chunk_size is None. Tuned to per-core L2 cache (2 MiB on Core Ultra 7 155H).

    Returns
    -------
    np.ndarray
        Contiguous 1D float64 array of length M with option prices.
    """
    nsteps_i = _validate_nsteps(nsteps)
    exercise_s = _validate_exercise(exercise)
    chunk_size_i = _validate_chunk_size(chunk_size)
    mem_mb = _validate_max_memory_mb(max_memory_mb)

    cp_arr, S_arr, K_arr, r_arr, T_arr, sigma_arr, q_arr = _validate_batch_inputs(
        callput, S, K, r, T, sigma, q
    )
    n_opts = S_arr.shape[0]
    if n_opts == 0:
        return np.empty(0, dtype=np.float64)

    xi = np.where(cp_arr >= 0.0, 1.0, -1.0)

    # Upfront vectorized CRR parameter computation across full batch
    dt = T_arr / nsteps_i
    log_u = sigma_arr * np.sqrt(dt)
    drift_dt = (r_arr - q_arr) * dt
    neg_r_dt = -r_arr * dt

    # Pre-exp() overflow guard (covers both S >= 1 and S < 1 bypass cases)
    n_log_u = nsteps_i * log_u
    max_exp_arg = np.maximum(n_log_u, np.log(S_arr) + n_log_u)
    overflow_mask = (
        (~np.isfinite(max_exp_arg))
        | (~np.isfinite(drift_dt))
        | (~np.isfinite(neg_r_dt))
        | (max_exp_arg > _OVERFLOW_EXP_LIMIT)
        | (np.abs(drift_dt) > _OVERFLOW_EXP_LIMIT)
        | (np.abs(neg_r_dt) > _OVERFLOW_EXP_LIMIT)
    )
    if np.any(overflow_mask):
        idx = int(np.flatnonzero(overflow_mask)[0])
        raise OverflowError(
            f"CRR exponential overflow at contract index {idx} "
            f"(max_exp_arg={max_exp_arg[idx]:.2f}, drift_dt={drift_dt[idx]:.2f}, "
            f"r_dt={-neg_r_dt[idx]:.2f})"
        )

    u = np.exp(log_u)
    d = 1.0 / u
    disc = np.exp(neg_r_dt)
    p = np.empty(n_opts, dtype=np.float64)

    small = log_u < _SMALL_LOG_U_THRESHOLD
    normal = ~small

    if np.any(normal):
        u_n = u[normal]
        d_n = d[normal]
        denom_n = u_n - d_n
        if np.any(denom_n <= 0.0):
            idx = int(np.flatnonzero(normal)[np.flatnonzero(denom_n <= 0.0)[0]])
            raise ValueError(f"degenerate CRR lattice (u <= d) at contract index {idx}")
        p[normal] = (np.exp(drift_dt[normal]) - d_n) / denom_n

    if np.any(small):
        lu_s = log_u[small]
        denom_s = 2.0 * np.sinh(lu_s)
        if np.any(denom_s <= 0.0):
            idx = int(np.flatnonzero(small)[np.flatnonzero(denom_s <= 0.0)[0]])
            raise ValueError(
                f"degenerate CRR lattice (2*sinh(log_u) <= 0) at contract index {idx}"
            )
        p[small] = (np.expm1(drift_dt[small]) - np.expm1(-lu_s)) / denom_s

    bad_p = (~np.isfinite(p)) | (p <= 0.0) | (p >= 1.0)
    if np.any(bad_p):
        idx = int(np.flatnonzero(bad_p)[0])
        raise ValueError(
            _format_bad_p_message(
                float(p[idx]),
                float(T_arr[idx]),
                float(r_arr[idx]),
                float(q_arr[idx]),
                float(sigma_arr[idx]),
                idx=idx,
            )
        )

    w_up = disc * p
    w_dn = disc * (1.0 - p)
    is_american = exercise_s == "american"

    B_chunk = (
        chunk_size_i
        if chunk_size_i is not None
        else _compute_chunk_size(n_opts, nsteps_i, exercise_s, max_memory_mb=mem_mb)
    )
    B_alloc = min(n_opts, B_chunk)

    # Preallocate flat 1D backing buffers ONCE before the chunk loop
    V_raw = np.empty((nsteps_i + 1) * B_alloc, dtype=np.float64)
    tmp_raw = np.empty((nsteps_i + 1) * B_alloc, dtype=np.float64)
    if is_american:
        I_even_raw = np.empty((nsteps_i + 1) * B_alloc, dtype=np.float64)
        I_odd_raw = np.empty(nsteps_i * B_alloc, dtype=np.float64)

    exponents_even = np.arange(-nsteps_i, nsteps_i + 1, 2, dtype=np.float64)[:, None]
    out = np.empty(n_opts, dtype=np.float64)

    # Process chunks using zero-copy C-contiguous node-major (N + 1, B) views
    for start in range(0, n_opts, B_chunk):
        end = min(start + B_chunk, n_opts)
        B = end - start

        V = V_raw[: (nsteps_i + 1) * B].reshape(nsteps_i + 1, B)
        tmp = tmp_raw[: (nsteps_i + 1) * B].reshape(nsteps_i + 1, B)

        S_c = S_arr[start:end]
        K_c = K_arr[start:end]
        xi_c = xi[start:end]
        log_u_c = log_u[start:end]
        u_c = u[start:end]
        w_up_c = w_up[start:end]
        w_dn_c = w_dn[start:end]

        if is_american:
            I_even = I_even_raw[: (nsteps_i + 1) * B].reshape(nsteps_i + 1, B)
            I_odd = I_odd_raw[: nsteps_i * B].reshape(nsteps_i, B)

            # Build S_even and S_odd in place, then convert to signed intrinsic xi * (S - K)
            np.multiply(exponents_even, log_u_c, out=I_even)
            np.exp(I_even, out=I_even)
            np.multiply(I_even, S_c, out=I_even)
            np.multiply(I_even[:-1], u_c, out=I_odd)

            np.subtract(I_even, K_c, out=I_even)
            np.multiply(I_even, xi_c, out=I_even)
            np.subtract(I_odd, K_c, out=I_odd)
            np.multiply(I_odd, xi_c, out=I_odd)

            np.maximum(I_even, 0.0, out=V)

            for step in range(nsteps_i - 1, -1, -1):
                n_nodes = step + 1
                v_lo = V[:n_nodes]
                v_hi = V[1 : n_nodes + 1]
                t_buf = tmp[:n_nodes]

                np.multiply(v_hi, w_up_c, out=t_buf)
                np.multiply(v_lo, w_dn_c, out=v_lo)
                np.add(v_lo, t_buf, out=v_lo)

                diff = nsteps_i - step
                off = diff >> 1
                i_layer = (
                    I_even[off : off + n_nodes]
                    if (diff & 1) == 0
                    else I_odd[off : off + n_nodes]
                )
                np.maximum(v_lo, i_layer, out=v_lo)
        else:
            np.multiply(exponents_even, log_u_c, out=tmp)
            np.exp(tmp, out=tmp)
            np.multiply(tmp, S_c, out=tmp)
            np.subtract(tmp, K_c, out=V)
            np.multiply(V, xi_c, out=V)
            np.maximum(V, 0.0, out=V)

            for step in range(nsteps_i - 1, -1, -1):
                n_nodes = step + 1
                v_lo = V[:n_nodes]
                v_hi = V[1 : n_nodes + 1]
                t_buf = tmp[:n_nodes]

                np.multiply(v_hi, w_up_c, out=t_buf)
                np.multiply(v_lo, w_dn_c, out=v_lo)
                np.add(v_lo, t_buf, out=v_lo)

        out[start:end] = V[0]

    return out
