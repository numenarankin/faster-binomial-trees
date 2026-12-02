"""Step 10: Python wrapper for the Rust 4-wide AVX2 SIMD Leisen-Reimer batch pricer.

Loads `libv10_rust_simd_lr.so` (compiled from `v10_rust_simd_lr.rs`) via `ctypes`
and exposes drop-in batch and scalar APIs matching `v09_batch_parallel_lr`:
  - `price_batch_rust_simd_lr`
  - `price_batch_rust_simd_lr_richardson`
  - `price_single_rust_lr`
  - `has_avx2_fma`
"""

import ctypes
from pathlib import Path
import numpy as np

_LIB_PATH = Path(__file__).resolve().parent / "libv10_rust_simd_lr.so"
if not _LIB_PATH.exists():
    raise ImportError(
        f"Compiled Rust library not found at {_LIB_PATH}. "
        "Run `python3 scripts/compile_v10_rust_simd.py` to build it."
    )

_LIB = ctypes.CDLL(str(_LIB_PATH))

_C_INT8_P = ctypes.POINTER(ctypes.c_int8)
_C_DOUBLE_P = ctypes.POINTER(ctypes.c_double)

_BATCH_ARGTYPES = [
    _C_INT8_P,      # cp
    _C_DOUBLE_P,    # S
    _C_DOUBLE_P,    # K
    _C_DOUBLE_P,    # r
    _C_DOUBLE_P,    # T
    _C_DOUBLE_P,    # sigma
    _C_DOUBLE_P,    # q
    _C_DOUBLE_P,    # out
    ctypes.c_size_t,  # n
    ctypes.c_size_t,  # nsteps
    ctypes.c_uint8,   # is_american
    ctypes.c_uint8,   # use_boundary
    ctypes.c_uint8,   # parallel
    ctypes.c_int32,   # num_threads
]

_LIB.v10_price_batch_lr.argtypes = _BATCH_ARGTYPES
_LIB.v10_price_batch_lr.restype = ctypes.c_int32

_LIB.v10_price_batch_lr_richardson.argtypes = _BATCH_ARGTYPES
_LIB.v10_price_batch_lr_richardson.restype = ctypes.c_int32

_LIB.v10_has_avx2_fma.argtypes = []
_LIB.v10_has_avx2_fma.restype = ctypes.c_uint8

_ABI_OK = 0
_ABI_ERR_INVALID_CALLPUT = -1
_ABI_ERR_INVALID_NSTEPS = -2
_ABI_ERR_NULL_PTR = -3


def has_avx2_fma() -> bool:
    """Return True if the compiled Rust library detected AVX2 + FMA on this CPU."""
    return bool(_LIB.v10_has_avx2_fma())


def _coerce_and_broadcast_inputs(callput, S, K, r, T, sigma, q):
    """Validate ndim <= 1, common length, strict callput in {-1, +1}, and broadcast."""
    # Ultra-fast path for pre-validated contiguous 1D NumPy arrays (common benchmark path).
    if (
        type(callput) is np.ndarray
        and type(S) is np.ndarray
        and type(K) is np.ndarray
        and type(r) is np.ndarray
        and type(T) is np.ndarray
        and type(sigma) is np.ndarray
        and type(q) is np.ndarray
        and callput.ndim == 1
        and S.ndim == 1
        and K.ndim == 1
        and r.ndim == 1
        and T.ndim == 1
        and sigma.ndim == 1
        and q.ndim == 1
        and callput.shape[0] == S.shape[0] == K.shape[0] == r.shape[0] == T.shape[0] == sigma.shape[0] == q.shape[0]
        and S.dtype == np.float64
        and K.dtype == np.float64
        and r.dtype == np.float64
        and T.dtype == np.float64
        and sigma.dtype == np.float64
        and q.dtype == np.float64
        and S.flags.c_contiguous
        and K.flags.c_contiguous
        and r.flags.c_contiguous
        and T.flags.c_contiguous
        and sigma.flags.c_contiguous
        and q.flags.c_contiguous
        and (callput.dtype == np.int8 or callput.dtype == np.int64 or callput.dtype == np.int32)
    ):
        n = S.shape[0]
        if callput.dtype == np.int8 and callput.flags.c_contiguous:
            cp_arr = callput
        else:
            # Check overflow on non-int8 integers (e.g., 257 would wrap to 1 in int8).
            if callput.size > 0:
                cmin = int(callput.min())
                cmax = int(callput.max())
                if cmin < -1 or cmax > 1:
                    raise ValueError("callput values must be strictly +1 or -1")
            cp_arr = np.ascontiguousarray(callput, dtype=np.int8)
        return n, cp_arr, S, K, r, T, sigma, q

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
        empty_i8 = np.empty(0, dtype=np.int8)
        empty_f64 = np.empty(0, dtype=np.float64)
        return 0, empty_i8, empty_f64, empty_f64, empty_f64, empty_f64, empty_f64, empty_f64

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


def _check_status(status: int) -> None:
    if status == _ABI_OK:
        return
    if status == _ABI_ERR_INVALID_CALLPUT:
        raise ValueError("callput values must be strictly +1 or -1")
    if status == _ABI_ERR_INVALID_NSTEPS:
        raise ValueError("Invalid nsteps passed to Rust Leisen-Reimer kernel")
    if status == _ABI_ERR_NULL_PTR:
        raise RuntimeError("Null pointer passed to Rust Leisen-Reimer kernel")
    raise RuntimeError(f"Unexpected Rust kernel error code: {status}")


def price_batch_rust_simd_lr(
    callput,
    S,
    K,
    r,
    T,
    sigma,
    q,
    nsteps: int = 51,
    exercise: str = "american",
    use_boundary: bool = True,
    parallel: bool = True,
    num_threads: int = 0,
) -> np.ndarray:
    """Price a batch of options using Rust 4-wide AVX2 SIMD Leisen-Reimer + 3-zone pruning."""
    if nsteps < 1 or (nsteps & 1) == 0:
        raise ValueError(f"Leisen-Reimer requires an odd nsteps >= 1, got {nsteps}")
    if exercise == "american":
        is_american = 1
    elif exercise == "european":
        is_american = 0
    else:
        raise ValueError(f"exercise must be 'american' or 'european', got {exercise!r}")
    if num_threads < 0:
        raise ValueError(f"num_threads must be >= 0, got {num_threads}")

    n, cp_arr, S_arr, K_arr, r_arr, T_arr, sig_arr, q_arr = _coerce_and_broadcast_inputs(
        callput, S, K, r, T, sigma, q
    )
    out_arr = np.empty(n, dtype=np.float64)
    if n == 0:
        return out_arr

    status = _LIB.v10_price_batch_lr(
        cp_arr.ctypes.data_as(_C_INT8_P),
        S_arr.ctypes.data_as(_C_DOUBLE_P),
        K_arr.ctypes.data_as(_C_DOUBLE_P),
        r_arr.ctypes.data_as(_C_DOUBLE_P),
        T_arr.ctypes.data_as(_C_DOUBLE_P),
        sig_arr.ctypes.data_as(_C_DOUBLE_P),
        q_arr.ctypes.data_as(_C_DOUBLE_P),
        out_arr.ctypes.data_as(_C_DOUBLE_P),
        n,
        nsteps,
        is_american,
        1 if use_boundary else 0,
        1 if parallel else 0,
        num_threads,
    )
    _check_status(status)
    return out_arr


def price_batch_rust_simd_lr_richardson(
    callput,
    S,
    K,
    r,
    T,
    sigma,
    q,
    nsteps: int = 51,
    exercise: str = "american",
    use_boundary: bool = True,
    parallel: bool = True,
    num_threads: int = 0,
) -> np.ndarray:
    """Price a batch using Rust 4-wide AVX2 SIMD Leisen-Reimer + generalized Richardson.

    Uses canonical N_half = ((N - 2) // 2) | 1 with exact weights:
      - American: (N * V_N - N_half * V_half) / (N - N_half), clamped to intrinsic
      - European: (N^2 * V_N - N_half^2 * V_half) / (N^2 - N_half^2), clamped to 0
    """
    if nsteps < 3 or (nsteps & 1) == 0:
        raise ValueError(
            f"Leisen-Reimer Richardson requires an odd nsteps >= 3, got {nsteps}"
        )
    if exercise == "american":
        is_american = 1
    elif exercise == "european":
        is_american = 0
    else:
        raise ValueError(f"exercise must be 'american' or 'european', got {exercise!r}")
    if num_threads < 0:
        raise ValueError(f"num_threads must be >= 0, got {num_threads}")

    n, cp_arr, S_arr, K_arr, r_arr, T_arr, sig_arr, q_arr = _coerce_and_broadcast_inputs(
        callput, S, K, r, T, sigma, q
    )
    out_arr = np.empty(n, dtype=np.float64)
    if n == 0:
        return out_arr

    status = _LIB.v10_price_batch_lr_richardson(
        cp_arr.ctypes.data_as(_C_INT8_P),
        S_arr.ctypes.data_as(_C_DOUBLE_P),
        K_arr.ctypes.data_as(_C_DOUBLE_P),
        r_arr.ctypes.data_as(_C_DOUBLE_P),
        T_arr.ctypes.data_as(_C_DOUBLE_P),
        sig_arr.ctypes.data_as(_C_DOUBLE_P),
        q_arr.ctypes.data_as(_C_DOUBLE_P),
        out_arr.ctypes.data_as(_C_DOUBLE_P),
        n,
        nsteps,
        is_american,
        1 if use_boundary else 0,
        1 if parallel else 0,
        num_threads,
    )
    _check_status(status)
    return out_arr


def price_single_rust_lr(
    callput: int,
    S: float,
    K: float,
    r: float,
    T: float,
    sigma: float,
    q: float = 0.0,
    nsteps: int = 51,
    exercise: str = "american",
    use_boundary: bool = True,
) -> float:
    """Scalar convenience wrapper calling the Rust Leisen-Reimer kernel."""
    out = price_batch_rust_simd_lr(
        callput, S, K, r, T, sigma, q,
        nsteps=nsteps,
        exercise=exercise,
        use_boundary=use_boundary,
        parallel=False,
        num_threads=1,
    )
    return float(out[0])
