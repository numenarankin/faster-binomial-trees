"""Step 15 (v15): Python ctypes wrapper for the CUDA FP64 Leisen-Reimer batch pricer.

Loads `libv15_cuda_lr_gpu.so` (compiled from `v15_cuda_lr_gpu.cu`) and exposes
drop-in batch pricing APIs compatible with `v09_batch_parallel_lr` and `v10_rust_simd_lr`:
  - `cuda_device_count`
  - `cuda_device_info`
  - `price_batch_cuda_lr`
  - `price_batch_cuda_lr_richardson`
  - `price_batch_cuda_adaptive_lr_richardson`
"""

import ctypes
from pathlib import Path
import numpy as np

_LIB_PATH = Path(__file__).resolve().parent / "libv15_cuda_lr_gpu.so"
if not _LIB_PATH.exists():
    raise ImportError(
        f"Compiled CUDA library not found at {_LIB_PATH}. "
        "Compile on a CUDA host via `python3 scripts/compile_v15_cuda.py`."
    )

_LIB = ctypes.CDLL(str(_LIB_PATH))

_C_INT8_P = ctypes.POINTER(ctypes.c_int8)
_C_INT32_P = ctypes.POINTER(ctypes.c_int32)
_C_DOUBLE_P = ctypes.POINTER(ctypes.c_double)
_C_UINT64_P = ctypes.POINTER(ctypes.c_uint64)

_FIXED_ARGTYPES = [
    _C_INT8_P,        # cp
    _C_DOUBLE_P,      # S
    _C_DOUBLE_P,      # K
    _C_DOUBLE_P,      # r
    _C_DOUBLE_P,      # T
    _C_DOUBLE_P,      # sigma
    _C_DOUBLE_P,      # q
    _C_DOUBLE_P,      # out
    ctypes.c_size_t,  # n
    ctypes.c_int32,   # nsteps
    ctypes.c_uint8,   # is_american
    ctypes.c_uint8,   # use_boundary
    ctypes.c_uint8,   # use_analytic_short_circuit
    ctypes.c_int32,   # num_gpus
    _C_DOUBLE_P,      # kernel_ms_out (nullable)
]

_ADAPTIVE_ARGTYPES = [
    _C_INT8_P,        # cp
    _C_DOUBLE_P,      # S
    _C_DOUBLE_P,      # K
    _C_DOUBLE_P,      # r
    _C_DOUBLE_P,      # T
    _C_DOUBLE_P,      # sigma
    _C_DOUBLE_P,      # q
    _C_DOUBLE_P,      # out
    _C_INT32_P,       # n_used_out (nullable)
    ctypes.c_size_t,  # n
    ctypes.c_int32,   # n_min
    ctypes.c_int32,   # n_max
    ctypes.c_double,  # tol
    ctypes.c_uint8,   # is_american
    ctypes.c_uint8,   # use_boundary
    ctypes.c_uint8,   # use_analytic_short_circuit
    ctypes.c_int32,   # num_gpus
    _C_DOUBLE_P,      # kernel_ms_out (nullable)
]

_LIB.v15_cuda_device_count.argtypes = []
_LIB.v15_cuda_device_count.restype = ctypes.c_int32

_LIB.v15_cuda_device_info.argtypes = [
    ctypes.c_int32,
    ctypes.c_char_p,
    ctypes.c_int32,
    _C_INT32_P,
    _C_INT32_P,
    _C_INT32_P,
    _C_UINT64_P,
]
_LIB.v15_cuda_device_info.restype = ctypes.c_int32

_LIB.v15_price_batch_lr.argtypes = _FIXED_ARGTYPES
_LIB.v15_price_batch_lr.restype = ctypes.c_int32

_LIB.v15_price_batch_lr_richardson.argtypes = _FIXED_ARGTYPES
_LIB.v15_price_batch_lr_richardson.restype = ctypes.c_int32

_LIB.v15_price_batch_adaptive_lr_richardson.argtypes = _ADAPTIVE_ARGTYPES
_LIB.v15_price_batch_adaptive_lr_richardson.restype = ctypes.c_int32

_ABI_OK = 0
_ABI_ERR_INVALID_CALLPUT = -1
_ABI_ERR_INVALID_NSTEPS = -2
_ABI_ERR_NULL_PTR = -3
_ABI_ERR_CUDA = -4
_ABI_ERR_NO_GPU = -5
_ABI_ERR_INVALID_ARG = -6


def cuda_device_count() -> int:
    """Return the number of visible CUDA GPUs."""
    return int(_LIB.v15_cuda_device_count())


def cuda_device_info(device_id: int = 0) -> dict:
    """Return compute capability, SM count, and memory info for a CUDA device."""
    name_buf = ctypes.create_string_buffer(256)
    major = ctypes.c_int32(0)
    minor = ctypes.c_int32(0)
    sm_count = ctypes.c_int32(0)
    total_mem = ctypes.c_uint64(0)
    status = _LIB.v15_cuda_device_info(
        device_id,
        name_buf,
        256,
        ctypes.byref(major),
        ctypes.byref(minor),
        ctypes.byref(sm_count),
        ctypes.byref(total_mem),
    )
    _check_status(status)
    return {
        "device_id": device_id,
        "name": name_buf.value.decode("utf-8", errors="replace"),
        "compute_capability": f"{major.value}.{minor.value}",
        "sm_count": int(sm_count.value),
        "total_mem_gb": round(total_mem.value / (1024.0 ** 3), 2),
    }


def _coerce_and_broadcast_inputs(callput, S, K, r, T, sigma, q):
    """Validate ndim <= 1, common length, strict callput in {-1, +1}, and broadcast."""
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
        and (
            callput.shape[0]
            == S.shape[0]
            == K.shape[0]
            == r.shape[0]
            == T.shape[0]
            == sigma.shape[0]
            == q.shape[0]
        )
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
        raise ValueError("Invalid nsteps passed to CUDA Leisen-Reimer kernel")
    if status == _ABI_ERR_NULL_PTR:
        raise RuntimeError("Null pointer passed to CUDA Leisen-Reimer kernel")
    if status == _ABI_ERR_NO_GPU:
        raise RuntimeError("No CUDA GPU detected")
    if status == _ABI_ERR_INVALID_ARG:
        raise ValueError("Invalid parameter passed to CUDA Leisen-Reimer kernel")
    if status == _ABI_ERR_CUDA:
        raise RuntimeError("CUDA runtime or kernel execution failed (see stderr)")
    raise RuntimeError(f"Unexpected CUDA kernel error code: {status}")


def price_batch_cuda_lr(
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
    use_analytic_short_circuit: bool = False,
    num_gpus: int = 0,
    return_kernel_ms: bool = False,
):
    """Price a batch of options on CUDA GPU(s) using plain Leisen-Reimer."""
    if nsteps < 1 or (nsteps & 1) == 0:
        raise ValueError(f"Leisen-Reimer requires an odd nsteps >= 1, got {nsteps}")
    if exercise == "american":
        is_american = 1
    elif exercise == "european":
        is_american = 0
    else:
        raise ValueError(f"exercise must be 'american' or 'european', got {exercise!r}")
    if num_gpus < 0:
        raise ValueError(f"num_gpus must be >= 0, got {num_gpus}")

    n, cp_arr, S_arr, K_arr, r_arr, T_arr, sig_arr, q_arr = _coerce_and_broadcast_inputs(
        callput, S, K, r, T, sigma, q
    )
    out_arr = np.empty(n, dtype=np.float64)
    if n == 0:
        return (out_arr, 0.0) if return_kernel_ms else out_arr

    kernel_ms = ctypes.c_double(0.0)
    ms_ptr = ctypes.byref(kernel_ms) if return_kernel_ms else None

    status = _LIB.v15_price_batch_lr(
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
        1 if use_analytic_short_circuit else 0,
        num_gpus,
        ms_ptr,
    )
    _check_status(status)
    return (out_arr, float(kernel_ms.value)) if return_kernel_ms else out_arr


def price_batch_cuda_lr_richardson(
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
    use_analytic_short_circuit: bool = False,
    num_gpus: int = 0,
    return_kernel_ms: bool = False,
):
    """Price a batch on CUDA GPU(s) using plain Leisen-Reimer + generalized Richardson."""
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
    if num_gpus < 0:
        raise ValueError(f"num_gpus must be >= 0, got {num_gpus}")

    n, cp_arr, S_arr, K_arr, r_arr, T_arr, sig_arr, q_arr = _coerce_and_broadcast_inputs(
        callput, S, K, r, T, sigma, q
    )
    out_arr = np.empty(n, dtype=np.float64)
    if n == 0:
        return (out_arr, 0.0) if return_kernel_ms else out_arr

    kernel_ms = ctypes.c_double(0.0)
    ms_ptr = ctypes.byref(kernel_ms) if return_kernel_ms else None

    status = _LIB.v15_price_batch_lr_richardson(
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
        1 if use_analytic_short_circuit else 0,
        num_gpus,
        ms_ptr,
    )
    _check_status(status)
    return (out_arr, float(kernel_ms.value)) if return_kernel_ms else out_arr


def price_batch_cuda_adaptive_lr_richardson(
    callput,
    S,
    K,
    r,
    T,
    sigma,
    q,
    tol: float = 1e-3,
    n_min: int = 15,
    n_max: int = 2047,
    exercise: str = "american",
    use_boundary: bool = True,
    use_analytic_short_circuit: bool = True,
    num_gpus: int = 0,
    return_stats: bool = False,
):
    """Price a batch on CUDA GPU(s) using rung-synchronous adaptive-N LR + Richardson."""
    if n_min < 7 or (n_min & 1) == 0 or n_max < n_min or (n_max & 1) == 0 or n_max > 4095:
        raise ValueError(f"Expected odd 7 <= n_min <= n_max <= 4095, got ({n_min}, {n_max})")
    if not (np.isfinite(tol) and tol > 0.0):
        raise ValueError(f"tol must be finite and > 0, got {tol}")
    if exercise == "american":
        is_american = 1
    elif exercise == "european":
        is_american = 0
    else:
        raise ValueError(f"exercise must be 'american' or 'european', got {exercise!r}")
    if num_gpus < 0:
        raise ValueError(f"num_gpus must be >= 0, got {num_gpus}")

    n, cp_arr, S_arr, K_arr, r_arr, T_arr, sig_arr, q_arr = _coerce_and_broadcast_inputs(
        callput, S, K, r, T, sigma, q
    )
    out_arr = np.empty(n, dtype=np.float64)
    n_used = np.zeros(n, dtype=np.int32) if return_stats else None
    if n == 0:
        if return_stats:
            return out_arr, {"n_used": n_used, "kernel_ms": 0.0}
        return out_arr

    kernel_ms = ctypes.c_double(0.0)
    status = _LIB.v15_price_batch_adaptive_lr_richardson(
        cp_arr.ctypes.data_as(_C_INT8_P),
        S_arr.ctypes.data_as(_C_DOUBLE_P),
        K_arr.ctypes.data_as(_C_DOUBLE_P),
        r_arr.ctypes.data_as(_C_DOUBLE_P),
        T_arr.ctypes.data_as(_C_DOUBLE_P),
        sig_arr.ctypes.data_as(_C_DOUBLE_P),
        q_arr.ctypes.data_as(_C_DOUBLE_P),
        out_arr.ctypes.data_as(_C_DOUBLE_P),
        n_used.ctypes.data_as(_C_INT32_P) if n_used is not None else None,
        n,
        n_min,
        n_max,
        float(tol),
        is_american,
        1 if use_boundary else 0,
        1 if use_analytic_short_circuit else 0,
        num_gpus,
        ctypes.byref(kernel_ms) if return_stats else None,
    )
    _check_status(status)
    if return_stats:
        return out_arr, {
            "n_used": n_used,
            "kernel_ms": float(kernel_ms.value),
            "mean_n": float(np.mean(n_used)) if n > 0 else 0.0,
            "short_circuited": int(np.sum(n_used == 0)),
        }
    return out_arr
