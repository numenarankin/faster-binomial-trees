"""Step 16 (v16): Python ctypes wrapper for the CUDA FP64 Stacked Engine.

Loads `libv16_cuda_stacked_lr_gpu.so` (compiled from `v16_cuda_stacked_lr_gpu.cu`)
and exposes a drop-in API matching `v14_lr_stacked_all` and `v14r_rust_stacked_lr`:
  - `cuda_device_count`
  - `cuda_device_info`
  - `price_batch_cuda_stacked_lr_richardson`
"""

import ctypes
from pathlib import Path
import numpy as np

_LIB_PATH = Path(__file__).resolve().parent / "libv16_cuda_stacked_lr_gpu.so"
if not _LIB_PATH.exists():
    raise ImportError(
        f"Compiled CUDA stacked library not found at {_LIB_PATH}. "
        "Compile on a CUDA host via `python3 scripts/compile_v16_cuda_stacked.py`."
    )

_LIB = ctypes.CDLL(str(_LIB_PATH))

_C_INT8_P = ctypes.POINTER(ctypes.c_int8)
_C_INT32_P = ctypes.POINTER(ctypes.c_int32)
_C_DOUBLE_P = ctypes.POINTER(ctypes.c_double)
_C_UINT64_P = ctypes.POINTER(ctypes.c_uint64)

_LIB.v16_cuda_device_count.argtypes = []
_LIB.v16_cuda_device_count.restype = ctypes.c_int32

_LIB.v16_cuda_device_info.argtypes = [
    ctypes.c_int32,
    ctypes.c_char_p,
    ctypes.c_int32,
    _C_INT32_P,
    _C_INT32_P,
    _C_INT32_P,
    _C_UINT64_P,
]
_LIB.v16_cuda_device_info.restype = ctypes.c_int32

_LIB.v16_price_batch_cuda_stacked_lr_richardson.argtypes = [
    _C_INT8_P,        # cp
    _C_DOUBLE_P,      # S
    _C_DOUBLE_P,      # K
    _C_DOUBLE_P,      # r
    _C_DOUBLE_P,      # T
    _C_DOUBLE_P,      # sigma
    _C_DOUBLE_P,      # q
    _C_DOUBLE_P,      # out
    _C_INT32_P,       # n_used_out (nullable)
    _C_INT8_P,        # reason_out (nullable)
    _C_INT32_P,       # pp_fb_out (nullable)
    ctypes.c_size_t,  # n
    ctypes.c_double,  # tol
    ctypes.c_int32,   # nsteps
    ctypes.c_uint8,   # is_american
    ctypes.c_uint8,   # use_adaptive
    ctypes.c_uint8,   # use_truncation
    ctypes.c_int32,   # tol_mode_id
    ctypes.c_double,  # l2_n_ref
    ctypes.c_int32,   # n_min
    ctypes.c_int32,   # n_max
    ctypes.c_double,  # kappa_dv
    ctypes.c_uint8,   # use_boundary
    ctypes.c_uint8,   # use_analytic_sc
    ctypes.c_uint8,   # use_root_cont_guard
    ctypes.c_uint8,   # pp_plateau_fallback
    ctypes.c_int32,   # otm_eps_mode_id
    ctypes.c_double,  # otm_eps
    ctypes.c_double,  # otm_eta
    ctypes.c_int32,   # num_gpus
    _C_DOUBLE_P,      # kernel_ms_out (nullable)
]
_LIB.v16_price_batch_cuda_stacked_lr_richardson.restype = ctypes.c_int32

_ABI_OK = 0
_ABI_ERR_INVALID_CALLPUT = -1
_ABI_ERR_INVALID_NSTEPS = -2
_ABI_ERR_NULL_PTR = -3
_ABI_ERR_CUDA = -4
_ABI_ERR_NO_GPU = -5
_ABI_ERR_INVALID_ARG = -6

_TOL_MODES = {"l2": 0, "uniform": 1}
_OTM_EPS_MODES = {"zero": 0, "inv_n2": 1, "inv_n3": 2, "fixed": 3}

_REASON_NAMES = {
    0: "invalid",
    1: "degenerate",
    2: "merton_bs",
    3: "perpetual_ex",
    4: "eep_bound",
    5: "converged",
    6: "hit_nmax",
    7: "fixed_n",
}


def _check_status(status: int) -> None:
    if status == _ABI_OK:
        return
    if status == _ABI_ERR_INVALID_CALLPUT:
        raise ValueError("callput values must be strictly +1 (call) or -1 (put)")
    if status == _ABI_ERR_INVALID_NSTEPS:
        raise ValueError("nsteps must be odd and >= 3 for Richardson extrapolation")
    if status == _ABI_ERR_NULL_PTR:
        raise RuntimeError("Null pointer passed to v16 CUDA library")
    if status == _ABI_ERR_NO_GPU:
        raise RuntimeError("No CUDA-capable GPU detected by v16 CUDA library")
    if status == _ABI_ERR_INVALID_ARG:
        raise ValueError("Invalid argument passed to v16 CUDA stacked pricer")
    raise RuntimeError(f"v16 CUDA runtime error (status={status})")


def cuda_device_count() -> int:
    """Return the number of visible CUDA GPUs."""
    return int(_LIB.v16_cuda_device_count())


def cuda_device_info(device_id: int = 0) -> dict:
    """Return device name, compute capability, SM count, and memory for a GPU."""
    name_buf = ctypes.create_string_buffer(256)
    major = ctypes.c_int32(0)
    minor = ctypes.c_int32(0)
    sm_count = ctypes.c_int32(0)
    total_mem = ctypes.c_uint64(0)
    status = _LIB.v16_cuda_device_info(
        int(device_id),
        name_buf,
        256,
        ctypes.byref(major),
        ctypes.byref(minor),
        ctypes.byref(sm_count),
        ctypes.byref(total_mem),
    )
    _check_status(status)
    return {
        "device_id": int(device_id),
        "name": name_buf.value.decode("utf-8", errors="replace"),
        "compute_capability": f"{major.value}.{minor.value}",
        "sm_count": int(sm_count.value),
        "total_mem_gb": round(total_mem.value / (1024.0 ** 3), 2),
    }


def _coerce_inputs(callput, S, K, r, T, sigma, q):
    """Validate 1D/scalar inputs, strict callput in {-1, +1}, and contiguous layout."""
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
        and callput.dtype == np.int8
        and callput.flags.c_contiguous
        and S.flags.c_contiguous
        and K.flags.c_contiguous
        and r.flags.c_contiguous
        and T.flags.c_contiguous
        and sigma.flags.c_contiguous
        and q.flags.c_contiguous
    ):
        return callput, S, K, r, T, sigma, q

    cp_raw = np.asarray(callput)
    if cp_raw.ndim > 1:
        raise ValueError(f"callput must be 1D or scalar, got ndim={cp_raw.ndim}")
    if np.issubdtype(cp_raw.dtype, np.floating):
        if np.any(~np.isfinite(cp_raw)) or np.any((cp_raw != 1.0) & (cp_raw != -1.0)):
            raise ValueError("callput values must be strictly +1 (call) or -1 (put)")
    elif np.issubdtype(cp_raw.dtype, np.integer):
        if np.any((cp_raw != 1) & (cp_raw != -1)):
            raise ValueError("callput values must be strictly +1 (call) or -1 (put)")
    else:
        raise ValueError(f"callput must be integer or numeric in {{-1, +1}}, got {cp_raw.dtype}")

    arrs = [
        cp_raw.astype(np.int8, copy=False),
        np.asarray(S, dtype=np.float64),
        np.asarray(K, dtype=np.float64),
        np.asarray(r, dtype=np.float64),
        np.asarray(T, dtype=np.float64),
        np.asarray(sigma, dtype=np.float64),
        np.asarray(q, dtype=np.float64),
    ]
    for idx, a in enumerate(arrs):
        if a.ndim > 1:
            raise ValueError(f"Input #{idx} must be 1D or scalar, got ndim={a.ndim}")

    n = 1
    for a in arrs:
        if a.ndim == 1:
            if n == 1:
                n = a.shape[0]
            elif a.shape[0] != 1 and a.shape[0] != n:
                raise ValueError("All 1D inputs must have the same length")

    out = []
    for a in arrs:
        if a.ndim == 0 or (a.shape[0] == 1 and n != 1):
            out.append(np.ascontiguousarray(np.broadcast_to(a, (n,)).copy()))
        else:
            out.append(np.ascontiguousarray(a))
    return tuple(out)


def price_batch_cuda_stacked_lr_richardson(
    callput,
    S,
    K,
    r,
    T,
    sigma,
    q,
    tol: float = 1e-4,
    nsteps: int = 51,
    exercise: str = "american",
    use_adaptive: bool = True,
    use_truncation: bool = True,
    tol_mode: str = "l2",
    l2_n_ref: float = 100.0,
    n_min: int = 7,
    n_max: int = 2047,
    kappa_dv: float = 0.25,
    use_boundary: bool = True,
    use_analytic_short_circuit: bool = True,
    use_root_cont_guard: bool = True,
    pp_plateau_fallback: bool = True,
    otm_eps_mode: str = "inv_n2",
    otm_eps: float = 1e-4,
    otm_eta: float = 0.03,
    num_gpus: int = 0,
    return_stats: bool = False,
    return_kernel_ms: bool = False,
):
    """Price a batch of American/European options on CUDA GPUs using the stacked v16 engine.

    Matches the mathematical specification and telemetry contract of `v14_lr_stacked_all`
    and `v14r_rust_stacked_lr`.
    """
    ex = str(exercise).lower()
    if ex not in ("american", "european"):
        raise ValueError(f"exercise must be 'american' or 'european', got {exercise!r}")
    if tol_mode not in _TOL_MODES:
        raise ValueError(f"tol_mode must be 'l2' or 'uniform', got {tol_mode!r}")
    if otm_eps_mode not in _OTM_EPS_MODES:
        raise ValueError(f"otm_eps_mode must be one of {tuple(_OTM_EPS_MODES)}, got {otm_eps_mode!r}")

    cp_a, s_a, k_a, r_a, t_a, sig_a, q_a = _coerce_inputs(callput, S, K, r, T, sigma, q)
    n = s_a.shape[0]
    out = np.empty(n, dtype=np.float64)

    n_used = np.empty(n, dtype=np.int32) if return_stats else None
    reason = np.empty(n, dtype=np.int8) if return_stats else None
    pp_fb = ctypes.c_int32(0)
    kernel_ms = ctypes.c_double(0.0)

    if n > 0:
        status = _LIB.v16_price_batch_cuda_stacked_lr_richardson(
            cp_a.ctypes.data_as(_C_INT8_P),
            s_a.ctypes.data_as(_C_DOUBLE_P),
            k_a.ctypes.data_as(_C_DOUBLE_P),
            r_a.ctypes.data_as(_C_DOUBLE_P),
            t_a.ctypes.data_as(_C_DOUBLE_P),
            sig_a.ctypes.data_as(_C_DOUBLE_P),
            q_a.ctypes.data_as(_C_DOUBLE_P),
            out.ctypes.data_as(_C_DOUBLE_P),
            n_used.ctypes.data_as(_C_INT32_P) if return_stats else _C_INT32_P(),
            reason.ctypes.data_as(_C_INT8_P) if return_stats else _C_INT8_P(),
            ctypes.byref(pp_fb) if return_stats else _C_INT32_P(),
            ctypes.c_size_t(n),
            ctypes.c_double(float(tol)),
            ctypes.c_int32(int(nsteps)),
            ctypes.c_uint8(1 if ex == "american" else 0),
            ctypes.c_uint8(1 if use_adaptive else 0),
            ctypes.c_uint8(1 if use_truncation else 0),
            ctypes.c_int32(_TOL_MODES[tol_mode]),
            ctypes.c_double(float(l2_n_ref)),
            ctypes.c_int32(int(n_min)),
            ctypes.c_int32(int(n_max)),
            ctypes.c_double(float(kappa_dv)),
            ctypes.c_uint8(1 if use_boundary else 0),
            ctypes.c_uint8(1 if use_analytic_short_circuit else 0),
            ctypes.c_uint8(1 if use_root_cont_guard else 0),
            ctypes.c_uint8(1 if pp_plateau_fallback else 0),
            ctypes.c_int32(_OTM_EPS_MODES[otm_eps_mode]),
            ctypes.c_double(float(otm_eps)),
            ctypes.c_double(float(otm_eta)),
            ctypes.c_int32(int(num_gpus)),
            ctypes.byref(kernel_ms) if return_kernel_ms else _C_DOUBLE_P(),
        )
        _check_status(status)

    if return_stats:
        counts = {}
        if n > 0:
            vals, cnts = np.unique(reason, return_counts=True)
            for v_id, cnt in zip(vals.tolist(), cnts.tolist()):
                counts[_REASON_NAMES.get(v_id, f"code_{v_id}")] = int(cnt)
        stats = {
            "n_used": n_used,
            "reason": reason,
            "mean_n": float(np.mean(n_used)) if n > 0 else 0.0,
            "max_n": int(np.max(n_used)) if n > 0 else 0,
            "reason_counts": counts,
            "pp_plateau_fallbacks": int(pp_fb.value),
        }
        if return_kernel_ms:
            return out, stats, float(kernel_ms.value)
        return out, stats

    if return_kernel_ms:
        return out, float(kernel_ms.value)
    return out
