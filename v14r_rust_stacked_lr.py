"""Step 14R: Python ctypes wrapper for the Rust stacked Leisen-Reimer + Richardson engine.

Loads `libv14r_rust_stacked_lr.so` (compiled from `v14r_rust_stacked_lr.rs`) and exposes
a drop-in API matching `v14_lr_stacked_all.pyx`:
  - `price_batch_rust_stacked_lr_richardson`
  - `price_single_rust_stacked_lr_richardson`
  - `v14r_runtime_info`
"""

import ctypes
from pathlib import Path
import numpy as np

_LIB_PATH = Path(__file__).resolve().parent / "libv14r_rust_stacked_lr.so"
if not _LIB_PATH.exists():
    raise ImportError(
        f"Compiled Rust library not found at {_LIB_PATH}. "
        "Run `python3 scripts/compile_v14r_rust_stacked.py` to build it."
    )

_LIB = ctypes.CDLL(str(_LIB_PATH))

_C_INT8_P = ctypes.POINTER(ctypes.c_int8)
_C_INT32_P = ctypes.POINTER(ctypes.c_int32)
_C_UINT8_P = ctypes.POINTER(ctypes.c_uint8)
_C_UINT32_P = ctypes.POINTER(ctypes.c_uint32)
_C_DOUBLE_P = ctypes.POINTER(ctypes.c_double)

_LIB.v14r_price_batch_stacked_lr_richardson.argtypes = [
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
    ctypes.c_uint8,   # use_lpt
    ctypes.c_uint8,   # use_ftz_daz
    ctypes.c_int32,   # fuse_k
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
    ctypes.c_int32,   # min_fuse_len
    ctypes.c_uint8,   # fuse_zone3
    ctypes.c_uint8,   # parallel
    ctypes.c_int32,   # num_threads
    ctypes.c_int32,   # chunk_size
]
_LIB.v14r_price_batch_stacked_lr_richardson.restype = ctypes.c_int32

_LIB.v14r_runtime_info.argtypes = [_C_UINT8_P, _C_INT32_P, _C_UINT32_P]
_LIB.v14r_runtime_info.restype = None

_OTM_MODES = {"zero": 0, "fixed": 1, "inv_n2": 2, "inv_n3": 3}
_REASON_NAMES = (
    "invalid",
    "degenerate",
    "merton_bs",
    "perpetual_ex",
    "eep_bound",
    "converged",
    "hit_nmax",
    "fixed_n",
)


def v14r_runtime_info() -> dict:
    """Return AVX2+FMA status, default hybrid thread cap, and current host MXCSR."""
    has_avx2 = ctypes.c_uint8(0)
    def_threads = ctypes.c_int32(0)
    mxcsr = ctypes.c_uint32(0)
    _LIB.v14r_runtime_info(
        ctypes.byref(has_avx2), ctypes.byref(def_threads), ctypes.byref(mxcsr)
    )
    return {
        "has_avx2_fma": bool(has_avx2.value),
        "default_hybrid_threads": int(def_threads.value),
        "host_mxcsr": int(mxcsr.value),
        "host_mxcsr_hex": hex(int(mxcsr.value)),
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


def price_batch_rust_stacked_lr_richardson(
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
    use_lpt: bool = True,
    use_ftz_daz: bool = True,
    fuse_k: int = 4,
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
    min_fuse_len: int = 8,
    fuse_zone3: bool = True,
    parallel: bool = True,
    num_threads: int = 0,
    chunk_size: int = 0,
    return_stats: bool = False,
):
    """Price a batch using the Rust stacked LR + Richardson engine (v14r)."""
    if exercise == "american":
        is_american = 1
    elif exercise == "european":
        is_american = 0
    else:
        raise ValueError(f"exercise must be 'american' or 'european', got {exercise!r}")

    if tol_mode == "l2":
        tol_mode_id = 0
    elif tol_mode == "uniform":
        tol_mode_id = 1
    else:
        raise ValueError(f"tol_mode must be 'l2' or 'uniform', got {tol_mode!r}")

    if otm_eps_mode not in _OTM_MODES:
        raise ValueError(f"otm_eps_mode must be one of {sorted(_OTM_MODES)}, got {otm_eps_mode!r}")
    if fuse_k not in (1, 2, 3, 4):
        raise ValueError(f"fuse_k must be in {{1, 2, 3, 4}}, got {fuse_k}")
    if num_threads < 0:
        raise ValueError(f"num_threads must be >= 0, got {num_threads}")

    n, cp_arr, S_arr, K_arr, r_arr, T_arr, sig_arr, q_arr = _coerce_and_broadcast_inputs(
        callput, S, K, r, T, sigma, q
    )
    out_arr = np.empty(n, dtype=np.float64)
    n_used = np.zeros(n, dtype=np.int32) if return_stats else None
    reasons = np.zeros(n, dtype=np.int8) if return_stats else None
    pp_fb = ctypes.c_int32(0)

    if n == 0:
        if return_stats:
            return out_arr, {"n_used": n_used, "stop_reason": reasons, "mean_n": 0.0, "n_pp_plateau_fallbacks": 0}
        return out_arr

    status = _LIB.v14r_price_batch_stacked_lr_richardson(
        cp_arr.ctypes.data_as(_C_INT8_P),
        S_arr.ctypes.data_as(_C_DOUBLE_P),
        K_arr.ctypes.data_as(_C_DOUBLE_P),
        r_arr.ctypes.data_as(_C_DOUBLE_P),
        T_arr.ctypes.data_as(_C_DOUBLE_P),
        sig_arr.ctypes.data_as(_C_DOUBLE_P),
        q_arr.ctypes.data_as(_C_DOUBLE_P),
        out_arr.ctypes.data_as(_C_DOUBLE_P),
        n_used.ctypes.data_as(_C_INT32_P) if n_used is not None else None,
        reasons.ctypes.data_as(_C_INT8_P) if reasons is not None else None,
        ctypes.byref(pp_fb) if return_stats else None,
        n,
        float(tol),
        int(nsteps),
        is_american,
        1 if use_adaptive else 0,
        1 if use_truncation else 0,
        1 if use_lpt else 0,
        1 if use_ftz_daz else 0,
        int(fuse_k),
        tol_mode_id,
        float(l2_n_ref),
        int(n_min),
        int(n_max),
        float(kappa_dv),
        1 if use_boundary else 0,
        1 if use_analytic_short_circuit else 0,
        1 if use_root_cont_guard else 0,
        1 if pp_plateau_fallback else 0,
        _OTM_MODES[otm_eps_mode],
        float(otm_eps),
        float(otm_eta),
        int(min_fuse_len),
        1 if fuse_zone3 else 0,
        1 if parallel else 0,
        int(num_threads),
        int(chunk_size),
    )

    if status == -1:
        raise ValueError("callput values must be strictly +1 or -1")
    if status != 0:
        raise ValueError(f"v14r Rust kernel returned error status {status}")

    if return_stats:
        counts = {name: int(np.sum(reasons == idx)) for idx, name in enumerate(_REASON_NAMES)}
        return out_arr, {
            "n_used": n_used,
            "stop_reason": reasons,
            "reason_counts": counts,
            "mean_n": float(np.mean(n_used)),
            "n_pp_plateau_fallbacks": int(pp_fb.value),
        }
    return out_arr


def price_single_rust_stacked_lr_richardson(
    callput: int,
    S: float,
    K: float,
    r: float,
    T: float,
    sigma: float,
    q: float = 0.0,
    **kwargs,
) -> float:
    """Scalar convenience wrapper calling the Rust stacked engine."""
    kwargs.setdefault("parallel", False)
    kwargs.setdefault("num_threads", 1)
    kwargs["return_stats"] = False
    out = price_batch_rust_stacked_lr_richardson(callput, S, K, r, T, sigma, q, **kwargs)
    return float(out[0])
