"""Shared accuracy and time-to-tolerance scoring utilities for Steps 2 through 9."""

import gc
import statistics
import time
from typing import Callable, Sequence

import numpy as np

PRIMARY_RMS_TOL = 1e-4
TOLERANCE_LADDER = (1e-2, 1e-3, 1e-4, 1e-5)


def _core_metrics(
    pred: np.ndarray,
    ref: np.ndarray,
    mape_price_floor: float,
) -> dict:
    n_total = int(len(ref))
    if n_total == 0:
        return {
            "n_total": 0,
            "n_nan_or_inf": 0,
            "rms_error": None,
            "max_abs_error": None,
            "mae": None,
            "p99_abs_error": None,
            "mean_signed_error": None,
            "filtered_mape": None,
            "mape_count": 0,
        }

    finite_mask = np.isfinite(pred) & np.isfinite(ref)
    n_bad = int(n_total - int(np.sum(finite_mask)))
    if n_bad == n_total:
        return {
            "n_total": n_total,
            "n_nan_or_inf": n_bad,
            "rms_error": float("nan"),
            "max_abs_error": float("nan"),
            "mae": float("nan"),
            "p99_abs_error": float("nan"),
            "mean_signed_error": float("nan"),
            "filtered_mape": None,
            "mape_count": 0,
        }

    p = pred[finite_mask]
    r = ref[finite_mask]
    err = p - r
    abs_err = np.abs(err)

    mape_mask = r >= mape_price_floor
    mape_count = int(np.sum(mape_mask))
    if mape_count > 0:
        filtered_mape: float | None = float(np.mean(abs_err[mape_mask] / r[mape_mask]))
    else:
        filtered_mape = None

    return {
        "n_total": n_total,
        "n_nan_or_inf": n_bad,
        "rms_error": float(np.sqrt(np.mean(err * err))),
        "max_abs_error": float(np.max(abs_err)),
        "mae": float(np.mean(abs_err)),
        "p99_abs_error": float(np.percentile(abs_err, 99.0)),
        "mean_signed_error": float(np.mean(err)),
        "filtered_mape": filtered_mape,
        "mape_count": mape_count,
    }


def compute_error_metrics(
    pred: np.ndarray,
    ref: np.ndarray,
    callput: np.ndarray | None = None,
    mape_price_floor: float = 0.05,
) -> dict:
    """Compute standardized error metrics against frozen ref_price.

    Parameters
    ----------
    pred, ref : array-like of float
        Predicted and reference prices (identical 1D length).
    callput : array-like of int, optional
        +1 for calls, -1 for puts. When provided, includes 'calls' and 'puts'
        breakdown dictionaries.
    mape_price_floor : float, default 0.05
        Minimum ref_price included in filtered_mape (fractional, not percent).
    """
    p_arr = np.asarray(pred, dtype=np.float64)
    r_arr = np.asarray(ref, dtype=np.float64)
    if p_arr.shape != r_arr.shape or p_arr.ndim != 1:
        raise ValueError(
            f"pred and ref must be 1D with identical shape, got {p_arr.shape} vs {r_arr.shape}"
        )

    out = _core_metrics(p_arr, r_arr, mape_price_floor)
    if callput is not None:
        cp_arr = np.asarray(callput)
        if cp_arr.shape != r_arr.shape:
            raise ValueError(
                f"callput shape {cp_arr.shape} does not match ref shape {r_arr.shape}"
            )
        call_mask = cp_arr >= 0
        put_mask = cp_arr < 0
        out["calls"] = _core_metrics(p_arr[call_mask], r_arr[call_mask], mape_price_floor)
        out["puts"] = _core_metrics(p_arr[put_mask], r_arr[put_mask], mape_price_floor)
    return out


def find_min_steps_for_tolerance(
    step_errors: Sequence[tuple[int, float]],
    tol: float = PRIMARY_RMS_TOL,
    require_consecutive_pair: bool = False,
) -> int | None:
    """Return smallest N hitting RMS <= tol.

    Always sorts step_errors by ascending N first. When require_consecutive_pair=True
    (for oscillating trees like CRR), requires an adjacent integer pair (N_i, N_{i+1})
    with N_{i+1} == N_i + 1 where BOTH err_i <= tol and err_{i+1} <= tol, returning N_i.
    """
    if not step_errors:
        return None
    ordered = sorted(
        ((int(n), float(err)) for n, err in step_errors),
        key=lambda pair: pair[0],
    )
    if not require_consecutive_pair:
        for n, err in ordered:
            if np.isfinite(err) and err <= tol:
                return n
        return None

    for i in range(len(ordered) - 1):
        n0, e0 = ordered[i]
        n1, e1 = ordered[i + 1]
        if (
            n1 == n0 + 1
            and np.isfinite(e0)
            and np.isfinite(e1)
            and e0 <= tol
            and e1 <= tol
        ):
            return n0
    return None


def time_batch_median(
    fn: Callable[[], np.ndarray],
    repeats: int = 5,
    warmup: int = 1,
    disable_gc: bool = True,
) -> tuple[float, np.ndarray]:
    """Run warmup calls, then return (median_seconds, last_result) via perf_counter."""
    if repeats < 1:
        raise ValueError(f"repeats must be >= 1, got {repeats}")
    if warmup < 0:
        raise ValueError(f"warmup must be >= 0, got {warmup}")

    res = None
    for _ in range(warmup):
        res = fn()

    times: list[float] = []
    was_gc = gc.isenabled()
    if disable_gc:
        gc.disable()
    try:
        for _ in range(repeats):
            t0 = time.perf_counter()
            res = fn()
            times.append(time.perf_counter() - t0)
    finally:
        if disable_gc and was_gc:
            gc.enable()

    return statistics.median(times), np.asarray(res, dtype=np.float64)
