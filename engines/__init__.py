"""Binomial tree option pricing engines (v01 through v16).

Each model variation lives in its own module so the full algorithmic progression
can be inspected and benchmarked side by side. Adding this package directory to
`sys.path` ensures Cython cross-module cimports (`v04_crr_bbs`, `v05_tian`,
`v06_leisen_reimer_bbs`) resolve cleanly whether imported via `engines.<mod>` or
`<mod>` directly.
"""

from pathlib import Path
import sys

_ENGINES_DIR = str(Path(__file__).resolve().parent)
if _ENGINES_DIR not in sys.path:
    sys.path.insert(0, _ENGINES_DIR)


def price_cpu(*args, **kwargs):
    """Convenience wrapper for the winning Rust AVX2+FMA stacked CPU engine (v14r)."""
    from v14r_rust_stacked_lr import price_batch_rust_stacked_lr_richardson

    return price_batch_rust_stacked_lr_richardson(*args, **kwargs)


def price_gpu(*args, **kwargs):
    """Convenience wrapper for the winning CUDA FP64 stacked GPU engine (v16)."""
    from v16_cuda_stacked_lr_gpu import price_batch_cuda_stacked_lr_richardson

    return price_batch_cuda_stacked_lr_richardson(*args, **kwargs)


__all__ = ["price_cpu", "price_gpu"]
