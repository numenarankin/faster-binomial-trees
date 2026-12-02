"""Build script for Step 16 (`v16_cuda_stacked_lr_gpu.cu` -> `libv16_cuda_stacked_lr_gpu.so`).

Compiles with strict IEEE-754 FP64 flags (NO --use_fast_math) targeting H100 (sm_90),
Ada/L4 (sm_89), and A100 (sm_80) or a caller-selected architecture.

Usage:
    python3 scripts/compile_v16_cuda_stacked.py
    python3 scripts/compile_v16_cuda_stacked.py --arch sm_90
    python3 scripts/compile_v16_cuda_stacked.py --ptxas-verbose
"""

import argparse
from pathlib import Path
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parent.parent.parent
ENGINES_DIR = ROOT / "engines"
SRC = ENGINES_DIR / "v16_cuda_stacked_lr_gpu.cu"
OUT = ENGINES_DIR / "libv16_cuda_stacked_lr_gpu.so"


def detect_gpu_arch() -> str | None:
    smi = shutil.which("nvidia-smi")
    if not smi:
        return None
    try:
        out = subprocess.check_output(
            [smi, "--query-gpu=compute_cap", "--format=csv,noheader"],
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
        first = out.splitlines()[0].strip()
        if "." in first:
            major, minor = first.split(".", 1)
            return f"sm_{major}{minor}"
    except Exception:
        return None
    return None


def main() -> int:
    parser = argparse.ArgumentParser(description="Compile v16_cuda_stacked_lr_gpu.cu")
    parser.add_argument(
        "--arch",
        default=None,
        help="Target CUDA arch (e.g. sm_90, sm_89, sm_80, or 'all'). Defaults to detected GPU or fatbin.",
    )
    parser.add_argument(
        "--ptxas-verbose",
        action="store_true",
        help="Pass -Xptxas -v to inspect register count, local memory, and SMEM usage.",
    )
    args = parser.parse_args()

    nvcc = shutil.which("nvcc")
    if not nvcc:
        print(
            "ERROR: `nvcc` not found on PATH. Run this script on a CUDA-enabled host "
            "(e.g. Modal H100 via `modal run scripts/modal_v16_benchmark.py`).",
            file=sys.stderr,
        )
        return 1

    arch_flags: list[str] = []
    if args.arch == "all" or (args.arch is None and detect_gpu_arch() is None):
        for sm in ("80", "89", "90"):
            arch_flags.extend(["-gencode", f"arch=compute_{sm},code=sm_{sm}"])
        arch_flags.extend(["-gencode", "arch=compute_90,code=compute_90"])
    else:
        sm = (args.arch or detect_gpu_arch()).replace("sm_", "")
        arch_flags.extend(["-gencode", f"arch=compute_{sm},code=sm_{sm}"])

    cmd = [
        nvcc,
        "-O3",
        "-std=c++17",
        "--shared",
        "--compiler-options",
        "-fPIC,-O3,-pthread",
        "--fmad=true",
        "--ftz=false",
        "--prec-div=true",
        "--prec-sqrt=true",
        *arch_flags,
        str(SRC),
        "-o",
        str(OUT),
        "-lpthread",
    ]
    if args.ptxas_verbose:
        cmd.extend(["-Xptxas", "-v"])

    print("Compiling:", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True)
    size_kib = OUT.stat().st_size / 1024.0
    print(f"Built {OUT} ({size_kib:.1f} KiB)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
