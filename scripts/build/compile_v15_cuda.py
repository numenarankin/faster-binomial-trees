"""Compile v15_cuda_lr_gpu.cu into libv15_cuda_lr_gpu.so using strict IEEE-754 FP64 nvcc flags.

Examples:
    python3 scripts/compile_v15_cuda.py
    python3 scripts/compile_v15_cuda.py --arch sm_90 --check-zero-spills
"""

import argparse
from pathlib import Path
import re
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parent.parent.parent
ENGINES_DIR = ROOT / "engines"
SRC = ENGINES_DIR / "v15_cuda_lr_gpu.cu"
OUT = ENGINES_DIR / "libv15_cuda_lr_gpu.so"

ARCH_MAP = {
    "sm_75": "arch=compute_75,code=sm_75",
    "sm_80": "arch=compute_80,code=sm_80",
    "sm_86": "arch=compute_86,code=sm_86",
    "sm_89": "arch=compute_89,code=sm_89",
    "sm_90": "arch=compute_90,code=sm_90",
}


def find_nvcc() -> str:
    nvcc = shutil.which("nvcc")
    if nvcc:
        return nvcc
    for candidate in (
        Path("/usr/local/cuda/bin/nvcc"),
        Path("/usr/local/cuda-12.4/bin/nvcc"),
        Path("/usr/local/cuda-12/bin/nvcc"),
    ):
        if candidate.exists():
            return str(candidate)
    raise FileNotFoundError(
        "nvcc not found on PATH or /usr/local/cuda/bin/nvcc. "
        "Run this build script on a CUDA-enabled host or Modal GPU container."
    )


def parse_ptxas_spills(stderr_text: str) -> list[tuple[str, int, int, int]]:
    """Extract (kernel_name, regs, spill_stores, spill_loads) from nvcc -Xptxas -v output."""
    results = []
    cur_kernel = "<unknown>"
    for line in stderr_text.splitlines():
        m_fn = re.search(r"Compiling entry function '([^']+)'", line)
        if m_fn:
            cur_kernel = m_fn.group(1)
            continue
        m_reg = re.search(r"Used (\d+) registers", line)
        if m_reg:
            regs = int(m_reg.group(1))
            m_st = re.search(r"(\d+) bytes spill stores", line)
            m_ld = re.search(r"(\d+) bytes spill loads", line)
            st = int(m_st.group(1)) if m_st else 0
            ld = int(m_ld.group(1)) if m_ld else 0
            results.append((cur_kernel, regs, st, ld))
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Compile v15_cuda_lr_gpu.cu to shared library.")
    parser.add_argument(
        "--arch",
        default="all",
        help="Target GPU arch: 'all' (sm_80+sm_89+sm_90), or comma-separated list (e.g. sm_90).",
    )
    parser.add_argument(
        "--check-zero-spills",
        action="store_true",
        help="Fail build if any Tier-1 or Tier-2 kernel reports register spills.",
    )
    args = parser.parse_args()

    nvcc = find_nvcc()
    if args.arch == "all":
        arches = ["sm_80", "sm_89", "sm_90"]
    else:
        arches = [a.strip() for a in args.arch.split(",") if a.strip()]
        for a in arches:
            if a not in ARCH_MAP:
                raise ValueError(f"Unsupported arch {a!r}; choose from {sorted(ARCH_MAP)}")

    cmd = [
        nvcc,
        "-O3",
        "-std=c++17",
        "--shared",
        "-Xcompiler",
        "-fPIC,-O3",
        "-fmad=true",
        "--ftz=false",
        "--prec-div=true",
        "--prec-sqrt=true",
        "-Xptxas",
        "-v",
    ]
    for a in arches:
        cmd.extend(["-gencode", ARCH_MAP[a]])
    cmd.extend(["-o", str(OUT), str(SRC)])

    print("Compiling:", " ".join(cmd))
    res = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if res.stdout:
        print(res.stdout)
    if res.stderr:
        print(res.stderr, file=sys.stderr)
    if res.returncode != 0:
        sys.exit(res.returncode)

    spills = parse_ptxas_spills(res.stderr)
    if spills:
        print("\nPTXAS Register Summary:")
        spill_violations = []
        for kname, regs, st, ld in spills:
            short = kname if len(kname) <= 72 else (kname[:69] + "...")
            print(f"  {short:72s} | regs={regs:3d} | spill_st={st:4d}B | spill_ld={ld:4d}B")
            is_hot = ("lr_warp_batch_kernel" in kname) or ("lr_block_batch_kernel" in kname)
            if is_hot and (st > 0 or ld > 0):
                spill_violations.append((kname, regs, st, ld))
        if args.check_zero_spills and spill_violations:
            print(
                f"\nERROR: {len(spill_violations)} hot kernel(s) reported register spills!",
                file=sys.stderr,
            )
            sys.exit(2)

    size_kb = OUT.stat().st_size / 1024.0
    print(f"\nBuilt {OUT} ({size_kb:.1f} KiB)")


if __name__ == "__main__":
    main()
