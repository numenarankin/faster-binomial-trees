"""Compile v10_rust_simd_lr.rs into libv10_rust_simd_lr.so with full AVX2 + FMA + LTO."""

from pathlib import Path
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parent.parent.parent
ENGINES_DIR = ROOT / "engines"
SRC = ENGINES_DIR / "v10_rust_simd_lr.rs"
OUT = ENGINES_DIR / "libv10_rust_simd_lr.so"


def find_rustc() -> str:
    rustc = shutil.which("rustc")
    if rustc:
        return rustc
    fallback = Path.home() / ".cargo" / "bin" / "rustc"
    if fallback.exists():
        return str(fallback)
    raise FileNotFoundError(
        "rustc not found on PATH or at ~/.cargo/bin/rustc. Install Rust toolchain first."
    )


def main() -> None:
    rustc = find_rustc()
    cmd = [
        rustc,
        "--edition=2021",
        "--crate-type=cdylib",
        "-C",
        "opt-level=3",
        "-C",
        "target-cpu=native",
        "-C",
        "lto=fat",
        "-C",
        "codegen-units=1",
        "-C",
        "panic=abort",
        "-o",
        str(OUT),
        str(SRC),
    ]
    print("Compiling:", " ".join(cmd))
    res = subprocess.run(cmd, check=False)
    if res.returncode != 0:
        sys.exit(res.returncode)
    size_kb = OUT.stat().st_size / 1024.0
    print(f"Built {OUT} ({size_kb:.1f} KiB)")


if __name__ == "__main__":
    main()
