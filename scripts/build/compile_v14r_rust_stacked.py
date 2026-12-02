"""Compile v14r_rust_stacked_lr.rs into libv14r_rust_stacked_lr.so with AVX2 + FMA + LTO."""

from pathlib import Path
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parent.parent.parent
ENGINES_DIR = ROOT / "engines"
SRC = ENGINES_DIR / "v14r_rust_stacked_lr.rs"
OUT = ENGINES_DIR / "libv14r_rust_stacked_lr.so"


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
        "-l",
        "m",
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
