"""Compile crr_binomial.py and enhanced_binomial_tree.py to native .so extensions via Cython."""

import os
from pathlib import Path
import sys

from Cython.Build import cythonize
from setuptools import Extension, setup

ROOT = Path(__file__).resolve().parent.parent

EXTENSIONS = [
    Extension(
        name="crr_binomial",
        sources=[str(ROOT / "crr_binomial.py")],
        extra_compile_args=["-O3"],
    ),
    Extension(
        name="enhanced_binomial_tree",
        sources=[str(ROOT / "enhanced_binomial_tree.py")],
        extra_compile_args=["-O3"],
    ),
]


def main() -> None:
    # Build extensions in-place inside the final-project directory.
    os.chdir(ROOT)
    sys.argv = [
        sys.argv[0],
        "build_ext",
        "--inplace",
        f"--build-temp={ROOT / 'build'}",
        f"--build-lib={ROOT}",
    ]
    setup(
        name="baseline_binomial_trees",
        ext_modules=cythonize(
            EXTENSIONS,
            compiler_directives={"language_level": "3"},
            build_dir=str(ROOT / "build"),
        ),
    )


if __name__ == "__main__":
    main()
