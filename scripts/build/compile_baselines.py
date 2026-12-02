"""Compile crr_binomial.py and enhanced_binomial_tree.py to native .so extensions via Cython."""

import os
from pathlib import Path
import sys

from Cython.Build import cythonize
from setuptools import Extension, setup

ROOT = Path(__file__).resolve().parent.parent.parent
ENGINES_DIR = ROOT / "engines"

EXTENSIONS = [
    Extension(
        name="crr_binomial",
        sources=[str(ENGINES_DIR / "crr_binomial.py")],
        extra_compile_args=["-O3"],
    ),
    Extension(
        name="enhanced_binomial_tree",
        sources=[str(ENGINES_DIR / "enhanced_binomial_tree.py")],
        extra_compile_args=["-O3"],
    ),
]


def main() -> None:
    # Build extensions in-place inside engines/.
    os.chdir(ENGINES_DIR)
    sys.argv = [
        sys.argv[0],
        "build_ext",
        "--inplace",
        f"--build-temp={ROOT / 'build' / 'baselines'}",
        f"--build-lib={ENGINES_DIR}",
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
