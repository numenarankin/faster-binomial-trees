"""Unified Cython build script for all compiled extensions in faster-binomial-trees.

Uses consistent compiler flags across all single-core and OpenMP extensions so
benchmark speedups are never confounded by mismatched ISA flags:
  - Base flags: -O3 -march=native -fno-math-errno -ffp-contract=off
  - OpenMP targets (step02, step08): adds -fopenmp to compile and link args
  - Every extension links libm (libraries=["m"]) and sets NPY_NO_DEPRECATED_API
  - Isolated per-target build directories under build/<target>/ so parallel builds
    never collide, and annotation HTML files stay strictly inside build/<target>/.

Usage:
  python3 scripts/build_cython.py --target step04
  python3 scripts/build_cython.py --only v03_crr_compiled
  python3 scripts/build_cython.py --target all
  python3 scripts/build_cython.py --target step05 --annotate
"""

import argparse
import os
from pathlib import Path
import shutil
import sys

from Cython.Build import cythonize
import numpy as np
from setuptools import Extension, setup

ROOT = Path(__file__).resolve().parent.parent

BASE_COMPILE_ARGS = [
    "-O3",
    "-march=native",
    "-fno-math-errno",
    "-ffp-contract=off",
]
OMP_COMPILE_ARGS = BASE_COMPILE_ARGS + ["-fopenmp"]
OMP_LINK_ARGS = ["-fopenmp"]
NUMPY_MACROS = [("NPY_NO_DEPRECATED_API", "NPY_1_7_API_VERSION")]
NUMPY_INCLUDE = [np.get_include()]

# Target registry: step_key -> list of (ext_name, rel_source, use_openmp)
TARGETS: dict[str, list[tuple[str, str, bool]]] = {
    "step02": [
        ("scripts._reference_oracle", "scripts/_reference_oracle.pyx", True),
    ],
    "step04": [
        ("v03_crr_compiled", "v03_crr_compiled.pyx", False),
    ],
    "step05": [
        ("v04_crr_bbs", "v04_crr_bbs.pyx", False),
        ("v04b_crr_bbsr", "v04b_crr_bbsr.pyx", False),
    ],
    "step06": [
        ("v05_tian", "v05_tian.pyx", False),
        ("v06_leisen_reimer_bbs", "v06_leisen_reimer_bbs.pyx", False),
    ],
    "step07": [
        ("v07_boundary_pruning", "v07_boundary_pruning.pyx", False),
    ],
    "step08": [
        ("v08_batch_shared_lattice", "v08_batch_shared_lattice.pyx", True),
        ("v09_batch_parallel_lr", "v09_batch_parallel_lr.pyx", True),
    ],
}

COMPILER_DIRECTIVES = {
    "language_level": "3",
    "boundscheck": False,
    "wraparound": False,
    "cdivision": True,
    "nonecheck": False,
    "initializedcheck": False,
}


def make_extension(name: str, rel_source: str, use_openmp: bool) -> Extension:
    return Extension(
        name=name,
        sources=[str(ROOT / rel_source)],
        include_dirs=NUMPY_INCLUDE + [str(ROOT)],
        define_macros=NUMPY_MACROS,
        libraries=["m"],
        extra_compile_args=OMP_COMPILE_ARGS if use_openmp else BASE_COMPILE_ARGS,
        extra_link_args=OMP_LINK_ARGS if use_openmp else [],
    )


def resolve_extensions(
    target: str | None, only: list[str] | None
) -> tuple[str, list[tuple[str, str, bool]]]:
    if only:
        wanted = set(only)
        matched = []
        for entries in TARGETS.values():
            for entry in entries:
                short_name = entry[0].split(".")[-1]
                if entry[0] in wanted or short_name in wanted:
                    matched.append(entry)
        if not matched:
            raise SystemExit(f"No extensions matched --only {only}")
        build_tag = "_".join(sorted(e[0].split(".")[-1] for e in matched))
        return build_tag, matched

    if target is None or target == "all":
        all_entries = []
        for entries in TARGETS.values():
            for entry in entries:
                if (ROOT / entry[1]).exists():
                    all_entries.append(entry)
        if not all_entries:
            raise SystemExit("No .pyx sources exist yet to build.")
        return "all", all_entries

    if target not in TARGETS:
        raise SystemExit(
            f"Unknown --target {target!r}. Choose from: {', '.join(TARGETS)} or 'all'."
        )
    return target, TARGETS[target]


def move_annotations(entries: list[tuple[str, str, bool]], build_dir: Path) -> None:
    """Keep any generated .html annotation reports strictly inside build/."""
    ann_dir = build_dir / "annotations"
    ann_dir.mkdir(parents=True, exist_ok=True)
    for _, rel_source, _ in entries:
        src_path = ROOT / rel_source
        html_beside_src = src_path.with_suffix(".html")
        if html_beside_src.exists():
            shutil.move(str(html_beside_src), str(ann_dir / html_beside_src.name))
        html_in_build = build_dir / rel_source
        html_in_build = html_in_build.with_suffix(".html")
        if html_in_build.exists():
            shutil.copy2(str(html_in_build), str(ann_dir / html_in_build.name))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--target",
        type=str,
        default=None,
        help="Target group to compile (step02, step04, step05, step06, step07, step08, all)",
    )
    parser.add_argument(
        "--only",
        nargs="+",
        default=None,
        help="Compile specific module name(s) (e.g. v03_crr_compiled)",
    )
    parser.add_argument(
        "--annotate",
        action="store_true",
        help="Emit Cython HTML annotations strictly inside build/<target>/annotations/",
    )
    args = parser.parse_args()

    build_tag, entries = resolve_extensions(args.target, args.only)
    missing = [rel for _, rel, _ in entries if not (ROOT / rel).exists()]
    if missing:
        raise SystemExit(f"Missing .pyx source file(s): {missing}")

    build_dir = ROOT / "build" / build_tag
    build_dir.mkdir(parents=True, exist_ok=True)

    ext_modules = [make_extension(name, rel, omp) for name, rel, omp in entries]

    os.chdir(ROOT)
    sys.argv = [
        sys.argv[0],
        "build_ext",
        "--inplace",
        f"--build-temp={build_dir / 'temp'}",
        f"--build-lib={build_dir / 'lib'}",
    ]

    setup(
        name=f"faster_binomial_trees_{build_tag}",
        ext_modules=cythonize(
            ext_modules,
            compiler_directives=COMPILER_DIRECTIVES,
            build_dir=str(build_dir / "cython_c"),
            include_path=[str(ROOT)],
            annotate=args.annotate,
        ),
    )

    if args.annotate:
        move_annotations(entries, build_dir)

    # Guard against any stray duplicate _reference_oracle*.so at ROOT/
    for stray in ROOT.glob("_reference_oracle*.so"):
        stray.unlink()


if __name__ == "__main__":
    main()
