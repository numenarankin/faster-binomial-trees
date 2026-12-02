"""Unified Cython build script for all compiled extensions in faster-binomial-trees.

Uses consistent compiler flags across all single-core and OpenMP extensions so
benchmark speedups are never confounded by mismatched ISA flags:
  - Base flags: -O3 -march=native -fno-math-errno -ffp-contract=off
  - FMA opt-in targets (step12, step14): -O3 -march=native -fno-math-errno -ffp-contract=fast
    (strictly without -ffast-math, preserving IEEE-754 isfinite and NaN propagation)
  - OpenMP targets (step02, step08, step10..step14): adds -fopenmp to compile and link args
  - Every extension links libm (libraries=["m"]) and sets NPY_NO_DEPRECATED_API
  - Isolated per-target build directories under build/<target>/ so parallel builds
    never collide, and annotation HTML files stay strictly inside build/<target>/.

Usage:
  python3 scripts/build_cython.py --target step04
  python3 scripts/build_cython.py --target step12
  python3 scripts/build_cython.py --only v14_lr_stacked_all
  python3 scripts/build_cython.py --target all
  python3 scripts/build_cython.py --target step14 --annotate
"""

import argparse
import os
from pathlib import Path
import shutil
import sys

from Cython.Build import cythonize
import numpy as np
from setuptools import Extension, setup

ROOT = Path(__file__).resolve().parent.parent.parent
ENGINES_DIR = ROOT / "engines"

BASE_COMPILE_ARGS = [
    "-O3",
    "-march=native",
    "-fno-math-errno",
    "-ffp-contract=off",
]
FMA_COMPILE_ARGS = [
    "-O3",
    "-march=native",
    "-fno-math-errno",
    "-ffp-contract=fast",
]
OMP_COMPILE_ARGS = BASE_COMPILE_ARGS + ["-fopenmp"]
OMP_FMA_COMPILE_ARGS = FMA_COMPILE_ARGS + ["-fopenmp"]
OMP_LINK_ARGS = ["-fopenmp"]
NUMPY_MACROS = [("NPY_NO_DEPRECATED_API", "NPY_1_7_API_VERSION")]
NUMPY_INCLUDE = [np.get_include()]

# Target registry: step_key -> list of (ext_name, rel_source, use_openmp, use_fma)
TARGETS: dict[str, list[tuple[str, str, bool, bool]]] = {
    "step02": [
        ("scripts.data._reference_oracle", "scripts/data/_reference_oracle.pyx", True, False),
    ],
    "step04": [
        ("v03_crr_compiled", "engines/v03_crr_compiled.pyx", False, False),
    ],
    "step05": [
        ("v04_crr_bbs", "engines/v04_crr_bbs.pyx", False, False),
        ("v04b_crr_bbsr", "engines/v04b_crr_bbsr.pyx", False, False),
    ],
    "step06": [
        ("v05_tian", "engines/v05_tian.pyx", False, False),
        ("v06_leisen_reimer_bbs", "engines/v06_leisen_reimer_bbs.pyx", False, False),
    ],
    "step07": [
        ("v07_boundary_pruning", "engines/v07_boundary_pruning.pyx", False, False),
    ],
    "step08": [
        ("v08_batch_shared_lattice", "engines/v08_batch_shared_lattice.pyx", True, False),
        ("v09_batch_parallel_lr", "engines/v09_batch_parallel_lr.pyx", True, False),
    ],
    "step10": [
        ("v10_lr_adaptive_n", "engines/v10_lr_adaptive_n.pyx", True, False),
    ],
    "step11": [
        ("v11_lr_otm_truncated", "engines/v11_lr_otm_truncated.pyx", True, False),
    ],
    "step12": [
        ("v12_lr_hybrid_ftz_fma", "engines/v12_lr_hybrid_ftz_fma.pyx", True, True),
    ],
    "step13": [
        ("v13_lr_multistep_fused", "engines/v13_lr_multistep_fused.pyx", True, False),
    ],
    "step14": [
        ("v14_lr_stacked_all", "engines/v14_lr_stacked_all.pyx", True, True),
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


def make_extension(
    name: str,
    rel_source: str,
    use_openmp: bool,
    use_fma: bool = False,
) -> Extension:
    if use_openmp and use_fma:
        compile_args = list(OMP_FMA_COMPILE_ARGS)
    elif use_openmp:
        compile_args = list(OMP_COMPILE_ARGS)
    elif use_fma:
        compile_args = list(FMA_COMPILE_ARGS)
    else:
        compile_args = list(BASE_COMPILE_ARGS)

    assert "-ffast-math" not in compile_args, "Never enable -ffast-math"

    macros = list(NUMPY_MACROS)
    if use_fma:
        macros.append(("V12_FP_CONTRACT_FAST", "1"))
        macros.append(("V14_FP_CONTRACT_FAST", "1"))

    return Extension(
        name=name,
        sources=[str(ROOT / rel_source)],
        include_dirs=NUMPY_INCLUDE + [str(ENGINES_DIR), str(ROOT)],
        define_macros=macros,
        libraries=["m"],
        extra_compile_args=compile_args,
        extra_link_args=list(OMP_LINK_ARGS) if use_openmp else [],
    )


def resolve_extensions(
    target: str | None, only: list[str] | None
) -> tuple[str, list[tuple[str, str, bool, bool]]]:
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


def move_annotations(
    entries: list[tuple[str, str, bool, bool]], build_dir: Path
) -> None:
    """Keep any generated .html annotation reports strictly inside build/."""
    ann_dir = build_dir / "annotations"
    ann_dir.mkdir(parents=True, exist_ok=True)
    for _, rel_source, _, _ in entries:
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
        help=(
            "Target group to compile (step02, step04, step05, step06, step07, "
            "step08, step10, step11, step12, step13, step14, all)"
        ),
    )
    parser.add_argument(
        "--only",
        nargs="+",
        default=None,
        help="Compile specific module name(s) (e.g. v03_crr_compiled, v14_lr_stacked_all)",
    )
    parser.add_argument(
        "--annotate",
        action="store_true",
        help="Emit Cython HTML annotations strictly inside build/<target>/annotations/",
    )
    args = parser.parse_args()

    build_tag, entries = resolve_extensions(args.target, args.only)
    missing = [rel for _, rel, _, _ in entries if not (ROOT / rel).exists()]
    if missing:
        raise SystemExit(f"Missing .pyx source file(s): {missing}")

    build_dir = ROOT / "build" / build_tag
    build_dir.mkdir(parents=True, exist_ok=True)

    root_entries = [e for e in entries if "." in e[0]]
    engine_entries = [e for e in entries if "." not in e[0]]

    for group_name, work_dir, group_entries in (
        ("root", ROOT, root_entries),
        ("engines", ENGINES_DIR, engine_entries),
    ):
        if not group_entries:
            continue
        sub_build_dir = build_dir / group_name
        sub_build_dir.mkdir(parents=True, exist_ok=True)
        ext_modules = [
            make_extension(name, rel, omp, fma) for name, rel, omp, fma in group_entries
        ]
        os.chdir(work_dir)
        sys.argv = [
            sys.argv[0],
            "build_ext",
            "--inplace",
            f"--build-temp={sub_build_dir / 'temp'}",
            f"--build-lib={sub_build_dir / 'lib'}",
        ]
        setup(
            name=f"faster_binomial_trees_{build_tag}_{group_name}",
            ext_modules=cythonize(
                ext_modules,
                compiler_directives=COMPILER_DIRECTIVES,
                build_dir=str(sub_build_dir / "cython_c"),
                include_path=[str(ENGINES_DIR), str(ROOT)],
                annotate=args.annotate,
            ),
        )
        if args.annotate:
            move_annotations(group_entries, sub_build_dir)

    # Guard against any stray duplicate _reference_oracle*.so at ROOT/ or ENGINES_DIR/
    for stray in list(ROOT.glob("_reference_oracle*.so")) + list(ENGINES_DIR.glob("_reference_oracle*.so")):
        stray.unlink()


if __name__ == "__main__":
    main()
