# SPDX-License-Identifier: Apache-2.0
"""Check that A5 wheels and editable installs contain a complete MegaMoE package."""

import argparse
from importlib.machinery import EXTENSION_SUFFIXES
from pathlib import Path
from zipfile import ZipFile

PACKAGE = "vllm_ascend/third_party/deep_gemm/"


def verify(files: set[str]) -> None:
    required = {
        "__init__.py",
        "mega/__init__.py",
        "mega/inference.py",
        "include/deep_gemm/mega_moe.hpp",
        "include/deep_gemm/layout/mega_moe.hpp",
        "include/deep_gemm/simd/mega_moe.hpp",
        "LICENSE",
        "licenses/deep-jit-LICENSE",
        "licenses/magic_enum-LICENSE",
    }
    if missing := required - files:
        raise RuntimeError(f"Incomplete W8A8 MegaMoE package, missing {sorted(missing)}")
    if not any(f"_C{suffix}" in files for suffix in EXTENSION_SUFFIXES):
        raise RuntimeError("Missing native W8A8 MegaMoE extension for this Python interpreter")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wheel", type=Path)
    args = parser.parse_args()
    if args.wheel:
        with ZipFile(args.wheel) as wheel:
            verify({name.removeprefix(PACKAGE) for name in wheel.namelist() if name.startswith(PACKAGE)})
    else:
        package = Path(__file__).resolve().parents[2] / PACKAGE
        verify({file.relative_to(package).as_posix() for file in package.rglob("*") if file.is_file()})
