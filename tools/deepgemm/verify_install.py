# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Check the files required by the bundled DeepGEMM package."""

import argparse
from importlib.machinery import EXTENSION_SUFFIXES
from pathlib import Path
from zipfile import ZipFile

PACKAGE_PATH = Path("vllm_ascend/third_party/deep_gemm")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--artifacts-only", type=Path, metavar="PACKAGE_DIR", help="Check staged package files")
    modes.add_argument("--wheel", type=Path, help="Check the packaged files in a wheel")
    args = parser.parse_args()

    if args.wheel is not None:
        location = args.wheel
        prefix = f"{PACKAGE_PATH.as_posix()}/"
        with ZipFile(location) as wheel:
            files = {name.removeprefix(prefix) for name in wheel.namelist() if name.startswith(prefix)}
    else:
        location = args.artifacts_only or Path(__file__).resolve().parents[2] / PACKAGE_PATH
        files = {file.relative_to(location).as_posix() for file in location.rglob("*") if file.is_file()}

    if not any(f"_C{suffix}" in files for suffix in EXTENSION_SUFFIXES):
        raise RuntimeError(f"Missing bundled DeepGEMM native extension in {location}")
    for header in ("mega_mhc.hpp", "fp8_gemm.hpp"):
        if f"include/deep_gemm/{header}" not in files:
            raise RuntimeError(f"Missing DeepGEMM JIT header {header} in {location}")

    print(f"Verified bundled DeepGEMM files in {location}")


if __name__ == "__main__":
    main()
