# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Stage a standalone r402 benchmark copy. Never patch the installed package."""

import argparse
import shutil
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent
REV = "fd5d22d85e17d6b47bab5587a53cde4a7c3c7cf7"


def apply(destination, patch):
    subprocess.run(["git", "apply", "--no-index", "--whitespace=nowarn", str(patch)], cwd=destination, check=True)


def prepare(source, gemm, output):
    if output.exists() or any(output.is_relative_to(p) for p in (source, gemm, ROOT)):
        raise ValueError("Choose a new directory outside the sources")
    if subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=gemm, text=True).strip() != REV:
        raise ValueError("Unexpected DeepGEMM revision")
    if not (source / "ops/recover_a5/verify.py").is_file():
        raise ValueError("Expected the r402 RecoverSSM benchmark baseline")
    output.mkdir(parents=True)
    pkg = output / "pkg"
    shutil.copytree(source, pkg / "vllm_ascend", ignore=shutil.ignore_patterns("__pycache__", ".git"))
    for name in ("moe", "qfa", "gdn", "norm"):
        apply(pkg, ROOT / name / "integration.patch")
        for helper in (ROOT / name).glob("decode_*.py"):
            shutil.copy2(helper, pkg)
    for path in pkg.rglob("*.py"):
        compile(path.read_bytes(), str(path), "exec")
    target = output / "gemm"
    shutil.copytree(gemm, target, ignore=shutil.ignore_patterns(".git", "build", "*.so", "__pycache__"))
    apply(target, ROOT / "moe/deepgemm.patch")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "gemm", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    prepare(args.source.resolve(), args.gemm.resolve(), args.output.resolve())
