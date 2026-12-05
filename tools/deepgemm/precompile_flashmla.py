# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Build and verify FlashMLA projection binaries on the target Ascend runtime."""

import argparse
import importlib
import os
import runpy
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from time import perf_counter


def scan(package_dir, cache_dir, *, verify):
    os.environ["DG_JIT_CACHE_DIR"] = str(cache_dir)
    sys.path.insert(0, str(package_dir / "third_party"))
    import torch
    import torch_npu  # noqa: F401 -- load the NPU runtime before DeepGEMM

    torch.npu.set_device(0)
    dg = importlib.import_module("deep_gemm")
    source_package = Path(__file__).resolve().parents[2] / "vllm_ascend"
    projections = source_package / "models/deepseek_v41/input_projections.py"
    wo = source_package / "attention/deepgemm_wo_projection.py"
    scan_kernels = runpy.run_path(str(projections))["scan_projection_kernels"]
    scan_wo_kernels = runpy.run_path(str(wo))["scan_wo_kernels"]
    device = torch.device("npu:0")
    started = perf_counter()
    scan_kernels(dg, device, cache_only=verify)
    scan_wo_kernels(dg, device, cache_only=verify)
    print(f"FlashMLA projection {'verification' if verify else 'build'} took {perf_counter() - started:.2f}s")


def build(package_dir):
    vendor = package_dir / "third_party"
    with tempfile.TemporaryDirectory(prefix="flashmla-projections-", dir=vendor) as temp:
        cache_dir = Path(temp) / "projection_cache"
        command = [sys.executable, str(Path(__file__).resolve()), str(package_dir), "--cache-dir", str(cache_dir)]
        subprocess.run(command, check=True)
        subprocess.run([*command, "--verify"], check=True)
        kernel_count = sum(1 for _ in cache_dir.glob("cache/*/.committed"))
        if not kernel_count:
            raise RuntimeError("FlashMLA projection build produced no DeepGEMM binaries")
        destination = vendor / "flashmla_projection_cache"
        if destination.exists():
            shutil.rmtree(destination)
        cache_dir.rename(destination)
        print(f"Installed {kernel_count} kernels in {destination}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("package_dir", type=Path, help="staged or installed vllm_ascend package directory")
    parser.add_argument("--cache-dir", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--verify", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.cache_dir is None:
        build(args.package_dir.resolve())
    else:
        scan(args.package_dir.resolve(), args.cache_dir.resolve(), verify=args.verify)
