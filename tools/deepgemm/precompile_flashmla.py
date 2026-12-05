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
    projections = Path(__file__).resolve().parents[2] / "vllm_ascend/models/deepseek_v41/input_projections.py"
    projection = runpy.run_path(str(projections))
    scan_kernels = projection["scan_projection_kernels"]
    started = perf_counter()
    device = torch.device("npu:0")
    if verify:
        for name, c2, qkv, wo in (
            ("C2", projection["C2_MAX_ROWS"], 0, False),
            ("Decode Q-A/SWA KV", 0, projection["DECODE_QKV_MAX_ROWS"], False),
            ("Prefill Q-A/SWA KV", 0, projection["PREFILL_QKV_MAX_ROWS"], False),
            ("Decode WoA/WoB", 0, 0, True),
        ):
            scan_kernels(dg, device, cache_only=True, c2_rows=c2, qkv_rows=qkv, wo=wo)
            print(f"FlashMLA {name} cache-only verification passed (C2={c2}, QKV={qkv})", flush=True)
    else:
        scan_kernels(dg, device, cache_only=False, wo=True)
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
