#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Run VQ2 CPU acceptance: --suite contracts (default), tools, kernel-host or all.

No real vLLM imports, NPU initialization, kernel compilation or serving proof.
Each suite runs in a fresh process. Only contracts install namespace packages
to isolate selected modules from engine initialization. Tensor operations use
real PyTorch; numeric assertions are never replaced. Kernel-host tests can use
a host C++ compiler, but never compile device kernels.
"""

from __future__ import annotations

# Do not put tools/bisect ahead of the stdlib bisect module.
# ruff: noqa: E402
import os
import sys

if not __package__:
    sys.path[0] = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

import argparse
import importlib.machinery
import json
import subprocess
import types
from pathlib import Path

SUITES = ("contracts", "tools", "kernel-host")


def select_tests(repo, suite):
    if suite == "contracts":
        paths = (repo / "tests/ut/quantization").glob("test_vq2a8_*.py")
    elif suite == "tools":
        paths = (
            path
            for path in (repo / "tests/ut/tools").glob("test_*.py")
            if "vq2a8" in path.name or path.name.startswith(("test_evalscope_", "test_convert_vq2_"))
        )
    elif suite == "kernel-host":
        paths = (repo / "tests/ut/kernels/vq2a8").glob("test_*.py")
    else:
        raise ValueError(f"Unknown CPU suite: {suite}")
    tests = sorted(paths)
    if not tests:
        raise ValueError(f"No {suite} tests found under {repo}.")
    return tests


def build_plan(repo, suite, test_args):
    return [
        {
            "suite": selected,
            "tests": [str(path.relative_to(repo)) for path in select_tests(repo, selected)],
            "command": [
                sys.executable,
                "-X",
                "utf8",
                str(Path(__file__).resolve()),
                "--repo",
                str(repo),
                "--run-suite",
                selected,
                *test_args,
            ],
        }
        for selected in (SUITES if suite == "all" else (suite,))
    ]


def package(name, path=None):
    module = types.ModuleType(name)
    module.__spec__ = importlib.machinery.ModuleSpec(name, None, is_package=path is not None)
    if path is not None:
        module.__path__ = [str(path)]
        module.__spec__.submodule_search_locations = module.__path__
    sys.modules[name] = module
    if "." in name and name.rsplit(".", 1)[0] in sys.modules:
        parent, child = name.rsplit(".", 1)
        setattr(sys.modules[parent], child, module)
    return module


def run_suite(repo, suite, test_args):
    tests = select_tests(repo, suite)
    sys.path.insert(0, str(repo))
    if suite == "contracts":
        package("vllm_ascend", repo / "vllm_ascend")
        # Source checkouts have no generated build metadata. Select the A5
        # profile for GS32 CPU contracts without probing or initializing an NPU.
        build_info = package("vllm_ascend._build_info")
        build_info.__device_type__ = "A5"
        package("vllm_ascend.quantization", repo / "vllm_ascend/quantization")
        package("vllm_ascend.quantization.methods", repo / "vllm_ascend/quantization/methods")
        package("vllm_ascend.quantization.methods.w2a8", repo / "vllm_ascend/quantization/methods/w2a8")
        package("vllm_ascend.ops", repo / "vllm_ascend/ops")
        package("vllm_ascend.ops.fused_moe", repo / "vllm_ascend/ops/fused_moe")
        import torch

        torch.set_num_threads(4)
        torch.set_num_interop_threads(1)
        print(f"CPU_CONTRACT_ONLY torch={torch.__version__} python={sys.version}", flush=True)
    import pytest

    print(f"CPU_SUITE={suite} FILES={len(tests)}; no NPU execution proof", flush=True)
    return pytest.main(["--noconftest", "-o", "addopts=", "--tb=short", "-q", *map(str, tests), *test_args])


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--suite", choices=(*SUITES, "all"), default="contracts")
    parser.add_argument(
        "--dry-run", action="store_true", help="Print tests and commands without importing pytest/torch"
    )
    parser.add_argument("--run-suite", choices=SUITES, help=argparse.SUPPRESS)
    args, test_args = parser.parse_known_args(argv)
    repo = args.repo.resolve()
    try:
        if args.run_suite is not None:
            return run_suite(repo, args.run_suite, test_args)
        plan = build_plan(repo, args.suite, test_args)
    except ValueError as error:
        parser.error(str(error))
    if args.dry_run:
        print(json.dumps({"scope": "CPU only; no NPU execution proof", "stages": plan}, indent=2))
        return 0
    for stage in plan:
        result = subprocess.run(stage["command"], cwd=repo, check=False)
        if result.returncode:
            return result.returncode
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
