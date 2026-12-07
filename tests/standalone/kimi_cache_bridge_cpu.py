# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Isolated CPU checks for the released Kimi cache bridge.

Run as a separate process with pytest, CPU torch and an unmodified vLLM 0.34
source checkout. Selected production bodies and upstream dataclasses are used
without importing the engine; framework/NPU plumbing is stubbed. This is not
normal Core integration or device validation. --baseline reproduces the tuple
ownership failure with the original DecodeBench worker.
"""

from __future__ import annotations
import __future__

import argparse
import ast
import importlib.util
import sys
import types
from pathlib import Path
from unittest.mock import MagicMock

import pytest
import torch


def main(args) -> int:
    """Keep the source-extracted CPU probes in one isolated process.

    The temporary module bindings avoid engine and NPU initialization and are
    intentionally process-scoped; run this CLI instead of importing it in CI.
    """
    ROOT = Path(__file__).resolve().parents[2]
    sys.path.insert(0, str(ROOT))

    def package(name, path):
        module = types.ModuleType(name)
        module.__path__ = [str(path)]
        module.__spec__ = importlib.util.spec_from_loader(name, loader=None, is_package=True)
        sys.modules[name] = module
        if "." in name:
            parent, attr = name.rsplit(".", 1)
            setattr(sys.modules[parent], attr, module)
        return module

    package("vllm_ascend", ROOT / "vllm_ascend")
    package("vllm_ascend.models", ROOT / "vllm_ascend/models")
    package("vllm_ascend.patch", ROOT / "vllm_ascend/patch")
    package("vllm_ascend.patch.platform", ROOT / "vllm_ascend/patch/platform")
    utils = types.ModuleType("vllm_ascend.utils")
    utils.vllm_version_is = lambda version: version == "0.34.0"
    utils.ACL_FORMAT_FRACTAL_ND = 2
    utils.ACL_FORMAT_FRACTAL_NZ = 29
    utils.AscendDeviceType = types.SimpleNamespace(A5="A5", A3="A3")
    sys.modules[utils.__name__] = utils
    sys.modules["vllm_ascend"].utils = utils

    def selected(path, names, scope):
        tree = ast.parse(path.read_text(encoding="utf-8-sig"))
        nodes = [n for n in tree.body if isinstance(n, (ast.ClassDef, ast.FunctionDef)) and n.name in names]
        assert {n.name for n in nodes} == set(names)
        exec(
            compile(
                ast.Module(body=nodes, type_ignores=[]), str(path), "exec", flags=__future__.annotations.compiler_flag
            ),
            scope,
        )

    legacy = {"torch": torch, "logger": MagicMock()}
    selected(
        args.vllm_source / "vllm/distributed/kv_transfer/kv_connector/v1/decode_bench_connector.py",
        ["DecodeBenchConnectorWorker"],
        legacy,
    )
    name = "vllm_ascend.patch.platform.patch_decode_bench_connector"
    bench = types.ModuleType(name)
    bench.__dict__.update(
        torch=torch,
        logger=MagicMock(),
        upstream=types.SimpleNamespace(DecodeBenchConnectorWorker=legacy["DecodeBenchConnectorWorker"]),
    )
    selected(
        ROOT / "vllm_ascend/patch/platform/patch_decode_bench_connector.py",
        ["AscendDecodeBenchConnectorWorker"],
        bench.__dict__,
    )
    if args.baseline:
        bench.AscendDecodeBenchConnectorWorker = legacy["DecodeBenchConnectorWorker"]
    sys.modules[name] = bench
    sys.modules["vllm_ascend.patch.platform"].patch_decode_bench_connector = bench

    class BaseDraft(torch.nn.Module):
        def _build_context_kv_buffers(self, layers_attn, has_bias):
            pass

    name = "vllm_ascend.models.qwen3_dspark"
    model = types.ModuleType(name)
    model.__dict__.update(
        torch=torch,
        torch_npu=types.SimpleNamespace(get_npu_format=MagicMock(), npu_format_cast=MagicMock()),
        VllmConfig=object,
        Qwen3DSparkModel=BaseDraft,
        Qwen3DSparkForCausalLM=torch.nn.Module,
        ACL_FORMAT_FRACTAL_ND=2,
        ACL_FORMAT_FRACTAL_NZ=29,
        AscendDeviceType=utils.AscendDeviceType,
        get_ascend_device_type=lambda: "A5",
    )
    selected(
        ROOT / "vllm_ascend/models/qwen3_dspark.py",
        ["AscendQwen3DSparkModel", "AscendQwen3DSparkForCausalLM"],
        model.__dict__,
    )
    sys.modules[name] = model
    sys.modules["vllm_ascend.models"].qwen3_dspark = model

    # Exercise the released factory body while mocking coordinator construction.
    # Allocator admission itself remains covered by the Core-integrated UTs.
    name = "vllm_ascend.patch.platform.patch_kv_cache_coordinator"
    coordinator = types.ModuleType(name)
    coordinator.__dict__.update(
        AscendHybridKVCacheCoordinator=MagicMock(),
        _orig_get_kv_cache_coordinator=MagicMock(),
        KVCacheGroupRole=types.SimpleNamespace(HISPARSE_SOURCE="hisparse_source"),
        UniformTypeKVCacheSpecs=type("UniformTypeKVCacheSpecs", (), {}),
    )
    selected(
        ROOT / "vllm_ascend/core/kv_cache_interface.py",
        ["is_prefix_cacheable"],
        coordinator.__dict__,
    )
    selected(
        ROOT / "vllm_ascend/patch/platform/patch_kv_cache_coordinator.py",
        [
            "_select_kv_token_budget",
            "_is_deepseek_v4_kv_cache_spec",
            "_is_deepseek_v4_kv_cache_config",
            "get_kv_cache_coordinator",
        ],
        coordinator.__dict__,
    )
    sys.modules[name] = coordinator
    sys.modules["vllm_ascend.patch.platform"].patch_kv_cache_coordinator = coordinator

    # Exercise the actual upstream dataclass definitions, without importing the engine.
    from dataclasses import dataclass, field
    from functools import cached_property

    package("vllm", args.vllm_source / "vllm")
    package("vllm.v1", args.vllm_source / "vllm")
    name = "vllm.v1.kv_cache_interface"
    interface = types.ModuleType(name)
    interface.__dict__.update(dataclass=dataclass, field=field, cached_property=cached_property)
    sys.modules[name] = interface
    sys.modules["vllm.v1"].kv_cache_interface = interface
    selected(args.vllm_source / "vllm/v1/kv_cache_interface.py", ["KVCacheTensor", "KVCacheConfig"], interface.__dict__)
    name = "vllm_ascend.core.independent_block_pools"
    metadata = types.ModuleType(name)
    metadata.__dict__.update(
        dataclass=dataclass, field=field, KVCacheTensor=interface.KVCacheTensor, KVCacheConfig=interface.KVCacheConfig
    )
    sys.modules[name] = metadata
    selected(
        ROOT / "vllm_ascend/core/independent_block_pools.py",
        ["IndependentKVCacheTensor", "IndependentKVCacheConfig"],
        metadata.__dict__,
    )

    from vllm_ascend.core.cache_pool_planning import rewrite_fixed_pool_planning

    original = (args.vllm_source / "vllm/v1/core/kv_cache_planning.py").read_text(encoding="utf-8")
    node = next(
        n for n in ast.parse(original).body if isinstance(n, ast.FunctionDef) and n.name == "get_kv_cache_configs"
    )
    rewritten = rewrite_fixed_pool_planning(ast.get_source_segment(original, node))
    compile(rewritten, "<vllm-0.34-planner-contract>", "exec", flags=__future__.annotations.compiler_flag)
    print("Unmodified vLLM v0.34.0 planner source contract: accepted; torch:", torch.__version__)

    paths = ["tests/ut/core/test_decode_bench_paged_tuples.py"]
    if not args.baseline:
        paths += [
            "tests/ut/core/test_independent_cache_planning.py",
            "tests/ut/core/test_hybrid_cache_recovery.py",
            "tests/ut/core/test_independent_cache_metadata.py",
            "tests/ut/core/test_independent_cache_factory.py",
            "tests/ut/spec_decode/test_dspark_context_weight_format.py",
        ]
    return pytest.main(["--noconftest", "-q", "--tb=short", "-o", "addopts=", *paths])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--vllm-source", type=Path, required=True)
    parser.add_argument("--baseline", action="store_true")
    raise SystemExit(main(parser.parse_args()))
