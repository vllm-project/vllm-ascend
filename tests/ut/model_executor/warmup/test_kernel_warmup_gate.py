# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Test warmup backend selection without loading optional compiler modules."""

import builtins
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock

import pytest

ROOT = Path(__file__).resolve().parents[4]


@pytest.mark.parametrize("triton_supported", [False, True])
@pytest.mark.parametrize("tilelang_available", [False, True])
@pytest.mark.parametrize("enabled", [False, True])
def test_warmup_filters_backends_independently(triton_supported, tilelang_available, enabled):
    class TritonKernel:
        pass

    class TileLangKernel:
        pass

    triton, tilelang, foreign = TritonKernel(), TileLangKernel(), object()

    class Registry:
        def __init__(self):
            self._registrations: dict[object, list] = {triton: [], tilelang: [], foreign: []}
            self.warmup = Mock()

        def __len__(self):
            return len(self._registrations)

        def activate(self):
            return nullcontext()

    imported = []

    def guarded_import(name, *args, **kwargs):
        if name == "vllm.logger":
            return SimpleNamespace(logger=Mock())
        if name == "vllm_ascend.utils":
            return SimpleNamespace(supports_triton=lambda: triton_supported)
        if name == "vllm_ascend.ops.tilelang":
            return SimpleNamespace(HAS_TILELANG=tilelang_available)
        if name == "vllm_ascend.attention.indexer":
            assert enabled and triton_supported
            return SimpleNamespace(AscendSFAIndexerBackend=type("Indexer", (), {}))
        if name.startswith("vllm_ascend.ops.triton"):
            assert enabled and triton_supported, f"Unavailable Triton backend imported {name}"
            imported.append(name)
            return SimpleNamespace(AscendTritonJitKernel=TritonKernel)
        if name.startswith("vllm_ascend.ops.tilelang."):
            assert enabled and tilelang_available, f"Unavailable TileLang backend imported {name}"
            imported.append(name)
            return SimpleNamespace(AscendTileLangJitKernel=TileLangKernel)
        return builtins.__import__(name, *args, **kwargs)

    namespace: dict[str, Any] = {"__builtins__": {**vars(builtins), "__import__": guarded_import}}
    path = ROOT / "vllm_ascend/model_executor/warmup/kernel_warmup.py"
    exec(compile(path.read_text(), str(path), "exec"), namespace)
    register_dcp, register_dspark = Mock(), Mock(return_value=0)
    namespace["_register_dcp_warmup"] = register_dcp
    namespace["_register_dspark_swa_indices_warmup"] = register_dspark
    registry = Registry()
    worker = SimpleNamespace(
        vllm_config=SimpleNamespace(
            kernel_config=SimpleNamespace(enable_jit_warmup=enabled),
            compilation_config=SimpleNamespace(static_forward_context={}),
        ),
        model_runner=SimpleNamespace(jit_warmup_registry=registry),
    )
    namespace["kernel_warmup"](worker)

    expected = (
        [triton, tilelang, foreign]
        if not enabled
        else [kernel for kernel, available in ((triton, triton_supported), (tilelang, tilelang_available)) if available]
    )
    assert list(registry._registrations) == expected
    assert registry.warmup.call_count == int(enabled and bool(expected))
    assert register_dcp.call_count == register_dspark.call_count == int(enabled and triton_supported)
    assert len(imported) == (int(triton_supported) + int(tilelang_available) if enabled else 0)
