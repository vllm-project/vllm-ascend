# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
from __future__ import annotations

import importlib.util
import sys
import types
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import MagicMock

import pytest


def _load_camem_module():
    repo_root = Path(__file__).resolve().parents[3]
    target = repo_root / "vllm_ascend" / "device_allocator" / "camem.py"

    stubs: dict[str, types.ModuleType] = {}

    def _pkg(name: str) -> types.ModuleType:
        mod = types.ModuleType(name)
        mod.__path__ = []  # type: ignore[attr-defined]
        stubs[name] = mod
        return mod

    for name in (
        "torch",
        "acl",
        "acl.rt",
        "vllm",
        "vllm.device_allocator",
        "vllm.device_allocator.cumem",
        "vllm.logger",
        "vllm.utils",
        "vllm.utils.system_utils",
        "vllm_ascend",
        "vllm_ascend.vllm_ascend_C",
    ):
        _pkg(name)

    class _FakeCuMemAllocator:
        def __init__(self) -> None:
            self.pointer_to_data: dict[int, object] = {}
            self.allocator_and_pools: dict[str, list[object]] = {}

        def _trim(self, pool: object) -> None:
            pass

    torch_mod = stubs["torch"]
    torch_mod.Tensor = object  # type: ignore[attr-defined]
    torch_mod.npu = types.SimpleNamespace(  # type: ignore[attr-defined]
        memory=types.SimpleNamespace(NPUPluggableAllocator=object)
    )
    stubs["acl.rt"].memcpy = MagicMock(return_value=0)  # type: ignore[attr-defined]
    stubs["vllm.device_allocator"].AllocationData = object  # type: ignore[attr-defined]
    stubs["vllm.device_allocator"].HandleType = tuple  # type: ignore[attr-defined]
    stubs["vllm.device_allocator.cumem"].CuMemAllocator = _FakeCuMemAllocator  # type: ignore[attr-defined]
    stubs["vllm.logger"].logger = MagicMock()  # type: ignore[attr-defined]
    stubs["vllm.utils.system_utils"].find_loaded_library = lambda name: f"lib{name}.so"  # type: ignore[attr-defined]
    stubs["vllm_ascend.vllm_ascend_C"].init_module = MagicMock()  # type: ignore[attr-defined]
    stubs["vllm_ascend.vllm_ascend_C"].python_create_and_map = MagicMock()  # type: ignore[attr-defined]
    stubs["vllm_ascend.vllm_ascend_C"].python_unmap_and_release = MagicMock()  # type: ignore[attr-defined]

    saved = {k: sys.modules.get(k) for k in stubs}
    try:
        sys.modules.update(stubs)
        spec = importlib.util.spec_from_file_location("_test_camem_mod", target)
        assert spec is not None and spec.loader is not None
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod
    finally:
        for k, prev in saved.items():
            if prev is None:
                sys.modules.pop(k, None)
            else:
                sys.modules[k] = prev


def test_copy_raises_on_nonzero_acl_memcpy_error():
    mod = _load_camem_module()
    allocator = mod.CaMemAllocator()
    allocator.pointer_to_data[0x1000] = object()

    mod.memcpy = MagicMock(return_value=507001)
    with pytest.raises(RuntimeError, match=r"D2H.*507001"):
        allocator._copy(0x1000, 0x2000, 4096)

    mod.memcpy = MagicMock(return_value=507002)
    with pytest.raises(RuntimeError, match=r"H2D.*507002"):
        allocator._copy(0x3000, 0x1000, 4096)

    mod.memcpy = MagicMock(return_value=0)
    allocator._copy(0x1000, 0x2000, 4096)


def test_use_memory_pool_trims_pool_when_body_raises():
    mod = _load_camem_module()
    allocator = mod.CaMemAllocator()
    trimmed: list[object] = []
    fake_pool = object()
    fake_alloc = object()

    @contextmanager
    def _fake_ctx():
        yield fake_pool, fake_alloc

    allocator._use_memory_pool_with_allocator = _fake_ctx
    allocator._trim = lambda pool: trimmed.append(pool)

    with pytest.raises(ValueError, match="boom"), allocator.use_memory_pool("weights"):
        raise ValueError("boom")

    assert trimmed == [fake_pool]
    assert allocator.current_tag == mod.CaMemAllocator.default_tag
