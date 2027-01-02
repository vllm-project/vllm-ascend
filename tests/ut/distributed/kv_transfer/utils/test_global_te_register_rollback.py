# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
from __future__ import annotations

import importlib.util
import sys
import types
from pathlib import Path
from unittest.mock import MagicMock

import pytest


def _load_global_te_module():
    repo_root = Path(__file__).resolve().parents[5]
    target = repo_root / "vllm_ascend" / "distributed" / "kv_transfer" / "utils" / "mooncake_transfer_engine.py"

    stubs: dict[str, types.ModuleType] = {}

    def _pkg(name: str) -> types.ModuleType:
        mod = types.ModuleType(name)
        mod.__path__ = []  # type: ignore[attr-defined]
        stubs[name] = mod
        return mod

    for name in (
        "numpy",
        "numpy.typing",
        "vllm",
        "vllm.logger",
        "vllm_ascend",
        "vllm_ascend.distributed",
        "vllm_ascend.distributed.kv_transfer",
        "vllm_ascend.distributed.kv_transfer.utils",
        "vllm_ascend.distributed.kv_transfer.utils.utils",
    ):
        _pkg(name)

    stubs["numpy"].uint64 = int  # type: ignore[attr-defined]
    stubs["numpy.typing"].NDArray = object  # type: ignore[attr-defined]
    stubs["vllm.logger"].logger = MagicMock()  # type: ignore[attr-defined]
    stubs["vllm_ascend.distributed.kv_transfer.utils.utils"].validate_uint64_transfer_columns = (  # type: ignore[attr-defined]
        lambda *a, **kw: 0
    )

    saved = {k: sys.modules.get(k) for k in stubs}
    try:
        sys.modules.update(stubs)
        spec = importlib.util.spec_from_file_location("_test_global_te_mod", target)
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


def test_register_buffer_rolls_back_partial_registrations_on_failure():
    mod = _load_global_te_module()
    te = mod.GlobalTE()

    registered: list[int] = []
    unregistered: list[int] = []

    class _FakeEngine:
        def register_memory(self, ptr: int, size: int) -> int:
            if ptr == 0x3000:
                return -1
            registered.append(ptr)
            return 0

        def unregister_memory(self, ptr: int) -> int:
            unregistered.append(ptr)
            return 0

    te.transfer_engine = _FakeEngine()

    with pytest.raises(RuntimeError, match="Mooncake memory registration failed"):
        te.register_buffer([0x1000, 0x2000, 0x3000], [4096, 4096, 4096])

    assert registered == [0x1000, 0x2000]
    assert unregistered == [0x2000, 0x1000]
    assert te.registered_buffers == []


def test_register_buffer_rejects_mismatched_ptrs_and_sizes():
    mod = _load_global_te_module()
    te = mod.GlobalTE()
    te.transfer_engine = MagicMock()

    with pytest.raises(ValueError, match="Mismatched"):
        te.register_buffer([0x1000, 0x2000], [4096])

    te.transfer_engine.register_memory.assert_not_called()
