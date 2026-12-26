# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
from __future__ import annotations

import importlib.util
import sys
import types
from enum import Enum
from pathlib import Path
from unittest.mock import MagicMock

import pytest


def _load_memcache_backend_module():
    repo_root = Path(__file__).resolve().parents[4]
    target = (
        repo_root
        / "vllm_ascend"
        / "distributed"
        / "kv_transfer"
        / "kv_pool"
        / "ascend_store"
        / "backend"
        / "memcache_backend.py"
    )

    stubs: dict[str, types.ModuleType] = {}

    def _pkg(name: str) -> types.ModuleType:
        mod = types.ModuleType(name)
        mod.__path__ = []  # type: ignore[attr-defined]
        stubs[name] = mod
        return mod

    try:
        import regex  # noqa: F401
    except ImportError:
        import re as _re

        stubs["regex"] = _re  # type: ignore[assignment]

    try:
        import torch  # noqa: F401
    except ImportError:
        _pkg("torch")

    for name in (
        "vllm",
        "vllm.config",
        "vllm.logger",
        "vllm_ascend",
        "vllm_ascend.distributed",
        "vllm_ascend.distributed.kv_transfer",
        "vllm_ascend.distributed.kv_transfer.kv_pool",
        "vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store",
        "vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.backend",
        "vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.backend.base",
        "vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.backend.layerwise_keys",
        "vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.buffer",
        "vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.metadata",
    ):
        _pkg(name)

    class _MemoryLocation(Enum):
        DEVICE = "device"
        HOST = "host"

    class _BufferDescriptor:
        def __init__(self, ptr: int, size: int, memory_location: _MemoryLocation) -> None:
            self.ptr = ptr
            self.size = size
            self.memory_location = memory_location

    def _buffer_arrays(buffers):
        return [b.ptr for b in buffers], [b.size for b in buffers]

    stubs["vllm.config"].ParallelConfig = object  # type: ignore[attr-defined]
    stubs["vllm.logger"].logger = MagicMock()  # type: ignore[attr-defined]
    base_mod = stubs["vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.backend.base"]
    base_mod.QOS_DEFAULT = 0  # type: ignore[attr-defined]
    base_mod.QOS_VALUE_MAX = 7  # type: ignore[attr-defined]
    base_mod.QOS_VALUE_MIN = 0  # type: ignore[attr-defined]
    base_mod.QOS_WARNING_THRESHOLD = 5  # type: ignore[attr-defined]
    base_mod.Backend = object  # type: ignore[attr-defined]
    base_mod.BatchResultShapeError = RuntimeError  # type: ignore[attr-defined]
    base_mod.get_scheduler_device_id = lambda *a, **kw: 0  # type: ignore[attr-defined]
    base_mod.parse_qos_from_extra_config = lambda *a, **kw: 0  # type: ignore[attr-defined]
    base_mod.require_aligned_batch_results = lambda name, keys, res: res  # type: ignore[attr-defined]

    lw_mod = stubs["vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.backend.layerwise_keys"]
    lw_mod.LayerwiseKeyBuilder = object  # type: ignore[attr-defined]
    lw_mod.layerwise_cp_layout_digest = lambda *a, **kw: "digest"  # type: ignore[attr-defined]

    buf_mod = stubs["vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.buffer"]
    buf_mod.BufferDescriptor = _BufferDescriptor  # type: ignore[attr-defined]
    buf_mod.MemoryLocation = _MemoryLocation  # type: ignore[attr-defined]
    buf_mod.buffer_arrays = _buffer_arrays  # type: ignore[attr-defined]

    meta_mod = stubs["vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.metadata"]
    meta_mod.get_sharded_mamba_group_ids = lambda *a, **kw: set()  # type: ignore[attr-defined]
    meta_mod.infer_group_block_sizes = lambda *a, **kw: []  # type: ignore[attr-defined]

    saved = {k: sys.modules.get(k) for k in stubs}
    try:
        sys.modules.update(stubs)
        spec = importlib.util.spec_from_file_location("_test_memcache_backend", target)
        assert spec is not None and spec.loader is not None
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod, _BufferDescriptor, _MemoryLocation
    finally:
        for k, prev in saved.items():
            if prev is None:
                sys.modules.pop(k, None)
            else:
                sys.modules[k] = prev


def _make_uninitialized_backend(mod):
    backend = object.__new__(mod.MemcacheBackend)
    backend._store_initialized = False
    backend._pending_buffers = None
    backend._checked_buffer_sizes = {}
    backend.store = MagicMock()
    backend.store.register_buffer.return_value = 0
    backend.store.unregister_buffer.return_value = 0
    return backend


def test_multiple_register_buffer_calls_before_lazy_init_are_all_registered():
    mod, desc_cls, loc_cls = _load_memcache_backend_module()
    backend = _make_uninitialized_backend(mod)

    # First call registers device KV-cache buffers, second call registers host pool buffers.
    backend.register_buffer([desc_cls(0x1000, 4096, loc_cls.DEVICE)])
    backend.register_buffer([desc_cls(0x2000, 8192, loc_cls.HOST)])

    backend._store_initialized = True
    backend._register_buffers_if_needed()

    assert backend._pending_buffers is None
    assert backend.store.register_buffer.call_args_list == [
        ((0x1000, 4096), {}),
        ((0x2000, 8192), {}),
    ]
    assert backend._checked_buffer_sizes == {0x2000: 8192}


def test_host_batch_failure_rolls_back_only_checked_registrations_and_clears_pending():
    mod, desc_cls, loc_cls = _load_memcache_backend_module()
    backend = _make_uninitialized_backend(mod)
    backend.store.register_buffer.side_effect = [0, 0, -1]

    backend.register_buffer([desc_cls(0x1000, 4096, loc_cls.DEVICE)])
    backend.register_buffer([desc_cls(0x2000, 8192, loc_cls.HOST), desc_cls(0x3000, 8192, loc_cls.HOST)])

    backend._store_initialized = True
    with pytest.raises(RuntimeError, match="HiSparse MemCache buffer registration failed"):
        backend._register_buffers_if_needed()

    assert backend._pending_buffers is None
    backend.store.unregister_buffer.assert_called_once_with(0x2000, 8192)
    assert backend._checked_buffer_sizes == {}
