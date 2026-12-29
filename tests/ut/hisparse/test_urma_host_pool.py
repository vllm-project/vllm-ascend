# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""CPU tests for opt-in URMA initialization and Core's private pool."""

import ctypes
import sys
from inspect import unwrap
from types import SimpleNamespace as NS
from unittest.mock import Mock, call

import pytest
import torch
from vllm import config
from vllm.config.compilation import CUDAGraphMode
from vllm.v1.hisparse import backend as core_backend
from vllm.v1.hisparse import runtime

from vllm_ascend.hisparse import host_pool, urma_group, urma_prefetch
from vllm_ascend.hisparse.backend import AscendHiSparseBackend


@pytest.fixture
def local_pool(monkeypatch):
    cfg = NS(
        attention_config=NS(hisparse_config=NS()),
        model_config=NS(enforce_eager=False),
        compilation_config=NS(cudagraph_mode=CUDAGraphMode.FULL_DECODE_ONLY),
        kv_transfer_config=NS(
            kv_connector="HiSparseConnector",
            kv_role="kv_both",
            kv_connector_extra_config={"host_pool_gib": 1, "enable_hisparse_urma_prefetch": True},
        ),
    )
    # Reinstall in isolation even if another test has already run install().
    monkeypatch.setattr(runtime.HiSparseHostPool, "allocate", unwrap(runtime.HiSparseHostPool.allocate))
    monkeypatch.setattr(runtime, "allocate_pinned_host_pool", unwrap(runtime.allocate_pinned_host_pool))
    monkeypatch.setattr(core_backend, "get_hisparse_backend", AscendHiSparseBackend)
    monkeypatch.setattr(config, "get_current_vllm_config_or_none", lambda: cfg)
    # Isolate the cached validation while the worker capabilities are mocked.
    monkeypatch.setattr(urma_group, "_validate_urma_prefetch", unwrap(urma_group._validate_urma_prefetch))
    monkeypatch.setattr(urma_group, "_urma_runtime_error", lambda: None)
    monkeypatch.setattr(urma_prefetch, "_device_builder", Mock())
    monkeypatch.setattr(host_pool, "triton", NS(cdiv=lambda x, y: (x + y - 1) // y))
    monkeypatch.setattr(torch, "npu", NS(current_device=lambda: 0), raising=False)
    arena = Mock()
    arena.initialize.return_value = 0
    arena.free.return_value = 0
    arena.uninitialize.return_value = None
    arena.malloc.return_value = 4096
    arena.get_dva.return_value = 0
    offload = NS(Offload=lambda: arena, OffloadConfig=NS, Scene=NS(SHARED=2), Executor=NS(AICPU=1))
    monkeypatch.setitem(sys.modules, "memfabric_hybrid", NS(offload=offload))
    monkeypatch.setattr("vllm.utils.network_utils.get_open_port", lambda: 19200)
    monkeypatch.setattr(host_pool, "_pd_urma_owners", [])
    check = Mock()
    monkeypatch.setattr(runtime, "check_hisparse_host_memory", check)
    raw = torch.empty(64, dtype=torch.int8)
    raw._hisparse_registration = NS(tensor=raw, _urma_pool=None)
    mapped = Mock(return_value=raw)
    monkeypatch.setattr(host_pool, "allocate_mapped_host", mapped)
    host_pool.install()
    pool = runtime.HiSparseHostPool(cfg, NS(hisparse_shared_host_pool=False))
    return pool, arena, check, mapped


@pytest.mark.parametrize("extra", [{}, {"enable_hisparse_urma_prefetch": False}])
def test_collocated_default_and_disabled_use_private_pool_without_probe(local_pool, monkeypatch, extra):
    pool, arena, check, mapped = local_pool
    pool.vllm_config.kv_transfer_config.kv_connector_extra_config = {"host_pool_gib": 1, **extra}
    probe = Mock(return_value=None)
    monkeypatch.setattr(urma_group, "_urma_runtime_error", probe)
    payload = pool.allocate(31)
    assert payload.numel() == 31
    assert pool.allocate(31) is payload
    assert pool.registered._hisparse_registration._urma_pool is None
    probe.assert_not_called()
    arena.initialize.assert_not_called()
    check.assert_called_once_with(31)
    mapped.assert_called_once_with((31,), torch.int8, memfabric=False)


def test_missing_graph_mode_rejects_urma_before_probe(local_pool, monkeypatch):
    pool, arena, check, mapped = local_pool
    pool.vllm_config.compilation_config.cudagraph_mode = None
    probe = Mock(return_value=None)
    monkeypatch.setattr(urma_group, "_urma_runtime_error", probe)
    with pytest.raises(ValueError, match="FULL"):
        pool.allocate(31)
    probe.assert_not_called()
    arena.initialize.assert_not_called()
    check.assert_not_called()
    mapped.assert_not_called()


def test_rounded_capacity_failure_does_not_retry_private_pool(local_pool):
    pool, arena, check, mapped = local_pool
    size = 32 << 30
    check.side_effect = ValueError("rounded size exceeds RAM")
    with pytest.raises(ValueError, match="rounded size exceeds RAM"):
        pool.allocate(size)
    check.assert_called_once_with(33 << 30)
    arena.initialize.assert_not_called()
    mapped.assert_not_called()
    assert pool.backing is None and pool.registered is None and not pool.pinned


def test_collocated_link_failure_does_not_retry_private_pool(local_pool):
    pool, arena, _, mapped = local_pool
    arena.initialize.return_value = -1
    with pytest.raises(RuntimeError, match="Could not initialize the AICPU KV pool: -1"):
        pool.allocate(31)
    arena.malloc.assert_not_called()
    arena.uninitialize.assert_not_called()
    mapped.assert_not_called()
    assert pool.backing is None and pool.registered is None and not pool.pinned


def test_sdk_error_releases_local_resources_without_retry(local_pool):
    pool, arena, check, mapped = local_pool
    arena.get_dva.side_effect = AttributeError("incompatible SDK")
    trace = Mock()
    trace.attach_mock(arena.free, "free")
    trace.attach_mock(arena.uninitialize, "uninitialize")
    with pytest.raises(AttributeError, match="incompatible SDK"):
        pool.allocate(31)
    check.assert_called_once_with(1 << 30)
    assert trace.mock_calls == [call.free(4096), call.uninitialize()]
    mapped.assert_not_called()


@pytest.mark.parametrize("method", ["uninitialize", "free", "sparse_copy", "get_dva"])
def test_missing_sdk_hook_skips_local_initialization(local_pool, method):
    pool, arena, check, mapped = local_pool
    delattr(arena, method)
    with pytest.raises(AttributeError, match=method):
        pool.allocate(31)
    arena.initialize.assert_not_called()
    check.assert_not_called()
    mapped.assert_not_called()


def test_invalid_request_does_not_fall_back(local_pool):
    pool, arena, check, mapped = local_pool
    with pytest.raises(ValueError, match="must be positive"):
        pool.allocate(0)
    check.assert_not_called()
    arena.initialize.assert_not_called()
    mapped.assert_not_called()


@pytest.mark.parametrize("tp", [1, 8])
def test_collocated_uses_one_shared_arena_per_worker(local_pool, monkeypatch, tp):
    pool, arena, _, mapped = local_pool
    pool.vllm_config.parallel_config = NS(tensor_parallel_size=tp)
    storage = ctypes.create_string_buffer(4 * host_pool.mmap.PAGESIZE)
    arena.malloc.return_value = ctypes.addressof(storage)
    arena.get_dva.side_effect = lambda ptr: ptr + 8192
    monkeypatch.setattr(
        host_pool,
        "torch",
        NS(npu=torch.npu, int8=torch.int8, frombuffer=torch.frombuffer, device=lambda *_: NS(type="npu")),
    )
    source = pool.allocate(31)
    cfg = arena.initialize.call_args.args[0]
    assert (cfg.scene, cfg.executor, cfg.world_size, cfg.rank_id) == (2, 1, 1, 0)
    assert cfg.store_url == "tcp://127.0.0.1:19200"
    registration = pool.registered._hisparse_registration
    assert registration.device_ptr == source.data_ptr() + 8192
    assert registration._urma_pool.arena is arena
    assert host_pool._pd_urma_owners == []
    arena.host_register.assert_not_called()
    arena.host_get_device_pointer.assert_not_called()
    mapped.assert_not_called()
    registration.close()
    arena.free.assert_called_once_with(ctypes.addressof(storage))
    arena.uninitialize.assert_called_once()


def test_pd_shared_missing_dva_skips_initialization(local_pool):
    _, arena, _, _ = local_pool
    del arena.get_dva
    with pytest.raises(AttributeError, match="get_dva"):
        host_pool.AscendHiSparseOffloadManager(31, shared=False, singleton_urma=True)
    arena.initialize.assert_not_called()
    assert host_pool._pd_urma_owners == []


def test_pd_shared_sdk_type_error_propagates(local_pool):
    _, arena, _, _ = local_pool
    arena.initialize.side_effect = TypeError("incompatible OffloadConfig")
    with pytest.raises(TypeError, match="incompatible OffloadConfig"):
        host_pool.AscendHiSparseOffloadManager(31, shared=False, singleton_urma=True)
    arena.initialize.assert_called_once()
    arena.free.assert_not_called()
    assert host_pool._pd_urma_owners == []


def test_pd_shared_urma_rejects_replacing_registered_owner(monkeypatch):
    monkeypatch.setattr(host_pool, "_pd_urma_owners", [(object(), object())])
    with pytest.raises(RuntimeError, match="Restart the D worker"):
        host_pool.AscendHiSparseOffloadManager(31, shared=False, singleton_urma=True)


@pytest.mark.parametrize("failure_mode", ["malloc_zero", "dva_zero", "dva_negative", "dva_noncontiguous"])
def test_pd_failed_urma_pool_cleans_up_without_creating_mte(local_pool, monkeypatch, failure_mode):
    _, arena, _, _ = local_pool
    if failure_mode == "malloc_zero":
        arena.malloc.return_value = 0
    elif failure_mode == "dva_zero":
        arena.get_dva.return_value = 0
    elif failure_mode == "dva_negative":
        arena.get_dva.return_value = -5
    else:
        arena.get_dva.side_effect = lambda addr: 0x20000

    mte = Mock()
    monkeypatch.setattr(host_pool, "MemFabricSharedHostRegion", mte)

    trace = Mock()
    trace.attach_mock(arena.free, "free")
    trace.attach_mock(arena.uninitialize, "uninitialize")
    error = MemoryError if failure_mode == "malloc_zero" else RuntimeError
    with pytest.raises(error, match="Could not allocate|contiguous AIV mapping"):
        host_pool.AscendHiSparseOffloadManager(31, shared=False, singleton_urma=True)
    assert host_pool._pd_urma_owners == []
    mte.assert_not_called()
    expected_calls = [call.uninitialize()] if failure_mode == "malloc_zero" else [call.free(4096), call.uninitialize()]
    assert trace.mock_calls == expected_calls


@pytest.mark.parametrize("failure", ["exception", "status"])
def test_pd_does_not_swallow_cleanup_failure(local_pool, monkeypatch, failure):
    _, arena, _, _ = local_pool
    arena.get_dva.return_value = 0
    if failure == "exception":
        arena.free.side_effect = RuntimeError("free failed")
    else:
        arena.free.return_value = -1
    mte = Mock(side_effect=AssertionError("must not create MTE after a cleanup failure"))
    monkeypatch.setattr(host_pool, "MemFabricSharedHostRegion", mte)
    with pytest.raises(host_pool._UrmaCleanupError, match="cleanup failed"):
        host_pool.AscendHiSparseOffloadManager(31, shared=False, singleton_urma=True)
    arena.uninitialize.assert_called_once_with()
    mte.assert_not_called()
    assert host_pool._pd_urma_owners == []


def test_collocated_rejects_urma_when_profiled_zero_groups(local_pool):
    pool, arena, check, mapped = local_pool
    runtime_stub = NS()
    group = NS(leader=runtime_stub, _ascend_urma_profiled=True, _ascend_urma_bank=None)
    runtime_stub.index_group = group
    pool.vllm_config.compilation_config.static_forward_context = {"0": NS(hisparse_cache=NS(runtime=runtime_stub))}
    with pytest.raises(RuntimeError, match="URMA-ready"):
        pool.allocate(31)
    arena.initialize.assert_not_called()
    check.assert_not_called()
    mapped.assert_not_called()
