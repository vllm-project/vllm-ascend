# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""CPU tests for rank-local URMA initialization and Core's private pool fallback."""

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
        kv_transfer_config=None,
    )
    # Reinstall in isolation even if another test has already run install().
    monkeypatch.setattr(runtime.HiSparseHostPool, "allocate", unwrap(runtime.HiSparseHostPool.allocate))
    monkeypatch.setattr(runtime, "allocate_pinned_host_pool", unwrap(runtime.allocate_pinned_host_pool))
    monkeypatch.setattr(core_backend, "get_hisparse_backend", AscendHiSparseBackend)
    monkeypatch.setattr(config, "get_current_vllm_config_or_none", lambda: cfg)
    # Isolate the cached mode while the worker capabilities are mocked.
    monkeypatch.setattr(urma_group, "_select_prefetch_mode", unwrap(urma_group._select_prefetch_mode))
    monkeypatch.setattr(urma_group, "_aicpu_runtime_error", lambda **kwargs: None)
    monkeypatch.setattr(urma_prefetch, "_device_builder", Mock())
    monkeypatch.setattr(host_pool, "triton", NS(cdiv=lambda x, y: (x + y - 1) // y))
    monkeypatch.setattr(torch, "npu", NS(current_device=lambda: 0), raising=False)
    arena = Mock()
    arena.initialize.return_value = 0
    arena.free.return_value = 0
    arena.uninitialize.return_value = None
    arena.malloc.return_value = 4096
    arena.get_dva.return_value = 0
    offload = NS(Offload=lambda: arena, OffloadConfig=NS, Scene=NS(SHARED=2, LOCAL=3), Executor=NS(AICPU=1))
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


def test_missing_graph_mode_skips_probe_and_urma(local_pool, monkeypatch):
    pool, arena, check, mapped = local_pool
    pool.vllm_config.compilation_config.cudagraph_mode = None
    probe = Mock(return_value=True)
    monkeypatch.setattr(urma_group, "_aicpu_runtime_error", probe)
    assert pool.allocate(31).numel() == 31
    probe.assert_not_called()
    arena.initialize.assert_not_called()
    check.assert_called_once_with(31)
    mapped.assert_called_once_with((31,), torch.int8, memfabric=False)


def test_rounded_capacity_rejected_but_original_size_fits(local_pool):
    pool, arena, check, mapped = local_pool
    check.side_effect = [ValueError("rounded size exceeds RAM"), None]
    payload = pool.allocate(31)
    assert check.call_args_list == [call(1 << 30), call(31)]
    arena.initialize.assert_not_called()
    assert pool.allocate(31) is payload
    mapped.assert_called_once_with((31,), torch.int8, memfabric=False)
    assert payload.numel() == 31
    assert pool.registered._hisparse_registration._urma_pool is None


def test_original_capacity_failure_propagates(local_pool):
    pool, arena, check, mapped = local_pool
    size = 32 << 30
    check.side_effect = [ValueError("rounded size exceeds RAM"), ValueError("original size exceeds RAM")]
    with pytest.raises(ValueError, match="original size exceeds RAM"):
        pool.allocate(size)
    assert check.call_args_list == [call(33 << 30), call(size)]
    arena.initialize.assert_not_called()
    mapped.assert_not_called()
    assert pool.backing is None and pool.registered is None and not pool.pinned


def test_sdk_error_releases_local_resources_before_retry(local_pool):
    pool, arena, check, mapped = local_pool
    arena.get_dva.side_effect = AttributeError("incompatible SDK")
    trace = Mock()
    trace.attach_mock(arena.free, "free")
    trace.attach_mock(arena.uninitialize, "uninitialize")
    trace.attach_mock(mapped, "mapped")
    assert pool.allocate(31).numel() == 31
    assert check.call_args_list == [call(1 << 30), call(31)]
    assert trace.mock_calls == [call.free(4096), call.uninitialize(), call.mapped((31,), torch.int8, memfabric=False)]


@pytest.mark.parametrize("method", ["uninitialize", "free", "sparse_copy", "get_dva"])
def test_missing_sdk_hook_skips_local_initialization(local_pool, method):
    pool, arena, check, mapped = local_pool
    delattr(arena, method)
    assert pool.allocate(31).numel() == 31
    arena.initialize.assert_not_called()
    check.assert_called_once_with(31)
    mapped.assert_called_once_with((31,), torch.int8, memfabric=False)


def test_invalid_request_does_not_fall_back(local_pool):
    pool, arena, check, mapped = local_pool
    with pytest.raises(ValueError, match="must be positive"):
        pool.allocate(0)
    check.assert_not_called()
    arena.initialize.assert_not_called()
    mapped.assert_not_called()


@pytest.mark.parametrize("tp", [1, 8])
@pytest.mark.parametrize("sdma", [False, True])
def test_collocated_uses_one_arena_per_worker(local_pool, monkeypatch, tp, sdma):
    pool, arena, _, mapped = local_pool
    pool.vllm_config.parallel_config = NS(
        tensor_parallel_size=tp,
        data_parallel_size=8,
        data_parallel_rank=5,
        pipeline_parallel_size=1,
        prefill_context_parallel_size=1,
        decode_context_parallel_size=1,
    )
    monkeypatch.setattr(torch.npu, "current_device", lambda: tp - 1)
    if sdma:
        pool.vllm_config.kv_transfer_config = NS(
            kv_connector="HiSparseConnector", kv_connector_extra_config={"hisparse_sdma_prefetch": True}
        )
        rt = NS()
        rt.index_group = NS(leader=rt, _ascend_urma_profiled=True, _ascend_urma_bank=object())
        pool.vllm_config.compilation_config.static_forward_context = {"0": NS(hisparse_cache=NS(runtime=rt))}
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
    assert cfg.device_id == tp - 1
    if sdma:
        assert (cfg.scene, cfg.executor, cfg.flags) == (3, 1, 0)
        assert not hasattr(cfg, "store_url")
    else:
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


@pytest.mark.parametrize(
    ("shared", "error", "message"), [(True, ValueError, "private Host pool"), (False, RuntimeError, "profiled")]
)
def test_sdma_rejects_shared_or_unprofiled_pool_before_allocation(local_pool, shared, error, message):
    pool, arena, check, mapped = local_pool
    pool.kv_cache_config.hisparse_shared_host_pool = shared
    pool.vllm_config.parallel_config = NS(
        tensor_parallel_size=8,
        pipeline_parallel_size=1,
        prefill_context_parallel_size=1,
        decode_context_parallel_size=1,
    )
    pool.vllm_config.kv_transfer_config = NS(
        kv_connector="HiSparseConnector", kv_connector_extra_config={"hisparse_sdma_prefetch": True}
    )
    with pytest.raises(error, match=message):
        pool.allocate(31)
    check.assert_not_called()
    arena.initialize.assert_not_called()
    mapped.assert_not_called()


def test_pd_local_invalid_dva_releases_owner_without_mte_retry(local_pool, monkeypatch):
    _, arena, _, mapped = local_pool
    mte = Mock()
    monkeypatch.setattr(host_pool, "MemFabricSharedHostRegion", mte)
    with pytest.raises(RuntimeError, match="contiguous AIV"):
        host_pool.AscendHiSparseOffloadManager(31, shared=False, mode=urma_group.PrefetchMode.PD_SDMA)
    assert arena.initialize.call_args.args[0].scene == 3
    arena.free.assert_called_once_with(4096)
    arena.uninitialize.assert_called_once()
    assert not host_pool._pd_urma_owners
    mte.assert_not_called()
    mapped.assert_not_called()


def test_pd_shared_missing_dva_skips_initialization(local_pool):
    _, arena, _, _ = local_pool
    del arena.get_dva
    with pytest.raises(AttributeError, match="get_dva"):
        host_pool.AscendHiSparseOffloadManager(31, shared=False, mode=urma_group.PrefetchMode.PD_URMA)
    arena.initialize.assert_not_called()
    assert host_pool._pd_urma_owners == []


def test_pd_shared_sdk_type_error_propagates(local_pool):
    _, arena, _, _ = local_pool
    arena.initialize.side_effect = TypeError("incompatible OffloadConfig")
    with pytest.raises(TypeError, match="incompatible OffloadConfig"):
        host_pool.AscendHiSparseOffloadManager(31, shared=False, mode=urma_group.PrefetchMode.PD_URMA)
    arena.initialize.assert_called_once()
    arena.free.assert_not_called()
    assert host_pool._pd_urma_owners == []


def test_pd_shared_urma_rejects_replacing_registered_owner(monkeypatch):
    monkeypatch.setattr(host_pool, "_pd_urma_owners", [(object(), object())])
    for allow_fallback in (False, True):
        with pytest.raises(RuntimeError, match="Restart the D worker"):
            host_pool.AscendHiSparseOffloadManager(
                31,
                shared=False,
                mode=urma_group.PrefetchMode.PD_URMA_AUTO if allow_fallback else urma_group.PrefetchMode.PD_URMA,
            )


@pytest.mark.parametrize("failure_mode", ["malloc_zero", "dva_zero", "dva_negative", "dva_noncontiguous"])
def test_pd_auto_fallback_cleans_up_and_creates_mte_once(local_pool, monkeypatch, failure_mode):
    _, arena, _, _ = local_pool
    if failure_mode == "malloc_zero":
        arena.malloc.return_value = 0
    elif failure_mode == "dva_zero":
        arena.get_dva.return_value = 0
    elif failure_mode == "dva_negative":
        arena.get_dva.return_value = -5
    else:
        arena.get_dva.side_effect = lambda addr: 0x20000

    backing = torch.full((64,), 3, dtype=torch.int8)
    backing._hisparse_registration = NS(tensor=backing, _urma_pool=None, device_ptr=0x4000)
    mte = Mock(return_value=NS(base_tensor=backing))
    monkeypatch.setattr(host_pool, "MemFabricSharedHostRegion", mte)

    trace = Mock()
    trace.attach_mock(arena.free, "free")
    trace.attach_mock(arena.uninitialize, "uninitialize")
    trace.attach_mock(mte, "mte")

    manager = host_pool.AscendHiSparseOffloadManager(31, shared=False, mode=urma_group.PrefetchMode.PD_URMA_AUTO)
    assert manager.source.numel() == 31
    assert manager.source._hisparse_registration._urma_pool is None
    assert host_pool._pd_urma_owners == []
    mte.assert_called_once_with([31], group=None)
    expected_calls = (
        [call.uninitialize(), call.mte([31], group=None)]
        if failure_mode == "malloc_zero"
        else [call.free(4096), call.uninitialize(), call.mte([31], group=None)]
    )
    assert trace.mock_calls == expected_calls


@pytest.mark.parametrize("failure", ["exception", "status"])
def test_pd_auto_does_not_swallow_cleanup_failure(local_pool, monkeypatch, failure):
    _, arena, _, _ = local_pool
    arena.get_dva.return_value = 0
    if failure == "exception":
        arena.free.side_effect = RuntimeError("free failed")
    else:
        arena.free.return_value = -1
    mte = Mock(side_effect=AssertionError("must not create MTE after a cleanup failure"))
    monkeypatch.setattr(host_pool, "MemFabricSharedHostRegion", mte)
    with pytest.raises(host_pool._UrmaCleanupError, match="cleanup failed"):
        host_pool.AscendHiSparseOffloadManager(31, shared=False, mode=urma_group.PrefetchMode.PD_URMA_AUTO)
    arena.uninitialize.assert_called_once_with()
    mte.assert_not_called()
    assert host_pool._pd_urma_owners == []


def test_collocated_skips_aicpu_pool_when_profiled_zero_groups(local_pool):
    pool, arena, check, mapped = local_pool
    runtime_stub = NS()
    group = NS(leader=runtime_stub, _ascend_urma_profiled=True, _ascend_urma_bank=None)
    runtime_stub.index_group = group
    pool.vllm_config.compilation_config.static_forward_context = {"0": NS(hisparse_cache=NS(runtime=runtime_stub))}
    payload = pool.allocate(31)
    assert payload.numel() == 31
    arena.initialize.assert_not_called()
    check.assert_called_once_with(31)
    mapped.assert_called_once_with((31,), torch.int8, memfabric=False)
