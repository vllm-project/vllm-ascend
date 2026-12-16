# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""CPU tests for rank-local URMA initialization and Core's private pool fallback."""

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
    monkeypatch.setattr(urma_group, "_is_urma_runtime_available", lambda: True)
    monkeypatch.setattr(urma_prefetch, "_device_builder", Mock())
    monkeypatch.setattr(host_pool, "triton", NS(cdiv=lambda x, y: (x + y - 1) // y))
    monkeypatch.setattr(torch, "npu", NS(current_device=lambda: 0), raising=False)
    arena = Mock()
    arena.initialize.return_value = 0
    arena.malloc.return_value = 4096
    arena.host_get_device_pointer.return_value = 0
    offload = NS(Offload=lambda: arena, OffloadConfig=NS, Scene=NS(LOCAL=1), Executor=NS(AICPU=1))
    monkeypatch.setitem(sys.modules, "memfabric_hybrid", NS(offload=offload))
    check = Mock()
    monkeypatch.setattr(runtime, "check_hisparse_host_memory", check)
    raw = torch.empty(64, dtype=torch.int8)
    raw._hisparse_registration = NS(tensor=raw, _urma_pool=None)
    mapped = Mock(return_value=raw)
    monkeypatch.setattr(host_pool, "allocate_mapped_host", mapped)
    host_pool.install()
    pool = runtime.HiSparseHostPool(cfg, NS(hisparse_shared_host_pool=False))
    return pool, arena, check, mapped


@pytest.mark.parametrize("condition", ["disabled", "eager", "piecewise", "no_mode"])
def test_ineligible_host_pool_skips_probe_and_urma(local_pool, monkeypatch, condition):
    pool, arena, check, mapped = local_pool
    cfg = pool.vllm_config
    if condition == "disabled":
        cfg.attention_config.hisparse_config = None
    elif condition == "eager":
        cfg.model_config.enforce_eager = True
    elif condition == "piecewise":
        cfg.compilation_config.cudagraph_mode = CUDAGraphMode.PIECEWISE
    else:
        cfg.compilation_config.cudagraph_mode = None
    probe = Mock(return_value=True)
    monkeypatch.setattr(urma_group, "_is_urma_runtime_available", probe)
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


@pytest.mark.parametrize("error", [AttributeError, TypeError])
def test_sdk_error_releases_local_resources_before_retry(local_pool, error):
    pool, arena, check, mapped = local_pool
    arena.host_register.side_effect = error("incompatible SDK")
    trace = Mock()
    trace.attach_mock(arena.free, "free")
    trace.attach_mock(arena.uninitialize, "uninitialize")
    trace.attach_mock(mapped, "mapped")
    assert pool.allocate(31).numel() == 31
    assert check.call_args_list == [call(1 << 30), call(31)]
    assert trace.mock_calls == [call.free(4096), call.uninitialize(), call.mapped((31,), torch.int8, memfabric=False)]


@pytest.mark.parametrize("method", ["uninitialize", "free", "sparse_copy"])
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


@pytest.mark.parametrize("method", ["uninitialize", "free", "sparse_copy", "get_dva"])
def test_pd_shared_missing_sdk_hook_skips_initialization(monkeypatch, method):
    import sys
    from types import SimpleNamespace
    from vllm_ascend.hisparse import host_pool

    arena = SimpleNamespace(
        initialize=Mock(return_value=0),
        uninitialize=Mock(),
        malloc=Mock(return_value=4096),
        free=Mock(),
        sparse_copy=Mock(),
        get_dva=Mock(return_value=8192),
    )
    delattr(arena, method)
    offload = SimpleNamespace(
        Offload=lambda: arena,
        OffloadConfig=lambda: SimpleNamespace(),
        Executor=SimpleNamespace(AICPU="aicpu"),
        Scene=SimpleNamespace(SHARED="shared", LOCAL="local"),
    )
    monkeypatch.setitem(sys.modules, "memfabric_hybrid", SimpleNamespace(offload=offload))
    monkeypatch.setitem(sys.modules, "memfabric_hybrid.offload", offload)
    monkeypatch.setattr(host_pool, "_pd_urma_owners", [])
    assert host_pool._try_pd_shared_urma(31) is None
    arena.initialize.assert_not_called()
    assert host_pool._pd_urma_owners == []


def test_pd_shared_sdk_type_error_falls_back_cleanly(monkeypatch):
    import sys
    from types import SimpleNamespace
    from vllm_ascend.hisparse import host_pool, urma_prefetch

    arena = SimpleNamespace(
        initialize=Mock(side_effect=TypeError("incompatible OffloadConfig")),
        uninitialize=Mock(),
        malloc=Mock(return_value=4096),
        free=Mock(),
        sparse_copy=Mock(),
        get_dva=Mock(return_value=8192),
    )
    offload = SimpleNamespace(
        Offload=lambda: arena,
        OffloadConfig=lambda: SimpleNamespace(),
        Executor=SimpleNamespace(AICPU="aicpu"),
        Scene=SimpleNamespace(SHARED="shared", LOCAL="local"),
    )
    monkeypatch.setitem(sys.modules, "memfabric_hybrid", SimpleNamespace(offload=offload))
    monkeypatch.setitem(sys.modules, "memfabric_hybrid.offload", offload)
    monkeypatch.setattr(urma_prefetch, "_device_builder", Mock())
    monkeypatch.setattr("vllm.v1.hisparse.runtime.check_hisparse_host_memory", Mock())
    monkeypatch.setattr(torch.npu, "current_device", lambda: 0)
    monkeypatch.setattr(host_pool, "_pd_urma_owners", [])
    assert host_pool._try_pd_shared_urma(31) is None
    arena.initialize.assert_called_once()
    arena.free.assert_not_called()
    assert host_pool._pd_urma_owners == []


def test_pd_shared_urma_rejects_replacing_registered_owner(monkeypatch):
    from vllm_ascend.hisparse import host_pool

    monkeypatch.setattr(host_pool, "_pd_urma_owners", [(object(), object())])
    with pytest.raises(RuntimeError, match="Restart the D worker"):
        host_pool._try_pd_shared_urma(31)
