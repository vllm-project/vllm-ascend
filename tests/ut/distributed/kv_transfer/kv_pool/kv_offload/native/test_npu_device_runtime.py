# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Unit tests for Ascend NPURuntime registered with vLLM DeviceRuntimeFactory."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

factory_mod = pytest.importorskip("vllm.v1.kv_offload.cpu.platforms.factory")

from vllm.platforms import PlatformEnum  # noqa: E402
from vllm.v1.kv_offload.config import (  # noqa: E402
    OffloadingCacheConfig,
    OffloadingConfig,
    OffloadingGroupConfig,
    OffloadingModelConfig,
    OffloadingParallelConfig,
)
from vllm.v1.kv_offload.cpu.platforms.factory import (  # noqa: E402
    DeviceRuntimeFactory,
    get_device_runtime,
)
from vllm.v1.kv_offload.cpu.shared_offload_region import SharedOffloadRegion  # noqa: E402
from vllm.v1.kv_offload.cpu.spec import CPUOffloadingSpec  # noqa: E402

import vllm_ascend.distributed.kv_transfer.kv_pool.kv_offload.native.runtime as runtime_mod  # noqa: E402
from vllm_ascend.distributed.kv_transfer import _register_kv_offload_runtime  # noqa: E402
from vllm_ascend.distributed.kv_transfer.kv_pool.kv_offload.native.runtime import (  # noqa: E402
    DIRECTION_D2H,
    DIRECTION_H2D,
    NPURuntime,
)


def test_npu_runtime_capabilities() -> None:
    caps = NPURuntime.capabilities
    assert caps.cpu_offload is True
    assert caps.shared_region is True
    assert caps.async_init is False


def test_register_npu_runtime_with_device_runtime_factory(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(DeviceRuntimeFactory, "_registry", dict(DeviceRuntimeFactory._registry))
    monkeypatch.setattr(factory_mod, "current_platform", SimpleNamespace(_enum=PlatformEnum.OOT, device_name="npu"))

    assert _register_kv_offload_runtime() is True
    # Re-registering must be idempotent.
    assert _register_kv_offload_runtime() is True

    runtime = get_device_runtime()
    assert isinstance(runtime, NPURuntime)


@pytest.mark.parametrize(
    ("device_to_cpu", "expected_direction"),
    [(True, DIRECTION_D2H), (False, DIRECTION_H2D)],
)
def test_npu_runtime_create_copy_engine_routes_batched_dma(
    monkeypatch: pytest.MonkeyPatch,
    device_to_cpu: bool,
    expected_direction: int,
) -> None:
    swap_calls: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor, int]] = []
    fake_ops = SimpleNamespace(
        swap_blocks_batch=lambda src, dst, sizes, direction: swap_calls.append((src, dst, sizes, direction))
    )
    monkeypatch.setattr(torch.ops, "_C_ascend", fake_ops, raising=False)
    fake_npu = SimpleNamespace(Stream=Mock(), stream=Mock())
    monkeypatch.setattr(torch, "npu", fake_npu, raising=False)

    engine = NPURuntime().create_copy_engine(
        device_to_cpu=device_to_cpu,
        host_memory_is_pinned=True,
        page_sizes=[4096],
    )
    assert engine.device_to_cpu is device_to_cpu
    assert engine.config.device_module is fake_npu
    assert engine.config.ptr_dtype == torch.int64

    src = torch.tensor([100], dtype=torch.int64)
    dst = torch.tensor([200], dtype=torch.int64)
    sizes = torch.tensor([4096], dtype=torch.int64)
    engine.config.copy_fn(src, dst, sizes, is_src_access_order_any=not device_to_cpu)

    assert len(swap_calls) == 1
    called_src, called_dst, called_sizes, called_dir = swap_calls[0]
    assert called_src is src
    assert called_dst is dst
    assert called_sizes is sizes
    assert called_dir == expected_direction


@pytest.mark.parametrize(("ptr", "num_bytes"), [(0, 4096), (4096, 0), (4096, -8)])
def test_npu_runtime_register_host_rejects_invalid_args(
    monkeypatch: pytest.MonkeyPatch,
    ptr: int,
    num_bytes: int,
) -> None:
    ops = SimpleNamespace(supports_eccpu_offload=Mock(), register_pinned_host_ptr=Mock())
    monkeypatch.setattr(torch.ops, "_C_ascend", ops, raising=False)

    assert NPURuntime().register_host(ptr, num_bytes) is False
    ops.supports_eccpu_offload.assert_not_called()
    ops.register_pinned_host_ptr.assert_not_called()


@pytest.mark.parametrize("support", [False, AttributeError("missing"), RuntimeError("unavailable")])
def test_npu_runtime_register_host_falls_back_when_unsupported(
    monkeypatch: pytest.MonkeyPatch,
    support: object,
) -> None:
    ops = SimpleNamespace(
        supports_eccpu_offload=Mock(
            side_effect=support if isinstance(support, Exception) else None, return_value=support
        ),
        register_pinned_host_ptr=Mock(),
    )
    marked: list[bool] = []
    monkeypatch.setattr(torch.ops, "_C_ascend", ops, raising=False)
    monkeypatch.setattr(runtime_mod, "register_pinned_host_memory", lambda: marked.append(True))

    assert NPURuntime().register_host(4096, 8192) is False
    ops.register_pinned_host_ptr.assert_not_called()
    assert marked == []


@pytest.mark.parametrize("result", [False, RuntimeError("driver error"), True])
def test_npu_runtime_register_host_handles_registration_outcome(
    monkeypatch: pytest.MonkeyPatch,
    result: object,
) -> None:
    ops = SimpleNamespace(
        supports_eccpu_offload=Mock(return_value=True),
        register_pinned_host_ptr=Mock(
            side_effect=result if isinstance(result, Exception) else None,
            return_value=result,
        ),
    )
    marked: list[bool] = []
    monkeypatch.setattr(torch.ops, "_C_ascend", ops, raising=False)
    monkeypatch.setattr(runtime_mod, "register_pinned_host_memory", lambda: marked.append(True))

    registered = NPURuntime().register_host(4096, 8192)
    expected = result is True
    assert registered is expected
    assert marked == ([True] if expected else [])


def test_npu_runtime_unregister_host_synchronizes_before_unpin(monkeypatch: pytest.MonkeyPatch) -> None:
    events: list[str] = []
    monkeypatch.setattr(
        torch,
        "npu",
        SimpleNamespace(synchronize=lambda: events.append("sync")),
        raising=False,
    )
    ops = SimpleNamespace(
        unregister_pinned_host_ptr=lambda ptr: events.append(f"unpin:{ptr}") or True,
    )
    monkeypatch.setattr(torch.ops, "_C_ascend", ops, raising=False)

    runtime = NPURuntime()
    runtime.unregister_host(0)
    assert events == []

    runtime.unregister_host(8192)
    assert events == ["sync", "unpin:8192"]


def test_upstream_cpu_spec_enables_replicated_layout_with_npu_runtime(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(DeviceRuntimeFactory, "_registry", dict(DeviceRuntimeFactory._registry))
    monkeypatch.setattr(factory_mod, "current_platform", SimpleNamespace(_enum=PlatformEnum.OOT, device_name="npu"))
    assert _register_kv_offload_runtime() is True

    page_size = SharedOffloadRegion.BLOCK_SIZE_ALIGNMENT
    config = OffloadingConfig(
        groups=(
            OffloadingGroupConfig(
                tokens_per_block=16,
                layer_names=("model.layers.0.self_attn",),
                group_id=0,
            ),
        ),
        worker_kv_bytes_per_block=page_size,
        enable_kv_cache_events=False,
        extra_config={"cpu_bytes_to_use": 16 * page_size, "async_init": True},
        engine_id="mla-tp8-runtime",
        model=OffloadingModelConfig(name="deepseek-mla", dtype="bfloat16"),
        cache=OffloadingCacheConfig(tokens_per_hash=16, blocks_per_chunk=1),
        parallel=OffloadingParallelConfig(
            rank=0,
            world_size=8,
            local_world_size=8,
            tp_size=8,
            pp_size=1,
            pcp_size=1,
            dcp_size=1,
            data_parallel_index=0,
            data_parallel_size=1,
            data_parallel_rank_local=None,
            is_parallelism_agnostic=False,
        ),
        replicated_layout=True,
    )

    spec = CPUOffloadingSpec(config)
    assert spec.replicated_layout is True
    assert spec.num_chunks == 16
    assert spec.async_init is False
