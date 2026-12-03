# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch

from vllm_ascend.ascend_config import AscendConfig
from vllm_ascend.device.hardware import AscendDeviceType
from vllm_ascend.device.hardware_profile import HardwareCapability, get_hardware_profile
from vllm_ascend.worker.v2 import attn_utils, huge1g_kv_allocator


@pytest.mark.parametrize(
    ("device", "expected"),
    [
        (AscendDeviceType.A2, False),
        (AscendDeviceType.A3, False),
        (AscendDeviceType._310P, False),
        (AscendDeviceType.A5, True),
    ],
)
def test_hardware_profile_huge1g_capability_and_config_default(monkeypatch, device, expected):
    profile = get_hardware_profile(device)
    assert profile.supports(HardwareCapability.HUGE1G_KV_CACHE) is expected

    monkeypatch.setattr("vllm_ascend.ascend_config.get_current_hardware_profile", lambda: profile)
    config = AscendConfig(sparse_kv_offload_config=SimpleNamespace(enabled=False))
    assert config.enable_kv_cache_huge1g is expected

    overridden = AscendConfig(
        sparse_kv_offload_config=SimpleNamespace(enabled=False),
        enable_kv_cache_huge1g=not expected,
    )
    assert overridden.enable_kv_cache_huge1g is (not expected)


def test_is_huge1g_kv_cache_enabled_respects_sleep_mode_and_env(monkeypatch):
    monkeypatch.setattr(
        huge1g_kv_allocator,
        "get_ascend_config",
        lambda: SimpleNamespace(enable_kv_cache_huge1g=True),
    )
    monkeypatch.delenv("VLLM_ASCEND_ENABLE_KV_CACHE_HUGE1G", raising=False)

    normal_cfg = SimpleNamespace(model_config=SimpleNamespace(enable_sleep_mode=False))
    sleep_cfg = SimpleNamespace(model_config=SimpleNamespace(enable_sleep_mode=True))

    assert huge1g_kv_allocator.is_huge1g_kv_cache_enabled(normal_cfg) is True
    assert huge1g_kv_allocator.is_huge1g_kv_cache_enabled(sleep_cfg) is False

    monkeypatch.setenv("VLLM_ASCEND_ENABLE_KV_CACHE_HUGE1G", "0")
    assert huge1g_kv_allocator.is_huge1g_kv_cache_enabled(normal_cfg) is False

    monkeypatch.setenv("VLLM_ASCEND_ENABLE_KV_CACHE_HUGE1G", "1")
    monkeypatch.setattr(
        huge1g_kv_allocator,
        "get_ascend_config",
        lambda: SimpleNamespace(enable_kv_cache_huge1g=False),
    )
    assert huge1g_kv_allocator.is_huge1g_kv_cache_enabled(normal_cfg) is True
    # Sleep mode still blocks huge1g even if env override is set.
    assert huge1g_kv_allocator.is_huge1g_kv_cache_enabled(sleep_cfg) is False

    monkeypatch.setenv("VLLM_ASCEND_ENABLE_KV_CACHE_HUGE1G", "invalid")
    with pytest.raises(ValueError, match="VLLM_ASCEND_ENABLE_KV_CACHE_HUGE1G"):
        huge1g_kv_allocator.is_huge1g_kv_cache_enabled(normal_cfg)


def test_slab_pool_carves_non_overlapping_aligned_views_and_handles_overflow():
    # Use a CPU tensor to verify alignment math, storage sharing, and overflow fallback.
    slab = torch.zeros(4096, dtype=torch.int8, device="cpu")
    pool = huge1g_kv_allocator.Huge1GKVCacheSlabPool(slab, torch.device("cpu"), min_slice_alignment=256)

    v1 = pool.allocate(300, alignment=256)
    v2 = pool.allocate(512, alignment=512)
    v3 = pool.allocate(128, alignment=256)

    assert v1 is not None and v2 is not None and v3 is not None
    assert v1.is_contiguous() and v2.is_contiguous() and v3.is_contiguous()
    assert v1.numel() == 300 and v2.numel() == 512 and v3.numel() == 128
    assert v1.data_ptr() % 256 == 0
    assert v2.data_ptr() % 512 == 0
    assert v3.data_ptr() % 256 == 0
    assert v1.untyped_storage().data_ptr() == slab.untyped_storage().data_ptr()
    assert v2.untyped_storage().data_ptr() == slab.untyped_storage().data_ptr()
    assert v3.untyped_storage().data_ptr() == slab.untyped_storage().data_ptr()
    assert v1.data_ptr() + v1.nbytes <= v2.data_ptr()
    assert v2.data_ptr() + v2.nbytes <= v3.data_ptr()
    assert pool.alloc_count == 3
    assert pool.overflow_count == 0

    # Writing distinct patterns must not alias across layer views.
    v1.fill_(1)
    v2.fill_(2)
    v3.fill_(3)
    assert bool((v1 == 1).all())
    assert bool((v2 == 2).all())
    assert bool((v3 == 3).all())

    # Oversized allocation overflows cleanly and returns None.
    overflow = pool.allocate(8192, alignment=256)
    assert overflow is None
    assert pool.overflow_count == 1


def test_try_allocate_huge1g_checks_size_device_and_fallback(monkeypatch):
    cfg = SimpleNamespace(model_config=SimpleNamespace(enable_sleep_mode=False))
    monkeypatch.setattr(huge1g_kv_allocator, "is_huge1g_kv_cache_enabled", lambda _: True)
    monkeypatch.setattr(huge1g_kv_allocator, "supports_huge1g_malloc", lambda: True)

    # Below 1 GiB threshold -> returns None without invoking C++ op.
    assert huge1g_kv_allocator.try_allocate_huge1g_int8_tensor(1024, torch.device("npu:0"), vllm_config=cfg) is None
    # Non-NPU device -> returns None.
    assert (
        huge1g_kv_allocator.try_allocate_huge1g_int8_tensor(
            huge1g_kv_allocator.HUGE1G_PAGE_BYTES, torch.device("cpu"), vllm_config=cfg
        )
        is None
    )

    # Simulate C++ allocator returning None (e.g. insufficient contiguous 1 GiB HBM).
    empty_cache_mock = MagicMock()
    monkeypatch.setattr(huge1g_kv_allocator, "_release_cached_npu_memory", empty_cache_mock)
    fake_alloc = MagicMock(return_value=None)
    fake_ops = SimpleNamespace(supports_huge1g_malloc=lambda: True, allocate_huge1g_int8_tensor=fake_alloc)
    monkeypatch.setattr(torch.ops, "_C_ascend", fake_ops, raising=False)

    out = huge1g_kv_allocator.try_allocate_huge1g_int8_tensor(
        huge1g_kv_allocator.HUGE1G_PAGE_BYTES,
        torch.device("npu:2"),
        vllm_config=cfg,
    )
    assert out is None
    empty_cache_mock.assert_called_once()
    fake_alloc.assert_called_once_with(huge1g_kv_allocator.HUGE1G_PAGE_BYTES, 2)


@pytest.mark.parametrize("query_fails", [False, True])
def test_slab_pool_partial_fallback_on_ceil_oom(monkeypatch, query_fails):
    cfg = SimpleNamespace(model_config=SimpleNamespace(enable_sleep_mode=False))
    calls: list[int] = []
    fake_slab = torch.zeros(1024, dtype=torch.int8, device="cpu")

    def fake_try_alloc(num_bytes, device, *, vllm_config=None, zero_init=True):
        calls.append(num_bytes)
        if num_bytes == 2 * huge1g_kv_allocator.HUGE1G_PAGE_BYTES + 512:
            return None
        return fake_slab

    monkeypatch.setattr(huge1g_kv_allocator, "try_allocate_huge1g_int8_tensor", fake_try_alloc)
    if query_fails:
        query = MagicMock(side_effect=RuntimeError("memory query unavailable"))
        monkeypatch.setattr(torch.ops, "_C_ascend", SimpleNamespace(get_free_huge1g_memory=query), raising=False)

    pool = huge1g_kv_allocator.Huge1GKVCacheSlabPool.try_create(
        2 * huge1g_kv_allocator.HUGE1G_PAGE_BYTES + 512,
        torch.device("npu:0"),
        vllm_config=cfg,
        allow_partial=True,
    )
    assert pool is not None
    assert calls == [
        2 * huge1g_kv_allocator.HUGE1G_PAGE_BYTES + 512,
        2 * huge1g_kv_allocator.HUGE1G_PAGE_BYTES,
    ]


def test_slab_pool_recovers_available_pages_after_aligned_allocation_fails(monkeypatch):
    page = 1024
    monkeypatch.setattr(huge1g_kv_allocator, "HUGE1G_PAGE_BYTES", page)
    config = SimpleNamespace(model_config=SimpleNamespace(enable_sleep_mode=False))
    monkeypatch.setattr(
        torch.ops, "_C_ascend", SimpleNamespace(get_free_huge1g_memory=lambda _: 4 * page), raising=False
    )

    def try_allocate(num_bytes, device, *, vllm_config=None, zero_init=True):
        if num_bytes > 4 * page:
            return None
        return torch.zeros(num_bytes, dtype=torch.int8)

    monkeypatch.setattr(huge1g_kv_allocator, "try_allocate_huge1g_int8_tensor", try_allocate)

    pool = huge1g_kv_allocator.Huge1GKVCacheSlabPool.try_create(6 * page, "npu:0", vllm_config=config)

    assert pool is not None
    assert pool.capacity_bytes == 4 * page
    assert pool.allocate(4 * page) is not None
    assert pool.allocate(page) is None


def test_allocate_int8_cache_tensor_uses_active_slab_pool_and_falls_back_on_overflow(monkeypatch):
    cfg = SimpleNamespace(kv_transfer_config=object(), model_config=SimpleNamespace(enable_sleep_mode=False))
    monkeypatch.setattr(attn_utils, "get_current_vllm_config", lambda: cfg)

    slab = torch.zeros(2048, dtype=torch.int8, device="cpu")
    pool = huge1g_kv_allocator.Huge1GKVCacheSlabPool(slab, torch.device("cpu"), min_slice_alignment=256)

    with huge1g_kv_allocator.active_huge1g_slab_pool(pool):
        t1 = attn_utils._allocate_int8_cache_tensor(256, 256, "cpu")
        t2 = attn_utils._allocate_int8_cache_tensor(256, 512, torch.device("cpu"))
        # Force overflow beyond remaining slab capacity -> falls back to torch.zeros.
        t3 = attn_utils._allocate_int8_cache_tensor(4096, 64, "cpu")

    assert t1.untyped_storage().data_ptr() == slab.untyped_storage().data_ptr()
    assert t2.untyped_storage().data_ptr() == slab.untyped_storage().data_ptr()
    assert t1.data_ptr() % 256 == 0
    assert t2.data_ptr() % 512 == 0
    assert t3.untyped_storage().data_ptr() != slab.untyped_storage().data_ptr()
    assert t3.numel() == 4096
    assert t3.data_ptr() % 64 == 0
    assert pool.alloc_count == 2
    assert pool.overflow_count == 1


@pytest.mark.parametrize("model_type", ["glm_moe_dsa", "glm5_next_text"])
@pytest.mark.parametrize(
    ("free_pages", "required_gib", "enabled", "explicit_gib", "expected_gib"),
    [
        (26, 3, True, None, 26),
        (26, 27, True, None, 29),
        (26, 3, False, None, 29),
        (26, 3, True, 29, 29),
        (0, 3, True, None, 29),
    ],
)
def test_unified_hugepage_budget_preserves_longest_request(
    monkeypatch, model_type, free_pages, required_gib, enabled, explicit_gib, expected_gib
):
    from vllm_ascend.worker import worker as worker_module

    gib = huge1g_kv_allocator.HUGE1G_PAGE_BYTES
    worker = worker_module.NPUWorker.__new__(worker_module.NPUWorker)
    worker.cache_config = SimpleNamespace(
        kv_cache_memory_bytes=None if explicit_gib is None else explicit_gib * gib,
        num_gpu_blocks_override=None,
    )
    worker.vllm_config = SimpleNamespace(
        attention_config=SimpleNamespace(hisparse_config=None),
        cache_config=worker.cache_config,
        kv_transfer_config=None,
        model_config=SimpleNamespace(
            hf_text_config=SimpleNamespace(model_type=model_type),
            enable_sleep_mode=False,
            max_model_len=266240,
        ),
        parallel_config=SimpleNamespace(data_parallel_size=1),
    )
    worker.device = torch.device("npu:0")
    worker.model_runner = MagicMock(model_memory_usage=gib)
    worker.init_snapshot = SimpleNamespace(free_memory=100 * gib)
    worker.requested_memory = 30 * gib
    worker._kvpp_cache_allocation_plan = None
    worker._scale_kv_cache_memory_for_multi_group = lambda size: size
    worker.get_kv_cache_spec = lambda: {"layer": SimpleNamespace(store_on_host=False)}

    profile = SimpleNamespace(
        non_torch_increase=0,
        non_kv_cache_memory=gib,
        weights_memory=gib,
        before_profile=SimpleNamespace(torch_peak=0),
        after_profile=SimpleNamespace(free_memory=90 * gib),
    )
    monkeypatch.setattr(worker_module, "memory_profiling", lambda *args, **kwargs: nullcontext(profile))
    monkeypatch.setattr(worker_module, "maybe_apply_startup_plan", lambda worker: None)
    monkeypatch.setattr(worker_module, "set_current_vllm_config", lambda config: nullcontext())
    monkeypatch.setattr(torch.npu, "memory_stats", lambda device: {"allocated_bytes.all.peak": 0})
    monkeypatch.setattr(
        worker_module,
        "get_ascend_config",
        lambda: SimpleNamespace(sparse_kv_offload_config=SimpleNamespace(enabled=False)),
    )
    monkeypatch.setenv("VLLM_ASCEND_ENABLE_KV_CACHE_HUGE1G", "1" if enabled else "0")
    monkeypatch.setattr(
        torch.ops,
        "_C_ascend",
        SimpleNamespace(supports_huge1g_malloc=lambda: True, get_free_huge1g_memory=lambda _: free_pages * gib),
        raising=False,
    )
    monkeypatch.setattr(worker_module, "get_layerwise_offload_config", lambda config: None, raising=False)
    monkeypatch.setattr(worker_module, "is_c8_mxfp_kv_quant", lambda config: False, raising=False)
    monkeypatch.setattr(worker_module, "enable_fa_quant", lambda config: False, raising=False)
    monkeypatch.setattr(worker_module, "get_kv_cache_groups", lambda config, spec: [object()])
    monkeypatch.setattr(worker_module, "get_kv_cache_config_builder", lambda config: object())
    monkeypatch.setattr(
        worker_module, "_max_memory_usage_bytes_from_groups", lambda *args: required_gib * gib, raising=False
    )
    monkeypatch.setattr(worker_module, "_pool_bytes_per_block_from_builder", lambda *args: 1024, raising=False)

    assert worker.determine_available_memory() == expected_gib * gib


@pytest.mark.parametrize("profiled_gib", [42, 45])
@pytest.mark.parametrize("requires_all_blocks", [False, True])
def test_glm5_next_hugepage_budget_fits_aligned_transfer_slots(monkeypatch, profiled_gib, requires_all_blocks):
    from vllm_ascend.worker import worker as worker_module

    gib = huge1g_kv_allocator.HUGE1G_PAGE_BYTES
    cap = 42 * gib
    # GLM-5.3-Flash FP8 KV has 12 main/SSM slots and 12 indexer/tail slots.
    slot_bytes = [2_433_024] * 12 + [156_672] * 12
    block_bytes = sum(slot_bytes)
    original_blocks = cap // block_bytes
    profiled = profiled_gib * gib
    config = SimpleNamespace(
        attention_config=SimpleNamespace(hisparse_config=None),
        cache_config=SimpleNamespace(num_gpu_blocks_override=None),
        kv_transfer_config=SimpleNamespace(kv_connector="DecodeBenchConnector"),
        model_config=SimpleNamespace(hf_text_config=SimpleNamespace(model_type="glm5_next_text")),
    )
    worker = SimpleNamespace(
        vllm_config=config,
        device="npu:0",
        _kvpp_cache_allocation_plan=None,
        get_kv_cache_spec=lambda: {"layer": object()},
    )

    def build_plan(_config, _groups, num_blocks):
        return SimpleNamespace(
            num_blocks=num_blocks,
            kv_cache_groups=[],
            kv_cache_tensors=[SimpleNamespace(size=num_blocks * size, layer_stride=0) for size in slot_bytes],
        )

    monkeypatch.setattr(
        worker_module,
        "get_ascend_config",
        lambda: SimpleNamespace(sparse_kv_offload_config=SimpleNamespace(enabled=False)),
    )
    monkeypatch.setattr(worker_module, "is_huge1g_kv_cache_enabled", lambda _: True)
    monkeypatch.setattr(worker_module, "supports_huge1g_malloc", lambda: True)
    monkeypatch.setattr(worker_module, "get_free_huge1g_memory", lambda _: cap)
    monkeypatch.setattr(worker_module, "get_layerwise_offload_config", lambda _: None)
    monkeypatch.setattr(worker_module, "get_kv_cache_groups", lambda *args: [object()])
    monkeypatch.setattr(
        worker_module,
        "get_kv_cache_config_builder",
        lambda _: SimpleNamespace(get_kv_cache_config_from_groups=build_plan),
    )
    monkeypatch.setattr(worker_module, "_pool_bytes_per_block_from_builder", lambda *args: block_bytes)
    required_blocks = original_blocks if requires_all_blocks else 229  # One 1M request plus the null block.
    monkeypatch.setattr(
        worker_module,
        "_max_memory_usage_bytes_from_groups",
        lambda *args: (required_blocks - 1) * block_bytes,
    )
    monkeypatch.setattr(attn_utils, "get_layerwise_reuse_layout", lambda _: None)
    monkeypatch.setattr(attn_utils, "requires_padded_page_layout", lambda _: True)

    expected = profiled if requires_all_blocks else (original_blocks - 1) * block_bytes
    assert worker_module.NPUWorker._cap_unified_kv_cache_for_huge1g(worker, profiled) == expected
