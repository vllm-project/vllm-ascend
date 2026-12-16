#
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
# This file is a part of the vllm-ascend project.
#

"""Shared real-CaMemAllocator helpers for C8_MXFP static V-scale E2E tests."""

from __future__ import annotations

import multiprocessing
from types import SimpleNamespace

import pytest
import torch

_NUM_PAGES = 16
_NUM_KV_HEADS = 8
_BLOCK_SIZE = 512
_K_DIM = 128
_V_DIM = 128


def _make_c8_state_in_camem():
    """Allocate weights-pool v_cache_scale and kv_cache-pool paged views via CaMemAllocator."""
    import torch_npu  # noqa: F401
    from vllm.config import set_current_vllm_config

    from vllm_ascend.attention.attention_c8_mxfp import (
        AscendC8MXFPAttentionBackendImpl,
        mxfp_paged_cache_views,
    )
    from vllm_ascend.device_allocator.camem import CaMemAllocator
    from vllm_ascend.quantization.methods.kv_cache.mxfp_c8 import AscendC8MXFPKVCacheAttentionMethod
    from vllm_ascend.worker.v2.model_runner import NPUModelRunner

    torch.npu.set_device(0)
    device = torch.device("npu:0")
    allocator = CaMemAllocator.get_instance()

    layer = torch.nn.Module()
    layer.num_kv_heads, layer.head_size_v = _NUM_KV_HEADS, _V_DIM
    method = AscendC8MXFPKVCacheAttentionMethod({}, "attn")
    initial = (torch.arange(_NUM_KV_HEADS * _V_DIM, dtype=torch.int32) % 100 + 80).to(torch.uint8)
    with allocator.use_memory_pool(tag="weights"), torch.device(device):
        method.create_weights(layer)
        layer.v_cache_scale.weight_loader(layer.v_cache_scale, initial.to(device))

    # A mixed allocation would keep the checkpoint parameter alive during level 2.
    config = SimpleNamespace(model_config=SimpleNamespace(dtype=torch.bfloat16, enable_sleep_mode=True))
    with allocator.use_memory_pool(tag="weights"), set_current_vllm_config(config):
        method.process_weights_after_loading(layer)
    assert layer.get_buffer("_v_cache_scale").data_ptr() != layer.v_cache_scale.data_ptr()
    assert torch.equal(layer._v_cache_scale.cpu(), initial)

    pitch = _NUM_KV_HEADS * _BLOCK_SIZE * (_K_DIM + _V_DIM + (_K_DIM + _V_DIM) // 32)
    with allocator.use_memory_pool(tag="kv_cache"):
        raw = torch.zeros((_NUM_PAGES * pitch,), dtype=torch.int8, device=device)

    views = mxfp_paged_cache_views(
        raw,
        _NUM_PAGES,
        _NUM_KV_HEADS,
        _K_DIM,
        _V_DIM,
        _BLOCK_SIZE,
        page_stride_bytes=pitch,
    )
    layer.impl = object.__new__(AscendC8MXFPAttentionBackendImpl)
    layer.kv_cache = views
    runner = object.__new__(NPUModelRunner)
    runner.model_config = config.model_config
    runner.kv_cache_config = SimpleNamespace(num_blocks=_NUM_PAGES)
    runner.compilation_config = SimpleNamespace(static_forward_context={"attn": layer})
    runner._fill_c8_mxfp_v_scale_caches()
    assert runner._c8_mxfp_v_scale_caches[0].value_scale is layer._v_cache_scale
    torch.npu.synchronize()
    return device, allocator, raw, layer, runner


def run_partial_kv_wake_while_weights_unmapped() -> None:
    """Unmap both pools, wake only kv_cache while weights stay unmapped, and verify restoration."""
    from vllm_ascend.attention.attention_c8_mxfp import fill_mxfp_v_scale_cache
    from vllm_ascend.worker.v2.utils import C8KVBlockZeroer

    _device, allocator, _raw, layer, runner = _make_c8_state_in_camem()
    runner.kv_block_zeroer = C8KVBlockZeroer(None, runner._c8_mxfp_v_scale_caches, fill_mxfp_v_scale_cache)
    v_scale_cache = layer.kv_cache[3]
    initial_v_scale_cpu = v_scale_cache.detach().cpu().clone()
    assert int(torch.count_nonzero(initial_v_scale_cpu)) == initial_v_scale_cpu.numel()

    allocator.sleep(offload_tags=("weights",))
    allocator.wake_up(tags=["kv_cache"])
    v_scale_cache.zero_()
    torch.npu.synchronize()

    runner.restore_c8_mxfp_v_scale_caches()
    torch.npu.synchronize()
    assert torch.equal(v_scale_cache.detach().cpu(), initial_v_scale_cpu)

    # Simulate a shared null page clobbered after the initial full-cache refill.
    assert not allocator.is_tag_resident("weights")
    v_scale_cache[0].zero_()
    runner._zero_null_block()
    torch.npu.synchronize()
    assert torch.equal(v_scale_cache.detach().cpu(), initial_v_scale_cpu)

    allocator.wake_up(tags=["weights"])
    torch.npu.synchronize()


def run_level2_discard_and_refresh() -> None:
    """Discard weights via level-2 sleep, verify restore before reload, then verify refresh."""
    device, allocator, _raw, layer, runner = _make_c8_state_in_camem()
    v_scale_cache = layer.kv_cache[3]
    initial_v_scale_cpu = v_scale_cache.detach().cpu().clone()
    scale_ptr = layer.v_cache_scale.untyped_storage().data_ptr()
    runtime = layer.get_buffer("_v_cache_scale")
    reciprocal = layer.get_buffer("v_cache_scale_float_reciprocal")
    original = runtime.cpu().clone()
    original_reciprocal = reciprocal.cpu().clone()
    addresses = (runtime.data_ptr(), reciprocal.data_ptr())

    allocator.sleep(offload_tags=("weights",), discardable={scale_ptr})
    allocator.wake_up()
    layer.v_cache_scale.zero_()
    assert torch.equal(runtime.cpu(), original)
    assert torch.equal(reciprocal.cpu(), original_reciprocal)
    v_scale_cache.zero_()
    torch.npu.synchronize()

    runner.restore_c8_mxfp_v_scale_caches()
    torch.npu.synchronize()
    assert torch.equal(v_scale_cache.detach().cpu(), initial_v_scale_cpu)

    # An omitted scale keeps the last calibration. Explicit zeros select scale one.
    runner.prepare_weight_update()
    runner.post_weight_update(kv_resident=True)
    assert torch.equal(layer.v_cache_scale.cpu(), original)
    v_scale_cache.zero_()
    runner.restore_c8_mxfp_v_scale_caches()
    torch.npu.synchronize()
    assert torch.equal(v_scale_cache.detach().cpu(), initial_v_scale_cpu)

    runner.prepare_weight_update()
    layer.v_cache_scale.zero_()
    runner.post_weight_update(kv_resident=True)
    assert torch.all(runtime.cpu() == 127)
    assert torch.all(reciprocal.cpu() == 1)

    # After reloading updated non-zero scales, refresh updates the CPU snapshot for the next KV wake.
    updated_scale = (torch.arange(_NUM_KV_HEADS * _V_DIM, dtype=torch.int32) % 100 + 100).to(torch.uint8)
    runner.prepare_weight_update()
    layer.v_cache_scale.copy_(updated_scale.to(device))
    runner.post_weight_update(kv_resident=True)
    assert torch.equal(runtime.cpu(), updated_scale)
    assert torch.equal(reciprocal.cpu(), torch.exp2(127 - updated_scale.float()).bfloat16())
    assert (layer._v_cache_scale.data_ptr(), layer.v_cache_scale_float_reciprocal.data_ptr()) == addresses

    allocator.discard(("kv_cache",))
    allocator.wake_up(tags=["kv_cache"])
    v_scale_cache.zero_()
    torch.npu.synchronize()

    runner.restore_c8_mxfp_v_scale_caches()
    torch.npu.synchronize()
    expected = updated_scale.view(_NUM_KV_HEADS, _V_DIM // 16, 1, 16, 1).expand_as(initial_v_scale_cpu)
    assert torch.equal(v_scale_cache.detach().cpu(), expected)


def run_in_spawned_process(target) -> None:
    """Isolate CaMemAllocator singleton and VMM mappings per test."""
    if not torch.npu.is_available():
        pytest.skip("requires an Ascend NPU")
    ctx = multiprocessing.get_context("spawn")
    proc = ctx.Process(target=target)
    proc.start()
    proc.join(timeout=120)
    if proc.is_alive():
        proc.kill()
        proc.join()
        pytest.fail(f"{target.__name__} timed out after 120s")
    assert proc.exitcode == 0, f"{target.__name__} failed with exit code {proc.exitcode}"
