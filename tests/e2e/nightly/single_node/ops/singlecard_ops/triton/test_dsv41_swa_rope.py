# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Compare Atlas A3 fused SWA RoPE+scatter writes with production operators at 0-ULP."""

import pytest
import torch
import torch_npu  # noqa: F401

from vllm_ascend.attention.dsa_v41 import scatter_cache_sk
from vllm_ascend.device.device_config import get_ascend_device_type
from vllm_ascend.device.device_op import DeviceOperator
from vllm_ascend.device.hardware import AscendDeviceType
from vllm_ascend.ops.triton.dsv41_swa_rope import can_store_swa_with_rope, store_swa_with_rope

if get_ascend_device_type() != AscendDeviceType.A3:
    pytestmark = pytest.mark.skip(reason="dsv41_swa_rope targets Atlas A3 SWA auxiliary-stream budgeting")


def _run_production_reference(
    kv: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    slots: torch.Tensor,
    cache_init: torch.Tensor,
    nope_dim: int,
    head_dim: int,
) -> torch.Tensor:
    expected = cache_init.clone()
    rotated = kv.clone().contiguous().view(kv.shape[0], 1, head_dim)
    DeviceOperator.apply_partial_rotary_inplace(
        rotated, cos.contiguous(), sin.contiguous(), start=nope_dim, end=head_dim
    )
    scatter_cache_sk(expected, slots.to(torch.int32).contiguous(), rotated.squeeze(1))
    return expected


@pytest.mark.parametrize("num_tokens", [1, 6, 7, 8, 9, 24, 96, 384])
@pytest.mark.parametrize("auxiliary", [False, True])
@pytest.mark.parametrize("slot_dtype", [torch.int32, torch.int64])
@torch.inference_mode()
def test_swa_rope_scatter_exact(num_tokens, auxiliary, slot_dtype):
    torch.manual_seed(42 + num_tokens)
    head_dim, nope_dim, block_size = 512, 448, 128
    kv = torch.randn(num_tokens, head_dim, dtype=torch.bfloat16, device="npu")
    angles = torch.randn(num_tokens, 1, 1, head_dim - nope_dim, device="npu")
    cos, sin = angles.cos(), angles.sin()
    linear_slots = torch.arange(num_tokens, device="npu", dtype=slot_dtype)
    slots = torch.stack((linear_slots // block_size, linear_slots % block_size), dim=-1)
    if num_tokens > 1:
        slots[-1] = -1
        if num_tokens >= 8:
            slots[num_tokens // 2, 0] = -1
    cache = torch.full((4, block_size, 1, head_dim), -3.0, device="npu", dtype=torch.bfloat16)
    expected = _run_production_reference(kv, cos, sin, slots, cache, nope_dim, head_dim)
    assert can_store_swa_with_rope(kv, cos, sin, cache, slots, head_dim, nope_dim)
    main = torch.npu.current_stream()
    stream = torch.npu.Stream() if auxiliary else main
    stream.wait_stream(main)
    with torch.npu.stream(stream):
        store_swa_with_rope(kv, cos, sin, cache, slots, head_dim=head_dim, nope_head_dim=nope_dim)
    if auxiliary:
        independent = kv.float().square().sum()
        main.wait_stream(stream)
        assert torch.isfinite(independent).item()
    torch.testing.assert_close(cache.cpu(), expected.cpu(), rtol=0, atol=0)


@torch.inference_mode()
def test_swa_rope_scatter_noncontiguous_outer_strides_exact():
    torch.manual_seed(99)
    num_tokens, head_dim, nope_dim, block_size = 24, 512, 448, 128
    kv_backing = torch.randn(num_tokens, head_dim + 32, dtype=torch.bfloat16, device="npu")
    kv = kv_backing[:, :head_dim]
    angles_backing = torch.randn(num_tokens, 2, 1, head_dim - nope_dim, device="npu")
    cos = angles_backing.cos()[:, :1]
    sin = angles_backing.sin()[:, :1]
    assert not kv.is_contiguous() and kv.stride(-1) == 1
    assert not cos.is_contiguous() and cos.stride(-1) == 1

    backing_cache = torch.full((4, block_size + 4, 1, head_dim), -5.0, device="npu", dtype=torch.bfloat16)
    cache = backing_cache[:, :block_size]
    flat_slots = torch.randperm(4 * block_size, device="npu")[:num_tokens].to(torch.int32)
    slots_backing = torch.zeros((num_tokens, 4), dtype=torch.int32, device="npu")
    slots_backing[:, 0] = flat_slots // block_size
    slots_backing[:, 2] = flat_slots % block_size
    slots_backing[3, 0] = -1
    slots = slots_backing[:, ::2]
    assert not slots.is_contiguous()

    expected_backing = backing_cache.clone()
    expected_view = expected_backing[:, :block_size]
    rotated = kv.contiguous().clone().view(num_tokens, 1, head_dim)
    DeviceOperator.apply_partial_rotary_inplace(
        rotated, cos.contiguous(), sin.contiguous(), start=nope_dim, end=head_dim
    )
    for row_idx, (page, off) in enumerate(slots.cpu().tolist()):
        if page >= 0 and off >= 0:
            expected_view[page, off, 0].copy_(rotated[row_idx, 0])

    assert can_store_swa_with_rope(kv, cos, sin, cache, slots, head_dim, nope_dim)
    store_swa_with_rope(kv, cos, sin, cache, slots, head_dim=head_dim, nope_head_dim=nope_dim)
    torch.npu.synchronize()
    torch.testing.assert_close(backing_cache.cpu(), expected_backing.cpu(), rtol=0, atol=0)


@pytest.mark.parametrize("num_tokens", [6, 24, 384])
@torch.inference_mode()
def test_swa_rope_scatter_npugraph_replay_exact(num_tokens):
    torch.manual_seed(131 + num_tokens)
    head_dim, nope_dim, block_size = 512, 448, 128
    kv = torch.randn(num_tokens, head_dim, dtype=torch.bfloat16, device="npu")
    angles = torch.randn(num_tokens, 1, 1, head_dim - nope_dim, device="npu")
    cos, sin = angles.cos(), angles.sin()
    slots = torch.full((num_tokens, 2), -1, dtype=torch.int32, device="npu")
    cache = torch.full((4, block_size, 1, head_dim), -7.0, device="npu", dtype=torch.bfloat16)

    store_swa_with_rope(kv, cos, sin, cache, slots, head_dim=head_dim, nope_head_dim=nope_dim)
    torch.npu.synchronize()
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph, capture_error_mode="thread_local", auto_dispatch_capture=True):
        store_swa_with_rope(kv, cos, sin, cache, slots, head_dim=head_dim, nope_head_dim=nope_dim)

    for step in range(2):
        kv.copy_(torch.randn_like(kv))
        new_angles = torch.randn_like(angles)
        cos.copy_(new_angles.cos())
        sin.copy_(new_angles.sin())
        perm = torch.randperm(4 * block_size, device="npu", dtype=torch.int32)[:num_tokens]
        new_slots = torch.stack((perm // block_size, perm % block_size), dim=-1)
        new_slots[::5] = -1
        slots.copy_(new_slots)
        cache.fill_(-7.0 - step)
        expected = _run_production_reference(kv, cos, sin, slots, cache, nope_dim, head_dim)
        graph.replay()
        torch.npu.synchronize()
        torch.testing.assert_close(cache.cpu(), expected.cpu(), rtol=0, atol=0)
