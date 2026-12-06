# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Compare fused SWA writes with the production RoPE and scatter operators."""

import pytest
import torch

from vllm_ascend.attention.dsa_v41 import scatter_cache_sk
from vllm_ascend.device.device_op import DeviceOperator
from vllm_ascend.ops.triton.dsv41_swa_rope import can_store_swa_with_rope, store_swa_with_rope


@pytest.mark.parametrize("num_tokens", [1, 7, 8, 9, 384])
@pytest.mark.parametrize("auxiliary", [False, True])
@torch.inference_mode()
def test_swa_rope_scatter_exact(num_tokens, auxiliary):
    torch.manual_seed(42)
    head_dim, nope_dim, block_size = 512, 448, 128
    kv = torch.randn(num_tokens, head_dim, dtype=torch.bfloat16, device="npu")
    angles = torch.randn(num_tokens, 1, 1, head_dim - nope_dim, device="npu")
    cos, sin = angles.cos(), angles.sin()
    # Use distinct slots across page boundaries and a PAD row; no duplicate writes.
    linear_slots = torch.arange(num_tokens, device="npu", dtype=torch.int32)
    slots = torch.stack((linear_slots // block_size, linear_slots % block_size), dim=-1)
    if num_tokens > 1:
        slots[-1] = -1
    cache = torch.full((4, block_size, 1, head_dim), -3.0, device="npu", dtype=torch.bfloat16)
    expected = cache.clone()
    rotated = kv.clone().view(num_tokens, 1, head_dim)
    DeviceOperator.apply_partial_rotary_inplace(rotated, cos, sin, start=nope_dim, end=head_dim)
    scatter_cache_sk(expected, slots, rotated.squeeze(1))
    assert can_store_swa_with_rope(kv, cos, sin, cache, slots, head_dim, nope_dim)
    main = torch.npu.current_stream()
    stream = torch.npu.Stream() if auxiliary else main
    stream.wait_stream(main)
    with torch.npu.stream(stream):
        store_swa_with_rope(kv, cos, sin, cache, slots, head_dim=head_dim, nope_head_dim=nope_dim)
    if auxiliary:
        # Independent work may run while the auxiliary cache write is in flight.
        independent = kv.float().square().sum()
        main.wait_stream(stream)
        assert torch.isfinite(independent).item()
    torch.testing.assert_close(cache, expected, rtol=0, atol=0)
