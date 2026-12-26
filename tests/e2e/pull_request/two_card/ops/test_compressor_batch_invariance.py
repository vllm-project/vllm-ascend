# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest
import torch
import torch_npu  # noqa: F401

from vllm_ascend.device.device_config import get_ascend_device_type
from vllm_ascend.device.hardware import AscendDeviceType


@pytest.mark.skipif(get_ascend_device_type() != AscendDeviceType.A3, reason="Exercises the A3 TND compressor")
@pytest.mark.parametrize("ratio,head_dim", [(4, 128), (4, 512), (128, 512)])
@torch.inference_mode()
def test_compressor_level3_batch_invariance(ratio, head_dim):
    # The last 32 tokens complete a compression group for both ratios.
    # Going from one to 64 requests changes the D tiling in SetBaseSize.
    batch, tokens, hidden = 64, 32, 4096
    pages, page_size = 4, 64
    start = pages * page_size - tokens
    coff = 2 if ratio == 4 else 1
    width = coff * head_dim
    generator = torch.Generator().manual_seed(137)

    def rand(*shape, dtype=torch.float32):
        return torch.randn(shape, generator=generator, device="cpu").to(device="npu", dtype=dtype)

    x = rand(batch * tokens, hidden, dtype=torch.bfloat16)
    wkv = rand(width, hidden, dtype=torch.bfloat16)
    wgate = rand(width, hidden, dtype=torch.bfloat16)
    ape = rand(ratio, width)
    norm = rand(head_dim)
    initial = rand(batch * pages, page_size, 2 * width)

    def run(n):
        state = initial[: n * pages].clone()
        table = torch.arange(n * pages, dtype=torch.int32, device="npu").view(n, pages)
        cu = torch.arange(n + 1, dtype=torch.int32, device="npu") * tokens
        starts = torch.full((n,), start, dtype=torch.int32, device="npu")
        cos = torch.ones((n * tokens // ratio + n, 64), dtype=torch.float32, device="npu")
        out = torch.ops._C_ascend.compressor(
            x[: n * tokens],
            wkv,
            wgate,
            state,
            ape,
            norm,
            torch.zeros_like(cos),
            cos,
            state_block_table=table,
            cu_seqlens=cu,
            seqused=None,
            start_pos=starts,
            rope_head_dim=64,
            cmp_ratio=ratio,
            coff=coff,
            norm_eps=1e-6,
            rotary_mode=2,
            cache_mode=1,
        )
        # Ignore unused output capacity, but check every state byte of request zero.
        rows = (start + tokens) // ratio - start // ratio
        return out[:rows].cpu(), state[:pages].cpu()

    previous = torch.npu._get_deterministic_level()
    try:
        torch.npu.set_deterministic_level(3)
        single, single_state = run(1)
        batched, batched_state = run(batch)
    finally:
        torch.npu.set_deterministic_level(previous)

    assert torch.equal(single.view(torch.uint8), batched.view(torch.uint8))
    assert torch.equal(single_state.view(torch.uint8), batched_state.view(torch.uint8))
