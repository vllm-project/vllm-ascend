# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project.

from contextlib import ExitStack

import pytest
import torch

from vllm_ascend.device.device_config import is_950
from vllm_ascend.models.deepseek_v41.engram.npu import CHUNK_ROWS, HostUvaBuffer
from vllm_ascend.ops.triton.engram_lookup import gather_flash_engram_rows


@pytest.mark.parametrize("tokens", [1, 48])
def test_hy4_mapped_bf16_engram_writes_decode_graph_buffer(tokens):
    if not is_950():
        pytest.skip("HY4 mapped Decode lookup requires Ascend 950")

    device = torch.device("npu", torch.npu.current_device())
    rows, width = 128, 96
    vocab_start, head_start, head_end = 23, 1, 17
    weight = torch.randn((rows, width), generator=torch.Generator().manual_seed(42)).bfloat16()
    ids = torch.arange(18, dtype=torch.int32).repeat(tokens, 1) + vocab_start
    ids[:, 1] = -1
    ids[:, 2] = vocab_start - 1
    ids[:, 3] = vocab_start + rows
    selected = ids[:, head_start:head_end]
    expected = weight[(selected.long() - vocab_start).clamp(0, rows - 1)].float()
    expected.masked_fill_(selected.unsqueeze(-1) < 0, 0)

    graph_buffer = torch.empty((tokens + 1, head_end - head_start, width), device=device, dtype=torch.float32)
    graph_buffer.fill_(float("nan"))
    output = graph_buffer[:tokens]
    owner = torch.nn.Module()
    with ExitStack() as stack:
        mapped = HostUvaBuffer(weight.shape, weight.dtype, device, "test_weight", owner)
        stack.callback(mapped.close)
        mapped.tensor.copy_(weight)
        actual = gather_flash_engram_rows(
            ids.to(device),
            mapped.ptrs,
            None,
            head_start,
            head_end,
            vocab_start,
            vocab_start + rows,
            width=width,
            chunk_rows=CHUNK_ROWS,
            contiguous_bf16=True,
            out=output,
        )
        assert actual is output
        assert torch.equal(output.cpu().view(torch.int32), expected.view(torch.int32))
        assert torch.isnan(graph_buffer[-1].cpu()).all()
