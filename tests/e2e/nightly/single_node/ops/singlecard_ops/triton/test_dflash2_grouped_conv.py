# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Single-card NPU accuracy and ACLGraph replay test for ascend_dflash2_grouped_conv."""

import pytest
import torch
from vllm.model_executor.models.qwen3_dflash2 import dflash2_grouped_conv

from vllm_ascend.ops.triton.spec_decode.dflash2_grouped_conv import ascend_dflash2_grouped_conv


@pytest.mark.parametrize(
    ("num_rows", "block_size"),
    [(8, 8), (32, 8), (64, 8), (128, 8), (256, 8), (64, 7), (13, 8)],
)
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_ascend_dflash2_grouped_conv_parity_and_aclgraph(
    num_rows: int, block_size: int, dtype: torch.dtype
) -> None:
    device = "npu:0"
    group_size, hidden_size, taps = 16, 2048, 2
    num_groups = hidden_size // group_size
    torch.manual_seed(42)
    x = torch.randn(num_rows, hidden_size, device=device, dtype=dtype)
    delta = torch.randn(num_rows, taps, num_groups, device=device, dtype=dtype)
    base = torch.randn(taps, hidden_size, device=device, dtype=dtype)

    ref = dflash2_grouped_conv(x, delta, base, block_size, group_size)
    out = ascend_dflash2_grouped_conv(x, delta, base, block_size, group_size)
    assert torch.equal(out, ref)

    # Verify ACLGraph capture and in-place input mutation replay.
    stream = torch.npu.Stream()
    stream.wait_stream(torch.npu.current_stream())
    with torch.npu.stream(stream):
        ascend_dflash2_grouped_conv(x, delta, base, block_size, group_size)
    torch.npu.current_stream().wait_stream(stream)
    torch.npu.synchronize()

    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        graph_out = ascend_dflash2_grouped_conv(x, delta, base, block_size, group_size)
    x.copy_(torch.randn_like(x))
    delta.copy_(torch.randn_like(delta))
    graph.replay()
    torch.npu.synchronize()
    ref2 = dflash2_grouped_conv(x, delta, base, block_size, group_size)
    assert torch.equal(graph_out, ref2)
