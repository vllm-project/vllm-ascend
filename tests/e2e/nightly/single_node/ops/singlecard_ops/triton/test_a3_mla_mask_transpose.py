# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import torch

from vllm_ascend.ops.triton.a3_mla_mask_transpose import try_mask_transpose


@torch.inference_mode()
def test_mask_transpose_replays_changed_rows():
    shape = (8, 6, 512)
    output = torch.zeros(shape, device="npu", dtype=torch.bfloat16)
    mask = torch.zeros(shape[0], device="npu", dtype=torch.bool)
    assert try_mask_transpose(output[:7], mask[:7]) is None
    assert try_mask_transpose(output, mask.repeat(2)[::2]) is None
    assert try_mask_transpose(output, mask) is not None

    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        actual = try_mask_transpose(output, mask)
    assert actual is not None and actual.is_contiguous()

    for bits in (0x00, 0x55, 0xAA, 0xFF):
        rows = (bits & (1 << torch.arange(8))).bool()
        values = (torch.arange(output.numel()) + bits).reshape(shape).bfloat16()
        values[:, 0, :4] = torch.tensor([-0.0, 0.0, float("nan"), float("inf")])
        output.copy_(values)
        mask.copy_(rows)
        graph.replay()
        expected = values.masked_fill(rows[:, None, None], 0).transpose(0, 1)
        assert torch.equal(actual.view(torch.int16).cpu(), expected.view(torch.int16)), bits
