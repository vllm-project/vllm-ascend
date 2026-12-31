# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest
import torch
import torch_npu  # noqa: F401

from vllm_ascend.device.device_config import get_ascend_device_type
from vllm_ascend.device.hardware import AscendDeviceType
from vllm_ascend.ops.triton.kda.output_writeback import write_recurrent_output


@pytest.mark.skipif(
    get_ascend_device_type() not in (AscendDeviceType.A2, AscendDeviceType.A3), reason="Requires Ascend A2/A3"
)
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
@torch.inference_mode()
def test_recurrent_writeback_dp_padding_graph_replay(dtype):
    torch.manual_seed(1024)
    source_tokens, output_tokens, heads = 63, 1771, 16
    # Reproduce the DP fault: put the source at the allocation end, so an
    # invalid fully masked load cannot hide inside its own mapped storage.
    storage = torch.full((1024 * 1024,), -9, device="npu", dtype=dtype)
    source = storage[-source_tokens * heads * 128 :].view(1, source_tokens, heads, 128)
    output = torch.empty((1, output_tokens, heads, 128), device="npu", dtype=dtype)
    ends = torch.tensor([0, source_tokens], device="npu", dtype=torch.int32)
    source.normal_()
    write_recurrent_output(source, output, ends)
    torch.npu.synchronize()
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        write_recurrent_output(source, output, ends)

    for valid_tokens in [source_tokens, source_tokens // 2, 0]:
        source.normal_()
        source[:, valid_tokens:] = float("nan")
        ends[-1:].fill_(valid_tokens)
        output.fill_(float("nan"))
        expected = torch.zeros(output.shape, dtype=dtype)
        expected[:, :valid_tokens].copy_(source[:, :valid_tokens].cpu())

        graph.replay()

        torch.testing.assert_close(output.cpu(), expected, rtol=0, atol=0)
