# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from types import SimpleNamespace

import pytest
import torch
import torch_npu

from vllm_ascend.device.device_config import check_ascend_device_type, is_950
from vllm_ascend.models.qwen4_exp.ple_quant import AscendPLEResidentFp8EmbeddingMethod


def test_resident_e4m3_ple_lookup_on_ascend_950():
    if not torch_npu.npu.is_available() or not is_950():
        pytest.skip("E4M3 PLE lookup requires Ascend 950")
    check_ascend_device_type()

    method = AscendPLEResidentFp8EmbeddingMethod()
    codes = torch.arange(256, dtype=torch.int16).to(torch.uint8).reshape(4, 64)
    weights = codes.view(torch.float8_e4m3fn)
    scale = torch.tensor([0.75])
    first_ids = torch.tensor([[2, 0], [3, 1]], dtype=torch.int32)
    second_ids = torch.tensor([[1, 3], [0, 2]], dtype=torch.int32)
    layer = SimpleNamespace(weight=weights.to("npu"), weight_scale=scale.to("npu"))
    static_ids = first_ids.to("npu")

    output = method.dequantize(layer, method.embedding(layer, static_ids), torch.bfloat16)
    expected = weights.float()[first_ids].bfloat16() * scale.bfloat16()
    torch.testing.assert_close(output.cpu(), expected, rtol=0, atol=0, equal_nan=True)

    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        captured = method.dequantize(layer, method.embedding(layer, static_ids), torch.bfloat16)

    for ids in (first_ids, second_ids):
        static_ids.copy_(ids)
        graph.replay()
        expected = weights.float()[ids].bfloat16() * scale.bfloat16()
        torch.testing.assert_close(captured.cpu(), expected, rtol=0, atol=0, equal_nan=True)
