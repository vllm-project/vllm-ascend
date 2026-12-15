# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.

import pytest
import torch
import torch_npu  # noqa: F401 - registers the NPU backend


@pytest.fixture(scope="module", autouse=True)
def require_ascend_950():
    if not torch.npu.is_available() or "950" not in torch.npu.get_device_name(0):
        pytest.skip("MXFP group quantization requires Ascend 950")


def quantize(x, group_index):
    from cann_ops_nn import swiglu_group_quant

    return swiglu_group_quant(x, group_index=group_index, dst_type=292, quant_mode=1, round_scale=True)[:2]


def check_reference(x, quantized, scale, valid_rows):
    gate, up = x[:valid_rows].cpu().float().chunk(2, dim=-1)
    reference = torch.nn.functional.silu(gate) * up
    exponents = scale[:valid_rows].view(torch.uint8).cpu().reshape(valid_rows, -1).float() - 127
    reconstructed = quantized[:valid_rows].cpu().float() * torch.exp2(exponents).repeat_interleave(32, dim=-1)
    assert torch.isfinite(reconstructed).all()
    # E4M3 quantization and the BF16 activation intermediate both round values.
    assert torch.linalg.vector_norm(reconstructed - reference) / torch.linalg.vector_norm(reference) < 0.05


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("width", [128, 256, 512, 640, 768])
@pytest.mark.parametrize("valid_rows", [7, 440])
@torch.inference_mode()
def test_mxfp_tail_repeatability(dtype, width, valid_rows):
    x = torch.randn(5120, 2 * width, device="npu", dtype=dtype)
    group_index = torch.tensor([valid_rows], device="npu", dtype=torch.int64)
    expected = None
    for _ in range(4):
        quantized, scale = quantize(x, group_index)
        current = quantized[:valid_rows].view(torch.uint8).cpu().clone()
        if expected is not None:
            torch.testing.assert_close(current, expected, rtol=0, atol=0)
        expected = current
        check_reference(x, quantized, scale, valid_rows)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@torch.inference_mode()
def test_mxfp_tail_graph_replay(dtype):
    valid_rows = 440
    x = torch.randn(5120, 1280, device="npu", dtype=dtype)
    group_index = torch.tensor([valid_rows], device="npu", dtype=torch.int64)
    for _ in range(3):
        quantize(x, group_index)
    torch.npu.synchronize()
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        quantized, scale = quantize(x, group_index)
    for _ in range(3):
        x.copy_(torch.randn_like(x))
        graph.replay()
        expected = quantized[:valid_rows].view(torch.uint8).cpu().clone()
        check_reference(x, quantized, scale, valid_rows)
        graph.replay()
        torch.testing.assert_close(quantized[:valid_rows].view(torch.uint8).cpu(), expected, rtol=0, atol=0)
