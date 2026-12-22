# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest
import torch
import torch_npu  # noqa: F401

from vllm_ascend.device.device_config import get_ascend_device_type
from vllm_ascend.device.hardware import AscendDeviceType
from vllm_ascend.ops.triton.quantize_indexer_query import (
    launch_fused_indexer_quant_and_weights,
    quantize_indexer_query,
)

if get_ascend_device_type() == AscendDeviceType.A5:
    pytestmark = pytest.mark.skip


def reference(query):
    # Keep the oracle independent of NPU division near integer rounding ties.
    # Preserve FP32 division and FP16 scale rounding, as required by the kernel.
    query_fp32 = query.detach().cpu().float()
    scale = (query_fp32.abs().amax(-1) / 127.0).half().clamp_min_(2.0**-24)
    quantized = (query_fp32 / scale.float().unsqueeze(-1)).round().clamp(-127, 127).to(torch.int8)
    return quantized, scale


def assert_quantized_outputs_equal(actual, expected):
    quantized, scale = actual
    expected_quantized, expected_scale = expected
    assert quantized.is_contiguous()
    assert scale.is_contiguous()
    # Diagnose scale mismatches before checking the derived INT8 values.
    torch.testing.assert_close(scale.cpu(), expected_scale.cpu(), rtol=0, atol=0)
    torch.testing.assert_close(quantized.cpu(), expected_quantized.cpu(), rtol=0, atol=0)


def assert_quantized_equal(query, expected):
    assert_quantized_outputs_equal(quantize_indexer_query(query), expected)


@pytest.mark.parametrize(
    "tokens,heads",
    [
        (0, 32),
        (1, 32),
        (3, 64),
        (32, 32),
        (129, 32),
        (129, 64),
        (4096, 32),
        (4096, 64),
    ],
)
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
@torch.inference_mode()
def test_quantize_indexer_query(heads, tokens, dtype):
    torch.manual_seed(41)
    query = torch.randn(tokens, heads, 128, dtype=dtype, device="npu")
    original = query.clone()
    assert_quantized_equal(query, reference(query))
    torch.testing.assert_close(query, original, rtol=0, atol=0)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
@torch.inference_mode()
def test_quantize_indexer_query_rounding_and_scale(dtype):
    # Scale=1 exposes positive and negative ties. Other rows cover zero,
    # FP16 subnormal scales, scale rounding and FP16 scale overflow.
    query = torch.zeros(1, 32, 128, dtype=torch.float32)
    query[0, 0, :10] = torch.tensor([127, -127, 0.5, -0.5, 1.5, -1.5, 2.5, -2.5, 3.5, -3.5])
    query[0, 2] = query[0, 0] * 2.0**-24
    query[0, 3] = query[0, 0] * 2.0**-25
    query[0, 4] = torch.linspace(-1.001, 1.001, 128)
    query[0, 5] = torch.finfo(dtype).max
    # This exact FP16 scale exposes division-rounding differences at +/-63.5.
    near_tie_scale = torch.tensor(0x046E, dtype=torch.int16).view(torch.float16).float()
    query[0, 6, :3] = torch.tensor([127.0, 63.5, -63.5]) * near_tie_scale
    query = query.to(dtype).npu()
    expected = reference(query)
    torch.testing.assert_close(
        expected[0][0, 0, :10].cpu(), torch.tensor([127, -127, 0, 0, 2, -2, 2, -2, 4, -4], dtype=torch.int8)
    )
    if dtype == torch.float32:
        torch.testing.assert_close(expected[0][0, 6, :3], torch.tensor([127, 64, -64], dtype=torch.int8))
    assert_quantized_equal(query, expected)


@pytest.mark.parametrize("heads", [32, 64])
@torch.inference_mode()
def test_quantize_indexer_query_noncontiguous(heads):
    query = torch.randn(3, heads, 256, dtype=torch.bfloat16, device="npu")[..., ::2]
    assert not query.is_contiguous()
    assert_quantized_equal(query, reference(query))


@pytest.mark.parametrize("heads", [32, 64])
@pytest.mark.parametrize("tokens", [3, 129])
@torch.inference_mode()
def test_quantize_indexer_query_graph_replay(heads, tokens):
    query = torch.randn(tokens, heads, 128, dtype=torch.bfloat16, device="npu")
    quantize_indexer_query(query)
    torch.npu.synchronize()
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph, capture_error_mode="thread_local", auto_dispatch_capture=True):
        actual = quantize_indexer_query(query)
    pointers = tuple(output.data_ptr() for output in actual)
    for magnitude in (2.0, 1e-6, 0.0):
        query.copy_(torch.randn_like(query) * magnitude)
        expected = reference(query)
        graph.replay()
        torch.npu.synchronize()
        assert tuple(output.data_ptr() for output in actual) == pointers
        assert_quantized_outputs_equal(actual, expected)


def reference_fused(query: torch.Tensor, raw_weights: torch.Tensor, weights_scale: float):
    quantized, scale = reference(query)
    out_weights = (raw_weights.detach().cpu().float() * float(weights_scale)).to(torch.float16)
    return quantized, scale, out_weights


def existing_unfused_npu(query: torch.Tensor, raw_weights: torch.Tensor, weights_scale: float):
    quantized, scale = quantize_indexer_query(query)
    out_weights = (raw_weights.float() * float(weights_scale)).to(torch.float16)
    return quantized, scale, out_weights


def assert_fused_outputs_equal(actual, expected):
    quantized, scale, out_weights = actual
    expected_quantized, expected_scale, expected_weights = expected
    assert quantized.is_contiguous()
    assert scale.is_contiguous()
    assert out_weights.is_contiguous()
    torch.testing.assert_close(scale.cpu(), expected_scale.cpu(), rtol=0, atol=0)
    torch.testing.assert_close(quantized.cpu(), expected_quantized.cpu(), rtol=0, atol=0)
    torch.testing.assert_close(out_weights.cpu(), expected_weights.cpu(), rtol=0, atol=0)


@pytest.mark.parametrize(
    "tokens,heads",
    [
        (0, 32),
        (1, 32),
        (3, 7),  # 21 rows (non-multiple of BLOCK_ROWS=16), includes zero head check below
        (6, 32),
        (24, 32),
        (48, 32),
        (129, 32),
        (129, 64),
        (384, 32),
        (4096, 32),
    ],
)
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
@torch.inference_mode()
def test_fused_indexer_quant_and_weights(tokens, heads, dtype):
    torch.manual_seed(47)
    query = torch.randn(tokens, heads, 128, dtype=dtype, device="npu")
    if tokens == 3 and heads == 7:
        query[1, 3].zero_()
    raw_weights = torch.randn(tokens, heads, dtype=dtype, device="npu")
    weights_scale = 128.0**-0.5 * float(heads) ** -0.5
    original_query = query.clone()
    original_weights = raw_weights.clone()

    actual = launch_fused_indexer_quant_and_weights(query, raw_weights, weights_scale)
    assert_fused_outputs_equal(actual, reference_fused(query, raw_weights, weights_scale))
    assert_fused_outputs_equal(actual, existing_unfused_npu(query, raw_weights, weights_scale))
    if tokens == 3 and heads == 7:
        assert actual[1][1, 3].item() == pytest.approx(2.0**-24)
        assert torch.count_nonzero(actual[0][1, 3]).item() == 0
    torch.testing.assert_close(query, original_query, rtol=0, atol=0)
    torch.testing.assert_close(raw_weights, original_weights, rtol=0, atol=0)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
@torch.inference_mode()
def test_fused_indexer_quant_and_weights_rounding_and_scale(dtype):
    query = torch.zeros(1, 32, 128, dtype=torch.float32)
    query[0, 0, :10] = torch.tensor([127, -127, 0.5, -0.5, 1.5, -1.5, 2.5, -2.5, 3.5, -3.5])
    query[0, 2] = query[0, 0] * 2.0**-24
    query[0, 3] = query[0, 0] * 2.0**-25
    query[0, 4] = torch.linspace(-1.001, 1.001, 128)
    query[0, 5] = torch.finfo(dtype).max
    near_tie_scale = torch.tensor(0x046E, dtype=torch.int16).view(torch.float16).float()
    query[0, 6, :3] = torch.tensor([127.0, 63.5, -63.5]) * near_tie_scale
    raw_weights = torch.linspace(-4.0, 4.0, 32, dtype=torch.float32).view(1, 32)
    raw_weights[0, 1] = 0.0
    raw_weights[0, 2] = 2.0**-20

    query_npu = query.to(dtype).npu()
    weights_npu = raw_weights.to(dtype).npu()
    weights_scale = 128.0**-0.5 * 32.0**-0.5

    actual = launch_fused_indexer_quant_and_weights(query_npu, weights_npu, weights_scale)
    assert_fused_outputs_equal(actual, reference_fused(query_npu, weights_npu, weights_scale))
    assert_fused_outputs_equal(actual, existing_unfused_npu(query_npu, weights_npu, weights_scale))


@pytest.mark.parametrize("heads", [32, 64])
@torch.inference_mode()
def test_fused_indexer_quant_and_weights_noncontiguous(heads):
    query = torch.randn(3, heads, 256, dtype=torch.bfloat16, device="npu")[..., ::2]
    raw_weights = torch.randn(3, heads * 2, dtype=torch.bfloat16, device="npu")[:, ::2]
    assert not query.is_contiguous()
    assert not raw_weights.is_contiguous()
    weights_scale = 128.0**-0.5 * float(heads) ** -0.5
    actual = launch_fused_indexer_quant_and_weights(query, raw_weights, weights_scale)
    assert_fused_outputs_equal(actual, reference_fused(query, raw_weights, weights_scale))
    assert_fused_outputs_equal(actual, existing_unfused_npu(query, raw_weights, weights_scale))


@pytest.mark.parametrize("heads", [32, 64])
@pytest.mark.parametrize("tokens", [3, 24, 129])
@torch.inference_mode()
def test_fused_indexer_quant_and_weights_graph_replay(heads, tokens):
    weights_scale = 128.0**-0.5 * float(heads) ** -0.5
    query = torch.randn(tokens, heads, 128, dtype=torch.bfloat16, device="npu")
    raw_weights = torch.randn(tokens, heads, dtype=torch.bfloat16, device="npu")
    launch_fused_indexer_quant_and_weights(query, raw_weights, weights_scale)
    torch.npu.synchronize()

    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph, capture_error_mode="thread_local", auto_dispatch_capture=True):
        actual = launch_fused_indexer_quant_and_weights(query, raw_weights, weights_scale)
    pointers = tuple(output.data_ptr() for output in actual)
    for magnitude in (2.0, 1e-6, 0.0):
        query.copy_(torch.randn_like(query) * magnitude)
        raw_weights.copy_(torch.randn_like(raw_weights) * magnitude)
        expected_ref = reference_fused(query, raw_weights, weights_scale)
        expected_unfused = existing_unfused_npu(query, raw_weights, weights_scale)
        graph.replay()
        torch.npu.synchronize()
        assert tuple(output.data_ptr() for output in actual) == pointers
        assert_fused_outputs_equal(actual, expected_ref)
        assert_fused_outputs_equal(actual, expected_unfused)
