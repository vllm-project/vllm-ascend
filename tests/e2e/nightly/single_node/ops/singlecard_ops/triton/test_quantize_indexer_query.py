# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from unittest.mock import patch

import pytest
import torch
import torch_npu  # noqa: F401

import vllm_ascend.ops.triton.quantize_indexer_query as qli
from vllm_ascend.device.device_config import get_ascend_device_type
from vllm_ascend.device.hardware import AscendDeviceType
from vllm_ascend.ops.triton.quantize_indexer_query import quantize_indexer_query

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
        (15, 1),
        (16, 1),
        (17, 1),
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


@torch.inference_mode()
def test_quantize_indexer_query_uneven_grid(monkeypatch):
    # Five tiles need only three programs. The last tile has one valid row.
    monkeypatch.setattr(qli, "get_vectorcore_num", lambda: 4)
    query = torch.randn(65, 1, 128, dtype=torch.bfloat16, device="npu")
    with patch.object(qli, "_QUANTIZE_INDEXER_QUERY_KERNEL", wraps=qli._QUANTIZE_INDEXER_QUERY_KERNEL) as launch:
        assert_quantized_equal(query, reference(query))
    launch.assert_called_once()
    assert launch.call_args.kwargs["grid_size"] == 3
    assert launch.call_args.kwargs["blocks_per_core"] == 2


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
