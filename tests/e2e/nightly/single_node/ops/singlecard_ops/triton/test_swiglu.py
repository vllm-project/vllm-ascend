# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest
import torch
import torch_npu
from vllm.triton_utils import HAS_TRITON

from vllm_ascend.ops.triton.activation.swiglu import swiglu_triton

pytestmark = pytest.mark.skipif(not HAS_TRITON, reason="requires Triton")

# Unified operator accuracy criteria: (rtol, atol, max_abs_error).
TOLERANCES = {
    torch.bfloat16: (2**-6, 2**-6, 1.0),
    torch.float16: (2**-9, 2**-9, 0.1),
}


def _reference(x: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    gate = x[..., :half].float()
    up = x[..., half:].float()
    return (torch.nn.functional.silu(gate) * up).to(x.dtype)


def _assert_accuracy(actual: torch.Tensor, expected: torch.Tensor, dtype: torch.dtype) -> None:
    rtol, atol, max_abs_error = TOLERANCES[dtype]
    diff = (actual.float() - expected.float()).abs()
    tolerance = atol + rtol * expected.float().abs()
    assert (diff <= tolerance).float().mean().item() >= 0.99
    assert diff.max().item() <= max_abs_error


@pytest.mark.parametrize(
    "num_tokens,half,dtype",
    [
        # Qwen3-8B dense MLP (intermediate_size=12288), decode and prefill.
        (16, 12288, torch.bfloat16),
        (1032, 12288, torch.bfloat16),
        # Qwen3.5-4B dense MLP (intermediate_size=9216), decode and prefill.
        (1, 9216, torch.bfloat16),
        (2, 9216, torch.bfloat16),
        (16, 9216, torch.bfloat16),
        (1032, 9216, torch.bfloat16),
        # FP16 models.
        (16, 12288, torch.float16),
        (10, 9216, torch.float16),
        # Masked tail widths: partial BLOCK_N tile and non-multiple-of-16 width.
        (17, 1152, torch.bfloat16),
        (3, 1000, torch.bfloat16),
        (5, 128, torch.float16),
        (16, 64, torch.bfloat16),
    ],
)
@torch.inference_mode()
def test_swiglu_accuracy(num_tokens, half, dtype):
    torch.manual_seed(num_tokens * 131 + half)
    x = (torch.randn(num_tokens, 2 * half, dtype=torch.float32, device="npu") * 0.5).to(dtype)

    actual = swiglu_triton(x)
    assert actual.shape == (num_tokens, half)
    assert actual.dtype == dtype
    assert actual.is_contiguous()

    _assert_accuracy(actual, _reference(x), dtype)
    _assert_accuracy(actual, torch_npu.npu_swiglu(x), dtype)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@torch.inference_mode()
def test_swiglu_leading_dimensions_and_contiguous_fallback(dtype):
    torch.manual_seed(7)
    x = (torch.randn(2, 8, 2 * 9216, dtype=torch.float32, device="npu") * 0.5).to(dtype)
    actual = swiglu_triton(x)
    assert actual.shape == (2, 8, 9216)
    _assert_accuracy(actual, _reference(x), dtype)

    # Strided views are materialized before the kernel launch.
    non_contiguous = x.transpose(0, 1)
    actual = swiglu_triton(non_contiguous)
    assert actual.shape == (8, 2, 9216)
    _assert_accuracy(actual, _reference(non_contiguous), dtype)


@torch.inference_mode()
def test_swiglu_extreme_values():
    for dtype in (torch.bfloat16, torch.float16):
        torch.manual_seed(11)
        x = (torch.randn(16, 2 * 9216, dtype=torch.float32, device="npu") * 20.0).to(dtype)
        actual = swiglu_triton(x)
        _assert_accuracy(actual, _reference(x), dtype)
        _assert_accuracy(actual, torch_npu.npu_swiglu(x), dtype)


@torch.inference_mode()
def test_swiglu_empty_inputs():
    for shape in ((0, 2 * 9216), (4, 0)):
        x = torch.empty(shape, dtype=torch.bfloat16, device="npu")
        actual = swiglu_triton(x)
        assert actual.shape == shape[:-1] + (shape[-1] // 2,)
        assert actual.dtype == torch.bfloat16


@torch.inference_mode()
def test_swiglu_graph_replay():
    torch.manual_seed(3)
    x = (torch.randn(16, 2 * 9216, dtype=torch.float32, device="npu") * 0.5).to(torch.bfloat16)
    swiglu_triton(x)
    torch.npu.synchronize()

    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        captured = swiglu_triton(x)
    for step in range(2):
        torch.manual_seed(100 + step)
        x.copy_((torch.randn(16, 2 * 9216, dtype=torch.float32, device="npu") * 0.5).to(torch.bfloat16))
        graph.replay()
        torch.npu.synchronize()
        _assert_accuracy(captured, _reference(x), torch.bfloat16)
        _assert_accuracy(captured, torch_npu.npu_swiglu(x), torch.bfloat16)
