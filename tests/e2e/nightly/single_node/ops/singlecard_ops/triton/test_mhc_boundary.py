# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
"""Accuracy and graph coverage for the fused mHC sub-layer boundary."""

import gc

import pytest
import torch
import torch_npu  # noqa: F401

from vllm_ascend.device.device_config import get_ascend_device_type
from vllm_ascend.device.hardware import AscendDeviceType
from vllm_ascend.ops.triton.mhc_boundary import (
    MHC_MAX_HIDDEN_SIZE,
    mhc_boundary_norm,
    plan_mhc_boundary_parts,
)
from vllm_ascend.utils import bootstrap_custom_op_env, enable_custom_op

# The unfused reference calls the HcPost custom operator, so register the
# extension explicitly for standalone runs of this file.
bootstrap_custom_op_env()
import vllm_ascend.vllm_ascend_C  # type: ignore[import-untyped]  # noqa: F401, E402

enable_custom_op()

# DeepSeek V4.1 Flash runs four streams over hidden size 5120.
HC_MULT = 4
DSV41_FLASH_HIDDEN_SIZE = 5120
NORM_EPS = 1e-6
# Unified BF16 accuracy criteria for this operator type.
BF16_TOLERANCE = 2.0**-6
BF16_MAX_ABS_DIFF = 1.0
BF16_REQUIRED_PASS_RATE = 0.99

A3_ONLY = pytest.mark.skipif(
    get_ascend_device_type() != AscendDeviceType.A3,
    reason="The fused mHC boundary is enabled on Atlas A3",
)


@pytest.fixture(scope="module", autouse=True)
def _collect_garbage_after_module():
    yield
    gc.collect()


def _make_inputs(rows: int, hidden_size: int, hc_mult: int = HC_MULT, seed: int = 1024):
    torch.manual_seed(seed)
    device = torch.device("npu", torch.npu.current_device())
    comb = torch.rand(rows, hc_mult, hc_mult, dtype=torch.float32, device=device)
    return (
        torch.randn(rows, hidden_size, dtype=torch.bfloat16, device=device),
        torch.randn(rows, hc_mult, hidden_size, dtype=torch.bfloat16, device=device),
        # Injection weights follow ``2 * sigmoid(...)``, so they live in (0, 2).
        torch.rand(rows, hc_mult, dtype=torch.float32, device=device) * 2,
        # Inter-stream weights leave Sinkhorn column-normalized.
        comb / comb.sum(-2, keepdim=True),
        torch.rand(rows, hc_mult, dtype=torch.float32, device=device),
        torch.randn(hidden_size, dtype=torch.bfloat16, device=device),
    )


def _unfused(sublayer_out, residual, post, comb, pre_mix, weight):
    """Run the HcPost, HcPre collapse and RMSNorm sequence the kernel replaces."""
    updated = torch.ops._C_ascend.npu_hc_post(
        sublayer_out.unsqueeze(0),
        residual.unsqueeze(0),
        post.unsqueeze(0),
        comb.unsqueeze(0),
    ).squeeze(0)
    collapsed = (pre_mix.unsqueeze(-1) * updated.float()).sum(-2).to(sublayer_out.dtype)
    normalized, _ = torch_npu.npu_rms_norm(collapsed, weight, NORM_EPS)
    return updated, normalized


def _assert_bf16_close(actual: torch.Tensor, expected: torch.Tensor, name: str) -> None:
    actual = actual.cpu().float()
    expected = expected.cpu().float()
    absolute = (actual - expected).abs()
    magnitude = torch.maximum(actual.abs(), expected.abs())
    within = (absolute <= BF16_TOLERANCE) | (
        absolute / magnitude.clamp_min(torch.finfo(torch.float32).tiny) <= BF16_TOLERANCE
    )
    pass_rate = within.float().mean().item()
    max_absolute = absolute.max().item()
    assert max_absolute <= BF16_MAX_ABS_DIFF, f"{name}: max absolute difference {max_absolute}"
    assert pass_rate >= BF16_REQUIRED_PASS_RATE, (
        f"{name}: pass rate {pass_rate:.2%} is below {BF16_REQUIRED_PASS_RATE:.2%}; "
        f"max absolute difference {max_absolute}"
    )


@A3_ONLY
@torch.inference_mode()
@pytest.mark.parametrize(
    "rows",
    # Decode batches, odd token counts, tile edges and long-context prefill
    # chunks, including the sizes the A3 HcPostPreNorm fusion leaves unfused.
    [1, 2, 3, 4, 8, 16, 17, 32, 33, 64, 65, 128, 129, 255, 1024, 4096, 4097, 8192],
)
def test_mhc_boundary_matches_the_unfused_sequence(rows: int):
    inputs = _make_inputs(rows, DSV41_FLASH_HIDDEN_SIZE)
    updated, normalized = mhc_boundary_norm(*inputs, NORM_EPS)
    expected_updated, expected_normalized = _unfused(*inputs)

    assert updated.shape == (rows, HC_MULT, DSV41_FLASH_HIDDEN_SIZE)
    assert normalized.shape == (rows, DSV41_FLASH_HIDDEN_SIZE)
    assert updated.dtype == normalized.dtype == torch.bfloat16
    _assert_bf16_close(updated, expected_updated, "residual state")
    _assert_bf16_close(normalized, expected_normalized, "normalized sub-layer input")
    torch.npu.empty_cache()
    torch.npu.reset_peak_memory_stats()


@A3_ONLY
@torch.inference_mode()
@pytest.mark.parametrize(
    "hidden_size",
    # Every supported part plan: one full part, a power-of-two tail, a masked
    # tail, the widest part, and the maximum covered row.
    [1024, 2048, 4096, 5120, 6144, 7168, 8192, 1464, 5121],
)
def test_mhc_boundary_covers_every_part_plan(hidden_size: int):
    assert plan_mhc_boundary_parts(hidden_size) is not None
    inputs = _make_inputs(33, hidden_size)
    updated, normalized = mhc_boundary_norm(*inputs, NORM_EPS)
    expected_updated, expected_normalized = _unfused(*inputs)
    _assert_bf16_close(updated, expected_updated, "residual state")
    _assert_bf16_close(normalized, expected_normalized, "normalized sub-layer input")
    torch.npu.empty_cache()
    torch.npu.reset_peak_memory_stats()


@A3_ONLY
@torch.inference_mode()
def test_mhc_boundary_preserves_inputs():
    inputs = _make_inputs(65, DSV41_FLASH_HIDDEN_SIZE)
    originals = [tensor.clone() for tensor in inputs]
    mhc_boundary_norm(*inputs, NORM_EPS)
    for tensor, original in zip(inputs, originals):
        assert torch.equal(tensor, original)


@A3_ONLY
@torch.inference_mode()
def test_mhc_boundary_replays_in_a_graph_with_refreshed_inputs():
    inputs = _make_inputs(33, DSV41_FLASH_HIDDEN_SIZE)
    mhc_boundary_norm(*inputs, NORM_EPS)
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        captured_updated, captured_normalized = mhc_boundary_norm(*inputs, NORM_EPS)
    replacements = _make_inputs(33, DSV41_FLASH_HIDDEN_SIZE, seed=7)
    for tensor, replacement in zip(inputs, replacements):
        tensor.copy_(replacement)
    graph.replay()
    expected_updated, expected_normalized = _unfused(*inputs)
    _assert_bf16_close(captured_updated, expected_updated, "replayed residual state")
    _assert_bf16_close(captured_normalized, expected_normalized, "replayed sub-layer input")
    del graph
    gc.collect()
    torch.npu.empty_cache()


@A3_ONLY
@torch.inference_mode()
def test_mhc_boundary_rejects_uncovered_inputs():
    inputs = _make_inputs(3, 2048)
    with pytest.raises(ValueError, match="streams"):
        mhc_boundary_norm(*_make_inputs(3, 2048, hc_mult=2), NORM_EPS)
    with pytest.raises(ValueError, match="hidden size"):
        mhc_boundary_norm(*_make_inputs(3, MHC_MAX_HIDDEN_SIZE * 2), NORM_EPS)
    with pytest.raises(ValueError, match="contiguous"):
        mhc_boundary_norm(inputs[0].t().contiguous().t(), *inputs[1:], NORM_EPS)
