# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Unit tests for Ascend HierarchicalLMHead fused sparse scoring."""

import pytest
import torch

import vllm_ascend.triton_kernel_overrides as kernel_overrides
from vllm_ascend.ops.triton.spec_decode.hierarchical_lm_head import (
    _select_tiling,
    selected_logits,
)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
@pytest.mark.parametrize("sel_dtype", [torch.int32, torch.int64])
def test_selected_logits_cpu_fallback_and_non_contiguous(dtype, sel_dtype):
    torch.manual_seed(0)
    w = torch.randn(37, 25, dtype=dtype)[::2, ::2]
    sel = torch.randint(0, 19, (6, 10), dtype=sel_dtype)[::2, ::2]
    h = torch.randn(6, 25, dtype=dtype)[::2, ::2]
    torch.testing.assert_close(selected_logits(w, sel, h), (w[sel] * h[:, None, :]).sum(-1))


@pytest.mark.parametrize("shape", [(0, 8, 16), (4, 0, 16), (4, 8, 0)])
def test_selected_logits_empty_dimensions(shape):
    num_tokens, num_selected, hidden_size = shape
    out = selected_logits(
        torch.randn(16, hidden_size),
        torch.zeros((num_tokens, num_selected), dtype=torch.long),
        torch.randn(num_tokens, hidden_size),
    )
    assert out.shape == (num_tokens, num_selected) and out.dtype == torch.float32
    if hidden_size == 0:
        torch.testing.assert_close(out, torch.zeros((num_tokens, num_selected)))


def test_selected_logits_validates_shapes():
    w, sel, h = torch.randn(8, 4), torch.zeros((2, 3), dtype=torch.long), torch.randn(2, 4)
    with pytest.raises(ValueError, match="2D tensors"):
        selected_logits(w.unsqueeze(0), sel, h)
    with pytest.raises(ValueError, match="Incompatible shapes"):
        selected_logits(w, torch.zeros((3, 3), dtype=torch.long), h)
    with pytest.raises(ValueError, match="Incompatible shapes"):
        selected_logits(torch.randn(8, 5), sel, h)


@pytest.mark.parametrize(
    ("hidden_size", "element_size", "expected"),
    [
        (64, 2, (16, 64, True)),
        (128, 2, (16, 128, True)),
        (256, 2, (16, 256, True)),
        (2560, 2, (16, 512, True)),
        (4096, 2, (16, 512, True)),
        (5376, 2, (16, 1024, False)),
        (5376, 4, (16, 512, True)),
    ],
)
def test_select_tiling(hidden_size, element_size, expected):
    assert _select_tiling(hidden_size, element_size) == expected


def test_hierarchical_lm_head_overrides_respects_module_presence(monkeypatch):
    target_key = "vllm.model_executor.layers.hierarchical_lm_head.selected_logits"
    monkeypatch.setattr(kernel_overrides, "find_spec", lambda _: object())
    assert kernel_overrides._hierarchical_lm_head_overrides() == {target_key: selected_logits}
    monkeypatch.setattr(kernel_overrides, "find_spec", lambda _: None)
    assert kernel_overrides._hierarchical_lm_head_overrides() == {}
