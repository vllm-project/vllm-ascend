# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Unit tests for Ascend HierarchicalLMHead fused sparse scoring."""

import sys
import types

import pytest
import torch

from vllm_ascend.ops.triton.spec_decode.hierarchical_lm_head import (
    _select_block_h,
    selected_logits,
)
from vllm_ascend.patch.worker.patch_hierarchical_lm_head import (
    apply_hierarchical_lm_head_patch,
)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_selected_logits_cpu_fallback_and_non_contiguous(dtype):
    torch.manual_seed(0)
    w_full = torch.randn(37, 25, dtype=dtype)
    w = w_full[::2, ::2]  # non-contiguous [19, 13]
    sel_full = torch.randint(0, 19, (6, 10), dtype=torch.long)
    sel = sel_full[::2, ::2]  # non-contiguous [3, 5]
    h_full = torch.randn(6, 25, dtype=dtype)
    h = h_full[::2, ::2]  # non-contiguous [3, 13]

    actual = selected_logits(w, sel, h)
    expected = (w[sel] * h[:, None, :]).sum(-1)
    torch.testing.assert_close(actual, expected)


@pytest.mark.parametrize(
    "shape",
    [
        (0, 8, 16),
        (4, 0, 16),
        (4, 8, 0),
        (0, 0, 0),
    ],
)
def test_selected_logits_empty_dimensions(shape):
    T, K, H = shape
    w = torch.randn(16, H, dtype=torch.float32)
    sel = torch.zeros((T, K), dtype=torch.long)
    h = torch.randn(T, H, dtype=torch.float32)

    out = selected_logits(w, sel, h)
    assert out.shape == (T, K)
    assert out.dtype == h.dtype
    if T > 0 and K > 0 and H == 0:
        torch.testing.assert_close(out, torch.zeros((T, K), dtype=torch.float32))


def test_selected_logits_validates_shapes():
    w = torch.randn(8, 4)
    sel = torch.zeros((2, 3), dtype=torch.long)
    h = torch.randn(2, 4)

    with pytest.raises(ValueError, match="2D tensors"):
        selected_logits(w.unsqueeze(0), sel, h)
    with pytest.raises(ValueError, match="Incompatible shapes"):
        selected_logits(w, torch.zeros((3, 3), dtype=torch.long), h)
    with pytest.raises(ValueError, match="Incompatible shapes"):
        selected_logits(torch.randn(8, 5), sel, h)


@pytest.mark.parametrize(
    "hidden_size,expected",
    [(1, 64), (64, 64), (65, 128), (128, 128), (129, 256), (256, 256), (257, 512), (5376, 512)],
)
def test_select_block_h(hidden_size, expected):
    assert _select_block_h(hidden_size) == expected


def test_patch_hierarchical_lm_head_replaces_or_skips(monkeypatch):
    target_mod_name = "vllm.model_executor.layers.hierarchical_lm_head"

    # Case 1: target module exists -> selected_logits is patched.
    fake_mod = types.ModuleType(target_mod_name)
    fake_mod.selected_logits = object()
    monkeypatch.setitem(sys.modules, target_mod_name, fake_mod)
    assert apply_hierarchical_lm_head_patch() is True
    assert fake_mod.selected_logits is selected_logits

    # Case 2: target module missing -> silently skipped without raising.
    monkeypatch.setitem(sys.modules, target_mod_name, None)
    assert apply_hierarchical_lm_head_patch() is False
