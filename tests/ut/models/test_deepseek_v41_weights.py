# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest

pytest.importorskip(
    "vllm.transformers_utils.configs.deepseek_v41",
    reason="DeepSeek V4.1 is unavailable on this vLLM release",
)

import torch

from vllm_ascend.models.deepseek_v41.model import _expand_engram_wkv_scale


def test_expand_engram_wkv_block_scale():
    param = torch.empty(25600, 192, dtype=torch.uint8)
    loaded = torch.arange(800 * 192, dtype=torch.uint8).reshape(800, 192)

    expanded = _expand_engram_wkv_scale("model.layers.1.engram.wkv.weight_scale", param, loaded)

    assert expanded.shape == param.shape
    for block in (0, 31, 32, 799):
        assert torch.equal(expanded[block * 32], loaded[block])
        assert torch.equal(expanded[block * 32 + 31], loaded[block])


def test_expand_engram_wkv_scale_ignores_other_weights():
    param = torch.empty(25600, 192)
    loaded = torch.empty(25600, 192)

    assert _expand_engram_wkv_scale("model.layers.1.engram.wkv.weight", param, loaded) is loaded
    assert _expand_engram_wkv_scale("model.layers.1.self_attn.wq_b.weight_scale", param, loaded) is loaded


def test_expand_engram_wkv_scale_rejects_incompatible_shape():
    with pytest.raises(ValueError, match="cannot expand"):
        _expand_engram_wkv_scale(
            "model.layers.1.engram.wkv.weight_scale",
            torch.empty(25600, 192),
            torch.empty(801, 192),
        )