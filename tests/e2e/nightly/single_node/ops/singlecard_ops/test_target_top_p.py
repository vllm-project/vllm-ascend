# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
import pytest
import torch

from vllm_ascend.device.device_config import is_950


@pytest.mark.skipif(not is_950(), reason="Ascend 950 TileLang kernel")
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("vocab", [1024, 131072])
def test_target_top_p_mapped_logits(dtype, vocab):
    pytest.importorskip("tilelang")
    pytest.importorskip("tile_kernels")
    from vllm_ascend.ops.tilelang.target_top_p import fused_target_logits

    logits = torch.full((3, vocab), -torch.inf, dtype=dtype)
    logits[:, [0, 63, 64, vocab - 1]] = torch.tensor([4, 3, 2, 1], dtype=dtype)
    temperatures = torch.tensor([2.0, 1.0, 0.5])
    top_p = torch.tensor([0.7, 1.0, 0.9])
    slots = torch.tensor([2, 2, 0], dtype=torch.int32)
    scaled = logits.float() / temperatures[slots, None]
    ordered, indices = scaled.sort(descending=True)
    probs = ordered.softmax(-1)
    remove = probs.cumsum(-1) - probs >= top_p[slots, None]
    expected = scaled.masked_fill(remove.scatter(1, indices, remove), -torch.inf)
    actual = fused_target_logits(logits.npu(), temperatures.npu(), top_p.npu(), slots.npu())
    torch.testing.assert_close(actual.cpu(), expected)

    # A tie that spans vector blocks must retain the correct number of tokens.
    logits.fill_(0)
    top_p.fill_(0.5)
    tied = fused_target_logits(logits.npu(), temperatures.npu(), top_p.npu(), slots.npu())
    assert (torch.isfinite(tied.cpu()).sum(dim=-1) == vocab // 2).all()
