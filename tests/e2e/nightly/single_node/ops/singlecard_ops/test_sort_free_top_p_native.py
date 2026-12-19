# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest
import torch
import torch_npu

from vllm_ascend.worker.v2.sample.target_sampling_deepinfer import fused_target_logits


@pytest.mark.parametrize(
    ("rows", "vocab", "masked_prefix", "top_p"),
    [(8, 1024, 0, 0.5), (8, 1024, 128, 0.7), (2, 16384, 0, 0.6)],
)
def test_top_p_matches_cann_cutoff_ties(rows, vocab, masked_prefix, top_p):
    logits = torch.zeros((rows, vocab), dtype=torch.float32, device="npu")
    logits[:, :masked_prefix] = float("-inf")
    p = torch.full((rows,), top_p, dtype=logits.dtype, device=logits.device)

    expected = torch_npu.npu_top_k_top_p(logits.clone(), k=None, p=p)
    result = fused_target_logits(logits, top_p=p)

    assert torch.equal(result, expected)


@pytest.mark.xfail(reason="Sort-free and sorted FP32 probability accumulation can cross adjacent cutoffs")
def test_top_p_matches_cann_on_large_dense_logits():
    torch.manual_seed(3281)
    logits = torch.randn((512, 129280), dtype=torch.float32, device="npu") * 3
    p = torch.full((logits.shape[0],), 0.95, dtype=logits.dtype, device=logits.device)

    expected = torch_npu.npu_top_k_top_p(logits.clone(), k=None, p=p)
    result = fused_target_logits(logits, top_p=p)

    assert torch.equal(result, expected)
