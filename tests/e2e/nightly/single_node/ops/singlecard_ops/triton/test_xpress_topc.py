# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from importlib.util import find_spec

import pytest
import torch


@pytest.mark.skipif(find_spec("vllm.model_executor.models.qwen3_xpress") is None, reason="vLLM lacks the XPress head")
@torch.inference_mode()
def test_xpress_topc_one_pass_returns_vocab_ids_and_logits():
    from vllm.model_executor.models.qwen3_xpress import XPressRefinerHead

    vocab, topc = 32, 2
    head = XPressRefinerHead(vocab, hidden_size=1, block_size=16, topc=topc)
    # With just one active latent channel, bias(slot, token) = hidden[slot] * token.
    for param in head.parameters():
        param.zero_()
    head.down_h.weight[0, 0] = head.in_proj.weight[0, 0] = 1
    head.mix_L[0].fill_diagonal_(1)
    head.w2.weight[:, 0].copy_(torch.arange(vocab))
    head.to(device="npu", dtype=torch.bfloat16)
    head.process_weights_after_loading()

    base = torch.full((1, 3, vocab), -8.0, dtype=torch.bfloat16)
    base[0, 1, 8], base[0, 1, 17] = 5, 4
    base[0, 2, 11], base[0, 2, 23] = 6, 3
    hidden = base.new_tensor([0, 1, -1]).view(1, 3, 1)
    anchor = torch.zeros(1, dtype=torch.int32, device="npu")
    ids, logits = head.jacobi_refine_greedy(base.npu(), hidden.npu(), anchor, anchor, num_passes=1, return_logits=True)

    # Independent CPU reference: rescore the candidates, then map their winning positions to vocabulary IDs.
    scores, candidates = base[0, 1:].topk(topc)
    expected_logits = scores + hidden[0, 1:] * candidates.to(scores.dtype)
    expected_ids = candidates.gather(-1, expected_logits.argmax(dim=-1, keepdim=True)).view(1, -1)
    torch.testing.assert_close(ids.cpu(), expected_ids, rtol=0, atol=0)
    torch.testing.assert_close(logits.cpu(), expected_logits, rtol=0, atol=0)
