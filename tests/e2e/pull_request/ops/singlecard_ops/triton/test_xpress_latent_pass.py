# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from importlib.util import find_spec

import pytest
import torch
import torch.nn.functional as F

from vllm_ascend.ops.triton.spec_decode.xpress_latent_pass import xpress_latent_pass


@pytest.mark.parametrize(("n", "steps"), [(3, 1), (3, 5), (8, 15)])
def test_xpress_latent_pass(n, steps):
    torch.manual_seed(17)
    capacity, rank, hidden = 16, 256, 512
    block = steps + 1

    def weights(*shape):
        return (torch.randn(shape, device="npu") * 0.05).bfloat16()

    # Keep the checkpoint shape while initializing only the rows this test can read.
    vocab = 151936
    emb = torch.empty(vocab, rank, dtype=torch.bfloat16, device="npu")
    emb[-64:].copy_(weights(64, rank))
    # Poison both sides of the contiguous ID view to exercise the padded gather lanes.
    storage = torch.full((n * block + 32,), 2**40, dtype=torch.int64, device="npu")
    blk = storage[16:-16].view(n, block)
    blk.random_(vocab - 64, vocab - 1)
    # The last ID has no successor in the active block, even when the cube tile is padded.
    blk[:, -1] = vocab - 1
    emb[-1].fill_(float("nan"))
    am1 = torch.randint(vocab - 64, vocab - 1, (n,), dtype=torch.int32, device="npu")
    xh = weights(n, block, rank)
    wlat, gate, up, down = weights(rank, rank), weights(rank, hidden), weights(rank, hidden), weights(hidden, rank)
    mixer = torch.tril(weights(rank, capacity, capacity)) + torch.eye(capacity, device="npu", dtype=xh.dtype)
    packed = mixer.permute(1, 2, 0).contiguous()
    out = xh.new_empty(n, steps, rank)

    def launch():
        xpress_latent_pass(blk, am1, xh, out, emb, wlat, packed, gate, up, down)

    def check():
        prev = torch.cat((am1[:, None], blk[:, :-1]), dim=1)
        x = xh.float() + emb[prev].float() @ wlat.float()
        mixed = torch.bmm(mixer[:, :block, :block].float(), x.permute(2, 1, 0)).permute(2, 1, 0)
        mlp_in = mixed.bfloat16().float()
        product = (F.silu(mlp_in @ gate.float()) * (mlp_in @ up.float())).bfloat16()
        expected = (mixed + product.float() @ down.float())[:, 1:].bfloat16()
        error = (out.float() - expected.float()).abs()
        assert (error <= 2**-6 * (1 + expected.float().abs())).float().mean().item() >= 0.99
        assert error.max().item() <= 1

    launch()
    check()
    if steps != 5:
        return

    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        launch()
    xh.neg_()
    graph.replay()
    check()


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
