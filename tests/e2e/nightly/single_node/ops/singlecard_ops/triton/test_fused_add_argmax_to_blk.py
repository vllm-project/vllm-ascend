# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest
import torch

from vllm_ascend.ops.triton.spec_decode.fused_add_argmax_to_blk import fused_add_argmax_to_blk


@pytest.mark.parametrize(
    ("steps", "vocab", "dtype"),
    [
        (3, 151936, torch.bfloat16),
        (7, 151936, torch.bfloat16),
        (15, 151936, torch.bfloat16),
        (7, 64 * 4096 + 17, torch.bfloat16),
        (7, 151936, torch.float16),
        (7, 151936, torch.float32),
    ],
)
def test_xpress_argmax_rounding_and_nan(steps, vocab, dtype):
    n = (8 + steps - 1) // steps
    rows = n * steps
    base = torch.full((rows, vocab), -1, dtype=dtype)
    bias = torch.zeros_like(base)
    base[0, 62087], bias[0, 62087] = 2.921875, 3.1875
    base[0, 128176], bias[0, 128176] = 3.609375, 2.515625
    base[1, 0], base[1, 7], base[1, -1] = torch.finfo(base.dtype).max, float("inf"), float("nan")
    base[2, 17], base[2, 19], base[2, 8193] = -float("nan"), float("nan"), float("nan")
    base[3].fill_(-float("inf"))
    base[4].fill_(float("nan"))
    base[5, -1], bias[5, -1] = float("inf"), -float("inf")
    # The largest finite score and +inf must keep distinct keys across chunks.
    base[6, 1], base[6, 8192], base[6, -1] = torch.finfo(dtype).max, float("inf"), float("inf")
    base[7, 11], base[7, 4097] = torch.finfo(dtype).max, torch.finfo(dtype).max
    scores = base + bias
    base, bias = base.npu(), bias.npu()
    blk = torch.full((n, steps + 1), -17, dtype=torch.int64, device="npu")
    val = torch.empty(rows, (vocab + 4095) // 4096, dtype=torch.float32, device="npu")
    idx = torch.empty_like(val, dtype=torch.int64)

    def check():
        assert torch.equal(blk[:, 1:].cpu(), scores.argmax(-1).view(n, steps))
        assert (blk[:, 0] == -17).all()
        val_cpu, idx_cpu = val.cpu(), idx.cpu()
        for chunk, tile in enumerate(scores.split(4096, dim=-1)):
            local = tile.argmax(-1, keepdim=True)
            expected = tile.gather(-1, local).squeeze(-1).float()
            torch.testing.assert_close(val_cpu[:, chunk], expected, atol=0, rtol=0, equal_nan=True)
            assert torch.equal(idx_cpu[:, chunk], chunk * 4096 + local.squeeze(-1))

    fused_add_argmax_to_blk(base, bias, val, idx, blk)
    check()
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        fused_add_argmax_to_blk(base, bias, val, idx, blk)
    base[0, 43] = float("nan")
    scores[0, 43] = float("nan")
    graph.replay()
    check()


def test_xpress_argmax_strided_tail():
    # Row strides vary independently. The last tile has one valid lane.
    rows, vocab, block_v = 4, 65, 32
    scores = torch.full((rows, vocab), -float("inf"), dtype=torch.bfloat16)
    scores[0, 32], scores[0, 64] = float("inf"), float("nan")
    scores[1, 31], scores[1, 32] = 1.0, 1.0
    scores[3, 0], scores[3, 1] = -0.0, 0.0
    base = torch.empty((rows, vocab + 3), device="npu", dtype=scores.dtype)[:, :vocab]
    bias = torch.zeros((rows, vocab + 7), device="npu", dtype=scores.dtype)[:, :vocab]
    base.copy_(scores)
    bias[3, 0] = -0.0
    chunks = 3
    values = torch.full((rows, chunks + 2), 19.0, device="npu")
    indices = torch.full((rows, chunks + 1), -17, dtype=torch.long, device="npu")
    blk = torch.full((1, rows + 1), -17, dtype=torch.long, device="npu")

    fused_add_argmax_to_blk(base, bias, values[:, :chunks], indices[:, :chunks], blk, block_v=block_v)

    assert blk.cpu().tolist() == [[-17, 64, 31, 0, 0]]
    for chunk, tile in enumerate(scores.split(block_v, dim=-1)):
        winner = tile.argmax(dim=-1, keepdim=True)
        expected = tile.gather(-1, winner).squeeze(-1).float()
        torch.testing.assert_close(values[:, chunk].cpu(), expected, rtol=0, atol=0, equal_nan=True)
        assert torch.equal(indices[:, chunk].cpu(), chunk * block_v + winner.squeeze(-1))
    assert values[3, 0].cpu().signbit().item()
    assert (values[:, chunks:] == 19.0).all()
    assert (indices[:, chunks:] == -17).all()
