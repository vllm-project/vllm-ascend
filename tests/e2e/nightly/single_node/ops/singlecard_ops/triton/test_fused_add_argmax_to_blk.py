# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest
import torch

from vllm_ascend.ops.triton.spec_decode.fused_add_argmax_to_blk import fused_add_argmax_to_blk
from vllm_ascend.ops.triton.triton_utils import get_vectorcore_num, init_device_properties_triton


@pytest.mark.parametrize(
    ("vocab", "dtype"),
    [
        (151936, torch.bfloat16),
        (64 * 4096 + 17, torch.bfloat16),
        (151936, torch.float16),
        (151936, torch.float32),
    ],
)
def test_xpress_argmax_rounding_and_nan(vocab, dtype):
    n, steps = 2, 7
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
    base[8, 8191], base[8, 8192] = 1.0, 1.0
    base[9, 8191], base[9, -1] = float("nan"), float("nan")
    base[10, 1], bias[10, 1], base[10, -1] = -0.0, -0.0, 0.0
    base[11].fill_(float("nan"))
    base[11, -1] = -3
    scores = base + bias
    scores.masked_fill_(scores.isnan(), -float("inf"))
    base, bias = base.npu(), bias.npu()
    blk = torch.full((n, steps + 1), -17, dtype=torch.int64, device="npu")
    val = torch.full((rows, (vocab + 4095) // 4096), 19.0, dtype=torch.float32, device="npu")
    idx = torch.full_like(val, -17, dtype=torch.int64)

    def check():
        assert torch.equal(blk[:, 1:].cpu(), scores.argmax(-1).view(n, steps))
        assert (blk[:, 0] == -17).all()
        val_cpu, idx_cpu = val.cpu(), idx.cpu()
        width = 8192 if dtype == torch.bfloat16 else 4096
        cores = get_vectorcore_num()
        target = 5 if rows * 5 <= cores else (2 if rows * 2 <= cores else 1)
        size = ((vocab + target * width - 1) // (target * width)) * width
        groups = scores.split(size, dim=-1) if size < vocab else ()
        for chunk, tile in enumerate(groups):
            local = tile.argmax(-1, keepdim=True)
            expected = tile.gather(-1, local).squeeze(-1).float()
            torch.testing.assert_close(val_cpu[:, chunk], expected, atol=0, rtol=0)
            assert torch.equal(idx_cpu[:, chunk], chunk * size + local.squeeze(-1))
            zeros = expected == 0
            assert torch.equal(val_cpu[zeros, chunk].signbit(), expected[zeros].signbit())
        assert (val_cpu[:, len(groups) :] == 19.0).all()
        assert (idx_cpu[:, len(groups) :] == -17).all()

    fused_add_argmax_to_blk(base, bias, val, idx, blk)
    check()
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        fused_add_argmax_to_blk(base, bias, val, idx, blk)
    base[0, 62087] = float("nan")
    scores[0, 62087] = -float("inf")
    graph.replay()
    check()


def test_xpress_argmax_five_group_replay():
    init_device_properties_triton()
    steps, vocab = 7, 151936
    if get_vectorcore_num() < steps * 5:
        pytest.skip("Five groups per row require at least 35 vector cores")

    base = torch.full((steps, vocab), -1.0, dtype=torch.bfloat16, device="npu")
    bias = torch.zeros_like(base)
    blk = torch.full((1, steps + 1), -17, dtype=torch.int64, device="npu")
    # A masked lane winning the TILE=8 merge would beat either valid score.
    val = torch.full((steps, (vocab + 4095) // 4096), 19.0, dtype=torch.float32, device="npu")
    idx = torch.full_like(val, -17, dtype=torch.int64)

    def check(token):
        assert blk.cpu().tolist() == [[-17] + [token] * steps]
        assert (val[:, 5:] == 19.0).all()
        assert (idx[:, 5:] == -17).all()

    base[:, 1] = 1.0
    fused_add_argmax_to_blk(base, bias, val, idx, blk)
    check(1)

    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        fused_add_argmax_to_blk(base, bias, val, idx, blk)

    # Move the winner from the first group to the last token of the fifth.
    base[:, -1] = 2.0
    graph.replay()
    check(vocab - 1)
    assert (idx[:, 4] == vocab - 1).all()
    assert (val[:, 4] == 2.0).all()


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

    assert blk.cpu().tolist() == [[-17, 32, 31, 0, 0]]
    # Two 64-lane scan tiles, despite the caller reserving three scratch columns.
    assert indices[:, :2].cpu().tolist() == [[32, 64], [31, 64], [0, 64], [0, 64]]
    assert values[0, 1].item() == -float("inf")
    assert values[3, 0].cpu().signbit().item()
    assert (values[:, 2:] == 19.0).all()
    assert (indices[:, 2:] == -17).all()


def test_xpress_argmax_direct_write():
    init_device_properties_triton()
    rows = get_vectorcore_num()
    scores = torch.randn(rows, 8193, dtype=torch.bfloat16)
    scores[0, -1] = float("nan")
    scores[1, 0], scores[1, -1] = float("inf"), float("inf")
    values = torch.full((rows, 3), 19.0, device="npu")
    indices = torch.full((rows, 3), -17, dtype=torch.long, device="npu")
    blk = torch.full((rows, 2), -17, dtype=torch.long, device="npu")
    base = scores.npu()
    fused_add_argmax_to_blk(base, torch.zeros_like(base), values, indices, blk)
    scores.masked_fill_(scores.isnan(), -float("inf"))
    assert torch.equal(blk[:, 1].cpu(), scores.argmax(-1))
    assert (blk[:, 0] == -17).all()
    assert (values == 19.0).all()
    assert (indices == -17).all()
