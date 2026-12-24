# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Run on one visible A5 with the installed plugin and CANN P253."""

import torch
import torch_npu  # noqa: F401

from vllm_ascend.ops import packaged_attention as ops
from vllm_ascend.ops.triton.quantize_mxfp4_indexer import quantize_mxfp4_indexer, write_mxfp4_indexer_cache

PAGE = 128
TOPK = 512


def i32(data):
    return torch.tensor(data, device="npu", dtype=torch.int32)


def inputs(length, n=1):
    pages = max(1, (length + PAGE - 1) // PAGE)
    key, scale, folded = (
        torch.zeros(pages + 1, rows, 1, width, dtype=torch.uint8, device="npu")
        for rows, width in [(PAGE, 64), (PAGE, 4), (PAGE // 8, 544)]
    )
    rows = torch.arange(length, device="npu", dtype=torch.int32)
    slots = torch.stack((rows // PAGE, rows % PAGE), dim=1)
    x = torch.ones(length, 128, dtype=torch.bfloat16, device="npu")
    if length % 8:
        x[-(length % 8) :] = 0.125
    write_mxfp4_indexer_cache(x, slots, key, scale, folded=folded)
    q, qs = quantize_mxfp4_indexer(torch.ones(n, 32, 128, dtype=torch.bfloat16, device="npu"))
    w = torch.full((n, 32), 1 / 32, device="npu", dtype=torch.float32)
    common = dict(
        cu_seqlens_q=i32([0, n]),
        seqused_k=i32([length]),
        cmp_residual_k=None,
        mask_mode=0,
        cmp_ratio=1,
        layout_q="TND",
        layout_k="PA_BBND",
        max_seqlen_q=-1,
    )
    table = i32([list(range(pages))])
    return (key, scale, folded, slots, q, qs.view(n, 32, 2, 2), w, common, table)


def qli(data, blocks):
    key, scale, _, _, q, qs, w, common, table = data
    candidates = dict(candidate_topk_blocks=blocks, candidate_block_size=8 if blocks > 0 else -1)
    metadata = ops.quant_lightning_indexer_metadata(
        **common, **candidates, batch_size=1, num_heads_q=32, num_heads_k=1, head_dim=128, topk=TOPK, max_seqlen_k=-1
    )
    return ops.quant_lightning_indexer(
        q,
        key,
        w,
        qs,
        scale.unflatten(-1, (2, 2)),
        TOPK,
        5,
        **common,
        **candidates,
        block_table=table,
        metadata=metadata,
        return_value=True,
    )


def check_scores(indices, scores, length):
    assert indices.shape == scores.shape == (indices.shape[0], 1, TOPK)
    count = min(length, TOPK)
    for idx, val in zip(indices.cpu().flatten(1), scores.cpu().float().flatten(1)):
        live = idx[:count]
        assert len(set(live.tolist())) == count and ((live >= 0) & (live < length)).all()
        ref = torch.where(live >= length - length % 8, 16.0, 128.0)
        torch.testing.assert_close(val[:count], ref, rtol=0.01, atol=0.01)


def main():
    for length in [0, 511, 512, 513, 16385]:
        data = inputs(length)
        control = qli(data, -1)
        filtered = qli(data, 2048)
        for idx, score, _, _ in (control, filtered):
            check_scores(idx, score, length)
        k = min(TOPK, length)
        torch.testing.assert_close(control[1][..., :k].cpu().sort().values, filtered[1][..., :k].cpu().sort().values)
        candidates, count = filtered[2:]
        assert candidates.shape == (1, 1, 2048) and count.shape == (1, 1)
        size = int(count.item())
        assert size == min(2048, (length + 7) // 8)
        tail = (length - 1) // 8 in candidates[0, 0, :size].cpu().tolist()
        print(length, "candidate blocks", size, "last block retained", tail, flush=True)
        if length % 8:
            assert tail, "noncausal QLI dropped the partial final block"


if __name__ == "__main__":
    main()
