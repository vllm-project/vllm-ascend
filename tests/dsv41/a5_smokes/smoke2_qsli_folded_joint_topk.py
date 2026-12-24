# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Compare folded bytes, then exercise candidate reuse and private siblings."""

from types import SimpleNamespace

import torch
from smoke1_qli_qm5 import PAGE, TOPK, check_scores, i32, inputs, ops, qli, write_mxfp4_indexer_cache

from vllm_ascend.ops.triton.fold_indexer_cache import fold_indexer_cache_rows
from vllm_ascend.ops.triton.spec_decode.tree.a5_joint_topk import merge_a5_tree_indexer_topk


def main():
    length = 16385
    data = inputs(length, 4)
    key, scale, folded, slots, q, qs, w, common, table = data
    ref = torch.zeros_like(folded)
    fold_indexer_cache_rows((key, scale), ref, slots)
    assert torch.equal(folded, ref)
    _, _, candidates, counts = qli(data, 2048)
    metadata = ops.quant_sparse_lightning_indexer_metadata(
        counts,
        **common,
        batch_size=1,
        max_seqlen_k=-1,
        num_heads_q=32,
        num_heads_k=1,
        head_dim=128,
        topk=TOPK,
        quant_mode=1,
        candidate_block_size=8,
    )
    idx, score = ops.quant_sparse_lightning_indexer(
        q,
        folded.squeeze(2),
        w,
        qs,
        candidates,
        counts,
        TOPK,
        1,
        8,
        **common,
        metadata=metadata,
        block_table=table,
        return_value=True,
    )
    check_scores(idx, score, length)
    page = key.shape[0] - 1
    private = torch.full((3, 128), 16.0, device="npu", dtype=torch.bfloat16)
    private[0] = 0
    write_mxfp4_indexer_cache(private, i32([[page, 0], [page, 1], [page, 2]]), key, scale, folded=folded)
    plan = dict(
        n=4,
        n_req=2,
        req_valid=i32([1, 1, 1, 0]).bool(),
        max_q=3,
        start=i32([length] * 4),
        depths=i32([0, 1, 1, 0]),
        req_ids=i32([0, 0, 0, 1]),
        query_start_loc=i32([0, 3, 4]),
        ancestors=i32([[0, 0, 0], [0, 1, 0], [0, 2, 0], [3, 0, 0]]),
    )
    alloc = SimpleNamespace(req_pages=i32([page, page]), req_lane_offsets=i32([0, 3]), storage_block_size=PAGE)
    selected, lens = merge_a5_tree_indexer_topk(plan, 1, page, alloc, idx, score, q, qs, w, key, scale)
    assert lens.flatten().tolist() == [TOPK, TOPK, TOPK, 0]
    for row in (1, 2):
        assert [x for x in selected[row].flatten().tolist() if x >= page * PAGE] == [page * PAGE + row]
    assert (selected[3] == -1).all()
    print("PASS folded bytes, QSLI scores, exclusive siblings, invalid request")


if __name__ == "__main__":
    main()
