# SPDX-License-Identifier: Apache-2.0
"""CANN TopK/Union prefill contracts and fast-path equivalence on Ascend A5."""

import math
from unittest.mock import patch

import pytest
import torch
import torch_npu  # noqa: F401

from vllm_ascend.attention.attention_mask import AttentionMaskBuilder
from vllm_ascend.models.minimax_m3.msa_m3 import _can_use_union_attention
from vllm_ascend.models.minimax_m3.ops.msa_m3_npu import (
    _can_use_index_score_topk_fusion,
    _minimax_m3_index_score_topk,
    _sort_valid_gbsa_prefix,
    _to_fp8_e4m3,
)
from vllm_ascend.models.minimax_m3.ops.msa_m3_union import (
    UNION_SIZE,
    minimax_m3_sparse_attn_union,
    prefill_topk_counts_cpu,
    prepare_union_gbsa_metadata,
)

BLOCK_SIZE = 128
HEAD_DIM = 128
TOPK = 16


def make_case(query_lens, seq_lens, dtype):
    if not _can_use_index_score_topk_fusion(TOPK) or not _can_use_union_attention(dtype, 16, 1, HEAD_DIM, BLOCK_SIZE):
        pytest.skip("Requires A5 CANN fused TopK and Union extensions")
    lengths = torch.tensor(seq_lens, dtype=torch.int32)
    queries = torch.tensor(query_lens, dtype=torch.int32)
    prefix = torch.cat((torch.zeros(1, dtype=torch.int32), queries.cumsum(0).int()))
    width = math.ceil(max(seq_lens) / BLOCK_SIZE)
    blocks = width * len(seq_lens)
    table = torch.arange(blocks, dtype=torch.int32, device="npu").reshape(len(seq_lens), width)
    q = torch.randn(sum(query_lens), 1, HEAD_DIM, device="npu", dtype=torch.bfloat16)
    key = torch.randn(blocks, BLOCK_SIZE, HEAD_DIM, device="npu", dtype=torch.bfloat16)
    q = _to_fp8_e4m3(q) if dtype == torch.float8_e4m3fn else q
    key = _to_fp8_e4m3(key) if dtype == torch.float8_e4m3fn else key
    operands = (
        q,
        key,
        table,
        prefix.to("npu"),
        lengths.to("npu"),
        torch.div(lengths - queries, BLOCK_SIZE, rounding_mode="floor").to("npu"),
        AttentionMaskBuilder(torch.device("npu")).get_splitfuse_attn_mask(),
    )
    return operands, prefill_topk_counts_cpu(queries, lengths, TOPK).to("npu"), prefix


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float8_e4m3fn])
@pytest.mark.parametrize("init_blocks,local_blocks", [(0, 0), (0, 1), (2, 3)])
@pytest.mark.parametrize(
    "query_lens,seq_lens",
    [([1], [1]), ([7, 8, 9], [127, 128, 129]), ([127, 128, 129], [256, 2048, 2177]), ([8000], [131072])],
)
@torch.inference_mode()
def test_cann_prefill_topk_matches_metadata_counts(dtype, init_blocks, local_blocks, query_lens, seq_lens):
    torch.manual_seed(24863)
    operands, counts, _ = make_case(query_lens, seq_lens, dtype)
    indices, returned_counts = _minimax_m3_index_score_topk(
        *operands, topk=TOPK, init_blocks=init_blocks, local_blocks=local_blocks, need_counts=False
    )
    assert indices.dtype == torch.int32 and indices.is_contiguous()
    actual = (indices >= 0).sum(-1, dtype=torch.int32)
    torch.testing.assert_close(actual, counts, rtol=0, atol=0)
    if returned_counts is not None:
        torch.testing.assert_close(returned_counts, counts, rtol=0, atol=0)
    # The fast path requires the entire valid prefix to be ordered, with -1 tails.
    torch.testing.assert_close(indices, _sort_valid_gbsa_prefix(indices, counts), rtol=0, atol=0)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float8_e4m3fn])
@pytest.mark.parametrize("num_heads", [8, 16])
@pytest.mark.parametrize("query_lens,seq_lens", [([9, 129], [137, 2177]), ([8000], [8192])])
@torch.inference_mode()
def test_union_fastpath_preserves_indices_masks_and_attention(dtype, num_heads, query_lens, seq_lens):
    import cann_ops_nn

    torch.manual_seed(24863)
    operands, counts, prefix = make_case(query_lens, seq_lens, dtype)
    indices, _ = _minimax_m3_index_score_topk(*operands, topk=TOPK, local_blocks=1, need_counts=False)
    torch.testing.assert_close((indices >= 0).sum(-1, dtype=torch.int32), counts, rtol=0, atol=0)
    torch.testing.assert_close(indices, _sort_valid_gbsa_prefix(indices, counts), rtol=0, atol=0)
    blocks = operands[1].shape[0]
    kv = tuple(
        torch.randn(blocks, BLOCK_SIZE, 1, HEAD_DIM, dtype=torch.bfloat16, device="npu").to(dtype) for _ in range(2)
    )
    query = torch.randn(sum(query_lens), num_heads, HEAD_DIM, dtype=torch.bfloat16, device="npu")
    fast_query = _to_fp8_e4m3(query) if dtype == torch.float8_e4m3fn else query
    cu_q, lengths = prefix.to(device="npu", dtype=torch.int64), operands[4]
    groups = sum(math.ceil(length / UNION_SIZE) for length in query_lens)
    max_blocks = operands[2].shape[1]
    metadata = prepare_union_gbsa_metadata(
        cu_q, lengths, groups, max_blocks, max(query_lens), max(seq_lens), num_heads, TOPK, dtype
    )
    baseline, fast = torch.empty_like(query), torch.empty_like(query)
    suffix = (
        kv,
        indices,
        operands[2],
        cu_q,
        lengths,
        groups,
        max_blocks,
        max(query_lens),
        max(seq_lens),
        HEAD_DIM**-0.5,
    )
    union_outputs = []
    union_launch = cann_ops_nn.union_sparse_gen_launch

    def record_union(*args, **kwargs):
        result = union_launch(*args, **kwargs)
        union_outputs.append(tuple(value.clone() for value in result))
        return result

    with patch.object(cann_ops_nn, "union_sparse_gen_launch", side_effect=record_union):
        minimax_m3_sparse_attn_union(query, *suffix, baseline, metadata)
        minimax_m3_sparse_attn_union(
            fast_query, *suffix, fast, metadata, select_num_idx=counts, indices_are_sorted=True
        )
    for actual, expected in zip(union_outputs[1], union_outputs[0]):
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    torch.testing.assert_close(fast, baseline, rtol=0, atol=0)
    # Warmed CANN launches and persistent metadata/counts must also support replay.
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        minimax_m3_sparse_attn_union(
            fast_query, *suffix, fast, metadata, select_num_idx=counts, indices_are_sorted=True
        )
    graph.replay()
    torch.npu.synchronize()
    torch.testing.assert_close(fast, baseline, rtol=0, atol=0)
