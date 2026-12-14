# SPDX-License-Identifier: Apache-2.0
"""CANN TopK/Union prefill contracts and fast-path equivalence on Ascend."""

import math
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
import torch_npu  # noqa: F401

from vllm_ascend.attention.attention_mask import AttentionMaskBuilder
from vllm_ascend.attention.utils import AscendCommonAttentionMetadata
from vllm_ascend.core.kv_cache_compat import FullAttentionSpec
from vllm_ascend.models.minimax_m3.msa_m3 import AscendMiniMaxM3SparseMetadataBuilder, _can_use_union_attention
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


def make_case(query_lens, seq_lens, dtype, min_table_blocks=1):
    if not _can_use_index_score_topk_fusion(TOPK) or not _can_use_union_attention(dtype, 16, 1, HEAD_DIM, BLOCK_SIZE):
        pytest.skip("Requires CANN fused TopK and Union extensions for this dtype")
    lengths = torch.tensor(seq_lens, dtype=torch.int32)
    queries = torch.tensor(query_lens, dtype=torch.int32)
    prefix = torch.cat((torch.zeros(1, dtype=torch.int32), queries.cumsum(0).int()))
    width = max(min_table_blocks, math.ceil(max(seq_lens) / BLOCK_SIZE))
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
    operands, counts, _ = make_case(query_lens, seq_lens, dtype, max(1, init_blocks, local_blocks))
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
    baseline = torch.empty_like(query)
    guarded = query.new_full((query.shape[0] + 2, num_heads, HEAD_DIM), 23)
    fast = guarded[1:-1]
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
        # Compare the registered out path to the allocating operator, including a nonzero storage offset.
        with patch.object(torch.ops._C_ascend, "npu_gbsa_fp8_union_out", None, create=True):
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
    assert (guarded[[0, -1]].cpu() == 23).all()
    torch.testing.assert_close(fast, baseline, rtol=0, atol=0)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float8_e4m3fn])
@torch.inference_mode()
def test_union_graph_reads_refreshed_builder_counts(dtype):
    # Keep the same query shape and two-block capacity, but change the prefix
    # from 127 tokens to zero. Most rows' valid counts change from two to one.
    query_len, num_heads = 129, 16
    operands, _, prefix_cpu = make_case([query_len], [256], dtype)
    index_q, index_key, table, prefix, lengths, start, mask = operands
    config = SimpleNamespace(
        model_config=SimpleNamespace(dtype=torch.bfloat16),
        compilation_config=SimpleNamespace(
            static_forward_context={
                "attn": SimpleNamespace(num_heads=num_heads, num_kv_heads=1, head_dim=128, topk_blocks=TOPK)
            }
        ),
        scheduler_config=SimpleNamespace(max_num_batched_tokens=256),
        speculative_config=None,
        parallel_config=SimpleNamespace(decode_context_parallel_size=1, tensor_parallel_size=1),
    )
    spec = FullAttentionSpec(block_size=128, num_kv_heads=1, head_size=128, dtype=dtype)
    builder = AscendMiniMaxM3SparseMetadataBuilder(spec, ["attn"], config, torch.device("npu"))
    common = AscendCommonAttentionMetadata(
        query_start_loc=prefix,
        query_start_loc_cpu=prefix_cpu,
        seq_lens=lengths,
        _seq_lens_cpu=torch.tensor([256], dtype=torch.int32),
        _num_computed_tokens_cpu=torch.tensor([127], dtype=torch.int32),
        num_reqs=1,
        num_actual_tokens=query_len,
        max_query_len=query_len,
        max_seq_len=256,
        block_table_tensor=table,
        slot_mapping=torch.arange(query_len, dtype=torch.int64, device="npu"),
        causal=True,
    )
    prepared = builder.build(0, common).prefill
    assert prepared.union_topk_counts is not None and TOPK in prepared.union_topk_counts
    assert prepared.union_topk_counts_cpu == {}
    counts = prepared.get_union_topk_counts(TOPK, torch.empty(1, query_len, TOPK, device="npu", dtype=torch.int32))
    assert prepared.union_topk_counts_cpu[TOPK].is_pinned()
    host_before = prepared.union_topk_counts_cpu[TOPK].clone()
    before = counts.clone()
    kv = tuple(torch.randn(2, 128, 1, 128, device="npu", dtype=torch.bfloat16).to(dtype) for _ in range(2))
    q = torch.randn(query_len, num_heads, 128, dtype=torch.bfloat16, device="npu")
    q = _to_fp8_e4m3(q) if dtype == torch.float8_e4m3fn else q
    output = torch.empty(query_len, num_heads, 128, dtype=torch.bfloat16, device="npu")

    def run(fast, destination):
        indices, _ = _minimax_m3_index_score_topk(
            index_q, index_key, table, prefix, lengths, start, mask, topk=TOPK, local_blocks=1, need_counts=False
        )
        minimax_m3_sparse_attn_union(
            q,
            kv,
            indices,
            table,
            prepared.cu_seqlens_q_int64,
            lengths,
            prepared.num_union_groups,
            2,
            query_len,
            256,
            HEAD_DIM**-0.5,
            destination,
            prepared.union_gbsa_metadata[(num_heads, TOPK)],
            select_num_idx=counts if fast else None,
            indices_are_sorted=fast,
        )

    run(True, output)
    torch.npu.synchronize()
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        run(True, output)
    graph.replay()
    reference = torch.empty_like(output)
    run(False, reference)
    torch.testing.assert_close(output, reference, rtol=0, atol=0)
    lengths.fill_(query_len)
    common.max_seq_len = query_len
    common._seq_lens_cpu.fill_(query_len)
    common._num_computed_tokens_cpu.zero_()
    rebuilt = builder.build(0, common).prefill
    rebuilt.get_union_topk_counts(TOPK, torch.empty(1, query_len, TOPK, device="npu", dtype=torch.int32))
    assert rebuilt.union_topk_counts_cpu[TOPK].is_pinned()
    torch.testing.assert_close(prepared.union_topk_counts_cpu[TOPK], host_before, rtol=0, atol=0)
    assert rebuilt.union_topk_counts[TOPK].data_ptr() == counts.data_ptr()
    assert (
        rebuilt.union_gbsa_metadata[(num_heads, TOPK)].data_ptr()
        == prepared.union_gbsa_metadata[(num_heads, TOPK)].data_ptr()
    )
    assert not torch.equal(counts, before)
    graph.replay()
    run(False, reference)
    torch.npu.synchronize()
    torch.testing.assert_close(output, reference, rtol=0, atol=0)
