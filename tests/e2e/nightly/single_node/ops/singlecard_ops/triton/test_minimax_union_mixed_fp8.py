# SPDX-License-Identifier: Apache-2.0
"""Real A5 producer and attention dispatch for prefill and decode/prefill batches."""

from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
import torch_npu  # noqa: F401

import vllm_ascend.models.minimax_m3.minimax_m3 as model_module
import vllm_ascend.models.minimax_m3.msa_m3 as attention_module
import vllm_ascend.ops.triton.msa.minimax_qknorm_rope_cache as producer_module
from tests.e2e.nightly.single_node.ops.singlecard_ops.triton.test_minimax_union_prefill import (
    BLOCK_SIZE,
    HEAD_DIM,
    TOPK,
    make_case,
)
from vllm_ascend.attention.utils import AscendCommonAttentionMetadata
from vllm_ascend.core.kv_cache_compat import FullAttentionSpec
from vllm_ascend.models.minimax_m3.ops.msa_m3_npu import _minimax_m3_index_score_topk, _to_fp8_e4m3


class IndexerInputs:
    """Inject real IndexScore operands without constructing model weights."""

    def __init__(self, operands, num_decode_tokens):
        self.operands = operands
        self.num_decode_tokens = num_decode_tokens
        self.return_prefill_counts = True
        self.index_cache = SimpleNamespace(prefix="index", kv_cache=[operands[1]])

    def __call__(self, query):
        indices, returned_counts = _minimax_m3_index_score_topk(
            query.view(-1, 1, HEAD_DIM), *self.operands[1:], topk=TOPK, local_blocks=1, need_counts=False
        )
        split = self.num_decode_tokens
        decode = indices[:, :split] if split else None
        counts = (decode >= 0).sum(-1, dtype=torch.int32) if split else None
        prefill = indices[:, split:]
        if returned_counts is not None and self.return_prefill_counts:
            prefill = (prefill, returned_counts[:, split:])
        return decode, prefill, counts


def make_dispatch_case(query_lens, seq_lens, heads):
    dtype = torch.float8_e4m3fn
    operands, _, prefix_cpu = make_case(query_lens, seq_lens, dtype)
    tokens = sum(query_lens)
    lengths_cpu = torch.tensor(seq_lens, dtype=torch.int32)
    queries_cpu = torch.tensor(query_lens, dtype=torch.int32)
    width = operands[2].shape[1]
    positions_cpu = torch.cat([torch.arange(s - q, s, dtype=torch.int64) for q, s in zip(query_lens, seq_lens)])
    slots = torch.cat(
        [
            torch.arange(i * width * BLOCK_SIZE + s - q, i * width * BLOCK_SIZE + s)
            for i, (q, s) in enumerate(zip(query_lens, seq_lens))
        ]
    ).to(device="npu", dtype=torch.int64)
    kv = tuple(torch.randn_like(operands[1], dtype=torch.bfloat16).view(-1, 128, 1, 128).to(dtype) for _ in range(2))
    norm = SimpleNamespace(weight=torch.zeros(HEAD_DIM, device="npu", dtype=torch.bfloat16), variance_epsilon=1e-6)
    layer = SimpleNamespace(
        layer_name="attn",
        num_heads=heads,
        num_kv_heads=1,
        num_idx_heads=1,
        head_dim=HEAD_DIM,
        topk_blocks=TOPK,
        kv_cache=kv,
        q_norm=norm,
        k_norm=norm,
        index_q_norm=norm,
        index_k_norm=norm,
        rotary_emb=SimpleNamespace(cos_sin_cache=torch.randn(max(seq_lens), 64, device="npu", dtype=torch.bfloat16)),
        impl=attention_module.AscendMiniMaxM3SparseImpl(
            heads, HEAD_DIM, HEAD_DIM**-0.5, 1, "fp8_e4m3", topk_blocks=TOPK, sparse_block_size=BLOCK_SIZE
        ),
    )
    config = SimpleNamespace(
        model_config=SimpleNamespace(dtype=torch.bfloat16),
        compilation_config=SimpleNamespace(static_forward_context={"attn": layer}),
        scheduler_config=SimpleNamespace(max_num_batched_tokens=tokens),
        speculative_config=None,
        parallel_config=SimpleNamespace(decode_context_parallel_size=1, tensor_parallel_size=1),
    )
    common = AscendCommonAttentionMetadata(
        query_start_loc=operands[3],
        query_start_loc_cpu=prefix_cpu,
        seq_lens=operands[4],
        _seq_lens_cpu=lengths_cpu,
        _num_computed_tokens_cpu=lengths_cpu - queries_cpu,
        num_reqs=len(query_lens),
        num_actual_tokens=tokens,
        max_query_len=max(query_lens),
        max_seq_len=max(seq_lens),
        block_table_tensor=operands[2],
        slot_mapping=slots,
        causal=True,
    )
    spec = FullAttentionSpec(block_size=BLOCK_SIZE, num_kv_heads=1, head_size=HEAD_DIM, dtype=dtype)
    builder = attention_module.AscendMiniMaxM3SparseMetadataBuilder(spec, ["attn"], config, torch.device("npu"))
    metadata = builder.build(0, common)
    layer.indexer = IndexerInputs(operands, metadata.num_decode_tokens)
    main = torch.randn(tokens, (heads + 2) * HEAD_DIM, device="npu", dtype=torch.bfloat16)
    index = torch.randn(tokens, 2 * HEAD_DIM, device="npu", dtype=torch.bfloat16)
    return layer, metadata, main, index, positions_cpu.to("npu")


def assert_same_bytes(actual, expected):
    assert actual.dtype == expected.dtype and actual.shape == expected.shape
    assert torch.equal(actual.cpu().contiguous().view(torch.uint8), expected.cpu().contiguous().view(torch.uint8))


@pytest.mark.parametrize("heads", [8, 16])
@pytest.mark.parametrize("mixed", [False, True], ids=["prefill", "decode_and_prefill"])
@torch.inference_mode()
def test_fp8_producer_and_union_dispatch_match_original_path(heads, mixed):
    if not any(tag in torch.npu.get_device_name(0).lower() for tag in ("950", "910_95")):
        pytest.skip("FP8 producer and mixed attention require A5")
    torch.manual_seed(24871)
    queries, lengths = ([1, 9, 129], [257, 137, 2177]) if mixed else ([129], [2177])
    layer, metadata, main, index, positions = make_dispatch_case(queries, lengths, heads)
    assert metadata.num_decodes == int(mixed) and metadata.num_prefills == len(queries) - int(mixed)
    assert metadata.prefill is not None and metadata.prefill.union_topk_counts is not None
    assert metadata.prefill.union_topk_counts[TOPK].shape == (1, sum(queries) - int(mixed))
    reference_md = replace(metadata, prefill=replace(metadata.prefill, union_topk_counts=None))
    context = SimpleNamespace(
        attn_metadata={"attn": reference_md, "index": SimpleNamespace(slot_mapping=metadata.slot_mapping)}
    )
    results, queries_out, cache_writes = [], [], []
    native_producer = producer_module.minimax_qknorm_rope_cache
    for fast in (False, True):
        context.attn_metadata["attn"] = metadata if fast else reference_md
        layer.indexer.return_prefill_counts = fast

        def prepare(*args, _fast=fast, **kwargs):
            # Production dispatch must request FP8 for both supported batch kinds.
            assert kwargs.pop("query_fp8") is True
            q, iq = native_producer(*args, query_fp8=_fast, **kwargs)
            queries_out.append(q.clone())
            return q, iq

        output = torch.full((sum(queries), heads * HEAD_DIM), float("nan"), device="npu", dtype=torch.bfloat16)
        with (
            patch.object(model_module, "get_forward_context", return_value=context),
            patch.object(attention_module, "get_forward_context", return_value=context),
            patch.object(producer_module, "minimax_qknorm_rope_cache", side_effect=prepare),
        ):
            output = model_module.MiniMaxM3SparseAttention._run_fused_sparse_attention(
                layer, main, positions, output, index
            )
        torch.npu.synchronize()
        assert torch.isfinite(output).all().item()
        results.append(output.clone())
        cache_writes.append([cache.clone() for cache in (*layer.kv_cache, layer.indexer.index_cache.kv_cache[0])])
    assert_same_bytes(queries_out[1], _to_fp8_e4m3(queries_out[0]))
    torch.testing.assert_close(results[1], results[0], rtol=0, atol=0)
    for actual, expected in zip(cache_writes[1], cache_writes[0]):
        assert_same_bytes(actual, expected)
