# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import math
from dataclasses import fields
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
import torch

import vllm_ascend.attention.context_parallel.sfa_cp as cp
import vllm_ascend.attention.indexer_kpool as kpool
import vllm_ascend.attention.sfa_v1 as sfa
from vllm_ascend.attention.indexer_kpool import AscendIndexerKPoolBackend, AscendIndexerKPoolMetadataBuilder
from vllm_ascend.attention.utils import AscendCommonAttentionMetadata
from vllm_ascend.core.kv_cache_interface import AscendIndexerKPoolSpec, AscendIndexerKPoolTailSpec
from vllm_ascend.models.glm5next.cache_views import view_compressed_indexer_cache
from vllm_ascend.utils import enable_sfa_dcp_replicated_indexer


def _config(block_size, dcp_size):
    return SimpleNamespace(
        cache_config=SimpleNamespace(block_size=block_size),
        model_config=SimpleNamespace(
            max_model_len=2 * block_size + 1,
            hf_text_config=SimpleNamespace(index_kpool=4, index_topk=2048),
        ),
        scheduler_config=SimpleNamespace(max_num_batched_tokens=8, max_num_seqs=2),
        parallel_config=SimpleNamespace(
            decode_context_parallel_size=dcp_size,
            prefill_context_parallel_size=1,
            pcp_shard_decode_requests=False,
            cp_kv_cache_interleave_size=block_size,
        ),
    )


@pytest.mark.parametrize(
    ("pcp", "dcp", "impl", "builder"),
    [
        (4, 1, sfa.AscendSFAImpl, sfa.AscendSFAMetadataBuilder),
        (1, 4, cp.AscendSFADCPImpl, cp.AscendSFADCPMetadataBuilder),
        (4, 4, cp.AscendSFADCPImpl, cp.AscendSFAPCPDCPMetadataBuilder),
    ],
)
def test_glm_kpool_selects_main_attention_independently_of_indexer_layout(monkeypatch, pcp, dcp, impl, builder):
    config = _config(2176, dcp)
    config.parallel_config.prefill_context_parallel_size = pcp
    config.attention_config = SimpleNamespace(hisparse_config=None)
    monkeypatch.setattr(sfa, "get_current_vllm_config", lambda: config)
    monkeypatch.setattr(
        sfa, "get_ascend_config", lambda: SimpleNamespace(sparse_kv_offload_config=SimpleNamespace(enabled=False))
    )

    assert sfa.AscendSFABackend.get_impl_cls() is impl
    assert sfa.AscendSFABackend.get_builder_cls() is builder
    assert not enable_sfa_dcp_replicated_indexer(config)


def _spec(block_size, pool):
    return AscendIndexerKPoolSpec(
        block_size=block_size,
        num_kv_heads=1,
        head_size=128,
        dtype=torch.bfloat16,
        model_version="glm5_next",
        tokens_per_state=pool,
        indexes_kv_by_block_stride=True,
    )


@pytest.mark.parametrize("dcp_size", [1, 8])
def test_kpool_builder_rejects_zero_kernel_block_before_interleave(dcp_size):
    with pytest.raises(ValueError, match=r"logical=128, kernel=0"):
        AscendIndexerKPoolMetadataBuilder(
            _spec(0, 4), ["model.layers.0.indexer.k_cache"], _config(128, dcp_size), torch.device("cpu")
        )


@pytest.mark.parametrize("dcp_size", [1, 8])
def test_kpool_backend_initializes_with_dcp(monkeypatch, dcp_size):
    monkeypatch.setattr(
        kpool, "get_current_hardware_profile", lambda: SimpleNamespace(attention_backend_family=object())
    )
    monkeypatch.setattr(kpool.Glm5NextKPoolIndexerBackend, "_init_cann_ops", lambda self: None)
    source = SimpleNamespace(
        vllm_config=_config(128, dcp_size),
        n_head=2,
        head_dim=4,
        topk_tokens=2048,
        q_lora_rank=4,
        index_kpool=4,
        wq_b=torch.nn.Linear(4, 8, bias=False),
        wk_weights_proj=torch.nn.Linear(8, 6, bias=False),
        k_norm=torch.nn.LayerNorm(4),
        softmax_scale=0.5,
        index_kpool_compress_ape=torch.nn.Parameter(torch.zeros(4, 4)),
        index_kpool_compress_gate=torch.nn.Parameter(torch.zeros(4, 8)),
        k_cache=SimpleNamespace(),
        tail_cache=SimpleNamespace(),
        topk_indices_buffer=None,
    )
    backend = kpool.Glm5NextKPoolIndexerBackend(source, qk_rope_head_dim=0)
    assert backend.k_cache is source.k_cache
    assert backend.topk_output_width == 2051


@pytest.mark.parametrize("dcp_size", [1, 2, 4])
@pytest.mark.parametrize("block_size", [128, 512, 640])
@pytest.mark.parametrize("pool", [4, 16])
def test_kpool_dcp_cache_pages_store_only_rank_local_history(dcp_size, block_size, pool):
    spec = _spec(block_size, pool)
    assert spec.dcp_sharded
    assert spec.page_size_bytes == block_size // pool * 128 * 2
    assert AscendIndexerKPoolSpec.merge([spec, spec]) == spec
    config = _config(block_size, dcp_size)
    num_pages = math.ceil(config.model_config.max_model_len / (block_size * dcp_size))
    assert spec.max_memory_usage_bytes(config) == num_pages * spec.page_size_bytes
    raw = torch.zeros(3 * spec.page_size_bytes, dtype=torch.uint8)
    (cache,) = view_compressed_indexer_cache("indexer", spec, raw, AscendIndexerKPoolBackend, 128)
    assert cache.shape == (3 * (block_size // 128), 128 // pool, 1, 128)
    assert cache.data_ptr() == raw.data_ptr()
    rows_per_page = block_size // pool
    flat = cache.view(-1, 128)
    flat[rows_per_page - 1].fill_(1)
    flat[rows_per_page].fill_(2)
    assert flat[rows_per_page - 1].eq(1).all()
    assert flat[rows_per_page].eq(2).all()
    assert not enable_sfa_dcp_replicated_indexer(config)


@pytest.mark.parametrize("with_config", [False, True])
def test_replicated_indexer_uses_active_config_if_available(monkeypatch, with_config):
    config = _config(128, 2) if with_config else None
    if config is not None:
        config.model_config.hf_text_config = SimpleNamespace(model_type="deepseek_v32", index_topk=2048)
    monkeypatch.setattr("vllm.config.get_current_vllm_config_or_none", lambda: config)
    assert enable_sfa_dcp_replicated_indexer() is with_config


def test_kpool_dcp_keeps_tail_replicated():
    tail = AscendIndexerKPoolTailSpec(
        block_size=4,
        sliding_window=4,
        compress_ratio=4,
        ring_capacity=4,
        num_kv_heads=1,
        head_size=128,
        dtype=torch.float32,
    )
    assert not tail.dcp_sharded


@pytest.mark.parametrize(
    ("pool_size", "buffer_width", "expected_width"),
    [(None, None, 2048), (1, None, 2048), (4, None, 2051), (4, 2048, 2051), (4, 2176, 2176), (16, None, 2063)],
)
@pytest.mark.parametrize("config_field", ["hf_text_config", "hf_config"])
def test_sfa_dcp_indexer_width_includes_tail_and_buffer_padding(pool_size, buffer_width, expected_width, config_field):
    config = SimpleNamespace(index_topk=2048)
    if pool_size is not None:
        config.index_kpool = pool_size
    vllm_config = SimpleNamespace(model_config=SimpleNamespace(**{config_field: config}))
    buffer = torch.empty(1, buffer_width, dtype=torch.int32) if buffer_width is not None else None
    assert cp._get_sfa_indexer_output_width(vllm_config, buffer) == expected_width


@pytest.mark.parametrize("index_topk", [None, 0, -1])
def test_sfa_dcp_indexer_width_rejects_missing_or_invalid_topk(index_topk):
    config = SimpleNamespace(model_config=SimpleNamespace(hf_text_config=SimpleNamespace(index_topk=index_topk)))
    with pytest.raises(RuntimeError, match="index_topk must be set"):
        cp._get_sfa_indexer_output_width(config)


@pytest.mark.parametrize("config", [None, SimpleNamespace(model_config=None)])
def test_sfa_dcp_indexer_width_requires_model_config(config):
    with pytest.raises(RuntimeError, match="index_topk must be set"):
        cp._get_sfa_indexer_output_width(config)


@pytest.mark.parametrize("shared_indexer", [False, True])
@pytest.mark.parametrize("buffer_width", [None, 2051, 2176])
def test_kpool_dcp_remap_capacity_includes_unpooled_tail(monkeypatch, shared_indexer, buffer_width):
    def base_init(self, *args, **kwargs):
        self.vllm_config = _config(128, 2)
        self.vllm_config.parallel_config.cp_kv_cache_interleave_size = 128
        self.q_proj = SimpleNamespace(weight=torch.empty(1))
        self.indexer = None if shared_indexer else SimpleNamespace(topk_output_width=2051)
        self.topk_indices_buffer = torch.empty(1, buffer_width, dtype=torch.int32) if buffer_width is not None else None
        self.dcp_size = 2

    monkeypatch.setattr(cp.DCPImplMixin, "__init__", base_init)
    monkeypatch.setattr(cp, "get_pcp_group", lambda: SimpleNamespace(world_size=1))
    monkeypatch.setattr(cp, "enable_sfa_dcp_sharded_indexer", lambda _: False)
    monkeypatch.setattr(cp.AscendSFADCPImpl, "enable_sparse_sfa_turboquant", False, raising=False)
    impl = cp.AscendSFADCPImpl(4, 128, 1.0, 1, None, None, "auto", None, "decoder", None)
    expected_width = max(2051, buffer_width or 0)
    assert impl._dcp_index_topk == expected_width
    empty_queries = torch.empty(0, 1, expected_width, dtype=torch.int32)
    assert impl._remap_sparse_indices(empty_queries) is empty_queries
    with pytest.raises(RuntimeError, match="exceeds the configured indexer output width"):
        impl._remap_sparse_indices(torch.empty(0, 1, expected_width + 1, dtype=torch.int32))


@pytest.mark.parametrize("dcp_size", [2, 8])
@pytest.mark.parametrize("interleave_size", [128, 640])
@pytest.mark.parametrize("dcp_rank", [0, 1])
def test_kpool_dcp_remaps_shared_mtp_buffer_and_preserves_padding(monkeypatch, dcp_size, interleave_size, dcp_rank):
    logical_width, buffer_width = 2051, 2176
    indices = (torch.arange(logical_width, dtype=torch.int32) * 3 + interleave_size - 1).repeat(2, 1)
    indices[1] = indices[1].flip(0)
    indices[:, ::7] = -1

    def base_init(self, *args, **kwargs):
        self.vllm_config = _config(interleave_size, dcp_size)
        self.vllm_config.parallel_config.cp_kv_cache_interleave_size = interleave_size
        self.q_proj = SimpleNamespace(weight=torch.empty(1))
        self.indexer = SimpleNamespace(topk_output_width=logical_width)
        self.topk_indices_buffer = torch.full((2, buffer_width), -1, dtype=torch.int32)
        self.dcp_size, self.dcp_rank = dcp_size, dcp_rank

    monkeypatch.setattr(cp.DCPImplMixin, "__init__", base_init)
    monkeypatch.setattr(cp, "get_pcp_group", lambda: SimpleNamespace(world_size=1))
    monkeypatch.setattr(cp, "enable_sfa_dcp_sharded_indexer", lambda _: False)
    monkeypatch.setattr(cp.AscendSFADCPImpl, "enable_sparse_sfa_turboquant", False, raising=False)
    from vllm_ascend.ops.triton import sparse_index_remap

    def cpu_remap(indices, world, rank, interleave):
        stripes = indices // interleave
        valid = (indices >= 0) & (stripes % world == rank)
        local = stripes // world * interleave + indices % interleave
        order = valid.to(torch.int32).argsort(dim=-1, descending=True, stable=True)
        return local.masked_fill(~valid, -1).gather(-1, order)

    monkeypatch.setattr(sparse_index_remap, "remap_sparse_indices_triton", cpu_remap)
    impl = cp.AscendSFADCPImpl(4, 128, 1.0, 1, None, None, "auto", None, "decoder", None)
    impl._update_indexcache_topk_indices(indices.unsqueeze(1))
    shared_indices = impl._get_indexcache_topk_indices(indices.shape[0])
    original = shared_indices.clone()
    remapped = impl._remap_sparse_indices(shared_indices)
    unpadded = impl._remap_sparse_indices(indices.unsqueeze(1))

    assert remapped.shape == (2, 1, buffer_width)
    torch.testing.assert_close(remapped[..., :logical_width], unpadded)
    assert remapped[..., logical_width:].eq(-1).all()
    torch.testing.assert_close(shared_indices, original)
    for row, actual in zip(indices.tolist(), remapped[:, 0].tolist()):
        expected = [
            index // (dcp_size * interleave_size) * interleave_size + index % interleave_size
            for index in row
            if index >= 0 and index // interleave_size % dcp_size == dcp_rank
        ]
        assert actual == expected + [-1] * (buffer_width - len(expected))


@pytest.mark.parametrize("has_local_queries", [True, False])
def test_kpool_pcp_prefill_gathers_only_allocated_rank_local_pages(monkeypatch, has_local_queries):
    config = _config(256, 4)
    monkeypatch.setattr(kpool, "get_dcp_group", lambda: SimpleNamespace(ranks=[2, 6, 3, 7]))
    builder = AscendIndexerKPoolMetadataBuilder(
        _spec(128, 4), ["model.layers.0.indexer.k_cache"], config, torch.device("cpu")
    )
    global_table = torch.tensor([[4, 5], [8, 99]], dtype=torch.int32)
    local_table = global_table[:1] if has_local_queries else global_table[:0]
    pcp = SimpleNamespace(
        global_batch=SimpleNamespace(num_reqs=2, is_prefilling_np=np.array([True, False])),
        global_block_tables=(global_table,),
        global_block_table_num_blocks=(torch.tensor([2, 1]),),
    )
    metadata = SimpleNamespace(block_table=local_table)
    common = SimpleNamespace(pcp_context=pcp, pcp_cache_group_idx=0, num_reqs=local_table.size(0))
    builder._build_dcp_history(metadata, common)
    assert metadata.kv_gather_block_ids.tolist() == [4, 5, 8]
    # Each pair of kernel pages addresses its logical DCP rank's segment
    # in the AllGather output, whose group ranks are already sorted.
    assert metadata.block_table.tolist() == ([[0, 1, 3, 4, 6, 7, 9, 10]] if has_local_queries else [])


def test_kpool_empty_pcp_rank_participates_in_key_and_scale_gathers(monkeypatch):
    op = kpool.Glm5NextKPoolIndexerBackend.__new__(kpool.Glm5NextKPoolIndexerBackend)
    torch.nn.Module.__init__(op)
    op.topk_tokens, op.index_kpool, op.topk_indices_buffer = 8, 4, None
    metadata = kpool.AscendIndexerKPoolMetadata(
        block_table=torch.empty(0, 2, dtype=torch.int32),
        slot_mapping=torch.empty(0, dtype=torch.int64),
        seq_lens=torch.empty(0, dtype=torch.int32),
        positions=torch.empty(0, dtype=torch.int64),
        block_size=32,
        compress_ratio=4,
        kv_gather_block_ids=torch.tensor([1, 3]),
    )
    group = object()
    monkeypatch.setattr(kpool, "get_dcp_group", lambda: group)
    gather = Mock(side_effect=lambda data, group, async_op: (data, None))
    monkeypatch.setattr(kpool, "all_gather_async", gather)
    keys = torch.arange(4, dtype=torch.float32).view(4, 1, 1, 1).to(torch.float8_e4m3fn)
    scales = torch.arange(4, dtype=torch.float32).view(4, 1, 1, 1) + 10

    result = op._forward_cann(
        torch.empty(0, 2),
        torch.empty(0, 1, 1),
        torch.empty(0, 1),
        keys,
        torch.empty(4, 4, 2),
        metadata,
        SimpleNamespace(),
        compute_topk=True,
        indexer_scale_cache=scales,
    )

    assert result.shape == (0, 1, 11)
    assert gather.call_count == 2
    keys_call, scales_call = gather.call_args_list
    assert keys_call.args[1] is scales_call.args[1] is group
    assert keys_call.kwargs == scales_call.kwargs == {"async_op": False}
    torch.testing.assert_close(keys_call.args[0], keys.view(torch.uint8)[[1, 3]])
    torch.testing.assert_close(scales_call.args[0], scales[[1, 3]])


@pytest.mark.parametrize("reuse_output", [False, True])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float8_e4m3fn, torch.int8], ids=["bf16", "fp8", "int8"])
def test_kpool_mixed_dcp_gathers_only_prefill_and_merges_decode_candidates(monkeypatch, reuse_output, dtype):
    config = _config(128, 2)
    config.speculative_config = SimpleNamespace(num_speculative_tokens=1)
    builder = AscendIndexerKPoolMetadataBuilder(
        _spec(128, 4), ["model.layers.0.indexer.k_cache"], config, torch.device("cpu")
    )
    local_table = torch.tensor([[2, 3], [7, 8]], dtype=torch.int32)
    offsets = torch.tensor([0, 2, 5], dtype=torch.int32)
    positions = torch.tensor([130, 131, 0, 1, 2])
    metadata = kpool.AscendIndexerKPoolMetadata(
        block_table=local_table,
        slot_mapping=torch.full((5,), -1, dtype=torch.int64),
        seq_lens=torch.tensor([33, 0], dtype=torch.int32),
        positions=positions,
        block_size=32,
        compress_ratio=4,
        cum_query_lens=offsets[1:],
        num_actual_tokens=5,
        query_start_loc=offsets,
        start_pos=torch.tensor([130, 0], dtype=torch.int32),
        pool_tail=torch.tensor([0, 3]),
        pooled_slot_mapping=torch.empty(0, dtype=torch.int64),
        dcp_pool_interleave=32,
    )
    common = SimpleNamespace(
        pcp_context=None,
        num_reqs=2,
        max_query_len=3,
        num_actual_tokens=5,
        query_start_loc_cpu=offsets,
        is_prefilling=torch.tensor([False, True]),
    )
    builder._build_dcp_history(metadata, common)
    assert metadata.block_table is local_table
    prefill = metadata.dcp_prefill_metadata
    assert prefill is not None
    assert metadata.dcp_num_decode_tokens == 2
    assert prefill.kv_gather_block_ids.tolist() == [7, 8]
    assert prefill.block_table.tolist() == [[0, 2, 1, 3]]
    assert prefill.cum_query_lens.tolist() == [3]

    op = kpool.Glm5NextKPoolIndexerBackend.__new__(kpool.Glm5NextKPoolIndexerBackend)
    torch.nn.Module.__init__(op)
    op.topk_tokens, op.index_kpool, op.head_dim = 8, 4, 1
    op.topk_indices_buffer = torch.full((5, 12), -1, dtype=torch.int32) if reuse_output else None
    op.wk_weights_proj = torch.nn.Linear(2, 2, bias=False)
    op.k_norm = torch.nn.LayerNorm(1)
    op.index_kpool_compress_gate = torch.zeros(1, 2)
    op.index_kpool_compress_ape = torch.zeros(4, 1)
    op._prepare_keypool_state = Mock(return_value=torch.empty(0))
    op._key_pool = Mock(return_value=torch.empty(0, op.head_dim))
    op._write_keypool_caches = Mock()
    op._cann_pool_key_indexer = object()
    group = SimpleNamespace(world_size=2, rank_in_group=0)
    monkeypatch.setattr(kpool, "get_dcp_group", lambda: group)
    monkeypatch.setattr(
        kpool, "get_forward_context", lambda: SimpleNamespace(cudagraph_runtime_mode=kpool.CUDAGraphMode.NONE)
    )
    merge = Mock(side_effect=lambda ids, *args, **kwargs: ids)
    monkeypatch.setattr(kpool, "distributed_topk", merge)

    def select(_operator, query, cache, weights, tails, **kwargs):
        marker = query[:, 0].to(torch.int32)
        indices = marker.expand(-1, kwargs["topk"]).contiguous()
        return indices, indices.float()

    def pack(indices, scoring, topk, pool, output, **kwargs):
        width = topk + pool - 1
        packed = indices[:, :1].expand(-1, width)
        if output is None:
            return packed.unsqueeze(1)
        output[: len(indices), :width].copy_(packed)
        return output[: len(indices), :width].unsqueeze(1)

    op._pool_key_indexer = Mock(side_effect=select)
    op._pack_keypool_indices = Mock(side_effect=pack)
    cache = torch.empty(9, 32, 1, 1, dtype=dtype)
    gathered = torch.empty(4, 32, 1, 1, dtype=dtype)
    scale_dtype = torch.float16 if dtype == torch.int8 else torch.float32
    scales = torch.ones(9, 32, 1, 1, dtype=scale_dtype) if dtype != torch.bfloat16 else None
    gathered_scales = torch.full((4, 32, 1, 1), 2.0, dtype=scale_dtype) if scales is not None else None
    op._gather_dcp_history = Mock(return_value=(gathered, gathered_scales))
    calls = Mock()
    calls.attach_mock(op._write_keypool_caches, "write")
    calls.attach_mock(op._gather_dcp_history, "gather")
    calls.attach_mock(merge, "merge")
    tail_metadata = SimpleNamespace(block_size=4, cann_inputs=SimpleNamespace(retained_indices=None))
    query = torch.arange(5, dtype=torch.bfloat16).view(5, 1, 1)
    result = op._forward_cann(
        torch.empty(5, 2),
        query,
        torch.empty(5, 1),
        cache,
        torch.empty(2, 4, 2),
        metadata,
        tail_metadata,
        compute_topk=True,
        indexer_scale_cache=scales,
    )

    assert [call[0] for call in calls.mock_calls] == ["write", "gather", "merge"]
    assert op._write_keypool_caches.call_args.args[5] is metadata
    gather = op._gather_dcp_history.call_args
    assert gather.args[0] is cache and gather.args[1] is scales
    torch.testing.assert_close(gather.args[2], torch.tensor([7, 8], dtype=torch.int32))
    decode, prefill_call = op._pool_key_indexer.call_args_list
    assert decode.kwargs["return_value"] and not prefill_call.kwargs.get("return_value")
    assert decode.args[2] is cache and prefill_call.args[2] is gathered
    torch.testing.assert_close(decode.kwargs["block_table"], local_table[:1].expand(2, -1))
    torch.testing.assert_close(prefill_call.kwargs["block_table"], prefill.block_table)
    assert prefill_call.kwargs["actual_seq_k"].tolist() == [0]
    if scales is not None:
        assert decode.args[0].keywords["k_descale"].data_ptr() == scales.data_ptr()
        assert prefill_call.args[0].keywords["k_descale"].data_ptr() == gathered_scales.data_ptr()
    assert merge.call_args.args[0].shape == (2, 1, 2)
    torch.testing.assert_close(result[:, 0, 0], torch.arange(5, dtype=torch.int32))
    if reuse_output:
        assert result.data_ptr() == op.topk_indices_buffer.data_ptr()
        assert op.topk_indices_buffer[:, 11].eq(-1).all()


def test_kpool_dcp_writer_keeps_owner_mask_and_global_positions(monkeypatch):
    import vllm_ascend.ops.triton.glm5_next_cann_keypool as triton_keypool

    config = _config(128, 2)
    builder = AscendIndexerKPoolMetadataBuilder(
        _spec(128, 4), ["model.layers.0.indexer.k_cache"], config, torch.device("cpu")
    )
    positions = torch.tensor([127, 128, 129, 130, 131, 99999])
    query_start = torch.tensor([0, 5], dtype=torch.int32)
    slots = torch.tensor([-1, 256, 257, 258, 259, -1], dtype=torch.int64)
    common = AscendCommonAttentionMetadata(
        query_start_loc=query_start,
        query_start_loc_cpu=query_start.clone(),
        seq_lens=torch.tensor([132], dtype=torch.int32),
        num_reqs=1,
        num_actual_tokens=5,
        num_input_tokens=6,
        max_query_len=5,
        max_seq_len=132,
        positions=positions,
        block_table_tensor=torch.tensor([[2, 91]], dtype=torch.int32),
        slot_mapping=slots,
    )

    def build_keypool_metadata(source, buffers, tokens, source_tokens, block_size, pool_size):
        assert source.slot_mapping is slots
        assert source.positions is positions
        assert (tokens, source_tokens, block_size, pool_size) == (6, 6, 128, 4)
        return (positions, slots, None, None, query_start, None, None, None)

    monkeypatch.setattr(triton_keypool, "build_keypool_metadata", build_keypool_metadata)
    metadata = builder._build_metadata(common, graph_capture=False)
    assert metadata.dcp_pool_interleave == 32
    assert metadata.block_table.tolist() == [[2, 91]]


@pytest.mark.parametrize("world_size", [2, 4, 8])
@pytest.mark.parametrize("first_position", [0, 6, 30])
def test_kpool_dcp_decode_passes_per_query_causal_pool_lengths(monkeypatch, world_size, first_position):
    # Four MTP rows straddle pool and stripe boundaries. The second request
    # is short; the last row has a stale padding position.
    positions = torch.tensor([*range(first_position, first_position + 4), 3, -7])
    metadata = SimpleNamespace(
        positions=positions,
        cum_query_lens=torch.tensor([4, 5]),
        block_table=torch.tensor([[2, 3], [7, 8]], dtype=torch.int32),
        dcp_pool_interleave=2,
    )
    indexer = SimpleNamespace(topk_tokens=8, index_kpool=2)
    query = torch.zeros((6, 1, 4))
    scores = torch.zeros((6, 4))
    indices = torch.full((6, 4), -1, dtype=torch.int32)
    op = Mock(return_value=(indices, scores))
    merge = Mock(return_value=indices.unsqueeze(1))
    monkeypatch.setattr(kpool, "distributed_topk", merge)
    for rank in range(world_size):
        group = SimpleNamespace(world_size=world_size, rank_in_group=rank)
        monkeypatch.setattr(kpool, "get_dcp_group", lambda group=group: group)
        output = kpool.Glm5NextKPoolIndexerBackend._select_dcp_pools(indexer, op, query, None, None, metadata)
        expected = [
            sum(pool_id // 2 % world_size == rank for pool_id in range((p + 1) // 2)) for p in positions[:5].tolist()
        ] + [0]
        args = op.call_args.kwargs
        assert args["pool_size"] == 1 and args["topk"] == 4 and args["return_value"]
        assert args["actual_seq_q"].tolist() == [1, 2, 3, 4, 5, 6]
        assert args["actual_seq_k"].tolist() == expected
        expected_table = torch.tensor([[2, 3]] * 4 + [[7, 8]] * 2, dtype=torch.int32)
        expected_table[torch.tensor(expected) == 0, 0] = 0
        torch.testing.assert_close(args["block_table"], expected_table)
        assert metadata.block_table.tolist() == [[2, 3], [7, 8]]
        assert merge.call_args.args[0].shape == merge.call_args.args[1].shape == (6, 1, 4)
        assert merge.call_args.args[2:] == (group, 4, 2)
        assert merge.call_args.kwargs["visible_lengths"].tolist() == expected
        torch.testing.assert_close(output, indices)


@pytest.mark.parametrize("pcp", [False, True])
def test_nope_dcp_prefill_keeps_scheduler_subpages_together(pcp):
    cls = cp.AscendSFAPCPDCPMetadataBuilder if pcp else cp.AscendSFADCPMetadataBuilder
    builder = cls.__new__(cls)
    builder.nope, builder.blocks_per_phys_block, builder.dcp_size = True, 4, 2
    builder.device = torch.device("cpu")
    builder.kernel_block_size = 128
    builder.cp_kv_cache_interleave_size = 512
    builder.arange_buffer = torch.arange(8, dtype=torch.int32)
    table = torch.tensor([[8, 9, 10, 11]], dtype=torch.int32)
    kwargs = dict(global_dcp_block_table=table, global_dcp_num_blocks=torch.tensor([4])) if pcp else {}
    selected, gathered_table = builder._build_compact_kv_gather_metadata(table, **kwargs)
    torch.testing.assert_close(selected, table[0])
    assert gathered_table.tolist() == [[0, 1, 2, 3, 4, 5, 6, 7]]


@pytest.mark.parametrize("pcp_size", [1, 2])
@pytest.mark.parametrize("block_size", [128, 640])
def test_nope_dcp_metadata_capacity_covers_partial_pages_and_pcp_rows(monkeypatch, pcp_size, block_size):
    monkeypatch.setattr(sfa, "get_current_hardware_profile", lambda: SimpleNamespace(device_adaptor_family=None))
    config = _config(block_size, 2)
    config.parallel_config.prefill_context_parallel_size = pcp_size
    config.compilation_config = SimpleNamespace(cudagraph_capture_sizes=[])
    state = sfa.SparseMLAMetadataState(_spec(block_size, 4), config, torch.device("cpu"), 128)
    assert state.block_table_buffer.shape == (2 * pcp_size + 1, 4 * (block_size // 128))


@pytest.mark.parametrize("prefill", [False, True])
def test_nope_dcp_uses_single_cache_and_the_correct_attention_view(monkeypatch, prefill):
    impl = cp.AscendSFADCPImpl.__new__(cp.AscendSFADCPImpl)
    impl.qk_rope_head_dim, impl.scale = 0, 0.125
    impl._local_topk = False
    impl._sharded_indexer = False
    impl.enable_sparse_sfa_c8 = impl.enable_sparse_sfa_turboquant = False
    impl.dcp_group = object()
    query = torch.randn(2, 4, 128)
    rope = query[..., :0]
    cache = torch.randn(3, 128, 1, 128)
    gathered_cache = torch.cat([cache, cache])
    indices = torch.zeros(2, 1, 2051, dtype=torch.int32)
    context = cp.DCPContext(
        slot_mapping=torch.tensor([0, -1]),
        block_table=torch.tensor([[0]], dtype=torch.int32),
        seq_lens=torch.tensor([1], dtype=torch.int32),
        kv_gather_block_ids=torch.tensor([0, 2]),
        kv_gather_block_table=torch.tensor([[0, 3]], dtype=torch.int32),
        smla_sinks=torch.full((4,), 1.0 - math.log(2)),
    )
    metadata = cp.AscendSFADCPMetadata.__new__(cp.AscendSFADCPMetadata)
    # Populate all dataclass fields so replace() retains the metadata type.
    for field in fields(metadata):
        if not hasattr(metadata, field.name):
            setattr(metadata, field.name, None)
    metadata.dcp_context = context
    metadata.num_prefills = int(prefill)
    metadata.block_size = 128
    impl._start_dcp_gather = Mock(return_value=object())
    if prefill:
        impl._record_dcp_kv_gather_context((cache,), metadata)
        torch.testing.assert_close(impl._start_dcp_gather.call_args.args[0], cache[[0, 2]])
    else:
        context.kv_gather_block_ids = None
        context.kv_gather_block_table = None
        context.gather_context = object()
    impl._finish_dcp_gather = Mock(return_value=(gathered_cache,) if prefill else (query, rope))
    impl._remap_sparse_indices = Mock(return_value=indices)
    output, lse = torch.randn_like(query), torch.zeros(2, 4, 1)
    operator = Mock(return_value=output if prefill else (output, lse))
    monkeypatch.setattr(cp, "sparse_mla", operator)
    monkeypatch.setattr(cp, "enable_sfa_dcp_force_tmajor_restore", lambda: False)
    impl._merge_dcp_outputs = Mock(return_value=output)
    actual = impl._execute_sparse_flash_attention_process(query, rope, (cache,), indices, metadata, None, None)
    torch.testing.assert_close(actual, output)
    assert operator.call_args.args[1] is (gathered_cache if prefill else cache)
    assert operator.call_args.args[3].block_table is (context.kv_gather_block_table if prefill else context.block_table)
    assert impl._merge_dcp_outputs.call_count == int(not prefill)
    if not prefill:
        assert operator.call_args.kwargs["sparse_mode"] == 0
        assert operator.call_args.kwargs["return_lse"]
        torch.testing.assert_close(operator.call_args.kwargs["sinks"], context.smla_sinks)


@pytest.mark.parametrize("a5", [False, True])
@pytest.mark.parametrize(
    "shards", [([0, 1], [2]), ([], [0, 1, 2]), ([], [], [0, 1, 2], [])], ids=["split", "single-owner", "three-empty"]
)
def test_nope_dcp_lse_merge_matches_unsharded_attention(monkeypatch, a5, shards):
    # An empty local selection must contribute zero output, not NaNs. On A5
    # each shard contributes only 1/D of the original sink's denominator.
    scores = torch.tensor([0.3, -0.8, 1.2])
    values = torch.randn(3, 128)
    query = torch.zeros(2, 2, 128)
    sinks = torch.full((2,), sfa.SMLA_DEFAULT_SINK_VALUE - math.log(len(shards)))
    metadata = SimpleNamespace(
        block_size=128,
        block_table=torch.zeros(1, 2, dtype=torch.int32),
        query_start_loc=torch.tensor([0, 1], dtype=torch.int32),
        seq_lens=torch.tensor([3], dtype=torch.int32),
        smla_metadata=torch.zeros(1024, dtype=torch.int32) if a5 else None,
        smla_topk_length=torch.zeros(2, 1, dtype=torch.int32),
        smla_valid_mask=torch.tensor([[True], [False]]),
        smla_sinks=torch.ones(2),
    )
    monkeypatch.setattr(sfa, "build_smla_metadata", lambda *args, **kwargs: args[1])
    partial_outputs, partial_lses = [], []
    for selected in shards:
        indices = torch.full((2, 1, 3), -1, dtype=torch.int32)
        indices[0, 0, : len(selected)] = torch.arange(len(selected), dtype=torch.int32)
        if a5:
            # Stale captured indices do not make a padded query valid.
            indices[1].fill_(0)
        raw_output = torch.full_like(query, torch.nan)
        raw_lse = torch.full((1, 2, 2), torch.nan)
        if selected:
            logits = scores[selected].exp()
            mass = logits.sum() + (sinks[0].exp() if a5 else 0)
            raw_output[0] = (logits[:, None] * values[selected]).sum(0) / mass
            raw_lse[0, 0] = mass.log()
        if a5:

            def smla_operator(q, raw_output=raw_output, raw_lse=raw_lse, **kwargs):
                assert kwargs["return_softmax_lse"]
                torch.testing.assert_close(kwargs["sinks"], sinks)
                return raw_output, raw_lse

            monkeypatch.setattr(sfa, "_get_sparse_flash_mla_ops", lambda: (smla_operator, None))
        else:

            def sfa_operator(raw_output=raw_output, raw_lse=raw_lse, **kwargs):
                assert kwargs["sparse_mode"] == 0 and kwargs["return_softmax_lse"]
                return raw_output, raw_lse.permute(2, 1, 0), torch.ones(2, 2, 1)

            monkeypatch.setattr(torch.ops._C_ascend, "npu_sparse_flash_attention", sfa_operator, raising=False)
        out, lse = sfa.sparse_mla(
            query,
            torch.zeros(1, 128, 1, 128),
            indices,
            metadata,
            1.0,
            return_lse=True,
            sparse_mode=0,
            sinks=sinks,
        )
        empty_rows = [1] if selected else [0, 1]
        assert out[empty_rows].eq(0).all()
        if a5:
            assert metadata.smla_topk_length[:, 0].tolist() == [len(selected), 0]
            torch.testing.assert_close(lse[empty_rows, :, 0], sinks.expand(len(empty_rows), -1))
        else:
            assert lse[empty_rows].isneginf().all()
        partial_outputs.append(out[0])
        partial_lses.append(lse[0])
    weights = torch.stack(partial_lses).softmax(0)
    merged = (torch.stack(partial_outputs) * weights).sum(0)
    denominator = scores.exp().sum() + (math.exp(sfa.SMLA_DEFAULT_SINK_VALUE) if a5 else 0)
    expected = (scores.exp()[:, None] * values).sum(0) / denominator
    torch.testing.assert_close(merged, expected.expand_as(merged))
