# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import math
from dataclasses import fields, replace
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
import torch
from vllm.v1.kv_cache_interface import KVCacheConfig, KVCacheTensor
from vllm.v1.worker.utils import AttentionGroup

import vllm_ascend.attention.context_parallel.sfa_cp as cp
import vllm_ascend.attention.indexer_kpool as kpool
import vllm_ascend.attention.sfa_v1 as sfa
from tests.ut.kv_cache_utils import allocate_and_bind_kv_caches
from vllm_ascend.attention.indexer_kpool import AscendIndexerKPoolBackend, AscendIndexerKPoolMetadataBuilder
from vllm_ascend.attention.utils import AscendCommonAttentionMetadata
from vllm_ascend.core.kv_cache_compat import KVCacheGroupSpec
from vllm_ascend.core.kv_cache_interface import AscendIndexerKPoolSpec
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


@pytest.mark.parametrize(("dcp_size", "block_size", "pool"), [(1, 128, 4), (2, 128, 4), (2, 512, 16), (4, 640, 4)])
def test_kpool_dcp_cache_pages_store_only_rank_local_history(dcp_size, block_size, pool):
    spec = _spec(block_size, pool)
    assert spec.dcp_sharded
    assert spec.page_size_bytes == block_size // pool * 128 * 2
    assert AscendIndexerKPoolSpec.merge([spec, spec]) == spec
    config = _config(block_size, dcp_size)
    num_pages = math.ceil(config.model_config.max_model_len / (block_size * dcp_size))
    assert spec.max_memory_usage_bytes(config) == num_pages * spec.page_size_bytes
    raw = torch.zeros(3 * spec.page_size_bytes, dtype=torch.uint8)
    kv_config = KVCacheConfig(
        num_blocks=3,
        kv_cache_tensors=[
            KVCacheTensor(
                size=raw.numel(),
                layers=["indexer"],
                offset=0,
                layer_stride=raw.numel(),
                block_stride=spec.page_size_bytes,
            )
        ],
        kv_cache_groups=[KVCacheGroupSpec(layer_names=["indexer"], kv_cache_spec=spec)],
    )
    from vllm.v1.kv_cache_layout import KVCacheLayout

    layers = {"indexer": SimpleNamespace(get_attn_backend=lambda: AscendIndexerKPoolBackend)}
    _, bound = allocate_and_bind_kv_caches(
        kv_config,
        torch.device("cpu"),
        KVCacheLayout.LBNHC,
        [128],
        layers,
        attn_groups=[AttentionGroup(AscendIndexerKPoolBackend, ["indexer"], spec, 0)],
        allocate=lambda _: raw.view(torch.int8),
    )
    (cache,) = bound["indexer"]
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


@pytest.mark.parametrize("index_topk", [None, 0, -1])
def test_sfa_dcp_indexer_width_rejects_missing_or_invalid_topk(index_topk):
    config = SimpleNamespace(model_config=SimpleNamespace(hf_text_config=SimpleNamespace(index_topk=index_topk)))
    with pytest.raises(RuntimeError, match="index_topk must be set"):
        cp._get_sfa_indexer_output_width(config)


@pytest.mark.parametrize("config", [None, SimpleNamespace(model_config=None)])
def test_sfa_dcp_indexer_width_requires_model_config(config):
    with pytest.raises(RuntimeError, match="index_topk must be set"):
        cp._get_sfa_indexer_output_width(config)


@pytest.mark.parametrize(
    ("config_field", "pool_size", "buffer_width", "expected_width"),
    [
        ("hf_text_config", None, None, 2048),
        ("hf_text_config", 1, None, 2048),
        ("hf_text_config", 4, None, 2051),
        ("hf_text_config", 4, 2048, 2051),
        ("hf_text_config", 4, 2051, 2051),
        ("hf_text_config", 4, 2176, 2176),
        ("hf_config", 16, None, 2063),
    ],
)
def test_sfa_dcp_remap_capacity_includes_tail_and_padding(
    monkeypatch, config_field, pool_size, buffer_width, expected_width
):
    config = SimpleNamespace(index_topk=2048)
    if pool_size is not None:
        config.index_kpool = pool_size

    def base_init(self, *args, **kwargs):
        self.vllm_config = _config(128, 2)
        self.vllm_config.model_config = SimpleNamespace(**{config_field: config})
        self.topk_indices_buffer = torch.empty(1, buffer_width, dtype=torch.int32) if buffer_width is not None else None
        self.dcp_size = 2

    monkeypatch.setattr(cp.DCPImplMixin, "__init__", base_init)
    monkeypatch.setattr(cp, "get_pcp_group", lambda: SimpleNamespace(world_size=1))
    monkeypatch.setattr(cp, "enable_sfa_dcp_sharded_indexer", lambda _: False)
    monkeypatch.setattr(cp.AscendSFADCPImpl, "enable_sparse_sfa_turboquant", False, raising=False)
    impl = cp.AscendSFADCPImpl(4, 128, 1.0, 1, None, None, "auto", None, "decoder", None)
    assert impl._dcp_index_topk == expected_width
    empty_queries = torch.empty(0, 1, expected_width, dtype=torch.int32)
    assert impl._remap_sparse_indices(empty_queries) is empty_queries
    with pytest.raises(RuntimeError, match="exceeds the configured indexer output width"):
        impl._remap_sparse_indices(torch.empty(0, 1, expected_width + 1, dtype=torch.int32))


def test_kpool_dcp_remaps_shared_mtp_buffer_and_preserves_padding(monkeypatch):
    from vllm_ascend.ops.triton import sparse_index_remap

    logical_width, buffer_width = 2051, 2176
    impl = cp.AscendSFADCPImpl.__new__(cp.AscendSFADCPImpl)
    impl.dcp_size, impl.dcp_rank = 2, 0
    impl.vllm_config = _config(128, impl.dcp_size)
    impl.topk_indices_buffer = torch.full((1, buffer_width), -1, dtype=torch.int32)
    impl._dcp_index_topk = cp._get_sfa_indexer_output_width(impl.vllm_config, impl.topk_indices_buffer)
    indices = torch.arange(logical_width, dtype=torch.int32).view(1, 1, -1)
    original = indices.clone()
    impl._update_indexcache_topk_indices(indices)
    shared = impl._get_indexcache_topk_indices(1)
    assert shared.shape == (1, 1, buffer_width)
    torch.testing.assert_close(shared[..., :logical_width], original)
    assert shared[..., logical_width:].eq(-1).all()

    # The kernel has its own numerical tests. Check the shared input at its boundary.
    remap = Mock(return_value=torch.zeros_like(shared))
    monkeypatch.setattr(sparse_index_remap, "remap_sparse_indices_triton", remap)
    assert impl._remap_sparse_indices(shared) is remap.return_value
    remap.assert_called_once_with(shared, 2, 0, 128)
    torch.testing.assert_close(indices, original)
    torch.testing.assert_close(impl.topk_indices_buffer[:, :logical_width], original[:, 0])
    assert impl.topk_indices_buffer[:, logical_width:].eq(-1).all()


def test_kpool_standalone_dcp_prefill_ignores_stale_kernel_pages():
    builder = AscendIndexerKPoolMetadataBuilder(
        _spec(64, 4), ["model.layers.0.indexer.k_cache"], _config(128, 2), torch.device("cpu")
    )
    metadata = SimpleNamespace(block_table=torch.tensor([[7, 3, 11, 99], [5, 91, 92, 93]], dtype=torch.int32))
    common = SimpleNamespace(
        pcp_context=None,
        num_reqs=2,
        num_actual_tokens=8,
        max_query_len=5,
        query_start_loc_cpu=torch.tensor([0, 5, 8]),
        is_prefilling=torch.tensor([True, True]),
        seq_lens=torch.tensor([257, 17], dtype=torch.int32),
    )

    builder._build_dcp_history(metadata, common)

    # The first request has entered a new stripe cycle and only uses one
    # kernel subpage there. The shorter request only uses its first subpage.
    assert metadata.kv_gather_block_ids.tolist() == [3, 5, 7, 11]
    assert metadata.block_table.tolist() == [[2, 0, 6, 4, 3, 0, 7, 0], [1, 0, 5, 0, 0, 0, 0, 0]]


@pytest.mark.parametrize("has_local_queries", [True, False])
def test_kpool_pcp_prefill_gathers_only_allocated_rank_local_pages(has_local_queries):
    config = _config(256, 4)
    builder = AscendIndexerKPoolMetadataBuilder(
        _spec(128, 4), ["model.layers.0.indexer.k_cache"], config, torch.device("cpu")
    )
    global_table = torch.tensor([[7, 3], [5, 99]], dtype=torch.int32)
    local_table = global_table[:1] if has_local_queries else global_table[:0]
    pcp = SimpleNamespace(
        global_batch=SimpleNamespace(num_reqs=2, is_prefilling_np=np.array([True, False])),
        global_block_tables=(global_table,),
        global_block_table_num_blocks=(torch.tensor([2, 1]),),
    )
    metadata = SimpleNamespace(block_table=local_table)
    common = SimpleNamespace(
        pcp_context=pcp,
        pcp_cache_group_idx=0,
        num_reqs=len(local_table),
        seq_lens=torch.ones(len(local_table), dtype=torch.int32),
    )
    builder._build_dcp_history(metadata, common)
    assert metadata.kv_gather_block_ids.tolist() == [3, 5, 7]
    # Pages [7, 3] map to offsets [2, 0] in each rank's sorted [3, 5, 7] segment.
    assert metadata.block_table.tolist() == ([[2, 0, 5, 3, 8, 6, 11, 9]] if has_local_queries else [])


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
    assert builder.dcp_pool_interleave == 32
    assert metadata.block_table.tolist() == [[2, 91]]


@pytest.fixture
def dcp_indexer():
    indexer = kpool.Glm5NextKPoolIndexerBackend.__new__(kpool.Glm5NextKPoolIndexerBackend)
    torch.nn.Module.__init__(indexer)
    indexer.topk_tokens, indexer.index_kpool = 8, 2
    return indexer


@pytest.mark.parametrize(("world_size", "first_position"), [(2, 6), (4, 0), (8, 30)])
def test_kpool_dcp_decode_passes_per_query_causal_pool_lengths(monkeypatch, dcp_indexer, world_size, first_position):
    config = _config(4, world_size)
    config.model_config.max_model_len = 2 * config.cache_config.block_size * world_size  # Two pages per rank.
    config.scheduler_config.max_num_seqs = 4
    builder = AscendIndexerKPoolMetadataBuilder(
        _spec(4, 2), ["model.layers.0.indexer.k_cache"], config, torch.device("cpu")
    )
    # Four MTP rows straddle pool and stripe boundaries. Include empty
    # requests on both sides, a short request and a stale padding position.
    positions = torch.tensor([*range(first_position, first_position + 4), 3, -7])
    metadata = kpool.AscendIndexerKPoolMetadata(
        positions=positions,
        block_size=2,
        compress_ratio=2,
        seq_lens=torch.tensor([0, (first_position + 4) // 2, 0, 2]),
        cum_query_lens=torch.tensor([0, 4, 4, 5]),
        block_table=torch.tensor([[0, 0], [2, 3], [0, 0], [7, 8]], dtype=torch.int32),
        slot_mapping=torch.arange(6),
    )
    query = torch.zeros((6, 1, 4))
    scores = torch.arange(24, dtype=torch.float32).view(6, 4)
    # Simulate selecting the latest completed pool in local and global coordinates.
    merged = torch.full((6, 4), -1, dtype=torch.int32)
    merged[:5, 0] = (positions[:5] + 1) // 2 - 1
    merge = Mock(return_value=merged.unsqueeze(1))
    monkeypatch.setattr(kpool, "distributed_topk", merge)
    for rank in range(world_size):
        group = SimpleNamespace(world_size=world_size, rank_in_group=rank)
        monkeypatch.setattr(kpool, "get_dcp_group", lambda group=group: group)
        expected = [
            sum(pool_id // 2 % world_size == rank for pool_id in range((p + 1) // 2)) for p in positions[:5].tolist()
        ] + [0]
        local = torch.full_like(merged, -1)
        local[:, 0] = torch.tensor(expected) - 1
        op = Mock(return_value=(local, scores))
        selection = builder._build_dcp_selection(metadata, graph_capture=False)
        output = dcp_indexer._select_dcp_pools(op, query, None, None, selection)
        args = op.call_args.kwargs
        assert args["pool_size"] == 1 and args["topk"] == 4 and args["return_value"]
        assert args["actual_seq_q"].tolist() == [1, 2, 3, 4, 5, 6]
        assert args["actual_seq_k"].tolist() == expected
        expected_table = torch.tensor([[2, 3]] * 4 + [[7, 8]] * 2, dtype=torch.int32)
        expected_table[torch.tensor(expected) == 0, 0] = 0
        torch.testing.assert_close(args["block_table"], expected_table)
        assert metadata.block_table.tolist() == [[0, 0], [2, 3], [0, 0], [7, 8]]
        torch.testing.assert_close(merge.call_args.args[0], local.unsqueeze(1))
        torch.testing.assert_close(merge.call_args.args[1], scores.unsqueeze(1))
        assert merge.call_args.args[2:] == (group, 4, 2)
        assert merge.call_args.kwargs["visible_lengths"].tolist() == expected
        torch.testing.assert_close(output, merged)


def test_kpool_dcp_selection_shared_across_layers_and_refreshed_on_replay(monkeypatch, dcp_indexer):
    builder = AscendIndexerKPoolMetadataBuilder(
        _spec(4, 2), ["model.layers.0.indexer.k_cache"], _config(4, 2), torch.device("cpu")
    )
    monkeypatch.setattr(kpool, "get_dcp_group", lambda: SimpleNamespace(rank_in_group=0, world_size=2))
    common = SimpleNamespace(
        pcp_context=None,
        num_actual_tokens=0,
        max_query_len=1,
        num_reqs=0,
        is_prefilling=torch.zeros(2, dtype=torch.bool),
    )
    metadata = kpool.AscendIndexerKPoolMetadata(
        block_table=torch.empty((0, 2), dtype=torch.int32),
        slot_mapping=torch.arange(3),
        seq_lens=torch.empty(0, dtype=torch.int64),
        positions=torch.zeros(3, dtype=torch.int64),
        block_size=2,
        compress_ratio=2,
        cum_query_lens=torch.empty(0, dtype=torch.int64),
    )
    monkeypatch.setattr(builder, "_build_metadata", lambda *_: replace(metadata))
    captured = builder.build_for_graph_capture(common).dcp_selection
    assert captured is not None
    assert captured.pool_lens.tolist() == [0, 0, 0]
    assert not captured.block_table.any()

    # The same padded graph bucket now holds two live queries.
    common.num_actual_tokens = common.num_reqs = 2
    common.query_start_loc_cpu = torch.tensor([0, 1, 2])
    metadata.positions = torch.tensor([3, 1, 99])
    metadata.cum_query_lens = torch.tensor([1, 2])
    metadata.block_table = torch.tensor([[7, 8], [9, 10]], dtype=torch.int32)
    replay = builder.build(0, common).dcp_selection
    assert replay is not None and replay is captured
    assert replay.pool_lens.tolist() == [2, 1, 0]
    assert replay.visible_lengths.dtype == torch.int32
    assert replay.visible_lengths.tolist() == [2, 1, 0]
    assert replay.block_table.tolist() == [[7, 8], [9, 10], [0, 10]]

    indices = torch.zeros(2, 4, dtype=torch.int32)
    op = Mock(return_value=(indices, indices.float()))
    merge = Mock(return_value=indices.unsqueeze(1))
    monkeypatch.setattr(kpool, "distributed_topk", merge)
    for query in (torch.zeros(2, 1, 4), torch.ones(2, 1, 4)):
        dcp_indexer._select_dcp_pools(op, query, None, None, replay)
        assert op.call_args.args[0] is query
        assert op.call_args.args[3].data_ptr() == replay.pool_tail.data_ptr()
        for name, tensor in (
            ("actual_seq_q", replay.query_ends),
            ("actual_seq_k", replay.pool_lens),
            ("block_table", replay.block_table),
        ):
            arg = op.call_args.kwargs[name]
            assert arg.shape[0] == 2 and arg.data_ptr() == tensor.data_ptr()
        assert merge.call_args.kwargs["visible_lengths"].data_ptr() == replay.visible_lengths.data_ptr()

    common.num_actual_tokens = common.num_reqs = 1
    common.query_start_loc_cpu = torch.tensor([0, 1])
    metadata.positions[0] = 1
    metadata.cum_query_lens = torch.tensor([1])
    metadata.block_table = torch.tensor([[11, 12]], dtype=torch.int32)
    assert builder.build_for_drafting(common, draft_index=0).dcp_selection is captured
    assert captured.pool_lens.tolist() == captured.visible_lengths.tolist() == [1, 0, 0]
    assert captured.block_table.tolist() == [[11, 12], [0, 12], [0, 12]]
    metadata.slot_mapping = metadata.slot_mapping.clone()
    assert builder.build_for_graph_capture(common).dcp_selection is not captured


@pytest.mark.parametrize("pcp_size", [1, 2])
@pytest.mark.parametrize("block_size", [128, 640])
def test_nope_dcp_metadata_capacity_covers_partial_pages_and_pcp_rows(monkeypatch, pcp_size, block_size):
    monkeypatch.setattr(sfa, "get_current_hardware_profile", lambda: SimpleNamespace(device_adaptor_family=None))
    config = _config(block_size, 2)
    config.parallel_config.prefill_context_parallel_size = pcp_size
    config.compilation_config = SimpleNamespace(cudagraph_capture_sizes=[])
    state = sfa.SparseMLAMetadataState(_spec(block_size, 4), config, torch.device("cpu"), 128)
    assert state.block_table_buffer.shape == (2 * pcp_size + 1, 4 * (block_size // 128))
    metadata = SimpleNamespace(
        block_table=torch.zeros(1, block_size // 128, dtype=torch.int32), positions=torch.arange(2)
    )
    for count in (2, 1, 2):
        metadata.num_actual_tokens = count
        state.prepare(metadata)
        assert metadata.smla_valid_mask.data_ptr() == state.valid_mask_buffer.data_ptr()
        assert metadata.smla_valid_mask[:, 0].tolist() == [True, count == 2]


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
    cache = torch.randn(1, 128, 1, 128)
    gathered_cache = torch.cat([cache, cache])
    indices = torch.zeros(2, 1, 2051, dtype=torch.int32)
    context = cp.DCPContext(
        slot_mapping=torch.tensor([-1, -1]),
        block_table=torch.tensor([[0]], dtype=torch.int32),
        seq_lens=torch.tensor([128], dtype=torch.int32),
        kv_gather_block_ids=torch.tensor([0]) if prefill else None,
        kv_gather_block_table=torch.tensor([[0, 1]], dtype=torch.int32) if prefill else None,
        gather_context=object(),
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
    metadata.seq_lens = torch.tensor([130], dtype=torch.int32)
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
    selected = operator.call_args.args[3]
    assert selected.block_table is (context.kv_gather_block_table if prefill else context.block_table)
    torch.testing.assert_close(selected.seq_lens, metadata.seq_lens if prefill else context.seq_lens)
    assert impl._merge_dcp_outputs.call_count == int(not prefill)
    if not prefill:
        assert operator.call_args.kwargs["sparse_mode"] == 0
        assert operator.call_args.kwargs["return_lse"]
        torch.testing.assert_close(operator.call_args.kwargs["sinks"], context.smla_sinks)


def _build_nope_dcp_sinks(monkeypatch, dcp_size, num_heads):
    config = _config(128, dcp_size)
    config.model_config.hf_text_config.num_attention_heads = num_heads

    def init_base(self, *args, **kwargs):
        self.nope = True
        self.dcp_size = dcp_size
        self.model_config = config.model_config
        self.kernel_block_size = 128

    monkeypatch.setattr(cp.DCPMetadataBuilderMixin, "__init__", init_base)
    monkeypatch.setattr(cp, "is_dcp_enabled", lambda: True)
    builder = cp.AscendSFADCPMetadataBuilder(_spec(128, 4), [], config, torch.device("cpu"))
    return builder.dcp_smla_sinks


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
    sinks = _build_nope_dcp_sinks(monkeypatch, len(shards), query.shape[1]) if a5 else None
    if a5:
        assert sinks is not None
        unsharded_mass = torch.full((query.shape[1],), math.exp(sfa.SMLA_DEFAULT_SINK_VALUE))
        torch.testing.assert_close(sinks.exp() * len(shards), unsharded_mass)
    metadata = SimpleNamespace(
        block_size=128,
        block_table=torch.zeros(1, 2, dtype=torch.int32),
        dcp_context=SimpleNamespace(),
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
        # Stale captured indices do not make a padded query valid on either backend.
        indices[1].fill_(0)
        raw_output = torch.full_like(query, torch.nan)
        raw_lse = torch.full((1, 2, 2), torch.nan)
        if selected:
            logits = scores[selected].exp()
            mass = logits.sum() + (sinks[0].exp() if sinks is not None else 0)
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
        if sinks is not None:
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
