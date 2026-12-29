# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""GLM-Next cache specs and compressed-cache addressing."""

import sys
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
import torch
from vllm.config import ParallelConfig
from vllm.v1.core.block_pool import BlockPool
from vllm.v1.worker.utils import select_common_block_size

from vllm_ascend.attention.attention_v1 import AscendCommonAttentionMetadata
from vllm_ascend.attention.indexer_kpool import (
    AscendIndexerKPoolBackend,
    AscendIndexerKPoolMetadataBuilder,
    AscendIndexerKPoolTailBackend,
    AscendIndexerKPoolTailMetadataBuilder,
)
from vllm_ascend.core.kv_cache_compat import KVCacheGroupSpec, legacy_manager_config, register_all_kvcache_specs
from vllm_ascend.core.kv_cache_interface import (
    AscendIndexerKPoolSpec,
    AscendIndexerKPoolTailSpec,
    AscendMLAAttentionSpec,
    get_kv_cache_compression_ratio,
    is_prefix_cacheable,
)
from vllm_ascend.models.glm5next.kv_cache import (
    Glm5NextIndexerCache,
    Glm5NextTailCache,
    KpoolTailManager,
    format_indexer_kpool_slot_mapping,
    get_kpool_tail_ring_capacity,
)

pytestmark = pytest.mark.usefixtures("keypool_kernels")


@pytest.fixture
def keypool_kernels(monkeypatch):
    def metadata(common, buffers, tokens, *_, **kwargs):
        n = common.num_reqs
        keys = "positions slot_mapping seq_lens raw_seq_lens query_start_loc cum_query_lens start_pos pool_tail"
        sizes = (tokens, tokens, n, n, n + 1, n, n, n)
        return tuple(getattr(buffers, key)[:size] for key, size in zip(keys.split(), sizes))

    kernels = SimpleNamespace(
        build_keypool_metadata=MagicMock(side_effect=metadata),
        build_tail_inputs=MagicMock(),
    )
    monkeypatch.setitem(sys.modules, "vllm_ascend.ops.triton.glm5_next_cann_keypool", kernels)
    return kernels


def _ratio_kwargs(ratio: int) -> dict[str, int]:
    return {"tokens_per_state": ratio}


@pytest.mark.parametrize(("pool", "lookahead", "capacity"), [(4, 0, 4), (4, 3, 7), (16, 5, 21)])
def test_tail_ring_capacity_retains_speculative_lookahead(pool, lookahead, capacity):
    config = SimpleNamespace(
        speculative_config=(None if lookahead == 0 else SimpleNamespace(num_speculative_tokens=lookahead))
    )
    assert get_kpool_tail_ring_capacity(config, pool) == capacity


@pytest.mark.parametrize("capacity", [4, 9, 12])
def test_tail_uses_one_full_precision_page(capacity):
    register_all_kvcache_specs(None)
    spec = AscendIndexerKPoolTailSpec(
        block_size=4,
        ring_capacity=capacity,
        sliding_window=4,
        compress_ratio=4,
        num_kv_heads=1,
        head_size=128,
        dtype=torch.float32,
    )
    assert spec.page_size_bytes == 2 * capacity * 128 * 4
    assert spec.block_size == spec.compress_ratio == 4
    assert spec.num_states == spec.get_num_kernel_states(4) == capacity
    assert not spec.dcp_sharded
    assert spec.uses_slot_mapping
    kernel_block_size = select_common_block_size(4, [AscendIndexerKPoolTailBackend], [spec])
    assert kernel_block_size == 4
    assert spec.copy_with_new_block_size(kernel_block_size) == spec
    assert spec.real_page_size_bytes == spec.unpadded_page_size_bytes == spec.page_size_bytes
    padded_spec = replace(spec, page_size_padded=spec.page_size_bytes + 256)
    assert padded_spec.page_size_bytes == spec.page_size_bytes + 256
    assert padded_spec.real_page_size_bytes == padded_spec.unpadded_page_size_bytes == spec.page_size_bytes
    with pytest.raises(AssertionError):
        _ = replace(spec, page_size_padded=spec.page_size_bytes - 1).page_size_bytes
    merged_spec = AscendIndexerKPoolTailSpec.merge([spec, replace(spec)])
    assert merged_spec == spec and merged_spec is not spec
    with pytest.raises(AssertionError):
        AscendIndexerKPoolTailSpec.merge([spec, padded_spec])
    larger_ring = replace(spec, ring_capacity=capacity + 1)
    assert not spec.is_uniform_with_collection({"larger_ring": larger_ring})
    with pytest.raises(AssertionError):
        AscendIndexerKPoolTailSpec.merge([spec, larger_ring])
    with pytest.raises(AssertionError):
        AscendIndexerKPoolTailSpec.merge([object()])
    assert legacy_manager_config(spec).manager_cls is KpoolTailManager
    assert spec.max_admission_blocks_per_request(16, 1024) == 1
    assert spec.max_admission_blocks_per_request(8192, 131072) == 1
    assert not spec.prefix_cacheable
    assert not is_prefix_cacheable(spec)
    assert spec.is_circular
    context_parallel_config = SimpleNamespace(
        model_config=SimpleNamespace(max_model_len=1024),
        parallel_config=ParallelConfig(
            decode_context_parallel_size=2,
            prefill_context_parallel_size=2,
        ),
    )
    assert spec.max_memory_usage_bytes(context_parallel_config) == spec.page_size_bytes


@pytest.mark.parametrize(
    ("dtype", "block_size", "sliding_window"),
    [
        (torch.bfloat16, 4, 4),
        (torch.float32, 2, 4),
    ],
)
def test_invalid_state_layout_is_rejected(dtype, block_size, sliding_window):
    with pytest.raises(ValueError):
        AscendIndexerKPoolTailSpec(
            block_size=4,
            ring_capacity=block_size,
            sliding_window=sliding_window,
            compress_ratio=4,
            num_kv_heads=1,
            head_size=256,
            dtype=dtype,
        )


def test_completed_pool_slots_preserve_logical_block_padding():
    slots = torch.tensor([0, 14, 15, 16, 127, 128, 143, -1])
    positions = torch.tensor([0, 14, 15, 16, 127, 128, 143, 15])
    actual = format_indexer_kpool_slot_mapping(slots, positions, 128, 16)
    assert actual.tolist() == [-1, -1, 0, -1, 7, -1, 8, -1]


def test_tail_manager_retains_one_private_block_until_free():
    spec = AscendIndexerKPoolTailSpec(
        block_size=4,
        ring_capacity=4,
        sliding_window=4,
        compress_ratio=4,
        num_kv_heads=1,
        head_size=128,
        dtype=torch.float32,
    )
    pool = BlockPool(12, True, 4)
    layout = KVCacheGroupSpec(["tail"], spec)
    manager = KpoolTailManager(layout, pool, True, 1, scheduler_block_size=16)
    initially_free = pool.get_num_free_blocks()
    assert manager.get_num_blocks_to_allocate("a", 1000, [], 0, 0, 1000, prefill_end=1000) == 1
    a = manager.allocate_new_blocks("a", 1000, 1000)
    b = manager.allocate_new_blocks("b", 3, 3)
    assert len(a) == len(b) == 1
    assert a[0].block_id != b[0].block_id
    for tokens in (1001, 4096, 131072):
        assert manager.allocate_new_blocks("a", tokens, tokens) == []
        manager.remove_skipped_blocks("a", tokens)
        assert manager.req_to_blocks["a"] == a
        assert (
            manager.get_num_blocks_to_allocate("a", tokens, [], tokens - 1, tokens - 1, tokens, prefill_end=1000) == 0
        )
    request = SimpleNamespace(request_id="a")
    manager.cache_blocks(request, 131072, replay_boundaries=())
    manager.cache_blocks(request, 131072, replay_boundaries=[16])
    assert a[0].block_hash is None
    assert not manager.prefix_cacheable(manager.manager_config)
    assert "a" not in manager.num_cached_block
    pool.free_blocks(manager.pop_blocks_for_free("a"))
    assert pool.get_num_free_blocks() == initially_free - 1
    assert manager.req_to_blocks["b"] == b
    pool.free_blocks(manager.pop_blocks_for_free("b"))
    assert pool.get_num_free_blocks() == initially_free


def test_tail_manager_prefix_hit_has_no_shared_blocks():
    spec = AscendIndexerKPoolTailSpec(
        block_size=4,
        ring_capacity=4,
        sliding_window=4,
        compress_ratio=4,
        num_kv_heads=1,
        head_size=128,
        dtype=torch.float32,
    )
    pool = BlockPool(8, True, 4)
    layout = KVCacheGroupSpec(["tail"], spec)
    manager = KpoolTailManager(layout, pool, True, 1, scheduler_block_size=16, needs_kv_cache_zeroing=True)
    blocks, hit = manager.find_longest_cache_hit(
        [],
        4096,
        [1, 3],
        pool,
        block_size=spec.block_size,
        manager_config=KpoolTailManager.config(),
        alignment_tokens=16,
    )
    assert blocks == ([], []) and hit == 0
    manager.allocate_external_computed_blocks("hit", 1024, 0, record_for_zeroing=False)
    assert len(manager.req_to_blocks["hit"]) == 1
    assert manager.take_new_block_ids() == []
    manager.allocate_external_computed_blocks("hit", 1024, 512)
    assert len(manager.req_to_blocks["hit"]) == 1
    pool.free_blocks(manager.pop_blocks_for_free("hit"))
    manager.allocate_external_computed_blocks("zero", 0, 512, record_for_zeroing=True)
    assert manager.take_new_block_ids() == [manager.req_to_blocks["zero"][0].block_id]
    pool.free_blocks(manager.pop_blocks_for_free("zero"))


@pytest.mark.parametrize("ratio", [0, 1, 3])
def test_invalid_pool_geometry_is_rejected(ratio):
    with pytest.raises(ValueError):
        format_indexer_kpool_slot_mapping(torch.tensor([0]), torch.tensor([0]), 128, ratio)


@pytest.mark.parametrize("storage_block_size", [8, 24, 144, 1536, 2048])
@pytest.mark.parametrize("split_kernel_pages", [False, True])
def test_indexer_metadata_addresses_complete_storage_pages(storage_block_size, split_kernel_pages):
    pool_size = 16
    logical_size = storage_block_size * pool_size
    kernel_block_size = 128 if split_kernel_pages else logical_size
    split = logical_size // kernel_block_size
    config = SimpleNamespace(
        cache_config=SimpleNamespace(block_size=logical_size),
        scheduler_config=SimpleNamespace(max_num_batched_tokens=4, max_num_seqs=1),
        model_config=SimpleNamespace(max_model_len=logical_size * 3),
        parallel_config=ParallelConfig(
            decode_context_parallel_size=1,
            prefill_context_parallel_size=1,
        ),
    )
    spec = AscendMLAAttentionSpec(
        block_size=logical_size,
        num_kv_heads=1,
        head_size=128,
        dtype=torch.bfloat16,
        tokens_per_state=pool_size,
        model_version="glm5_next",
    )
    # Match the copied spec supplied by AttentionGroup.create_metadata_builders().
    kernel_spec = spec.copy_with_new_block_size(kernel_block_size)
    builders = [
        AscendIndexerKPoolMetadataBuilder(kernel_spec, ["layer.indexer.k_cache"], config, torch.device("cpu"))
        for _ in range(2)
    ]
    pages = torch.tensor([[7, 2, -1]], dtype=torch.int32)
    expanded = (pages.unsqueeze(-1) * split + torch.arange(split)).reshape(1, -1).int()
    expanded[:, -split:] = -1
    common = SimpleNamespace(
        pcp_context=None,
        pcp_cache_group_idx=None,
        num_reqs=1,
        num_input_tokens=4,
        num_actual_tokens=3,
        max_query_len=3,
        query_start_loc=torch.tensor([0, 3], dtype=torch.int32),
        seq_lens=torch.tensor([logical_size + pool_size], dtype=torch.int32),
        _seq_lens_cpu=None,
        seq_lens_cpu=None,
        positions=torch.tensor([logical_size - 1, logical_size, logical_size + pool_size - 1, 0]),
        slot_mapping=torch.tensor([8 * logical_size - 1, 2 * logical_size, 2 * logical_size + pool_size - 1, -1]),
        block_table_tensor=expanded,
    )
    first, draft = [builder.build(0, common) for builder in builders]
    # Metadata uses the selected kernel rows and preserves the mapped table.
    assert first.block_size == kernel_block_size // pool_size
    torch.testing.assert_close(first.block_table, expanded)
    assert first.slot_mapping.shape == (4,)
    assert first.seq_lens.shape == (1,)
    address = first.block_table.data_ptr()
    assert draft.block_table.data_ptr() == address
    common.block_table_tensor[:, :split] = 3 * split + torch.arange(split)
    refreshed = builders[0].build(0, common)
    assert refreshed.block_table.data_ptr() == address
    torch.testing.assert_close(refreshed.block_table, common.block_table_tensor[:1])
    torch.testing.assert_close(draft.block_table, common.block_table_tensor[:1])


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float8_e4m3fn])
@pytest.mark.parametrize("lookahead", [0, 5])
def test_model_cache_layers_publish_source_compatible_specs(dtype, lookahead):
    current_config = SimpleNamespace(
        parallel_config=ParallelConfig(
            pipeline_parallel_size=2, tensor_parallel_size=2, decode_context_parallel_size=2
        ),
        compilation_config=SimpleNamespace(static_forward_context={}),
    )
    cache_config = SimpleNamespace(block_size=256)
    with patch(
        "vllm_ascend.models.glm5next.kv_cache.get_current_vllm_config",
        return_value=current_config,
    ):
        indexer = Glm5NextIndexerCache(
            head_dim=128,
            dtype=dtype,
            cache_role="indexer",
            cache_config=cache_config,
            prefix="model.layers.0.indexer.k_cache",
            compress_ratio=16,
        )
        state = Glm5NextTailCache(
            head_dim=128,
            dtype=torch.float32,
            compress_ratio=16,
            prefix="model.layers.0.indexer.tail_cache",
            ring_capacity=16 + lookahead,
        )

    indexer_spec = indexer.get_kv_cache_spec(None)
    assert indexer_spec.dcp_sharded
    assert indexer.get_kv_cache_spec(current_config) == indexer_spec
    state_spec = state.get_kv_cache_spec(None)
    assert len(indexer.kv_cache) == len(state.kv_cache) == 2
    assert isinstance(indexer_spec, AscendIndexerKPoolSpec)
    assert indexer_spec.block_size == 256
    assert indexer_spec.num_states == 16
    assert get_kv_cache_compression_ratio(indexer_spec) == 16
    assert indexer_spec.model_version == "glm5_next"
    assert indexer_spec.indexes_kv_by_block_stride
    assert indexer_spec.dtype == dtype
    assert indexer_spec.scale_dim == (1 if dtype == torch.float8_e4m3fn else 0)
    if dtype == torch.float8_e4m3fn:
        assert indexer_spec.scale_dtype == torch.float32
        assert indexer_spec.real_page_size_bytes == 16 * (128 + 4)
    assert state_spec.block_size == state_spec.sliding_window == 16
    assert state_spec.ring_capacity == state_spec.num_states == 16 + lookahead
    assert state_spec.head_size == 128
    assert state_spec.dtype == torch.float32
    assert state_spec.model_version == "glm5_next"
    assert state_spec.indexes_kv_by_block_stride
    assert indexer.get_attn_backend() is AscendIndexerKPoolBackend
    assert state.get_attn_backend() is AscendIndexerKPoolTailBackend
    assert set(current_config.compilation_config.static_forward_context) == {
        indexer.prefix,
        state.prefix,
    }


def test_indexer_cache_rejects_unsupported_dtype():
    with pytest.raises(ValueError, match="BF16, FP8 or INT8"):
        Glm5NextIndexerCache(
            head_dim=128,
            dtype=torch.float16,
            cache_role="indexer",
            cache_config=SimpleNamespace(block_size=128),
            prefix="indexer.k_cache",
            compress_ratio=4,
        )


def test_indexer_metadata_preserves_raw_request_boundaries(keypool_kernels):
    config = SimpleNamespace(
        cache_config=SimpleNamespace(block_size=256),
        scheduler_config=SimpleNamespace(
            max_num_batched_tokens=16,
            max_num_seqs=2,
        ),
        model_config=SimpleNamespace(max_model_len=512),
        parallel_config=ParallelConfig(
            decode_context_parallel_size=1,
            prefill_context_parallel_size=1,
        ),
    )
    builder = AscendIndexerKPoolMetadataBuilder(
        AscendMLAAttentionSpec(
            block_size=256,
            num_kv_heads=1,
            head_size=128,
            dtype=torch.bfloat16,
            model_version="glm5_next",
            **_ratio_kwargs(16),
        ),
        ["model.layers.0.indexer.k_cache"],
        config,
        torch.device("cpu"),
    )
    common = AscendCommonAttentionMetadata(
        query_start_loc=torch.tensor([0, 2, 5], dtype=torch.int32),
        query_start_loc_cpu=torch.tensor([0, 2, 5], dtype=torch.int32),
        seq_lens=torch.tensor([18, 35], dtype=torch.int32),
        _seq_lens_cpu=torch.tensor([18, 35], dtype=torch.int32),
        num_reqs=2,
        num_actual_tokens=5,
        max_query_len=3,
        num_input_tokens=5,
        max_seq_len=35,
        block_table_tensor=torch.tensor([[0, -1], [1, 2]], dtype=torch.int32),
        slot_mapping=torch.tensor([16, 17, 32, 33, 34]),
        positions=torch.tensor([16, 17, 32, 33, 34]),
    )

    metadata = builder.build(0, common)

    source = keypool_kernels.build_keypool_metadata.call_args.args[0]
    assert source is common
    assert source.query_start_loc.tolist() == [0, 2, 5]
    assert source.seq_lens.tolist() == [18, 35]
    assert metadata.cum_query_lens.shape == metadata.raw_seq_lens.shape == metadata.seq_lens.shape == (2,)
    assert metadata.num_actual_tokens == 5


@pytest.mark.parametrize("capture", [False, True])
@pytest.mark.parametrize(
    ("dcp_size", "invalid"),
    [(1, None), (1, "group"), (1, "layout"), (1, "capacity"), (2, None), (2, "group"), (4, None)],
)
def test_pcp_kpool_metadata_writes_global_token_order(monkeypatch, keypool_kernels, capture, invalid, dcp_size):
    """Keep one global CANN write request for two PCP-local query chunks."""
    monkeypatch.setattr("vllm_ascend.attention.indexer_kpool.get_dcp_group", lambda: SimpleNamespace(rank_in_group=0))
    config = SimpleNamespace(
        cache_config=SimpleNamespace(block_size=128),
        scheduler_config=SimpleNamespace(max_num_batched_tokens=8, max_num_seqs=2),
        model_config=SimpleNamespace(max_model_len=512),
        parallel_config=ParallelConfig(
            decode_context_parallel_size=dcp_size,
            prefill_context_parallel_size=2,
            tensor_parallel_size=2 if dcp_size == 4 else 1,
            cp_kv_cache_interleave_size=128,
        ),
    )
    builder = AscendIndexerKPoolMetadataBuilder(
        AscendMLAAttentionSpec(
            block_size=128,
            num_kv_heads=1,
            head_size=128,
            dtype=torch.bfloat16,
            model_version="glm5_next",
            **_ratio_kwargs(4),
        ),
        ["model.layers.0.indexer.k_cache"],
        config,
        torch.device("cpu"),
    )
    common = AscendCommonAttentionMetadata(
        query_start_loc=torch.tensor([0, 2, 4], dtype=torch.int32),
        query_start_loc_cpu=torch.tensor([0, 2, 4], dtype=torch.int32),
        seq_lens=torch.tensor([2, 8], dtype=torch.int32),
        _seq_lens_cpu=torch.tensor([2, 8], dtype=torch.int32),
        num_reqs=2,
        num_actual_tokens=4,
        max_query_len=2,
        num_input_tokens=4,
        max_seq_len=8,
        block_table_tensor=torch.tensor([[5, 6], [5, 6]], dtype=torch.int32),
        slot_mapping=5 * 128 + torch.tensor([0, 1, 6, 7]),
        positions=torch.tensor([0, 1, 6, 7]),
    )
    global_positions = torch.arange(8)
    global_slots = 5 * 128 + global_positions
    restore = torch.tensor([0, 1, 4, 5, 6, 7, 2, 3])
    pcp_context = SimpleNamespace(
        global_batch=SimpleNamespace(
            num_reqs=1,
            num_tokens=8,
            query_start_loc=torch.tensor([0, 8], dtype=torch.int32),
            query_start_loc_np=np.array([0, 8], dtype=np.int32),
            seq_lens=torch.tensor([8], dtype=torch.int32),
            positions=global_positions,
            is_prefilling_np=np.array([True]),
            has_prefill=True,
        ),
        global_block_tables=(torch.tensor([[5, 6]], dtype=torch.int32),),
        global_block_table_num_blocks=(torch.tensor([1 if dcp_size == 4 else 2], dtype=torch.int32),),
        global_slot_mappings=global_slots.unsqueeze(0),
        hidden_restore_idx=restore,
        padded_gather_idx=torch.arange(8),
        local_num_tokens=4,
    )

    if invalid == "layout":
        pcp_context.local_num_tokens = None
    elif invalid == "capacity":
        builder._max_num_write_tokens = 4

    common.pcp_context = pcp_context
    common.pcp_cache_group_idx = None if invalid == "group" else 0

    def build(local_common=common):
        if capture:
            return builder.build_for_cudagraph_capture(local_common)
        return builder.build(0, local_common)

    if invalid is not None:
        group_error = "global cache-group block counts" if dcp_size > 1 and not capture else "cache-group index"
        match = {"group": group_error, "layout": "padded local token count", "capacity": "buffer capacity"}
        with pytest.raises(RuntimeError, match=match[invalid]):
            build()
        return

    metadata = build()

    assert (metadata.dcp_selection is not None) == (dcp_size > 1 and capture)
    write_table = [5] if dcp_size == 4 else [5, 6]
    expected_table = write_table
    if dcp_size > 1 and not capture:
        expected_table = [0, 2, 1, 3] if dcp_size == 2 else [0, 1, 2, 3]
    assert metadata.block_table.tolist() == [expected_table, expected_table]
    write = metadata.write_metadata
    assert write.dcp_selection is None
    assert write.block_table.tolist() == [write_table]
    assert write.keypool_state_table.shape == (1, 3)
    assert metadata.keypool_state_table.shape == (2, 2)
    assert write.positions.data_ptr() != metadata.positions.data_ptr()
    local_call, global_call = keypool_kernels.build_keypool_metadata.call_args_list
    assert local_call.args[0] is common
    global_common = global_call.args[0]
    torch.testing.assert_close(global_common.positions, global_positions)
    torch.testing.assert_close(global_common.slot_mapping, global_slots)
    assert global_common.query_start_loc.tolist() == [0, 8]
    assert global_common.seq_lens.tolist() == [8]
    assert global_common.max_query_len == 8
    torch.testing.assert_close(metadata.pcp_hidden_restore_indices, restore)
    assert metadata.pcp_local_token_count == 4
    refreshed = build()
    assert refreshed.write_metadata.positions.data_ptr() == write.positions.data_ptr()
    assert refreshed.write_metadata.keypool_state_table.data_ptr() == write.keypool_state_table.data_ptr()
    other_step = build(common.replace(slot_mapping=common.slot_mapping.clone()))
    assert other_step.write_metadata.positions.data_ptr() != write.positions.data_ptr()
    assert other_step.write_metadata.keypool_state_table.data_ptr() != write.keypool_state_table.data_ptr()

    tail_builder = AscendIndexerKPoolTailMetadataBuilder(
        AscendIndexerKPoolTailSpec(
            block_size=4,
            ring_capacity=4,
            sliding_window=4,
            compress_ratio=4,
            num_kv_heads=1,
            head_size=128,
            dtype=torch.float32,
        ),
        ["model.layers.0.indexer.tail_cache"],
        config,
        torch.device("cpu"),
    )
    tail_metadata = tail_builder.build_for_cudagraph_capture(common) if capture else tail_builder.build(0, common)
    torch.testing.assert_close(tail_metadata.write_block_table, pcp_context.global_block_tables[0][:, :1])
    torch.testing.assert_close(tail_metadata.write_slot_mapping, global_slots)
    tail_common = keypool_kernels.build_tail_inputs.call_args.args[0]
    assert tail_common.num_reqs == 1
    assert tail_common.query_start_loc.tolist() == [0, 8]
    torch.testing.assert_close(tail_common.slot_mapping, global_slots)


@pytest.mark.parametrize(
    "rank,query_len,num_requests,graph_padding,short_seq_lens,short_prefill",
    [
        pytest.param(0, 1, 3, False, False, False, id="single-token-decode"),
        pytest.param(1, 1, 1, True, False, False, id="padded-empty-rank"),
        pytest.param(1, 6, 3, True, True, False, id="verification-short-seq-lens"),
        pytest.param(1, 1, 1, True, True, True, id="cached-one-token-prefill"),
    ],
)
def test_pcp_decode_kpool_and_tail_route_global_write_metadata(
    keypool_kernels, rank, query_len, num_requests, graph_padding, short_seq_lens, short_prefill
):
    """Route global write metadata and local queries; cache kernels are mocked."""
    global_reqs = 4 if graph_padding else num_requests
    local_capacity = (global_reqs + 1) // 2
    global_tokens = global_reqs * query_len
    local_tokens = local_capacity * query_len
    global_query = torch.arange(global_reqs + 1, dtype=torch.int32) * query_len
    global_seq_lens = torch.zeros(global_reqs, dtype=torch.int32)
    global_seq_lens[:num_requests] = torch.arange(1, num_requests + 1) * 16 + query_len
    global_positions = torch.zeros(global_tokens, dtype=torch.int64)
    global_slots = torch.full((global_tokens,), -1, dtype=torch.int64)
    restore = torch.zeros(global_tokens, dtype=torch.int64)
    mapping = torch.zeros(2 * local_tokens, dtype=torch.int64)
    for req in range(num_requests):
        rows = slice(req * query_len, (req + 1) * query_len)
        positions = (req + 1) * 16 + torch.arange(query_len)
        global_positions[rows] = positions
        global_slots[rows] = (req + 5) * 128 + positions
        start = (req % 2) * local_tokens + (req // 2) * query_len
        restore[rows] = torch.arange(start, start + query_len)
        mapping[start : start + query_len] = torch.arange(req * query_len, (req + 1) * query_len)
    global_tables = torch.arange(5, 5 + global_reqs, dtype=torch.int32)[:, None]
    global_tables[num_requests:] = 0
    local_reqs = list(range(rank, num_requests, 2))
    local_indices = mapping[rank * local_tokens : (rank + 1) * local_tokens]
    local_actual_tokens = len(local_reqs) * query_len
    local_slots = global_slots[local_indices].clone()
    local_slots[local_actual_tokens:] = -1
    common = AscendCommonAttentionMetadata(
        query_start_loc=torch.arange(local_capacity + 1, dtype=torch.int32) * query_len,
        query_start_loc_cpu=torch.arange(local_capacity + 1, dtype=torch.int32) * query_len,
        seq_lens=torch.zeros(local_capacity, dtype=torch.int32),
        num_reqs=local_capacity,
        num_actual_tokens=local_actual_tokens,
        max_query_len=query_len,
        num_input_tokens=local_tokens,
        max_seq_len=128,
        block_table_tensor=torch.zeros(local_capacity, 1, dtype=torch.int32),
        slot_mapping=local_slots,
        positions=global_positions[local_indices],
    )
    common.pcp_cache_group_idx = 0
    common.pcp_context = SimpleNamespace(
        global_batch=SimpleNamespace(
            num_reqs=num_requests,
            num_reqs_after_padding=global_reqs,
            num_tokens=num_requests * query_len,
            num_tokens_after_padding=global_tokens,
            query_start_loc=global_query,
            query_start_loc_np=global_query.numpy(),
            seq_lens=global_seq_lens[:num_requests] if short_seq_lens else global_seq_lens,
            positions=global_positions,
            is_prefilling_np=np.full(num_requests, short_prefill, dtype=np.bool_),
            prefill_runs_as_decode_np=np.ones(num_requests, dtype=np.bool_) if short_prefill else None,
            has_prefill=short_prefill,
        ),
        global_block_tables=(global_tables,),
        global_slot_mappings=global_slots[None],
        hidden_restore_idx=restore,
        padded_gather_idx=mapping,
        local_num_tokens=local_tokens,
    )
    builder = AscendIndexerKPoolMetadataBuilder.__new__(AscendIndexerKPoolMetadataBuilder)
    builder.pcp_size = 2
    builder.dcp_size = 1
    builder.is_pcp_decode_sharded = True
    builder._prepare_score_hint = False
    local_metadata, write_metadata = SimpleNamespace(), SimpleNamespace()
    builder._build_metadata = MagicMock(side_effect=[local_metadata, write_metadata])
    builder._build_indexer_row_shard = MagicMock(return_value=None)
    metadata = builder.build(0, common, _graph_capture=graph_padding)
    assert metadata is local_metadata
    assert metadata.write_metadata is write_metadata
    global_common = builder._build_metadata.call_args_list[1].args[0]
    assert global_common.num_reqs == global_reqs
    assert global_common.num_input_tokens == global_tokens
    assert global_common.num_actual_tokens == num_requests * query_len
    assert global_common.max_query_len == query_len
    torch.testing.assert_close(global_common.slot_mapping, global_slots)
    torch.testing.assert_close(global_common.seq_lens, global_seq_lens)
    torch.testing.assert_close(metadata.pcp_hidden_restore_indices, restore)
    assert metadata.pcp_local_token_count == local_tokens

    tail = AscendIndexerKPoolTailMetadataBuilder.__new__(AscendIndexerKPoolTailMetadataBuilder)
    tail.vllm_config = _config()
    tail.device = torch.device("cpu")
    tail.is_pcp_decode_sharded = True
    tail.block_size = tail._pool_size = tail._page_rows = 4
    tail._max_num_metadata_reqs = global_reqs
    tail._lookahead = False
    tail._tail_inputs = {}
    tail_metadata = tail.build(0, common)
    tail_common = keypool_kernels.build_tail_inputs.call_args.args[0]
    assert tail_common.num_reqs == global_reqs
    assert tail_common.num_input_tokens == global_tokens
    torch.testing.assert_close(tail_metadata.write_block_table, global_tables)
    torch.testing.assert_close(tail_metadata.write_slot_mapping, global_slots)
    # Query addressing stays local even when this rank only updates caches.
    torch.testing.assert_close(tail_metadata.slot_mapping, local_slots)


def test_indexer_metadata_request_buffers_cover_graph_token_padding():
    config = SimpleNamespace(
        cache_config=SimpleNamespace(block_size=256),
        scheduler_config=SimpleNamespace(
            max_num_batched_tokens=8,
            max_num_seqs=2,
        ),
        model_config=SimpleNamespace(max_model_len=512),
        parallel_config=ParallelConfig(
            decode_context_parallel_size=1,
            prefill_context_parallel_size=1,
        ),
    )
    builder = AscendIndexerKPoolMetadataBuilder(
        AscendMLAAttentionSpec(
            block_size=256,
            num_kv_heads=1,
            head_size=128,
            dtype=torch.bfloat16,
            model_version="glm5_next",
            **_ratio_kwargs(16),
        ),
        ["model.layers.0.indexer.k_cache"],
        config,
        torch.device("cpu"),
    )
    common = SimpleNamespace(
        pcp_context=None,
        pcp_cache_group_idx=None,
        num_reqs=4,
        num_input_tokens=4,
        num_actual_tokens=2,
        query_start_loc=torch.arange(5, dtype=torch.int32),
        seq_lens=torch.tensor([17, 33, 0, 0], dtype=torch.int32),
        _seq_lens_cpu=None,
        seq_lens_cpu=None,
        positions=torch.tensor([16, 32, 0, 0], dtype=torch.int32),
        slot_mapping=torch.tensor([16, 32, -1, -1], dtype=torch.int64),
        block_table_tensor=torch.zeros((4, 2), dtype=torch.int32),
    )

    metadata = builder.build_for_drafting(common, draft_index=1)

    assert metadata.seq_lens.shape == (4,)
    assert metadata.cum_query_lens.shape == (4,)
    assert metadata.raw_seq_lens.shape == (4,)


def test_indexer_metadata_buffers_are_stable_per_draft_step():
    config = SimpleNamespace(
        cache_config=SimpleNamespace(block_size=256),
        scheduler_config=SimpleNamespace(
            max_num_batched_tokens=8,
            max_num_seqs=2,
        ),
        model_config=SimpleNamespace(max_model_len=512),
        parallel_config=ParallelConfig(
            decode_context_parallel_size=1,
            prefill_context_parallel_size=1,
        ),
    )
    builder = AscendIndexerKPoolMetadataBuilder(
        AscendMLAAttentionSpec(
            block_size=256,
            num_kv_heads=1,
            head_size=128,
            dtype=torch.bfloat16,
            model_version="glm5_next",
            **_ratio_kwargs(16),
        ),
        ["model.layers.0.indexer.k_cache"],
        config,
        torch.device("cpu"),
    )
    common = SimpleNamespace(
        pcp_context=None,
        pcp_cache_group_idx=None,
        num_reqs=1,
        num_input_tokens=2,
        num_actual_tokens=2,
        query_start_loc=torch.tensor([0, 2], dtype=torch.int32),
        seq_lens=torch.tensor([18], dtype=torch.int32),
        _seq_lens_cpu=None,
        seq_lens_cpu=None,
        positions=torch.tensor([16, 17], dtype=torch.int32),
        slot_mapping=torch.tensor([16, 17], dtype=torch.int32),
        block_table_tensor=torch.tensor([[0, 1]], dtype=torch.int32),
    )

    first = builder.build(0, common)
    first_ptrs = (
        first.slot_mapping.data_ptr(),
        first.seq_lens.data_ptr(),
        first.cum_query_lens.data_ptr(),
        first.raw_seq_lens.data_ptr(),
        first.positions.data_ptr(),
    )
    captured = builder.build_for_graph_capture(common, attn_state=object())
    drafted = builder.build_for_drafting(
        common,
        draft_index=1,
        common_ratio_to_sas_metadata={},
    )
    assert captured.slot_mapping.data_ptr() == first.slot_mapping.data_ptr()
    assert drafted.slot_mapping.data_ptr() == first.slot_mapping.data_ptr()
    common.positions.copy_(torch.tensor([32, 33], dtype=torch.int32))
    common.slot_mapping.copy_(torch.tensor([32, 33], dtype=torch.int32))
    common.seq_lens.fill_(34)
    refreshed = builder.build(0, common)
    refreshed_ptrs = (
        refreshed.slot_mapping.data_ptr(),
        refreshed.seq_lens.data_ptr(),
        refreshed.cum_query_lens.data_ptr(),
        refreshed.raw_seq_lens.data_ptr(),
        refreshed.positions.data_ptr(),
    )
    assert refreshed_ptrs == first_ptrs

    other_step = SimpleNamespace(**vars(common))
    other_step.slot_mapping = common.slot_mapping.clone()
    second = builder.build(0, other_step)
    second_ptrs = (
        second.slot_mapping.data_ptr(),
        second.seq_lens.data_ptr(),
        second.cum_query_lens.data_ptr(),
        second.raw_seq_lens.data_ptr(),
        second.positions.data_ptr(),
    )
    assert all(left != right for left, right in zip(first_ptrs, second_ptrs))
    for field in ("query_start_loc", "start_pos", "pool_tail", "pooled_slot_mapping"):
        pointer = getattr(first, field).data_ptr()
        assert all(getattr(meta, field).data_ptr() == pointer for meta in (captured, drafted, refreshed))
        assert getattr(second, field).data_ptr() != pointer


def _config():
    return SimpleNamespace(
        parallel_config=ParallelConfig(prefill_context_parallel_size=1),
        cache_config=SimpleNamespace(block_size=128),
        scheduler_config=SimpleNamespace(max_num_batched_tokens=16, max_num_seqs=2),
        model_config=SimpleNamespace(max_model_len=8192),
    )


def _builder(config, dtype=torch.bfloat16):
    spec = AscendMLAAttentionSpec(
        block_size=config.cache_config.block_size,
        num_kv_heads=1,
        head_size=128,
        dtype=dtype,
        model_version="glm5_next",
        **_ratio_kwargs(4),
    )
    return AscendIndexerKPoolMetadataBuilder(spec, ["layer.indexer.k_cache"], config, torch.device("cpu"))


class _Common(SimpleNamespace):
    @property
    def _seq_lens_cpu(self):
        raise AssertionError("CANN metadata must not read host lengths")


def _common():
    return _Common(
        pcp_context=None,
        pcp_cache_group_idx=None,
        num_reqs=2,
        num_input_tokens=10,
        num_actual_tokens=8,
        query_start_loc=torch.tensor([0, 6, 8], dtype=torch.int32),
        seq_lens=torch.tensor([8, 9], dtype=torch.int32),
        block_table_tensor=torch.tensor([[0, -1], [1, -1]], dtype=torch.int32),
        slot_mapping=torch.tensor([2, -1, 4, 5, 6, 7, 135, 136, -1, -1]),
        positions=torch.tensor([2, 3, 4, 5, 6, 7, 7, 8, 3, 7]),
    )


def test_pool_score_hints_follow_local_queries_across_capture(monkeypatch, keypool_kernels):
    module = "vllm_ascend.attention.indexer_kpool"
    monkeypatch.setattr(f"{module}.vllm_envs.VLLM_BATCH_INVARIANT", False)
    monkeypatch.setattr(f"{module}.is_ascend_tilelang_available", lambda: True)
    config, common = _config(), _common()
    config.kernel_config = SimpleNamespace(enable_jit_warmup=True)
    config.model_config.enforce_eager = False
    native = _builder(config).build(0, common)
    assert native.uniform_score_tiles is None and native.max_visible_pools is None

    common.seq_lens_cpu_upper_bound = common.seq_lens
    common.query_start_loc_cpu = common.query_start_loc
    builder = _builder(config, torch.float8_e4m3fn)
    captured = builder.build_for_graph_capture(common)
    assert captured.max_visible_pools is None
    assert captured.uniform_score_tiles.numel() == common.num_reqs + 2
    hint, prefix, _, _ = keypool_kernels.build_keypool_metadata.call_args.args[6:]
    assert hint is captured.uniform_score_tiles and prefix is None
    config.model_config.enforce_eager = True
    config.kernel_config.enable_jit_warmup = False
    assert _builder(config, torch.float8_e4m3fn).build(0, common).uniform_score_tiles is None
    config.kernel_config.enable_jit_warmup = True
    config.model_config.enforce_eager = False

    common.pcp_context = SimpleNamespace(
        global_batch=SimpleNamespace(is_prefilling_np=np.array([True])),
        hidden_restore_idx=torch.arange(common.num_input_tokens),
        local_num_tokens=common.num_input_tokens,
    )
    common.pcp_cache_group_idx = 0
    with patch(f"{module}._get_kpool_pcp_global_metadata", return_value=common):
        builder.build_for_graph_capture(common)
        assert not builder.build(0, common).pcp_queries_cover_pool
        common.query_start_loc[1] = 4
        local = builder.build(0, common)
    assert local.pcp_queries_cover_pool and local.max_visible_pools == 2
    assert local.uniform_score_tiles.data_ptr() == captured.uniform_score_tiles.data_ptr()
    assert local.write_metadata.uniform_score_tiles is None


@pytest.mark.parametrize("input_tokens", [9, 10])
@pytest.mark.parametrize("unpadded", [None, "positions", "slot_mapping"])
def test_metadata_delegates_to_kernel_and_keeps_capture_storage(input_tokens, unpadded, keypool_kernels, monkeypatch):
    builder, common = _builder(_config()), _common()
    common.num_input_tokens = input_tokens
    if unpadded:
        setattr(common, unpadded, getattr(common, unpadded)[: common.num_actual_tokens])
    first = builder.build(0, common)
    args = keypool_kernels.build_keypool_metadata.call_args.args
    assert args[0] is common
    cache_tokens = input_tokens
    assert args[2:] == (cache_tokens, 8 if unpadded else input_tokens, 128, 4)
    assert first.num_actual_tokens == common.num_actual_tokens
    kwargs = keypool_kernels.build_keypool_metadata.call_args.kwargs
    assert not kwargs
    assert first.keypool_state_table.tolist() == [[1, 3, 3, 3], [2, 4, 4, 4]]
    fields = ("start_pos", "query_start_loc", "pool_tail", "pooled_slot_mapping", "keypool_state_table")
    pointers = [getattr(first, f).data_ptr() for f in fields]
    common.seq_lens.add_(1)
    common.positions.add_(1)
    second = builder.build(0, common)
    assert pointers == [getattr(second, f).data_ptr() for f in fields]


@pytest.mark.parametrize(
    "width,ring_capacity,adaptive,expected_width",
    [
        (1, 7, False, 1),
        (4, 7, False, 4),
        (1, 9, False, 1),
        (4, 9, False, 4),
        (1, 9, True, 6),  # A one-token capture can replay five drafts and the anchor.
        (2, 11, True, 8),
        (8, 7, True, 7),  # Never exceed the physical ring.
        (8, 9, True, 8),  # A longer prefill still needs its full window.
    ],
)
@pytest.mark.parametrize("hisparse", [False, True])
def test_tail_inputs_pass_page_stride_and_isolate_step_buffers(
    hisparse, width, ring_capacity, adaptive, expected_width, keypool_kernels
):
    config, common = _config(), _common()
    config.speculative_config = SimpleNamespace(
        num_speculative_tokens=ring_capacity - 4,
        max_num_new_slots_for_drafting=0,
        enable_adaptive_verification=adaptive,
    )
    spec = AscendIndexerKPoolTailSpec(
        block_size=4,
        ring_capacity=ring_capacity,
        num_kv_heads=1,
        head_size=128,
        dtype=torch.float32,
        sliding_window=4,
        compress_ratio=4,
        page_size_padded=81920,
    )
    layer_name = "layer.indexer.tail_cache"
    expected_page_rows = 80
    if hisparse:
        from vllm_ascend.hisparse.binding import align_hisparse_indexer_specs

        specs = align_hisparse_indexer_specs({layer_name: spec})
        assert specs[layer_name].get_block_stride_alignment() == 1024
        assert specs[layer_name].page_size_bytes == spec.page_size_bytes
        expected_page_rows = 561
        tail = torch.empty_strided((2, ring_capacity, 256), (expected_page_rows * 256, 256, 1), dtype=torch.float32)
        config.attention_config = SimpleNamespace(hisparse_config=object())
        config.compilation_config = SimpleNamespace(
            static_forward_context={layer_name: SimpleNamespace(kv_cache=(tail,))}
        )
    builder = AscendIndexerKPoolTailMetadataBuilder(spec, [layer_name], config, torch.device("cpu"))
    if adaptive:
        for backend in (_builder(config), builder):
            assert backend.get_varlen_cudagraph_max_query_len(config, backend.kv_cache_spec) == (
                config.speculative_config.num_speculative_tokens + 1
            )
    common.max_query_len = width
    common.num_actual_tokens = common.num_input_tokens = 2 * width
    common.query_start_loc = torch.tensor([0, width, 2 * width], dtype=torch.int32)
    common.seq_lens = torch.tensor([16 + width, 27 + width], dtype=torch.int32)
    common.slot_mapping = torch.arange(2 * width)
    first = builder.build(0, common)
    args = keypool_kernels.build_tail_inputs.call_args.args
    assert args[0] is common
    assert args[1:5] == (4, ring_capacity, expected_page_rows, expected_width)
    assert first.block_size == ring_capacity
    assert first.cann_inputs is keypool_kernels.build_tail_inputs.return_value
    assert first.slot_mapping.data_ptr() == common.slot_mapping.data_ptr()
    first_buffers = args[5]
    other = _Common(**vars(common))
    other.slot_mapping = common.slot_mapping.clone()
    builder.build_for_drafting(other, 0)
    assert keypool_kernels.build_tail_inputs.call_args.args[4] == expected_width
    isolated = builder.build_for_drafting(other, 1)
    draft_width = 1 if width == 1 else expected_width
    assert keypool_kernels.build_tail_inputs.call_args.args[4] == draft_width
    other_buffers = keypool_kernels.build_tail_inputs.call_args.args[5]
    assert other_buffers["writes"].data_ptr() != first_buffers["writes"].data_ptr()
    # V2 passes the step through common metadata, bypassing build_for_drafting.
    other.draft_index = 2
    builder.build_for_cudagraph_capture(other)
    assert keypool_kernels.build_tail_inputs.call_args.args[4] == draft_width
    common.query_start_loc[-1] = -1
    common.num_actual_tokens = width
    builder.build_for_graph_capture(common)
    assert keypool_kernels.build_tail_inputs.call_args.args[4] == expected_width
    assert keypool_kernels.build_tail_inputs.call_args.args[5] is first_buffers
    assert isolated.cann_inputs is keypool_kernels.build_tail_inputs.return_value


@pytest.mark.parametrize("field", ["positions", "slot_mapping"])
def test_incomplete_inputs_fail_before_kernel_launch(field, keypool_kernels):
    common = _common()
    setattr(common, field, getattr(common, field)[: common.num_actual_tokens - 1])
    with pytest.raises(ValueError, match="must cover every actual token"):
        _builder(_config()).build(0, common)
    keypool_kernels.build_keypool_metadata.assert_not_called()
