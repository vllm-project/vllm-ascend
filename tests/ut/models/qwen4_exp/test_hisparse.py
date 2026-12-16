# SPDX-License-Identifier: Apache-2.0

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from vllm_ascend.models.qwen4_exp import hisparse
from vllm_ascend.models.qwen4_exp.gbsa import GBSA_COMPRESS_RATIO, GBSA_RESIDUAL_TOKENS
from vllm_ascend.models.qwen4_exp.model_state import AscendMambaHybridModelState, AscendQwen4ExpModelState
from vllm_ascend.models.qwen4_exp.qsa import AscendQSAMetadataBuilder, AscendQwen4ExpQSAAttention
from vllm_ascend.utils import vllm_version_is


def test_model_state_binds_dense_draft_hisparse_cache_before_parent_init(monkeypatch):
    owner = AscendQwen4ExpQSAAttention.__new__(AscendQwen4ExpQSAAttention)
    torch.nn.Module.__init__(owner)
    owner.num_kv_heads = 2
    owner.head_dim = 4
    backing = torch.arange(3 * 2 * 5 * 8).reshape(3, 5, 2, 8)
    owner.kv_cache = backing[::2].transpose(1, 2)

    state = AscendQwen4ExpModelState.__new__(AscendQwen4ExpModelState)
    state.recoverssm = None
    state.vllm_config = SimpleNamespace(
        attention_config=SimpleNamespace(hisparse_config={}),
        model_config=SimpleNamespace(hf_config=SimpleNamespace(model_type="qwen4_exp")),
        compilation_config=SimpleNamespace(static_forward_context={"draft": owner}),
    )
    cache_config = SimpleNamespace(kv_cache_groups=[SimpleNamespace(layer_names=["draft"])])

    def initialize_parent(*_args):
        assert isinstance(owner.kv_cache, tuple)

    parent_init = Mock(side_effect=initialize_parent)
    monkeypatch.setattr(AscendMambaHybridModelState, "initialize_kv_cache", parent_init)
    state.initialize_kv_cache(cache_config, None)
    parent_init.assert_called_once_with(cache_config, None)

    key, value = owner.kv_cache
    expected = backing.view(3, 2, 5, 2, 4)[::2]
    torch.testing.assert_close(key, expected[:, 0])
    torch.testing.assert_close(value, expected[:, 1])
    backing_ptr = backing.untyped_storage().data_ptr()
    assert key.untyped_storage().data_ptr() == value.untyped_storage().data_ptr() == backing_ptr


def test_dense_draft_prefill_uses_standard_gbsa_with_hisparse():
    config = SimpleNamespace(
        attention_config=SimpleNamespace(hisparse_config={}),
        parallel_config=SimpleNamespace(decode_context_parallel_size=1),
    )
    builder = AscendQSAMetadataBuilder(SimpleNamespace(block_size=128), ["draft"], config, torch.device("cpu"))
    common = SimpleNamespace(
        num_actual_tokens=8,
        max_query_len=8,
        block_table_tensor=torch.zeros(1, 1, dtype=torch.int32),
        slot_mapping=torch.arange(8),
        query_start_loc_cpu=torch.tensor([0, 8], dtype=torch.int32),
        is_prefilling=torch.tensor([True]),
    )

    metadata = builder.build(0, common)

    assert metadata.qsa_request_plan is None


def _hisparse_builder(speculative_config=None):
    config = SimpleNamespace(
        speculative_config=speculative_config,
        parallel_config=SimpleNamespace(
            decode_context_parallel_size=1, prefill_context_parallel_size=1, pcp_shard_decode_requests=False
        ),
        scheduler_config=SimpleNamespace(max_num_batched_tokens=8),
        compilation_config=SimpleNamespace(max_cudagraph_capture_size=4),
    )
    return hisparse.AscendQSAHiSparseMetadataBuilder(
        SimpleNamespace(block_size=128), ["attention"], config, torch.device("cpu")
    )


def test_mtp3_graph_capture_keeps_verification_tokens_in_decode():
    query_len = 4
    builder = _hisparse_builder(SimpleNamespace(num_speculative_tokens=3, max_num_new_slots_for_drafting=0))
    query_starts = torch.tensor([0, query_len], dtype=torch.int32)
    common = SimpleNamespace(
        num_reqs=1,
        num_actual_tokens=query_len,
        max_query_len=query_len,
        block_table_tensor=torch.zeros(1, 1, dtype=torch.int32),
        slot_mapping=torch.arange(query_len),
        query_start_loc=query_starts,
        query_start_loc_cpu=query_starts,
        num_input_tokens=query_len,
        pcp_context=None,
        token_to_req_indices=lambda buffer: buffer[:query_len].zero_(),
    )

    metadata = builder.build_for_cudagraph_capture(common)
    assert metadata.num_decode_tokens == query_len
    assert metadata.hisparse_for_capture


def test_pcp_decode_graph_pads_queries_and_gathers_remote_rows(monkeypatch):
    from vllm_ascend.models.qwen4_exp.qsa import qsa_metadata_build_scope

    config = SimpleNamespace(
        speculative_config=None,
        parallel_config=SimpleNamespace(
            decode_context_parallel_size=1, prefill_context_parallel_size=2, pcp_shard_decode_requests=True
        ),
        scheduler_config=SimpleNamespace(max_num_seqs=4, max_num_batched_tokens=8),
        compilation_config=SimpleNamespace(max_cudagraph_capture_size=4),
    )
    builder = hisparse.AscendQSAHiSparseMetadataBuilder(
        SimpleNamespace(block_size=128), ["attention"], config, torch.device("cpu")
    )
    starts = torch.zeros(2, dtype=torch.int32)
    common = hisparse.AscendCommonAttentionMetadata(
        query_start_loc=starts,
        query_start_loc_cpu=starts,
        seq_lens=starts[:1],
        num_reqs=1,
        num_actual_tokens=0,
        num_input_tokens=4,
        max_query_len=1,
        max_seq_len=1,
        block_table_tensor=starts[:1, None],
        slot_mapping=torch.full((4,), -1),
        pcp_context=SimpleNamespace(
            global_batch=SimpleNamespace(is_prefilling_np=[False]),
            local_request_state_indices=torch.tensor([-1]),
        ),
    )
    # Reusing the empty eager mapping would truncate this rank's graph input.
    common._token_to_req_indices_cache = starts[:0]
    monkeypatch.setattr(
        "vllm.v1.attention.ops.metadata.compute_token_to_req_indices",
        lambda starts, buffer, mapped, total: buffer[:total].zero_(),
    )
    with qsa_metadata_build_scope(full_graph=True):
        metadata = builder.build(0, common)
    assert metadata.num_decode_tokens == metadata.req_id_per_token.numel() == 4
    assert metadata.pcp_gather_kv and metadata.hisparse_num_write_tokens == 8
    assert common.num_actual_tokens == 0

    # No local prefill, but this rank must join a remote prefill even for replicated decode.
    builder.is_pcp_decode_sharded = False
    common.pcp_context.global_batch.is_prefilling_np = [True]
    common.pcp_context.local_request_state_indices = torch.tensor([7])
    with qsa_metadata_build_scope(full_graph=True):
        remote = builder.build(0, common)
    assert remote.num_prefills == 0 and remote.pcp_has_global_prefill and remote.pcp_gather_kv
    assert remote.hisparse_request_state_indices.tolist() == [7]
    assert remote.hisparse_request_state_indices.data_ptr() == metadata.hisparse_request_state_indices.data_ptr()


@pytest.mark.parametrize("short", [None, "slots", "gather"])
def test_pcp_writes_gathered_rows_in_resident_slot_order(monkeypatch, short):
    key = torch.arange(4).reshape(2, 1, 2)
    value = key + 4
    local_rows = torch.cat((key, value), dim=-1).flatten(1)
    gathered = torch.cat((local_rows, local_rows + 8))
    states = torch.tensor([9], dtype=torch.int32)
    slots = torch.tensor([6, -1, 2, 3], dtype=torch.int32)
    resident = torch.empty(1, 8, 4)
    cache = Mock(
        view=SimpleNamespace(cache=resident),
        slot_mapping=slots[:-1] if short == "slots" else slots,
        runtime=SimpleNamespace(eager_host_mirror=True),
    )
    cache.index_group_caches = [cache]
    group = Mock(logical_topk_indices=torch.empty(2, 7, dtype=torch.int32))
    layer = SimpleNamespace(
        index_group=group, hisparse_cache=cache, num_kv_heads=1, indexer=SimpleNamespace(token_topk=4)
    )
    metadata = SimpleNamespace(
        num_actual_tokens=2,
        num_decode_tokens=2,
        pcp_gather_kv=True,
        pcp_has_global_prefill=False,
        hisparse_num_write_tokens=4,
        hisparse_request_state_indices=states,
        block_size=128,
        req_id_per_token=torch.zeros(2, dtype=torch.int32),
        query_start_loc=torch.tensor([0, 2], dtype=torch.int32),
    )
    pcp = Mock()
    pcp.all_gather.return_value = gathered[:-1] if short == "gather" else gathered
    store = Mock()
    monkeypatch.setattr(hisparse, "get_pcp_group", lambda: pcp)
    monkeypatch.setattr(hisparse, "_store_qsa_cache_rows", store)
    monkeypatch.setattr(hisparse, "_attend_resolved_rows", Mock())
    selected = torch.zeros(2, 4, dtype=torch.int32)

    args = layer, metadata, None, selected, key, key, value, torch.empty_like(key)
    if short:
        with pytest.raises(ValueError, match="expected 4 KV rows"):
            hisparse.run_qsa_hisparse(*args)
        store.assert_not_called()
        cache.swap_in.assert_not_called()
        return

    hisparse.run_qsa_hisparse(*args)
    assert cache.host_mirror_required
    torch.testing.assert_close(pcp.all_gather.call_args.args[0], local_rows)
    _, written_slots, rows = store.call_args.args
    torch.testing.assert_close(written_slots, slots)
    torch.testing.assert_close(rows, gathered)
    assert cache.runtime.request_state_indices is states


def test_expand_indices_keeps_full_topk_and_residual_tokens():
    token_topk = 2048  # Qwen3.8-Flash-Next indexer budget in tokens.
    group_ids = torch.arange(token_topk // GBSA_COMPRESS_RATIO, dtype=torch.int32)
    tail = torch.arange(token_topk, token_topk + GBSA_RESIDUAL_TOKENS, dtype=torch.int32)
    compact = torch.cat((group_ids, tail))[None, :]

    expanded = hisparse._expand_decode_indices(compact)

    torch.testing.assert_close(expanded, torch.arange(token_topk + tail.numel(), dtype=torch.int32)[None, :])


def test_bind_uses_layer_views_and_skips_connector_only_allocations(monkeypatch):
    class Layer:
        def __init__(self, shape):
            self.kv_cache = torch.empty(shape)
            self.bind_kv_cache = Mock()

    class IndexerCache(Layer):
        pass

    class RecurrentCache(Layer):
        pass

    monkeypatch.setattr(hisparse, "MambaBase", RecurrentCache)
    monkeypatch.setattr(
        hisparse, "qsa_indexer", SimpleNamespace(QSARawKeyCache=IndexerCache, QSACompressedKeyCache=IndexerCache)
    )
    indexer, recurrent = IndexerCache((2, 1, 32, 8)), RecurrentCache((2, 1, 1, 16))
    unbound = IndexerCache((2, 1, 32, 8))
    unbound.kv_cache = None
    context = {"indexer": indexer, "recurrent": recurrent, "unbound": unbound}
    device_layer = "attention.hisparse_resident" if vllm_version_is("0.35.0") else "attention.hisparse_device"
    hisparse.bind_qsa_hisparse_kv_caches(context, [*context, device_layer])

    indexer.bind_kv_cache.assert_called_once_with(indexer.kv_cache)
    recurrent.bind_kv_cache.assert_called_once_with(recurrent.kv_cache)
    unbound.bind_kv_cache.assert_not_called()


def test_decode_packs_rows_across_cache_gaps_and_preserves_tail(monkeypatch):
    storage = torch.arange(2 * 5 * 16, dtype=torch.bfloat16).view(2, 5, 16)
    packed = storage[:, :4]
    physical = torch.tensor([[5, 7, 6, 3, 9, -1, -1, -1, 8, -1, -1]], dtype=torch.int32)
    query = torch.empty(1, 2, 8, dtype=packed.dtype)

    attend = Mock()
    monkeypatch.setattr(hisparse, "qsa_gbsa_attention", attend)
    hisparse._attend_resolved_rows(query, packed, physical, 1, torch.empty_like(query))

    attend.assert_called_once()
    _, key, value, compact, _, _, positions, lengths, _ = attend.call_args.args
    assert lengths.tolist() == [5]
    assert positions.tolist() == [4]
    assert compact.tolist() == [[0, 1, 4, -1, -1]]
    actual = torch.cat((key, value), dim=-1)[0, :5, 0]
    torch.testing.assert_close(actual, packed[[1, 1, 1, 0, 1], [0, 2, 1, 3, 3]])


def test_mixed_batch_swaps_decode_and_stages_long_prefill(monkeypatch):
    from vllm.v1.attention.backends.mla.index_group import HiSparseMLAIndexGroup

    start = 24 * 1024
    query = torch.zeros(3, 1, 8)
    resident = torch.zeros(1, 128, 16)
    table = torch.arange(start // 128 + 1, dtype=torch.int32)[None, :]
    host = torch.empty(128, 32)[:, ::2]
    cache = Mock(runtime=SimpleNamespace(host_cache=host, row_width=16))
    slots = torch.arange(3)
    cache.write_target.return_value = resident, slots, slots.numel()
    physical = torch.tensor([[8, 9, 10, 11, 16, 17, 18]], dtype=torch.int32)
    resolve = cache.swap_in if vllm_version_is("0.35.0") else cache.resolve_residency
    resolve.return_value = physical
    group = Mock(logical_topk_indices=torch.empty(1, 7, dtype=torch.int32))
    group.cache.return_value = cache
    cache.stage_prefill_rows.return_value = resident.expand(table.numel(), -1, -1)
    group.stage_prefill_rows.side_effect = lambda *args: HiSparseMLAIndexGroup.stage_prefill_rows(group, *args)
    layer = SimpleNamespace(
        index_group=group, hisparse_cache=cache, num_kv_heads=1, head_dim=8, indexer=SimpleNamespace(token_topk=4)
    )
    side = SimpleNamespace(
        logical_positions=torch.tensor([6, start, start + 1]),
        seq_lens=torch.tensor([7, start + 2]),
    )
    starts = torch.tensor([0, 1, 3], dtype=torch.int32)
    common = SimpleNamespace(
        num_actual_tokens=3,
        num_input_tokens=3,
        num_reqs=2,
        max_query_len=2,
        pcp_context=None,
        block_table_tensor=table.expand(2, -1),
        slot_mapping=slots,
        query_start_loc=starts,
        query_start_loc_cpu=starts,
        seq_lens=side.seq_lens,
        seq_lens_cpu_upper_bound=side.seq_lens,
        token_to_req_indices=lambda _: torch.tensor([0, 1, 1], dtype=torch.int32),
    )
    metadata = _hisparse_builder().build(0, common)
    selection = torch.tensor([[0, 4, 5, 6], [3, start, -1, -1], [5, start, start + 1, -1]], dtype=torch.int32)
    store, attend_decode, attend = Mock(), Mock(), Mock()
    monkeypatch.setattr(hisparse, "_store_qsa_cache_rows", store)
    monkeypatch.setattr(hisparse, "_attend_resolved_rows", attend_decode)
    monkeypatch.setattr(hisparse, "qsa_gbsa_attention", attend)
    hisparse.run_qsa_hisparse(layer, metadata, side, selection, query, query, query, torch.empty_like(query))

    store.assert_called_once()
    cache.finish_kv_update.assert_called_once_with()
    resolve = cache.swap_in if vllm_version_is("0.35.0") else cache.resolve_residency
    resolve.assert_called_once()
    torch.testing.assert_close(
        resolve.call_args.kwargs["logical_topk_indices"], torch.arange(7, dtype=torch.int32)[None, :]
    )
    attend_decode.assert_called_once()
    torch.testing.assert_close(attend_decode.call_args.args[2], physical)
    group.stage_prefill_rows.assert_called_once()
    source = group.stage_prefill_rows.call_args.args[1]
    assert source.data_ptr() == host.data_ptr()
    assert source.shape == (1, 128, 16)
    _, _, _, compact, staged_table, requests, positions, lengths, _ = attend.call_args.args
    assert staged_table is metadata.prefill.host_staging_plan.block_table
    torch.testing.assert_close(requests, torch.zeros(2, dtype=torch.int32))
    torch.testing.assert_close(compact, selection[1:])
    torch.testing.assert_close(positions, side.logical_positions[1:])
    torch.testing.assert_close(lengths, side.seq_lens[1:])


def test_decode_skips_kv_store_when_no_rows_are_written(monkeypatch):
    query = torch.zeros(1, 1, 8)
    slots = torch.arange(1)
    cache = Mock()
    cache.write_target.return_value = torch.empty(1, 128, 16), slots[:0], 0
    group = Mock(logical_topk_indices=torch.empty(1, 7, dtype=torch.int32))
    layer = SimpleNamespace(
        index_group=group, hisparse_cache=cache, num_kv_heads=1, head_dim=8, indexer=SimpleNamespace(token_topk=4)
    )
    metadata = SimpleNamespace(
        num_actual_tokens=1,
        num_decode_tokens=1,
        pcp_gather_kv=False,
        slot_mapping=slots,
        block_size=128,
        req_id_per_token=torch.zeros(1, dtype=torch.int32),
        query_start_loc=torch.tensor([0, 1], dtype=torch.int32),
    )
    store = Mock()
    monkeypatch.setattr(hisparse, "_store_qsa_cache_rows", store)
    monkeypatch.setattr(hisparse, "_attend_resolved_rows", Mock())
    selected = torch.tensor([[0, 4, 5, 6]], dtype=torch.int32)
    hisparse.run_qsa_hisparse(layer, metadata, None, selected, query, query, query, torch.empty_like(query))

    store.assert_not_called()
    resolve = cache.swap_in if vllm_version_is("0.35.0") else cache.resolve_residency
    resolve.assert_called_once()


def test_compact_selection_keeps_token_width_resolver_for_one_decode(monkeypatch):
    from vllm_ascend.models.qwen4_exp import qsa

    monkeypatch.setattr(qsa, "use_qsa_hotpath", lambda: True)
    indexer = qsa.AscendQSAIndexer.__new__(qsa.AscendQSAIndexer)
    torch.nn.Module.__init__(indexer)
    indexer.token_topk, indexer.compress_ratio = 1024, 4
    assert indexer.output_width == 259
    cache = Mock()
    cache.write_target.return_value = torch.empty(1, 128, 16), torch.empty(0, dtype=torch.int64), 0

    class Builder:
        def __init__(self, scratch, rows):
            self.group = Mock(logical_topk_indices=scratch)
            self.group.cache.return_value = cache

        def register_layer(self, *args, **kwargs):
            return self.group, None

    monkeypatch.setattr(hisparse, "SparseMLAIndexGroupBuilder", Builder)
    monkeypatch.setattr(hisparse, "get_sparse_mla_index_group_max_rows", lambda _: 1)
    layer = SimpleNamespace(
        indexer=indexer,
        topk_indices_buffer=torch.empty(1, 259, dtype=torch.int32),
        kv_cache_torch_dtype=torch.bfloat16,
        kv_cache_dtype="auto",
        num_kv_heads=1,
        head_dim=8,
    )
    hisparse.init_qsa_hisparse(layer, object())
    assert layer.index_group.logical_topk_indices.shape == (1, 1027)
    selection = torch.cat((torch.arange(256), torch.tensor([1024, 1025, -1]))).to(torch.int32)[None]
    resolve = cache.swap_in if vllm_version_is("0.35.0") else cache.resolve_residency
    resolve.return_value = torch.zeros(1, 1027, dtype=torch.int32)
    metadata = SimpleNamespace(
        num_actual_tokens=1,
        num_decode_tokens=1,
        pcp_gather_kv=False,
        slot_mapping=torch.tensor([0]),
        block_size=128,
        req_id_per_token=torch.tensor([0]),
        query_start_loc=torch.tensor([0, 1]),
    )
    monkeypatch.setattr(hisparse, "_attend_resolved_rows", Mock())
    query = torch.zeros(1, 1, 8)
    hisparse.run_qsa_hisparse(layer, metadata, None, selection, query, query, query, torch.empty_like(query))
    logical = resolve.call_args.kwargs["logical_topk_indices"]
    torch.testing.assert_close(logical[0, :1026], torch.arange(1026, dtype=torch.int32))
    assert logical[0, -1] == -1
