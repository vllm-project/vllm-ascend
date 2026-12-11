# SPDX-License-Identifier: Apache-2.0

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from vllm_ascend.models.qwen4_exp import hisparse
from vllm_ascend.models.qwen4_exp.c8_formats import QSAKVCacheFormat, qsa_c8_row_width
from vllm_ascend.models.qwen4_exp.gbsa import GBSA_COMPRESS_RATIO, GBSA_RESIDUAL_TOKENS
from vllm_ascend.models.qwen4_exp.model_state import AscendMambaHybridModelState, AscendQwen4ExpModelState
from vllm_ascend.models.qwen4_exp.qsa import AscendQSAMetadataBuilder, AscendQwen4ExpQSAAttention


def test_model_state_binds_dense_draft_hisparse_cache_before_parent_init(monkeypatch):
    owner = AscendQwen4ExpQSAAttention.__new__(AscendQwen4ExpQSAAttention)
    torch.nn.Module.__init__(owner)
    owner.num_kv_heads = 2
    owner.head_dim = 4
    backing = torch.arange(3 * 2 * 5 * 8).reshape(3, 5, 2, 8)
    owner.kv_cache = backing[::2].transpose(1, 2)

    state = AscendQwen4ExpModelState.__new__(AscendQwen4ExpModelState)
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
    config = SimpleNamespace(attention_config=SimpleNamespace(hisparse_config={}))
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


def test_mtp3_graph_capture_keeps_verification_tokens_in_decode():
    query_len = 4
    config = SimpleNamespace(
        speculative_config=SimpleNamespace(num_speculative_tokens=3, max_num_new_slots_for_drafting=0),
        parallel_config=SimpleNamespace(decode_context_parallel_size=1),
        scheduler_config=SimpleNamespace(max_num_batched_tokens=8),
        compilation_config=SimpleNamespace(max_cudagraph_capture_size=4),
    )
    builder = hisparse.AscendQSAHiSparseMetadataBuilder(
        SimpleNamespace(block_size=128), ["attention"], config, torch.device("cpu")
    )
    query_starts = torch.tensor([0, query_len], dtype=torch.int32)
    common = SimpleNamespace(
        num_reqs=1,
        num_actual_tokens=query_len,
        max_query_len=query_len,
        block_table_tensor=torch.zeros(1, 1, dtype=torch.int32),
        slot_mapping=torch.arange(query_len),
        query_start_loc=query_starts,
        query_start_loc_cpu=query_starts,
        token_to_req_indices=lambda buffer: buffer[:query_len].zero_(),
    )

    metadata = builder.build_for_cudagraph_capture(common)
    assert metadata.num_decode_tokens == query_len
    assert metadata.hisparse_for_capture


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
    hisparse.bind_qsa_hisparse_kv_caches(context, [*context, "attention.hisparse_resident"])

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
    start = 24 * 1024
    query = torch.zeros(3, 1, 8)
    resident = torch.zeros(1, 128, 16)
    table = torch.arange(start // 128 + 1, dtype=torch.int32)[None, :]
    prefill_requests = torch.zeros(2, dtype=torch.int32)
    host = torch.empty(128, 32)[:, ::2]
    cache = Mock(runtime=SimpleNamespace(host_cache=host, row_width=16))
    slots = torch.arange(3)
    cache.write_target.return_value = resident, slots, slots.numel()
    physical = torch.tensor([[8, 9, 10, 11, 16, 17, 18]], dtype=torch.int32)
    cache.swap_in.return_value = physical
    group = Mock(logical_topk_indices=torch.empty(1, 7, dtype=torch.int32))
    group.stage_prefill_rows.return_value = resident.expand(table.numel(), -1, -1), table, prefill_requests
    layer = SimpleNamespace(
        index_group=group, hisparse_cache=cache, num_kv_heads=1, head_dim=8, indexer=SimpleNamespace(token_topk=4)
    )
    metadata = SimpleNamespace(
        num_actual_tokens=3,
        num_decode_tokens=1,
        num_decodes=1,
        num_reqs=2,
        slot_mapping=slots,
        block_size=128,
        req_id_per_token=torch.tensor([0, 1, 1], dtype=torch.int32),
        query_start_loc=torch.tensor([0, 1, 3], dtype=torch.int32),
    )
    side = SimpleNamespace(
        logical_positions=torch.tensor([6, start, start + 1]),
        seq_lens=torch.tensor([7, start + 2]),
    )
    selection = torch.tensor([[0, 4, 5, 6], [3, start, -1, -1], [5, start, start + 1, -1]], dtype=torch.int32)
    store, attend_decode, attend = Mock(), Mock(), Mock()
    monkeypatch.setattr(hisparse, "_store_qsa_cache_rows", store)
    monkeypatch.setattr(hisparse, "_attend_resolved_rows", attend_decode)
    monkeypatch.setattr(hisparse, "qsa_gbsa_attention", attend)
    hisparse.run_qsa_hisparse(layer, metadata, side, selection, query, query, query, torch.empty_like(query))

    store.assert_called_once()
    cache.finish_kv_update.assert_called_once_with()
    cache.swap_in.assert_called_once()
    torch.testing.assert_close(
        cache.swap_in.call_args.kwargs["logical_topk_indices"], torch.arange(7, dtype=torch.int32)[None, :]
    )
    attend_decode.assert_called_once()
    torch.testing.assert_close(attend_decode.call_args.args[2], physical)
    group.stage_prefill_rows.assert_called_once()
    source = group.stage_prefill_rows.call_args.args[1]
    assert source.data_ptr() == host.data_ptr()
    assert source.shape == (1, 128, 16)
    _, _, _, compact, staged_table, requests, positions, lengths, _ = attend.call_args.args
    assert staged_table is table
    torch.testing.assert_close(requests, prefill_requests)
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
    cache.swap_in.assert_called_once()


@pytest.mark.parametrize("kv_format", [QSAKVCacheFormat.INT8_C8, QSAKVCacheFormat.MXFP8_C8])
@pytest.mark.parametrize(
    "for_capture,num_decode_tokens,triton_success",
    [(False, 1, True), (False, 1, False), (True, 1, True), (False, 2, True)],
)
def test_c8_decode_writes_and_resolves_opaque_bytes(
    monkeypatch, kv_format, for_capture, num_decode_tokens, triton_success
):
    width = qsa_c8_row_width(kv_format, 1, 256)
    resident = torch.empty(2, 128, width // 2, dtype=torch.bfloat16)
    symbols = torch.arange(width, dtype=torch.int32).to(torch.uint8)[None, :]
    cache = Mock(all_context_pages_resident=True)
    cache.write_target.return_value = resident, torch.tensor([11]), 1
    physical = torch.tensor([[0, 1, 2, 3, 11, -1, -1]] * num_decode_tokens, dtype=torch.int32)
    cache.swap_in.return_value = physical
    group = Mock(logical_topk_indices=torch.empty_like(physical))
    group.physical_kv_cache.return_value = resident
    layer = SimpleNamespace(
        qsa_kv_format=kv_format,
        _hisparse_triton_decode_indices=True,
        index_group=group,
        hisparse_cache=cache,
        num_kv_heads=1,
        indexer=SimpleNamespace(token_topk=4),
    )
    metadata = SimpleNamespace(
        num_actual_tokens=num_decode_tokens,
        num_input_tokens=num_decode_tokens,
        num_decode_tokens=num_decode_tokens,
        num_decodes=1,
        pcp_gather_kv=False,
        hisparse_for_capture=for_capture,
        slot_mapping=torch.tensor([11]),
        block_size=128,
        req_id_per_token=torch.zeros(num_decode_tokens, dtype=torch.int32),
        query_start_loc=torch.tensor([0, num_decode_tokens], dtype=torch.int32),
    )
    selected = torch.tensor([[0, 11, -1, -1]] * num_decode_tokens, dtype=torch.int32)
    pack = Mock(return_value=symbols)
    store = Mock()
    attend = Mock(return_value=torch.zeros(num_decode_tokens, dtype=torch.int32))

    def launch_expansion(compact, logical, ratio):
        group.set_logical_topk_ready.assert_not_called()
        assert ratio == GBSA_COMPRESS_RATIO
        torch.testing.assert_close(compact, selected)
        assert logical.data_ptr() == group.logical_topk_indices.data_ptr()
        if triton_success:
            logical.copy_(physical)
        return triton_success

    def swap_in(*args, logical_topk_indices, **kwargs):
        group.set_logical_topk_ready.assert_called_once_with(0)
        torch.testing.assert_close(logical_topk_indices, physical)
        return physical

    expand = Mock(side_effect=launch_expansion)
    cache.swap_in.side_effect = swap_in
    monkeypatch.setattr(hisparse, "try_expand_qsa_decode_indices", expand)
    monkeypatch.setattr(hisparse, "pack_qsa_c8_rows", pack)
    monkeypatch.setattr(hisparse, "_store_qsa_cache_rows", store)
    monkeypatch.setattr(hisparse, "attend_resolved_qsa_c8", attend)
    query = torch.zeros(num_decode_tokens, 1, 256, dtype=torch.bfloat16)
    output = torch.ones_like(query)

    hisparse.run_qsa_hisparse(layer, metadata, None, selected, query, query, query, output)

    pack.assert_called_once()
    assert cache.finish_kv_update.call_count == int(not for_capture)
    assert expand.call_count == int(not for_capture and num_decode_tokens == 1)
    written_cache, written_slots, written_data = store.call_args.args
    assert written_cache.dtype == torch.uint8 and written_cache.data_ptr() == resident.data_ptr()
    assert written_slots.tolist() == [11] and written_data is symbols
    torch.testing.assert_close(cache.swap_in.call_args.kwargs["logical_topk_indices"], physical)
    assert attend.call_args.args[2] is resident and attend.call_args.args[3] is physical
    assert attend.call_args.kwargs["allow_fused_gather"] == (
        kv_format is QSAKVCacheFormat.INT8_C8 and not for_capture and num_decode_tokens == 1
    )
    torch.testing.assert_close(output, torch.zeros_like(output))
