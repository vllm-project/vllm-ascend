# SPDX-License-Identifier: Apache-2.0

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from vllm.forward_context import ForwardContext, override_forward_context
from vllm.v1.attention.backends.mla.index_group import HiSparseMLAIndexGroup

from vllm_ascend.models.qwen4_exp import hisparse, qsa
from vllm_ascend.models.qwen4_exp.c8_formats import QSAKVCacheFormat, qsa_c8_row_width
from vllm_ascend.models.qwen4_exp.gbsa import GBSA_COMPRESS_RATIO, GBSA_RESIDUAL_TOKENS
from vllm_ascend.models.qwen4_exp.model_state import AscendMambaHybridModelState, AscendQwen4ExpModelState
from vllm_ascend.models.qwen4_exp.qsa import AscendQSAMetadataBuilder, AscendQwen4ExpQSAAttention
from vllm_ascend.ops.triton.qwen4_exp.qsa_hisparse import expand_qsa_decode_indices
from vllm_ascend.utils import vllm_version_is


@pytest.mark.parametrize(
    "overrides",
    [
        {},
        {"max_query_len": 2},
        {"num_actual_tokens": 4},
        {"is_prefilling": torch.tensor([True, False, False])},
        {"is_prefilling": None},
        {"is_prefilling": torch.empty(3, dtype=torch.bool, device="meta")},
        {"query_start_loc": torch.arange(4)},
    ],
)
def test_triton_indexer_metadata_only_used_for_scoped_uniform_decode(monkeypatch, overrides):
    common = SimpleNamespace(
        num_reqs=3,
        num_actual_tokens=3,
        max_query_len=1,
        query_start_loc=SimpleNamespace(device=SimpleNamespace(type="npu")),
        query_start_loc_cpu=torch.arange(4),
        is_prefilling=torch.zeros(3, dtype=torch.bool),
    )
    vars(common).update(overrides)
    monkeypatch.setattr(qsa.qsa_indexer, "build_qsa_metadata_triton", lambda batch: (torch.arange(batch.num_reqs),))
    monkeypatch.setattr(qsa.qsa_indexer, "_build_qsa_metadata_torch", lambda _: None)
    with qsa.qsa_metadata_build_scope(full_graph=True, use_triton_indexer=True):
        if overrides:
            assert qsa.qsa_indexer.build_qsa_metadata(common) is None
            return
        assert qsa.qsa_indexer.build_qsa_metadata(common_attn_metadata=common)[0].tolist() == [0, 1, 2]
        # A padded MTP request has four device rows but no live CPU boundary.
        common.num_reqs, common.max_query_len, common.num_actual_tokens = 2, 4, 8
        common.query_start_loc_cpu = torch.tensor([0, 4])
        common.is_prefilling = torch.zeros(2, dtype=torch.bool)
        buffers = (
            torch.tensor([0] * 4 + [1] * 4),
            torch.tensor([4, 5, 6, 7, -4, -3, -2, -1]),
            torch.tensor([1, 1, 1, 2, 0, 0, 0, 0]),
            torch.tensor([-1, -1, -1, 9, -1, -1, -1, -1]),
        )
        monkeypatch.setattr(qsa.qsa_indexer, "build_qsa_metadata_triton", lambda _: tuple(t.clone() for t in buffers))
        req_ids, positions, visible, slots = qsa.qsa_indexer.build_qsa_metadata(common)
        assert req_ids.tolist() == [0] * 8
        assert positions.tolist() == [4, 5, 6, 7, -1, -1, -1, -1]
        assert torch.equal(visible, buffers[2]) and torch.equal(slots, buffers[3])
    assert qsa.qsa_indexer.build_qsa_metadata(common) is None


@pytest.mark.parametrize(
    ("overrides", "error"),
    [
        ({"compact": torch.empty(4, dtype=torch.int32)}, "2-D int32"),
        ({"out": torch.empty((2, 7), dtype=torch.int64)}, "2-D int32"),
        ({"out": torch.empty((2, 6), dtype=torch.int32)}, "output shape"),
        ({"out": torch.empty((1, 7), dtype=torch.int32)}, "output shape"),
        ({"compact": torch.empty_strided((2, 4), (8, 2), dtype=torch.int32)}, "column stride"),
        ({"out": torch.empty_strided((2, 7), (14, 2), dtype=torch.int32)}, "column stride"),
        ({"out": torch.empty((2, 7), dtype=torch.int32, device="meta")}, "same device"),
    ],
)
def test_expand_decode_indices_rejects_invalid_inputs(overrides, error):
    inputs = {"compact": torch.empty(2, 4, dtype=torch.int32), "out": torch.empty(2, 7, dtype=torch.int32)}
    with pytest.raises(ValueError, match=error):
        expand_qsa_decode_indices(**(inputs | overrides), compress_ratio=GBSA_COMPRESS_RATIO)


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
        parallel_config=SimpleNamespace(prefill_context_parallel_size=1),
        speculative_config=None,
        kv_transfer_config=None,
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
        parallel_config=SimpleNamespace(decode_context_parallel_size=1),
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
        token_to_req_indices=lambda buffer: buffer[:query_len].zero_(),
    )

    metadata = builder.build_for_cudagraph_capture(common)
    assert metadata.num_decode_tokens == query_len
    assert metadata.hisparse_for_capture


def test_compact_rows_use_the_bound_hot_cache_stride():
    from vllm_ascend.hisparse.backend import AscendHiSparseBackend

    # The dense attention view spans the gap between the two hot pages.
    pages = torch.empty(3, 128, 16, dtype=torch.bfloat16)
    hot = SimpleNamespace(cache=pages[::2], attention_cache=pages, attention_block_stride=256)
    runtime = SimpleNamespace(
        hot=hot,
        kv_dtype=pages.dtype,
        _ascend_compact_attention_rows=True,
        registered_host_pool=SimpleNamespace(_hisparse_registration=object()),
    )
    runtime.index_group = SimpleNamespace(leader=runtime)
    backend = AscendHiSparseBackend()
    runtime._ascend_profiled_cache_ops = (None, None)
    assert backend.create_cache_ops(runtime).attention_capacity == 384
    hot.attention_block_stride = 128
    runtime._ascend_profiled_cache_ops = (None, None)
    with pytest.raises(ValueError, match="row mappings"):
        backend.create_cache_ops(runtime)


def test_mxfp8_decode_order_preserves_mtp_tail_and_selection():
    # Simulate the strided prefix of the wide LI-v2 buffer used for MTP2.
    compact = torch.full((3, 2051), -1, dtype=torch.int32)[:, :515]
    compact[0, :5] = torch.tensor([65535, -1, 0, 128, 11])
    compact[1, :512] = torch.arange(511, -1, -1)
    compact[1, -3] = 32624
    compact[2, -3:] = torch.tensor([32624, 32625, -1])
    before = compact.clone()
    result = hisparse._order_mxfp8_decode_groups(compact)
    assert result[0, :5].tolist() == [0, 11, 128, 65535, -1]
    torch.testing.assert_close(result[1, :512], torch.arange(512, dtype=torch.int32))
    assert (result[2, :512] == -1).all()
    torch.testing.assert_close(result[:, -3:], before[:, -3:])
    torch.testing.assert_close(compact, before)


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


def test_decode_pack_preserves_rows_and_tail(monkeypatch):
    storage = torch.arange(2 * 5 * 16, dtype=torch.bfloat16).view(2, 5, 16)
    packed = storage[:, :4]
    # Physical rows 5-8 are on the second page, with row 4 in the gap.
    selected = [5, 7, 6, 3, 8, -1, -1]
    physical = torch.tensor([selected, [-1] * len(selected)], dtype=torch.int32)
    query = torch.empty(2, 2, 8, dtype=packed.dtype)
    output = torch.empty_like(query)
    attend = Mock(return_value=(torch.ones_like(query).unsqueeze(2), None))
    monkeypatch.setattr(hisparse.torch_npu, "npu_fused_infer_attention_score", attend)

    hisparse._attend_resolved_rows(query, packed, physical, 1, output)

    _, key, value = attend.call_args.args
    mask = attend.call_args.kwargs["atten_mask"][:, 0, 0]
    torch.testing.assert_close(mask, physical < 0)
    actual = torch.cat((key, value), dim=-1)[0, 0]
    torch.testing.assert_close(actual[~mask[0]], packed[[1, 1, 1, 0, 1], [0, 2, 1, 3, 3]])
    torch.testing.assert_close(actual[mask[0]], packed[1, 0].expand_as(actual[mask[0]]))
    torch.testing.assert_close(output[1], torch.zeros_like(output[1]))


def test_mixed_batch_swaps_decode_and_stages_long_prefill(monkeypatch):
    start = 24 * 1024
    query = torch.zeros(3, 1, 8)
    slots = torch.arange(3)
    starts = torch.tensor([0, 1, 3], dtype=torch.int32)
    lengths = torch.tensor([7, start + 2], dtype=torch.int32)
    pages = start // 128 + 1
    common = SimpleNamespace(
        num_reqs=2,
        num_actual_tokens=3,
        max_query_len=2,
        slot_mapping=slots,
        block_table_tensor=torch.arange(1, 2 * pages + 1, dtype=torch.int32).view(2, pages),
        seq_lens=lengths,
        seq_lens_cpu_upper_bound=lengths,
        query_start_loc=starts,
        query_start_loc_cpu=starts,
        token_to_req_indices=lambda _: torch.tensor([0, 1, 1], dtype=torch.int32),
    )
    metadata = _hisparse_builder().build(0, common)
    side = SimpleNamespace(logical_positions=torch.tensor([6, start, start + 1]), seq_lens=lengths)
    host = torch.empty(128, 32)[:, ::2]
    resident = torch.zeros(3, 128, 16)
    runtime = Mock(host_cache=host, request_state_indices=torch.arange(2, dtype=torch.int32))
    runtime.gather_prefill_cache.return_value = resident[:1].expand(pages + 1, -1, -1)
    cache = hisparse.HiSparseCacheHandle(runtime)
    cache.view = SimpleNamespace(block_size=128, cache=resident)
    # Distinct first pages make a missing decode offset visible in the staged rows.
    cache.block_table = torch.tensor([[1], [2]], dtype=torch.int32)
    cache.write_target = Mock(return_value=(resident, slots, slots.numel()))
    cache.finish_kv_update = Mock()
    physical = torch.tensor([[8, 9, 10, 11, 16, 17, 18]], dtype=torch.int32)
    resolve = Mock(return_value=physical)
    monkeypatch.setattr(cache, "swap_in" if vllm_version_is("0.35.0") else "resolve_residency", resolve)
    group = HiSparseMLAIndexGroup.__new__(HiSparseMLAIndexGroup)
    group.caches = [cache]
    group.logical_topk_indices = torch.empty(1, 7, dtype=torch.int32)
    group.prepare_for_batch = Mock()
    group.has_indexer = False
    layer = SimpleNamespace(
        index_group=group, hisparse_cache=cache, num_kv_heads=1, head_dim=8, indexer=SimpleNamespace(token_topk=4)
    )
    selection = torch.tensor([[0, 4, 5, 6], [3, start, -1, -1], [5, start, start + 1, -1]], dtype=torch.int32)
    runtime.hot.attention_cache = torch.arange(resident.numel()).view_as(resident).float()
    store, attend = Mock(), Mock()
    fia = Mock(return_value=(torch.ones(1, 1, 1, 8), None))
    monkeypatch.setattr(hisparse, "_store_qsa_cache_rows", store)
    monkeypatch.setattr(hisparse.torch_npu, "npu_fused_infer_attention_score", fia)
    monkeypatch.setattr(hisparse, "qsa_gbsa_attention", attend)
    hisparse.run_qsa_hisparse(layer, metadata, side, selection, query, query, query, torch.empty_like(query))

    store.assert_called_once()
    cache.finish_kv_update.assert_called_once_with()
    resolve.assert_called_once()
    torch.testing.assert_close(
        resolve.call_args.kwargs["logical_topk_indices"], torch.arange(7, dtype=torch.int32)[None, :]
    )
    fia.assert_called_once()
    decode_query, keys, values = fia.call_args.args
    assert decode_query.shape == (1, 1, 1, 8)
    expected = runtime.hot.attention_cache[0, physical[0]]
    torch.testing.assert_close(torch.cat((keys, values), dim=-1)[0, 0], expected)
    source, plan = runtime.gather_prefill_cache.call_args.args
    assert source.data_ptr() == host.data_ptr()
    assert source.shape == (1, 128, 16)
    _, _, _, compact, staged_table, requests, positions, lengths, _ = attend.call_args.args
    assert staged_table.shape == (1, pages)
    first_page = staged_table[0, 0]
    assert requests.tolist() == [0, 0]
    assert plan.gpu_row_ids.view(-1, 128)[first_page].tolist() == list(range(256, 384))
    torch.testing.assert_close(compact, selection[1:])
    torch.testing.assert_close(positions, side.logical_positions[1:])
    torch.testing.assert_close(lengths, side.seq_lens[1:])


def _decode_metadata(num_tokens):
    return SimpleNamespace(
        num_actual_tokens=num_tokens,
        num_decode_tokens=num_tokens,
        slot_mapping=torch.arange(num_tokens),
        block_size=128,
        req_id_per_token=torch.arange(num_tokens, dtype=torch.int32),
        query_start_loc=torch.arange(num_tokens + 1, dtype=torch.int32),
        hisparse_for_capture=False,
    )


def test_compact_selection_keeps_token_width_resolver_for_one_decode(monkeypatch):
    monkeypatch.setattr(qsa, "use_qsa_hotpath", lambda: True)
    indexer = qsa.AscendQSAIndexer.__new__(qsa.AscendQSAIndexer)
    torch.nn.Module.__init__(indexer)
    indexer.token_topk, indexer.compress_ratio = 1024, 4
    assert indexer.output_width == 259
    cache = Mock(all_context_pages_resident=True, all_context_pages_on_device=True)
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
    metadata = _decode_metadata(1)
    store = Mock()
    monkeypatch.setattr(hisparse, "_store_qsa_cache_rows", store)
    monkeypatch.setattr(hisparse, "_attend_resolved_rows", Mock())
    query = torch.zeros(1, 1, 8)
    indexer.compressed_key_cache = SimpleNamespace(kv_cache=torch.empty(1, 128, 1, 128))
    selector = Mock(return_value=selection)
    monkeypatch.setattr(qsa, "qsa_select_paged_tokens_lightning_v2", selector)
    with override_forward_context(ForwardContext({}, {}, {})):
        selection = indexer._select(query, metadata, None)
        tables = selector.call_args.kwargs["hisparse_page_tables"]
        indexer._select(query, metadata, None)
        assert selector.call_args.kwargs["hisparse_page_tables"] is tables
    with override_forward_context(ForwardContext({}, {}, {})):
        indexer._select(query, metadata, None)
        assert selector.call_args.kwargs["hisparse_page_tables"] is not tables

    hisparse.run_qsa_hisparse(layer, metadata, None, selection, query, query, query, torch.empty_like(query))
    store.assert_not_called()
    resolve.assert_called_once()
    logical = resolve.call_args.kwargs["logical_topk_indices"]
    torch.testing.assert_close(logical[0, :1026], torch.arange(1026, dtype=torch.int32))
    assert logical[0, -1] == -1


@pytest.mark.parametrize("kv_format", [QSAKVCacheFormat.INT8_C8, QSAKVCacheFormat.MXFP8_C8])
@pytest.mark.parametrize(
    "for_capture,num_decode_tokens,num_slot_rows,group_topk",
    [
        (False, 1, 1, 16),  # Tiny GBSA tiles retain the original group order.
        (True, 1, 1, 512),
        (False, 3, 3, 512),  # MTP2 verifies three tokens for one request.
        (False, 1, 4, 512),  # Only the live row may update output.
    ],
)
def test_c8_decode_writes_and_resolves_opaque_bytes(
    monkeypatch, kv_format, for_capture, num_decode_tokens, num_slot_rows, group_topk
):
    width = qsa_c8_row_width(kv_format, 1, 256)
    resident = torch.empty(2, 128, width // 2, dtype=torch.bfloat16)
    symbols = torch.arange(width, dtype=torch.int32).to(torch.uint8)[None, :]
    cache = Mock(runtime=SimpleNamespace())
    cache.write_target.return_value = resident, torch.tensor([11]), 1
    token_topk = group_topk * GBSA_COMPRESS_RATIO
    physical = torch.full((num_decode_tokens, token_topk + GBSA_RESIDUAL_TOKENS), -1, dtype=torch.int32)
    resolve = cache.swap_in if vllm_version_is("0.35.0") else cache.resolve_residency
    resolve.return_value = physical
    group = Mock(logical_topk_indices=torch.empty_like(physical))
    group.cache.return_value = cache
    group.physical_kv_cache.return_value = resident
    builder = Mock()
    builder.register_layer.return_value = group, None
    monkeypatch.setattr(hisparse, "SparseMLAIndexGroupBuilder", lambda *_: builder)
    monkeypatch.setattr(hisparse, "get_sparse_mla_index_group_max_rows", lambda _: num_slot_rows)
    layer = SimpleNamespace(
        qsa_kv_format=kv_format,
        num_kv_heads=1,
        head_dim=256,
        indexer=SimpleNamespace(token_topk=token_topk),
        topk_indices_buffer=torch.empty_like(physical),
    )
    hisparse.init_qsa_hisparse(layer, object())
    assert builder.register_layer.call_args.kwargs == {"row_width": width // 2, "kv_cache_dtype": "bfloat16"}
    # The resolver must preserve original group and tail positions for C8.
    assert not getattr(cache.runtime, "_ascend_compact_attention_rows", False)
    metadata = _decode_metadata(num_decode_tokens)
    metadata.num_decodes = 1
    metadata.req_id_per_token.zero_()
    metadata.query_start_loc = torch.tensor([0, num_decode_tokens], dtype=torch.int32)
    metadata.slot_mapping = torch.full((num_slot_rows,), -1, dtype=torch.int64)
    metadata.slot_mapping[:num_decode_tokens] = torch.arange(11, 11 + num_decode_tokens)
    metadata.hisparse_for_capture = for_capture
    selected = torch.full_like(physical, -1)
    selected[:, :2] = torch.tensor([2, 0])
    selected[:, group_topk] = 12
    store = Mock()
    attend = Mock(return_value=torch.zeros(num_decode_tokens, dtype=torch.int32))
    monkeypatch.setattr(hisparse, "pack_qsa_c8_rows", Mock(return_value=symbols))
    monkeypatch.setattr(hisparse, "_store_qsa_cache_rows", store)
    monkeypatch.setattr(hisparse, "attend_resolved_qsa_c8", attend)
    query = torch.zeros(num_slot_rows, 1, 256, dtype=torch.bfloat16)
    output = torch.ones_like(query)

    hisparse.run_qsa_hisparse(layer, metadata, None, selected, query, query, query, output)

    assert cache.finish_kv_update.call_count == int(not for_capture)
    cache.write_target.assert_called_once_with(num_decode_tokens, num_slot_rows)
    written_cache, written_slots, written_data = store.call_args.args
    assert written_cache.dtype == torch.uint8 and written_cache.data_ptr() == resident.data_ptr()
    assert written_slots.tolist() == [11] and written_data is symbols
    logical = resolve.call_args.kwargs["logical_topk_indices"]
    expected = [8, 9, 10, 11, 0, 1, 2, 3]
    if kv_format is QSAKVCacheFormat.MXFP8_C8 and group_topk == 512:
        expected = sorted(expected)
    assert logical[:, :8].tolist() == [expected] * num_decode_tokens
    assert logical[:, -3:].tolist() == [[12, -1, -1]] * num_decode_tokens
    assert attend.call_args.args[2] is resident and attend.call_args.args[3] is physical
    assert attend.call_args.kwargs["allow_fused_gather"] == (
        kv_format is QSAKVCacheFormat.MXFP8_C8
        or (kv_format is QSAKVCacheFormat.INT8_C8 and not for_capture and num_decode_tokens == 1)
    )
    torch.testing.assert_close(output[:num_decode_tokens], torch.zeros_like(output[:num_decode_tokens]))
    torch.testing.assert_close(output[num_decode_tokens:], torch.ones_like(output[num_decode_tokens:]))
