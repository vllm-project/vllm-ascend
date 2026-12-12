# SPDX-License-Identifier: Apache-2.0

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from vllm_ascend.models.qwen4_exp import hisparse, qsa
from vllm_ascend.models.qwen4_exp.gbsa import GBSA_COMPRESS_RATIO, GBSA_RESIDUAL_TOKENS
from vllm_ascend.models.qwen4_exp.model_state import AscendMambaHybridModelState, AscendQwen4ExpModelState
from vllm_ascend.models.qwen4_exp.qsa import AscendQSAMetadataBuilder, AscendQwen4ExpQSAAttention
from vllm_ascend.ops.triton.qwen4_exp import qsa as qsa_ops


@pytest.mark.parametrize(
    "overrides",
    [
        {},
        {"max_query_len": 2},
        {"num_actual_tokens": 3},
        {"is_prefilling": torch.tensor([True, False])},
        {"is_prefilling": None},
        {"query_start_loc": torch.tensor([0, 1, 2])},
    ],
)
def test_triton_indexer_metadata_only_used_for_scoped_single_token_decode(monkeypatch, overrides):
    triton_builder = Mock(return_value="triton")
    torch_builder = Mock(return_value="torch")
    monkeypatch.setattr(qsa.qsa_indexer, "build_qsa_metadata_triton", triton_builder)
    monkeypatch.setattr(qsa.qsa_indexer, "_build_qsa_metadata_torch", torch_builder)
    common = SimpleNamespace(
        max_query_len=1,
        num_actual_tokens=2,
        num_reqs=2,
        query_start_loc=SimpleNamespace(device=SimpleNamespace(type="npu")),
        is_prefilling=torch.tensor([False, False]),
    )
    vars(common).update(overrides)

    with qsa.qsa_metadata_build_scope(full_graph=False, use_triton_indexer=True):
        assert qsa.qsa_indexer.build_qsa_metadata(common) == ("torch" if overrides else "triton")
    if not overrides:
        assert qsa.qsa_indexer.build_qsa_metadata(common) == "torch"


@pytest.mark.parametrize("arg", ["packed", "compact", "block_table", "request_state_indices", "query_request_indices"])
def test_resident_gather_rejects_non_unit_inner_stride(arg):
    inputs = dict(
        packed=torch.empty((3, 128, 8), dtype=torch.bfloat16),
        compact=torch.empty((2, 4), dtype=torch.int32),
        block_table=torch.empty((2, 2), dtype=torch.int32),
        request_state_indices=torch.arange(2, dtype=torch.int32),
        query_request_indices=torch.arange(2, dtype=torch.int32),
    )
    inputs[arg] = inputs[arg].repeat_interleave(2, dim=-1)[..., ::2]
    with pytest.raises(ValueError, match="unit.*stride"):
        hisparse.gather_resident_qsa(**inputs, query_end=torch.tensor([2]), head_dim=4, ratio=GBSA_COMPRESS_RATIO)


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
        ({"compress_ratio": 0}, "positive compression ratio"),
        (
            {"compact": torch.empty((2, 3), dtype=torch.int32), "out": torch.empty((2, 3), dtype=torch.int32)},
            "at least one group",
        ),
    ],
)
def test_expand_decode_indices_rejects_invalid_inputs(monkeypatch, overrides, error):
    monkeypatch.setattr(qsa_ops, "_expand_qsa_decode_indices_kernel", None)
    inputs = {
        "compact": torch.empty((2, 4), dtype=torch.int32),
        "out": torch.empty((2, 7), dtype=torch.int32),
        "compress_ratio": GBSA_COMPRESS_RATIO,
    }

    with pytest.raises(ValueError, match=error):
        qsa_ops.expand_qsa_decode_indices(**(inputs | overrides))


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
        compilation_config=SimpleNamespace(
            cudagraph_mode=hisparse.CUDAGraphMode.NONE, static_forward_context={"draft": owner}
        ),
        parallel_config=SimpleNamespace(),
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


@pytest.mark.parametrize("resolved", [False, True], ids=["resident-lookup", "resolver"])
def test_decode_pack_preserves_rows_and_tail(monkeypatch, resolved):
    storage = torch.arange(2 * 5 * 16, dtype=torch.bfloat16).view(2, 5, 16)
    packed = storage[:, :4]
    # Physical rows 5-8 are on the second page, with row 4 in the gap.
    selected = [5, 7, 6, 3, 8, -1, -1] if resolved else [5, 7, 6, 3, 9, -1, -1, -1, 8, -1, -1]
    physical = torch.tensor([selected, [-1] * len(selected)], dtype=torch.int32)
    query = torch.empty(2, 2, 8, dtype=packed.dtype)
    output = torch.empty_like(query)
    attend = Mock(side_effect=lambda *args: args[-1].fill_(1))
    monkeypatch.setattr(hisparse, "qsa_gbsa_attention", attend)

    hisparse._attend_resolved_rows(query, packed, physical, 1, output, compact_rows=resolved)

    _, key, value, compact, _, _, positions, actual_lengths, _ = attend.call_args.args
    assert actual_lengths.tolist() == [5, 0]
    assert positions.tolist() == [4, -1]
    group_ids = list(range(len(selected) // GBSA_COMPRESS_RATIO))
    assert compact.tolist() == [group_ids + [4, -1, -1], group_ids + [-1] * GBSA_RESIDUAL_TOKENS]
    actual = torch.cat((key, value), dim=-1)[0, :5, 0]
    torch.testing.assert_close(actual, packed[[1, 1, 1, 0, 1], [0, 2, 1, 3, 3]])
    torch.testing.assert_close(output[1], torch.zeros_like(output[1]))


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
    cache = Mock(all_context_pages_resident=False)
    cache.write_target.return_value = torch.empty(1, 128, 16), slots[:0], 0
    cache.swap_in.return_value = slots[None]
    group = Mock(logical_topk_indices=torch.empty(1, 7, dtype=torch.int32))
    layer = SimpleNamespace(
        index_group=group, hisparse_cache=cache, num_kv_heads=1, head_dim=8, indexer=SimpleNamespace(token_topk=4)
    )
    metadata = SimpleNamespace(
        num_actual_tokens=1,
        num_decode_tokens=1,
        hisparse_for_capture=False,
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


@pytest.mark.parametrize(
    ("for_capture", "page_size"),
    [(False, 128), (False, 64), (True, 128)],
    ids=["eager", "eager-smaller-resident-page", "capture"],
)
def test_resident_decode_dispatch(monkeypatch, for_capture, page_size):
    query = torch.zeros(2, 1, 8)
    # Keep a padding row between pages and distinguish the hot and resident rows.
    backing = torch.arange(4 * (page_size + 1) * 16, dtype=torch.float32).reshape(4, page_size + 1, 16)
    resident = backing[:, :page_size]
    hot = (backing + backing.numel())[:, :page_size]
    slots = torch.empty(0, dtype=torch.int64)
    cache = Mock(
        all_context_pages_resident=True,
        block_table=torch.tensor([[2, 1], [0, 0], [3, 2]], dtype=torch.int32),
        runtime=SimpleNamespace(request_state_indices=torch.tensor([2, 0], dtype=torch.int32)),
    )
    cache.write_target.return_value = resident, slots, 0
    cache.swap_in.return_value = torch.tensor(
        [[511, 512, 513, 514, 258, 259, -1, -1, -1, -1, -1], [258, 259, 260, 261, 262, -1, -1, -1, -1, -1, -1]],
        dtype=torch.int32,
    )
    group = Mock(logical_topk_indices=torch.empty(2, 11, dtype=torch.int32))
    group.physical_kv_cache.return_value = hot
    layer = SimpleNamespace(
        index_group=group, hisparse_cache=cache, num_kv_heads=1, indexer=SimpleNamespace(token_topk=8)
    )
    metadata = SimpleNamespace(
        num_reqs=2,
        num_actual_tokens=2,
        num_decode_tokens=2,
        slot_mapping=slots,
        block_size=128,
        req_id_per_token=torch.tensor([0, 1], dtype=torch.int32),
        query_start_loc=torch.tensor([0, 1, 2], dtype=torch.int32),
        hisparse_for_capture=for_capture,
    )
    attend = Mock()
    monkeypatch.setattr(hisparse, "qsa_gbsa_attention", attend)
    selected = torch.tensor(
        [[page_size // GBSA_COMPRESS_RATIO - 1, -1, page_size, page_size + 1, -1], [0, -1, 4, -1, -1]],
        dtype=torch.int32,
    )
    hisparse.run_qsa_hisparse(layer, metadata, None, selected, query, query, query, torch.empty_like(query))

    if for_capture:
        cache.swap_in.assert_called_once()
        expected_cache = hot
    else:
        cache.swap_in.assert_not_called()
        expected_cache = resident
    attend.assert_called_once()
    _, keys, values, _, _, _, _, lengths, _ = attend.call_args.args
    assert lengths.tolist() == [6, 5]
    packed = torch.cat((keys, values), dim=-1)[:, :, 0]
    torch.testing.assert_close(
        packed[0, :6], torch.cat((expected_cache[3, -GBSA_COMPRESS_RATIO:], expected_cache[2, :2]))
    )
    torch.testing.assert_close(packed[1, :5], expected_cache[2, :5])
