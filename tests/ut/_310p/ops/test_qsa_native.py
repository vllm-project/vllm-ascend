# SPDX-License-Identifier: Apache-2.0
"""CPU contracts for the optional 310P Qwen4 native schedule."""

import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from vllm_ascend._310p.models.qwen4_exp import qsa_sparse
from vllm_ascend._310p.models.qwen4_exp.native_decode_schedule import (
    NativeDecodeSchedule,
    batch_pages,
    split_page_table,
)
from vllm_ascend._310p.models.qwen4_exp.native_qsa_prepare import axis_masks, native_slots, rope_schedule
from vllm_ascend._310p.models.qwen4_exp.qsa_inputs import SparseDecodeBatch, SparseDecodeInputs
from vllm_ascend.ascend_config import AscendConfig


def test_eager_dense_rows_skip_empty_requests_and_padding(monkeypatch):
    cache = (torch.zeros(3, 2, 1, 1), torch.zeros(3, 2, 1, 1))
    main = SimpleNamespace(slot_mapping=torch.tensor([2, 3, 0, -1]), block_table=torch.tensor([[1], [2], [0]]))
    raw = SimpleNamespace(
        num_actual_tokens=3,
        logical_positions=torch.tensor([0, 1, 0, -1]),
        query_start_loc=torch.tensor([0, 2, 2, 3, 4]),
    )
    q = torch.zeros(4, 1, 1)
    v = torch.tensor([2.0, 4.0, 9.0, 7.0]).view_as(q)
    out = torch.ones_like(q)
    args = (None, None, None, q, q, v, cache, out, main, raw, None, 1.0)
    with pytest.raises(ValueError, match="indexer budget"):
        qsa_sparse.eager_paged_qsa(*args, 1)
    assert not cache[1].any()
    qsa_sparse.eager_paged_qsa(*args, 2)
    torch.testing.assert_close(out.flatten(), torch.tensor([2.0, 3.0, 9.0, 0.0]))
    torch.testing.assert_close(cache[1].flatten(), torch.tensor([9.0, 0.0, 2.0, 4.0, 0.0, 0.0]))

    # Enabling indexer history must not change the dense prefix or read padding.
    update = Mock(return_value=(q, cache[0]))
    monkeypatch.setattr(qsa_sparse, "_update_indexer", update)
    qsa_sparse.eager_paged_qsa(None, q, raw.logical_positions, q, q, v, cache, out, main, raw, main, 1.0, 2)
    assert update.call_args.args[-2] == [0, 2, 2, 3, 3]
    torch.testing.assert_close(out.flatten(), torch.tensor([2.0, 3.0, 9.0, 0.0]))


def test_native_decode_canonicalizes_transposed_singleton_head(monkeypatch):
    monkeypatch.setitem(sys.modules, "cann_ops_transformer_qwen4_transformer", Mock())
    from vllm_ascend._310p.models.qwen4_exp.qsa_native import native_decode

    groups = torch.zeros(2, 1, 128, 128)
    indexer = SimpleNamespace(
        compressed_key_cache=SimpleNamespace(kv_cache=groups),
        raw_key_cache=SimpleNamespace(key_cache=torch.zeros_like(groups), rope_position_cache=None),
    )
    zero = torch.tensor([0])
    inputs = SparseDecodeInputs(zero, zero, zero, torch.arange(512), torch.arange(128))
    schedule = Mock()
    monkeypatch.setattr(NativeDecodeSchedule, "allocate", Mock(return_value=schedule))
    q = torch.zeros(1, 1, 256)
    cache = (torch.zeros(4, 128, 1, 256), torch.zeros(4, 128, 1, 256))
    schedule.run_layer.return_value = None, q
    native_decode(
        indexer,
        inputs,
        {},
        torch.zeros(1, 4, 128),
        torch.zeros(1, 1, 128),
        None,
        zero,
        q,
        q,
        q,
        cache,
        torch.empty_like(q),
        1 / 16,
    )
    keys = schedule.run_layer.call_args.args[2]
    assert keys.stride() == (16384, 128, 128, 1)
    assert keys.data_ptr() == groups.data_ptr()


def test_native_default_off():
    assert not AscendConfig(sparse_kv_offload_config=None).enable_native_sparse_attention
    assert AscendConfig(
        sparse_kv_offload_config=None, enable_native_sparse_attention=True
    ).enable_native_sparse_attention


def test_physical_pages_keep_padding():
    table = torch.tensor([[3, -1, 0]])
    expected = torch.tensor([[15, 16, 17, 18, 19] + [-1] * 5 + list(range(5))], dtype=torch.int32)
    torch.testing.assert_close(split_page_table(table, 5), expected)


@pytest.mark.parametrize("heads", [1, 2])
def test_schedule_refreshes_counts(monkeypatch, heads):
    ops = Mock()
    monkeypatch.setattr(torch.ops, "cann_ops_transformer", ops)
    schedule = NativeDecodeSchedule.allocate(8, heads, 9216, "cpu")
    for visible in (1, 3, 4, 2047, 2048, 2049, 3073, 5):
        li, _, gb, _, count = schedule.prepare(torch.tensor([visible]))
        assert li["seqused_k"].tolist() == [visible // 4]
        assert li["cmp_residual_k"].tolist() == [visible % 4]
        assert gb["seqused_kv"].tolist() == [visible]
        assert count.tolist() == [[min(visible // 4, 512)]] * heads
        assert count.dtype == torch.int32 and count.is_contiguous()
        assert ops.generic_block_sparse_attention_metadata.call_args.args[1] is count


@pytest.mark.parametrize(
    "dtype,page,phases,native",
    [
        (torch.float16, 128, [False, True], True),
        (torch.float32, 128, [False, True], False),
        (torch.float16, 96, [False, True], False),
        (torch.float16, 128, [True, True], False),
        (torch.float16, 128, [], False),
    ],
)
def test_native_eager_decode_and_prefill_tail(monkeypatch, dtype, page, phases, native):
    monkeypatch.setattr(qsa_sparse, "get_ascend_config", lambda: SimpleNamespace(enable_native_sparse_attention=True))
    n = 3
    positions = torch.tensor([4096, 2047, 2048])
    raw = SimpleNamespace(
        num_actual_tokens=n, num_decodes=1, logical_positions=positions, query_start_loc=torch.tensor([0, 1, n])
    )
    main = SimpleNamespace(
        slot_mapping=torch.arange(n), block_table=torch.tensor([[2], [5]]), qsa_310_is_prefilling=phases
    )
    compressed = SimpleNamespace(block_table=torch.tensor([[3], [9]]))
    x = torch.zeros(n, 1, 1, dtype=dtype)
    cache = x.new_zeros((6, page, 1, 1))
    monkeypatch.setattr(qsa_sparse, "_dense_request", lambda *args: None)
    monkeypatch.setattr(
        qsa_sparse,
        "_selected_tokens",
        lambda q, *args: (torch.zeros(len(q), 1, dtype=torch.long), torch.ones(len(q), 1, dtype=torch.bool)),
    )
    monkeypatch.setattr(qsa_sparse, "_update_indexer", lambda *args: (x, x))
    monkeypatch.setattr(qsa_sparse, "_write_slots", lambda *args: None)
    calls = []

    def select(query, cache, table, visible, length):
        calls.append((len(query), int(table[0]), int(visible[0]), length))
        return query

    def attention(query, key, value, table, groups, visible, scale, length):
        return torch.full_like(query, int(table[0]))

    module = SimpleNamespace(select_groups=select, native_attention=attention)
    monkeypatch.setitem(sys.modules, qsa_sparse.__package__ + ".qsa_native", module)
    output = torch.empty_like(x)
    qsa_sparse.eager_paged_qsa(
        SimpleNamespace(compress_ratio=4),
        x,
        positions,
        x,
        x,
        x,
        (cache, cache),
        output,
        main,
        raw,
        compressed,
        1 / 16,
        2048,
    )
    assert calls == ([(1, 3, 4097, 4097)] if native else [])
    assert output.flatten().tolist() == [2 if native else 0, 0, 0]


def test_short_native_eager_decode_uses_li_but_prefill_stays_dense(monkeypatch):
    monkeypatch.setattr(qsa_sparse, "get_ascend_config", lambda: SimpleNamespace(enable_native_sparse_attention=True))
    positions = torch.tensor([127, 127])
    raw = SimpleNamespace(
        num_actual_tokens=2, num_decodes=1, logical_positions=positions, query_start_loc=torch.tensor([0, 1, 2])
    )
    main = SimpleNamespace(
        qsa_310_is_prefilling=[False, True], slot_mapping=torch.tensor([127, 255]), block_table=torch.tensor([[0], [1]])
    )
    x = torch.zeros(2, 1, 1, dtype=torch.float16)
    cache = x.new_zeros((2, 128, 1, 1))
    monkeypatch.setattr(qsa_sparse, "_update_indexer", lambda *args: (x, cache))
    select = Mock(return_value=torch.zeros(1, 1, dtype=torch.int32))
    attention = Mock(return_value=torch.ones_like(x[:1]))
    monkeypatch.setitem(
        sys.modules,
        qsa_sparse.__package__ + ".qsa_native",
        SimpleNamespace(select_groups=select, native_attention=attention),
    )
    output = torch.empty_like(x)
    qsa_sparse.eager_paged_qsa(
        SimpleNamespace(compress_ratio=4), x, positions, x, x, x, (cache, cache), output, main, raw, main, 1 / 16, 2048
    )
    select.assert_called_once()
    attention.assert_called_once()
    assert select.call_args.args[-1] == 128
    assert output[:, 0, 0].tolist() == [1, 0]


@pytest.mark.parametrize("size", [1, 96, 127, 128, 129, 1023, 1024, 1025])
def test_gather_padding_never_uses_an_unmapped_row(size):
    rows = torch.arange(size, dtype=torch.long) + 123
    aligned, _ = batch_pages(rows, 1, 128)
    assert len(aligned) == ((size + 127) // 128) * 128
    torch.testing.assert_close(aligned[:size], rows)
    assert (aligned[size:] == rows[-1]).all()


@pytest.mark.parametrize("width", [4, 64, 96, 128, 160, 384])
@pytest.mark.parametrize("gap", [0, 3])
def test_graph_slot_stores_update_physical_pages(width, gap):
    backing = torch.full((4, width + gap, 1, 8), -1.0)
    cache = backing[:, :width]
    slots = torch.tensor([3 * width, 2 * width - 1, 0])
    rows = torch.arange(24, dtype=cache.dtype).reshape(3, 1, 8)
    expected = backing.clone()
    for slot, row in zip(slots.tolist(), rows, strict=True):
        expected[slot // width, slot % width] = row
    qsa_sparse._write_graph_slots(cache, slots, rows)
    torch.testing.assert_close(backing, expected, rtol=0, atol=0)


@pytest.mark.parametrize("ratio", [2, 4, 8])
@pytest.mark.parametrize("width", [4, 96, 384])
def test_native_slots_shared_only_within_layout(ratio, width):
    rows = torch.arange(2304).flip(0)
    for i in (0, 1, 2, 3, 4, 7, 8, 95, 96, 383, 384, 385, 3071, 3072, 9215):
        inputs = SparseDecodeInputs(torch.tensor([i]), torch.tensor([7]), rows, rows, rows)
        schedule = {}
        result = native_slots(inputs, ratio, width, schedule)
        assert native_slots(inputs, ratio, width, schedule) is result
        assert native_slots(inputs, ratio, width + 1, schedule) is not result
        start, history, done, slot, raw = result
        assert start.item() == i - ratio + 1
        assert history.tolist() == [7 * width + j % width for j in range(i - ratio + 1, i)]
        assert done.item() == ((i + 1) % ratio == 0)
        assert slot.item() == 2303 - min(i // ratio, 2303)
        assert raw.item() == 7 * width + i % width


def test_native_rope_mask_scope():
    sections = [11, 11, 10]
    with rope_schedule({}):
        masks = axis_masks(32, sections, "cpu")
        assert axis_masks(32, sections, "cpu") is masks
        for i, mask in enumerate(masks, 1):
            assert mask.tolist() == [j % 3 == i and j < 3 * sections[i] for j in range(32)] * 2
        with rope_schedule({}):
            assert axis_masks(32, sections, "cpu") is not masks
        assert axis_masks(32, sections, "cpu") is masks
    assert axis_masks(32, sections, "cpu") is not masks


@pytest.mark.parametrize("bs", [1, 3, 5, 8, 31, 32])
def test_native_batch_shapes_and_slots(monkeypatch, bs):
    ops = Mock()
    monkeypatch.setattr(torch.ops, "cann_ops_transformer", ops)
    lengths = torch.tensor([1, 4, 2049, 3072, 4095] * 7)[:bs]
    sched = NativeDecodeSchedule.allocate(4, 2, 9216, "cpu", bs)
    li, _, gb, _, counts = sched.prepare(lengths)
    assert li["cu_seqlens_q"].tolist() == gb["cu_seqlens_q"].tolist() == list(range(bs + 1))
    assert ops.lightning_indexer_metadata.call_args.kwargs["batch_size"] == bs
    assert counts.tolist() == [(lengths // 4).clamp_max(512).tolist()] * 2
    assert sched.sparse_shape.shape == (2, bs, 512)
    pages = torch.arange(bs) + 5
    rows = torch.arange(bs * 1024)
    _, hist, done, slot, raw = native_slots(SparseDecodeInputs(lengths - 1, pages, rows, rows, rows), 4, 96, {})
    assert torch.equal(slot, torch.arange(bs) * 1024 + (lengths - 1) // 4)
    assert torch.equal(raw, pages * 96 + (lengths - 1) % 96)
    assert torch.equal(done.flatten(), lengths % 4 == 0)
    assert torch.equal(hist.view(bs, 3), pages[:, None] * 96 + (lengths[:, None] - 4 + torch.arange(3)) % 96)
    src = torch.arange(bs * 129).view(bs, 129)
    gather, table = batch_pages(src.flatten(), bs, 128)
    assert table.tolist() == torch.arange(2 * bs).view(bs, 2).tolist()
    assert torch.equal(gather.view(bs, -1)[:, :129], src)
    assert torch.equal(gather.view(bs, -1)[:, 129:], src[:, -1:].expand(-1, 127))


def test_sparse_decode_batch_preserves_shard_order_and_reuses_maps():
    rows = tuple(SparseDecodeInputs(*(torch.tensor([i]) for _ in range(5))) for i in range(33))
    batch = SparseDecodeBatch(rows, use_native=True)
    first, first_schedule = batch.native_inputs(0, 32)
    last, last_schedule = batch.native_inputs(32, 33)
    assert first.positions.tolist() == list(range(32))
    assert last.positions.tolist() == [32]
    assert first_schedule is not last_schedule
    assert batch.native_inputs(0, 32)[0] is first
    assert batch.native_inputs(0, 32)[1] is first_schedule


def test_sparse_decode_maps_are_cached_by_full_span():
    rows = tuple(SparseDecodeInputs(*(torch.tensor([i]) for _ in range(5))) for i in range(3))
    batch = SparseDecodeBatch(rows, use_native=True)
    first, first_schedule = batch.native_inputs(0, 1)
    first_two, first_two_schedule = batch.native_inputs(0, 2)
    assert first.positions.tolist() == [0]
    assert first_two.positions.tolist() == [0, 1]
    assert first_schedule is not first_two_schedule
    assert batch.native_inputs(0, 1)[0] is first


@pytest.mark.parametrize("compact", [{"main_page_table": True}, {"group_page_size": 128}])
def test_torch_graph_rejects_page_tables_before_cache_access(compact):
    row = SparseDecodeInputs(*(torch.zeros(1, dtype=torch.long) for _ in range(5)), **compact)
    with pytest.raises(ValueError, match="native schedule"):
        qsa_sparse._graph_sparse_chunk(*([None] * 8), row, 1 / 16, 2048, None)
