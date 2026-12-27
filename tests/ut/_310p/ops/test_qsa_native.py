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
from vllm_ascend._310p.models.qwen4_exp.qsa_inputs import QSADecodeBatch, QSADecodeRow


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

    groups = torch.zeros(2, 1, 128, 128, dtype=torch.float16)
    indexer = SimpleNamespace(
        compressed_key_cache=SimpleNamespace(kv_cache=groups),
        raw_key_cache=SimpleNamespace(key_cache=torch.zeros_like(groups), rope_position_cache=None),
    )
    zero = torch.tensor([0])
    inputs = QSADecodeRow(zero, zero, zero, torch.arange(512), torch.arange(128))
    schedule = Mock()
    monkeypatch.setattr(NativeDecodeSchedule, "allocate", Mock(return_value=schedule))
    q = torch.zeros(1, 1, 256, dtype=torch.float16)
    cache = (torch.zeros(4, 128, 1, 256, dtype=torch.float16), torch.zeros(4, 128, 1, 256, dtype=torch.float16))
    schedule.run_layer.return_value = None, q
    native_decode(
        indexer,
        inputs,
        {},
        torch.zeros(1, 4, 128, dtype=torch.float16),
        torch.zeros(1, 1, 128, dtype=torch.float16),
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
    n = 3
    positions = torch.tensor([4096, 2047, 2048])
    raw = SimpleNamespace(
        num_actual_tokens=n, num_decodes=1, logical_positions=positions, query_start_loc=torch.tensor([0, 1, n])
    )
    main = SimpleNamespace(
        qsa_310_allow_native_decode=True,
        slot_mapping=torch.arange(n),
        block_table=torch.tensor([[2], [5]]),
        qsa_310_is_prefilling=phases,
    )
    compressed = SimpleNamespace(block_table=torch.tensor([[3], [9]]))
    x = torch.zeros(n, 1, 256, dtype=dtype)
    cache = x.new_zeros((6, page, 1, 256))
    monkeypatch.setattr(qsa_sparse, "_dense_request", lambda *args: None)
    monkeypatch.setattr(
        qsa_sparse,
        "_selected_tokens",
        lambda q, *args: (torch.zeros(len(q), 1, dtype=torch.long), torch.ones(len(q), 1, dtype=torch.bool)),
    )
    monkeypatch.setattr(qsa_sparse, "_update_indexer", lambda *args: (x.new_zeros(n, 4, 128), x))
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
    assert output[:, 0, 0].tolist() == [2 if native else 0, 0, 0]


@pytest.mark.parametrize("budget,ratio", [(2048, 4), (1024, 4), (4096, 4), (2048, 2)])
def test_short_native_eager_decode_uses_li_but_prefill_stays_dense(monkeypatch, budget, ratio):
    positions = torch.tensor([127, 127])
    raw = SimpleNamespace(
        num_actual_tokens=2, num_decodes=1, logical_positions=positions, query_start_loc=torch.tensor([0, 1, 2])
    )
    main = SimpleNamespace(
        qsa_310_allow_native_decode=True,
        qsa_310_is_prefilling=[False, True],
        slot_mapping=torch.tensor([127, 255]),
        block_table=torch.tensor([[0], [1]]),
    )
    x = torch.zeros(2, 1, 256, dtype=torch.float16)
    cache = x.new_zeros((2, 128, 1, 256))
    monkeypatch.setattr(qsa_sparse, "_update_indexer", lambda *args: (x.new_zeros(2, 4, 128), cache))
    select = Mock(return_value=torch.zeros(1, 1, dtype=torch.int32))
    attention = Mock(return_value=torch.ones_like(x[:1]))
    monkeypatch.setitem(
        sys.modules,
        qsa_sparse.__package__ + ".qsa_native",
        SimpleNamespace(select_groups=select, native_attention=attention),
    )
    output = torch.empty_like(x)
    qsa_sparse.eager_paged_qsa(
        SimpleNamespace(compress_ratio=ratio),
        x,
        positions,
        x,
        x,
        x,
        (cache, cache),
        output,
        main,
        raw,
        main,
        1 / 16,
        budget,
    )
    if (budget, ratio) != (2048, 4):
        select.assert_not_called()
        attention.assert_not_called()
        assert not output.any()
        return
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
    for i in (0, 1, 2, 3, 4, 95, 96, 383, 384, 9215, 65536):
        inputs = QSADecodeRow(torch.tensor([i]), torch.tensor([7]), rows, rows, rows)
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


def test_interleaved_rope_reuse_is_scoped_to_capture(monkeypatch):
    from vllm_ascend._310p.models.qwen4_exp import rope
    from vllm_ascend.models.qwen4_exp import qsa

    ctx = SimpleNamespace()
    monkeypatch.setattr(qsa, "use_qwen4_compatibility_backend", lambda: True)
    monkeypatch.setattr(qsa, "is_forward_context_available", lambda: True)
    monkeypatch.setattr(qsa, "get_forward_context", lambda: ctx)
    monkeypatch.setattr(torch.npu, "is_current_stream_capturing", lambda: False)
    table = torch.arange(32, dtype=torch.float32).reshape(4, 8)
    rotary = SimpleNamespace(
        mrope_section=[2, 1, 1],
        mrope_interleaved=True,
        rotary_dim=8,
        is_neox_style=True,
        _match_cos_sin_cache_dtype=lambda _: table,
    )
    positions = torch.tensor([[0, 1], [1, 2], [2, 3]])
    x = torch.randn(2, 2, 8)
    expected = qsa.apply_qsa_rope(rotary, positions, x)
    assert not vars(ctx)
    merge = Mock(wraps=rope.merge_interleaved_mrope)
    monkeypatch.setattr(rope, "merge_interleaved_mrope", merge)
    monkeypatch.setattr(torch.npu, "is_current_stream_capturing", lambda: True)
    for pos in (positions, positions.view_as(positions)):
        torch.testing.assert_close(qsa.apply_qsa_rope(rotary, pos, x), expected)
    assert merge.call_count == 1
    qsa.apply_qsa_rope(rotary, positions.clone(), x)
    rotary.mrope_section = [1, 2, 1]
    qsa.apply_qsa_rope(rotary, positions, x)
    table = table.clone()
    qsa.apply_qsa_rope(rotary, positions, x)
    assert merge.call_count == 4
    ctx = SimpleNamespace()
    qsa.apply_qsa_rope(rotary, positions, x)
    assert merge.call_count == 5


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
    _, hist, done, slot, raw = native_slots(QSADecodeRow(lengths - 1, pages, rows, rows, rows), 4, 96, {})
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
    rows = tuple(QSADecodeRow(*(torch.tensor([i]) for _ in range(5))) for i in range(33))
    batch = QSADecodeBatch(rows, use_native=True)
    first, first_schedule = batch.native_inputs(0, 32)
    last, last_schedule = batch.native_inputs(32, 33)
    assert first.positions.tolist() == list(range(32))
    assert last.positions.tolist() == [32]
    assert first_schedule is not last_schedule
    assert batch.native_inputs(0, 1)[0].positions.tolist() == [0]
    assert batch.native_inputs(0, 32)[0] is first
    assert batch.native_inputs(0, 32)[1] is first_schedule


@pytest.mark.parametrize("compact", [{"main_page_table": True}, {"group_page_size": 128}])
def test_torch_graph_rejects_page_tables_before_cache_access(compact):
    row = QSADecodeRow(*(torch.zeros(1, dtype=torch.long) for _ in range(5)), **compact)
    with pytest.raises(ValueError, match="native schedule"):
        qsa_sparse._graph_sparse_chunk(*([None] * 8), row, 1 / 16, 2048, None)


@pytest.mark.parametrize("ratio", [1, 2, 3, 4, 5])
def test_gbsa_page_expansion_preserves_local_zero_and_padding(ratio):
    table = torch.tensor([[2, 0, -1, 7]])
    expected = [b * ratio + i if b >= 0 else -1 for b in table[0].tolist() for i in range(ratio)]
    result = split_page_table(table, ratio)
    assert result.is_contiguous()
    torch.testing.assert_close(result, torch.tensor([expected], dtype=torch.int32))


def test_qsa_mapping_uses_live_boundaries_and_preserves_padding(monkeypatch):
    from vllm_ascend._310p.models.qwen4_exp import qsa_metadata

    common = SimpleNamespace(
        query_start_loc_cpu=torch.tensor([0, 2, 3, 4]),
        query_start_loc=torch.tensor([0, 1, 1, 4]),
        num_actual_tokens=6,
        _token_to_req_indices_cache=None,
    )
    buf = torch.full((7,), -1, dtype=torch.int32)
    monkeypatch.setattr(
        qsa_metadata.qsa_indexer, "_build_qsa_metadata_torch", lambda c, b: c._token_to_req_indices_cache
    )
    result = qsa_metadata.build_qsa_metadata(common, buf)
    assert result.tolist() == [0, 2, 2, 2, 0, 0]
    assert buf[-1].item() == -1
    assert qsa_metadata.build_qsa_metadata(common, buf.clone()) is result


def test_torch_qsa_writes_through_gapped_pages():
    from vllm_ascend._310p.models.qwen4_exp.qsa_inputs import TorchKVSelection

    storage = torch.zeros(2, 2, 3, 1, 4)
    cache = tuple(t[:, :2] for t in storage)
    q = torch.ones(1, 1, 4)
    out = torch.empty_like(q)
    inputs = TorchKVSelection(torch.tensor([2]), torch.tensor([[2]]), torch.tensor([[True]]))
    qsa_sparse._torch_paged_attention(q, q, q * 2, cache, out, inputs, 0.5)
    torch.testing.assert_close(out, q * 2)
    torch.testing.assert_close(storage[0, 1, :1], q)
    torch.testing.assert_close(storage[1, 1, :1], out)
    assert not storage[:, :, 2].any()


def test_visible_group_expansion_handles_partial_and_empty_groups():
    positions = torch.tensor([0, 2, 3, 4, 7, 9])
    best = torch.tensor([[0, 1]]).expand(len(positions), -1)
    tokens, valid = qsa_sparse._expand_visible_groups(best, positions, (positions + 1) // 4, 4)
    for row, pos in enumerate(positions.tolist()):
        assert tokens[row, valid[row]].tolist() == list(range(pos + 1))


@pytest.mark.parametrize("pos", [2, 3, 4, 7])
def test_ring_history_only_used_on_completed_groups(pos):
    raw = torch.full((2, 5, 1, 2), float("nan"))
    rope = torch.full((2, 5, 1, 3), -999, dtype=torch.long)
    groups = torch.full((2, 3, 1, 2), 11.0)
    complete = pos % 4 == 3
    if complete:
        raw[1, :3] = 2
        rope[1, 0, 0] = torch.tensor([2, 4, 6])
    token = torch.full((1, 1, 2), 6.0)
    normalize = Mock(side_effect=lambda pooled, anchor: pooled)
    idx = SimpleNamespace(
        compress_ratio=4,
        project_qk=lambda *_: (token, token),
        normalize_compressed_keys=normalize,
        raw_key_cache=SimpleNamespace(key_cache=raw[:, :4], rope_position_cache=rope[:, :4]),
        compressed_key_cache=SimpleNamespace(kv_cache=groups[:, :2]),
    )
    row = QSADecodeRow(
        torch.tensor([pos]), torch.tensor([1]), torch.tensor([pos]), torch.arange(8), torch.tensor([2, 3])
    )
    cache = (torch.zeros(2, 4, 1, 2), torch.zeros(2, 4, 1, 2))
    axes = torch.tensor([[1], [3], [5]])
    qsa_sparse._graph_sparse_chunk(
        idx, token, axes, token, token, token, cache, torch.empty_like(token), row, 1.0, 8, None
    )
    pooled, anchor = normalize.call_args.args
    assert torch.isfinite(pooled).all()
    assert anchor.tolist() == ([[2, 4, 6]] if complete else [[1, 3, 5]])
    assert (groups[1, pos // 4] == (3 if complete else 11)).all()
    assert (raw[1, pos % 4] == 6).all() and rope[1, pos % 4, 0].tolist() == [1, 3, 5]
    assert torch.isnan(raw[:, 4]).all() and (groups[:, 2] == 11).all()


@pytest.mark.parametrize("heads,scale,capacity", [(3, 1 / 16, 512), (4, 0.2, 512), (4, 1 / 16, 65538)])
def test_native_invalid_abi_preserves_all_caches(monkeypatch, heads, scale, capacity):
    monkeypatch.setitem(sys.modules, "cann_ops_transformer_qwen4_transformer", Mock())
    from vllm_ascend._310p.models.qwen4_exp.qsa_native import native_decode

    raw = torch.zeros(1, 4, 1, 128)
    groups = torch.zeros(1, 128, 1, 128)
    idx = SimpleNamespace(
        raw_key_cache=SimpleNamespace(key_cache=raw, rope_position_cache=None),
        compressed_key_cache=SimpleNamespace(kv_cache=groups),
    )
    z = torch.tensor([0])
    row = QSADecodeRow(z, z, z, torch.arange(512), torch.arange(128), context_capacity=capacity)
    q = torch.ones(1, 1, 256, dtype=torch.float16)
    k = torch.zeros(4, 128, 1, 256, dtype=torch.float16)
    v = torch.zeros_like(k)
    token = torch.ones(1, 1, 128)
    with pytest.raises(ValueError, match="four index heads"):
        native_decode(
            idx,
            row,
            {},
            torch.ones(1, heads, 128, dtype=torch.float16),
            token,
            None,
            z,
            q,
            q,
            q,
            (k, v),
            q,
            scale,
            group_update=(z, token),
        )
    assert not any(t.any() for t in (raw, groups, k, v))


def test_shared_prefill_layout_is_lazy_and_refreshed(monkeypatch):
    raw = SimpleNamespace(
        num_actual_tokens=3,
        logical_positions=torch.tensor([0, 1, 0, -1]),
        query_start_loc=torch.tensor([0, 2, 2, 3, 4]),
        qsa_310_host_layout=None,
    )
    main = SimpleNamespace(slot_mapping=torch.tensor([2, 3, 4]), block_table=torch.tensor([[1], [0], [2], [0]]))
    x = torch.zeros(3, 1, 1)
    v = torch.tensor([2.0, 4.0, 6.0]).view_as(x)
    out = torch.empty_like(x)
    cache = (torch.zeros(3, 2, 1, 1), torch.zeros(3, 2, 1, 1))
    read = Mock(wraps=qsa_sparse._host_layout)
    monkeypatch.setattr(qsa_sparse, "_host_layout", read)
    for _ in range(2):
        qsa_sparse.eager_paged_qsa(None, None, None, x, x, v, cache, out, main, raw, None, 1.0, 2)
        assert out.flatten().tolist() == [2.0, 3.0, 6.0]
    assert read.call_count == 1
    raw.qsa_310_host_layout = None
    raw.logical_positions[1] = 0
    qsa_sparse.eager_paged_qsa(None, None, None, x, x, v, cache, out, main, raw, None, 1.0, 2)
    assert read.call_count == 2
    assert out.flatten().tolist() == [2.0, 2.0, 6.0]


@pytest.mark.parametrize("union", [False, True])
@pytest.mark.parametrize("heads", [1, 2])
def test_native_prefill_suffix_contract(monkeypatch, union, heads):
    from vllm_ascend._310p.models.qwen4_exp import qsa_native

    ops = Mock()
    monkeypatch.setattr(torch.ops, "cann_ops_transformer", ops)
    q = torch.zeros(17, 4, 256, dtype=torch.float16)
    cache = q.new_zeros(9, 384, heads, 256)
    visible = torch.arange(3059, 3076)
    ids = torch.arange(512).expand(17, -1)
    mask = torch.full((1, 3, 512 * 4), 42, dtype=torch.int32)

    def convert_tile(
        indices,
        counts,
        *,
        max_q_seqlen,
        max_kv_seqlen,
        block_shape,
        union_size,
        mask_type,
        is_input_idx_sorted,
        residual_block_mode,
    ):
        assert indices.shape == (1, 17, 512) and counts.tolist() == [[512] * 17]
        assert (max_q_seqlen, max_kv_seqlen, block_shape, union_size) == (17, 3075, (1, 4), 8)
        assert (mask_type, is_input_idx_sorted, residual_block_mode) == (1, False, 1)
        return indices[:, :3], counts[:, :3], mask

    convert = Mock(side_effect=convert_tile)
    monkeypatch.setattr(qsa_native, "union_op", lambda: convert)
    ops.generic_block_sparse_attention.return_value = (q, None)
    out = qsa_native.native_attention(q, cache, cache, torch.arange(9), ids, visible, 1 / 16, 3075, union=union)
    assert out is q
    for op in (ops.generic_block_sparse_attention_metadata, ops.generic_block_sparse_attention):
        args, kwargs = op.call_args
        assert args[5] == ([8, 4] if union else [1, 4])
        assert kwargs["mask_mode"] == (3 if union else 1)
        assert kwargs["residual_block_mode"] == (0 if union else 1)
        assert kwargs["cu_seqlens_q"].tolist() == [0, 17]
        assert kwargs["seqused_kv"].tolist() == [3075]
    args, kwargs = ops.generic_block_sparse_attention.call_args
    assert args[3].shape == (heads, 3 if union else 17, 512)
    assert args[4].shape == args[3].shape[:2]
    if union:
        convert.assert_called_once()
        torch.testing.assert_close(kwargs["attn_mask"], mask.expand(heads, -1, -1))
    else:
        assert kwargs["attn_mask"] is None
        convert.assert_not_called()


def test_optional_bindings_use_registered_ops_or_fall_back(monkeypatch):
    from vllm_ascend._310p.models.qwen4_exp import native_ops

    ops = SimpleNamespace(text_gated_residual=Mock())
    monkeypatch.setattr(torch.ops, "cann_ops_transformer", ops)
    monkeypatch.delitem(sys.modules, "cann_ops_transformer_qwen4_transformer", raising=False)
    load = Mock(return_value=None)
    monkeypatch.setattr(native_ops, "_optional_binding", load)
    probe = native_ops.transformer_ops
    assert probe(hc=True)
    load.assert_not_called()
    assert not probe()
    ops.lightning_indexer = ops.generic_block_sparse_attention = Mock()
    ops.lightning_indexer_metadata = Mock()
    assert not probe()
    ops.generic_block_sparse_attention_metadata = Mock()
    assert probe()


@pytest.mark.parametrize("union", [True, False])
def test_prefill_tiles_use_local_suffix_length(monkeypatch, union):
    from vllm_ascend._310p.models.qwen4_exp import qsa_native

    monkeypatch.setattr(qsa_sparse, "transformer_ops", lambda: True)
    monkeypatch.setattr(qsa_sparse, "union_op", lambda: torch.cat if union else None)
    x = torch.zeros(1026, 1, 256, dtype=torch.float16)
    cache = x.new_zeros(26, 128, 1, 256)
    iq = x.new_empty(1026, 4, 128)
    positions = torch.arange(2047, 3073)
    raw = SimpleNamespace(
        num_actual_tokens=len(x), logical_positions=positions, query_start_loc=torch.tensor([0, len(x)])
    )
    main = SimpleNamespace(
        qsa_310_is_prefilling=[True],
        qsa_310_allow_prefill=True,
        slot_mapping=positions,
        block_table=torch.arange(26)[None],
    )
    groups = x.new_empty(9, 96, 1, 128)
    monkeypatch.setattr(qsa_sparse, "_update_indexer", lambda *args: (iq, groups))
    select = Mock()
    attention = Mock(side_effect=lambda q, *args, **kwargs: torch.ones_like(q))
    monkeypatch.setattr(qsa_native, "select_groups", select)
    monkeypatch.setattr(qsa_native, "native_attention", attention)
    out = torch.empty_like(x)
    qsa_sparse.eager_paged_qsa(
        SimpleNamespace(compress_ratio=4), x, positions, x, x, x, (cache, cache), out, main, raw, main, 1 / 16, 2048
    )
    assert select.call_args_list[0].args[1] is select.call_args_list[1].args[1]
    assert select.call_args_list[0].args[1].shape == (6, 128, 1, 128)
    assert [(len(call.args[0]), call.args[-1]) for call in select.call_args_list] == [(1024, 3072), (1, 3073)]
    assert [call.kwargs.get("union", False) for call in attention.call_args_list] == [union, False]
    assert not out[0].any() and out[1:].eq(1).all()


def test_repacked_group_pages_have_private_tails():
    from vllm_ascend._310p.models.qwen4_exp.qsa_native import expand_group_pages

    rows = expand_group_pages(torch.tensor([[3, 2], [5, 4]]), torch.tensor([391, 3]), 769, 96)
    assert rows.shape == (2, 192)
    assert rows[0, 95:99].tolist() == [383, 192, 193, 193]
    assert rows[1].eq(480).all()


def test_hc_preserves_inactive_rows():
    from vllm_ascend.models.qwen4_exp.ops import hc_combine_final

    x = torch.arange(12, dtype=torch.float16).view(3, 4)
    block = torch.ones(1, 2)
    for gate in (None, torch.ones(1, 2), torch.ones(3, 2)):
        out = hc_combine_final(x, block, gate, 2)
        torch.testing.assert_close(out[0], x[0] + 1)
        torch.testing.assert_close(out[1:], x[1:])
    with pytest.raises(ValueError, match="active residual"):
        hc_combine_final(x, block, torch.ones(2, 2), 2)


def test_ple_eager_lookup_keeps_ids_on_host():
    from vllm_ascend._310p.models.qwen4_exp.ple import Ascend310PNGramEmbedding
    from vllm_ascend._310p.models.qwen4_exp.ple_embedding import Ascend310PPLEHostEmbedding

    embedding = Mock(spec=Ascend310PPLEHostEmbedding)
    embedding.use_310p_graph_rows = False
    embedding.etp_data_parallel_size = 1
    embedding.reduce_results = True
    embedding.lookup_host_rows.return_value = torch.ones(2, 1, 4)
    embedding._reduce_etp_embeddings.return_value = torch.full((2, 1, 4), 2.0)
    layer = SimpleNamespace(
        ngram_embedding=embedding,
        use_sequence_parallel=False,
        hash_constants_cpu=(torch.tensor([1, 2]), torch.tensor([17]), torch.tensor([3])),
        eos_token_id=0,
        heads_per_ngram=1,
    )
    out = Ascend310PNGramEmbedding.forward(layer, torch.tensor([4, 7]), torch.tensor([0, 2]), torch.tensor([[2]]))
    ids = embedding.lookup_host_rows.call_args.args[0]
    assert ids.device.type == "cpu" and ids.tolist() == [[3], [18]]
    assert out.shape == (2, 4) and out.eq(2).all()


def test_mrope_requires_cached_axes():
    indexer = SimpleNamespace(
        raw_key_cache=SimpleNamespace(rope_position_cache=None), rotary_emb=SimpleNamespace(mrope_section=[11, 11, 10])
    )
    with pytest.raises(ValueError, match="three-axis"):
        qsa_sparse._rope_cache(indexer)
    indexer.rotary_emb.mrope_section = None
    assert qsa_sparse._rope_cache(indexer) is None


def test_native_packages_support_standard_and_experimental(monkeypatch):
    from vllm_ascend._310p.models.qwen4_exp import native_ops

    monkeypatch.setattr(torch.ops, "cann_ops_nn", SimpleNamespace())
    standard = SimpleNamespace(union_sparse_gen=torch.cat)
    load = native_ops._optional_binding
    monkeypatch.setitem(sys.modules, "cann_ops_nn", standard)
    monkeypatch.delitem(sys.modules, "cann_ops_nn_qwen4_nn", raising=False)
    assert load("nn") is standard
    vendor = SimpleNamespace(union_sparse_gen=torch.stack)
    monkeypatch.setitem(sys.modules, "cann_ops_nn_qwen4_nn", vendor)
    assert load("nn") is vendor
    monkeypatch.delitem(sys.modules, "cann_ops_nn_qwen4_nn")
    monkeypatch.delitem(sys.modules, "cann_ops_nn")
    monkeypatch.delenv("ASCEND_CUSTOM_OPP_PATH", raising=False)
    install = Mock(return_value=standard)
    monkeypatch.setattr(native_ops, "import_module", install)
    assert load("nn") is None
    install.assert_not_called()
    monkeypatch.setenv("ASCEND_CUSTOM_OPP_PATH", "/test/vendors/qwen4_nn_nn/")
    assert load("nn") is standard
    install.assert_called_once_with("cann_ops_nn_qwen4_nn")
    install.side_effect = ModuleNotFoundError(name="missing_dependency")
    assert load("nn") is None


def test_union_can_extend_incomplete_standard_binding(monkeypatch):
    from vllm_ascend._310p.models.qwen4_exp import native_ops

    monkeypatch.setitem(sys.modules, "cann_ops_nn", SimpleNamespace())
    monkeypatch.delitem(sys.modules, "cann_ops_nn_qwen4_nn", raising=False)
    monkeypatch.setenv("ASCEND_CUSTOM_OPP_PATH", "/test/vendors/qwen4_nn_nn")
    ops = SimpleNamespace(union_sparse_gen_launch=Mock())
    monkeypatch.setattr(torch.ops, "cann_ops_nn", ops)
    install = Mock(return_value=SimpleNamespace(union_sparse_gen=torch.cat))
    monkeypatch.setattr(native_ops, "import_module", install)
    assert native_ops.union_op() is None
    install.assert_not_called()
    del ops.union_sparse_gen_launch
    assert native_ops.union_op() is torch.cat
    install.assert_called_once_with("cann_ops_nn_qwen4_nn")


def test_torch_batch_keeps_gqa_masks_per_request():
    from vllm_ascend._310p.models.qwen4_exp.qsa_inputs import TorchKVSelection

    x = torch.randn(3, 4, 8)
    kv = torch.randn(3, 2, 8)
    cache = tuple(torch.randn(3, 4, 2, 8) for _ in range(2))
    selection = TorchKVSelection(
        torch.tensor([1, 5, 9]),
        torch.arange(12).view(3, 4),
        torch.arange(4)[None, :] <= torch.tensor([1, 2, 3])[:, None],
    )
    out = torch.empty_like(x)
    qsa_sparse._torch_paged_attention(x, kv, kv, cache, out, selection, 0.5)
    for row in range(3):
        for head in range(4):
            keys, values = (t[row, : row + 2, head // 2] for t in cache)
            ref = (x[row, head] * 0.5 @ keys.T).softmax(-1) @ values
            torch.testing.assert_close(out[row, head], ref)


@pytest.mark.parametrize("count", [1, 3, 4, 11, 24, 171])
def test_repacked_pages_preserve_request_boundaries(count):
    from vllm_ascend._310p.models.qwen4_exp.qsa_native import repacked_page_map

    pages = torch.arange(3 * count).view(3, count).flip(1)
    capacity = min(count * 384, 65537)
    gather, table = repacked_page_map(pages, 96, capacity)
    stride = ((count + 3) // 4) * 3
    assert table.shape == (3, (capacity // 4 + 127) // 128)
    assert table.shape[1] <= 128
    packed = gather.view(3, -1)
    torch.testing.assert_close(packed[:, :count], pages)
    assert (packed[:, count:] == pages[:, -1:]).all()
    assert torch.equal(table, torch.arange(3 * stride).view(3, -1)[:, : table.shape[1]])


def test_fp16_config_does_not_change_runtime_dtype():
    from vllm_ascend._310p.models.qwen4_exp.qsa import fp16_construction_config, restore_fp16_cache_dtypes

    cfg = SimpleNamespace(model_config=SimpleNamespace(dtype=torch.float16))
    construction = fp16_construction_config(cfg)
    assert construction.model_config.dtype == torch.bfloat16
    assert cfg.model_config.dtype == torch.float16
    indexer = SimpleNamespace(raw_key_cache=SimpleNamespace(), compressed_key_cache=SimpleNamespace())
    layer = SimpleNamespace(_needs_indexer_cache=True, indexer=indexer)
    restore_fp16_cache_dtypes(layer)
    assert layer.kv_cache_torch_dtype == indexer.indexer_dtype == torch.float16
    assert indexer.raw_key_cache.dtype == indexer.compressed_key_cache.dtype == torch.float16


@pytest.mark.parametrize("rows", [1023, 1024, 1025])
def test_native_tile_repacking_and_causal_prefix(monkeypatch, rows):
    ops = Mock()
    monkeypatch.setattr(torch.ops, "cann_ops_transformer", ops)
    ops.lightning_indexer.side_effect = lambda q, *a, **kw: (torch.zeros(len(q), 1, 512, dtype=torch.int32), None)
    ops.generic_block_sparse_attention.side_effect = lambda q, *a, **kw: (q, None)
    query = torch.ones(rows, 4, 256, dtype=torch.float16)
    cache = query.new_empty(10, 384, 1, 256)
    index = query.new_empty(rows, 4, 128)
    groups = query.new_empty(10, 96, 1, 128)
    logical = list(range(2048, 2048 + rows))
    raw = SimpleNamespace(logical_positions=torch.tensor(logical))
    main = SimpleNamespace(block_table=torch.arange(10)[None])
    output = torch.empty_like(query)
    qsa_sparse._native_suffix(
        query, (cache, cache), output, main, raw, main, index, groups, 0, 0, rows, logical, 1 / 16, "standard"
    )
    torch.testing.assert_close(output, query)
    calls = ops.lightning_indexer.call_args_list
    assert len(calls) == (rows + 1023) // 1024
    assert len({call.args[1].data_ptr() for call in calls}) == 1
    for i, call in enumerate(calls):
        end = 2048 + min((i + 1) * 1024, rows)
        assert call.kwargs["seqused_k"].item() == end // 4
        assert call.kwargs["cmp_residual_k"].item() == end % 4
        assert call.kwargs["block_table"].numel() == (end // 4 + 127) // 128


@pytest.mark.parametrize(
    "budget,ratio,expected", [(2048, 4, True), (1024, 4, False), (4096, 4, False), (2048, 2, False)]
)
def test_native_decode_budget(monkeypatch, budget, ratio, expected):
    from vllm.config.compilation import CUDAGraphMode

    from vllm_ascend._310p.models.qwen4_exp.qsa import use_native_qsa

    monkeypatch.setattr("vllm_ascend._310p.models.qwen4_exp.qsa.transformer_ops", lambda: True)
    cfg = SimpleNamespace(
        model_config=SimpleNamespace(
            dtype=torch.float16,
            hf_text_config=SimpleNamespace(indexer_budget=budget, indexer_compress_ratio=ratio),
            max_model_len=8192,
            enforce_eager=False,
        ),
        speculative_config=None,
        compilation_config=SimpleNamespace(cudagraph_mode=CUDAGraphMode.FULL_DECODE_ONLY),
    )
    layer = SimpleNamespace(num_heads=16, num_kv_heads=1, head_dim=256, impl=SimpleNamespace(scale=1 / 16))
    assert use_native_qsa(cfg, [layer]) is expected
    layer.num_heads = 17
    assert not use_native_qsa(cfg, [layer])
    layer.num_heads, layer.impl.scale = 8, 0.2
    assert not use_native_qsa(cfg, [layer])
    cfg.speculative_config = SimpleNamespace(method="mtp")
    assert not use_native_qsa(cfg)
    cfg.speculative_config = None
    cfg.model_config.hf_text_config.indexer_n_heads = 8
    assert not use_native_qsa(cfg)


@pytest.mark.parametrize("name", ["layer_multipliers", "ngram_heads_vocab_sizes", "ngram_heads_offsets"])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32, torch.bool])
def test_ple_rejects_corrupt_constants(name, dtype):
    from vllm_ascend._310p.models.qwen4_exp.ple import Ascend310PNGramEmbedding

    layer = Ascend310PNGramEmbedding.__new__(Ascend310PNGramEmbedding)
    torch.nn.Module.__init__(layer)
    layer.ngram_embedding = SimpleNamespace(embedding_method=None)
    for key in layer._hash_buffers:
        layer.register_buffer(key, torch.tensor([65537]))
    bad = torch.tensor([65537], dtype=dtype)
    with pytest.raises(ValueError, match=name):
        layer.load_weights(iter([(name, bad)]))
    parent = torch.nn.Module()
    parent.add_module("ple", layer)
    with pytest.raises(ValueError, match=name):
        parent.load_state_dict({"ple." + name: bad}, strict=False)
    assert getattr(layer, name).item() == 65537
    valid = 0 if name == "ngram_heads_offsets" else 65539
    layer.load_weights(iter([(name, torch.tensor([valid], dtype=torch.int32))]))
    assert getattr(layer, name).item() == valid


@pytest.mark.parametrize(
    "name,values",
    [
        ("layer_multipliers", [23703573157769, 20109073645365, 8052911324071]),
        ("ngram_heads_vocab_sizes", [1, 0]),
        ("ngram_heads_offsets", [0, 9, 9]),
    ],
)
def test_ple_rejects_invalid_integer_metadata(name, values):
    from vllm_ascend._310p.models.qwen4_exp.ple import Ascend310PNGramEmbedding

    value = torch.tensor(values).bfloat16().long()
    with pytest.raises(ValueError, match=name):
        Ascend310PNGramEmbedding._validate_hash_buffer(name, value)


@pytest.mark.parametrize("state_dict", [False, True])
def test_streamed_hash_layout_and_reload(state_dict):
    from vllm_ascend._310p.models.qwen4_exp.ple import Ascend310PNGramEmbedding

    layer = Ascend310PNGramEmbedding.__new__(Ascend310PNGramEmbedding)
    torch.nn.Module.__init__(layer)
    layer.ngram_embedding = SimpleNamespace(embedding_method=None, _cpu_checkpoint=SimpleNamespace(rows=12))
    layer.heads_per_ngram = 2
    for name in layer._hash_buffers:
        layer.register_buffer(name, torch.zeros(2, dtype=torch.long))

    def load(name, values):
        weights = {name: torch.tensor(values)}
        if state_dict:
            layer.load_state_dict(weights, strict=False)
        else:
            layer.load_weights(weights.items())

    load("ngram_heads_vocab_sizes", [5, 7])
    load("layer_multipliers", [3, 7])
    with pytest.raises(ValueError, match="interval"):
        load("ngram_heads_offsets", [0, 4])
    load("ngram_heads_offsets", [0, 5])
    original = layer.hash_constants_cpu
    load("layer_multipliers", [7, 9])
    assert original[0].tolist() == [3, 7]
    assert layer.hash_constants_cpu[0].tolist() == [7, 9]
    assert layer.hash_constants_cpu[2].tolist() == [0, 5]
    with pytest.raises(ValueError, match="interval"):
        load("ngram_heads_vocab_sizes", [5, 8])
