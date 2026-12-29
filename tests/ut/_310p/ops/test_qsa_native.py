# SPDX-License-Identifier: Apache-2.0
"""CPU contracts for the 310P Qwen4 native schedule."""

import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from vllm_ascend._310p.models.qwen4_exp import qsa_metadata, qsa_native, qsa_sparse, rope
from vllm_ascend._310p.models.qwen4_exp.native_decode_schedule import (
    NativeDecodeSchedule,
    split_page_table,
)
from vllm_ascend._310p.models.qwen4_exp.native_qsa_prepare import axis_masks, native_slots, rope_schedule
from vllm_ascend._310p.models.qwen4_exp.ple import Ascend310PNGramEmbedding
from vllm_ascend._310p.models.qwen4_exp.ple_embedding import Ascend310PPLEHostEmbedding
from vllm_ascend._310p.models.qwen4_exp.qsa_inputs import QSADecodeBatch, QSADecodeRow, TorchKVSelection
from vllm_ascend._310p.models.qwen4_exp.qsa_native import native_decode
from vllm_ascend.ops import gbsa


@pytest.fixture
def cann_ops(monkeypatch):
    ops = Mock()
    monkeypatch.setattr(qsa_native, "is_available", lambda: True)
    monkeypatch.setattr(qsa_native, "_union_op", qsa_native._union_op.__wrapped__)
    monkeypatch.setitem(sys.modules, "cann_ops_nn", ops)
    monkeypatch.setattr(torch.ops, "cann_ops_transformer", ops)
    monkeypatch.setattr(gbsa, "generic_block_sparse_attention_metadata", ops.generic_block_sparse_attention_metadata)
    monkeypatch.setattr(gbsa, "generic_block_sparse_attention", ops.generic_block_sparse_attention)
    return ops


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
        qsa_sparse.variable_paged_qsa(*args, 1)
    assert not cache[1].any()
    qsa_sparse.variable_paged_qsa(*args, 2)
    torch.testing.assert_close(out.flatten(), torch.tensor([2.0, 3.0, 9.0, 0.0]))
    torch.testing.assert_close(cache[1].flatten(), torch.tensor([9.0, 0.0, 2.0, 4.0, 0.0, 0.0]))

    # Enabling indexer history must not change the dense prefix or read padding.
    update = Mock(return_value=(q, cache[0]))
    monkeypatch.setattr(qsa_sparse, "_update_indexer", update)
    qsa_sparse.variable_paged_qsa(None, q, raw.logical_positions, q, q, v, cache, out, main, raw, main, 1.0, 2)
    assert [r[:3] for r in update.call_args.args[-2]] == [(0, 0, 2), (2, 2, 3)]
    torch.testing.assert_close(out.flatten(), torch.tensor([2.0, 3.0, 9.0, 0.0]))


def _run_native_decode(groups, *, scale=1 / 16):
    raw = groups.new_zeros(1, 4, 1, 128)
    idx = SimpleNamespace(
        raw_key_cache=SimpleNamespace(key_cache=raw, rope_position_cache=None),
        compressed_key_cache=SimpleNamespace(kv_cache=groups),
    )
    z = torch.tensor([0])
    row = QSADecodeRow(z, z, z, torch.arange(4), z, group_page_size=128)
    q = groups.new_ones(1, 1, 256)
    k = groups.new_zeros(4, 128, 1, 256)
    v = torch.zeros_like(k)
    token = groups.new_ones(1, 1, 128)
    try:
        native_decode(
            idx,
            row,
            {},
            groups.new_ones(1, 4, 128),
            token,
            None,
            z,
            q,
            q,
            q,
            (k, v),
            torch.empty_like(q),
            scale,
            group_update=(z, token),
        )
    except ValueError:
        assert not any(t.any() for t in (raw, groups, k, v))
        raise


def test_native_decode_canonicalizes_transposed_singleton_head(monkeypatch):
    groups = torch.zeros(2, 1, 128, 128, dtype=torch.float16)
    schedule = Mock()
    schedule.run_layer.return_value = None, groups.new_zeros(1, 1, 256)
    monkeypatch.setattr(NativeDecodeSchedule, "allocate", Mock(return_value=schedule))
    _run_native_decode(groups)
    keys = schedule.run_layer.call_args.args[2]
    assert keys.stride() == (16384, 128, 128, 1)
    assert keys.data_ptr() == groups.data_ptr()


@pytest.mark.parametrize("bs,heads", [(1, 1), (3, 2), (5, 2), (8, 2), (31, 2), (32, 2), (33, 2)])
def test_schedule_refreshes_counts(cann_ops, bs, heads):
    schedule = NativeDecodeSchedule.allocate(8, heads, 9216, "cpu", bs)
    assert schedule.sparse_shape.shape == (heads, bs, 512)
    lengths = torch.tensor([1, 3, 4, 2047, 2048, 2049, 3073, 5] * 5)
    for visible in (lengths[:bs], lengths.flip(0)[:bs]):
        li, _, gb, _, count = schedule.prepare(visible)
        assert li["cu_seqlens_q"].tolist() == gb["cu_seqlens_q"].tolist() == list(range(bs + 1))
        assert cann_ops.lightning_indexer_metadata.call_args.kwargs["batch_size"] == bs
        assert li["seqused_k"].tolist() == (visible // 4).tolist()
        assert li["cmp_residual_k"].tolist() == (visible % 4).tolist()
        assert gb["seqused_kv"].tolist() == visible.tolist()
        assert count.tolist() == [(visible // 4).clamp_max(512).tolist()] * heads
        assert count.dtype == torch.int32 and count.is_contiguous()
        assert cann_ops.generic_block_sparse_attention_metadata.call_args.args[1] is count


@pytest.mark.parametrize(
    "short,budget,ratio,dtype,page,phases,expected",
    [
        (False, 2048, 4, torch.float16, 128, [False, True], [1, 1, 1]),
        (False, 2048, 4, torch.float32, 128, [False, True], [0, 0, 0]),
        (False, 2048, 4, torch.float16, 128, [False, None], [1, 0, 0]),
        (False, 2048, 4, torch.float16, 128, [], [0, 0, 0]),
        (True, 2048, 4, torch.float16, 128, [False, True], [1, 1]),
        (True, 1024, 4, torch.float16, 128, [False, True], [1, 1]),
        (True, 4096, 4, torch.float16, 128, [False, True], [1, 1]),
        (True, 2048, 2, torch.float16, 128, [False, True], [0, 0]),
    ],
)
def test_eager_dispatch_respects_request_plan(monkeypatch, short, budget, ratio, dtype, page, phases, expected):
    monkeypatch.setattr(qsa_native, "is_available", lambda: True)
    positions = torch.tensor([127, 127] if short else [4096, 2047, 2048])
    n = len(positions)
    raw = SimpleNamespace(
        num_actual_tokens=n, num_decodes=1, logical_positions=positions, query_start_loc=torch.tensor([0, 1, n])
    )
    raw.qsa_310_request_plan = qsa_metadata.build_request_plan(raw, phases)
    main = SimpleNamespace(
        slot_mapping=torch.arange(n),
        block_table=torch.tensor([[2], [5]]),
    )
    comp = SimpleNamespace(block_table=torch.tensor([[3], [9]]))
    x = torch.zeros(n, 1, 256, dtype=dtype)
    cache = x.new_zeros(6, page, 1, 256)
    monkeypatch.setattr(qsa_sparse, "_update_indexer", lambda *args: (x.new_zeros(n, 4, 128), x))
    if not short:
        # These requests have logical lengths beyond the small test cache.
        monkeypatch.setattr(qsa_sparse, "_dense_request", lambda *args: None)
        monkeypatch.setattr(
            qsa_sparse,
            "_selected_tokens",
            lambda q, *args: (torch.zeros(len(q), 1, dtype=torch.long), torch.ones(len(q), 1, dtype=torch.bool)),
        )
    select = Mock()
    attention = Mock(side_effect=lambda q, *args, **kwargs: torch.ones_like(q))
    monkeypatch.setattr(qsa_native, "select_groups", select)
    monkeypatch.setattr(qsa_native, "native_attention", attention)
    out = torch.empty_like(x)
    indexer = SimpleNamespace(compress_ratio=ratio)
    qsa_sparse.variable_paged_qsa(indexer, x, positions, x, x, x, (cache, cache), out, main, raw, comp, 1 / 16, budget)
    assert out[:, 0, 0].tolist() == expected
    if expected[0]:
        query, _, table, cu_q, lengths, topk = select.call_args_list[0].args
        assert len(query) == 1 and table.tolist() == [[3]] and attention.call_args_list[0].args[2].tolist() == [[2]]
        assert cu_q.tolist() == [0, 1] and lengths.item() == positions[0].item() + 1
        assert topk == budget // ratio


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


@pytest.mark.parametrize("width", [4, 96, 384])
def test_native_slots_shared_only_within_layout(width):
    ratio = 4
    rows = torch.arange(172).flip(0)
    for i in (0, 1, 2, 3, 4, 95, 96, 383, 384, 9215, 65536):
        inputs = QSADecodeRow(torch.tensor([i]), torch.tensor([7]), rows, rows, rows, group_page_size=96)
        schedule = {}
        result = native_slots(inputs, width, schedule)
        assert native_slots(inputs, width, schedule) is result
        assert native_slots(inputs, width + 1, schedule) is not result
        start, history, done, slot, raw = result
        assert start.item() == i - ratio + 1
        assert history.tolist() == [7 * width + j % width for j in range(i - ratio + 1, i)]
        assert done.item() == ((i + 1) % ratio == 0)
        group = max(0, (i + 1) // ratio - 1)
        assert slot.item() == (171 - group // 96) * 96 + group % 96
        assert raw.item() == 7 * width + i % width


def test_interleaved_rope_reuse_is_scoped_to_capture(monkeypatch):
    from vllm_ascend.models.qwen4_exp import qsa

    ctx = SimpleNamespace()
    monkeypatch.setattr(qsa, "use_qwen4_compatibility_backend", lambda: True)
    monkeypatch.setattr(rope, "is_forward_context_available", lambda: True)
    monkeypatch.setattr(rope, "get_forward_context", lambda: ctx)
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


@pytest.mark.parametrize("width", [2, 3, 4])
def test_native_verify_batches_queries_and_commits_one_group(cann_ops, width):
    # Each request closes a group on its second query. Later queries must not undo that write.
    n = 2 * width
    positions = torch.cat((torch.arange(2, 2 + width), torch.arange(6, 6 + width)))
    q = torch.zeros(n, 1, 256, dtype=torch.float16)
    cache = (q.new_zeros(3, 128, 1, 256), q.new_zeros(3, 128, 1, 256))
    raw = q.new_full((3, 8, 1, 128), 2)
    keys = q.new_full((3, 96, 1, 128), -1)
    idx = SimpleNamespace(
        compress_ratio=4,
        raw_key_cache=SimpleNamespace(key_cache=raw, rope_position_cache=None),
        compressed_key_cache=SimpleNamespace(kv_cache=keys),
        project_qk=lambda *_: (q.new_zeros(n, 4, 128), q.new_full((n, 1, 128), 6)),
        normalize_compressed_keys=lambda pooled, anchor: pooled,
    )
    rows = tuple(
        QSADecodeRow(pos.view(1), page, page * 128 + pos, page, page, group_page_size=96)
        for pos, page in zip(positions, torch.tensor([1, 2]).repeat_interleave(width).view(n, 1))
    )
    cann_ops.lightning_indexer.return_value = (torch.zeros(n, 1, 512, dtype=torch.int32), None)
    cann_ops.generic_block_sparse_attention.return_value = (q, None)
    inputs = QSADecodeBatch(rows, use_native=True, query_len=width)
    qsa_sparse.prepared_paged_qsa(idx, q, positions, q, q, q, cache, torch.empty_like(q), inputs, 1 / 16, 2048)
    cann_ops.lightning_indexer.assert_called_once()
    cann_ops.generic_block_sparse_attention.assert_called_once()
    for op in (cann_ops.lightning_indexer, cann_ops.generic_block_sparse_attention):
        assert op.call_args.kwargs["cu_seqlens_q"].tolist() == [0, width, n]
        assert op.call_args.kwargs["block_table"].tolist() == [[1], [2]]
    assert cann_ops.generic_block_sparse_attention_metadata.call_args.kwargs["max_seqlen_q"] == width
    assert cann_ops.generic_block_sparse_attention.call_args.args[4].tolist() == [((positions + 1) // 4).tolist()]
    assert (keys[1, 0] == 4).all() and (keys[2, 1] == 4).all()


def test_native_hnd_pages_preserve_storage():
    from vllm_ascend._310p.models.qwen4_exp.qsa_cache import main_pages

    pages = torch.empty(3, 2, 128, 256, dtype=torch.float16)
    cache = main_pages((pages, pages))
    assert cache[0].shape == (3, 128, 2, 256)
    key, _ = qsa_native._gbsa_pages(cache)
    assert key.shape == pages.shape and key.data_ptr() == pages.data_ptr()


def test_native_batch_keeps_all_requests_in_order():
    rows = tuple(QSADecodeRow(*(torch.tensor([i]) for _ in range(5))) for i in range(33))
    batch = QSADecodeBatch(rows, use_native=True)
    inputs, schedule = batch.native_inputs()
    assert inputs.positions.tolist() == list(range(33))
    assert batch.native_inputs()[0] is inputs and batch.native_inputs()[1] is schedule


def test_torch_graph_rejects_page_tables_before_cache_access():
    row = QSADecodeRow(*(torch.zeros(1, dtype=torch.long) for _ in range(5)), group_page_size=128)
    with pytest.raises(ValueError, match="native schedule"):
        qsa_sparse._prepared_sparse_chunk(*([None] * 8), row, 1 / 16, 2048, None)


@pytest.mark.parametrize("ratio", [1, 2, 3, 4, 5])
def test_gbsa_page_expansion_preserves_local_zero_and_padding(ratio):
    table = torch.tensor([[2, 0, -1, 7]])
    expected = [b * ratio + i if b >= 0 else -1 for b in table[0].tolist() for i in range(ratio)]
    result = split_page_table(table, ratio)
    assert result.is_contiguous()
    torch.testing.assert_close(result, torch.tensor([expected], dtype=torch.int32))


def test_qsa_mapping_uses_live_boundaries_and_preserves_padding(monkeypatch):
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
    qsa_sparse._prepared_sparse_chunk(
        idx, token, axes, token, token, token, cache, torch.empty_like(token), row, 1.0, 8, None
    )
    pooled, anchor = normalize.call_args.args
    assert torch.isfinite(pooled).all()
    assert anchor.tolist() == ([[2, 4, 6]] if complete else [[1, 3, 5]])
    assert (groups[1, pos // 4] == (3 if complete else 11)).all()
    assert (raw[1, pos % 4] == 6).all() and rope[1, pos % 4, 0].tolist() == [1, 3, 5]
    assert torch.isnan(raw[:, 4]).all() and (groups[:, 2] == 11).all()


def test_native_invalid_abi_preserves_all_caches():
    with pytest.raises(ValueError, match="Invalid FP16 QSA"):
        _run_native_decode(torch.zeros(1, 128, 1, 128, dtype=torch.float16), scale=0.2)


@pytest.mark.parametrize("width", [2, 3, 4])
def test_mtp_verify_refreshes_mixed_boundaries(width):
    raw = SimpleNamespace(
        num_actual_tokens=width + 2,
        logical_positions=torch.arange(8, 10 + width),
        query_start_loc=torch.tensor([0, 2, 2 + width]),
    )

    def plan():
        return qsa_metadata.build_request_plan(raw, [True, False], speculative=True)[1]

    assert [r.native_phase for r in plan()] == ["prefill", "decode"]
    raw.logical_positions[-1] += 1
    assert plan()[1].native_phase is None
    raw.query_start_loc[1] = width + 1
    assert plan()[1].native_phase == "decode"


def test_draft_reuses_compacted_selection_without_li(cann_ops):
    compact = torch.empty(4, 515, dtype=torch.int32)
    qsa_sparse._save_draft_rows(compact, torch.arange(3, 7), 4)
    groups, lengths = qsa_sparse._draft_selection(compact[[3, 0]], torch.tensor([8, 5]), 4)
    assert lengths.tolist() == [7, 4]
    tokens, valid = qsa_sparse._expand_saved_groups(groups, lengths, 4)
    assert [row[mask].tolist() for row, mask in zip(tokens, valid)] == [list(range(7)), list(range(4))]
    schedule = NativeDecodeSchedule.allocate(8, 1, 4096, "cpu", 2)
    prepared = schedule.prepare(lengths, indices=groups)
    cann_ops.generic_block_sparse_attention.return_value = (None, None)
    schedule.run_layer(prepared, *([None] * 7), indices=groups)
    cann_ops.lightning_indexer_metadata.assert_not_called()
    cann_ops.lightning_indexer.assert_not_called()
    assert cann_ops.generic_block_sparse_attention.call_args.args[4].tolist() == [[1, 1]]


def test_variable_boundaries_are_refreshed_without_a_fixed_plan():
    raw = SimpleNamespace(
        num_actual_tokens=3,
        logical_positions=torch.tensor([0, 1, 0, -1]),
        query_start_loc=torch.tensor([0, 2, 2, 3, 4]),
    )
    main = SimpleNamespace(slot_mapping=torch.tensor([2, 3, 4]), block_table=torch.tensor([[1], [0], [2], [0]]))
    x = torch.zeros(3, 1, 1)
    v = torch.tensor([2.0, 4.0, 6.0]).view_as(x)
    out = torch.empty_like(x)
    cache = (torch.zeros(3, 2, 1, 1), torch.zeros(3, 2, 1, 1))
    qsa_sparse.variable_paged_qsa(None, None, None, x, x, v, cache, out, main, raw, None, 1.0, 2)
    assert out.flatten().tolist() == [2.0, 3.0, 6.0]
    raw.logical_positions[1] = 0
    qsa_sparse.variable_paged_qsa(None, None, None, x, x, v, cache, out, main, raw, None, 1.0, 2)
    assert out.flatten().tolist() == [2.0, 2.0, 6.0]


@pytest.mark.parametrize("rows,has_union", [(1, True), (17, True), (17, False)])
@pytest.mark.parametrize("heads", [1, 2])
def test_native_prefill_suffix_contract(monkeypatch, cann_ops, rows, heads, has_union):
    if not has_union:
        monkeypatch.setitem(sys.modules, "cann_ops_nn", None)
    union = rows > 1 and has_union
    q = torch.zeros(rows, 4, 256, dtype=torch.float16)
    cache = q.new_zeros(9, 384, heads, 256)
    visible = torch.arange(3076 - rows, 3076)
    ids = torch.arange(512).expand(rows, -1)
    mask = torch.full((1, 3, 512 * 4), 42, dtype=torch.int32)

    convert = cann_ops.union_sparse_gen
    convert.return_value = ids[None, :3].int(), torch.full((1, 3), 512, dtype=torch.int32), mask
    cann_ops.generic_block_sparse_attention.return_value = (q, None)
    out = qsa_native.native_attention(
        q,
        (cache, cache),
        torch.arange(9)[None],
        ids,
        visible,
        1 / 16,
        torch.tensor([0, rows]),
        torch.tensor([3075], dtype=torch.int32),
        [0, rows],
        [3075],
        prefill=rows > 1,
    )
    assert out is q
    for op in (cann_ops.generic_block_sparse_attention_metadata, cann_ops.generic_block_sparse_attention):
        args, kwargs = op.call_args
        assert args[5] == ([8, 4] if union else [1, 4])
        assert kwargs["mask_mode"] == (3 if union else 1)
        assert kwargs["residual_block_mode"] == (0 if union else 1)
        assert kwargs["cu_seqlens_q"].tolist() == [0, rows]
        assert kwargs["seqused_kv"].tolist() == [3075]
    args, kwargs = cann_ops.generic_block_sparse_attention.call_args
    assert args[3].shape == (heads, 3 if union else rows, 512)
    assert args[4].shape == args[3].shape[:2]
    if union:
        convert.assert_called_once()
        (indices, counts), opts = convert.call_args
        assert indices.shape == (1, rows, 512) and counts.tolist() == [[512] * rows]
        assert (opts["max_q_seqlen"], opts["max_kv_seqlen"]) == (rows, 3075)
        assert (opts["block_shape"], opts["union_size"]) == ((1, 4), 8)
        assert (opts["mask_type"], opts["is_input_idx_sorted"], opts["residual_block_mode"]) == (1, False, 1)
        torch.testing.assert_close(kwargs["attn_mask"], mask.expand(heads, -1, -1))
    else:
        assert kwargs.get("attn_mask") is None
        convert.assert_not_called()


def test_hc_preserves_inactive_rows():
    from vllm_ascend.models.qwen4_exp.ops import combine_final

    x = torch.arange(12, dtype=torch.float16).view(3, 4)
    block = torch.ones(1, 2)
    for gate in (None, torch.ones(1, 2), torch.ones(3, 2)):
        out = combine_final(x, block, gate, 2)
        torch.testing.assert_close(out[0], x[0] + 1)
        torch.testing.assert_close(out[1:], x[1:])
    with pytest.raises(ValueError, match="active residual"):
        combine_final(x, block, torch.ones(2, 2), 2)


def test_ple_eager_lookup_keeps_ids_on_host():
    embedding = Mock(spec=Ascend310PPLEHostEmbedding)
    embedding.use_310p_graph_rows = False
    embedding.lookup_host_rows.return_value = torch.ones(2, 1, 4)
    embedding._reduce_etp_embeddings.return_value = torch.full((2, 1, 4), 2.0)
    layer = SimpleNamespace(
        ngram_embedding=embedding,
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


def test_torch_batch_keeps_gqa_masks_per_request():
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


@pytest.mark.parametrize("prefill", [False, True])
def test_packed_qsa_reads_96_group_pages_directly(monkeypatch, cann_ops, prefill):
    cann_ops.union_sparse_gen.side_effect = lambda ids, counts, **kw: (ids, counts, None)
    cann_ops.lightning_indexer.side_effect = lambda q, *a, **kw: (torch.zeros(len(q), 1, 512, dtype=torch.int32), None)
    cann_ops.generic_block_sparse_attention.side_effect = lambda q, *a, **kw: (q, None)
    width = 1025 if prefill else 4
    positions = torch.cat((torch.arange(3), torch.arange(2046, 2046 + width)))
    rows = positions.numel()
    x = torch.ones(rows, 1, 256, dtype=torch.float16)
    cache = x.new_empty(10, 384, 1, 256)
    index = x.new_empty(rows, 4, 128)
    groups = x.new_empty(10, 96, 1, 128)
    monkeypatch.setattr(qsa_sparse, "_update_indexer", lambda *args: (index, groups))
    offsets = [0, 3, rows]
    raw = SimpleNamespace(num_actual_tokens=rows, logical_positions=positions, query_start_loc=torch.tensor(offsets))
    raw.qsa_310_request_plan = qsa_metadata.build_request_plan(raw, [prefill, prefill], speculative=True)
    main = SimpleNamespace(slot_mapping=torch.arange(rows), block_table=torch.arange(10).expand(2, -1))
    output = torch.empty_like(x)
    qsa_sparse.variable_paged_qsa(
        SimpleNamespace(compress_ratio=4), x, positions, x, x, x, (cache, cache), output, main, raw, main, 1 / 16, 2048
    )
    torch.testing.assert_close(output, x)
    cann_ops.lightning_indexer.assert_called_once()
    call = cann_ops.lightning_indexer.call_args
    assert call.args[1].data_ptr() == groups.data_ptr() and call.args[1].shape[1] == 96
    assert call.kwargs["cu_seqlens_q"].tolist() == offsets
    assert call.kwargs["seqused_k"].tolist() == [0, (2046 + width) // 4]
    assert call.kwargs["cmp_residual_k"].tolist() == [3, (2046 + width) % 4]
    assert cann_ops.union_sparse_gen.called == prefill
    assert cann_ops.generic_block_sparse_attention.call_args.kwargs["seqused_kv"].tolist() == [3, 2046 + width]


def _hash_layer(initial):
    layer = Ascend310PNGramEmbedding.__new__(Ascend310PNGramEmbedding)
    torch.nn.Module.__init__(layer)
    layer.ngram_embedding = SimpleNamespace(embedding_method=None)
    for name in layer._hash_buffers:
        layer.register_buffer(name, torch.tensor(initial))
    return layer


@pytest.mark.parametrize("name", ["layer_multipliers", "ngram_heads_vocab_sizes", "ngram_heads_offsets"])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32, torch.bool])
def test_ple_rejects_corrupt_constants(name, dtype):
    layer = _hash_layer([65537])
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
    value = torch.tensor(values).bfloat16().long()
    with pytest.raises(ValueError, match=name):
        Ascend310PNGramEmbedding._validate_hash_buffer(name, value)


@pytest.mark.parametrize("state_dict", [False, True])
def test_streamed_hash_layout_and_reload(state_dict):
    layer = _hash_layer([0, 0])
    layer.ngram_embedding._cpu_checkpoint = SimpleNamespace(rows=12)
    layer.heads_per_ngram = 2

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


@pytest.mark.parametrize("length", [1, 3, 4, 2048])
def test_native_prefill_includes_residual_only_requests(length):
    raw = SimpleNamespace(
        num_actual_tokens=length, logical_positions=torch.arange(length), query_start_loc=torch.tensor([0, length])
    )
    _, requests = qsa_metadata.build_request_plan(raw, [True])
    assert requests[0].native_phase == "prefill"
