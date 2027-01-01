# SPDX-License-Identifier: Apache-2.0

from operator import attrgetter
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from vllm_ascend.attention import utils as attention_utils
from vllm_ascend.hisparse import c8
from vllm_ascend.models.glm54 import hisparse as loop_module
from vllm_ascend.models.glm54.attention import Glm54HiSparseImpl
from vllm_ascend.models.glm54.hisparse import two_bank_mla


@pytest.fixture
def attention_update(monkeypatch):
    def update(lses, outputs, update_type):
        assert update_type == 0
        assert all(tensor.dtype == torch.float32 for tensor in (*lses, *outputs))
        scores = torch.stack(lses)
        weights = scores.masked_fill(scores.isinf(), -torch.inf).softmax(dim=0)
        return (torch.stack(outputs) * weights.unsqueeze(-1)).sum(dim=0), None

    mock = Mock(side_effect=update)
    monkeypatch.setattr(attention_utils.torch_npu, "npu_attention_update", mock, raising=False)
    return mock


@pytest.mark.parametrize("legacy", [False, True])
def test_hisparse_loop1_retains_exact_decode_view_and_indices(monkeypatch, legacy):
    monkeypatch.setattr(
        "vllm_ascend.attention.sfa_hisparse.get_host_block_table",
        attrgetter("source_block_table" if legacy else "host_block_table"),
    )
    monkeypatch.setattr(
        "vllm_ascend.attention.sfa_hisparse.get_residency_resolver",
        attrgetter("swap_in" if legacy else "resolve_residency"),
    )
    impl = Glm54HiSparseImpl.__new__(Glm54HiSparseImpl)
    impl.ascend_hisparse_cache_handle = None
    # The stub skips __init__, so set the fused-path attributes by hand.
    impl._fused_enabled = False
    impl._fused_plan = None
    impl.has_kv_reuse_cache = True
    impl.enable_sparse_sfa_c8 = True
    impl.index_group_index = 0
    cache, physical = torch.empty(2, 2, 3), torch.tensor([[1, 0]], dtype=torch.int32)
    impl.index_group = Mock(spec=["physical_kv_cache", "set_logical_topk_ready"])
    impl.index_group.physical_kv_cache.return_value = cache
    table = torch.tensor([[0]])
    resolver = Mock(return_value=physical)
    lengths = (torch.tensor([0, 1]), torch.tensor([2]))
    runtime = SimpleNamespace(cache_ops=SimpleNamespace(attention_capacity=0, attention_lengths=lengths))
    if legacy:
        impl.hisparse_cache = SimpleNamespace(runtime=runtime, source_block_table=table, swap_in=resolver)
    else:
        impl.hisparse_cache = SimpleNamespace(runtime=runtime, host_block_table=table, resolve_residency=resolver)
    query = torch.ones(1, 1, 2)
    impl._c8_physical_attention = Mock(return_value=query)
    metadata = SimpleNamespace(
        num_prefills=0,
        num_decode_tokens=1,
        req_id_per_token=torch.tensor([0]),
        query_start_loc=torch.tensor([0, 1]),
        block_size=2,
    )

    impl._execute_sparse_flash_attention_process(query, None, None, physical, metadata, None, None)

    resolver.assert_called_once()
    assert resolver.call_args.kwargs["block_table"] is table
    retained_cache, retained_indices, mapped = impl._loop_decode_kv
    assert not mapped
    assert retained_cache is cache and retained_indices is physical


@pytest.mark.parametrize("indices_are_mapped", [False, True])
def test_hisparse_decode_reuses_physical_history(monkeypatch, indices_are_mapped):
    backing = torch.zeros((2, 2, 128, 656), dtype=torch.uint8).view(torch.float8_e4m3fn)
    history, window = backing[:, 1], backing[:, 0]
    virtual = torch.tensor([[128, -1, 0, 128], [-1, -1, -1, -1]], dtype=torch.int32)
    physical = torch.tensor([[256, -1, 0, 256], [-1, -1, -1, -1]], dtype=torch.int32)
    table = torch.tensor([[0, 1]], dtype=torch.int32)
    query = torch.ones((2, 1, 512), dtype=torch.bfloat16)
    rope = query[..., :64]
    metadata = SimpleNamespace(
        num_decode_tokens=2,
        num_decodes=1,
        pcp_partitioned=True,
        positions=torch.tensor([3, 0]),
        query_start_loc=torch.tensor([0, 1]),
        seq_lens=torch.tensor([4]),
    )
    impl = Mock()
    impl._loop_decode_kv = (history, physical if indices_are_mapped else virtual, indices_are_mapped)
    impl.hisparse_cache.runtime.cache_ops.attention_capacity = int(not indices_are_mapped)
    impl.sfa_qsfa_tile_size = 128
    impl.scale = 0.0625
    attention_mock = Mock(return_value=query)
    monkeypatch.setattr(loop_module, "two_bank_mla", attention_mock)

    batches = loop_module._hisparse_two_bank_batches(impl, query, rope, virtual, metadata, window, table, 128)
    result = loop_module._run_two_bank_attention(batches, 128, impl.scale, impl.sfa_qsfa_tile_size)

    assert result is query and impl._loop_decode_kv[0] is history
    impl._c8_physical_attention.assert_not_called()
    impl.hisparse_cache.swap_in.assert_not_called()
    impl.hisparse_cache.resolve_residency.assert_not_called()
    (history_view,), (window_view,), rows = attention_mock.call_args.args[2:5]
    assert history_view.data_ptr() == history.data_ptr()
    assert history_view.shape == (384, 128, 1, 656) and history_view.stride(1) == 0
    assert window_view.data_ptr() == window.data_ptr()
    assert window_view.stride(0) == window.stride(0)
    torch.testing.assert_close(attention_mock.call_args.args[5], physical)
    torch.testing.assert_close(rows, (torch.arange(rows.shape[-1], dtype=rows.dtype) * 128).expand_as(rows))
    assert attention_mock.call_args.args[7][-1] == 0 and attention_mock.call_args.kwargs["query_positions"] is None


@pytest.mark.parametrize("num_decode", [0, 1])
@pytest.mark.parametrize("resident", [False, True])
@pytest.mark.parametrize("pcp_partitioned", [False, True])
def test_hisparse_prefill_and_mixed(monkeypatch, num_decode, resident, pcp_partitioned):
    cache = torch.zeros((2, 128, 656), dtype=torch.uint8).view(torch.float8_e4m3fn)
    window_table = torch.tensor([[0], [1]], dtype=torch.int32)
    resident_table = 1 - window_table[num_decode:]
    query = torch.ones((3, 1, 512), dtype=torch.bfloat16)
    rope = query[..., :64]
    logical = torch.tensor([[0], [11 if pcp_partitioned else 14], [16]], dtype=torch.int32)
    expected = logical[num_decode:].clone()
    expected[-1, 0] = -1
    staged_rows = torch.where(expected >= 0, expected + 128, -1)
    metadata = SimpleNamespace(
        num_decode_tokens=num_decode,
        num_decodes=num_decode,
        num_actual_tokens=3,
        prefill_valid_token_mask=None,
        pcp_partitioned=pcp_partitioned,
        positions=torch.tensor([7, 11, 15]),
        query_start_loc=torch.tensor([0, 1, 3]),
        cum_query_lens=torch.tensor([1, 3]),
        req_id_per_token=torch.tensor([0, 1, 1]),
        seq_lens=torch.tensor([8, 16]),
    )
    impl = Mock(scale=0.0625, sfa_qsfa_tile_size=128)
    impl._loop_decode_kv = (cache, logical[:num_decode], True) if num_decode else None
    impl.hisparse_cache.runtime.cache_ops.attention_capacity = 256
    impl._c8_resident_prefill_view.return_value = (cache, resident_table) if resident else None
    impl._stage_prefill_topk.return_value = (cache, staged_rows)
    calls = []

    def attention(q, *args, **kwargs):
        calls.append((q, *args, kwargs))
        return torch.full_like(q, len(calls))

    monkeypatch.setattr(loop_module, "two_bank_mla", attention)
    batches = loop_module._hisparse_two_bank_batches(impl, query, rope, logical, metadata, cache, window_table, 128)
    result = loop_module._run_two_bank_attention(batches, 128, impl.scale, impl.sfa_qsfa_tile_size)

    assert len(calls) == 1 + num_decode
    impl._c8_physical_attention.assert_not_called()
    assert impl._stage_prefill_topk.call_count == int(not resident)
    if num_decode:
        assert impl._loop_decode_kv is not None
        assert impl._loop_decode_kv[0] is cache
        torch.testing.assert_close(calls[0][5], logical[:num_decode])
        torch.testing.assert_close(result[:1], torch.ones_like(result[:1]))
    prefill = calls[-1]
    if resident:
        assert prefill[5] is resident_table
        torch.testing.assert_close(prefill[4], expected)
        torch.testing.assert_close(
            prefill[-1]["query_positions"], metadata.positions[num_decode:] if pcp_partitioned else None
        )
        torch.testing.assert_close(prefill[-1]["local_block_table"], window_table[num_decode:])
    else:
        torch.testing.assert_close(impl._stage_prefill_topk.call_args.args[0], expected)
        torch.testing.assert_close(prefill[5], staged_rows)
        assert prefill[-1]["query_positions"] is None
    torch.testing.assert_close(result[num_decode:], torch.full_like(result[num_decode:], 1 + num_decode))


@pytest.mark.parametrize("pcp_partitioned", [False, True])
def test_hisparse_graph_masks_window_rows_using_live_query_end(attention_update, pcp_partitioned):
    query = torch.zeros(2, 1, 512, dtype=torch.bfloat16)
    rope = query[..., :64]
    raw = torch.zeros(2, 128, 656, dtype=torch.uint8)
    raw[..., :512] = torch.ones(512).to(torch.float8_e4m3fn).view(torch.uint8)
    raw[..., -16:] = torch.ones(4).view(torch.uint8)
    raw[1, 1, :512] = torch.full((512,), 5.0).to(torch.float8_e4m3fn).view(torch.uint8)
    window = raw.view(torch.float8_e4m3fn)
    table = torch.tensor([[1, 0], [0, 1]], dtype=torch.int32)
    logical = torch.zeros((2, 128), dtype=torch.int32)
    logical[0].fill_(-1)
    logical[0, 0] = 129
    metadata = SimpleNamespace(
        num_decodes=2,
        num_decode_tokens=2,
        pcp_partitioned=pcp_partitioned,
        positions=torch.tensor([0, 128]),
        query_start_loc=torch.tensor([0, 1, 2]),
        seq_lens=torch.tensor([1, 129]),
    )
    impl = Mock()
    impl.hisparse_cache.runtime.cache_ops.attention_capacity = 256

    def run():
        impl._loop_decode_kv = (window, logical, True)
        batches = loop_module._hisparse_two_bank_batches(impl, query, rope, logical, metadata, window, table, 128)
        return loop_module._run_two_bank_attention(batches, 128, 0.0625, 128)

    # Zero logits give equal weight to history row 129 (5) and the only live window row (1).
    assert torch.all(run()[0] == 3)

    if pcp_partitioned:
        metadata.seq_lens[-1] = 0
        metadata.positions[-1] = 0
    else:
        metadata.query_start_loc[-1] = 1
    second = run()
    assert torch.all(second[0] == 3)
    assert torch.all(second[1] == 0)


@pytest.mark.parametrize("window", [1, 3, 128])
@pytest.mark.parametrize("separate_banks", [False, True])
def test_two_bank_matches_concatenated_attention_with_ragged_paged_history(window, separate_banks, attention_update):
    torch.manual_seed(17)
    page_size, latent_dim, rope_dim, heads = 4, 8, 4, 2
    first = tuple(torch.randn(7, page_size, 1, dim) for dim in (latent_dim, rope_dim))
    local = tuple(torch.randn_like(value) for value in first)
    first_before = tuple(value.clone() for value in first)
    block_table = torch.tensor([[4, 1, 6], [3, 5, 2]])
    local_table = torch.tensor([[1, 6, 4], [5, 2, 3]])
    starts = torch.tensor([0, 3, 4])
    lengths = torch.tensor([7, 10])
    q_latent = torch.randn(4, heads, latent_dim)
    q_rope = torch.randn(4, heads, rope_dim)
    indices = torch.tensor([[[0, 4, -1, 6]], [[1, 5, 6, -1]], [[0, 6, 2, -1]], [[9, 3, 1, -1]]])
    expected = []
    for token, (request, position) in enumerate([(0, 4), (0, 5), (0, 6), (1, 9)]):
        keys, values = [], []
        sparse_positions = [value for value in indices[token].flatten().tolist() if 0 <= value <= position]
        local_positions = list(range(max(0, position - window + 1), position + 1))
        for bank, positions, table in ((first, sparse_positions, block_table), (local, local_positions, local_table)):
            for logical_position in positions:
                page = table[request, logical_position // page_size]
                offset = logical_position % page_size
                latent, rope = (component[page, offset, 0] for component in bank)
                keys.append(torch.cat((latent, rope)))
                values.append(latent)
        query = torch.cat((q_latent[token], q_rope[token]), dim=-1)
        scores = query @ torch.stack(keys).T * 0.3
        expected.append(scores.softmax(-1) @ torch.stack(values))
    result = two_bank_mla(
        q_latent,
        q_rope,
        first,
        local,
        indices,
        block_table,
        starts,
        lengths,
        window,
        0.3,
        local_block_table=local_table,
        separate_banks=separate_banks,
    )
    torch.testing.assert_close(result, torch.stack(expected))
    for actual, original in zip(first, first_before):
        torch.testing.assert_close(actual, original, rtol=0, atol=0)


def test_overlap_preserves_both_representations_and_excludes_future():
    first = (torch.tensor([[[[2.0]], [[float("nan")]]]]), torch.zeros(1, 2, 1, 1))
    local = (torch.tensor([[[[6.0]], [[float("nan")]]]]), torch.zeros(1, 2, 1, 1))
    result = two_bank_mla(
        torch.zeros(1, 1, 1),
        torch.zeros(1, 1, 1),
        first,
        local,
        torch.tensor([[[0, 1, -1]]]),
        torch.tensor([[0]]),
        torch.tensor([0, 1]),
        torch.tensor([1]),
        128,
        1.0,
    )
    torch.testing.assert_close(result, torch.tensor([[[4.0]]]))


def test_packed_fp8_banks_match_dense_reference_across_query_tiles():
    torch.manual_seed(23)
    tokens = 67
    shape = (9, 8, 1)
    q_latent = torch.randn(tokens, 2, 8, dtype=torch.bfloat16)
    q_rope = torch.randn(tokens, 2, 4, dtype=torch.bfloat16)
    banks = []
    packed_banks = []
    for _ in range(2):
        latent = (torch.randn(*shape, 8) * 3).to(torch.float8_e4m3fn)
        rope = torch.randn(*shape, 4, dtype=torch.bfloat16)
        scales = torch.rand(*shape, 2) + 0.1
        packed = torch.cat((latent.view(torch.uint8), rope.view(torch.uint8), scales.view(torch.uint8)), dim=-1)
        packed_banks.append((packed.view(torch.float8_e4m3fn),))
        banks.append(((latent.float().unflatten(-1, (2, 4)) * scales.unsqueeze(-1)).flatten(-2), rope))
    indices = torch.stack((torch.zeros(tokens, dtype=torch.int32), torch.arange(tokens, dtype=torch.int32)), dim=1)
    tables = torch.arange(9, dtype=torch.int32)[None, :]
    starts = torch.tensor([0, tokens], dtype=torch.int32)
    lengths = torch.tensor([tokens], dtype=torch.int32)
    expected = two_bank_mla(q_latent, q_rope, *banks, indices, tables, starts, lengths, 5, 0.2, tables.flip(1))
    actual = two_bank_mla(
        q_latent, q_rope, *packed_banks, indices, tables, starts, lengths, 5, 0.2, tables.flip(1), quant_block_size=4
    )
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def test_split_lse_merge_matches_union(attention_update):
    torch.manual_seed(29)
    scores = torch.randn(2, 9) * 30
    values = torch.randn(9, 5)
    left, right = scores[:, :4], scores[:, 4:]
    merged = loop_module._merge_bank_lse(
        left.softmax(-1) @ values[:4], left.logsumexp(-1), right.softmax(-1) @ values[4:], right.logsumexp(-1)
    )
    torch.testing.assert_close(merged, scores.softmax(-1) @ values)


def test_split_lse_treats_empty_banks_and_padded_rows_as_absent(attention_update):
    main = (torch.tensor([2.0, float("nan")], dtype=torch.bfloat16).view(1, 2, 1, 1),)
    local = (torch.tensor([6.0, float("nan")], dtype=torch.bfloat16).view(1, 2, 1, 1),)
    merged = two_bank_mla(
        torch.zeros(3, 1, 1, dtype=torch.bfloat16),
        torch.empty(3, 1, 0, dtype=torch.bfloat16),
        (*main, torch.empty(1, 2, 1, 0, dtype=torch.bfloat16)),
        (*local, torch.empty(1, 2, 1, 0, dtype=torch.bfloat16)),
        torch.tensor([[0, 1], [-1, -1], [-1, -1]]),
        torch.tensor([[0], [0], [0]]),
        torch.tensor([0, 1, 2, 3]),
        torch.tensor([1, 1, 0]),
        2,
        1.0,
        separate_banks=True,
    )
    torch.testing.assert_close(merged.flatten(), torch.tensor([4, 6, 0], dtype=torch.bfloat16))


@pytest.mark.parametrize("explicit_positions", [False, True])
def test_physical_slots_match_original_kernel_addressing(explicit_positions):
    block, window = 4, 6
    starts, lengths = torch.tensor([0, 2, 3]), torch.tensor([2, 11])
    positions = torch.tensor([0, 1, 9, 0]) if explicit_positions else None
    slots = torch.tensor([[37, -1, -1], [37, 37, 2], [15, -1, 33], [9, 1, 3]], dtype=torch.int32)
    sliding = torch.tensor([[5, -1, -1], [2, 7, 1]])
    idx, history, local, new_starts, lens = c8.physical_slot_tables(
        slots, sliding, starts, lengths, positions, block, window
    )
    raw = torch.arange(40)
    bank = raw.view(-1, 1).expand(-1, block)
    assert bank.data_ptr() == raw.data_ptr() and history.data_ptr() == slots.data_ptr()
    torch.testing.assert_close(new_starts, torch.arange(5))
    assert lens[-1] == 0
    for row, real_pos in enumerate((0, 1, 9 if explicit_positions else 10)):
        pos = lens[row].item() - 1
        valid = (idx[row] <= pos) & (history[row, idx[row].long() // block] >= 0)
        torch.testing.assert_close(valid, slots[row] >= 0)
        selected = idx[row, valid].long()
        got = bank[history[row, selected // block].long(), selected % block]
        torch.testing.assert_close(got, slots[row, valid].long())
        for age in range(window):
            p, real = pos - age, real_pos - age
            page = local[row, p // block].item() if p >= 0 else -1
            got = page * block + p % block if page >= 0 else -1
            want = sliding[int(row == 2), real // block].item() * block + real % block if real >= 0 else -1
            assert got == want


def test_physical_window_cache_lifetime(monkeypatch):
    c8._fixed_slot_index_cache.cache_clear()
    slots = torch.tensor([[7, -1]], dtype=torch.int32)
    table = torch.tensor([[4, 3]], dtype=torch.int32)
    starts, lengths = torch.tensor([0, 1]), torch.tensor([5])
    arange = Mock(wraps=torch.arange)
    search = Mock(wraps=torch.searchsorted)
    monkeypatch.setattr(torch, "arange", arange)
    monkeypatch.setattr(torch, "searchsorted", search)

    def build(rows, view, step):
        return c8.physical_slot_tables(rows, view, starts, lengths, None, 4, 4, step_cache=step)

    step: dict = {}
    scaled = c8.scaled_window_table(table, 2, step)
    assert scaled.tolist() == [[8, 6]]
    assert c8.scaled_window_table(table[:], 2, step) is scaled
    assert c8.scaled_window_table(table, 3, step).tolist() == [[12, 9]]
    assert c8.scaled_window_table(table, 2, {}) is not scaled
    first = build(slots, table, step)
    other_slots = torch.tensor([[-1, 9]], dtype=torch.int32)
    second = build(other_slots, table[:], step)
    assert second[2] is first[2] and second[4] is first[4]
    assert second[1] is other_slots and second[0].data_ptr() == first[0].data_ptr()
    assert search.call_count == 1
    assert build(slots, table.clone(), step)[2] is not first[2]
    table.fill_(6)
    fresh = build(other_slots, table, {})
    assert fresh[2].tolist() == [[6, 6]] and first[2].tolist() == [[4, 3]]
    assert fresh[3].data_ptr() == first[3].data_ptr()
    # Starts and columns also share the same int64 range in this shape.
    assert search.call_count == 3 and arange.call_count == 2


@pytest.mark.parametrize("storage_dtype", [torch.float8_e4m3fn, torch.int8])
@pytest.mark.parametrize("packed_banks", [(True, False), (False, True), (True, True)])
@pytest.mark.parametrize("rope_dim", [0, 4])
def test_independent_c8_banks_match_dequantized_reference(storage_dtype, packed_banks, rope_dim):
    torch.manual_seed(43)
    shape = (2, 3, 1)
    dense = []
    caches: list[tuple[torch.Tensor, ...]] = []
    for packed in packed_banks:
        payload = torch.randint(-7, 8, (*shape, 8)).to(storage_dtype)
        rope = torch.randn(*shape, rope_dim, dtype=torch.bfloat16)
        scales = torch.rand(*shape, 2) + 0.1
        latent = (payload.float().unflatten(-1, (2, 4)) * scales.unsqueeze(-1)).flatten(-2)
        dense.append((latent, rope))
        if packed:
            raw = torch.cat((payload.view(torch.uint8), rope.view(torch.uint8), scales.view(torch.uint8)), dim=-1)
            caches.append((raw.view(storage_dtype),))
        else:
            caches.append(dense[-1])
    q = torch.randn(2, 3, 8, dtype=torch.bfloat16)
    qr = torch.randn(2, 3, rope_dim, dtype=torch.bfloat16)
    metadata = (
        torch.tensor([[0, 3, -1], [1, 4, -1]], dtype=torch.int32),
        torch.tensor([[1, 0]], dtype=torch.int32),
        torch.tensor([0, 2], dtype=torch.int32),
        torch.tensor([5], dtype=torch.int32),
        3,
        0.2,
        torch.tensor([[0, 1]], dtype=torch.int32),
    )
    expected = two_bank_mla(q, qr, *dense, *metadata)
    actual = two_bank_mla(q, qr, *caches, *metadata, quant_block_size=4)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@pytest.mark.parametrize("resident", [True, False])
@pytest.mark.parametrize("decode", [0, 1])
def test_prefill_and_mixed_keep_independent_tables(resident, decode, monkeypatch):
    monkeypatch.setattr("vllm_ascend.models.glm54.catlass._supported_query", lambda *args: True)
    q = torch.randn(5 + decode, 8, 512, dtype=torch.bfloat16)
    rope = torch.randn(5 + decode, 8, 64, dtype=torch.bfloat16)
    logical = torch.zeros(len(q), 2048, dtype=torch.int32)
    logical[:, 1:] = -1
    history = torch.zeros(5, 128, 656, dtype=torch.float8_e4m3fn)
    window = torch.zeros(6, 128, 1, 656, dtype=torch.float8_e4m3fn)
    table = torch.IntTensor([[5, 2], [4, 1], [3, 0]])[1 - decode :]
    pages = torch.IntTensor([[3, 0], [1, 2]])
    metadata = SimpleNamespace(
        pcp_partitioned=False,
        num_decodes=decode,
        num_decode_tokens=decode,
        num_prefills=2,
        query_start_loc=torch.IntTensor([0, 1, 3, 6][1 - decode :]) - (1 - decode),
        seq_lens=torch.IntTensor([128, 129, 23][1 - decode :]),
        req_id_per_token=torch.IntTensor([0, 1, 1, 2, 2, 2][1 - decode :]) - (1 - decode),
    )
    impl = Mock(c8_cache_dtype=history.dtype, scale=0.0625)
    impl._c8_resident_prefill_view.return_value = (history, pages) if resident else None
    impl._stage_prefill_pages.return_value = history, pages, None
    physical = logical[:decode].clone()
    physical[:, 0] = 129
    impl._loop_decode_kv = (history, physical, True) if decode else None

    def kernel(query, local, main, local_table, main_table, indices, ends, lengths, **kw):
        assert main.data_ptr() == history.data_ptr() and local is window
        if "cu_seqlens_q" in kw:
            assert kw["cu_seqlens_q"].tolist() == [0, 2, 5]
            assert ends.tolist() == lengths.tolist() == [129, 23]
            torch.testing.assert_close(local_table, table[decode:])
            torch.testing.assert_close(main_table, pages)
            torch.testing.assert_close(indices, logical[decode:])
            return query[..., :512] + 1, None
        assert decode and main_table[0, 0] == 1 and indices[0, 0] == 1
        return query[..., :512], None

    impl._qsmla_csa_op.side_effect = kernel
    attend = loop_module.make_two_bank_attention(SimpleNamespace(impl=impl), (window,), metadata, table, 128)
    result = attend(q, rope, logical)
    torch.testing.assert_close(result[:decode], q[:decode])
    torch.testing.assert_close(result[decode:], q[decode:] + 1)
    assert impl._qsmla_csa_op.call_count == 1 + decode
    assert impl._stage_prefill_pages.call_count == int(not resident)
    impl.hisparse_cache.resolve_residency.assert_not_called()
