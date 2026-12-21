# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from vllm_ascend.device.device_config import is_950

pytestmark = pytest.mark.skipif(not is_950(), reason="requires Ascend 950")


@pytest.mark.parametrize("ratio", [1, 2])
@pytest.mark.parametrize("with_lengths", [False, True])
@pytest.mark.parametrize(("split", "use_slots"), [(False, True), (True, True), (True, False)])
def test_paged_mqa_rows_match_reference(ratio, with_lengths, split, use_slots):
    from vllm_ascend.ops.triton.paged_mqa_rows import build_mqa_rows

    positions = [0, 7, 9, 125, 253, 355, 0, 0]
    slots = [5, -1, 7, 8, 9, 10, -1, -1]
    ends = [2, 6]
    used = [3, 160]
    page_rows, topk = 128, 32
    request_pages = [[11, 0, 0], [21, 22, 0]]
    device_positions = torch.tensor(positions, dtype=torch.int64, device="npu")
    device_slots = torch.tensor(slots, device="npu")
    metadata = SimpleNamespace(
        block_table=torch.tensor(request_pages, dtype=torch.int32, device="npu"),
        query_start_loc=torch.tensor([0, *ends], dtype=torch.int32, device="npu"),
        cache_seq_lens=torch.tensor(used, dtype=torch.int32, device="npu"),
        num_reqs=len(ends),
    )
    lengths = torch.empty(len(positions), dtype=torch.int32, device="npu") if with_lengths else None
    spans = [(0, 1), (1, 4), (4, len(positions))] if split else [(0, len(positions))]
    chunks = [
        build_mqa_rows(
            device_positions[start:end],
            device_slots[start:end] if use_slots else None,
            metadata,
            topk,
            lengths[start:end] if lengths is not None else None,
            ratio,
            page_rows,
            row_offset=start,
        )
        for start, end in spans
    ]
    visible, owners, pages = (torch.cat(parts) for parts in zip(*chunks))

    expected_visible, expected_owners, expected_pages = [], [], []
    for row, (position, slot) in enumerate(zip(positions, slots)):
        owner = next((req for req, end in enumerate(ends) if row < end), None)
        bound = min((position + 1) // ratio, used[owner]) if owner is not None and (not use_slots or slot >= 0) else 0
        expected_visible.append(bound)
        if owner is not None and bound > 0:
            expected_owners.append(owner)
            count = (used[owner] + page_rows - 1) // page_rows
            expected_pages.append(request_pages[owner][:count])
        else:
            expected_owners.append(len(ends) + row)
            expected_pages.append([])
    assert visible.tolist() == expected_visible
    assert owners.tolist() == expected_owners
    for actual, expected in zip(pages.tolist(), expected_pages):
        assert actual[: len(expected)] == expected
    if lengths is not None:
        assert lengths.tolist() == [min(topk, length) for length in expected_visible]


@pytest.mark.parametrize(("page_rows", "pitch"), [(64, 512), (128, 512), (64, 6144)])
def test_gather_c2_prefill_padded_pages(page_rows, pitch):
    pytest.importorskip("vllm_ascend.models.deepseek_v41.flashmla_kv.cache")
    from vllm_ascend.ops.triton.paged_mqa_rows import gather_c2_prefill

    raw = torch.randint(0, 256, (5, page_rows * 68 + 32), dtype=torch.uint8)
    cache = raw.npu()[:, : page_rows * 68].view(5, page_rows, 1, 68)
    # The larger pitch enables four-page loads. Also exercise shared, partial and unused pages.
    pages = [[3, 1, 4, 2, 0], [3, 4, -1, -1, -1], [2, -1, -1, -1, -1]]
    used = [4 * page_rows + 2 if pitch > 512 else page_rows + 2, page_rows + 1, 6]
    table = torch.full((3, 8), -1, dtype=torch.int32, device="npu")
    table[:, :5] = torch.tensor(pages, dtype=torch.int32, device="npu")
    metadata = SimpleNamespace(
        block_table=table[:, :5],
        query_start_loc=torch.tensor([0, 3, 5, 7], dtype=torch.int32, device="npu"),
        cache_seq_lens=torch.tensor(used, dtype=torch.int32, device="npu"),
        num_reqs=3,
    )
    positions = torch.tensor([0, 1, 2 * used[0] - 1, 9, 2 * page_rows + 5, 2, 11], device="npu")
    lengths = torch.empty(7, dtype=torch.int32, device="npu")
    (keys, scales), starts, stops, visible = gather_c2_prefill(cache, positions, metadata, pitch, 4, lengths)
    expected = [0, 1, used[0], 5, used[1], 1, 6]
    assert starts.tolist() == [0, 0, 0, pitch, pitch, 2 * pitch, 2 * pitch]
    assert (stops - starts).tolist() == visible.tolist() == expected
    assert lengths.tolist() == [min(x, 4) for x in expected]
    assert scales.stride() == (1, 3 * pitch)
    for req, count in enumerate(used):
        rows = slice(req * pitch, req * pitch + count)
        blocks = raw[pages[req][: (count + page_rows - 1) // page_rows]]
        torch.testing.assert_close(
            keys[rows].cpu(), blocks[:, : page_rows * 64].reshape(-1, 64)[:count].view(torch.int8)
        )
        torch.testing.assert_close(
            scales[rows].cpu(), blocks[:, page_rows * 64 : page_rows * 68].reshape(-1, 4)[:count].view(torch.int16)
        )


def test_contiguous_c2_matches_paged_across_request_and_chunk_boundaries(monkeypatch):
    pytest.importorskip("vllm_ascend.models.deepseek_v41.flashmla_kv.cache")
    pytest.importorskip("deep_select")
    pytest.importorskip("deep_gemm")
    from vllm_ascend.models.deepseek_v41 import indexer

    rng = torch.Generator().manual_seed(451)
    tokens = 8193
    raw = torch.randint(0, 256, (100, 64 * 68 + 32), generator=rng, dtype=torch.uint8)
    raw[:, 4096:4352].random_(124, 130, generator=rng)
    cache = raw.npu()[:, :4352].view(100, 64, 1, 68)
    pages = torch.randperm(100, generator=rng, dtype=torch.int32).reshape(2, 50)
    metadata = SimpleNamespace(
        block_table=pages.npu(),
        query_start_loc=torch.tensor([0, 4095, tokens], dtype=torch.int32, device="npu"),
        cache_seq_lens=torch.tensor([3200, 2049], dtype=torch.int32, device="npu"),
        num_reqs=2,
        max_cache_seq_len=3200,
    )
    positions = torch.cat([torch.arange(2305, 6400), torch.arange(4098)]).npu()
    query = torch.randint(0, 256, (tokens, 32, 64), generator=rng, dtype=torch.uint8).npu()
    scale = torch.randint(125, 130, (tokens, 32, 4), generator=rng, dtype=torch.uint8).npu()
    weights = torch.randn(tokens, 32, generator=rng).npu()
    lengths = torch.empty(tokens, dtype=torch.int32, device="npu")
    output = torch.empty((tokens, 512), dtype=torch.int32, device="npu")

    def select():
        result = indexer.select_c2_mqa(cache, query, scale, weights, positions, None, metadata, 4096, output, lengths)
        assert result is output
        return output.cpu().sort(1).values

    with patch.object(indexer, "_paged_logits", side_effect=AssertionError("unexpected paged fallback")):
        actual = select()
    expected_lengths = ((positions.cpu() + 1) // 2).clamp(max=512).int()
    torch.testing.assert_close(lengths.cpu(), expected_lengths)
    monkeypatch.setattr(indexer, "_C2_GATHER_BYTES", 0)
    torch.testing.assert_close(actual, select())


@pytest.mark.parametrize("ratio", [1, 2])
def test_mixed_mqa_matches_separate_decode_and_prefill(ratio):
    pytest.importorskip("deep_select")
    pytest.importorskip("deep_gemm")
    from vllm_ascend.models.deepseek_v41 import indexer

    # Request 0 extends a cached prefix by one token. Request 1 crosses a page.
    rng = torch.Generator().manual_seed(133)
    positions = torch.cat([torch.tensor([20124]), torch.arange(503, 522)])
    tokens = positions.numel()
    rows = 128 // ratio
    pages = 160
    table = torch.randperm(2 * pages, dtype=torch.int32, generator=rng).reshape(2, pages)
    raw = torch.randint(256, (2 * pages, rows * 68 + 32), generator=rng, dtype=torch.uint8)
    raw[:, rows * 64 : rows * 68].random_(124, 130, generator=rng)
    raw = raw.npu()
    cache = raw[:, : rows * 64].view(-1, rows, 1, 64), raw[:, rows * 64 : rows * 68].view(-1, rows, 1, 4)
    query = torch.randint(256, (tokens, 32, 64), generator=rng, dtype=torch.uint8)
    scale = torch.randint(125, 130, (tokens, 32, 4), generator=rng, dtype=torch.uint8)
    weights = torch.randn(tokens, 32, generator=rng)

    def select(first, last):
        offsets = [0, 1, tokens]
        part = slice(offsets[first], offsets[last])
        pos = positions[part].npu()
        size = pos.numel()
        used = [20125 // ratio, 522 // ratio][first:last]
        metadata = SimpleNamespace(
            block_table=table[first:last].npu(),
            query_start_loc=torch.tensor(
                [x - part.start for x in offsets[first : last + 1]], device="npu", dtype=torch.int32
            ),
            cache_seq_lens=torch.tensor(used, device="npu", dtype=torch.int32),
            num_reqs=last - first,
            max_cache_seq_len=max(used),
            storage_block_size=rows,
        )
        slots = torch.zeros_like(pos) if last == 1 else None
        inputs = query[part].npu(), scale[part].npu(), weights[part].npu(), pos, slots, metadata, 32768 // ratio
        output = torch.empty((size, 512), dtype=torch.int32, device="npu")
        lengths = torch.empty((size, 1), dtype=torch.int32, device="npu")
        expected = ((positions[part] + 1) // ratio).clamp_max(512).int()
        if ratio == 2:
            result = indexer.select_c2_mqa(indexer.page_view(cache, rows), *inputs, output, lengths)
            assert result is output
            torch.testing.assert_close(lengths.cpu().flatten(), expected)
            return [result.cpu().sort(1).values]
        shared = SimpleNamespace(
            topk_indices=output,
            topk_lengths=lengths,
            candidates=torch.empty((size, 1, 2048), dtype=torch.int32, device="npu"),
        )
        results = []
        for layer in (20, 24, 28):
            selected = indexer.select_c1_mqa(cache, "index_k", layer, layer == 20, 8, *inputs, shared)
            assert selected is not None
            torch.testing.assert_close(lengths.cpu().flatten(), expected)
            results.append(selected.cpu().sort(1).values)
        return [shared.candidates.cpu(), *results]

    for mixed, decode, prefill in zip(select(0, 2), select(0, 1), select(1, 2), strict=True):
        torch.testing.assert_close(mixed, torch.cat([decode, prefill]))
