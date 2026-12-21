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


def test_paged_mqa_rows_warmup_covers_unseen_chunks():
    from vllm_ascend.ops.triton.paged_mqa_rows import _paged_mqa_rows_kernel, build_mqa_rows
    from vllm_ascend.ops.triton.paged_mqa_rows_warmup import _ROWS

    table = torch.arange(17 * 12, device="npu", dtype=torch.int32).view(17, 12)[:, :9]
    positions = torch.arange(17 * 8, device="npu", dtype=torch.int64)
    lengths = torch.empty_like(positions, dtype=torch.int32)
    metadata = SimpleNamespace(
        block_table=table,
        query_start_loc=torch.arange(18, device="npu", dtype=torch.int32) * 8,
        cache_seq_lens=torch.full((17,), 17, device="npu", dtype=torch.int32),
    )
    for ratio in (1, 2):
        _ROWS.warmup(max_reqs=17, pages=9, stride=12, topk=32, ratio=ratio, page_rows=128 // ratio)
    # A disk hit can still hide an unprimed in-process specialization.
    cache = _paged_mqa_rows_kernel.device_caches[torch.npu.current_device()][0]
    before = set(cache)
    assert before
    for requests in (1, 2, 3, 4, 5, 6, 7, 15, 16, 17):
        metadata.num_reqs = requests
        modes = ((1, False, True), (1, False, False), (2, False, True), (1, True, True), (2, True, True))
        for ratio, use_slots, write_lengths in modes:
            start = 8 if requests > 1 else 0
            stop = 8 * requests - 1
            pos = positions[start:stop]
            visible, owners, _ = build_mqa_rows(
                pos,
                pos if use_slots else None,
                metadata,
                32,
                lengths[start:stop] if write_lengths else None,
                ratio,
                128 // ratio,
                row_offset=start,
            )
            assert owners.tolist() == [i // 8 if (i + 1) // ratio else requests + i for i in range(start, stop)]
            assert visible.tolist() == [min((i + 1) // ratio, 17) for i in range(start, stop)]
    assert set(cache) == before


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
