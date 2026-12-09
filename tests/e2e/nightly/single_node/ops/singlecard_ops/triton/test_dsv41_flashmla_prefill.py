# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import itertools

import pytest
import torch
import torch_npu  # noqa: F401

from vllm_ascend.models.deepseek_v41.flashmla_kv.prefill import build_plan, pack_indices

DEVICE = "npu:0"
PAGES = 32


def reference_segments(table, ranges, page_rows):
    result = []
    for req, first, end, base in ranges:
        for page in range(first // page_rows, (end + page_rows - 1) // page_rows):
            page_start = page * page_rows
            left = max(0, first - page_start)
            right = min(page_rows, end - page_start)
            result.append((int(table[req, page]), left, right, base + page_start + left - first))
    return torch.tensor(result, dtype=torch.int32).reshape(-1, 4)


def reference_indices(swa, swa_lengths, long, long_lengths, geometry, width):
    start, stop = geometry[0][1], geometry[-1][2]
    indices = torch.full((stop - start, width), -1, dtype=torch.int32)
    base = 0
    for _, row_start, row_end, first, end, long_rows in geometry:
        part = swa[row_start:row_end].to(torch.int32)
        mask = (part >= first) & (part < end) & (torch.arange(swa.shape[1]) < swa_lengths[row_start:row_end, None])
        indices[row_start - start : row_end - start, : swa.shape[1]] = torch.where(mask, part - first + base, -1)
        base += end - first
        if long is not None:
            part = long[row_start:row_end].to(torch.int32)
            mask = (part >= 0) & (part < long_rows)
            if long_lengths is not None:
                mask &= torch.arange(long.shape[1]) < long_lengths[row_start:row_end, None]
            indices[row_start - start : row_end - start, swa.shape[1] : swa.shape[1] + long.shape[1]] = torch.where(
                mask, part + base, -1
            )
        base += long_rows
    return indices


def cache(fmt, page_rows):
    from vllm_ascend.models.deepseek_v41.flashmla_kv.cache import write

    value = torch.empty((PAGES, page_rows, 1, fmt.bytes_per_token), dtype=torch.uint8, device=DEVICE)
    slots = torch.arange(PAGES * page_rows, dtype=torch.int32, device=DEVICE)
    input_kv = torch.randn((slots.numel(), fmt.num_elements), dtype=torch.bfloat16, device=DEVICE)
    write(value, slots, input_kv)
    return value


def check_prefill(ratio, page_rows, long_page_rows, window, first_req, last_req, mask_long, query_scale=1):
    from vllm_ascend.models.deepseek_v41.flashmla_kv.cache import V41_FORMAT, V41_FP4_FORMAT, gather

    lengths = [q * query_scale for q in (1, 130, 0, 79, 514, 0, 11)]
    seq_lens = [31, 131072, 77, 131079, 4097, 513, 123]
    starts = list(itertools.accumulate(lengths, initial=0))
    query = torch.tensor(starts, dtype=torch.int32, device=DEVICE)
    seq = torch.tensor(seq_lens, dtype=torch.int32, device=DEVICE)
    shape = (
        len(lengths),
        2 * ((max(seq_lens) + min(page_rows, long_page_rows) - 1) // min(page_rows, long_page_rows) + 1),
    )
    swa_table = torch.randint(PAGES, shape, dtype=torch.int32)[:, ::2]
    long_table = torch.randint(PAGES, shape, dtype=torch.int32)[:, 1::2]
    swa_pages = swa_table.contiguous().repeat_interleave(2, dim=1).to(DEVICE)[:, ::2]
    long_pages = long_table.contiguous().repeat_interleave(2, dim=1).to(DEVICE)[:, ::2]
    geometry, swa_ranges, long_ranges = [], [], []
    base = 0
    swa = torch.full((starts[-1], window), -1, dtype=torch.int64)
    swa_lengths = torch.zeros(starts[-1], dtype=torch.int64)
    long_dtype = torch.int64 if query_scale > 1 else torch.int32
    long = torch.full((starts[-1], 513), -1, dtype=long_dtype) if ratio else None
    long_lengths = torch.zeros(starts[-1], dtype=torch.int32) if ratio and mask_long else None
    for req, (q_len, end) in enumerate(zip(lengths, seq_lens)):
        if not q_len or not first_req <= req < last_req:
            continue
        row_start, row_end = starts[req : req + 2]
        first = max(0, end - q_len - window + 1)
        long_rows = end // ratio if ratio else 0
        geometry.append((req, row_start, row_end, first, end, long_rows))
        swa_ranges.append((req, first, end, base))
        base += end - first
        if long_rows:
            long_ranges.append((req, 0, long_rows, base))
            base += long_rows
        for row in range(row_start, row_end):
            position = end - q_len + row - row_start
            replay_start = end - q_len - window // 2 if req % 2 else 0
            replay_floor = max(0, position - window + 1, replay_start)
            items = torch.arange(replay_floor, position + 1)
            swa[row, : items.numel()] = items
            swa_lengths[row] = items.numel()
            if long is not None:
                long[row] = torch.randint(-2, long_rows + 9, (long.shape[1],))
                if long_lengths is not None:
                    long_lengths[row] = row % long.shape[1]

    plan = build_plan(
        query, seq, swa_pages, long_pages if ratio else None, geometry, window, ratio, page_rows, long_page_rows
    )
    expected_swa = reference_segments(swa_table, swa_ranges, page_rows)
    expected_long = reference_segments(long_table, long_ranges, long_page_rows)
    torch.testing.assert_close(plan.swa_segments.cpu(), expected_swa, rtol=0, atol=0)
    if ratio:
        torch.testing.assert_close(plan.long_segments.cpu(), expected_long, rtol=0, atol=0)
    start, stop = geometry[0][1], geometry[-1][2]
    width = ((swa.shape[1] + (long.shape[1] if ratio else 0) + 63) // 64) * 64
    output = torch.empty((stop - start, width), dtype=torch.int32, device=DEVICE)
    pack_indices(
        swa[start:stop].to(DEVICE),
        swa_lengths[start:stop].to(DEVICE),
        long[start:stop].to(DEVICE) if ratio else None,
        long_lengths[start:stop].to(DEVICE) if long_lengths is not None else None,
        query,
        plan,
        geometry[0][0],
        start,
        output,
    )
    expected_indices = reference_indices(swa, swa_lengths, long, long_lengths, geometry, width)
    torch.testing.assert_close(output.cpu(), expected_indices, rtol=0, atol=0)
    reference_kv = torch.empty((base, 512), dtype=torch.bfloat16, device=DEVICE)
    actual_kv = torch.empty_like(reference_kv)
    swa_cache = cache(V41_FORMAT, page_rows)
    gather(swa_cache, expected_swa.to(DEVICE), reference_kv)
    gather(swa_cache, plan.swa_segments, actual_kv)
    if ratio:
        long_cache = cache(V41_FP4_FORMAT, long_page_rows)
        gather(long_cache, expected_long.to(DEVICE), reference_kv)
        gather(long_cache, plan.long_segments, actual_kv)
    assert torch.isfinite(reference_kv).all().item()
    torch.testing.assert_close(actual_kv, reference_kv, rtol=0, atol=0)


@pytest.mark.parametrize(
    "params",
    [
        (0, 128, 128, 128, 0, 7, False),
        (1, 128, 128, 128, 1, 4, True),
        (2, 128, 64, 128, 1, 7, False),
        (128, 128, 128, 128, 0, 7, True),
        (2, 128, 64, 128, 1, 7, True, 4),
    ],
)
def test_flashmla_prefill_plan_matches_packed_kv_and_indices(params):
    pytest.importorskip("flash_mla_ascend")
    torch.manual_seed(20261210)
    check_prefill(*params)
