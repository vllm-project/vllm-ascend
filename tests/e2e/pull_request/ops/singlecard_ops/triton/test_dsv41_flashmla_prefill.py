# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from itertools import accumulate

import pytest
import torch

from vllm_ascend.ops.triton.dsv41_flashmla_prefill import (
    PrefillPlan,
    PrefillRequestRange,
    build_prefill_plan,
    combine_prefill_indices,
)
from vllm_ascend.utils import AscendDeviceType, get_ascend_device_type

pytestmark = pytest.mark.skipif(get_ascend_device_type() != AscendDeviceType.A5, reason="Requires Ascend A5")

_WINDOW = 128


def _strided_npu(values: torch.Tensor) -> torch.Tensor:
    return torch.stack((values, values), dim=-1).npu()[..., 0]


def _append_segments(segments, page_table, page_rows, first, end, dest):
    for page in range(first // page_rows, (end + page_rows - 1) // page_rows):
        page_start = page * page_rows
        left = max(first, page_start)
        right = min(end, page_start + page_rows)
        segments.append([int(page_table[page]), left - page_start, right - page_start, dest + left - first])


@pytest.mark.parametrize(
    "ratio,long_page_rows,query_lengths,seq_lens,first_req,last_req",
    [
        pytest.param(0, 128, [1], [1], 0, 1, id="single-token"),
        pytest.param(2, 64, [128, 128], [128, 512], 0, 2, id="pcp-head-tail"),
        pytest.param(0, 128, [1, 2, 3], [127, 128, 129], 0, 3, id="window-boundary"),
        pytest.param(1, 128, [2, 127, 0, 129, 1], [3, 257, 0, 513, 1024], 1, 4, id="subgroup-empty-request"),
        pytest.param(2, 64, [1, 131, 0, 79, 514], [31, 131072, 77, 131079, 4097], 1, 5, id="multi-page-tile"),
        pytest.param(128, 128, [1, 4096], [127, 1048576], 0, 2, id="1m-compressed"),
    ],
)
def test_build_prefill_plan(ratio, long_page_rows, query_lengths, seq_lens, first_req, last_req):
    query_starts = list(accumulate(query_lengths, initial=0))
    num_pages = (max(seq_lens) + long_page_rows - 1) // long_page_rows
    swa_pages = torch.arange(1, 1 + len(seq_lens) * num_pages, dtype=torch.int32).reshape(len(seq_lens), num_pages)
    long_pages = swa_pages.flip(1) + num_pages

    group, expected_geometry = [], []
    expected_swa: list[list[int]] = []
    expected_long: list[list[int]] = []
    dest = 0
    for req in range(first_req, last_req):
        start_row, end_row = query_starts[req : req + 2]
        end = seq_lens[req]
        first = max(0, end - query_lengths[req] - _WINDOW + 1)
        if start_row == end_row:
            expected_geometry.append((first, first, dest, 0))
            continue

        long_rows = end // ratio if ratio else 0
        group.append(PrefillRequestRange(req, start_row, end_row, first, end, long_rows))
        expected_geometry.append((first, end, dest, long_rows))
        _append_segments(expected_swa, swa_pages[req], 128, first, end, dest)
        dest += end - first
        _append_segments(expected_long, long_pages[req], long_page_rows, 0, long_rows, dest)
        dest += long_rows

    plan = build_prefill_plan(
        torch.tensor(query_starts, dtype=torch.int32, device="npu"),
        torch.tensor(seq_lens, dtype=torch.int32, device="npu"),
        _strided_npu(swa_pages),
        _strided_npu(long_pages) if ratio else None,
        group,
        _WINDOW,
        ratio,
        128,
        long_page_rows,
    )
    torch.testing.assert_close(plan.geometry.cpu(), torch.tensor(expected_geometry, dtype=torch.int32))
    torch.testing.assert_close(plan.swa_segments.cpu(), torch.tensor(expected_swa, dtype=torch.int32))
    if ratio:
        assert plan.long_segments is not None
        torch.testing.assert_close(
            plan.long_segments.cpu(), torch.tensor(expected_long, dtype=torch.int32).reshape(-1, 4)
        )
    else:
        assert plan.long_segments is None


@pytest.mark.parametrize(
    "query_lengths,context_before,ratio,long_width,index_dtype,use_lengths",
    [
        pytest.param([1], 0, 0, 0, torch.int32, True, id="single-token"),
        pytest.param([7, 0, 12], 127, 0, 0, torch.int32, True, id="swa-only"),
        pytest.param([8] * 63 + [9], 127, 0, 0, torch.int64, True, id="swa-only-int64-64-requests"),
        pytest.param([129, 0, 128], 1024, 2, 256, torch.int64, True, id="int64-two-compressed-tiles"),
        pytest.param([1023, 0, 1024], 4093, 2, 513, torch.int32, True, id="2047-rows"),
        pytest.param([2048], 126976, 2, 512, torch.int32, False, id="full-row-single-request"),
        pytest.param([255] * 8 + [9], 126976, 2, 512, torch.int32, True, id="full-row-nine-requests"),
        pytest.param([1] * 16, 127, 2, 512, torch.int32, False, id="mixed-16-rows-16-requests"),
        pytest.param([1] * 17, 127, 2, 512, torch.int32, False, id="mixed-17-rows-17-requests"),
        pytest.param([2] * 32, 127, 0, 0, torch.int32, True, id="swa-only-64-rows-32-requests"),
        pytest.param([2] * 32 + [1], 127, 0, 0, torch.int32, True, id="swa-only-65-rows-33-requests"),
        pytest.param([8] * 63 + [9], 0, 2, 512, torch.int32, True, id="full-row-64-requests"),
        pytest.param([8] * 64 + [1], 0, 2, 512, torch.int32, True, id="column-tile-65-requests"),
        pytest.param([1023, 1025], 131072, 2, 513, torch.int32, True, id="2048-rows"),
        pytest.param([256] * 7 + [257], 3073, 2, 127, torch.int64, False, id="2049-rows-eight-requests"),
        pytest.param([256] * 8 + [1], 3073, 2, 127, torch.int64, False, id="2049-rows-nine-requests"),
        pytest.param([2000, 0, 2096], 4093, 2, 513, torch.int64, False, id="4096-rows"),
        pytest.param([3, 30], 1048000, 128, 65, torch.int64, True, id="long-context-page-tail"),
    ],
)
def test_combine_prefill_indices(query_lengths, context_before, ratio, long_width, index_dtype, use_lengths):
    first_req, first_row = 1, 7
    boundaries = list(accumulate(query_lengths, initial=0))
    rows = boundaries[-1]
    query_starts = [0, *(first_row + boundary for boundary in boundaries)]
    geometry = []
    offset = 0
    for request, query_len in enumerate(query_lengths):
        end = context_before + request + query_len
        first = max(0, end - query_len - _WINDOW + 1)
        long_end = end // ratio if ratio and query_len else 0
        end = end if query_len else first
        geometry.append([first, end, offset, long_end])
        offset += end - first + long_end

    swa_width = _WINDOW
    width = ((swa_width + long_width + 63) // 64) * 64
    generator = torch.Generator().manual_seed(20261213)
    swa = torch.empty((rows, swa_width), dtype=index_dtype)
    long = torch.empty((rows, long_width), dtype=index_dtype) if ratio else None
    swa_lens = torch.arange(rows, dtype=torch.int32) % (swa_width + 1)
    long_lens = torch.arange(rows, dtype=torch.int32) % (long_width + 1) if ratio else None
    expected = torch.full((rows, width), -1, dtype=torch.int32)
    for request, (first, end, offset, long_end) in enumerate(geometry):
        row_span = slice(boundaries[request], boundaries[request + 1])
        swa_part = swa[row_span]
        swa_part.random_(first - 2, end + 2, generator=generator)
        swa_part[:, :4] = torch.tensor([-1, first, end - 1, end])
        if index_dtype == torch.int64:
            # Both invalid indices alias a valid row when narrowed to int32.
            swa_part[:, 4:6] = torch.tensor([first + 2**32, first - 2**32], dtype=torch.int64)
        valid = (swa_part >= first) & (swa_part < end)
        if use_lengths:
            valid &= torch.arange(swa_width) < swa_lens[row_span, None]
        expected[row_span, :swa_width] = torch.where(valid, swa_part - first + offset, -1)
        if long is not None:
            long_part = long[row_span]
            long_part.random_(-2, long_end + 2, generator=generator)
            long_part[:, :4] = torch.tensor([-1, 0, long_end - 1, long_end])
            if index_dtype == torch.int64:
                # Both invalid indices alias a valid row when narrowed to int32.
                long_part[:, 4:6] = torch.tensor([2**32, -(2**32)], dtype=torch.int64)
            valid = (long_part >= 0) & (long_part < long_end)
            if use_lengths:
                assert long_lens is not None
                valid &= torch.arange(long_width) < long_lens[row_span, None]
            expected[row_span, swa_width : swa_width + long_width] = torch.where(
                valid, long_part + offset + end - first, -1
            )

    empty_segments = torch.empty((0, 4), dtype=torch.int32, device="npu")
    plan = PrefillPlan(torch.tensor(geometry, dtype=torch.int32, device="npu"), empty_segments, None, ())
    output = torch.full((rows, width + 3), -99, dtype=torch.int32, device="npu")
    combine_prefill_indices(
        _strided_npu(swa),
        _strided_npu(swa_lens) if use_lengths else None,
        _strided_npu(long) if long is not None else None,
        _strided_npu(long_lens) if long_lens is not None and use_lengths else None,
        torch.tensor(query_starts, dtype=torch.int32, device="npu"),
        plan,
        first_req,
        first_row,
        output[:, :width],
    )
    actual = output.cpu()
    torch.testing.assert_close(actual[:, :width], expected)
    assert torch.all(actual[:, width:] == -99)


def test_combined_indices_address_physical_kv_rows():
    # Distinct values identify every physical row, including across cache types.
    swa_kv = torch.arange(12).reshape(6, 2)
    compressed_kv = torch.arange(100, 108).reshape(4, 2)
    starts = torch.tensor([0, 1, 1, 2], dtype=torch.int32, device="npu")

    def device_int(values):
        return torch.tensor(values, dtype=torch.int32, device="npu")

    plan = build_prefill_plan(
        starts,
        device_int([6, 0, 5]),
        device_int([[4, 1, 5], [0, 0, 0], [3, 0, 2]]),
        device_int([[2, 0], [0, 0], [1, 3]]),
        [PrefillRequestRange(0, 0, 1, 2, 6, 3), PrefillRequestRange(2, 1, 2, 1, 5, 2)],
        window=4,
        ratio=2,
        swa_page_rows=2,
        long_page_rows=2,
    )
    indices = torch.empty((2, 5), dtype=torch.int32, device="npu")
    combine_prefill_indices(
        device_int([[2, 5, -1], [1, 4, 0]]),
        None,
        device_int([[0, 2], [1, 2]]),
        None,
        starts,
        plan,
        0,
        0,
        indices,
    )
    gathered = torch.full((13,), -99)
    assert plan.long_segments is not None
    for segments, cache in ((plan.swa_segments, swa_kv), (plan.long_segments, compressed_kv)):
        for page, left, right, dest in segments.cpu().tolist():
            gathered[dest : dest + right - left] = cache[page, left:right]
    indices = indices.cpu().long()
    actual = torch.where(indices == -1, -1, gathered[indices])
    assert actual.tolist() == [[2, 11, -1, 104, 100], [7, 4, -1, 103, -1]]
