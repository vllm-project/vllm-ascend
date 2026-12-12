# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from itertools import accumulate

import pytest
import torch

from vllm_ascend.ops.triton.dsv41_flashmla_prefill import PrefillPlan, build_prefill_plan, pack_prefill_indices
from vllm_ascend.utils import AscendDeviceType, get_ascend_device_type

pytestmark = pytest.mark.skipif(get_ascend_device_type() != AscendDeviceType.A5, reason="Requires Ascend A5")

_DEVICE = "npu:0"
_WINDOW = 128
_EXTENDED_CONTEXT = 131072


def _strided_npu(values: torch.Tensor) -> torch.Tensor:
    return torch.stack((values, values), dim=-1).to(_DEVICE)[..., 0]


def _append_segments(segments, page_table, page_rows, first, end, dest):
    for row in range(first, end):
        page, local_row = divmod(row, page_rows)
        if row == first or local_row == 0:
            segments.append([int(page_table[page]), local_row, local_row, dest + row - first])
        segments[-1][2] = local_row + 1


@pytest.mark.parametrize(
    "ratio,long_page_rows,first_req,last_req",
    [(0, 128, 0, 5), (1, 128, 1, 4), (2, 64, 1, 5), (128, 128, 0, 5)],
    ids=["swa-only", "ratio-1-subgroup", "ratio-2-multi-tile", "ratio-128"],
)
def test_build_prefill_plan(ratio, long_page_rows, first_req, last_req):
    query_lengths = [1, 131, 0, 79, 514]
    seq_lens = [31, _EXTENDED_CONTEXT, 77, _EXTENDED_CONTEXT + 7, 4097]
    query_starts = list(accumulate(query_lengths, initial=0))
    num_pages = (max(seq_lens) + long_page_rows - 1) // long_page_rows
    swa_pages = torch.arange(1, 1 + len(seq_lens) * num_pages, dtype=torch.int32).reshape(len(seq_lens), num_pages)
    long_pages = swa_pages.flip(1) + num_pages

    group, expected_geometry = [], []
    expected_swa, expected_long = [], []
    dest = 0
    for req in range(first_req, last_req):
        start_row, end_row = query_starts[req : req + 2]
        end = seq_lens[req]
        first = max(0, end - query_lengths[req] - _WINDOW + 1)
        if start_row == end_row:
            expected_geometry.append((first, first, dest, 0))
            continue

        long_rows = end // ratio if ratio else 0
        group.append((req, start_row, end_row, first, end, long_rows))
        expected_geometry.append((first, end, dest, long_rows))
        _append_segments(expected_swa, swa_pages[req], 128, first, end, dest)
        dest += end - first
        _append_segments(expected_long, long_pages[req], long_page_rows, 0, long_rows, dest)
        dest += long_rows

    plan = build_prefill_plan(
        torch.tensor(query_starts, dtype=torch.int32, device=_DEVICE),
        torch.tensor(seq_lens, dtype=torch.int32, device=_DEVICE),
        _strided_npu(swa_pages),
        _strided_npu(long_pages) if ratio else None,
        group,
        _WINDOW,
        ratio,
        128,
        long_page_rows,
    )
    assert torch.equal(plan.geometry.cpu(), torch.tensor(expected_geometry, dtype=torch.int32))
    assert torch.equal(plan.swa_segments.cpu(), torch.tensor(expected_swa, dtype=torch.int32))
    if ratio:
        assert torch.equal(plan.long_segments.cpu(), torch.tensor(expected_long, dtype=torch.int32))
    else:
        assert plan.long_segments is None


@pytest.mark.parametrize(
    "ratio,rows,index_dtype,use_lengths",
    [
        (0, 19, torch.int32, True),
        (2, 4096, torch.int32, True),
        (2, 4096, torch.int64, False),
        (128, 33, torch.int64, True),
    ],
    ids=["swa-only", "ratio-2-wide-int32", "ratio-2-wide-int64", "ratio-128"],
)
def test_pack_prefill_indices(ratio, rows, index_dtype, use_lengths):
    first_req = 1
    first_row = 7
    half = rows // 2
    query_starts = [0, first_row, first_row + half, first_row + half, first_row + rows]
    first_a, first_b = 4093, 3073
    swa_rows_a, swa_rows_b = half + _WINDOW - 1, rows - half + _WINDOW - 1
    long_rows_a = (first_a + swa_rows_a) // ratio if ratio else 0
    long_rows_b = (first_b + swa_rows_b) // ratio if ratio else 0
    second_offset = swa_rows_a + long_rows_a
    geometry = [
        [first_a, first_a + swa_rows_a, 0, long_rows_a],
        [0, 0, second_offset, 0],
        [first_b, first_b + swa_rows_b, second_offset, long_rows_b],
    ]

    swa_width = _WINDOW
    long_width = 513 if ratio else 0
    width = ((swa_width + long_width + 63) // 64) * 64
    generator = torch.Generator().manual_seed(20261213)
    swa = torch.empty((rows, swa_width), dtype=index_dtype)
    long = torch.empty((rows, long_width), dtype=index_dtype) if ratio else None
    swa_lens = torch.arange(rows, dtype=torch.int32) % (swa_width + 1)
    long_lens = torch.arange(rows, dtype=torch.int32) % (long_width + 1) if ratio else None
    expected = torch.full((rows, width), -1, dtype=torch.int32)
    for row_span, request in ((slice(0, half), geometry[0]), (slice(half, rows), geometry[2])):
        first, end, offset, long_end = request
        swa_part = swa[row_span]
        swa_part.random_(first - 2, end + 2, generator=generator)
        swa_part[:, :4] = torch.tensor([-1, first, end - 1, end])
        valid = (swa_part >= first) & (swa_part < end)
        if use_lengths:
            valid &= torch.arange(swa_width) < swa_lens[row_span, None]
        expected[row_span, :swa_width] = torch.where(valid, swa_part - first + offset, -1)
        if long is not None:
            long_part = long[row_span]
            long_part.random_(-2, long_end + 2, generator=generator)
            long_part[:, :4] = torch.tensor([-1, 0, long_end - 1, long_end])
            valid = (long_part >= 0) & (long_part < long_end)
            if use_lengths:
                valid &= torch.arange(long_width) < long_lens[row_span, None]
            expected[row_span, swa_width : swa_width + long_width] = torch.where(
                valid, long_part + offset + end - first, -1
            )

    empty_segments = torch.empty((0, 4), dtype=torch.int32, device=_DEVICE)
    plan = PrefillPlan(torch.tensor(geometry, dtype=torch.int32, device=_DEVICE), empty_segments, None, ())
    output = torch.full((rows, width + 3), -99, dtype=torch.int32, device=_DEVICE)
    pack_prefill_indices(
        _strided_npu(swa),
        _strided_npu(swa_lens) if use_lengths else None,
        _strided_npu(long) if long is not None else None,
        _strided_npu(long_lens) if long_lens is not None and use_lengths else None,
        torch.tensor(query_starts, dtype=torch.int32, device=_DEVICE),
        plan,
        first_req,
        first_row,
        output[:, :width],
    )
    actual = output.cpu()
    assert torch.equal(actual[:, :width], expected)
    assert torch.all(actual[:, width:] == -99)
