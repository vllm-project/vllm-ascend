# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from types import SimpleNamespace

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
