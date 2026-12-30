# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest
import torch
import torch_npu  # noqa: F401
from vllm.triton_utils import triton

from vllm_ascend.worker.v2.spec_decode.tree_utils.tree import _apply_parents


@pytest.mark.parametrize(
    ("counts", "mapping"),
    [
        ([4, 3, 5], [2, 0, 1]),
        ([1, 6, 2], [0, 1, 0]),
    ],
)
def test_apply_parents_scatters_rows_and_depths(counts, mapping):
    """The batch-ordered parents scatter by request slot and the depth walk
    rewrites each node's linear position to its root-to-node depth."""
    rows, slots = 3, 8
    parents_by_req = torch.tensor(
        [
            [-1, 0, 1, 1, 3, 4, 5, 6],
            [-1, 0, 0, 2, 2, 4, -1, -1],
            [-1, 0, 1, 2, 3, 1, 1, 2],
        ],
        dtype=torch.int32,
    )
    qsl = torch.tensor([0, 5, 9, 14], dtype=torch.int32)
    cu = torch.tensor([0, *torch.tensor(counts).cumsum(0).tolist()], dtype=torch.int32)
    positions = torch.arange(0, 2 * int(qsl[-1]), 2, dtype=torch.int32)

    dst = torch.full((rows, slots), -2, dtype=torch.int32, device="npu")
    positions_device = positions.clone().npu()
    device_parents = parents_by_req.npu()
    device_mapping = torch.tensor(mapping, dtype=torch.int32).npu()
    device_qsl = qsl.npu()
    device_cu = cu.npu()
    _apply_parents[(rows,)](
        device_parents,
        dst,
        device_mapping,
        device_qsl,
        device_cu,
        positions_device,
        slots,
        triton.next_power_of_2(slots),
    )

    expected_parents = torch.full((rows, slots), -2, dtype=torch.int32)
    expected_positions = positions.clone()
    for row in range(rows):
        count = counts[row]
        end = int(qsl[row + 1])
        req = mapping[row]
        for node in range(slots):
            valid = 0 < node < count and node < slots
            source = int(parents_by_req[req, node])
            parent = source if valid and 0 <= source < node else node - 1
            expected_parents[row, node] = parent
        for node in range(slots):
            valid = 0 < node < count and node < slots
            current = node if valid else 0
            depth = 0
            for _ in range(max(count - 1, 0)):
                depth += int(current > 0)
                current = max(int(expected_parents[row, current]), 0)
            if valid:
                expected_positions[end - count + node] += depth - node

    torch.testing.assert_close(dst.cpu(), expected_parents, rtol=0, atol=0)
    torch.testing.assert_close(positions_device.cpu(), expected_positions, rtol=0, atol=0)
