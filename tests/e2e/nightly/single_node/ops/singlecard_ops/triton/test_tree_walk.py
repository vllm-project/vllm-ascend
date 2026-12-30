# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest
import torch
import torch_npu  # noqa: F401
from vllm.triton_utils import triton

from vllm_ascend.worker.v2.spec_decode.tree.rejection_sampler import _walk


@pytest.mark.parametrize(
    ("active", "stop_reason"),
    [
        ([True, True, False], "mismatch"),
        ([True, True, False], "width-exhausted"),
    ],
)
def test_walk_follows_matching_children(active, stop_reason):
    """The walk stores each accepted target and descends to the smallest
    matching child; inactive rows keep zero sizes."""
    rows, slots, width = 3, 6, 3
    parents = torch.tensor(
        [
            [-1, 0, 0, 1, 2, 2],
            [-1, 0, 1, 1, -1, -1],
            [-1, 0, 0, 0, 0, 0],
        ],
        dtype=torch.int32,
    )
    # Row 0: 0 -> 1 -> 3, then no child of 3 matches. Row 1: a full chain.
    tokens = torch.tensor(
        [
            [5, 5, 9, 5, 9, 9],
            [1, 1, 1, 1, 0, 0],
            [2, 2, 2, 2, 2, 2],
        ],
        dtype=torch.int64,
    )
    targets = torch.tensor(
        [
            [5, 5, 5, 9, 9, 9],
            [1, 1, 1, 1, 1, 1],
            [3, 3, 3, 3, 3, 3],
        ],
        dtype=torch.int32,
    )
    if stop_reason == "width-exhausted":
        # Row 0 becomes a full chain whose children all match, so the walk
        # stops at the width limit with a viable child remaining.
        parents[0] = torch.tensor([-1, 0, 1, 2, 3, 4], dtype=torch.int32)
        tokens[0] = torch.full((6,), 7, dtype=torch.int64)
        targets[0] = torch.full((6,), 7, dtype=torch.int32)
    cu = torch.tensor([0, 6, 12, 18], dtype=torch.int32)

    path = torch.full((rows, width), -1, dtype=torch.int32, device="npu")
    sampled = torch.zeros((rows, width), dtype=torch.int64, device="npu")
    sizes = torch.zeros(rows, dtype=torch.int32, device="npu")
    device_parents = parents.npu()
    device_tokens = tokens.reshape(-1).npu()
    device_targets = targets.reshape(-1).npu()
    device_cu = cu.npu()
    device_active = torch.tensor(active, dtype=torch.bool).npu()
    _walk[(rows,)](
        device_parents,
        device_tokens,
        device_targets,
        device_cu,
        device_active,
        path,
        sampled,
        sizes,
        slots,
        width,
        triton.next_power_of_2(slots),
    )

    expected_path = torch.full((rows, width), -1, dtype=torch.int32)
    expected_sampled = torch.zeros((rows, width), dtype=torch.int64)
    expected_sizes = torch.zeros(rows, dtype=torch.int32)
    parents_np, tokens_np, targets_np = parents.tolist(), tokens.tolist(), targets.tolist()
    for row in range(rows):
        if not active[row]:
            continue
        node, count = 0, 0
        while count < width and node < slots:
            target = targets_np[row][node]
            expected_sampled[row, count] = target
            expected_path[row, count] = node
            child = slots
            for candidate in range(1, slots):
                if parents_np[row][candidate] == node and tokens_np[row][candidate] == target:
                    child = candidate
                    break
            node = child
            count += 1
        expected_sizes[row] = count

    torch.testing.assert_close(path.cpu(), expected_path, rtol=0, atol=0)
    torch.testing.assert_close(sampled.cpu(), expected_sampled, rtol=0, atol=0)
    torch.testing.assert_close(sizes.cpu(), expected_sizes, rtol=0, atol=0)
