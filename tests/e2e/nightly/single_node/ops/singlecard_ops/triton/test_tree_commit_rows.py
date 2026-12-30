# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest
import torch
import torch_npu  # noqa: F401
from vllm.triton_utils import triton

from vllm_ascend.worker.v2.spec_decode.tree_utils.commit import _commit_rows


def test_commit_rows_moves_accepted_kv_rows():
    """Each accepted depth moves its node's KV row into the depth slot; nodes
    already at their depth stay put."""
    rows, width, block, pages, features = 2, 5, 2, 12, 6
    cache = torch.arange(pages * block * features, dtype=torch.float32).view(pages, block, features).clone()
    starts = torch.tensor([0, 6], dtype=torch.int32)
    # Row 0's accepted path holds nodes 1, 2, 4 and 5 (moves at depths 3 and 4);
    # row 1's path moves node 2 into depth 1 and keeps the rest in place.
    path = torch.tensor(
        [
            [0, 1, 2, 4, 5],
            [0, 2, 2, 3, 4],
        ],
        dtype=torch.int32,
    )
    # Flat per-token page ids: slot start+node names the node's page.
    slots = torch.arange(pages * block, dtype=torch.int32)

    expected = cache.clone()
    cache_npu = cache.npu()
    device_slots = slots.npu()
    device_starts = starts.npu()
    device_path = path.npu()
    _commit_rows[(rows, triton.cdiv(cache.stride(1), 256))](
        cache_npu,
        device_slots,
        device_starts,
        device_path,
        cache.stride(0),
        cache.shape[1],
        cache.stride(1),
        width,
        256,
    )

    slots_np = slots.tolist()
    for row in range(rows):
        start = int(starts[row])
        for depth in range(1, width):
            node = int(path[row, depth])
            if node > depth:
                src, dst = slots_np[start + node], slots_np[start + depth]
                expected[dst // block, dst % block] = expected[src // block, src % block]

    torch.testing.assert_close(cache_npu.cpu(), expected, rtol=0, atol=0)
