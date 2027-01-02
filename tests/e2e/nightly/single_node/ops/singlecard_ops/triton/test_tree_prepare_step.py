# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import numpy as np
import torch
import torch_npu  # noqa: F401

from vllm_ascend.worker.v2.spec_decode.tree_utils.tree import _prepare_step_kernel, packed_rows


def test_prepare_step_builds_topology_for_decode_rows():
    """Decode rows get columns, conv windows and history prefixes; a causal
    prefill row writes nothing."""
    rows, slots, width = 3, 8, 5
    # Row 1 is a causal prefill (group -1); rows 0 and 2 verify trees.
    counts = np.array([3, -1, 2], dtype=np.int64)
    parents = torch.tensor(
        [
            [-1, 0, 1, 1, -1, -1, -1, -1],
            [-1, 0, 0, 2, -1, -1, -1, -1],
            [-1, 0, 1, 2, 3, -1, -1, -1],
        ],
        dtype=torch.int32,
    )
    mapping = torch.tensor([1, 0, 0], dtype=torch.int32)
    qsl = torch.tensor([0, 4, 7, 10], dtype=torch.int32)
    packed = torch.from_numpy(packed_rows(counts))
    history = torch.tensor([[4, 3, 2, 1], [8, 7, 6, 5]], dtype=torch.int32)

    groups = 2
    columns = torch.full((groups, slots), -3, dtype=torch.int32, device="npu")
    windows = torch.full((8, width), -4, dtype=torch.int32, device="npu")
    prefix = torch.full((groups, width - 1), -5, dtype=torch.int32, device="npu")
    device_parents = parents.npu()
    device_mapping = mapping.npu()
    device_qsl = qsl.npu()
    device_packed = packed.npu()
    device_history = history.npu()
    _prepare_step_kernel[(rows, int(np.diff(qsl.tolist()).max()))](
        device_parents,
        device_mapping,
        device_qsl,
        device_packed,
        device_history,
        columns,
        windows,
        prefix,
        slots,
        width,
    )

    expected_columns = torch.full((groups, slots), -3, dtype=torch.int32)
    expected_windows = torch.full((8, width), -4, dtype=torch.int32)
    expected_prefix = torch.full((groups, width - 1), -5, dtype=torch.int32)
    packed_np = packed.numpy().tolist()
    parents_np = parents.tolist()
    qsl_np = qsl.tolist()
    for row in range(rows):
        start, end = qsl_np[row], qsl_np[row + 1]
        size = end - start
        group, offset = packed_np[row]
        for node in range(size):
            if group < 0:
                continue
            request = int(mapping[row])
            prior = history[request].tolist()
            if node == 0:
                expected_prefix[group] = torch.tensor(prior)
            expected_columns[group, node] = (
                max(prior[width - 2] - (width - 2), 0) if node == 0 else parents_np[row][node]
            )
            ancestor = node
            for dist in range(width):
                expected_windows[offset + node, width - 1 - dist] = offset + ancestor if ancestor >= 0 else ancestor
                ancestor = parents_np[row][max(ancestor, 0)] if ancestor >= 0 else ancestor - 1

    torch.testing.assert_close(columns.cpu(), expected_columns, rtol=0, atol=0)
    torch.testing.assert_close(windows.cpu(), expected_windows, rtol=0, atol=0)
    torch.testing.assert_close(prefix.cpu(), expected_prefix, rtol=0, atol=0)
