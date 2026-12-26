# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest
import torch
import torch_npu  # noqa: F401

from vllm_ascend.device.hardware_profile import HardwareCapability, get_current_hardware_profile
from vllm_ascend.ops.triton.glm5_next_cann_keypool import try_build_dcp_pool_selection


@pytest.fixture(autouse=True)
def require_a2():
    if not get_current_hardware_profile().supports(HardwareCapability.GLM_KPOOL_DCP_SELECTION):
        pytest.skip("DCP pool-selection fusion is enabled on A2")


def reference(positions, ends, table, ratio, size, rank, interleave):
    lengths = []
    output = []
    for row, position in enumerate(positions.tolist()):
        owner = next((i for i, end in enumerate(ends.tolist()) if end >= row + 1), len(ends))
        if owner == len(ends):
            count = 0
        else:
            pools = (position + 1) // ratio
            cycles, tail = divmod(pools, size * interleave)
            count = cycles * interleave + min(interleave, max(0, tail - rank * interleave))
        block_row = table[min(owner, len(ends) - 1)].clone()
        if count == 0:
            block_row[0] = 0
        lengths.append(count)
        output.append(block_row)
    return torch.tensor(lengths, dtype=torch.int64), torch.stack(output)


@pytest.mark.parametrize(
    "ratio,size,rank,interleave,cols",
    [(2, 2, 0, 3, 1), (4, 4, 1, 32, 129), (8, 8, 7, 16, 512), (16, 2, 1, 64, 2048)],
)
def test_dcp_pool_selection(ratio, size, rank, interleave, cols):
    positions = torch.tensor([0, ratio - 1, ratio * interleave - 1, ratio * interleave, 100001, -77, 200001])
    ends = torch.tensor([0, 4, 4, 5, 5], dtype=torch.int64)
    # Simulate the local DCP table sliced from a wider global backing tensor.
    backing = torch.arange(1, 5 * (cols + 9) + 1, dtype=torch.int32).reshape(5, cols + 9)
    table = backing[:, :cols]
    expected, expected_table = reference(positions, ends, table, ratio, size, rank, interleave)
    positions, ends = positions.npu(), ends.npu()
    table = backing.npu()[:, :cols]
    lengths = torch.full_like(positions, -5)
    visible = torch.full((len(positions),), -5, dtype=torch.int32, device=positions.device)
    output = torch.empty((len(positions), cols), dtype=torch.int32, device=positions.device)
    assert try_build_dcp_pool_selection(positions, ends, table, lengths, visible, output, ratio, size, rank, interleave)
    torch.testing.assert_close(lengths.cpu(), expected, rtol=0, atol=0)
    torch.testing.assert_close(visible.cpu(), expected.int(), rtol=0, atol=0)
    torch.testing.assert_close(output.cpu(), expected_table, rtol=0, atol=0)


def test_dcp_pool_selection_graph_refresh():
    positions = torch.tensor([3, 7, 131, 511, 10000, 9999], dtype=torch.int64, device="npu")
    ends = torch.tensor([0, 4, 4, 5], dtype=torch.int64, device="npu")
    table = torch.arange(1, 4 * 128 + 1, dtype=torch.int32, device="npu").reshape(4, 128)
    lengths = torch.empty_like(positions)
    visible = torch.empty_like(positions, dtype=torch.int32)
    output = torch.empty((6, 128), dtype=torch.int32, device="npu")

    def run():
        return try_build_dcp_pool_selection(positions, ends, table, lengths, visible, output, 4, 2, 1, 32)

    assert run()
    torch.npu.synchronize()
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        assert run()

    for new_ends in ([2, 2, 3, 3], [0, 0, 0, 0], [1, 1, 4, 6]):
        positions.add_(127)
        ends.copy_(torch.tensor(new_ends))
        table.add_(1000)
        graph.replay()
        expected, expected_table = reference(positions.cpu(), ends.cpu(), table.cpu(), 4, 2, 1, 32)
        torch.testing.assert_close(lengths.cpu(), expected, rtol=0, atol=0)
        torch.testing.assert_close(visible.cpu(), expected.int(), rtol=0, atol=0)
        torch.testing.assert_close(output.cpu(), expected_table, rtol=0, atol=0)


def test_dcp_pool_selection_fallback_preserves_buffers():
    positions = torch.ones(4, dtype=torch.int64, device="npu")
    ends = torch.tensor([4], dtype=torch.int64, device="npu")
    table = torch.ones((1, 8), dtype=torch.int32, device="npu")
    lengths = torch.full_like(positions, -1)
    visible = torch.full_like(positions, -1, dtype=torch.int32)
    output = torch.full((4, 8), -1, dtype=torch.int32, device="npu")
    for inputs in ((positions.int(), ends, table), (positions, ends[:0], table), (positions, ends, table.long())):
        assert not try_build_dcp_pool_selection(*inputs, lengths, visible, output, 4, 2, 0, 32)
        assert torch.all(lengths == -1) and torch.all(visible == -1) and torch.all(output == -1)
