# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from types import SimpleNamespace

import pytest
import torch

from vllm_ascend.attention.context_parallel.sfa_dcp_utils import build_sfa_dcp_replicated_slot_mapping
from vllm_ascend.device.hardware_profile import HardwareCapability, get_current_hardware_profile
from vllm_ascend.ops.triton.sfa_dcp_slots import try_build_replicated_slots


def _reference(starts, positions, table, actual, capacity, page_size):
    result = [-1] * capacity
    for req, (start, end) in enumerate(zip(starts, starts[1:])):
        for token in range(start, min(end, actual)):
            page, offset = divmod(positions[token], page_size)
            result[token] = table[req, page].item() * page_size + offset
    return torch.tensor(result, dtype=torch.int32)


@pytest.fixture(autouse=True)
def _require_a2():
    if not get_current_hardware_profile().supports(HardwareCapability.SFA_DCP_REPLICATED_SLOTS):
        pytest.skip("Requires the fused replicated SFA DCP slot capability")


@pytest.mark.parametrize("dtype", [torch.int32, torch.int64])
@pytest.mark.parametrize("page_size", [32, 128, 512])
def test_replicated_slots(dtype, page_size):
    device = torch.device("npu:0")
    starts = [0, 0, 2, 2, 5, 5, 9]
    positions = [0, page_size + 1, 2 * page_size, 7, 1, page_size - 1, 31, 99, 7, -99999, -99999]
    table = torch.arange(6 * 11, dtype=torch.int32).reshape(6, 11)[:, :8]
    metadata = SimpleNamespace(
        num_reqs=6,
        num_input_tokens=len(positions),
        num_actual_tokens=10,
        query_start_loc=torch.tensor(starts, dtype=dtype, device=device),
        positions=torch.tensor(positions, dtype=dtype, device=device),
    )
    output = torch.full((17,), 123, dtype=torch.int32, device=device)
    table_npu = torch.arange(6 * 11, dtype=torch.int32, device=device).reshape(6, 11)[:, :8]
    assert try_build_replicated_slots(
        metadata.query_start_loc, metadata.positions, table_npu, output, 6, len(positions), 10, page_size, device
    )
    expected = _reference(starts, positions, table, 10, output.numel(), page_size)
    result = build_sfa_dcp_replicated_slot_mapping(metadata, table_npu, output, page_size, device)
    assert result is output
    torch.testing.assert_close(output.cpu(), expected, rtol=0, atol=0)

    # Non-power-of-two pages keep the existing tensor implementation.
    assert not try_build_replicated_slots(
        metadata.query_start_loc, metadata.positions, table_npu, output, 6, len(positions), 10, 96, device
    )


def test_replicated_slots_replay():
    device = torch.device("npu:0")
    table = torch.arange(4 * 8, dtype=torch.int32, device=device).reshape(4, 8)
    starts = torch.tensor([0, 2, 2, 5, 8], dtype=torch.int32, device=device)
    positions = torch.arange(12, dtype=torch.int64, device=device)
    output = torch.empty(16, dtype=torch.int32, device=device)
    metadata = SimpleNamespace(
        num_reqs=4, num_input_tokens=12, num_actual_tokens=9, query_start_loc=starts, positions=positions
    )

    def run():
        return build_sfa_dcp_replicated_slot_mapping(metadata, table, output, 128, device)

    run()
    torch.npu.synchronize()
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        run()
    for ends in ([0, 0, 4, 4, 7], [0, 1, 2, 3, 12], [0, 0, 0, 0, 0]):
        starts.copy_(torch.tensor(ends, dtype=starts.dtype, device=device))
        positions.add_(128)
        table.add_(11)
        output.fill_(123)
        graph.replay()
        expected = _reference(ends, positions.cpu().tolist(), table.cpu(), 9, 16, 128)
        torch.testing.assert_close(output.cpu(), expected, rtol=0, atol=0)
    metadata.num_actual_tokens = 0
    assert run() is output
    assert (output == -1).all().item()


@pytest.mark.parametrize("device_name", ["cpu", "npu:0"])
def test_replicated_slots_fallback(device_name):
    device = torch.device(device_name)
    metadata = SimpleNamespace(
        num_reqs=3,
        num_input_tokens=5,
        num_actual_tokens=4,
        query_start_loc=torch.tensor([0, 0, 2, 4], dtype=torch.int32, device=device),
        positions=torch.tensor([0, 96, 191, 5, -99999], dtype=torch.int64, device=device),
    )
    table = torch.arange(12, dtype=torch.int32, device=device).reshape(3, 4)
    output = torch.empty(7, dtype=torch.int32, device=device)
    expected = torch.tensor([384, 480, 959, 773, -1, -1, -1], dtype=torch.int32)
    result = build_sfa_dcp_replicated_slot_mapping(metadata, table, output, 96, device)
    assert result is output
    torch.testing.assert_close(result.cpu(), expected, rtol=0, atol=0)
