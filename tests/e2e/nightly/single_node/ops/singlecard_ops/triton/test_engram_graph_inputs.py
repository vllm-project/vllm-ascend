# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest
import torch
import torch_npu  # noqa: F401

from vllm_ascend.device.hardware_profile import HardwareCapability, get_current_hardware_profile
from vllm_ascend.ops.triton.engram_lookback import try_stage_graph_inputs


@pytest.mark.parametrize(
    "capacity,depth,mapping_dtype", [(32, 2, torch.int32), (129, 3, torch.int64), (1024, 2, torch.int64)]
)
def test_stage_graph_inputs(capacity, depth, mapping_dtype):
    if not get_current_hardware_profile().supports(HardwareCapability.ENGRAM_GRAPH_INPUT_STAGING):
        pytest.skip("Engram staging fusion is enabled on A2")

    tokens_cpu = torch.arange(capacity * 32, dtype=torch.int32).reshape(capacity, 32)
    computed_cpu = torch.arange(capacity, dtype=torch.int32) % 33
    tokens = tokens_cpu.npu()
    computed = computed_cpu.npu()
    mapping_cpu = torch.arange(capacity - 1, -1, -1, dtype=mapping_dtype)
    mapping = mapping_cpu.npu()
    count = capacity - 1
    query_cpu = torch.arange(count + 1, dtype=torch.int32) * 3
    query = query_cpu.npu()
    out = torch.empty((capacity, depth), dtype=torch.int32, device="npu")
    graph_query = torch.empty(capacity + 1, dtype=torch.int32, device="npu")
    graph_valid = torch.empty(1, dtype=torch.int32, device="npu")

    def stage():
        assert try_stage_graph_inputs(out, mapping, computed, tokens, count, query, graph_query, graph_valid, count * 3)

    def check():
        expected = torch.full((capacity, depth), -1, dtype=torch.int32)
        for row, req in enumerate(mapping_cpu[:count].tolist()):
            for offset in range(depth):
                pos = int(computed_cpu[req]) - 1 - offset
                if pos >= 0:
                    expected[row, offset] = tokens_cpu[req, pos]
        expected_query = torch.full((capacity + 1,), count * 3, dtype=torch.int32)
        expected_query[: count + 1] = query_cpu
        assert torch.equal(out.cpu(), expected)
        assert torch.equal(graph_query.cpu(), expected_query)
        assert graph_valid.item() == count * 3

    stage()
    check()
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        stage()
    mapping_cpu.copy_(mapping_cpu.roll(1))
    computed_cpu.copy_((computed_cpu + 2) % 33)
    query_cpu[1:-1] += 1
    mapping.copy_(mapping_cpu)
    computed.copy_(computed_cpu)
    query.copy_(query_cpu)
    graph.replay()
    check()
    count = 1
    query_cpu = torch.tensor([0, 3], dtype=torch.int32)
    query = query_cpu.npu()
    stage()
    check()
    assert not try_stage_graph_inputs(out, mapping, computed, tokens, 0, query, graph_query, graph_valid, 0)
    for invalid in (out.flatten(), out.unsqueeze(0)):
        assert not try_stage_graph_inputs(invalid, mapping, computed, tokens, 1, query, graph_query, graph_valid, 3)
    for invalid in (tokens.flatten(), tokens.unsqueeze(-1)):
        assert not try_stage_graph_inputs(out, mapping, computed, invalid, 1, query, graph_query, graph_valid, 3)
