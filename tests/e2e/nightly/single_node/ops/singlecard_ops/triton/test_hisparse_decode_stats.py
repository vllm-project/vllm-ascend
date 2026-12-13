# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Compare repeated resolver counter updates with an INT64 host reference."""

import pytest
import torch

pytest.importorskip("torch_npu")

from vllm_ascend.device.hardware_profile import HardwareCapability, get_current_hardware_profile  # noqa: E402
from vllm_ascend.ops.triton.hisparse import accumulate_resolver_stats  # noqa: E402


@pytest.mark.parametrize("rows", [1, 4, 8, 12, 24, 255, 256])
def test_hisparse_counter_carry_and_graph_replay(rows):
    if not get_current_hardware_profile().supports(HardwareCapability.HISPARSE_DECODE_STATS):
        pytest.skip("requires decode stats reduction")
    source = torch.randint(0, 32769, (rows, 8), dtype=torch.int32)
    initial = torch.tensor([2**32 - 1, 2**40 - 7], dtype=torch.int64)
    errors, stats = source.npu(), initial.npu()
    accumulate_resolver_stats(errors, stats)
    torch.testing.assert_close(stats.cpu(), initial + source[:, 1:3].long().sum(0), rtol=0, atol=0)
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        accumulate_resolver_stats(errors, stats)
    stats.copy_(initial)
    expected = initial.clone()
    for value in (source, torch.zeros_like(source), source.flip(0) + 1):
        errors.copy_(value)
        graph.replay()
        expected += value[:, 1:3].long().sum(0)
        torch.testing.assert_close(stats.cpu(), expected, rtol=0, atol=0)
