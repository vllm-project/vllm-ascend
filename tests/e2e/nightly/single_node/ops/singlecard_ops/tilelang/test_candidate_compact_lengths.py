# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from importlib.util import find_spec

import pytest
import torch

from vllm_ascend.device.device_config import is_950
from vllm_ascend.ops.tilelang import HAS_TILELANG

pytestmark = pytest.mark.skipif(
    not (HAS_TILELANG and is_950() and find_spec("tile_kernels") is not None),
    reason="requires TileLang and tile_kernels on Ascend 950",
)


@pytest.mark.parametrize("block_size", [8, 16])
def test_candidate_compact_lengths_graph_replay(block_size):
    from vllm_ascend.ops.tilelang.candidate_compact_lengths import candidate_compact_lengths

    rows, topk_blocks = 5, 2048
    lengths_cpu = torch.tensor([0, block_size - 1, block_size, block_size + 3, 32803], dtype=torch.int32)
    candidates_cpu = torch.full((rows, topk_blocks), -1, dtype=torch.int32)
    candidates_cpu[:, :3] = torch.tensor([0, 1, 4], dtype=torch.int32)
    candidates, visible = candidates_cpu.to("npu"), lengths_cpu.to("npu")

    candidate_compact_lengths(candidates, visible, block_size)
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        compact = candidate_compact_lengths(candidates, visible, block_size)

    for step in range(2):
        if step:
            lengths_cpu = lengths_cpu.roll(1)
            candidates_cpu[:, :3] += 1
        visible.copy_(lengths_cpu)
        candidates.copy_(candidates_cpu)
        graph.replay()

        remaining = (lengths_cpu[:, None] - candidates_cpu * block_size).clamp(0, block_size)
        expected_compact = torch.where(candidates_cpu >= 0, remaining, 0).sum(dim=1, dtype=torch.int32)
        torch.testing.assert_close(compact.cpu(), expected_compact, rtol=0, atol=0)
