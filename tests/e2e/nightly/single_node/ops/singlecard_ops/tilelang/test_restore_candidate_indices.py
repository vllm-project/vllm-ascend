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
def test_restore_candidate_indices_graph_replay(block_size):
    from vllm_ascend.ops.tilelang.restore_candidate_indices import restore_candidate_indices_

    rows, topk, topk_blocks = 5, 512, 2048
    candidates_cpu = torch.full((rows, topk_blocks), -1, dtype=torch.int32)
    candidates_cpu[:, :3] = torch.tensor([0, 1, 4], dtype=torch.int32)
    indices_cpu = torch.full((rows, topk), -1, dtype=torch.int32)
    indices_cpu[:, :6] = torch.tensor(
        [0, block_size - 1, block_size, 2 * block_size + 3, 3 * block_size, topk_blocks * block_size]
    )
    candidates, indices = candidates_cpu.to("npu"), indices_cpu.to("npu")
    offsets = torch.zeros(rows, dtype=torch.int32, device="npu")

    restore_candidate_indices_(indices, candidates, offsets, block_size)
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        restore_candidate_indices_(indices, candidates, offsets, block_size)

    for step in range(2):
        if step:
            candidates_cpu[:, :3] += 1
        candidates.copy_(candidates_cpu)
        indices.copy_(indices_cpu)
        graph.replay()

        slot = indices_cpu // block_size
        candidate = candidates_cpu.gather(1, slot.clamp(0, topk_blocks - 1).long())
        expected_indices = torch.where(
            (indices_cpu >= 0) & (slot < topk_blocks) & (candidate >= 0),
            candidate * block_size + indices_cpu.remainder(block_size),
            -1,
        )
        torch.testing.assert_close(indices.cpu(), expected_indices, rtol=0, atol=0)
