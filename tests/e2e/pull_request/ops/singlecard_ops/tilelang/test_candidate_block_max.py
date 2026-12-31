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
def test_candidate_block_max_graph_replay(block_size):
    from vllm_ascend.ops.tilelang.candidate_block_max import candidate_block_max

    rows, width = 5, 139264
    gen = torch.Generator().manual_seed(42)
    logits_cpu = torch.randn(rows, width, generator=gen).to(torch.bfloat16)
    lengths_cpu = torch.tensor([0, block_size - 1, block_size, block_size + 3, 32803], dtype=torch.int32)
    logits, visible = logits_cpu.to("npu"), lengths_cpu.to("npu")

    candidate_block_max(logits, visible, block_size)
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        scores, counts = candidate_block_max(logits, visible, block_size)

    for step in range(2):
        if step:
            logits_cpu = -logits_cpu
            lengths_cpu = lengths_cpu.roll(1)
        logits.copy_(logits_cpu)
        visible.copy_(lengths_cpu)
        graph.replay()

        expected_counts = (lengths_cpu + block_size - 1) // block_size
        torch.testing.assert_close(counts.cpu(), expected_counts, rtol=0, atol=0)
        scores_cpu = scores.cpu()
        for row, count in enumerate(expected_counts.tolist()):
            if count:
                end = (count - 1) * block_size
                row_scores = logits_cpu[row, :end].reshape(-1, block_size).amax(dim=1)
                expected = torch.cat((row_scores, logits_cpu.new_full((1,), float("inf"))))
                torch.testing.assert_close(scores_cpu[row, :count], expected, rtol=0, atol=0)
