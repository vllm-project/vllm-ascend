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
def test_candidate_blocks_graph_replay(block_size):
    from vllm_ascend.ops.tilelang.candidate_block_max import candidate_block_max
    from vllm_ascend.ops.tilelang.candidate_compact_lengths import candidate_compact_lengths
    from vllm_ascend.ops.tilelang.restore_candidate_indices import restore_candidate_indices_

    rows, width, topk, topk_blocks = 5, 139264, 512, 2048
    gen = torch.Generator().manual_seed(42)
    logits_cpu = torch.randn(rows, width, generator=gen).to(torch.bfloat16)
    lengths_cpu = torch.tensor([0, block_size - 1, block_size, block_size + 3, 32803], dtype=torch.int32)
    candidates_cpu = torch.full((rows, topk_blocks), -1, dtype=torch.int32)
    candidates_cpu[:, :3] = torch.tensor([0, 1, 4], dtype=torch.int32)
    indices_cpu = torch.full((rows, topk), -1, dtype=torch.int32)
    indices_cpu[:, :6] = torch.tensor(
        [0, block_size - 1, block_size, 2 * block_size + 3, 3 * block_size, topk_blocks * block_size]
    )
    logits, visible, candidates, indices = [t.to("npu") for t in (logits_cpu, lengths_cpu, candidates_cpu, indices_cpu)]

    def run():
        block_scores, counts = candidate_block_max(logits, visible, block_size)
        compact = candidate_compact_lengths(candidates, visible, block_size)
        restore_candidate_indices_(indices, candidates, compact, block_size)
        return block_scores, counts, compact

    run()
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        scores, counts, compact = run()

    for step in range(2):
        if step:
            logits_cpu = -logits_cpu
            lengths_cpu = lengths_cpu.roll(1)
            candidates_cpu[:, :3] += 1
        logits.copy_(logits_cpu)
        visible.copy_(lengths_cpu)
        candidates.copy_(candidates_cpu)
        indices.copy_(indices_cpu)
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

        remaining = (lengths_cpu[:, None] - candidates_cpu * block_size).clamp(0, block_size)
        expected_compact = torch.where(candidates_cpu >= 0, remaining, 0).sum(dim=1, dtype=torch.int32)
        torch.testing.assert_close(compact.cpu(), expected_compact, rtol=0, atol=0)

        slot = indices_cpu // block_size
        candidate = candidates_cpu.gather(1, slot.clamp(0, topk_blocks - 1).long())
        expected_indices = torch.where(
            (indices_cpu >= 0) & (slot < topk_blocks) & (candidate >= 0),
            candidate * block_size + indices_cpu.remainder(block_size),
            -1,
        )
        torch.testing.assert_close(indices.cpu(), expected_indices, rtol=0, atol=0)
