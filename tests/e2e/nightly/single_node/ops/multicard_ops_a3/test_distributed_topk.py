# SPDX-License-Identifier: Apache-2.0
"""Distributed TopK numerical gate; launch with torchrun and pytest --noconftest."""

import pytest
import torch

pytest.importorskip("torch_npu")

from tests.e2e.nightly.single_node.ops.multicard_ops_a3 import cp_test_utils  # noqa: E402
from tests.e2e.nightly.single_node.ops.multicard_ops_a3.cp_test_utils import (  # noqa: E402
    WORLD,
)
from vllm_ascend.attention.context_parallel.sharded_indexer import distributed_topk  # noqa: E402

distributed = cp_test_utils.distributed
groups = cp_test_utils.groups

pytestmark = pytest.mark.skipif(WORLD not in (2, 4, 8), reason="requires torchrun with 2, 4 or 8 NPUs")


@pytest.mark.parametrize("topk", [7, 512, 2048])
@torch.inference_mode()
def test_pcp_distributed_topk_returns_only_owner_local_winners(groups, topk):
    tp, pcp = groups
    world, rank, interleave = pcp.world_size, pcp.rank_in_group, 128
    local = torch.arange(topk, dtype=torch.int32)
    global_ids = torch.stack(
        [local // interleave * (world * interleave) + r * interleave + local % interleave for r in range(world)]
    )
    # Unique scores produce a definite cutoff; TP columns use different scores.
    scores = ((global_ids * (31 + 2 * tp.rank_in_group)) % 104729).float()
    scores = scores.unsqueeze(1).expand(-1, 3, -1).clone()
    scores[1:, 1] = -torch.inf
    scores[:, 2] = -torch.inf
    ids = local.expand(3, 1, -1).clone()
    ids.masked_fill_(~torch.isfinite(scores[rank, :, None]), -1)
    result = distributed_topk(ids.npu(), scores[rank, :, None].npu(), pcp, topk, interleave, return_local=True).cpu()
    for row in range(3):
        flat_scores = scores[:, row].flatten()
        winners = flat_scores.topk(topk).indices
        selected = global_ids.flatten()[winners[torch.isfinite(flat_scores[winners])]]
        owned = selected[(selected // interleave) % world == rank]
        expected = owned // (world * interleave) * interleave + owned % interleave
        actual = result[row, 0]
        torch.testing.assert_close(actual[actual >= 0].sort().values, expected.sort().values)
        assert (actual[actual >= 0].numel() + (actual == -1).sum()).item() == topk
