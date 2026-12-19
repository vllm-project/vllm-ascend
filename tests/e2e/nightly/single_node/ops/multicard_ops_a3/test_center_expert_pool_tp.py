# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Run with torchrun --nproc-per-node=2 -m pytest --noconftest on one A3 node."""

import os
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import torch_npu  # noqa: F401
from vllm.config import VllmConfig, set_current_vllm_config
from vllm.distributed.parallel_state import (
    destroy_distributed_environment,
    destroy_model_parallel,
    init_distributed_environment,
    initialize_model_parallel,
)
from vllm.forward_context import create_forward_context, override_forward_context

from vllm_ascend.ascend_config import init_ascend_config
from vllm_ascend.ascend_forward_context import _EXTRA_CTX, MoECommType
from vllm_ascend.ops.fused_moe.prepare_finalize import PrepareAndFinalizeWithAll2All, PrepareAndFinalizeWithAllGather
from vllm_ascend.ops.fused_moe.router.grouped_topk_router import AscendGroupedTopKRouter
from vllm_ascend.worker.v2.center_expert_pool import CenterExpertPool

WORLD = int(os.environ.get("WORLD_SIZE", "1"))
pytestmark = pytest.mark.skipif(WORLD not in (2, 4, 8), reason="requires torchrun with 2, 4 or 8 NPUs")


@pytest.fixture(scope="module")
def tp_group():
    rank, local_rank = int(os.environ["RANK"]), int(os.environ["LOCAL_RANK"])
    torch.npu.set_device(local_rank)
    config = VllmConfig()
    with set_current_vllm_config(config):
        init_ascend_config(config)
        init_distributed_environment(WORLD, rank, "env://", local_rank, backend="hccl")
        try:
            initialize_model_parallel(tensor_model_parallel_size=WORLD, backend="hccl")
            yield config, rank
        finally:
            destroy_model_parallel()
            destroy_distributed_environment()


def _reference(logits, anchor, suffix_experts, top_k):
    # A single unsharded request with three drafts. Other rows keep native routing.
    scores = logits.sigmoid()
    ids = scores.topk(top_k).indices
    suffix = slice(anchor + 1, anchor + 4)
    candidates = torch.cat((ids[anchor], ids[suffix, :suffix_experts].flatten())).unique()
    ids[suffix] = candidates[scores[suffix][:, candidates].topk(top_k).indices]
    weights = scores.gather(1, ids)
    return weights / weights.sum(-1, keepdim=True), ids.int()


@pytest.mark.parametrize("sharded", [True, False], ids=["split", "replicated"])
@pytest.mark.parametrize("suffix_experts", [0, 1])
def test_pool_across_tp_ranks(tp_group, sharded, suffix_experts):
    config, rank = tp_group
    rows, experts, top_k = 4 * WORLD, 128, 6
    logits = torch.stack([torch.linspace(-2, 2, experts).roll(7 * row) for row in range(rows)])
    moe = SimpleNamespace(tp_size=1 if sharded else WORLD, dp_size=1, pcp_size=1, is_sequence_parallel=False)
    prepare = PrepareAndFinalizeWithAll2All(moe) if sharded else PrepareAndFinalizeWithAllGather(moe)
    x = logits.npu()
    local = prepare.prepare(x, x).router_logits
    shard = slice(4 * rank, 4 * rank + 4) if sharded else slice(None)
    pool = CenterExpertPool(
        "npu", rows, 4, WORLD if sharded else 1, protected_positions=1, suffix_experts=suffix_experts
    )
    router = AscendGroupedTopKRouter(top_k, experts, 1, 1, scoring_func="sigmoid")
    router.center_expert_pool = pool
    assert pool.reserve_triton_scratch(router)

    def route():
        return router._compute_routing(local, local, None)

    with override_forward_context(create_forward_context(None, config)):
        _EXTRA_CTX.moe_comm_type = MoECommType.ALLTOALL if sharded else MoECommType.ALLGATHER
        _EXTRA_CTX.moe_comm_method = SimpleNamespace(prepare_finalize=prepare)
        _, reduce_votes = pool._local_roles(_EXTRA_CTX, local.shape[0])
        assert (reduce_votes is not None) == sharded
        with pool.capture():
            for _ in range(3):
                route()
            graph = torch.npu.NPUGraph()
            with torch.npu.graph(graph):
                captured = route()

        # Cross the shard boundary, leave rank 0 unrestricted, then move the anchor back.
        for anchor in (3, rows - 4, 2):
            pool.prepare(
                SimpleNamespace(
                    num_reqs=2,
                    num_tokens=anchor + 4,
                    num_tokens_after_padding=rows,
                    num_draft_tokens=3,
                    num_draft_tokens_per_req=[0, 3],
                    query_start_loc_np=np.array([0, anchor, anchor + 4]),
                    is_prefilling_np=[True, False],
                )
            )
            graph.replay()
            eager = route()
            torch.npu.synchronize()
            expected_weights, expected_ids = _reference(logits, anchor, suffix_experts, top_k)
            for weights, ids in (captured, eager):
                assert torch.equal(ids.cpu(), expected_ids[shard])
                torch.testing.assert_close(weights.cpu(), expected_weights[shard], rtol=2**-10, atol=2**-16)
