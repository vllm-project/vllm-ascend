# SPDX-License-Identifier: Apache-2.0
from datetime import timedelta
from types import SimpleNamespace

import torch
import torch.multiprocessing as mp
from vllm.config import ParallelConfig, VllmConfig, set_current_vllm_config
from vllm.distributed.parallel_state import (
    destroy_distributed_environment,
    destroy_model_parallel,
    get_dp_group,
    init_distributed_environment,
    initialize_model_parallel,
)
from vllm.forward_context import create_forward_context, override_forward_context
from vllm.utils.network_utils import get_open_port

from tests.e2e.conftest import wait_until_npu_memory_free
from vllm_ascend.ascend_config import init_ascend_config
from vllm_ascend.ascend_forward_context import _EXTRA_CTX, MoECommType
from vllm_ascend.ops.fused_moe.prepare_finalize import PrepareAndFinalizeWithAllGather
from vllm_ascend.ops.fused_moe.router.fused_topk_router import AscendFusedTopKRouter
from vllm_ascend.utils import enable_custom_op

DP_SIZE = 2
NUM_EXPERTS = 384
TOP_K = 6
MAX_LOCAL_ROWS = 3


def _compare_dp_routes(rank, port):
    torch.npu.set_device(rank)
    enable_custom_op()
    with set_current_vllm_config(VllmConfig()):
        init_distributed_environment(
            world_size=DP_SIZE,
            rank=rank,
            local_rank=rank,
            distributed_init_method=f"tcp://127.0.0.1:{port}",
            backend="hccl",
            timeout=timedelta(seconds=120),
        )
    config = VllmConfig(
        parallel_config=ParallelConfig(data_parallel_size=DP_SIZE, data_parallel_rank=rank, enable_expert_parallel=True)
    )
    try:
        with set_current_vllm_config(config), override_forward_context(create_forward_context(None, config)):
            init_ascend_config(config)
            initialize_model_parallel(tensor_model_parallel_size=1, backend="hccl")
            dp_group = get_dp_group()
            prepare = PrepareAndFinalizeWithAllGather(
                SimpleNamespace(is_sequence_parallel=False, dp_size=DP_SIZE, pcp_size=1, dp_group=dp_group)
            )
            _EXTRA_CTX.moe_comm_type = MoECommType.ALLGATHER
            _EXTRA_CTX.moe_comm_method = SimpleNamespace(prepare_finalize=prepare)
            _EXTRA_CTX.max_tokens_across_dp = MAX_LOCAL_ROWS

            device = torch.device("npu", rank)
            local_rows = MAX_LOCAL_ROWS - rank
            input_ids = torch.arange(1, local_rows + 1, dtype=torch.int32, device=device) + rank
            tid2eid = torch.arange((MAX_LOCAL_ROWS + 1) * TOP_K, dtype=torch.int32, device=device).view(-1, TOP_K)
            router = AscendFusedTopKRouter(
                top_k=TOP_K, global_num_experts=NUM_EXPERTS, scoring_func="sqrtsoftplus", tid2eid=tid2eid
            )
            logits = torch.arange(local_rows * NUM_EXPERTS, dtype=torch.float32, device=device).view(local_rows, -1)
            logits = logits / NUM_EXPERTS + rank
            hidden = logits[:, :16].to(torch.bfloat16).contiguous()

            baseline = prepare.prepare(hidden, logits)
            expected_weights, expected_ids = router._compute_routing(
                baseline.hidden_states, baseline.router_logits, torch.int32, input_ids=input_ids
            )
            router.routing_input_ids_buffer = prepare.all_gather_input_ids(input_ids)

            padded_hidden, padded_logits = prepare.pad_dp_inputs(hidden, logits)
            local_weights, local_ids = router.route_dp_local(
                padded_hidden, padded_logits, input_ids=input_ids, dp_rank=dp_group.rank_in_group
            )
            gathered_hidden, weights, ids = prepare.gather_dp_local_routes(padded_hidden, local_weights, local_ids)

            torch.testing.assert_close(gathered_hidden, baseline.hidden_states, rtol=0, atol=0)
            torch.testing.assert_close(ids, expected_ids, rtol=0, atol=0)
            torch.testing.assert_close(weights, expected_weights, rtol=1e-5, atol=1e-6)
    finally:
        destroy_model_parallel()
        destroy_distributed_environment()


@wait_until_npu_memory_free()
def test_dp_local_hash_topk_matches_gather_then_route():
    mp.spawn(_compare_dp_routes, args=(get_open_port(),), nprocs=DP_SIZE)
