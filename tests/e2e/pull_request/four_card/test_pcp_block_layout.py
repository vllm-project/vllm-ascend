# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""TP2 x PCP2 block boundaries with real HCCL and independent head reductions."""

from types import SimpleNamespace

import torch
import torch.multiprocessing as mp
from vllm.config import VllmConfig, set_current_vllm_config
from vllm.distributed import get_pcp_group, get_tp_group
from vllm.distributed.parallel_state import (
    destroy_distributed_environment,
    destroy_model_parallel,
    init_distributed_environment,
    initialize_model_parallel,
)
from vllm.forward_context import create_forward_context, override_forward_context
from vllm.utils.network_utils import get_open_port

from tests.e2e.pull_request.two_card.ops.test_pcp_block_layout import _check_layout
from vllm_ascend.ascend_config import init_ascend_config
from vllm_ascend.models.qwen4_exp.pcp import replicated_pcp_block_context
from vllm_ascend.ops.fused_moe.prepare_finalize import PrepareAndFinalizeWithAllGather


def _check_sp_moe(live_rows):
    tp = get_tp_group()
    value = torch.arange(live_rows * 8, device="npu", dtype=torch.float32).reshape(live_rows, 8)
    padding = -live_rows % tp.world_size
    padded = torch.nn.functional.pad(value, (0, 0, 0, padding))
    shard = padded.chunk(tp.world_size)[tp.rank_in_group].clone()
    # Poison TP padding to check that prepare excludes it from routing.
    if padding and tp.rank_in_group == tp.world_size - 1:
        shard[-padding:] = float("nan")
    prepare = PrepareAndFinalizeWithAllGather(SimpleNamespace(dp_size=1, is_sequence_parallel=True))
    with replicated_pcp_block_context(live_rows):
        result = prepare.prepare(shard, shard[:, :2])
        torch.testing.assert_close(result.hidden_states, value)
        actual = prepare.finalize(result.hidden_states / 4, True)
        torch.testing.assert_close(actual, padded.chunk(tp.world_size)[tp.rank_in_group])


def _worker(rank, port):
    torch.npu.set_device(rank)
    config = VllmConfig()
    with set_current_vllm_config(config):
        init_ascend_config(config)
        init_distributed_environment(4, rank, f"tcp://127.0.0.1:{port}", rank, backend="hccl")
        try:
            initialize_model_parallel(
                tensor_model_parallel_size=2, prefill_context_model_parallel_size=2, backend="hccl"
            )
            with override_forward_context(create_forward_context(None, config)):
                for live_rows in (1, 7, 32):
                    for width in (2560, 10240):
                        _check_layout(get_pcp_group().rank_in_group, live_rows, width, tp_size=2)
                    _check_sp_moe(live_rows)
        finally:
            destroy_model_parallel()
            destroy_distributed_environment()


def test_recurrent_pcp_block_layout_with_tp2_on_four_npus():
    mp.spawn(_worker, args=(get_open_port(),), nprocs=4)
