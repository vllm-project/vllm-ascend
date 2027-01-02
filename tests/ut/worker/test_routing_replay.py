# SPDX-License-Identifier: Apache-2.0
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
import torch
from torch import nn
from vllm.config.compilation import CUDAGraphMode
from vllm.forward_context import BatchDescriptor, ForwardContext, override_forward_context
from vllm.model_executor.layers.fused_moe import (
    routed_experts_capturer as routed_experts_capturer_module,
)

from vllm_ascend.ascend_forward_context import _EXTRA_CTX, MoECommType
from vllm_ascend.ops.fused_moe import routed_experts_capture
from vllm_ascend.ops.fused_moe.fused_moe import AscendMoERunner
from vllm_ascend.ops.fused_moe.router.grouped_topk_router import (
    AscendGroupedTopKRouter,
)
from vllm_ascend.worker.v2 import model_runner as v2_model_runner
from vllm_ascend.worker.v2.model_runner import NPUModelRunner


def test_upstream_routed_experts_binder_supports_ascend_router():
    assert "_bind_routed_experts_capturer" not in NPUModelRunner.__dict__

    router = AscendGroupedTopKRouter(
        top_k=2,
        global_num_experts=4,
        num_expert_group=None,
        topk_group=None,
    )
    routed_experts = SimpleNamespace(
        quant_method=SimpleNamespace(is_monolithic=False),
    )
    moe_runner = AscendMoERunner.__new__(AscendMoERunner)
    nn.Module.__init__(moe_runner)
    moe_runner.layer_name = "model.layers.3.mlp.experts"
    moe_runner.router = router
    moe_runner.routed_experts = routed_experts

    model = nn.Module()
    model.add_module("moe", moe_runner)
    model_runner = NPUModelRunner.__new__(NPUModelRunner)
    model_runner.model = model
    capturer = MagicMock()
    capturer.pcp_size = 1

    binder = getattr(model_runner, "_bind_routed_experts_capturer", None)
    if binder is not None:
        binder(capturer)
    else:
        bind_routed_experts_capturer = vars(routed_experts_capturer_module).get("bind_routed_experts_capturer")
        assert bind_routed_experts_capturer is not None
        bind_routed_experts_capturer(model, capturer)

    assert callable(router.capture_fn)
    topk_ids = torch.tensor([[1, 2]], dtype=torch.int32)
    router.capture_fn(topk_ids)
    capturer.capture.assert_called_once_with(3, topk_ids)


@pytest.mark.parametrize(
    "dummy_run,record_eager_gather,expect_finalize",
    [
        (False, True, True),
        (False, False, False),
        (True, True, False),
    ],
)
def test_execute_model_finalizes_deferred_routing_gather(dummy_run, record_eager_gather, expect_finalize):
    """execute_model finalizes deferred gathers once on eager runs, never on FULL replay or dummy runs."""
    capturer = SimpleNamespace(device_buffer=torch.zeros((16, 2, 2), dtype=torch.int32))
    runner = NPUModelRunner.__new__(NPUModelRunner)
    runner.aux_output_connector = SimpleNamespace(_capturer=capturer)
    runner.model_state = SimpleNamespace(kvpp_is_dummy_run=False)
    runner.vllm_config = MagicMock(speculative_config=None)
    runner.pcp_manager = None
    runner.compilation_config = SimpleNamespace(cudagraph_mode=CUDAGraphMode.FULL_DECODE_ONLY)
    runner.is_last_pp_rank = True
    runner.is_pooling_model = False
    runner.kvpp = MagicMock()
    runner._start_dump_data = MagicMock()
    runner._finalize_dump_data = MagicMock()
    runner._maybe_send_draft_kv = MagicMock()
    scheduler_output = SimpleNamespace(
        total_num_scheduled_tokens=4,
        num_scheduled_tokens={"r0": 4},
        preempted_req_ids=(),
    )

    def fake_super_execute(*_args, **_kwargs):
        if record_eager_gather:
            ctx = ForwardContext(
                no_compile_layers={},
                attn_metadata={},
                slot_mapping={},
                cudagraph_runtime_mode=CUDAGraphMode.NONE,
                batch_descriptor=BatchDescriptor(num_tokens=4),
            )
            with override_forward_context(ctx):
                _EXTRA_CTX.num_tokens = 4
                _EXTRA_CTX.padded_num_tokens = 4
                _EXTRA_CTX.moe_comm_type = MoECommType.MC2
                _EXTRA_CTX.moe_comm_method = SimpleNamespace(
                    prepare_finalize=SimpleNamespace(replace_allreduce=False, num_tokens=4)
                )
                routed_experts_capture.collect_local_routing_rows(
                    torch.ones((2, 2), dtype=torch.int32), ctx, dp_rank=0, tp_size=2
                )
        return None

    with (
        patch.object(v2_model_runner, "has_kv_transfer_group", return_value=False),
        patch.object(v2_model_runner, "should_skip_allreduce_across_dp_group", return_value=False),
        patch.object(v2_model_runner, "d2h_retire"),
        patch.object(v2_model_runner, "lmhead_tp_enable", return_value=False),
        patch.object(v2_model_runner.GPUModelRunner, "execute_model", side_effect=fake_super_execute),
        patch.object(v2_model_runner, "finalize_deferred_routing_gather") as finalize,
    ):
        runner.execute_model(scheduler_output, dummy_run=dummy_run)

    if expect_finalize:
        finalize.assert_called_once()
        assert finalize.call_args.args[0] is capturer
    else:
        finalize.assert_not_called()
