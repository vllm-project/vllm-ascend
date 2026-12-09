# SPDX-License-Identifier: Apache-2.0
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from vllm_ascend.ascend_forward_context import MoECommType
from vllm_ascend.device.hardware import AscendDeviceType
from vllm_ascend.device.hardware_profile import get_hardware_profile
from vllm_ascend.ops.fused_moe import prepare_finalize as prepare_module
from vllm_ascend.ops.fused_moe import routed_experts as experts_module
from vllm_ascend.ops.fused_moe.moe_comm_method import AllGatherCommImpl, FusedExpertsResult
from vllm_ascend.ops.fused_moe.router import fused_topk_router as router_module
from vllm_ascend.quantization.quant_type import QuantType


@pytest.mark.parametrize("cached_input_ids", [False, True])
def test_a2_w4a8_routes_local_rows_before_dp_gather(monkeypatch, cached_input_ids):
    peer_hidden = torch.arange(12, dtype=torch.float32).view(3, 4)
    local_hidden = peer_hidden[:2] + 12
    peer_logits = peer_hidden + 0.25
    local_logits = local_hidden + 0.5
    peer_ids = torch.tensor([1, 2, 3], dtype=torch.int32)
    local_ids = torch.tensor([3, 1], dtype=torch.int32)
    padded_ids = torch.tensor([3, 1, 0], dtype=torch.int32)
    tid2eid = torch.tensor([[0, 1], [1, 2], [2, 3], [3, 0]], dtype=torch.int32)
    peer_experts = tid2eid[peer_ids.long()]
    peer_weights = peer_logits.gather(1, peer_experts.long())
    peer_routes = torch.stack((peer_weights.flatten().view(torch.int32), peer_experts.flatten()))

    def gather(value, dim):
        peer = peer_hidden if dim == 0 else peer_routes
        return torch.cat((peer, value), dim=dim)

    dp_group = SimpleNamespace(rank_in_group=1, all_gather=Mock(side_effect=gather))
    config = SimpleNamespace(
        dp_size=2,
        ep_size=2,
        pcp_size=1,
        is_sequence_parallel=False,
        dp_group=dp_group,
        num_experts=4,
        num_local_experts=2,
        experts_per_token=2,
    )
    context = SimpleNamespace(
        moe_comm_type=MoECommType.ALLGATHER, max_tokens_across_dp=3, is_draft_model=False, in_profile_run=False
    )
    monkeypatch.setattr(experts_module, "_EXTRA_CTX", context)
    monkeypatch.setattr(prepare_module, "_EXTRA_CTX", context)
    monkeypatch.setattr(router_module, "_EXTRA_CTX", context)
    monkeypatch.setattr(prepare_module, "get_dynamic_mx_quant_scale_alg", lambda: 0)
    monkeypatch.setattr(
        experts_module, "get_current_hardware_profile", lambda: get_hardware_profile(AscendDeviceType.A2)
    )
    monkeypatch.setattr(experts_module, "get_forward_context", lambda: context)
    monkeypatch.setattr(experts_module, "get_ascend_config", lambda: SimpleNamespace(enable_force_eplb=False))

    def hash_topk(x, input_ids, tid2eid, **kwargs):
        ids = tid2eid[input_ids.long()]
        return x.gather(1, ids.long()), ids, None

    hash_op = Mock(side_effect=hash_topk)
    monkeypatch.setattr(torch.ops._C_ascend, "moe_gating_top_k_hash", hash_op, raising=False)
    router = router_module.AscendFusedTopKRouter(
        top_k=2, global_num_experts=4, scoring_func="sqrtsoftplus", tid2eid=tid2eid
    )
    if cached_input_ids:
        router.routing_input_ids_buffer = torch.cat((peer_ids, padded_ids)).view(torch.int64)
    capture = Mock()
    router.set_capture_fn(capture)

    comm = AllGatherCommImpl(config)
    monkeypatch.setattr(experts_module, "get_moe_comm_method", lambda *args: comm)
    monkeypatch.setattr(comm, "finalize", lambda hidden_states, **kwargs: hidden_states)
    apply_experts = Mock(side_effect=lambda **kwargs: FusedExpertsResult(routed_out=kwargs["x"]))
    layer = experts_module.AscendRoutedExperts.__new__(experts_module.AscendRoutedExperts)
    torch.nn.Module.__init__(layer)
    layer.router = router
    layer.moe_config = config
    layer.layer_name = "moe"
    layer.enable_npugraph_ex_static_kernel = False
    layer.return_with_event = False
    layer.n_shared_experts = 0
    layer.global_redundant_expert_num = 0
    layer.quant_method = SimpleNamespace(quant_method=SimpleNamespace(quant_type=QuantType.W4A8), apply=apply_experts)

    layer.forward_impl(hidden_states=local_hidden, router_logits=local_logits, input_ids=local_ids)

    hash_op.assert_called_once()
    padded_logits = torch.nn.functional.pad(local_logits, (0, 0, 0, 1))
    torch.testing.assert_close(hash_op.call_args.kwargs["x"], padded_logits)
    torch.testing.assert_close(hash_op.call_args.kwargs["input_ids"], padded_ids)
    assert [call.args[1] for call in dp_group.all_gather.call_args_list] == [0, 1]
    local_experts = tid2eid[padded_ids.long()]
    expected_experts = torch.cat((peer_experts, local_experts))
    expected_weights = torch.cat((peer_weights, padded_logits.gather(1, local_experts.long())))
    applied = apply_experts.call_args.kwargs
    torch.testing.assert_close(
        applied["x"], torch.cat((peer_hidden, torch.nn.functional.pad(local_hidden, (0, 0, 0, 1))))
    )
    torch.testing.assert_close(applied["topk_ids"], expected_experts)
    torch.testing.assert_close(applied["topk_weights"], expected_weights, rtol=0, atol=0)
    capture.assert_called_once()
    torch.testing.assert_close(capture.call_args.args[0], expected_experts)
