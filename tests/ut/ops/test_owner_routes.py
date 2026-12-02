# SPDX-License-Identifier: Apache-2.0
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from vllm_ascend.ops.fused_moe import prepare_finalize as pf
from vllm_ascend.ops.fused_moe import routed_experts as routed
from vllm_ascend.ops.fused_moe.router import fused_topk_router as routers
from vllm_ascend.quantization.quant_type import QuantType


@pytest.mark.parametrize("local_rows,stride", [(4, 4), (3, 4), (0, 4)])
def test_owner_transport_preserves_routes_padding_and_ep_order(monkeypatch, local_rows, stride):
    hidden = torch.arange(local_rows * 8, dtype=torch.bfloat16).reshape(local_rows, 8)
    weights = torch.arange(stride * 6, dtype=torch.float32).reshape(stride, 6) / 100
    ids = torch.tensor([[0, 1, 383, 2**24 - 1, -1, 7]], dtype=torch.int32).repeat(stride, 1)
    calls = []
    quantized = torch.arange(stride * 8, dtype=torch.int8).reshape(stride, 8)
    scales = torch.arange(stride, dtype=torch.float32) + 1

    def quantize(value, indices, **kwargs):
        expected = torch.nn.functional.pad(hidden, (0, 0, 0, stride - local_rows))
        assert torch.equal(value, expected)
        assert torch.equal(indices, torch.zeros(stride, 1, dtype=torch.int32))
        assert kwargs["expert_num"] == 1 and kwargs["quant_mode"] == 1
        return quantized, None, None, scales

    def gather(tensor, dim):
        calls.append(tensor)
        assert dim == 0
        return torch.cat([tensor] * 8)

    monkeypatch.setattr(pf.torch_npu, "npu_moe_init_routing_v2", quantize)
    monkeypatch.setattr(pf, "_EXTRA_CTX", SimpleNamespace(max_tokens_across_dp=stride))
    monkeypatch.setattr(pf, "get_ep_group", lambda: SimpleNamespace(all_gather=gather))
    method = pf.PrepareAndFinalizeWithAllGather.__new__(pf.PrepareAndFinalizeWithAllGather)
    result = method.prepare_owner_routes(hidden, weights, ids)
    assert method.flat_ep and method.num_tokens == local_rows and method.flat_ep_pad == stride - local_rows
    assert torch.equal(result.hidden_states, torch.cat([quantized] * 8))
    assert torch.equal(result.router_logits[:, :6], torch.cat([weights] * 8))
    assert torch.equal(result.router_logits[:, 6:12].to(torch.int32), torch.cat([ids] * 8))
    assert torch.equal(result.pertoken_scale, scales.repeat(8))
    assert len(calls) == 2


@pytest.mark.parametrize(
    "unsupported",
    [
        None,
        "disabled",
        "quant",
        "profile",
        "draft",
        "shape",
        "sp",
        "padding",
        "eplb",
        "capture",
        "custom",
        "pool",
        "score",
        "mixed",
        "shared",
        "force",
        "expert_range",
    ],
)
def test_owner_routing_guard_keeps_unsupported_paths(monkeypatch, unsupported):
    router = routers.AscendFusedTopKRouter(top_k=6, global_num_experts=384, scoring_func="sqrtsoftplus")
    layer = SimpleNamespace(
        _prefill_moe_graph_enabled=True,
        quant_type=QuantType.W4A8,
        moe_config=SimpleNamespace(is_sequence_parallel=False, num_experts=384),
        router=router,
        mix_placement=False,
        n_shared_experts=0,
    )
    method = routed.AllGatherCommImpl.__new__(routed.AllGatherCommImpl)
    method.prepare_finalize = SimpleNamespace(can_use_flat_ep=lambda: unsupported != "padding")
    context = SimpleNamespace(is_draft_model=unsupported == "draft", max_tokens_across_dp=1024)
    cfg = SimpleNamespace(enable_force_eplb=unsupported == "force")
    if unsupported == "disabled":
        layer._prefill_moe_graph_enabled = False
    if unsupported == "quant":
        layer.quant_type = QuantType.NONE
    if unsupported == "shape":
        context.max_tokens_across_dp = 129
    if unsupported == "sp":
        layer.moe_config.is_sequence_parallel = True
    if unsupported == "eplb":
        router.eplb_state = object()
    if unsupported == "capture":
        router.capture_fn = Mock()
    if unsupported == "custom":
        router.custom_routing_function = Mock()
    if unsupported == "pool":
        router._expert_pool_binding = object()
    if unsupported == "score":
        router.scoring_func = "softmax"
    if unsupported == "mixed":
        layer.mix_placement = True
    if unsupported == "shared":
        layer.n_shared_experts = 1
    if unsupported == "expert_range":
        layer.moe_config.num_experts = 2**24
    monkeypatch.setattr(routed, "_EXTRA_CTX", context)
    monkeypatch.setattr(routed, "get_ascend_config", lambda: cfg)
    assert routed.AscendRoutedExperts._can_route_on_owner(layer, method, unsupported == "profile") == (
        unsupported is None
    )


def test_owner_native_routes_do_not_read_stale_global_id_buffer(monkeypatch):
    router = routers.AscendFusedTopKRouter(
        top_k=2,
        global_num_experts=8,
        scoring_func="sqrtsoftplus",
        tid2eid=torch.tensor([[0, 1], [2, 3], [4, 5]], dtype=torch.int32),
        bias_vl=torch.arange(8, dtype=torch.float32),
    )
    router._prepare_routing_input_ids = Mock(side_effect=AssertionError("unexpected ID gather"))
    monkeypatch.setattr(routers, "get_current_hardware_profile", lambda: SimpleNamespace(supports=lambda cap: False))
    logits = torch.arange(24, dtype=torch.float32).reshape(3, 8) / 10
    hidden = torch.empty(3, 5120)
    ids = torch.tensor([1, -1, 2], dtype=torch.int32)
    expected = routers.select_deepseek_v4_vision_experts(
        logits, ids.long().clamp_min(0), router.tid2eid, router.bias_vl, None, 2, True
    )
    weights, selected = router._compute_native_routing(
        hidden, logits, torch.int32, input_ids=ids, input_ids_are_local=True
    )
    assert torch.equal(weights, expected[0]) and torch.equal(selected, expected[1].int())
    router._prepare_routing_input_ids.assert_not_called()
