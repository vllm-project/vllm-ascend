# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from tests.ut.ops.test_routed_experts import _make_owner_routed_layer
from vllm_ascend.ascend_forward_context import MoECommType
from vllm_ascend.device.hardware import AscendDeviceType
from vllm_ascend.device.hardware_profile import get_hardware_profile
from vllm_ascend.ops.fused_moe import ffn_dual_overlap as mod
from vllm_ascend.ops.fused_moe import prepare_finalize as pf


def _fake_stream():
    waited: list[object] = []
    return SimpleNamespace(waited=waited, record_event=object, wait_event=lambda _ev: None, wait_stream=waited.append)


def _mock_quant_scale(x: torch.Tensor) -> torch.Tensor:
    return (x.float().abs().mean(dim=-1) + 1.0) * 0.25


def _setup_pipeline(monkeypatch, *, stride: int, ep_size: int = 1, in_profile_run: bool = False, num_experts: int = 8):
    layer, method = _make_owner_routed_layer(monkeypatch, num_experts=num_experts, top_k=2, max_tokens=stride)
    main_s, comm_s = _fake_stream(), _fake_stream()
    runner = SimpleNamespace(
        is_internal_router=False,
        _compute_router_logits=None,
        moe_config=layer.moe_config,
        routed_experts=layer,
        ascend_shared_experts=SimpleNamespace(prepare_input_before_routed=lambda x: x, forward=lambda x, _m: x + 1),
    )
    ctx = SimpleNamespace(
        in_profile_run=in_profile_run,
        moe_comm_type=MoECommType.ALLGATHER,
        max_tokens_across_dp=stride,
        moe_comm_method=None,
    )
    monkeypatch.setattr(mod, "get_current_hardware_profile", lambda: get_hardware_profile(AscendDeviceType.A2))
    monkeypatch.setattr(mod, "_EXTRA_CTX", ctx)
    monkeypatch.setattr(mod, "get_moe_comm_method", lambda *a: method)
    monkeypatch.setattr(mod, "_get_comm_stream", lambda _dev: comm_s)
    monkeypatch.setattr(mod.torch.npu, "current_stream", lambda: main_s, raising=False)
    monkeypatch.setattr(mod.torch.npu, "stream", lambda _s: nullcontext(), raising=False)
    monkeypatch.setattr(pf, "get_ep_group", lambda: SimpleNamespace(device_group=object(), world_size=ep_size))
    monkeypatch.setattr(
        pf.torch_npu,
        "npu_moe_init_routing_v2",
        lambda x, idx, **kw: (x.to(torch.int8), None, None, _mock_quant_scale(x)),
        raising=False,
    )
    monkeypatch.setattr(
        pf.dist,
        "all_gather_into_tensor",
        lambda out, inp, group: out.copy_(torch.cat([inp + r for r in range(ep_size)], dim=0)),
    )
    monkeypatch.setattr(
        pf.dist, "reduce_scatter_tensor", lambda out, inp, group: out.copy_(inp[: out.shape[0]] * ep_size)
    )
    return runner, method.prepare_finalize, main_s, comm_s


@pytest.mark.parametrize(
    "overrides,expected",
    [
        ({}, True),
        ({"stride": 2048}, False),
        ({"has_ctx": False}, False),
        ({"device": AscendDeviceType.A3}, False),
        ({"hccl_mode": "AIV"}, False),
        ({"stride": None}, False),
        ({"owner_ok": False}, False),
        ({"shared_gate_add": True}, False),
        ({"static_kernel": True}, False),
    ],
)
def test_can_run_moe_microbatch_pipeline_guards(monkeypatch, overrides, expected):
    cfg = {
        "device": AscendDeviceType.A2,
        "has_ctx": True,
        "hccl_mode": "",
        "stride": 2049,
        "owner_ok": True,
        "shared_gate_add": False,
        "static_kernel": False,
        **overrides,
    }
    runner = SimpleNamespace(
        ascend_shared_experts=SimpleNamespace(multistream_overlap=False),
        _megamoe_shared_expert_fused=False,
        _shared_gate_add_enabled=cfg["shared_gate_add"],
        routed_input_transform=None,
        routed_output_transform=None,
        moe_config=SimpleNamespace(is_sequence_parallel=False, tp_size=1, tp_group=SimpleNamespace(world_size=1)),
        routed_experts=SimpleNamespace(
            _ascend_moe_lora_context=None,
            enable_npugraph_ex_static_kernel=cfg["static_kernel"],
            _can_route_on_owner=Mock(return_value=cfg["owner_ok"]),
        ),
    )
    ctx = SimpleNamespace(
        in_profile_run=False,
        is_draft_model=False,
        moe_comm_type=MoECommType.ALLGATHER,
        max_tokens_across_dp=cfg["stride"],
    )
    monkeypatch.setenv("HCCL_OP_EXPANSION_MODE", cfg["hccl_mode"])
    monkeypatch.setattr(mod, "get_current_hardware_profile", lambda: get_hardware_profile(cfg["device"]))
    monkeypatch.setattr(mod, "is_forward_context_available", lambda: cfg["has_ctx"])
    monkeypatch.setattr(mod, "_EXTRA_CTX", ctx)
    monkeypatch.setattr(mod, "get_moe_comm_method", lambda *a: object())
    monkeypatch.setattr(mod.torch.npu, "is_current_stream_capturing", lambda: False, raising=False)
    hidden = torch.empty(min(cfg["stride"] or 0, 2048), 16, dtype=torch.bfloat16)
    assert mod.can_run_moe_microbatch_pipeline(runner, hidden) is expected


@pytest.mark.parametrize(
    "stride,local_n,expected_chunks", [(8192, 6000, 4), (8191, 8191, 4), (4097, 4097, 3), (4096, 0, 2)]
)
def test_run_moe_microbatch_pipeline_matches_full_batch_and_preserves_fp32_router(
    monkeypatch, stride, local_n, expected_chunks
):
    """Verify chunking parity, input-ID routing, FP32 internal router, BF16 output under FP16, and local_n=0."""
    ep_size = 2
    apply_calls = []

    def routing_fn(hs, rl, dtype, *, input_ids=None, input_ids_are_local=False):
        assert input_ids is not None and input_ids_are_local
        id_mod = input_ids.to(torch.int32) % 8
        ids = torch.stack(
            [(rl[:, 0].to(torch.int32).abs() + id_mod) % 8, (rl[:, 1].to(torch.int32).abs() + id_mod + 1) % 8], dim=-1
        )
        return rl[:, :2].float(), ids

    def apply_fn(*, layer, x, topk_weights, topk_ids, shared_experts, shared_experts_input):
        apply_calls.append(x.shape[0])
        route = topk_weights.sum(-1, keepdim=True) + topk_ids.sum(-1, keepdim=True).float()
        return SimpleNamespace(routed_out=(x.float() * layer.ascend_pertoken_scale[:, None] + route).to(torch.bfloat16))

    runner, prepare, _, _ = _setup_pipeline(monkeypatch, stride=stride, ep_size=ep_size)
    gate = Mock(side_effect=lambda sh, rl: rl * 0.5)
    runner.is_internal_router = True
    runner._compute_router_logits = gate
    runner.routed_experts.quant_method.apply = apply_fn
    router = runner.routed_experts.router
    monkeypatch.setattr(router, "_compute_native_routing", routing_fn)
    router.is_routing_input_ids_producer = True
    router.routing_input_ids_buffer = torch.zeros(ep_size * stride, dtype=torch.int64)
    refresh_ids = Mock()
    monkeypatch.setattr(router, "_prepare_routing_input_ids", refresh_ids)

    hidden = (torch.arange(local_n * 4, dtype=torch.float32).reshape(local_n, 4) % 17 - 8).to(torch.float16)
    fp32_logits = torch.arange(local_n * 8, dtype=torch.float32).reshape(local_n, 8) * 0.01
    input_ids = torch.arange(local_n, dtype=torch.int64) * 3 + 1
    shared_out, routed_out = mod.run_moe_microbatch_pipeline(runner, hidden, fp32_logits, hidden, input_ids)

    q_len = (stride + expected_chunks - 1) // expected_chunks
    assert apply_calls == [ep_size * q_len] * expected_chunks
    gate.assert_called_once()
    assert (gate.call_args.args[0].shape[0], gate.call_args.args[1].dtype) == (local_n, torch.float32)
    assert shared_out.shape == (local_n, 4) and torch.equal(shared_out, hidden + 1)
    assert routed_out.shape == (local_n, 4) and routed_out.dtype == torch.bfloat16
    assert runner.routed_experts.ascend_pertoken_scale is None
    refresh_ids.assert_called_once_with(input_ids, ep_size * stride)
    assert prepare.flat_ep and prepare.num_tokens == local_n

    if local_n > 0:
        w, ids = routing_fn(hidden, fp32_logits * 0.5, torch.int32, input_ids=input_ids, input_ids_are_local=True)
        route = w.sum(-1, keepdim=True) + ids.sum(-1, keepdim=True).float()
        ref = (hidden.to(torch.int8).float() * _mock_quant_scale(hidden)[:, None] + route).to(torch.bfloat16)
        torch.testing.assert_close(routed_out, ref * ep_size, rtol=0, atol=0)


def test_run_moe_microbatch_pipeline_profile_balance_and_exception_join(monkeypatch):
    """Profile runs preserve synthetic load balancing, and exceptions join comm_s."""
    seen_ids = []

    def apply_fn(*, layer, x, topk_weights, topk_ids, shared_experts, shared_experts_input):
        seen_ids.append(topk_ids.clone())
        return SimpleNamespace(routed_out=torch.zeros(x.shape[0], 4, dtype=torch.bfloat16))

    runner, _, main_s, comm_s = _setup_pipeline(monkeypatch, stride=2049, in_profile_run=True, num_experts=16)
    runner.routed_experts.quant_method.apply = apply_fn
    monkeypatch.setattr(
        runner.routed_experts.router,
        "_compute_native_routing",
        lambda hs, rl, dtype, **kw: (torch.ones(hs.shape[0], 2), torch.zeros(hs.shape[0], 2, dtype=torch.int32)),
    )
    runner.ascend_shared_experts.forward = Mock(side_effect=RuntimeError("boom"))

    hidden = torch.zeros(2049, 4, dtype=torch.bfloat16)
    with pytest.raises(RuntimeError, match="boom"):
        mod.run_moe_microbatch_pipeline(runner, hidden, torch.zeros(2049, 16), hidden, None)

    assert main_s.waited == [comm_s]
    assert runner.routed_experts.ascend_pertoken_scale is None
    assert [t.shape[0] for t in seen_ids] == [2048, 2048]
    assert torch.cat(seen_ids, dim=0).unique().numel() > 2
