# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from vllm_ascend.ascend_forward_context import MoECommType
from vllm_ascend.device.hardware import AscendDeviceType
from vllm_ascend.device.hardware_profile import get_hardware_profile
from vllm_ascend.ops.fused_moe import ffn_dual_overlap as mod
from vllm_ascend.ops.fused_moe.moe_comm_method import AllGatherCommImpl
from vllm_ascend.ops.fused_moe.prepare_finalize import PrepareAndFinalizeWithAllGather
from vllm_ascend.ops.fused_moe.router.fused_topk_router import AscendFusedTopKRouter


def _make_runner(owner_ok: bool = True):
    prepare = PrepareAndFinalizeWithAllGather.__new__(PrepareAndFinalizeWithAllGather)
    method = AllGatherCommImpl.__new__(AllGatherCommImpl)
    method.prepare_finalize = prepare
    routed = SimpleNamespace(
        _ascend_moe_lora_context=None,
        _can_route_on_owner=Mock(return_value=owner_ok),
    )
    runner = SimpleNamespace(
        ascend_shared_experts=SimpleNamespace(multistream_overlap=False),
        _megamoe_shared_expert_fused=False,
        routed_input_transform=None,
        routed_output_transform=None,
        moe_config=SimpleNamespace(
            is_sequence_parallel=False,
            tp_size=1,
            tp_group=SimpleNamespace(world_size=1),
        ),
        routed_experts=routed,
    )
    return runner, method


@pytest.mark.parametrize(
    "device,has_ctx,hccl_mode,stride,owner_ok,expected",
    [
        (AscendDeviceType.A2, True, "", 8192, True, True),
        (AscendDeviceType.A2, True, "", 4096, True, True),
        (AscendDeviceType.A2, False, "", 8192, True, False),
        (AscendDeviceType.A3, True, "", 8192, True, False),
        (AscendDeviceType.A2, True, "AIV", 8192, True, False),
        (AscendDeviceType.A2, True, "", None, True, False),
        (AscendDeviceType.A2, True, "", 1024, True, False),
        (AscendDeviceType.A2, True, "", 2048, True, False),
        (AscendDeviceType.A2, True, "", 2049, True, True),
        (AscendDeviceType.A2, True, "", 8191, True, True),
        (AscendDeviceType.A2, True, "", 8192, False, False),
    ],
)
def test_can_run_moe_microbatch_pipeline_guards(monkeypatch, device, has_ctx, hccl_mode, stride, owner_ok, expected):
    runner, method = _make_runner(owner_ok=owner_ok)
    monkeypatch.setenv("HCCL_OP_EXPANSION_MODE", hccl_mode)
    monkeypatch.setattr(mod, "get_current_hardware_profile", lambda: get_hardware_profile(device))
    monkeypatch.setattr(mod, "is_forward_context_available", lambda: has_ctx)
    monkeypatch.setattr(
        mod,
        "_EXTRA_CTX",
        SimpleNamespace(
            in_profile_run=False,
            is_draft_model=False,
            moe_comm_type=MoECommType.ALLGATHER,
            max_tokens_across_dp=stride,
        ),
    )
    monkeypatch.setattr(mod, "get_moe_comm_method", lambda *a: method)
    monkeypatch.setattr(mod.torch.npu, "is_current_stream_capturing", lambda: False, raising=False)
    hidden = torch.empty(min(stride or 0, 2048), 16, dtype=torch.bfloat16)
    assert mod.can_run_moe_microbatch_pipeline(runner, hidden) is expected


@pytest.mark.parametrize(
    "stride,local_n,expected_chunks", [(8192, 6000, 4), (8191, 8191, 4), (4097, 4097, 3), (4096, 0, 2)]
)
def test_run_moe_microbatch_pipeline_matches_full_batch_and_preserves_fp32_router(
    monkeypatch, stride, local_n, expected_chunks
):
    """Compare microbatch pipeline against full-batch owner routing with distinct
    per-token values, internal FP32 router input, BF16 GMM2 output under FP16
    activations, and an idle rank (`local_n=0`).
    """

    class _FakeStream:
        def record_event(self):
            return object()

        def wait_event(self, _ev):
            pass

    ep_size = 2
    prepare = PrepareAndFinalizeWithAllGather.__new__(PrepareAndFinalizeWithAllGather)
    method = AllGatherCommImpl.__new__(AllGatherCommImpl)
    method.prepare_finalize = prepare

    # Deterministic per-row routing derived directly from router_logits.
    router = AscendFusedTopKRouter.__new__(AscendFusedTopKRouter)
    router._compute_native_routing = lambda hs, rl, dtype, **kw: (
        rl[:, :2].float(),
        torch.stack([rl[:, 0].to(torch.int32).abs() % 8, rl[:, 1].to(torch.int32).abs() % 8], dim=-1),
    )
    router.is_routing_input_ids_producer = True
    router.routing_input_ids_buffer = torch.zeros(ep_size * stride, dtype=torch.int64)
    refresh_ids = Mock()
    router._prepare_routing_input_ids = refresh_ids

    apply_calls = []

    def fake_apply(*, layer, x, topk_weights, topk_ids, shared_experts, shared_experts_input):
        apply_calls.append(x.shape[0])
        scale = layer.ascend_pertoken_scale[:, None]
        # Distinct function of quantized activation, route weights, route IDs, and scale;
        # always returns BF16 to match W4A8 GMM2 even when caller activations are FP16.
        route_factor = topk_weights.sum(dim=-1, keepdim=True) + topk_ids.sum(dim=-1, keepdim=True).float()
        return SimpleNamespace(routed_out=(x.float() * scale + route_factor).to(torch.bfloat16))

    routed_experts = SimpleNamespace(
        router=router,
        quant_method=SimpleNamespace(apply=fake_apply),
        ascend_pertoken_scale=None,
        ascend_mc2_mask=None,
    )
    gate_calls = []

    def compute_router_logits(sh, rl):
        gate_calls.append((sh.shape[0], rl.dtype))
        return rl * 0.5

    shared = SimpleNamespace(
        prepare_input_before_routed=lambda x: x,
        forward=lambda x, _m: x + 1,
    )
    runner = SimpleNamespace(
        is_internal_router=True,
        _compute_router_logits=compute_router_logits,
        moe_config=SimpleNamespace(experts_per_token=2, num_experts=8),
        routed_experts=routed_experts,
        ascend_shared_experts=shared,
    )

    monkeypatch.setattr(mod, "get_current_hardware_profile", lambda: get_hardware_profile(AscendDeviceType.A2))
    monkeypatch.setattr(
        mod,
        "_EXTRA_CTX",
        SimpleNamespace(
            in_profile_run=False,
            moe_comm_type=MoECommType.ALLGATHER,
            max_tokens_across_dp=stride,
            moe_comm_method=None,
        ),
    )
    monkeypatch.setattr(mod, "get_moe_comm_method", lambda *a: method)
    monkeypatch.setattr(mod, "get_ep_group", lambda: SimpleNamespace(device_group=object(), world_size=ep_size))
    monkeypatch.setattr(mod, "_get_comm_stream", lambda _dev: _FakeStream())
    monkeypatch.setattr(mod.torch.npu, "current_stream", lambda: _FakeStream(), raising=False)
    monkeypatch.setattr(mod.torch.npu, "stream", lambda _s: nullcontext(), raising=False)
    monkeypatch.setattr(
        mod.torch_npu,
        "npu_moe_init_routing_v2",
        lambda x, idx, **kw: (
            x.to(torch.int8),
            None,
            None,
            torch.arange(1, x.shape[0] + 1, dtype=torch.float32) * 0.25,
        ),
        raising=False,
    )
    # Simulate rank 0 owning rows [0:q] and rank 1 owning rows [q:2q] with distinct peer offset.
    monkeypatch.setattr(
        mod.dist, "all_gather_into_tensor", lambda out, inp, group: out.copy_(torch.cat([inp, inp + 1], dim=0))
    )
    monkeypatch.setattr(mod.dist, "reduce_scatter_tensor", lambda out, inp, group: out.copy_(inp[: out.shape[0]] * 2))

    # Use FP16 activations with an FP32 router_logits input to verify both P1 fixes.
    hidden = (torch.arange(local_n * 4, dtype=torch.float32).reshape(local_n, 4) % 17 - 8).to(torch.float16)
    fp32_logits = torch.arange(local_n * 8, dtype=torch.float32).reshape(local_n, 8) * 0.01
    input_ids = torch.arange(local_n, dtype=torch.int64)
    shared_out, routed_out = mod.run_moe_microbatch_pipeline(runner, hidden, fp32_logits, hidden, input_ids)

    q_len = (stride + expected_chunks - 1) // expected_chunks
    assert len(apply_calls) == expected_chunks
    assert all(rows == ep_size * q_len for rows in apply_calls)
    assert gate_calls == [(local_n, torch.float32)]
    assert shared_out.shape == (local_n, 4) and torch.equal(shared_out, hidden + 1)
    assert routed_out.shape == (local_n, 4) and routed_out.dtype == torch.bfloat16
    refresh_ids.assert_called_once_with(input_ids, ep_size * stride)
    assert prepare.flat_ep and prepare.num_tokens == local_n

    # Verify per-row exact match against reference computation on local_n rows.
    if local_n > 0:
        scales = torch.arange(1, q_len + 1, dtype=torch.float32).repeat(expected_chunks)[:local_n, None] * 0.25
        gated = fp32_logits * 0.5
        w, ids = router._compute_native_routing(hidden, gated, torch.int32)
        rf = (hidden.to(torch.int8).float() * scales + w.sum(-1, keepdim=True) + ids.sum(-1, keepdim=True).float()).to(
            torch.bfloat16
        )
        torch.testing.assert_close(routed_out, rf * 2, rtol=0, atol=0)


def test_run_moe_microbatch_pipeline_profile_balance_and_exception_join(monkeypatch):
    """Profile runs preserve synthetic load balancing, and exceptions join comm_s."""
    wait_streams = []

    class _FakeStream:
        def record_event(self):
            return object()

        def wait_event(self, _ev):
            pass

        def wait_stream(self, other):
            wait_streams.append(other)

    main_s = _FakeStream()
    comm_s = _FakeStream()
    prepare = PrepareAndFinalizeWithAllGather.__new__(PrepareAndFinalizeWithAllGather)
    method = AllGatherCommImpl.__new__(AllGatherCommImpl)
    method.prepare_finalize = prepare
    router = AscendFusedTopKRouter.__new__(AscendFusedTopKRouter)
    # Collapse native routing onto experts (0, 1) to verify profile_run overrides it.
    router._compute_native_routing = lambda hs, rl, dtype, **kw: (
        torch.ones(hs.shape[0], 2, dtype=torch.float32),
        torch.zeros(hs.shape[0], 2, dtype=torch.int32),
    )
    router.is_routing_input_ids_producer = False
    router.routing_input_ids_buffer = None

    seen_ids = []

    def fake_apply(*, layer, x, topk_weights, topk_ids, shared_experts, shared_experts_input):
        seen_ids.append(topk_ids.clone())
        return SimpleNamespace(routed_out=torch.zeros(x.shape[0], 4, dtype=torch.bfloat16))

    runner = SimpleNamespace(
        is_internal_router=False,
        moe_config=SimpleNamespace(experts_per_token=2, num_experts=16),
        routed_experts=SimpleNamespace(
            router=router,
            quant_method=SimpleNamespace(apply=fake_apply),
            ascend_pertoken_scale=None,
            ascend_mc2_mask=None,
        ),
        ascend_shared_experts=SimpleNamespace(
            prepare_input_before_routed=lambda x: x,
            forward=Mock(side_effect=RuntimeError("boom")),
        ),
    )

    monkeypatch.setattr(mod, "get_current_hardware_profile", lambda: get_hardware_profile(AscendDeviceType.A2))
    monkeypatch.setattr(
        mod,
        "_EXTRA_CTX",
        SimpleNamespace(in_profile_run=True, moe_comm_type=MoECommType.ALLGATHER, max_tokens_across_dp=2049),
    )
    monkeypatch.setattr(mod, "get_moe_comm_method", lambda *a: method)
    monkeypatch.setattr(mod, "get_ep_group", lambda: SimpleNamespace(device_group=object(), world_size=1))
    monkeypatch.setattr(mod, "_get_comm_stream", lambda _dev: comm_s)
    monkeypatch.setattr(mod.torch.npu, "current_stream", lambda: main_s, raising=False)
    monkeypatch.setattr(mod.torch.npu, "stream", lambda _s: nullcontext(), raising=False)
    monkeypatch.setattr(
        mod.torch_npu,
        "npu_moe_init_routing_v2",
        lambda x, idx, **kw: (x.to(torch.int8), None, None, torch.ones(x.shape[0], dtype=torch.float32)),
        raising=False,
    )
    monkeypatch.setattr(mod.dist, "all_gather_into_tensor", lambda out, inp, group: out.copy_(inp))
    monkeypatch.setattr(mod.dist, "reduce_scatter_tensor", lambda out, inp, group: out.copy_(inp))

    hidden = torch.zeros(2049, 4, dtype=torch.bfloat16)
    logits = torch.zeros(2049, 16, dtype=torch.float32)
    with pytest.raises(RuntimeError, match="boom"):
        mod.run_moe_microbatch_pipeline(runner, hidden, logits, hidden, None)

    assert wait_streams == [comm_s]
    # Profile run enforces q_len >= min_tokens (2048) even when stride=2049.
    assert [t.shape[0] for t in seen_ids] == [2048, 2048]
    all_ids = torch.cat(seen_ids, dim=0)
    assert all_ids.unique().numel() > 2
