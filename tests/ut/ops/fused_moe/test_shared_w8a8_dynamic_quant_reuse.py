# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import MagicMock, call

import torch

from vllm_ascend.ops.fused_moe import prepare_finalize as pf_mod
from vllm_ascend.ops.fused_moe import shared_experts as shared_mod
from vllm_ascend.ops.fused_moe.prepare_finalize import PrepareAndFinalizeWithAllGather
from vllm_ascend.quantization.quant_type import QuantType


def _make_allgather_pf() -> PrepareAndFinalizeWithAllGather:
    pf = object.__new__(PrepareAndFinalizeWithAllGather)
    pf.moe_config = SimpleNamespace(ep_size=2, tp_size=2, dp_size=1, is_sequence_parallel=True)
    pf.num_tokens = 0
    return pf


def test_prepare_with_ep_group_reuses_pre_quantized_w8a8(monkeypatch):
    pf = _make_allgather_pf()
    hidden = torch.randn(4, 16, dtype=torch.bfloat16)
    router_logits = torch.randn(4, 8, dtype=torch.bfloat16)
    xq = torch.randint(-127, 127, (4, 16), dtype=torch.int8)
    scale = torch.ones(4, dtype=torch.float32)
    evt = MagicMock()
    stream = MagicMock()
    record_xq = MagicMock()
    record_scale = MagicMock()
    monkeypatch.setattr(xq, "record_stream", record_xq)
    monkeypatch.setattr(scale, "record_stream", record_scale)

    def gather(tensor):
        # Both source buffers must be protected before any collective can fail.
        stream.wait_event.assert_called_once_with(evt)
        record_xq.assert_called_once_with(stream)
        record_scale.assert_called_once_with(stream)
        return torch.cat((tensor, tensor), dim=0)

    dynamic_quant_mock = MagicMock(side_effect=AssertionError("npu_dynamic_quant should be skipped"))
    monkeypatch.setattr(pf_mod.torch_npu, "npu_dynamic_quant", dynamic_quant_mock, raising=False)
    monkeypatch.setattr(torch, "npu", SimpleNamespace(current_stream=lambda: stream), raising=False)
    monkeypatch.setattr(
        torch.ops.vllm,
        "maybe_all_gather_and_maybe_unpad",
        gather,
        raising=False,
    )

    out = pf.prepare(
        hidden,
        router_logits,
        quant_type=QuantType.W8A8,
        pre_quantized_w8a8=(xq, scale, evt),
    )

    dynamic_quant_mock.assert_not_called()
    torch.testing.assert_close(out.hidden_states, torch.cat((xq, xq)))
    torch.testing.assert_close(out.pertoken_scale, torch.cat((scale, scale)))


def test_prepare_with_ep_group_falls_back_on_shape_mismatch(monkeypatch):
    pf = _make_allgather_pf()
    hidden = torch.randn(4, 16, dtype=torch.bfloat16)
    router_logits = torch.randn(4, 8, dtype=torch.bfloat16)
    wrong_xq = torch.randint(-127, 127, (2, 16), dtype=torch.int8)
    wrong_scale = torch.ones(2, dtype=torch.float32)
    fresh_xq = torch.randint(-127, 127, (4, 16), dtype=torch.int8)
    fresh_scale = torch.ones(4, dtype=torch.float32)

    dynamic_quant_mock = MagicMock(return_value=(fresh_xq, fresh_scale))
    monkeypatch.setattr(pf_mod.torch_npu, "npu_dynamic_quant", dynamic_quant_mock, raising=False)
    monkeypatch.setattr(
        torch.ops.vllm,
        "maybe_all_gather_and_maybe_unpad",
        lambda t: t,
        raising=False,
    )

    out = pf.prepare(
        hidden,
        router_logits,
        quant_type=QuantType.W8A8,
        pre_quantized_w8a8=(wrong_xq, wrong_scale, MagicMock()),
    )

    dynamic_quant_mock.assert_called_once_with(hidden)
    assert out.hidden_states is fresh_xq
    assert out.pertoken_scale is fresh_scale


def test_shared_w8a8_waits_on_submission_stream(monkeypatch):
    shared = object.__new__(shared_mod.AscendSharedExperts)
    shared.multistream_overlap = True
    shared.parallel_mode = lambda: shared_mod.SharedExpertParallelMode.SEQUENCE_PARALLEL_SEDP
    shared._select_mlp_path = lambda: shared_mod.SharedExpertMLPPath.A8_INT_FUSED
    shared.layer = SimpleNamespace(gate_up_proj=SimpleNamespace(weight=object(), weight_scale=object()))
    hidden = torch.randn(4, 16, dtype=torch.bfloat16)
    xq = torch.ones_like(hidden, dtype=torch.int8)
    scale = torch.ones(4)
    stream = MagicMock()
    input_ready, router_ready = object(), object()
    current_stream = MagicMock(side_effect=AssertionError("submission stream is already known"))
    monkeypatch.setattr(torch, "npu", SimpleNamespace(current_stream=current_stream), raising=False)
    monkeypatch.setattr(shared_mod, "shared_experts_calculation_stream", lambda: stream)
    monkeypatch.setattr(shared_mod, "npu_stream_switch", lambda *args, **kwargs: nullcontext())
    monkeypatch.setattr(shared_mod.torch_npu, "npu_dynamic_quant", lambda x: (xq, scale), raising=False)
    monkeypatch.setattr(shared_mod.torch_npu, "npu_quant_matmul", MagicMock(), raising=False)

    prepared = shared.prepare_for_router_overlap(shared_mod.PreparedSharedExpertInput(hidden), input_ready)
    assert prepared is not None
    submitted = shared.enqueue_gate_up_after_router(prepared, router_ready)

    assert stream.method_calls == [call.wait_event(input_ready), call.record_event(), call.wait_event(router_ready)]
    assert submitted.pre_quantized_w8a8 == (xq, scale, stream.record_event.return_value)
    current_stream.assert_not_called()
