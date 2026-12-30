# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from types import SimpleNamespace
from unittest.mock import MagicMock

import torch

from vllm_ascend.ops.fused_moe import prepare_finalize as pf_mod
from vllm_ascend.ops.fused_moe.prepare_finalize import PrepareAndFinalizeWithAllGather
from vllm_ascend.quantization.quant_type import QuantType


def _make_allgather_pf() -> PrepareAndFinalizeWithAllGather:
    pf = object.__new__(PrepareAndFinalizeWithAllGather)
    pf.moe_config = SimpleNamespace(ep_size=8, tp_size=8, dp_size=1)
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

    dynamic_quant_mock = MagicMock(side_effect=AssertionError("npu_dynamic_quant should be skipped"))
    monkeypatch.setattr(pf_mod.torch_npu, "npu_dynamic_quant", dynamic_quant_mock, raising=False)
    monkeypatch.setattr(torch, "npu", SimpleNamespace(current_stream=lambda: stream), raising=False)
    monkeypatch.setattr(
        torch.ops.vllm,
        "maybe_all_gather_and_maybe_unpad",
        lambda t: t,
        raising=False,
    )

    out = pf._prepare_with_ep_group(
        hidden,
        router_logits,
        quant_type=QuantType.W8A8,
        pre_quantized_w8a8=(xq, scale, evt),
    )

    stream.wait_event.assert_called_once_with(evt)
    dynamic_quant_mock.assert_not_called()
    assert out.hidden_states is xq
    assert out.pertoken_scale is scale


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

    out = pf._prepare_with_ep_group(
        hidden,
        router_logits,
        quant_type=QuantType.W8A8,
        pre_quantized_w8a8=(wrong_xq, wrong_scale, None),
    )

    dynamic_quant_mock.assert_called_once_with(hidden)
    assert out.hidden_states is fresh_xq
    assert out.pertoken_scale is fresh_scale
