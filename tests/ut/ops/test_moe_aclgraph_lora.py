# SPDX-License-Identifier: Apache-2.0
"""Unit tests for generic MoE/EP and ACLGraph LoRA compatibility on Ascend."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

import torch
from vllm.config import LoRAConfig, VllmConfig
from vllm.config.compilation import CUDAGraphMode
from vllm.lora.layers.base import BaseLayerWithLoRA

from vllm_ascend.ascend_config import clear_ascend_config, init_ascend_config
from vllm_ascend.ops.fused_moe.fused_moe import AscendMoERunner
from vllm_ascend.ops.fused_moe.prepare_finalize import PrepareAndFinalizeWithAllGather
from vllm_ascend.ops.fused_moe.shared_experts import AscendSharedExperts, SharedExpertMLPPath
from vllm_ascend.quantization.quant_type import QuantType
from vllm_ascend.utils import clear_enable_sp
from vllm_ascend.worker.v2.aclgraph_utils import ModelAclGraphManager
from vllm_ascend.worker.v2.spec_decode.target_dependent_ar.aclgraph import (
    AutoRegressiveAclGraphManager,
    get_draft_prefill_cudagraph_mode,
)


class _DummyLoRALinear(BaseLayerWithLoRA):
    def __init__(self, base_layer: torch.nn.Linear, delta: torch.Tensor) -> None:
        super().__init__()
        self.base_layer = base_layer
        self._delta = delta

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.base_layer(x) + x @ self._delta.t()


def test_ascend_config_disables_shared_expert_dp_under_lora(monkeypatch, tmp_path) -> None:
    monkeypatch.chdir(tmp_path)
    try:
        clear_ascend_config()
        clear_enable_sp()
        vc = VllmConfig()
        vc.parallel_config.tensor_parallel_size = 2
        vc.parallel_config.data_parallel_size = 2
        vc.parallel_config.enable_expert_parallel = True
        vc.additional_config = {"enable_shared_expert_dp": True}
        vc.lora_config = LoRAConfig(max_loras=1, max_lora_rank=8)
        with patch("vllm_ascend.platform.NPUPlatform.check_and_update_config"):
            assert init_ascend_config(vc).enable_shared_expert_dp is False
    finally:
        clear_ascend_config()
        clear_enable_sp()


def test_shared_expert_and_router_gate_lora_bypass_quant_and_fp32_shortcuts() -> None:
    base_gu = torch.nn.Linear(16, 32, bias=False)
    base_gu.weight_scale = torch.ones(32)  # type: ignore[attr-defined]
    base_gu.output_size_per_partition = 128  # type: ignore[attr-defined]
    base_down = torch.nn.Linear(16, 16, bias=False)
    base_down.weight_scale = torch.ones(16)  # type: ignore[attr-defined]

    se = object.__new__(AscendSharedExperts)
    se.lora_context = None
    se.quant_type = QuantType.W8A8
    se.multistream_overlap = True
    se._a8_int_fused_activation_supported = True
    se.layer = SimpleNamespace(gate_up_proj=_DummyLoRALinear(base_gu, torch.zeros(32, 16)), down_proj=base_down)
    assert se._select_mlp_path() is SharedExpertMLPPath.LINEAR_WRAPPER
    x = torch.randn(2, 16)
    assert se._prepare_linear_input_for_overlap(se.layer.gate_up_proj, x) is x
    se.quant_type = QuantType.W8A8MXFP
    assert se._can_fuse_w8a8_mxfp_activation(torch.randn(2, 32, dtype=torch.bfloat16)) is False

    base_gate = torch.nn.Linear(8, 4, bias=False)
    base_gate.weight_fp32 = base_gate.weight.detach().float()  # type: ignore[attr-defined]
    delta = torch.ones((4, 8))
    runner = object.__new__(AscendMoERunner)
    torch.nn.Module.__init__(runner)
    runner.gate = _DummyLoRALinear(base_gate, delta)
    gx = torch.ones((2, 8))
    expected = base_gate(gx) + gx @ delta.t()
    torch.testing.assert_close(runner._apply_router_linear(gx), expected)
    torch.testing.assert_close(runner._compute_router_logits(gx, gx), expected)


def test_prepare_allgather_ep_group_skips_dynamic_quant_under_lora(monkeypatch) -> None:
    prep = object.__new__(PrepareAndFinalizeWithAllGather)
    monkeypatch.setattr(prep, "lora_context", object(), raising=False)
    monkeypatch.setattr(prep, "dynamic_mx_quant_scale_alg", 0, raising=False)
    x = torch.randn(2, 8, dtype=torch.bfloat16)
    logits = torch.randn(2, 4, dtype=torch.bfloat16)
    with (
        patch("vllm_ascend.ops.fused_moe.prepare_finalize.torch_npu") as mock_npu,
        patch(
            "vllm_ascend.ops.fused_moe.prepare_finalize.torch.ops.vllm.maybe_all_gather_and_maybe_unpad",
            side_effect=lambda t: t,
        ),
    ):
        for qtype in (QuantType.W8A8, QuantType.W8A8MXFP, QuantType.W4A8MXFP, QuantType.W4A4MXFP):
            out = prep._prepare_with_ep_group(x, logits, qtype)
            assert out.pertoken_scale is None
    mock_npu.npu_dynamic_quant.assert_not_called()
    mock_npu.npu_dynamic_mx_quant.assert_not_called()


def test_ep_lora_downgrades_target_and_draft_aclgraph_modes() -> None:
    ep_cfg: Any = SimpleNamespace(
        lora_config=object(),
        parallel_config=SimpleNamespace(
            prefill_context_parallel_size=1,
            enable_expert_parallel=True,
            world_size_across_dp=2,
            pipeline_parallel_size=1,
        ),
        model_config=SimpleNamespace(is_moe=True),
    )
    ep1_cfg: Any = SimpleNamespace(
        lora_config=object(),
        parallel_config=SimpleNamespace(
            prefill_context_parallel_size=1,
            enable_expert_parallel=True,
            world_size_across_dp=1,
            pipeline_parallel_size=1,
        ),
        model_config=SimpleNamespace(is_moe=True),
    )
    tp_cfg: Any = SimpleNamespace(
        lora_config=object(),
        parallel_config=SimpleNamespace(
            prefill_context_parallel_size=1,
            enable_expert_parallel=False,
            world_size_across_dp=2,
            pipeline_parallel_size=1,
        ),
        model_config=SimpleNamespace(is_moe=True),
    )
    pcp_cfg: Any = SimpleNamespace(
        lora_config=None,
        parallel_config=SimpleNamespace(
            prefill_context_parallel_size=2,
            enable_expert_parallel=False,
            world_size_across_dp=2,
            pipeline_parallel_size=1,
        ),
    )
    all_modes = (
        CUDAGraphMode.FULL_DECODE_ONLY,
        CUDAGraphMode.FULL_AND_PIECEWISE,
        CUDAGraphMode.PIECEWISE,
        CUDAGraphMode.FULL,
    )
    target_modes: list[CUDAGraphMode] = []
    draft_modes: list[CUDAGraphMode] = []

    def _record(bucket: list[CUDAGraphMode]):
        def _init(self, _cfg, _dev, cudagraph_mode, *args, **kwargs):
            del args, kwargs
            bucket.append(cudagraph_mode)
            self._capture_descs = {}

        return _init

    dev = torch.device("cpu")
    runner: Any = SimpleNamespace(update_stream=None)
    with (
        patch.object(ModelAclGraphManager.__bases__[1], "__init__", _record(target_modes)),
        patch.object(ModelAclGraphManager.__bases__[1], "needs_capture", return_value=False),
        patch("vllm_ascend.worker.v2.aclgraph_utils.is_moe_model", return_value=True),
        patch("vllm_ascend.worker.v2.aclgraph_utils.is_drafter_moe_model", return_value=True),
        patch("vllm_ascend.worker.v2.aclgraph_utils.expert_offload.prepare_graph_capture"),
        patch.object(AutoRegressiveAclGraphManager.__bases__[1], "__init__", _record(draft_modes)),
        patch.object(AutoRegressiveAclGraphManager.__bases__[1], "needs_capture", return_value=False),
    ):
        for mode in all_modes:
            ModelAclGraphManager(ep_cfg, dev, mode, {1: 1}, runner)
            assert get_draft_prefill_cudagraph_mode(ep_cfg, mode) is CUDAGraphMode.NONE
        ModelAclGraphManager(ep1_cfg, dev, CUDAGraphMode.FULL_DECODE_ONLY, {1: 1}, runner)
        ep1_mode = get_draft_prefill_cudagraph_mode(ep1_cfg, CUDAGraphMode.FULL_DECODE_ONLY)
        assert ep1_mode is CUDAGraphMode.FULL_DECODE_ONLY
        ModelAclGraphManager(tp_cfg, dev, CUDAGraphMode.FULL_DECODE_ONLY, {1: 1}, runner)
        ModelAclGraphManager(tp_cfg, dev, CUDAGraphMode.FULL_AND_PIECEWISE, {1: 1}, runner)
        tp_mode = get_draft_prefill_cudagraph_mode(tp_cfg, CUDAGraphMode.FULL_DECODE_ONLY)
        assert tp_mode is CUDAGraphMode.FULL_DECODE_ONLY
        assert get_draft_prefill_cudagraph_mode(pcp_cfg, CUDAGraphMode.FULL_AND_PIECEWISE) is CUDAGraphMode.PIECEWISE
        AutoRegressiveAclGraphManager(
            ep_cfg, dev, CUDAGraphMode.FULL_AND_PIECEWISE, {1: 1}, is_draft_model_prefill=False
        )
        AutoRegressiveAclGraphManager(ep_cfg, dev, CUDAGraphMode.PIECEWISE, {4: 4}, is_draft_model_prefill=True)
        AutoRegressiveAclGraphManager(
            ep1_cfg, dev, CUDAGraphMode.FULL_DECODE_ONLY, {1: 1}, is_draft_model_prefill=False
        )
        AutoRegressiveAclGraphManager(tp_cfg, dev, CUDAGraphMode.FULL_DECODE_ONLY, {1: 1}, is_draft_model_prefill=False)

    expected = [
        *([CUDAGraphMode.NONE] * 4),
        CUDAGraphMode.FULL_DECODE_ONLY,
        CUDAGraphMode.FULL_DECODE_ONLY,
        CUDAGraphMode.FULL_AND_PIECEWISE,
    ]
    assert target_modes == expected
    assert draft_modes == [
        CUDAGraphMode.NONE,
        CUDAGraphMode.NONE,
        CUDAGraphMode.FULL_DECODE_ONLY,
        CUDAGraphMode.FULL_DECODE_ONLY,
    ]
