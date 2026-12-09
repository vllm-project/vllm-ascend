# SPDX-License-Identifier: Apache-2.0
"""Unit tests for Qwen4Exp HyperConnection and model LoRA support on Ascend."""

from __future__ import annotations

import sys
from types import ModuleType, SimpleNamespace
from unittest.mock import patch

import torch
from vllm.lora.layers.base import BaseLayerWithLoRA
from vllm.model_executor.layers.linear import MergedColumnParallelLinear
from vllm.model_executor.models.interfaces import supports_lora

from vllm_ascend.models.qwen4_exp.hc_fused import (
    AscendTextGatedResidual,
    bind_model_textgr_chain,
    prepare_model_textgr_weights,
)
from vllm_ascend.models.qwen4_exp.model import (
    AscendQwen4ExpForCausalLM,
    AscendQwen4ExpForConditionalGeneration,
    AscendQwen4ExpModel,
)
from vllm_ascend.utils import vllm_version_is


class _DummyLoRALinear(BaseLayerWithLoRA):
    """Minimal BaseLayerWithLoRA wrapper preserving base attribute forwarding."""

    def __init__(self, base_layer: torch.nn.Module, delta: torch.Tensor) -> None:
        super().__init__()
        self.base_layer = base_layer
        self._delta = delta

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.base_layer(x) + x @ self._delta.t()


def _install_fake_textgr(monkeypatch, call_log: list[str]) -> None:
    def fake_op(hidden, w_down, w_up, *, w_gate, gamma, **_kwargs):
        del w_down, w_up, gamma
        call_log.append("textgr")
        bsz, rows, dim = hidden.shape
        return (
            torch.zeros((bsz, rows, dim // 2), dtype=hidden.dtype),
            torch.ones((bsz, rows, 2), dtype=hidden.dtype) if w_gate is not None else torch.empty(0),
        )

    parts = ("cann_ops_transformer", "ops", "mhc", "text_gated_residual", "text_gated_residual")
    for idx in range(1, len(parts) + 1):
        mod = ModuleType(".".join(parts[:idx]))
        if idx == len(parts):
            mod.text_gated_residual_op_builder = object()  # type: ignore[attr-defined]
        monkeypatch.setitem(sys.modules, mod.__name__, mod)
    monkeypatch.setattr(torch.ops, "cann_ops_transformer", SimpleNamespace(text_gated_residual=fake_op), raising=False)


def _make_hc_module(use_combine: bool) -> AscendTextGatedResidual:
    down: torch.nn.Module
    if use_combine:
        with patch("vllm.distributed.parallel_state._TP", SimpleNamespace(rank_in_group=0, world_size=1)):
            down = MergedColumnParallelLinear(
                16,
                [4, 2, 10] if vllm_version_is("0.34.0") else [4, 2],
                bias=False,
                params_dtype=torch.bfloat16,
                disable_tp=True,
                **({} if vllm_version_is("0.34.0") else {"padding_size": 10}),
            )
    else:
        down = torch.nn.Linear(16, 4, bias=False, dtype=torch.bfloat16)
    up = torch.nn.Linear(4, 16, bias=False, dtype=torch.bfloat16)
    torch.nn.init.ones_(down.weight)
    torch.nn.init.ones_(up.weight)

    def fake_init(self, *_args, **_kwargs):
        torch.nn.Module.__init__(self)
        self.config = SimpleNamespace(hc_per_branch_norm=True, hc_lowrank=4, rms_norm_eps=1e-6)
        self.hc_count, self.hc_lowrank, self.hidden_size, self.use_combine = 2, 4, 8, use_combine
        self.pad_size = 10 if use_combine else 0
        self.hc_norm = torch.nn.RMSNorm(16, dtype=torch.bfloat16)
        self.hc_norm.weight.data.zero_()
        setattr(self, "input_mix_weight_down_block_inject" if use_combine else "input_mix_weight_down", down)
        self.input_mix_weight_up = up

    with patch.object(AscendTextGatedResidual.__bases__[0], "__init__", fake_init):
        return AscendTextGatedResidual()


def test_hc_lora_wrap_disables_entire_chain_and_preserves_reload_and_mtp(monkeypatch) -> None:
    calls: list[str] = []
    _install_fake_textgr(monkeypatch, calls)

    target = torch.nn.Module()
    target.attn_hc = _make_hc_module(use_combine=True)
    target.mlp_hc = _make_hc_module(use_combine=True)
    target.final_hc = _make_hc_module(use_combine=False)
    mtp = torch.nn.Module()
    mtp.hc = _make_hc_module(use_combine=True)

    bind_model_textgr_chain(target)
    prepare_model_textgr_weights(target)
    prepare_model_textgr_weights(mtp)

    # Before LoRA wrap, target and MTP both execute TextGatedResidual.
    x = torch.ones((2, 16), dtype=torch.bfloat16)
    target.attn_hc.mix(x)
    mtp.hc.mix(x)
    assert calls == ["textgr", "textgr"]
    calls.clear()

    # Wrapping ONLY ONE projection disables TextGR across the entire target chain
    # (preventing silent LoRA drop and cross-stage sigmoid drift) while keeping MTP on TextGR.
    delta_up = torch.full((16, 4), 0.25, dtype=torch.bfloat16)
    target.mlp_hc.input_mix_weight_up = _DummyLoRALinear(target.mlp_hc.input_mix_weight_up, delta_up)
    assert target.attn_hc._textgr_enabled is False
    assert target.mlp_hc._textgr_enabled is False
    assert target.final_hc._textgr_enabled is False
    assert mtp.hc._textgr_enabled is True

    # Reloading weights must keep TextGR disabled while LoRA wrapper remains attached.
    prepare_model_textgr_weights(target)
    assert target.attn_hc._textgr_enabled is False
    assert target.final_hc._textgr_enabled is False

    # Unwrapped MTP still calls TextGR; wrapped target routes mix/combine/combine_and_mix via super().
    mtp.hc.mix(x)
    assert calls == ["textgr"]
    calls.clear()
    base_cls = AscendTextGatedResidual.__bases__[0]
    with (
        patch.object(base_cls, "mix", return_value=(x, x[:, :8], torch.zeros(2, 2))) as m_mix,
        patch.object(base_cls, "combine", return_value=x) as m_combine,
        patch.object(base_cls, "combine_and_mix", return_value=(x, x[:, :8], torch.zeros(2, 2))) as m_cam,
    ):
        target.attn_hc.mix(x)
        target.attn_hc.combine(x, x[:, :8], torch.zeros(2, 2))
        target.attn_hc.combine_and_mix(x, x[:, :8], torch.zeros(2, 2))
        m_mix.assert_called_once()
        m_combine.assert_called_once()
        m_cam.assert_called_once()
    assert calls == []

    # Wrapping input_mix_weight_down_block_inject also sync-disables an independent chain.
    other = torch.nn.Module()
    other.first_hc = _make_hc_module(use_combine=True)
    other.second_hc = _make_hc_module(use_combine=False)
    bind_model_textgr_chain(other)
    assert other.first_hc._textgr_enabled is True and other.second_hc._textgr_enabled is True
    other.first_hc.input_mix_weight_down_block_inject = _DummyLoRALinear(
        other.first_hc.input_mix_weight_down_block_inject,
        torch.zeros((16, 16), dtype=torch.bfloat16),
    )
    assert other.first_hc._textgr_enabled is False
    assert other.second_hc._textgr_enabled is False


def test_qwen4_models_preserve_lora_interface_skip_mtp_and_bind_textgr_chain() -> None:
    for cls in (AscendQwen4ExpForCausalLM, AscendQwen4ExpForConditionalGeneration):
        assert supports_lora(cls)
        assert "mtp." in cls.lora_skip_prefixes
        for key in (
            "qkv_proj",
            "gate_up_proj",
            "kv_proj",
            "in_proj_qkvz",
            "in_proj_ba",
            "input_mix_weight_down_block_inject",
        ):
            assert key in cls.packed_modules_mapping

    def fake_super_init(self, *, vllm_config, prefix=""):
        del vllm_config, prefix
        torch.nn.Module.__init__(self)
        self.hc_a = _make_hc_module(use_combine=True)
        self.hc_b = _make_hc_module(use_combine=False)

    fake_cfg = SimpleNamespace(
        parallel_config=SimpleNamespace(prefill_context_parallel_size=1, use_ubatching=False),
    )
    with patch.object(AscendQwen4ExpModel.__bases__[0], "__init__", fake_super_init):
        model = AscendQwen4ExpModel(vllm_config=fake_cfg)  # type: ignore[arg-type]

    assert model.hc_a._textgr_chain_state is model.hc_b._textgr_chain_state
    model.hc_a.input_mix_weight_up = _DummyLoRALinear(
        model.hc_a.input_mix_weight_up,
        torch.zeros((16, 4), dtype=torch.bfloat16),
    )
    assert model.hc_a._textgr_enabled is False
    assert model.hc_b._textgr_enabled is False
