# SPDX-License-Identifier: Apache-2.0
"""Unit tests for Qwen4Exp HyperConnection and model LoRA support on Ascend."""

from __future__ import annotations

import sys
from contextlib import contextmanager
from types import ModuleType, SimpleNamespace
from unittest.mock import patch

import pytest
import torch
from vllm.config.lora import LoRAConfig
from vllm.lora.layers.base import BaseLayerWithLoRA
from vllm.lora.layers.column_parallel_linear import MergedColumnParallelLinearWithLoRA
from vllm.lora.layers.replicated_linear import ReplicatedLinearWithLoRA
from vllm.lora.ops import torch_ops as torch_lora_ops
from vllm.model_executor.layers.linear import MergedColumnParallelLinear, ReplicatedLinear
from vllm.model_executor.models.interfaces import supports_lora
from vllm.models.qwen4_exp.amd import hyperconnection as upstream_hc

from vllm_ascend.lora.lora_ops import _LORA_WRAPPER_IDS, _LORA_WRAPPERS
from vllm_ascend.lora.punica_npu import PunicaWrapperNPU
from vllm_ascend.models.qwen4_exp import hc_fused as hc_fused_mod
from vllm_ascend.models.qwen4_exp.hc_fused import (
    AscendTextGatedResidual,
    _TPShardedPunicaWrapper,
    bind_model_textgr_chain,
    prepare_model_textgr_weights,
)
from vllm_ascend.models.qwen4_exp.model import (
    AscendQwen4ExpForCausalLM,
    AscendQwen4ExpForConditionalGeneration,
    AscendQwen4ExpModel,
)


class _DummyLoRALinear(BaseLayerWithLoRA):
    """Minimal BaseLayerWithLoRA wrapper preserving base attribute forwarding."""

    def __init__(self, base_layer: torch.nn.Module, delta: torch.Tensor) -> None:
        super().__init__()
        self.base_layer = base_layer
        self._delta = delta

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base_layer(x)
        if isinstance(out, tuple):
            out = out[0]
        return out + x @ self._delta.t()


def _ref_grouped_gemma_rmsnorm(
    x: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    num_groups: int,
) -> torch.Tensor:
    grouped = x.float().view(x.shape[0], num_groups, -1)
    normed = grouped * torch.rsqrt(grouped.square().mean(dim=-1, keepdim=True) + eps)
    affine = weight.float().view(num_groups, -1) if weight.numel() == x.shape[1] else weight.float().view(1, -1)
    return (normed * (1.0 + affine)).flatten(1).to(x.dtype)


def _ref_hc_silu(x: torch.Tensor, hc_count: int) -> torch.Tensor:
    scaled = x.float() / hc_count
    return (scaled * torch.sigmoid(scaled)).to(x.dtype)


def _ref_hc_gate_mix(x: torch.Tensor, gate: torch.Tensor, hc_count: int) -> torch.Tensor:
    x_g = x.float().view(x.shape[0], hc_count, -1)
    g_g = torch.sigmoid(gate.float().view(gate.shape[0], hc_count, -1))
    return (x_g * g_g).mean(dim=1).to(x.dtype)


def _ref_hc_combine(
    residual: torch.Tensor,
    block_output: torch.Tensor,
    injection_logits: torch.Tensor | None,
    hc_count: int,
) -> torch.Tensor:
    res = residual.float().view(residual.shape[0], hc_count, -1)
    scale: torch.Tensor | float = (
        2.0 * torch.sigmoid(injection_logits.float() / hc_count).unsqueeze(-1) if injection_logits is not None else 1.0
    )
    return (res + scale * block_output.float().unsqueeze(1)).flatten(1).to(residual.dtype)


def _ref_hc_combine_norm(
    residual: torch.Tensor,
    block_output: torch.Tensor,
    injection_logits: torch.Tensor | None,
    norm_weight: torch.Tensor,
    eps: float,
    hc_count: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    combined = _ref_hc_combine(residual, block_output, injection_logits, hc_count)
    return combined, _ref_grouped_gemma_rmsnorm(combined, norm_weight, eps, hc_count)


def _install_cpu_hc_ops(monkeypatch: pytest.MonkeyPatch) -> None:
    from vllm_ascend.ops.linear import AscendUnquantizedLinearMethod

    monkeypatch.setattr(upstream_hc, "grouped_gemma_rmsnorm", _ref_grouped_gemma_rmsnorm)
    monkeypatch.setattr(upstream_hc, "hc_silu", _ref_hc_silu)
    monkeypatch.setattr(upstream_hc, "hc_gate_mix", _ref_hc_gate_mix)
    monkeypatch.setattr(upstream_hc, "hc_combine", _ref_hc_combine)
    monkeypatch.setattr(upstream_hc, "hc_combine_norm", _ref_hc_combine_norm)
    monkeypatch.setattr(
        AscendUnquantizedLinearMethod,
        "apply",
        lambda _self, layer, x, bias=None: torch.nn.functional.linear(x, layer.weight, bias),
    )


def _install_fake_textgr(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    call_log: list[str] = []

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
    _install_cpu_hc_ops(monkeypatch)
    return call_log


def _make_hc_module(use_combine: bool, *, use_vllm_replicated_up: bool = False) -> AscendTextGatedResidual:
    down: torch.nn.Module
    with patch("vllm.distributed.parallel_state._TP", SimpleNamespace(rank_in_group=0, world_size=1)):
        if use_combine:
            down = MergedColumnParallelLinear(
                16,
                [4, 2],
                bias=False,
                params_dtype=torch.bfloat16,
                disable_tp=True,
                return_bias=False,
                padding_size=10,
            )
        else:
            down = ReplicatedLinear(16, 4, bias=False, params_dtype=torch.bfloat16, return_bias=False)
        if use_vllm_replicated_up:
            up: torch.nn.Module = ReplicatedLinear(4, 16, bias=False, params_dtype=torch.bfloat16, return_bias=False)
        else:
            up = torch.nn.Linear(4, 16, bias=False, dtype=torch.bfloat16)
    torch.nn.init.constant_(down.weight, 0.1)
    torch.nn.init.constant_(up.weight, 0.1)

    def fake_init(self, *_args, **_kwargs):
        torch.nn.Module.__init__(self)
        self.config = SimpleNamespace(hc_per_branch_norm=True, hc_lowrank=4, rms_norm_eps=1e-6)
        self.hc_count, self.hc_lowrank, self.hidden_size, self.use_combine = 2, 4, 8, use_combine
        self.pad_size = 10 if use_combine else 0
        self.hc_two_stage_max_tokens = 0
        self.hc_norm = torch.nn.RMSNorm(16, dtype=torch.bfloat16)
        self.hc_norm.weight.data.zero_()
        setattr(self, "input_mix_weight_down_block_inject" if use_combine else "input_mix_weight_down", down)
        self.input_mix_weight_up = up

    with patch.object(AscendTextGatedResidual.__bases__[0], "__init__", fake_init):
        return AscendTextGatedResidual()


def _make_cpu_punica_wrapper(
    token_lora_indices: torch.Tensor,
    *,
    valid_tokens: int,
    is_prefill: bool,
    single_lora_mask: torch.Tensor | None = None,
) -> PunicaWrapperNPU:
    wrapper = object.__new__(PunicaWrapperNPU)
    wrapper._single_lora_slot = False
    wrapper._single_lora_mask = single_lora_mask
    wrapper._lora_shrink_buffers = {}
    wrapper._lora_triton_workspaces = {}
    wrapper._max_num_batched_tokens = int(token_lora_indices.size(0))
    wrapper._wrapper_id = next(_LORA_WRAPPER_IDS)
    _LORA_WRAPPERS[wrapper._wrapper_id] = wrapper
    wrapper.is_prefill = is_prefill
    wrapper.no_lora = False
    wrapper._use_torch_ops = False
    wrapper.bgmv_shrink = torch_lora_ops.bgmv_shrink
    wrapper.bgmv_expand = torch_lora_ops.bgmv_expand
    wrapper.bgmv_expand_slice = torch_lora_ops.bgmv_expand_slice
    wrapper.sgmv_shrink = torch_lora_ops.sgmv_shrink
    wrapper.sgmv_expand = torch_lora_ops.sgmv_expand
    wrapper.sgmv_expand_slice = torch_lora_ops.sgmv_expand_slice
    wrapper._token_lora_indices = token_lora_indices
    wrapper.indices_len = [valid_tokens, valid_tokens, valid_tokens, valid_tokens]

    def _update_metadata_prefix_only(new_indices: torch.Tensor) -> None:
        # Mirror upstream PunicaWrapperBase.update_metadata: write only [:valid_tokens].
        n = int(new_indices.size(0))
        wrapper._token_lora_indices[:n].copy_(new_indices)
        wrapper.indices_len[0] = n
        if wrapper._single_lora_mask is not None:
            wrapper._single_lora_mask[:n].copy_(
                wrapper._token_lora_indices[:n].eq(0).to(wrapper._single_lora_mask.dtype).unsqueeze(1)
            )

    wrapper.update_metadata = _update_metadata_prefix_only  # type: ignore[method-assign]
    # Populate global prefill_metadata covering all valid_tokens (V1 always sets is_prefill=True).
    valid_slice = token_lora_indices[:valid_tokens]
    wrapper._seq_start_locs = torch.arange(valid_tokens, dtype=torch.long)
    wrapper._seq_lengths = torch.ones(valid_tokens, dtype=torch.long)
    wrapper._lora_indices_per_batch = valid_slice.clone()
    wrapper.batch_size = valid_tokens
    wrapper.max_length = 1
    wrapper.token_nums = valid_tokens
    return wrapper


def test_hc_lora_wrap_disables_entire_chain_and_preserves_reload_and_mtp(monkeypatch: pytest.MonkeyPatch) -> None:
    calls = _install_fake_textgr(monkeypatch)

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
    x = torch.arange(32, dtype=torch.bfloat16).view(2, 16) * 0.1 + 0.5
    target.attn_hc.mix(x)
    mtp.hc.mix(x)
    assert calls == ["textgr", "textgr"]
    calls.clear()

    # Compute unwrapped upstream GatedResidual.mix baseline before LoRA wrapping.
    base_cls = AscendTextGatedResidual.__bases__[0]
    _, base_mixed, base_inj = base_cls.mix(target.mlp_hc, x)

    # Wrapping ONLY ONE projection disables TextGR across the entire target chain
    # (preventing silent LoRA drop and cross-stage sigmoid drift) while keeping MTP on TextGR.
    orig_mlp_up = target.mlp_hc.input_mix_weight_up
    nz_calls: list[tuple[str, bool]] = []

    def _fake_prepare_nz(self: AscendTextGatedResidual) -> bool:
        if not self._textgr_enabled or self._textgr_up is None or self._textgr_down is None:
            self._textgr_nz_down = self._textgr_nz_up = None
            return False
        self._textgr_nz_down = self._merged_textgr_down().clone()
        self._textgr_nz_up = self._textgr_up.clone()
        return True

    monkeypatch.setattr(AscendTextGatedResidual, "prepare_textgr_nz_weights", _fake_prepare_nz)
    # Prepare initial ND + NZ pairs on target before wrapping.
    prepare_model_textgr_weights(target)
    for mod in (target.attn_hc, target.mlp_hc, target.final_hc):
        assert mod._textgr_down is not None and mod._textgr_up is not None
        assert mod._textgr_nz_down is not None and mod._textgr_nz_up is not None

    delta_up = torch.full((16, 4), 1.5, dtype=torch.bfloat16)
    target.mlp_hc.input_mix_weight_up = _DummyLoRALinear(orig_mlp_up, delta_up)
    for mod in (target.attn_hc, target.mlp_hc, target.final_hc):
        assert mod._textgr_enabled is False
        assert mod._textgr_nz_down is None and mod._textgr_nz_up is None
    assert mtp.hc._textgr_enabled is True

    # Reloading weights while wrapped must keep TextGR disabled and clear wrapped ND + chain NZ caches.
    prepare_model_textgr_weights(target)
    for mod in (target.attn_hc, target.mlp_hc, target.final_hc):
        assert mod._textgr_enabled is False
        assert mod._textgr_nz_down is None and mod._textgr_nz_up is None
    assert target.mlp_hc._textgr_down is None
    assert target.mlp_hc._textgr_gate is None
    assert target.mlp_hc._textgr_up is None

    # Unwrapped MTP still calls TextGR; wrapped target runs REAL GatedResidual math with LoRA delta.
    mtp.hc.mix(x)
    assert calls == ["textgr"]
    calls.clear()

    _, lora_mixed, lora_inj = target.mlp_hc.mix(x)
    assert calls == []
    assert lora_inj is not None and base_inj is not None
    torch.testing.assert_close(lora_inj, base_inj)
    assert not torch.allclose(lora_mixed, base_mixed), "LoRA delta on input_mix_weight_up must affect mix output"

    # Verify real combine and combine_and_mix flow through GatedResidual with matching injection ABI.
    combined = target.attn_hc.combine(x, lora_mixed, lora_inj)
    expected_combined = _ref_hc_combine(x, lora_mixed, lora_inj, target.attn_hc.hc_count)
    torch.testing.assert_close(combined, expected_combined)

    cam_hidden, cam_block, cam_inj = target.mlp_hc.combine_and_mix(x, lora_mixed, lora_inj)
    expected_hidden, expected_block, expected_inj = target.mlp_hc.mix(expected_combined)
    torch.testing.assert_close(cam_hidden, expected_hidden)
    torch.testing.assert_close(cam_block, expected_block)
    assert cam_inj is not None and expected_inj is not None
    torch.testing.assert_close(cam_inj, expected_inj)
    assert calls == []

    # Unwrapping the last LoRA projection on the SAME chain after a wrapped reload must rebuild
    # both ND (_textgr_down/_textgr_gate/_textgr_up) and NZ (_textgr_nz_down/_textgr_nz_up) pairs
    # across the entire chain and restore real fused / NZ dispatch.
    target.mlp_hc.input_mix_weight_up = orig_mlp_up
    for mod in (target.attn_hc, target.mlp_hc, target.final_hc):
        assert mod._textgr_enabled is True
        assert mod._textgr_down is not None and mod._textgr_up is not None
        assert mod._textgr_nz_down is not None and mod._textgr_nz_up is not None
        torch.testing.assert_close(mod._textgr_nz_up, mod._textgr_up)
    assert target.mlp_hc._textgr_gate is not None

    # Stock TextGR dispatch works immediately after unwrap (scope inactive).
    monkeypatch.setattr(hc_fused_mod, "_hc_decomposed_scope_active", lambda: False)
    target.mlp_hc.mix(x)
    target.attn_hc.mix(x)
    assert calls == ["textgr", "textgr"]
    calls.clear()

    # Decomposed NZ dispatch works immediately after unwrap when graph scope is active.
    monkeypatch.setattr(hc_fused_mod, "_hc_decomposed_scope_active", lambda: True)

    def _spy_decomposed(self: AscendTextGatedResidual, hidden: torch.Tensor, *, use_nz: bool = False, **kwargs):
        assert self._textgr_nz_down is not None and self._textgr_nz_up is not None
        nz_calls.append(("decomposed", use_nz))
        return hidden, hidden[:, :4], None

    monkeypatch.setattr(AscendTextGatedResidual, "mix_textgr_decomposed", _spy_decomposed)
    assert target.mlp_hc._can_mix_textgr_nz(x) is True
    assert target.attn_hc._can_mix_textgr_nz(x) is True
    target.mlp_hc.mix(x)
    target.attn_hc.mix(x)
    assert nz_calls == [("decomposed", True), ("decomposed", True)]
    assert calls == []

    # Wrapping input_mix_weight_down_block_inject also sync-disables an independent chain,
    # and __setattr__ only triggers chain.sync() when local eligibility actually changes.
    other = torch.nn.Module()
    other.first_hc = _make_hc_module(use_combine=True)
    other.second_hc = _make_hc_module(use_combine=False)
    bind_model_textgr_chain(other)
    assert other.first_hc._textgr_enabled is True and other.second_hc._textgr_enabled is True
    chain = other.first_hc._textgr_chain_state
    orig_down = other.first_hc.input_mix_weight_down_block_inject
    orig_up = other.first_hc.input_mix_weight_up
    with patch.object(chain, "sync", wraps=chain.sync) as m_sync:
        # Re-assigning unwrapped projection must not walk the chain.
        other.first_hc.input_mix_weight_up = orig_up
        assert m_sync.call_count == 0
        # First LoRA wrap flips local eligibility True -> False and syncs once.
        other.first_hc.input_mix_weight_down_block_inject = _DummyLoRALinear(
            orig_down,
            torch.zeros((16, 16), dtype=torch.bfloat16),
        )
        assert m_sync.call_count == 1
        assert other.first_hc._textgr_enabled is False
        assert other.second_hc._textgr_enabled is False
        # Wrapping a second projection on the same already-ineligible module skips redundant sync.
        other.first_hc.input_mix_weight_up = _DummyLoRALinear(
            orig_up,
            torch.zeros((16, 4), dtype=torch.bfloat16),
        )
        assert m_sync.call_count == 1
        # Unwrapping both projections flips eligibility False -> True and re-enables the chain.
        other.first_hc.input_mix_weight_down_block_inject = orig_down
        assert m_sync.call_count == 1
        other.first_hc.input_mix_weight_up = orig_up
        assert m_sync.call_count == 2
        assert other.first_hc._textgr_enabled is True
        assert other.second_hc._textgr_enabled is True


def _make_qwen4_model(super_init, *, enable_lora: bool = True) -> AscendQwen4ExpModel:
    config = SimpleNamespace(
        parallel_config=SimpleNamespace(prefill_context_parallel_size=1, use_ubatching=False),
        lora_config=LoRAConfig(max_loras=1, max_lora_rank=8) if enable_lora else None,
    )
    with patch.object(AscendQwen4ExpModel.__bases__[0], "__init__", super_init):
        return AscendQwen4ExpModel(vllm_config=config)  # type: ignore[arg-type]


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
        self.layers = torch.nn.ModuleList()
        self.start_layer = 0
        self.end_layer = 0
        self.use_hc_sequence_parallel = True
        self.hc_a = _make_hc_module(use_combine=True)
        self.hc_b = _make_hc_module(use_combine=False)

    # Non-LoRA model skips TextGR chain / SP hook installation completely (zero overhead).
    no_lora_model = _make_qwen4_model(fake_super_init, enable_lora=False)
    assert no_lora_model.hc_a._textgr_chain_state is not no_lora_model.hc_b._textgr_chain_state

    model = _make_qwen4_model(fake_super_init)
    assert model.hc_a._textgr_chain_state is model.hc_b._textgr_chain_state
    assert model.hc_a._textgr_chain_state.use_hc_sequence_parallel is True
    model.hc_a.input_mix_weight_up = _DummyLoRALinear(
        model.hc_a.input_mix_weight_up,
        torch.zeros((16, 4), dtype=torch.bfloat16),
    )
    assert model.hc_a._textgr_enabled is False
    assert model.hc_b._textgr_enabled is False


def test_dflash2_aux_forward_uses_consistent_hc_fallback_under_lora(monkeypatch: pytest.MonkeyPatch) -> None:
    calls = _install_fake_textgr(monkeypatch)

    class _StubDecoderLayer(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.mlp_hyper_connection = _make_hc_module(use_combine=True)

        def forward(self, *, hidden_states, prev_block_output=None, prev_injection=None, **_kwargs):
            if prev_block_output is not None and prev_injection is not None:
                hidden_states, block_in, inj = self.mlp_hyper_connection.combine_and_mix(
                    hidden_states, prev_block_output, prev_injection
                )
            else:
                hidden_states, block_in, inj = self.mlp_hyper_connection.mix(hidden_states)
            return hidden_states, block_in * 0.5, inj

    layer0 = _StubDecoderLayer()
    layer1 = _StubDecoderLayer()
    final_mixer = _make_hc_module(use_combine=False)

    def fake_super_init(self, *, vllm_config, prefix=""):
        del vllm_config, prefix
        torch.nn.Module.__init__(self)
        self.config = SimpleNamespace(hc_count=2, hidden_size=8)
        self.use_hc_sequence_parallel = False
        self.start_layer = 0
        self.end_layer = 2
        self.layers = torch.nn.ModuleList([layer0, layer1])
        self.hyper_connection_mixer = final_mixer
        self._mtp_hidden_buffer = None
        self.aux_hidden_state_layers = (1,)

    model = _make_qwen4_model(fake_super_init)
    prepare_model_textgr_weights(model)
    assert layer0.mlp_hyper_connection._textgr_enabled is True
    assert final_mixer._textgr_enabled is True

    # Capture unwrapped upstream reference output by temporarily disabling TextGR.
    x = torch.arange(16, dtype=torch.bfloat16).view(2, 8) * 0.1 + 0.5
    fake_pp = SimpleNamespace(is_first_rank=True, is_last_rank=True)

    def _forward():
        with patch("vllm_ascend.models.qwen4_exp.model.get_pp_group", return_value=fake_pp):
            return model.forward(input_ids=None, positions=torch.arange(2), inputs_embeds=x)

    mixers = (layer0.mlp_hyper_connection, layer1.mlp_hyper_connection, final_mixer)
    for m in mixers:
        m._textgr_enabled = False
    base_sample, base_aux = _forward()
    for m in mixers:
        m._textgr_enabled = True

    # Wrapping one HC linear disables TextGR across both decoder layers and final_mixer,
    # and runs the real GatedResidual combine + combine_and_mix path with the LoRA delta.
    layer0.mlp_hyper_connection.input_mix_weight_up = _DummyLoRALinear(
        layer0.mlp_hyper_connection.input_mix_weight_up,
        torch.full((16, 4), 1.5, dtype=torch.bfloat16),
    )
    assert layer1.mlp_hyper_connection._textgr_enabled is False
    assert final_mixer._textgr_enabled is False

    result = _forward()

    assert calls == []
    assert isinstance(result, tuple)
    sample_out, aux_outs = result
    assert len(aux_outs) == 1
    assert not torch.allclose(aux_outs[0], base_aux[0]), "Layer-0 LoRA delta must propagate into DFlash2 aux state"
    assert not torch.allclose(sample_out, base_sample), "Layer-0 LoRA delta must propagate into final sample output"

    # Cross-check exact numerical equivalence against step-by-step reference execution.
    h0 = x.repeat(1, 2)
    h0, b0, i0 = layer0(hidden_states=h0)
    combined0 = _ref_hc_combine(h0, b0, i0, 2)
    expected_aux0 = combined0.view(-1, 2, 8).mean(dim=-2)
    torch.testing.assert_close(aux_outs[0], expected_aux0)
    h1, b1, i1 = layer1(hidden_states=combined0)
    _, expected_sample, _ = final_mixer.combine_and_mix(h1, b1, i1)
    torch.testing.assert_close(sample_out, expected_sample)


@contextmanager
def _hc_tp(world_size: int, rank: int):
    module = "vllm_ascend.models.qwen4_exp.hc_fused"
    with (
        patch(f"{module}.get_tensor_model_parallel_world_size", return_value=world_size),
        patch(f"{module}.get_tensor_model_parallel_rank", return_value=rank),
    ):
        yield


def _sp_shards(x: torch.Tensor, tp_size: int):
    # Nonzero padding makes an accidental LoRA delta from the poisoned tail observable.
    n = x.shape[0]
    chunk = (n + tp_size - 1) // tp_size
    pad_row = x[:1].clone()
    padded = torch.cat([x, pad_row.expand(chunk * tp_size - n, -1)], dim=0)
    return pad_row, tuple(padded[rank * chunk : (rank + 1) * chunk] for rank in range(tp_size))


@pytest.mark.parametrize("is_prefill", [True, False])
@pytest.mark.parametrize("use_single_lora_matmul", [False, True])
def test_hc_sequence_parallel_lora_slices_token_indices_per_tp_rank(
    monkeypatch: pytest.MonkeyPatch,
    is_prefill: bool,
    use_single_lora_matmul: bool,
) -> None:
    """Under use_hc_sequence_parallel=True, rank >= 1 must slice token LoRA metadata at tp_rank * chunk."""
    _install_cpu_hc_ops(monkeypatch)

    # T=5 unaligned tokens across TP=2 -> chunk=3, sp_pad=1 on rank 1.
    # Buffer position 5 is deliberately poisoned with adapter 0 to verify padding
    # rows beyond valid_tokens=5 receive inactive (-1 / mask=0), not stale slot 0.
    tp_size = 2
    valid_tokens = 5
    if use_single_lora_matmul:
        token_lora_indices = torch.tensor([0, -1, 0, -1, 0, 0, 0, 0], dtype=torch.long)
        single_mask = (token_lora_indices == 0).to(torch.bfloat16).unsqueeze(1)
        max_loras = 1
    else:
        token_lora_indices = torch.tensor([0, 0, 1, 1, -1, 0, 0, 0], dtype=torch.long)
        single_mask = None
        max_loras = 2

    base_punica = _make_cpu_punica_wrapper(
        token_lora_indices, valid_tokens=valid_tokens, is_prefill=is_prefill, single_lora_mask=single_mask
    )
    if use_single_lora_matmul:
        # Exercise the single-LoRA matmul path (max_loras=1 with _single_lora_mask).
        base_punica._single_lora_slot = True

    def _build_lora_hc(*, use_hc_sp: bool) -> AscendTextGatedResidual:
        hc = _make_hc_module(use_combine=True, use_vllm_replicated_up=True)
        holder = torch.nn.Module()
        holder.hc = hc
        bind_model_textgr_chain(holder, use_hc_sequence_parallel=use_hc_sp)

        # In single-LoRA matmul mode, use rank=32 > output_slices=(16,) so lora_linear
        # enters _TPShardedPunicaWrapper._lora_linear_matmul & _slice_single_lora_mask
        # even when _single_lora_slot is forced False for TP > 1.
        lora_rank = 32 if use_single_lora_matmul else 8
        lora_cfg = LoRAConfig(max_loras=max_loras, max_lora_rank=lora_rank, lora_dtype=torch.bfloat16)
        # Distinct adapter deltas make a rank-1 offset error visible.
        scales = ((0, 0.2, 0.5),) if use_single_lora_matmul else ((0, 0.5, 2.0), (1, -0.5, 3.0))
        lora_up = _wrap_replicated_lora(hc.input_mix_weight_up, lora_cfg, scales)
        # Mirror LoRAModelManager: replace_submodule (setattr) followed by set_mapping.
        hc.input_mix_weight_up = lora_up
        lora_up.set_mapping(base_punica)
        return hc

    x_full = torch.linspace(0.2, 1.8, valid_tokens * 16, dtype=torch.bfloat16).view(valid_tokens, 16)
    pad_row, shards = _sp_shards(x_full, tp_size)

    # Ground truth: TP=1 (unsharded) execution over all T=5 tokens.
    with _hc_tp(1, 0):
        hc_ref = _build_lora_hc(use_hc_sp=False)
        _, ref_block_input, ref_inj = hc_ref.mix(x_full)

    # Sharded HC SP execution across tp_rank=0 and tp_rank=1.
    hc_sp = _build_lora_hc(use_hc_sp=True)
    sharded_pw = hc_sp.input_mix_weight_up.punica_wrapper
    assert isinstance(sharded_pw, _TPShardedPunicaWrapper)
    # Reloading weights via prepare_model_textgr_weights on an outer wrapper must preserve HC SP binding.
    outer = torch.nn.Module()
    outer.hc = hc_sp
    prepare_model_textgr_weights(outer)
    assert hc_sp._textgr_chain_state.use_hc_sequence_parallel is True

    rank_outputs: list[torch.Tensor] = []
    rank_injs: list[torch.Tensor] = []
    with (
        patch.object(sharded_pw, "_lora_linear_matmul", wraps=sharded_pw._lora_linear_matmul) as m_matmul,
        patch.object(sharded_pw, "_lora_linear_kernel", wraps=sharded_pw._lora_linear_kernel) as m_kernel,
        patch.object(sharded_pw, "_slice_single_lora_mask", wraps=sharded_pw._slice_single_lora_mask) as m_slice_mask,
    ):
        for rank, x_shard in enumerate(shards):
            with _hc_tp(tp_size, rank):
                _, shard_out, shard_inj = hc_sp.mix(x_shard)
            assert shard_inj is not None
            rank_outputs.append(shard_out)
            rank_injs.append(shard_inj)

    if use_single_lora_matmul:
        assert m_matmul.call_count == tp_size
        assert m_slice_mask.call_count == tp_size
        assert m_kernel.call_count == 0
    else:
        assert m_kernel.call_count == tp_size
        assert m_matmul.call_count == 0
        assert m_slice_mask.call_count == 0

    gathered_out = torch.cat(rank_outputs, dim=0)[:valid_tokens]
    gathered_inj = torch.cat(rank_injs, dim=0)[:valid_tokens]
    assert ref_inj is not None
    torch.testing.assert_close(gathered_out, ref_block_input, atol=1e-2, rtol=1e-2)
    torch.testing.assert_close(gathered_inj, ref_inj, atol=1e-2, rtol=1e-2)

    # Verify the sp_shard padding row (rank 1, local row 2) received zero LoRA delta despite
    # poisoned buffer slot 5, matching a base-only (no-LoRA) evaluation of pad_row.
    base_punica.no_lora = True
    with _hc_tp(1, 0):
        _, expected_pad_out, _ = hc_ref.mix(pad_row)
    torch.testing.assert_close(rank_outputs[1][2:3], expected_pad_out, atol=1e-2, rtol=1e-2)
    assert not torch.allclose(rank_outputs[1][2:3], ref_block_input[0:1]), (
        "Padding row must not inherit poisoned slot-0 LoRA delta"
    )


def test_tp_sharded_punica_clears_padding_tail_across_captured_8_5_8_replay() -> None:
    """Captured static torch.narrow views stay graph-safe across 8 -> 5 -> 8 replays."""
    base_indices = torch.tensor([0, 1, 0, 1, 0, 1, 0, 1], dtype=torch.long)
    base_mask = (base_indices == 0).to(torch.bfloat16).unsqueeze(1)
    base_punica = _make_cpu_punica_wrapper(base_indices, valid_tokens=8, is_prefill=False, single_lora_mask=base_mask)
    sharded = _TPShardedPunicaWrapper(base_punica)

    # Simulate FULL ACLGraph capture at T=8 (TP=2, rank 1 -> chunk=4, global rows 4..7).
    x_chunk = torch.zeros((4, 8), dtype=torch.bfloat16)
    with _hc_tp(2, 1):
        captured_idx_view = sharded._get_token_lora_indices(x_chunk)
        captured_mask_view = sharded._slice_single_lora_mask(4)

    assert captured_idx_view.data_ptr() == base_punica._token_lora_indices[4:].data_ptr()
    assert captured_idx_view.tolist() == [0, 1, 0, 1]
    assert captured_mask_view.squeeze(1).tolist() == [1.0, 0.0, 1.0, 0.0]

    # Replay 1 (T=5 padded to 8): update_metadata runs outside the graph and only writes [:5];
    # the tail-clear hook must zero/invalidate [5:8] so captured views see no stale adapter.
    base_punica.update_metadata(torch.tensor([1, 0, -1, 1, 0], dtype=torch.long))
    assert captured_idx_view.tolist() == [0, -1, -1, -1]
    assert captured_mask_view.squeeze(1).tolist() == [1.0, 0.0, 0.0, 0.0]

    # Replay 2 (back to T=8): all 4 rank-1 slots reflect the fresh batch without re-capturing.
    base_punica.update_metadata(torch.tensor([-1, -1, -1, -1, 1, 0, 1, 0], dtype=torch.long))
    assert captured_idx_view.tolist() == [1, 0, 1, 0]
    assert captured_mask_view.squeeze(1).tolist() == [0.0, 1.0, 0.0, 1.0]


def _wrap_replicated_lora(
    layer: torch.nn.Module,
    lora_cfg: LoRAConfig,
    scales: tuple[tuple[int, float, float], ...] = (),
) -> ReplicatedLinearWithLoRA:
    wrapped = ReplicatedLinearWithLoRA(layer)  # type: ignore[arg-type]
    wrapped.create_lora_weights(lora_cfg.max_loras, lora_cfg)
    for idx, val_a, val_b in scales:
        wrapped.lora_a_stacked[0][idx, 0].fill_(val_a)
        wrapped.lora_b_stacked[0][idx, 0].fill_(val_b)
    return wrapped


def _make_sp_ple_moe_case(
    base_punica: PunicaWrapperNPU,
    *,
    use_sp: bool = True,
    has_shared_expert: bool = True,
    replicate_shared_expert: bool = True,
    shared_tp_size: int = 1,
    ascend_weights_replicated: bool | None = None,
) -> tuple[torch.nn.Module, torch.nn.Module]:
    with patch("vllm.distributed.parallel_state._TP", SimpleNamespace(rank_in_group=0, world_size=1)):
        kv_base = MergedColumnParallelLinear(
            8, [8, 8], bias=False, params_dtype=torch.bfloat16, disable_tp=True, return_bias=False
        )
        gate_base = ReplicatedLinear(8, 8, bias=False, params_dtype=torch.bfloat16, return_bias=False)
        shared_gate_base = ReplicatedLinear(8, 1, bias=False, params_dtype=torch.bfloat16, return_bias=False)
        shared_gu = MergedColumnParallelLinear(
            8, [8, 8], bias=False, params_dtype=torch.bfloat16, disable_tp=True, return_bias=False
        )
        shared_gu.tp_size = shared_tp_size  # type: ignore[attr-defined]
        shared_down = ReplicatedLinear(8, 8, bias=False, params_dtype=torch.bfloat16, return_bias=False)
        shared_down.tp_size = shared_tp_size  # type: ignore[attr-defined]
    for mod in (kv_base, gate_base, shared_gate_base, shared_gu):
        torch.nn.init.constant_(mod.weight, 0.1)

    ple, mlp = torch.nn.Module(), torch.nn.Module()
    ple.use_sequence_parallel = use_sp  # type: ignore[assignment]
    ple.kv_proj = kv_base
    mlp.is_sequence_parallel = use_sp  # type: ignore[assignment]
    mlp.replicate_shared_expert = replicate_shared_expert  # type: ignore[assignment]
    mlp.gate = gate_base
    mlp.shared_expert_gate = shared_gate_base
    mlp.experts = torch.nn.Module()
    mlp.experts.gate = gate_base
    if ascend_weights_replicated is not None:
        mlp.experts.ascend_shared_experts = SimpleNamespace(weights_replicated=ascend_weights_replicated)
    if has_shared_expert:
        mlp.shared_expert = torch.nn.Module()
        mlp.shared_expert.gate_up_proj = shared_gu
        mlp.shared_expert.down_proj = shared_down
        mlp.shared_expert.expert_gate = shared_gate_base
    else:
        mlp.shared_expert = None  # type: ignore[assignment]

    holder = torch.nn.Module()
    holder.ple, holder.mlp = ple, mlp
    bind_model_textgr_chain(holder, use_hc_sequence_parallel=use_sp)

    lora_cfg = LoRAConfig(max_loras=2, max_lora_rank=8, lora_dtype=torch.bfloat16)
    lora_kv = MergedColumnParallelLinearWithLoRA(kv_base)
    lora_kv.create_lora_weights(2, lora_cfg)
    for idx, scale in ((0, 1.0), (1, -1.5)):
        for shard_a, shard_b in zip(lora_kv.lora_a_stacked, lora_kv.lora_b_stacked):
            shard_a[idx, 0].fill_(0.5)
            shard_b[idx, 0].fill_(scale)
    gate_scales = ((0, 0.5, 1.5), (1, -0.5, 2.5))
    lora_gate = _wrap_replicated_lora(gate_base, lora_cfg, gate_scales)
    lora_shared_gate = _wrap_replicated_lora(shared_gate_base, lora_cfg, gate_scales)

    ple.kv_proj = lora_kv
    lora_kv.set_mapping(base_punica)
    mlp.gate = lora_gate
    lora_gate.set_mapping(base_punica)
    mlp.shared_expert_gate = lora_shared_gate
    lora_shared_gate.set_mapping(base_punica)
    if has_shared_expert:
        lora_gu = MergedColumnParallelLinearWithLoRA(shared_gu)
        lora_gu.create_lora_weights(2, lora_cfg)
        lora_down = _wrap_replicated_lora(shared_down, lora_cfg)
        mlp.shared_expert.gate_up_proj = lora_gu
        lora_gu.set_mapping(base_punica)
        mlp.shared_expert.down_proj = lora_down
        lora_down.set_mapping(base_punica)
        mlp.shared_expert.expert_gate = lora_shared_gate
    return ple, mlp


def test_sp_ple_moe_and_shared_expert_layout_hooks(monkeypatch: pytest.MonkeyPatch) -> None:
    """SP-sharded PLE kv_proj, MoE gate, and shared_expert_gate follow SP shard layout."""
    _install_cpu_hc_ops(monkeypatch)
    tp_size, valid_tokens = 2, 5
    token_lora_indices = torch.tensor([0, 0, 1, 1, -1, 0, 0, 0], dtype=torch.long)
    base_punica = _make_cpu_punica_wrapper(token_lora_indices, valid_tokens=valid_tokens, is_prefill=True)
    base_punica._uses_ascend_lora_ops = True  # type: ignore[attr-defined]

    x_full = torch.linspace(0.2, 1.6, valid_tokens * 8, dtype=torch.bfloat16).view(valid_tokens, 8)
    pad_row, shards = _sp_shards(x_full, tp_size)

    # Non-SP baseline keeps base_punica and defines TP=1 ground truth.
    ref_ple, ref_mlp = _make_sp_ple_moe_case(base_punica, use_sp=False)
    assert ref_ple.kv_proj.punica_wrapper is base_punica
    assert ref_mlp.gate.punica_wrapper is base_punica
    with _hc_tp(1, 0):
        ref_kv = ref_ple.kv_proj(x_full)
        ref_gate = ref_mlp.gate(x_full)
        ref_shared_gate = ref_mlp.shared_expert_gate(x_full)

    # TP-sharded / non-replicated shared expert gathers full T tokens -> keeps base_punica.
    for tp_dim, weights_rep in ((2, None), (1, False)):
        _, mlp_g = _make_sp_ple_moe_case(
            base_punica, replicate_shared_expert=False, shared_tp_size=tp_dim, ascend_weights_replicated=weights_rep
        )
        assert isinstance(mlp_g.gate.punica_wrapper, _TPShardedPunicaWrapper)
        assert mlp_g.shared_expert_gate.punica_wrapper is base_punica
        assert mlp_g.shared_expert.gate_up_proj.punica_wrapper is base_punica
        assert mlp_g.shared_expert.down_proj.punica_wrapper is base_punica

    # Replicated / fused shared expert + PLE kv_proj run on SP shards -> bind _TPShardedPunicaWrapper.
    for has_se, rep_se in ((True, True), (False, False)):
        sp_ple, sp_mlp = _make_sp_ple_moe_case(base_punica, has_shared_expert=has_se, replicate_shared_expert=rep_se)
        sharded_pw = sp_ple.kv_proj.punica_wrapper
        assert isinstance(sharded_pw, _TPShardedPunicaWrapper)
        assert sp_mlp.gate.punica_wrapper is sharded_pw
        assert sp_mlp.shared_expert_gate.punica_wrapper is sharded_pw
        assert getattr(sharded_pw, "_uses_ascend_lora_ops", False) is True
        if has_se:
            assert sp_mlp.shared_expert.gate_up_proj.punica_wrapper is sharded_pw
            assert sp_mlp.shared_expert.down_proj.punica_wrapper is sharded_pw

        kv_s, gate_s, sg_s = [], [], []
        for rank, x_shard in enumerate(shards):
            with _hc_tp(tp_size, rank):
                kv_s.append(sp_ple.kv_proj(x_shard))
                gate_s.append(sp_mlp.gate(x_shard))
                sg_s.append(sp_mlp.shared_expert_gate(x_shard))

        torch.testing.assert_close(torch.cat(kv_s, dim=0)[:valid_tokens], ref_kv, atol=1e-2, rtol=1e-2)
        torch.testing.assert_close(torch.cat(gate_s, dim=0)[:valid_tokens], ref_gate, atol=1e-2, rtol=1e-2)
        torch.testing.assert_close(torch.cat(sg_s, dim=0)[:valid_tokens], ref_shared_gate, atol=1e-2, rtol=1e-2)

        # Rank-1 padding row receives zero LoRA delta despite poisoned slot 5.
        base_punica.no_lora = True
        torch.testing.assert_close(kv_s[1][2:3], ref_ple.kv_proj(pad_row), atol=1e-2, rtol=1e-2)
        torch.testing.assert_close(gate_s[1][2:3], ref_mlp.gate(pad_row), atol=1e-2, rtol=1e-2)
        torch.testing.assert_close(sg_s[1][2:3], ref_mlp.shared_expert_gate(pad_row), atol=1e-2, rtol=1e-2)
        base_punica.no_lora = False
        assert not torch.allclose(gate_s[1][2:3], ref_gate[0:1])
