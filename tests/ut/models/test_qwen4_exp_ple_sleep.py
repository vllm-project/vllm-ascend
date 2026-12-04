# SPDX-License-Identifier: Apache-2.0
"""Regressions for PLE constants and TextGatedResidual reload state."""

import sys
from types import ModuleType, SimpleNamespace
from typing import Any
from unittest.mock import patch

import pytest
import torch
from vllm.models.qwen4_exp.amd.model_state import Qwen4ExpModelState

from vllm_ascend.models.qwen4_exp.hc_fused import AscendTextGatedResidual
from vllm_ascend.models.qwen4_exp.model_state import AscendQwen4ExpModelState


def test_ple_offsets_buffer_registration():
    cfg = SimpleNamespace(
        parallel_config=SimpleNamespace(prefill_context_parallel_size=1),
        compilation_config=SimpleNamespace(static_forward_context={}),
    )

    def fake_init(enabled):
        def _init(state, *_args):
            state.uses_ngram_embedding = enabled
            if enabled:
                state.ngram_context_offsets = torch.arange(-2, 0)

        return _init

    model = torch.nn.Module()
    with patch.object(Qwen4ExpModelState, "__init__", fake_init(True)):
        state = AscendQwen4ExpModelState(cfg, model, None, torch.device("cpu"))
    buffers = list(model.buffers())
    assert len(buffers) == 1 and buffers[0] is state.ngram_context_offsets
    assert not model.state_dict()

    disabled_model = torch.nn.Module()
    with patch.object(Qwen4ExpModelState, "__init__", fake_init(False)):
        AscendQwen4ExpModelState(cfg, disabled_model, None, torch.device("cpu"))
    assert not list(disabled_model.buffers())


@pytest.mark.parametrize("use_combine", [True, False])
def test_textgr_refills_derived_gamma_in_place_and_reads_live_params(monkeypatch, use_combine):
    seen: dict[str, Any] = {}

    def fake_op(hidden, w_down, w_up, *, w_gate, gamma, **_kwargs):
        seen.update(w_down=w_down, w_up=w_up, w_gate=w_gate, gamma=gamma)
        return (torch.zeros((1, hidden.shape[1], 8)), torch.zeros((1, hidden.shape[1], 2)))

    parts = ("cann_ops_transformer", "ops", "mhc", "text_gated_residual", "text_gated_residual")
    for idx in range(1, len(parts) + 1):
        mod = ModuleType(".".join(parts[:idx]))
        if idx == len(parts):
            mod.text_gated_residual_op_builder = object()  # type: ignore[attr-defined]
        monkeypatch.setitem(sys.modules, mod.__name__, mod)
    monkeypatch.setattr(torch.ops, "cann_ops_transformer", SimpleNamespace(text_gated_residual=fake_op), raising=False)

    down = torch.nn.Linear(16, 16 if use_combine else 4, bias=False, dtype=torch.bfloat16)
    up = torch.nn.Linear(4, 16, bias=False, dtype=torch.bfloat16)

    def fake_init(self, *_args, **_kwargs):
        torch.nn.Module.__init__(self)
        self.config = SimpleNamespace(hc_per_branch_norm=True, hc_lowrank=4, rms_norm_eps=1e-6)
        self.hc_count, self.hc_lowrank, self.hidden_size, self.use_combine = 2, 4, 8, use_combine
        self.hc_norm = torch.nn.RMSNorm(16, dtype=torch.bfloat16)
        setattr(self, "input_mix_weight_down_block_inject" if use_combine else "input_mix_weight_down", down)
        self.input_mix_weight_up = up

    with patch.object(AscendTextGatedResidual.__bases__[0], "__init__", fake_init):
        module = AscendTextGatedResidual()

    assert down.skip_weight_nz_conversion and up.skip_weight_nz_conversion
    module.prepare_textgr_weights()
    gamma = module._textgr_gamma
    assert gamma is not None and gamma.dtype == torch.float32
    assert not list(module.buffers()) and "_textgr_gamma" not in module.state_dict()
    gamma_ptr = gamma.data_ptr()

    with torch.no_grad():
        module.hc_norm.weight.fill_(3.5)
    module.prepare_textgr_weights()
    assert module._textgr_gamma is gamma and gamma.data_ptr() == gamma_ptr
    assert torch.equal(gamma, torch.full((16,), 3.5))

    _, _, injection = module.mix(torch.zeros((3, 16), dtype=torch.bfloat16))
    assert seen["gamma"] is gamma
    assert seen["w_down"].is_contiguous() and seen["w_down"].data_ptr() == down.weight[:4].data_ptr()
    assert seen["w_up"].is_contiguous() and seen["w_up"].data_ptr() == up.weight.data_ptr()
    if use_combine:
        assert seen["w_gate"].is_contiguous() and seen["w_gate"].data_ptr() == down.weight[4:6].data_ptr()
        assert injection is not None
    else:
        assert seen["w_gate"] is None and injection is None


def test_textgr_disabled_preserves_nz_conversion():
    down = torch.nn.Linear(16, 16, bias=False, dtype=torch.bfloat16)
    up = torch.nn.Linear(4, 16, bias=False, dtype=torch.bfloat16)

    def fake_init(self, *_args, **_kwargs):
        torch.nn.Module.__init__(self)
        self.config = SimpleNamespace(hc_per_branch_norm=False, hc_lowrank=4, rms_norm_eps=1e-6)
        self.use_combine = True
        self.input_mix_weight_down_block_inject = down
        self.input_mix_weight_up = up

    with patch.object(AscendTextGatedResidual.__bases__[0], "__init__", fake_init):
        module = AscendTextGatedResidual()

    assert module._textgr_enabled is False
    assert not hasattr(down, "skip_weight_nz_conversion")
    assert not hasattr(up, "skip_weight_nz_conversion")


@pytest.mark.parametrize("hc_per_branch_norm", [True, False])
def test_textgr_legacy_padding_excludes_pad_shard_and_zeros_tail(monkeypatch, hc_per_branch_norm):
    down = torch.nn.Linear(16, 16, bias=False, dtype=torch.bfloat16)
    with torch.no_grad():
        down.weight.fill_(1.0)
    down.shard_ids = (0, 1, 2)  # type: ignore[attr-defined]
    up = torch.nn.Linear(4, 16, bias=False, dtype=torch.bfloat16)

    def fake_init(self, *_args, **_kwargs):
        torch.nn.Module.__init__(self)
        self.config = SimpleNamespace(hc_per_branch_norm=hc_per_branch_norm, hc_lowrank=4, rms_norm_eps=1e-6)
        self.hc_count, self.hc_lowrank, self.hidden_size, self.use_combine = 2, 4, 8, True
        self.pad_size = 10
        self.hc_norm = torch.nn.RMSNorm(16, dtype=torch.bfloat16)
        self.input_mix_weight_down_block_inject = down
        self.input_mix_weight_up = up

    with patch.object(AscendTextGatedResidual.__bases__[0], "__init__", fake_init):
        module = AscendTextGatedResidual()

    assert getattr(down, "shard_ids", None) == (0, 1)
    assert getattr(down.weight, "weight_loader_numel", None) == 6 * 16
    assert (down.weight[:6] == 1.0).all()
    assert not down.weight[6:].any()

    # Simulate reload leaving non-zero data in the tail padding rows.
    with torch.no_grad():
        down.weight[6:].fill_(2.0)
    parts = ("cann_ops_transformer", "ops", "mhc", "text_gated_residual", "text_gated_residual")
    for idx in range(1, len(parts) + 1):
        mod = ModuleType(".".join(parts[:idx]))
        if idx == len(parts):
            mod.text_gated_residual_op_builder = object()  # type: ignore[attr-defined]
        monkeypatch.setitem(sys.modules, mod.__name__, mod)
    monkeypatch.setattr(torch.ops, "cann_ops_transformer", SimpleNamespace(text_gated_residual=object()), raising=False)

    module.prepare_textgr_weights()
    assert not down.weight[6:].any()


def test_textgr_native_padding_leaves_upstream_linear_untouched():
    down = torch.nn.Linear(16, 16, bias=False, dtype=torch.bfloat16)
    with torch.no_grad():
        down.weight.fill_(1.0)
    down.padding_size = 10  # type: ignore[attr-defined]
    down.shard_ids = (0, 1)  # type: ignore[attr-defined]
    up = torch.nn.Linear(4, 16, bias=False, dtype=torch.bfloat16)

    def fake_init(self, *_args, **_kwargs):
        torch.nn.Module.__init__(self)
        self.config = SimpleNamespace(hc_per_branch_norm=True, hc_lowrank=4, rms_norm_eps=1e-6)
        self.hc_count, self.hc_lowrank, self.hidden_size, self.use_combine = 2, 4, 8, True
        self.pad_size = 10
        self.hc_norm = torch.nn.RMSNorm(16, dtype=torch.bfloat16)
        self.input_mix_weight_down_block_inject = down
        self.input_mix_weight_up = up

    with patch.object(AscendTextGatedResidual.__bases__[0], "__init__", fake_init):
        module = AscendTextGatedResidual()

    assert module._legacy_pad_size == 0
    assert getattr(down, "shard_ids", None) == (0, 1)
    assert not hasattr(down.weight, "weight_loader_numel")
    assert (down.weight == 1.0).all()
