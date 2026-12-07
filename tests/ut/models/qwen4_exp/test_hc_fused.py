# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
"""Unit tests for AscendTextGatedResidual legacy padding compatibility."""

import sys
from types import ModuleType, SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from vllm_ascend.models.qwen4_exp.hc_fused import AscendTextGatedResidual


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
    if hc_per_branch_norm:
        assert isinstance(module._textgr_down, torch.Tensor) and module._textgr_down.shape == (4, 16)
        assert isinstance(module._textgr_gate, torch.Tensor) and module._textgr_gate.shape == (2, 16)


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
