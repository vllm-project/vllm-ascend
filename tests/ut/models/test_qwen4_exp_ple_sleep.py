# SPDX-License-Identifier: Apache-2.0
"""Regressions for PLE constants and TextGatedResidual reload state."""

import sys
from types import ModuleType, SimpleNamespace
from typing import Any
from unittest.mock import patch

import pytest
import torch
from vllm.model_executor.layers.linear import MergedColumnParallelLinear
from vllm.models.qwen4_exp.amd.model_state import Qwen4ExpModelState

from vllm_ascend.models.qwen4_exp.hc_fused import AscendTextGatedResidual
from vllm_ascend.models.qwen4_exp.model_state import AscendQwen4ExpModelState


def test_ple_offsets_buffer_registration():
    cfg = SimpleNamespace(
        parallel_config=SimpleNamespace(prefill_context_parallel_size=1, tensor_parallel_size=1),
        compilation_config=SimpleNamespace(static_forward_context={}, max_cudagraph_capture_size=None),
    )

    def fake_init(enabled):
        def _init(state, *_args):
            state.max_num_tokens = 8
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


def _make_textgr_down_projection(use_combine):
    if not use_combine:
        return torch.nn.Linear(16, 4, bias=False, dtype=torch.bfloat16)
    with patch("vllm.distributed.parallel_state._TP", SimpleNamespace(rank_in_group=0, world_size=1)):
        return MergedColumnParallelLinear(
            16, [4, 2], bias=False, params_dtype=torch.bfloat16, disable_tp=True, padding_size=10
        )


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

    down = _make_textgr_down_projection(use_combine)
    up = torch.nn.Linear(4, 16, bias=False, dtype=torch.bfloat16)

    def fake_init(self, *_args, **_kwargs):
        torch.nn.Module.__init__(self)
        self.config = SimpleNamespace(hc_per_branch_norm=True, hc_lowrank=4, rms_norm_eps=1e-6)
        self.hc_count, self.hc_lowrank, self.hidden_size, self.use_combine = 2, 4, 8, use_combine
        self.pad_size = 10 if use_combine else 0
        self.hc_norm = torch.nn.RMSNorm(16, dtype=torch.bfloat16)
        setattr(self, "input_mix_weight_down_block_inject" if use_combine else "input_mix_weight_down", down)
        self.input_mix_weight_up = up

    with patch.object(AscendTextGatedResidual.__bases__[0], "__init__", fake_init):
        module = AscendTextGatedResidual()

    assert down.skip_weight_nz_conversion and up.skip_weight_nz_conversion
    if use_combine:
        checkpoint = torch.ones_like(down.weight[:6])
        assert down.weight.weight_loader_numel == checkpoint.numel()
        torch.testing.assert_close(down.weight[6:], torch.zeros_like(down.weight[6:]))
        with torch.no_grad():
            down.weight[6:].fill_(1)
            down.weight.weight_loader(down.weight, checkpoint, (0, 1))
        torch.testing.assert_close(down.weight[:6], checkpoint)
        torch.testing.assert_close(down.weight[6:], torch.zeros_like(down.weight[6:]))
        assert down.pop_missing_shards() == []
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
    down = _make_textgr_down_projection(use_combine=True)
    up = torch.nn.Linear(4, 16, bias=False, dtype=torch.bfloat16)

    def fake_init(self, *_args, **_kwargs):
        torch.nn.Module.__init__(self)
        self.config = SimpleNamespace(hc_per_branch_norm=False, hc_lowrank=4, rms_norm_eps=1e-6)
        self.use_combine = True
        self.pad_size = 10
        self.input_mix_weight_down_block_inject = down
        self.input_mix_weight_up = up

    with patch.object(AscendTextGatedResidual.__bases__[0], "__init__", fake_init):
        module = AscendTextGatedResidual()

    assert module._textgr_enabled is False
    assert not hasattr(down, "skip_weight_nz_conversion")
    assert not hasattr(up, "skip_weight_nz_conversion")


def test_textgr_nz_reload_preserves_addresses_without_buffer_backups(monkeypatch):
    import vllm_ascend.models.qwen4_exp.hc_fused as hc_mod

    # Only the format-cast/device boundary is mocked. Exercise the production
    # prepare method and upstream refill_derived with real owned CPU storage.
    class DeviceWeight:
        dtype = torch.bfloat16
        device = SimpleNamespace(type="npu")
        ndim = 2
        shape = (16, 16)

        def __init__(self):
            self.tensor = torch.ones(self.shape, dtype=self.dtype)

        def contiguous(self):
            return self

    down, up = DeviceWeight(), DeviceWeight()
    vendor = ModuleType("torch_npu")
    monkeypatch.setattr(vendor, "npu_format_cast", lambda weight, fmt: weight.tensor.clone(), raising=False)
    monkeypatch.setattr(vendor, "get_npu_format", lambda weight: hc_mod.ACL_FORMAT_FRACTAL_NZ, raising=False)
    monkeypatch.setitem(sys.modules, "torch_npu", vendor)
    monkeypatch.setattr(hc_mod, "_textgr_decomposed_nz_supported", lambda: True)
    module = AscendTextGatedResidual.__new__(AscendTextGatedResidual)
    torch.nn.Module.__init__(module)
    module._textgr_enabled = True
    monkeypatch.setattr(module, "_textgr_up", up, raising=False)
    module._textgr_nz_down = module._textgr_nz_up = None
    monkeypatch.setattr(module, "_merged_textgr_down", lambda: down)

    assert module.prepare_textgr_nz_weights()
    nz_down, nz_up = module._textgr_nz_down, module._textgr_nz_up
    assert nz_down is not None and nz_up is not None
    pointers = nz_down.data_ptr(), nz_up.data_ptr()
    down.tensor.fill_(2)
    up.tensor.fill_(3)
    assert module.prepare_textgr_nz_weights()
    assert module._textgr_nz_down is nz_down and module._textgr_nz_up is nz_up
    assert (nz_down.data_ptr(), nz_up.data_ptr()) == pointers
    assert torch.equal(nz_down, down.tensor) and torch.equal(nz_up, up.tensor)
    assert not list(module.buffers()) and not module.state_dict()

    with patch.object(
        vendor, "npu_format_cast", side_effect=[down.tensor.clone(), RuntimeError("up cast failed")]
    ) as cast:
        assert not module.prepare_textgr_nz_weights()
        assert cast.call_count == 2
        assert module._textgr_nz_down is None and module._textgr_nz_up is None

    assert module.prepare_textgr_nz_weights()
    monkeypatch.setattr(hc_mod, "_textgr_decomposed_nz_supported", lambda: False)
    assert not module.prepare_textgr_nz_weights()
    assert module._textgr_nz_down is None and module._textgr_nz_up is None


def test_310p_hc_applies_sigmoid_only_to_fallback_logits(monkeypatch):
    from vllm.models.qwen4_exp.amd import hyperconnection

    from vllm_ascend.models.qwen4_exp import hc_fused, ops

    monkeypatch.setattr(hc_fused, "use_qwen4_compatibility_backend", lambda: True)
    monkeypatch.setattr(hc_fused, "combine_final", ops.combine_final)
    monkeypatch.setattr(hyperconnection, "hc_combine", ops.hc_combine)
    module = AscendTextGatedResidual.__new__(AscendTextGatedResidual)
    torch.nn.Module.__init__(module)
    module.hc_count = 2
    state = torch.zeros(1, 4)
    block = torch.ones(1, 2)
    logits = torch.tensor([[0.0, 2.0]])
    weights = 2 * torch.sigmoid(logits / 2)
    expected = weights.repeat_interleave(2, dim=1)

    module._textgr_enabled = True
    torch.testing.assert_close(module.combine(state, block, weights), expected)

    monkeypatch.setitem(sys.modules, "cann_ops_transformer", None)
    module.prepare_textgr_weights()
    assert not module._textgr_enabled
    torch.testing.assert_close(module.combine(state, block, logits), expected)


def test_hc_preserves_inactive_rows():
    from vllm_ascend.models.qwen4_exp.ops import combine_final

    x = torch.arange(12, dtype=torch.float16).view(3, 4)
    block = torch.ones(1, 2)
    for gate in (None, torch.ones(1, 2), torch.ones(3, 2)):
        out = combine_final(x, block, gate, 2)
        torch.testing.assert_close(out[0], x[0] + 1)
        torch.testing.assert_close(out[1:], x[1:])
    with pytest.raises(ValueError, match="active residual"):
        combine_final(x, block, torch.ones(2, 2), 2)
