# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
"""Regression tests for AscendTextGatedResidual buffer preservation on reload."""

from __future__ import annotations

import sys
from types import ModuleType, SimpleNamespace

import pytest
import torch

from vllm_ascend.models.qwen4_exp.hc_fused import AscendTextGatedResidual, prepare_model_textgr_weights


def _install_fake_textgr_op(monkeypatch: pytest.MonkeyPatch) -> None:
    package_names = (
        "cann_ops_transformer",
        "cann_ops_transformer.ops",
        "cann_ops_transformer.ops.mhc",
        "cann_ops_transformer.ops.mhc.text_gated_residual",
        "cann_ops_transformer.ops.mhc.text_gated_residual.text_gated_residual",
    )
    parent: ModuleType | None = None
    for full_name in package_names:
        mod = ModuleType(full_name)
        if full_name == package_names[-1]:
            mod.text_gated_residual_op_builder = object()  # type: ignore[attr-defined]
        else:
            mod.__path__ = []  # type: ignore[attr-defined]
        monkeypatch.setitem(sys.modules, full_name, mod)
        if parent is not None:
            setattr(parent, full_name.rsplit(".", 1)[-1], mod)
        parent = mod
    monkeypatch.setattr(torch.ops.cann_ops_transformer, "text_gated_residual", object(), raising=False)


def _build_layer(*, use_combine: bool, lowrank: int = 4, hc_count: int = 2, hidden: int = 8) -> AscendTextGatedResidual:
    layer = AscendTextGatedResidual.__new__(AscendTextGatedResidual)
    torch.nn.Module.__init__(layer)
    layer._textgr_enabled = True
    layer.use_combine = use_combine
    layer.hc_count = hc_count
    layer.config = SimpleNamespace(hc_lowrank=lowrank)
    layer.register_buffer("_textgr_gamma", None, persistent=False)
    layer.register_buffer("_textgr_down", None, persistent=False)
    layer.register_buffer("_textgr_up", None, persistent=False)
    layer.register_buffer("_textgr_gate", None, persistent=False)
    layer.hc_norm = SimpleNamespace(weight=torch.nn.Parameter(torch.full((hidden,), 1.0, dtype=torch.bfloat16)))
    if use_combine:
        # Include extra trailing padding rows matching Qwen4Exp combined projection layout.
        down_weight = torch.arange((lowrank + hc_count + 2) * hidden, dtype=torch.bfloat16).reshape(
            lowrank + hc_count + 2, hidden
        )
        layer.input_mix_weight_down_block_inject = SimpleNamespace(weight=torch.nn.Parameter(down_weight))
    else:
        down_weight = torch.arange(lowrank * hidden, dtype=torch.bfloat16).reshape(lowrank, hidden)
        layer.input_mix_weight_down = SimpleNamespace(weight=torch.nn.Parameter(down_weight))
    up_weight = torch.arange(hidden * lowrank, dtype=torch.bfloat16).reshape(hidden, lowrank)
    layer.input_mix_weight_up = SimpleNamespace(weight=torch.nn.Parameter(up_weight))
    return layer


@pytest.mark.parametrize("use_combine", [True, False])
def test_prepare_textgr_weights_preserves_buffer_addresses_on_reload(
    monkeypatch: pytest.MonkeyPatch, use_combine: bool
) -> None:
    _install_fake_textgr_op(monkeypatch)
    layer = _build_layer(use_combine=use_combine)
    model = torch.nn.Module()
    model.add_module("hc", layer)

    prepare_model_textgr_weights(model)

    down_mod = layer.input_mix_weight_down_block_inject if use_combine else layer.input_mix_weight_down
    assert down_mod.skip_weight_nz_conversion is True
    assert layer.input_mix_weight_up.skip_weight_nz_conversion is True

    expected_names = ["_textgr_gamma", "_textgr_down", "_textgr_up"]
    if use_combine:
        expected_names.append("_textgr_gate")
    else:
        assert layer._textgr_gate is None

    initial_buffers = {name: getattr(layer, name) for name in expected_names}
    initial_ptrs = {name: buf.data_ptr() for name, buf in initial_buffers.items()}
    assert initial_buffers["_textgr_gamma"].dtype == torch.float32

    # Case 1: in-place direct reload mutating existing parameter storage.
    with torch.no_grad():
        layer.hc_norm.weight.fill_(2.5)
        down_mod.weight.fill_(3.0)
        layer.input_mix_weight_up.weight.fill_(4.0)
    prepare_model_textgr_weights(model)

    for name in expected_names:
        buf = getattr(layer, name)
        assert buf is initial_buffers[name]
        assert buf.data_ptr() == initial_ptrs[name]
    torch.testing.assert_close(layer._textgr_gamma, torch.full_like(layer._textgr_gamma, 2.5))
    torch.testing.assert_close(layer._textgr_down, torch.full_like(layer._textgr_down, 3.0))
    torch.testing.assert_close(layer._textgr_up, torch.full_like(layer._textgr_up, 4.0))
    if use_combine:
        torch.testing.assert_close(layer._textgr_gate, torch.full_like(layer._textgr_gate, 3.0))

    # Case 2: parameter-replacement reload (e.g., layerwise reload allocating new tensors).
    layer.hc_norm.weight = torch.nn.Parameter(torch.full_like(layer.hc_norm.weight, 5.5))
    down_mod.weight = torch.nn.Parameter(torch.full_like(down_mod.weight, 6.0))
    layer.input_mix_weight_up.weight = torch.nn.Parameter(torch.full_like(layer.input_mix_weight_up.weight, 7.0))
    prepare_model_textgr_weights(model)

    for name in expected_names:
        buf = getattr(layer, name)
        assert buf is initial_buffers[name]
        assert buf.data_ptr() == initial_ptrs[name]
    torch.testing.assert_close(layer._textgr_gamma, torch.full_like(layer._textgr_gamma, 5.5))
    torch.testing.assert_close(layer._textgr_down, torch.full_like(layer._textgr_down, 6.0))
    torch.testing.assert_close(layer._textgr_up, torch.full_like(layer._textgr_up, 7.0))
    if use_combine:
        torch.testing.assert_close(layer._textgr_gate, torch.full_like(layer._textgr_gate, 6.0))


def test_update_textgr_buffer_skips_copy_when_aliasing_same_storage() -> None:
    layer = _build_layer(use_combine=True)
    source = torch.arange(16, dtype=torch.bfloat16).reshape(4, 4)
    view = source[:2]
    layer._update_textgr_buffer("_textgr_down", view)
    initial_buf = layer._textgr_down
    assert initial_buf is not None
    assert initial_buf.is_set_to(view)

    # Same underlying storage/view should short-circuit without calling copy_.
    layer._update_textgr_buffer("_textgr_down", source[:2])
    assert layer._textgr_down is initial_buf
    assert layer._textgr_down.data_ptr() == view.data_ptr()


def test_update_textgr_buffer_reallocates_on_shape_or_dtype_mismatch() -> None:
    layer = _build_layer(use_combine=False)
    first = torch.ones((2, 4), dtype=torch.float32)
    layer._update_textgr_buffer("_textgr_gamma", first)
    first_buf = layer._textgr_gamma
    assert first_buf is not None

    resized = torch.full((3, 4), 2.0, dtype=torch.float32)
    layer._update_textgr_buffer("_textgr_gamma", resized)
    assert layer._textgr_gamma is not first_buf
    assert layer._textgr_gamma.shape == (3, 4)
    torch.testing.assert_close(layer._textgr_gamma, resized)

    retyped = torch.full((3, 4), 3.0, dtype=torch.bfloat16)
    layer._update_textgr_buffer("_textgr_gamma", retyped)
    assert layer._textgr_gamma.dtype == torch.bfloat16
    torch.testing.assert_close(layer._textgr_gamma, retyped)
