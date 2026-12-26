# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
"""Verify the decomposed TextGR contract without importing vLLM on the host."""

import ast
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
import torch.nn.functional as F

_MODEL_PATH = Path(__file__).resolve().parents[3] / "vllm_ascend/models/qwen4_exp/hc_fused.py"
_MIXED_ROWS = 3076


def _load_textgr_class(**overrides):
    """Isolate the production class and its decode thresholds from vLLM imports."""
    tree = ast.parse(_MODEL_PATH.read_text(encoding="utf-8"))
    names = {"AscendTextGatedResidual", "_hc_decomposed_scope_active"}
    nodes = [
        node
        for node in tree.body
        if getattr(node, "name", None) in names
        or (isinstance(node, ast.Assign) and isinstance(node.value, ast.Constant))
    ]
    scope = {"torch": torch, "GatedResidual": object, **overrides}
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(_MODEL_PATH), "exec"), scope)
    return scope["AscendTextGatedResidual"]


def test_missing_textgr_uses_upstream_hc(monkeypatch):
    class Upstream:
        def combine_and_mix(self, hidden_states, block, injection):
            return hidden_states, block, injection

    name = "cann_ops_transformer.ops.mhc.text_gated_residual.text_gated_residual"
    monkeypatch.setitem(sys.modules, name, None)
    cls = _load_textgr_class(GatedResidual=Upstream, logger=Mock())
    layer = object.__new__(cls)
    layer._textgr_enabled = True
    layer.prepare_textgr_weights()
    assert not layer._textgr_enabled
    inputs = (object(), object(), object())
    assert layer.combine_and_mix(*inputs) == inputs


@pytest.mark.parametrize(
    ("rows", "nz_enabled", "use_combine", "expected"),
    [
        (79, True, True, "plain"),
        (80, True, True, "segmented"),
        (112, False, False, "fallback"),
        (_MIXED_ROWS, False, False, "prefill"),
        (_MIXED_ROWS, False, True, "prefill"),
        (_MIXED_ROWS, False, True, "fallback"),
    ],
)
def test_model_textgr_combines_final_weights_and_selects_norm(rows, nz_enabled, use_combine, expected):
    # Test model dispatch at real prefill dimensions without allocating device buffers.
    config = SimpleNamespace(hc_count=4, hidden_size=2048, rms_norm_eps=1e-6, hc_lowrank=256)
    width = config.hc_count * config.hidden_size
    opts = dict(device="meta", dtype=torch.bfloat16)
    residual = torch.empty((rows, width), **opts)
    block = torch.empty((rows, config.hidden_size), **opts)
    weights = torch.empty((rows, config.hc_count), **opts)
    normalized = torch.empty_like(residual)
    combined = torch.empty_like(residual)
    stock, projected = object(), object()
    prefill = Mock(return_value=None if expected == "fallback" else projected)
    selectors = {
        "_hc_combine_final_norm": Mock(return_value=(combined, normalized)),
        "_hc_combine_final_norm_segmented": Mock(return_value=(combined, normalized)),
    }
    cls = _load_textgr_class(try_hc_combine_mix=prefill, **selectors)
    module = object.__new__(cls)
    module.__dict__.update(
        _textgr_enabled=True,
        _textgr_gamma=torch.empty(width, device="meta"),
        _can_mix_textgr_nz=Mock(return_value=nz_enabled),
        config=config,
        hc_count=config.hc_count,
        hidden_size=config.hidden_size,
        use_combine=use_combine,
        input_mix_weight_up=SimpleNamespace(weight=object()),
        combine=Mock(return_value=combined),
        mix=Mock(return_value=stock),
        mix_textgr_decomposed=Mock(return_value=projected),
    )
    down = Mock()
    if use_combine:
        module.input_mix_weight_down_block_inject = down
    else:
        module.input_mix_weight_down = down
    result = module.combine_and_mix(residual, block, weights)
    if expected in ("prefill", "fallback"):
        prefill.assert_called_once_with(
            residual,
            block,
            weights,
            module._textgr_gamma,
            down.weight.detach.return_value,
            module.input_mix_weight_up.weight,
            config.rms_norm_eps,
            use_combine=use_combine,
        )
    else:
        prefill.assert_not_called()
    if expected == "prefill":
        assert result is projected
        module.combine.assert_not_called()
        module.mix.assert_not_called()
    elif expected == "fallback":
        module.combine.assert_called_once_with(residual, block, weights)
        module.mix.assert_called_once_with(combined)
        module.mix_textgr_decomposed.assert_not_called()
        assert result is stock
    else:
        selector = selectors["_hc_combine_final_norm" if expected == "plain" else "_hc_combine_final_norm_segmented"]
        selector.assert_called_once()
        assert selector.call_args.args[2] is weights
        module.mix_textgr_decomposed.assert_called_once_with(
            combined, use_nz=True, normalized=normalized, fuse_down_activation=True
        )
        module.combine.assert_not_called()
        assert result is projected


@pytest.mark.parametrize("rows,width,channels,rank", [(1, 11, 3, 7), (8, 32, 4, 16), (19, 73, 2, 33)])
@pytest.mark.parametrize("with_gate,fuse_down_activation", [(False, False), (True, False), (True, True)])
def test_textgr_decomposition_preserves_bf16_boundaries(rows, width, channels, rank, with_gate, fuse_down_activation):
    path = _MODEL_PATH
    node = next(
        node
        for node in ast.parse(path.read_text(encoding="utf-8")).body
        if isinstance(node, ast.FunctionDef) and node.name == "_textgr_decomposed_mix"
    )

    def hc_silu(x, count):
        return F.silu(x.float() / count).to(x.dtype)

    def hc_gate_mix(x, gate, count):
        return (x.float() * gate.float().sigmoid()).reshape(rows, count, width).mean(1).to(x.dtype)

    scope = {"torch": torch, "F": F, "hc_silu": hc_silu, "hc_gate_mix": hc_gate_mix}
    hc_source = path.parents[2] / "ops/triton/qwen4_exp/hc.py"
    helper = next(
        example
        for example in ast.parse(hc_source.read_text(encoding="utf-8")).body
        if isinstance(example, ast.FunctionDef) and example.name == "_hc_down_silu_inject"
    )
    exec(compile(ast.Module(body=[helper], type_ignores=[]), str(hc_source), "exec"), scope)
    exec(compile(ast.Module(body=[node], type_ignores=[]), str(path), "exec"), scope)
    rng = torch.Generator().manual_seed(319)
    hidden = width * channels
    normalized = torch.randn((rows, hidden), generator=rng, dtype=torch.bfloat16) * 0.2
    # Keep the disposable fused down/gate padding poisoned to detect accidental use.
    down = torch.randn((rank + (channels + 3 if with_gate else 0), hidden), generator=rng, dtype=torch.bfloat16)
    down *= 0.1
    if with_gate:
        down[rank + channels :] = torch.nan
    up = torch.randn((hidden, rank), generator=rng, dtype=torch.bfloat16) * 0.1
    mixed, injection = scope[node.name](
        normalized, down, up, rank, channels, with_gate, fuse_down_activation=fuse_down_activation
    )
    rank_ref = F.linear(normalized.double(), down[:rank].double()).to(normalized.dtype)
    divided = rank_ref.double() / channels
    activated_ref = (divided * divided.sigmoid()).to(normalized.dtype)
    gate_ref = F.linear(activated_ref.double(), up.double()).to(normalized.dtype).double().sigmoid()
    mixed_ref = (normalized.double() * gate_ref).reshape(rows, channels, width).mean(1).to(normalized.dtype)
    torch.testing.assert_close(mixed, mixed_ref, atol=1e-4, rtol=8e-3)
    if with_gate:
        logits_ref = F.linear(normalized.double(), down[rank : rank + channels].double()).to(normalized.dtype)
        injection_ref = (2 * (logits_ref.double() / channels).sigmoid()).to(normalized.dtype)
        torch.testing.assert_close(injection, injection_ref, atol=0, rtol=0)
    else:
        assert injection is None


@pytest.mark.parametrize(
    ("capturing", "rows", "expected"),
    [
        (False, 64, False),
        (True, 64, True),
        (True, 256, True),
        (True, 257, False),
        (True, 4096, False),
        (True, 0, False),
    ],
)
def test_textgr_nz_gating_respects_graph_scope_and_max_rows(capturing, rows, expected):
    cls = _load_textgr_class(_in_aclgraph_capture_or_warmup=lambda: capturing)
    gamma = torch.ones((128,), dtype=torch.float32)
    module = SimpleNamespace(
        _textgr_gamma=gamma,
        _textgr_nz_down=torch.ones((16, 128), dtype=torch.bfloat16),
        _textgr_nz_up=torch.ones((128, 16), dtype=torch.bfloat16),
        hyper_hidden_size=128,
    )
    hidden = torch.ones((rows, 128), dtype=torch.bfloat16)
    assert cls._can_mix_textgr_nz(module, hidden) is expected


@pytest.mark.parametrize("rows", [4, 80])
def test_partial_block_rows_use_supported_combine_fallback(rows):
    unsupported = Mock(side_effect=AssertionError("partial block rows must not enter fused norm"))
    cls = _load_textgr_class(_hc_combine_final_norm=unsupported, _hc_combine_final_norm_segmented=unsupported)
    layer = object.__new__(cls)
    layer._textgr_enabled = True
    layer._can_mix_textgr_nz = lambda x: True
    layer._textgr_gamma = torch.ones(8)
    layer.config = SimpleNamespace(rms_norm_eps=1e-6)
    layer.hc_count = 4
    residual = torch.empty(rows, 32)
    block = torch.empty(rows - 1, 8)
    combined = torch.empty_like(residual)
    expected = object()
    layer.combine = Mock(return_value=combined)
    layer.mix = Mock(return_value=expected)
    assert layer.combine_and_mix(residual, block, None) is expected
    layer.combine.assert_called_once_with(residual, block, None)
    layer.mix.assert_called_once_with(combined)
    unsupported.assert_not_called()


@pytest.mark.parametrize("missing", [None, "down", "up"])
def test_prepare_model_textgr_requires_complete_successful_nz_pair(missing):
    path = _MODEL_PATH
    node = next(
        n
        for n in ast.parse(path.read_text(encoding="utf-8")).body
        if isinstance(n, ast.FunctionDef) and n.name == "prepare_model_textgr_weights"
    )

    class PreparedTextGR(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self._textgr_nz_down = None if missing == "down" else torch.empty(16, 32, dtype=torch.bfloat16)
            self._textgr_nz_up = None if missing == "up" else torch.empty(32, 16, dtype=torch.bfloat16)

        def prepare_textgr_weights(self):
            pass

        def prepare_textgr_nz_weights(self):
            return True

    logger = Mock()
    scope = {"torch": torch, "AscendTextGatedResidual": PreparedTextGR, "logger": logger}
    exec(compile(ast.Module(body=[node], type_ignores=[]), str(path), "exec"), scope)
    model = PreparedTextGR()
    if missing is not None:
        with pytest.raises(RuntimeError, match="without both weights"):
            scope[node.name](model)
        logger.info.assert_not_called()
    else:
        scope[node.name](model)
        down, up = model._textgr_nz_down, model._textgr_nz_up
        assert down is not None and up is not None
        size = down.untyped_storage().nbytes() + up.untyped_storage().nbytes()
        assert logger.info.call_args.args[1:] == (1, size)
