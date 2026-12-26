# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
"""Verify the decomposed TextGR contract without importing vLLM on the host."""

import ast
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
import torch.nn.functional as F


@pytest.mark.parametrize(
    ("rows", "enabled", "expected"), [(79, True, "plain"), (80, True, "segmented"), (112, False, "stock")]
)
def test_model_textgr_combines_final_weights_and_selects_norm(rows, enabled, expected):
    path = Path(__file__).resolve().parents[3] / "vllm_ascend/models/qwen4_exp/hc_fused.py"
    tree = ast.parse(path.read_text(encoding="utf-8"))
    node = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "AscendTextGatedResidual")
    residual = torch.ones((rows, 128), dtype=torch.bfloat16)
    block = torch.ones((rows, 32), dtype=torch.bfloat16)
    weights = torch.full((rows, 4), 1.5, dtype=torch.bfloat16)
    normalized = torch.ones_like(residual)
    combined = torch.full_like(residual, 2.5)
    stock = (combined, block, weights)
    projected = (combined, block, weights)
    selectors = {
        "_hc_combine_final_norm": Mock(return_value=(combined, normalized)),
        "_hc_combine_final_norm_segmented": Mock(return_value=(combined, normalized)),
    }
    scope = {"GatedResidual": object, "torch": torch, **selectors}
    constants = [
        n
        for n in tree.body
        if isinstance(n, ast.Assign)
        and any(isinstance(t, ast.Name) and t.id == "_HC_SEGMENTED_NORM_MIN_ROWS" for t in n.targets)
    ]
    exec(compile(ast.Module(body=[*constants, node], type_ignores=[]), str(path), "exec"), scope)
    cls = scope[node.name]
    module = SimpleNamespace(
        _textgr_enabled=True,
        _textgr_gamma=normalized[0],
        _can_mix_textgr_nz=Mock(return_value=enabled),
        config=SimpleNamespace(rms_norm_eps=1e-6, hc_lowrank=16),
        hc_count=4,
        combine=Mock(return_value=combined),
        mix=Mock(return_value=stock),
        mix_textgr_decomposed=Mock(return_value=projected),
    )
    result = cls.combine_and_mix(module, residual, block, weights)
    if expected == "stock":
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
    path = Path(__file__).resolve().parents[3] / "vllm_ascend/models/qwen4_exp/hc_fused.py"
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
    path = Path(__file__).resolve().parents[3] / "vllm_ascend/models/qwen4_exp/hc_fused.py"
    parsed = ast.parse(path.read_text(encoding="utf-8")).body
    max_rows_assign = next(
        n
        for n in parsed
        if isinstance(n, ast.Assign)
        and any(isinstance(t, ast.Name) and t.id == "_HC_DECOMPOSED_MAX_ROWS" for t in n.targets)
    )
    scope_fn = next(n for n in parsed if isinstance(n, ast.FunctionDef) and n.name == "_hc_decomposed_scope_active")
    cls_node = next(n for n in parsed if isinstance(n, ast.ClassDef) and n.name == "AscendTextGatedResidual")
    scope = {
        "GatedResidual": object,
        "torch": torch,
        "_in_aclgraph_capture_or_warmup": lambda: capturing,
    }
    exec(compile(ast.Module(body=[max_rows_assign], type_ignores=[]), str(path), "exec"), scope)
    exec(compile(ast.Module(body=[scope_fn, cls_node], type_ignores=[]), str(path), "exec"), scope)
    cls = scope["AscendTextGatedResidual"]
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
    path = Path(__file__).resolve().parents[3] / "vllm_ascend/models/qwen4_exp/hc_fused.py"
    node = next(
        n
        for n in ast.parse(path.read_text()).body
        if isinstance(n, ast.ClassDef) and n.name == "AscendTextGatedResidual"
    )
    unsupported = Mock(side_effect=AssertionError("partial block rows must not enter fused norm"))
    scope = {
        "GatedResidual": object,
        "torch": torch,
        "_hc_combine_final_norm": unsupported,
        "_hc_combine_final_norm_segmented": unsupported,
    }
    exec(compile(ast.Module(body=[node], type_ignores=[]), str(path), "exec"), scope)
    layer = object.__new__(scope[node.name])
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
    path = Path(__file__).resolve().parents[3] / "vllm_ascend/models/qwen4_exp/hc_fused.py"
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


def test_prepare_textgr_nz_weights_pads_combined_down_rows_to_16_multiple():
    import sys

    path = Path(__file__).resolve().parents[3] / "vllm_ascend/models/qwen4_exp/hc_fused.py"
    parsed = ast.parse(path.read_text(encoding="utf-8")).body
    cls_node = next(n for n in parsed if isinstance(n, ast.ClassDef) and n.name == "AscendTextGatedResidual")

    class FakeNpuTensor:
        def __init__(self, tensor: torch.Tensor):
            self._t = tensor
            self.dtype = tensor.dtype
            self.ndim = tensor.ndim
            self.shape = tensor.shape
            self.device = SimpleNamespace(type="npu")

        def contiguous(self):
            return self

    def fake_pad(t, pad):
        if isinstance(t, FakeNpuTensor):
            return FakeNpuTensor(F.pad(t._t, pad))
        return F.pad(t, pad)

    cast_shapes: list[tuple[int, ...]] = []

    def fake_format_cast(t, fmt):
        cast_shapes.append(tuple(t.shape))
        return t

    fake_torch_npu = SimpleNamespace(
        npu_format_cast=fake_format_cast,
        get_npu_format=lambda t: 29,
    )
    fake_F = SimpleNamespace(pad=fake_pad)
    refilled: dict[str, object] = {}

    def fake_refill_derived(obj, name, val):
        setattr(obj, name, val)
        refilled[name] = val

    scope = {
        "GatedResidual": object,
        "torch": torch,
        "F": fake_F,
        "ACL_FORMAT_FRACTAL_NZ": 29,
        "_textgr_decomposed_nz_supported": lambda: True,
        "refill_derived": fake_refill_derived,
        "logger": Mock(),
    }
    exec(compile(ast.Module(body=[cls_node], type_ignores=[]), str(path), "exec"), scope)
    cls = scope["AscendTextGatedResidual"]

    # Combined Qwen4-like down shape [260, 64] -> zero-padded to [272, 64]
    down_raw = torch.ones((260, 64), dtype=torch.bfloat16)
    up_raw = torch.ones((64, 256), dtype=torch.bfloat16)
    layer = SimpleNamespace(
        _textgr_enabled=True,
        _textgr_up=FakeNpuTensor(up_raw),
        _textgr_nz_down=None,
        _textgr_nz_up=None,
        _merged_textgr_down=lambda: FakeNpuTensor(down_raw),
    )
    prev_mod = sys.modules.get("torch_npu")
    sys.modules["torch_npu"] = fake_torch_npu  # type: ignore[assignment]
    try:
        assert cls.prepare_textgr_nz_weights(layer) is True
        assert cast_shapes == [(272, 64), (64, 256)]
        assert tuple(layer._textgr_nz_down.shape) == (272, 64)
        assert torch.equal(layer._textgr_nz_down._t[:260], down_raw)
        assert torch.count_nonzero(layer._textgr_nz_down._t[260:]) == 0

        # Misaligned K dimension (down.shape[1] % 16 != 0) must still fail closed.
        bad_layer = SimpleNamespace(
            _textgr_enabled=True,
            _textgr_up=FakeNpuTensor(up_raw),
            _textgr_nz_down=None,
            _textgr_nz_up=None,
            _merged_textgr_down=lambda: FakeNpuTensor(torch.ones((260, 60), dtype=torch.bfloat16)),
        )
        assert cls.prepare_textgr_nz_weights(bad_layer) is False
        assert bad_layer._textgr_nz_down is None and bad_layer._textgr_nz_up is None
    finally:
        if prev_mod is None:
            sys.modules.pop("torch_npu", None)
        else:
            sys.modules["torch_npu"] = prev_mod
