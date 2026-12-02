# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
"""Verify the single-NZ decomposed TextGR contract without importing vLLM on the host."""

import ast
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
import torch.nn.functional as F


def _load_hc_fused_symbols(*names: str, extra_globals: dict | None = None) -> dict:
    path = Path(__file__).resolve().parents[3] / "vllm_ascend/models/qwen4_exp/hc_fused.py"
    parsed = ast.parse(path.read_text(encoding="utf-8")).body
    wanted = set(names)
    selected = []
    for node in parsed:
        if (isinstance(node, (ast.FunctionDef, ast.ClassDef)) and node.name in wanted) or (
            isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id in wanted for t in node.targets)
        ):
            selected.append(node)
    scope = {
        "Any": object,
        "GatedResidual": object,
        "CUDAGraphMode": SimpleNamespace(NONE="NONE", FULL="FULL", FULL_DECODE_ONLY="FULL_DECODE_ONLY"),
        "torch": torch,
        "F": F,
        **(extra_globals or {}),
    }
    exec(compile(ast.Module(body=selected, type_ignores=[]), str(path), "exec"), scope)
    return scope


@pytest.mark.parametrize(
    ("rows", "enabled", "expected", "expected_pad"),
    [(40, True, "plain", 48), (79, True, "plain", 80), (80, True, "segmented", 80), (112, False, "stock", 112)],
)
@pytest.mark.parametrize("use_combine", [False, True])
def test_model_textgr_combines_final_weights_and_selects_norm(rows, enabled, expected, expected_pad, use_combine):
    residual = torch.ones((rows, 128), dtype=torch.bfloat16)
    block = torch.ones((rows, 32), dtype=torch.bfloat16)
    weights = torch.full((rows, 4), 1.5, dtype=torch.bfloat16)
    normalized = torch.ones((expected_pad, 128), dtype=torch.bfloat16)
    combined = torch.full_like(residual, 2.5)
    stock = (combined, block, weights if use_combine else None)
    projected = (combined, block, weights if use_combine else None)
    selectors = {
        "_hc_combine_final_norm": Mock(return_value=(combined, normalized)),
        "_hc_combine_final_norm_segmented": Mock(return_value=(combined, normalized)),
    }
    scope = _load_hc_fused_symbols(
        "_HC_DECOMPOSED_MAX_ROWS",
        "_padded_nz_matmul_rows",
        "AscendTextGatedResidual",
        extra_globals=selectors,
    )
    cls = scope["AscendTextGatedResidual"]
    module = SimpleNamespace(
        _textgr_enabled=True,
        _textgr_gamma=normalized[0],
        _can_mix_textgr_nz=Mock(return_value=enabled),
        config=SimpleNamespace(rms_norm_eps=1e-6, hc_lowrank=16),
        hc_count=4,
        use_combine=use_combine,
        combine=Mock(return_value=combined),
        mix=Mock(return_value=stock),
        mix_textgr_decomposed=Mock(return_value=projected),
        _combine_and_mix_impl=lambda h, b, w: cls._combine_and_mix_impl(module, h, b, w),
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
        assert selector.call_args.kwargs["padded_normalized_rows"] == expected_pad
        module.mix_textgr_decomposed.assert_called_once_with(
            combined, use_nz=True, normalized=normalized, fuse_down_activation=True
        )
        module.combine.assert_not_called()
        assert result is projected


@pytest.mark.parametrize("rows,width,channels,rank", [(1, 11, 3, 7), (8, 32, 4, 16), (19, 73, 2, 33)])
@pytest.mark.parametrize("with_gate", [False, True])
@pytest.mark.parametrize("fuse_down_activation", [False, True])
def test_textgr_decomposition_preserves_bf16_boundaries(rows, width, channels, rank, with_gate, fuse_down_activation):
    path = Path(__file__).resolve().parents[3] / "vllm_ascend/models/qwen4_exp/hc_fused.py"
    hc_source = path.parents[2] / "ops/triton/qwen4_exp/hc.py"

    def hc_silu(x, count):
        return F.silu(x.float() / count).to(x.dtype)

    def hc_gate_mix(x, gate, count):
        return (x.float() * gate.float().sigmoid()).reshape(rows, count, width).mean(1).to(x.dtype)

    helper = next(
        example
        for example in ast.parse(hc_source.read_text(encoding="utf-8")).body
        if isinstance(example, ast.FunctionDef) and example.name == "_hc_down_silu_inject"
    )
    extra = {"hc_silu": hc_silu, "hc_gate_mix": hc_gate_mix, "torch": torch, "F": F}
    exec(compile(ast.Module(body=[helper], type_ignores=[]), str(hc_source), "exec"), extra)
    scope = _load_hc_fused_symbols("_textgr_decomposed_mix", extra_globals=extra)

    rng = torch.Generator().manual_seed(319)
    hidden = width * channels
    normalized = torch.randn((rows, hidden), generator=rng, dtype=torch.bfloat16) * 0.2
    down = torch.randn((rank + (channels + 3 if with_gate else 0), hidden), generator=rng, dtype=torch.bfloat16)
    down *= 0.1
    if with_gate:
        down[rank + channels :] = torch.nan
    up = torch.randn((hidden, rank), generator=rng, dtype=torch.bfloat16) * 0.1
    mixed, injection = scope["_textgr_decomposed_mix"](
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
    ("single_nz", "capturing", "rows", "expected"),
    [
        (False, False, 64, False),
        (False, True, 64, True),
        (False, True, 256, True),
        (False, True, 257, False),
        (True, False, 64, True),
        (True, False, 4096, True),
        (True, True, 0, False),
    ],
)
def test_textgr_nz_gating_handles_single_nz_and_dual_modes(single_nz, capturing, rows, expected):
    scope = _load_hc_fused_symbols(
        "_HC_DECOMPOSED_MAX_ROWS",
        "_hc_decomposed_scope_active",
        "AscendTextGatedResidual",
        extra_globals={"_in_aclgraph_capture_or_warmup": lambda: capturing},
    )
    cls = scope["AscendTextGatedResidual"]
    gamma = torch.ones((128,), dtype=torch.float32)
    module = SimpleNamespace(
        _textgr_gamma=gamma,
        _textgr_down=None if single_nz else torch.ones((16, 128), dtype=torch.bfloat16),
        _textgr_nz_down=torch.ones((16, 128), dtype=torch.bfloat16),
        _textgr_nz_up=torch.ones((128, 16), dtype=torch.bfloat16),
        hyper_hidden_size=128,
    )
    module._has_valid_nz_inputs = lambda h: cls._has_valid_nz_inputs(module, h)
    hidden = torch.ones((rows, 128), dtype=torch.bfloat16)
    assert cls._can_mix_textgr_nz(module, hidden) is expected


def test_chunked_nz_combine_and_mix_matches_unchunked_across_256_boundary():
    path = Path(__file__).resolve().parents[3] / "vllm_ascend/models/qwen4_exp/hc_fused.py"
    hc_source = path.parents[2] / "ops/triton/qwen4_exp/hc.py"
    helper = next(
        example
        for example in ast.parse(hc_source.read_text(encoding="utf-8")).body
        if isinstance(example, ast.FunctionDef) and example.name == "_hc_down_silu_inject"
    )

    def hc_silu(x, count):
        return F.silu(x.float() / count).to(x.dtype)

    def hc_gate_mix(x, gate, count):
        r = x.shape[0]
        w = x.shape[1] // count
        return (x.float() * gate.float().sigmoid()).reshape(r, count, w).mean(1).to(x.dtype)

    def ref_combine_norm(
        residual,
        block_output,
        injection,
        gamma,
        eps,
        hc_count,
        *,
        combined_out=None,
        normalized_out=None,
        padded_normalized_rows=None,
    ):
        r, dim = residual.shape
        norm_rows = r if padded_normalized_rows is None else int(padded_normalized_rows)
        gdim = dim // hc_count
        rg = residual.unflatten(-1, (hc_count, gdim)).float()
        blk = block_output.float().unsqueeze(-2)
        if injection is not None:
            blk = blk * injection.float().unsqueeze(-1)
        comb = (rg + blk).flatten(-2).to(residual.dtype)
        cg = comb.unflatten(-1, (hc_count, gdim)).float()
        rrms = torch.rsqrt(cg.square().mean(dim=-1, keepdim=True) + eps)
        norm = (cg * rrms * (1.0 + gamma.reshape(1, hc_count, gdim).float())).flatten(-2).to(residual.dtype)
        if norm_rows > r:
            padded = torch.zeros((norm_rows, dim), dtype=residual.dtype)
            padded[:r] = norm
            norm = padded
        if combined_out is not None:
            combined_out.copy_(comb)
        else:
            combined_out = comb
        if normalized_out is not None:
            normalized_out.copy_(norm)
        else:
            normalized_out = norm
        return combined_out, normalized_out

    extra = {
        "torch": torch,
        "F": F,
        "hc_silu": hc_silu,
        "hc_gate_mix": hc_gate_mix,
        "_hc_combine_final_norm": ref_combine_norm,
        "_hc_combine_final_norm_segmented": ref_combine_norm,
    }
    exec(compile(ast.Module(body=[helper], type_ignores=[]), str(hc_source), "exec"), extra)
    scope = _load_hc_fused_symbols(
        "_HC_DECOMPOSED_MAX_ROWS",
        "_padded_nz_matmul_rows",
        "_textgr_decomposed_mix",
        "AscendTextGatedResidual",
        extra_globals=extra,
    )
    cls = scope["AscendTextGatedResidual"]

    rows, channels, width, lowrank = 600, 4, 16, 16
    dim = channels * width
    rng = torch.Generator().manual_seed(20261130)
    hidden = torch.randn((rows, dim), generator=rng, dtype=torch.bfloat16) * 0.2
    block = torch.randn((rows, width), generator=rng, dtype=torch.bfloat16) * 0.2
    prev_inj = torch.randn((rows, channels), generator=rng, dtype=torch.bfloat16).abs()
    gamma = torch.randn((dim,), generator=rng, dtype=torch.float32) * 0.1
    down = torch.randn((lowrank + channels, dim), generator=rng, dtype=torch.bfloat16) * 0.1
    up = torch.randn((dim, lowrank), generator=rng, dtype=torch.bfloat16) * 0.1

    module = SimpleNamespace(
        _textgr_enabled=True,
        _textgr_gamma=gamma,
        _textgr_down=None,
        _textgr_nz_down=down,
        _textgr_nz_up=up,
        hyper_hidden_size=dim,
        hc_count=channels,
        use_combine=True,
        config=SimpleNamespace(rms_norm_eps=1e-6, hc_lowrank=lowrank),
    )
    combined_chunked, mixed_chunked, inj_chunked = cls._combine_and_mix_nz_chunked(module, hidden, block, prev_inj)

    comb_ref, norm_ref = ref_combine_norm(hidden, block, prev_inj, gamma, 1e-6, channels)
    mixed_ref, inj_ref = scope["_textgr_decomposed_mix"](
        norm_ref, down, up, lowrank, channels, True, fuse_down_activation=True
    )
    torch.testing.assert_close(combined_chunked, comb_ref, atol=0, rtol=0)
    torch.testing.assert_close(mixed_chunked, mixed_ref, atol=0, rtol=0)
    torch.testing.assert_close(inj_chunked, inj_ref, atol=0, rtol=0)


def test_release_nd_weights_zeros_parameter_storage_and_respects_eager_config():
    scope = _load_hc_fused_symbols("_should_prepare_model_nz", "AscendTextGatedResidual")
    cls = scope["AscendTextGatedResidual"]
    should_nz = scope["_should_prepare_model_nz"]

    class DummyBackbone(torch.nn.Module):
        pass

    class DummyQwen4ExpMTP(torch.nn.Module):
        pass

    backbone = DummyBackbone()
    mtp = DummyQwen4ExpMTP()

    eager_cfg = SimpleNamespace(
        model_config=SimpleNamespace(enforce_eager=True),
        compilation_config=SimpleNamespace(cudagraph_mode="FULL_DECODE_ONLY"),
        speculative_config=None,
    )
    assert should_nz(backbone, eager_cfg) is False

    none_graph_cfg = SimpleNamespace(
        model_config=SimpleNamespace(enforce_eager=False),
        compilation_config=SimpleNamespace(cudagraph_mode="NONE"),
        speculative_config=None,
    )
    assert should_nz(backbone, none_graph_cfg) is False

    mtp_eager_cfg = SimpleNamespace(
        model_config=SimpleNamespace(enforce_eager=False),
        compilation_config=SimpleNamespace(cudagraph_mode="FULL_DECODE_ONLY"),
        speculative_config=SimpleNamespace(enforce_eager=True),
    )
    assert should_nz(backbone, mtp_eager_cfg) is True
    assert should_nz(mtp, mtp_eager_cfg) is False

    down_linear = torch.nn.Linear(64, 20, bias=False, dtype=torch.bfloat16)
    up_linear = torch.nn.Linear(16, 64, bias=False, dtype=torch.bfloat16)
    assert down_linear.weight.numel() == 1280
    assert up_linear.weight.numel() == 1024
    mod = SimpleNamespace(
        use_combine=True,
        input_mix_weight_down_block_inject=down_linear,
        input_mix_weight_up=up_linear,
        _textgr_down=down_linear.weight.detach()[:16],
        _textgr_gate=down_linear.weight.detach()[16:20],
        _textgr_up=up_linear.weight.detach(),
    )
    mod._down_linear = lambda: cls._down_linear(mod)
    cls._release_nd_weights(mod)
    assert mod._textgr_down is None
    assert mod._textgr_gate is None
    assert mod._textgr_up is None
    assert down_linear.weight.numel() == 0
    assert up_linear.weight.numel() == 0


def test_padded_nz_matmul_rows_eliminates_unaligned_tail_without_changing_outputs():
    path = Path(__file__).resolve().parents[3] / "vllm_ascend/models/qwen4_exp/hc_fused.py"
    hc_source = path.parents[2] / "ops/triton/qwen4_exp/hc.py"
    helper = next(
        example
        for example in ast.parse(hc_source.read_text(encoding="utf-8")).body
        if isinstance(example, ast.FunctionDef) and example.name == "_hc_down_silu_inject"
    )

    def hc_silu(x, count):
        return F.silu(x.float() / count).to(x.dtype)

    def hc_gate_mix(x, gate, count):
        r = x.shape[0]
        w = x.shape[1] // count
        return (x.float() * gate.float().sigmoid()).reshape(r, count, w).mean(1).to(x.dtype)

    extra = {"torch": torch, "F": F, "hc_silu": hc_silu, "hc_gate_mix": hc_gate_mix}
    exec(compile(ast.Module(body=[helper], type_ignores=[]), str(hc_source), "exec"), extra)
    scope = _load_hc_fused_symbols(
        "_HC_DECOMPOSED_MAX_ROWS",
        "_padded_nz_matmul_rows",
        "_textgr_decomposed_mix",
        extra_globals=extra,
    )
    pad_fn = scope["_padded_nz_matmul_rows"]
    expected = {
        1: 1,
        10: 10,
        16: 16,
        17: 32,
        24: 32,
        40: 48,
        56: 64,
        64: 64,
        79: 80,
        80: 80,
        88: 96,
        255: 256,
        256: 256,
        300: 300,
    }
    for rows, exp in expected.items():
        assert pad_fn(rows) == exp

    valid_rows, pad_rows, channels, width, lowrank = 40, 48, 4, 32, 16
    dim = channels * width
    rng = torch.Generator().manual_seed(1130)
    norm_unpadded = torch.randn((valid_rows, dim), generator=rng, dtype=torch.bfloat16) * 0.2
    norm_padded = torch.zeros((pad_rows, dim), dtype=torch.bfloat16)
    norm_padded[:valid_rows] = norm_unpadded
    down = torch.randn((lowrank + channels, dim), generator=rng, dtype=torch.bfloat16) * 0.1
    up = torch.randn((dim, lowrank), generator=rng, dtype=torch.bfloat16) * 0.1

    mixed_ref, inj_ref = scope["_textgr_decomposed_mix"](
        norm_unpadded, down, up, lowrank, channels, True, fuse_down_activation=True
    )
    mixed_pad, inj_pad = scope["_textgr_decomposed_mix"](
        norm_padded, down, up, lowrank, channels, True, fuse_down_activation=True, valid_rows=valid_rows
    )
    assert mixed_pad.shape == (valid_rows, width)
    assert inj_pad.shape == (valid_rows, channels)
    torch.testing.assert_close(mixed_pad, mixed_ref, atol=0, rtol=0)
    torch.testing.assert_close(inj_pad, inj_ref, atol=0, rtol=0)


@pytest.mark.parametrize("use_combine", [False, True])
def test_single_op_nz_dispatch_routes_mix_and_combine_and_mix(use_combine):
    scope = _load_hc_fused_symbols("AscendTextGatedResidual")
    cls = scope["AscendTextGatedResidual"]
    rows, dim, group_dim, channels = 40, 10240, 2560, 4
    h = torch.ones((rows, dim), dtype=torch.bfloat16)
    b = torch.ones((rows, group_dim), dtype=torch.bfloat16)
    prev_inj = torch.ones((rows, channels), dtype=torch.bfloat16)
    comb_expected = torch.full((rows, dim), 2.0, dtype=torch.bfloat16)
    mixed_expected = torch.full((rows, group_dim), 0.5, dtype=torch.bfloat16)
    inj_expected = (
        torch.full((rows, channels), 1.0, dtype=torch.bfloat16)
        if use_combine
        else torch.empty((0,), dtype=torch.bfloat16)
    )

    op_mock = Mock(return_value=(comb_expected, mixed_expected, inj_expected))
    fake_ops = SimpleNamespace(_C_ascend=SimpleNamespace(npu_hc_gated_residual_nz=op_mock))
    module = SimpleNamespace(
        _SINGLE_OP_NZ_ENABLED=True,
        _can_mix_textgr_nz=Mock(return_value=True),
        _textgr_nz_down="nz_down",
        _textgr_nz_up="nz_up",
        _textgr_gamma="gamma",
        config=SimpleNamespace(rms_norm_eps=1e-6, hc_lowrank=320),
        hc_count=channels,
        use_combine=use_combine,
        mix_textgr_decomposed=Mock(),
    )
    orig_ops = torch.ops
    try:
        torch.ops = fake_ops
        cls._can_mix_single_op_nz = Mock(return_value=True)
        res_h, res_m, res_i = cls._mix_impl(module, h)
        assert res_h is h
        assert res_m is mixed_expected
        assert (res_i is inj_expected) if use_combine else (res_i is None)
        op_mock.assert_called_once_with(h, "nz_down", "nz_up", "gamma", None, None, 1e-6, 4, 320, use_combine)

        op_mock.reset_mock()
        res_c, res_m2, res_i2 = cls._combine_and_mix_impl(module, h, b, prev_inj)
        assert res_c is comb_expected
        assert res_m2 is mixed_expected
        assert (res_i2 is inj_expected) if use_combine else (res_i2 is None)
        op_mock.assert_called_once_with(h, "nz_down", "nz_up", "gamma", b, prev_inj, 1e-6, 4, 320, use_combine)
        module.mix_textgr_decomposed.assert_not_called()
    finally:
        torch.ops = orig_ops
