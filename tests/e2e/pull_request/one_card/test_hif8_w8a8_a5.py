# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""A5 kernel checks at Flash rank-local widths. No distributed group required."""

from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
import torch_npu

from vllm_ascend.quantization.methods.registry import get_scheme_class
from vllm_ascend.utils import ACL_FORMAT_FRACTAL_NZ

HIDDEN = 4096


def _scheme(quant_type, layer_type):
    # Bypass server configuration only. Keep both quantizers and matmuls real.
    cls = get_scheme_class(quant_type, layer_type)
    assert cls is not None
    scheme = cls.__new__(cls)
    scheme.dst_type_max = 16.0
    return scheme


def _signs(*shape, seed):
    # Powers of two are exact under cast and per-tensor scaling to 16.
    return torch.randint(0, 2, shape, generator=torch.Generator().manual_seed(seed), dtype=torch.int8).mul_(2).sub_(1)


def _codes(weight):
    return torch_npu.npu_dtype_cast(weight.to(device="npu", dtype=torch.bfloat16), torch_npu.hifloat8)


def _scales(*shape):
    # Vary across experts and channels, with exact BF16 products.
    values = torch.arange(shape[-1])
    if len(shape) == 2:
        values = values + torch.arange(shape[0])[:, None]
    return values.remainder(8).add(1).float() / 128


@pytest.mark.parametrize("quant_type", ["W8A8_HIF8_CAST", "W8A8_HIF8_DYNAMIC"])
@pytest.mark.parametrize("tp", [1, 2, 4, 8])
def test_kda_packed_linear_nz(tp, quant_type):
    width = (8192 * 3 + 64) // tp + 2 * 128
    scheme = _scheme(quant_type, "linear")
    x = _signs(5, HIDDEN, seed=2).float()
    # Repeat a small basis to avoid a full-width FP32 reference weight.
    basis = _signs(31, HIDDEN, seed=3)
    rows = torch.arange(width) % len(basis)
    codes = _codes(basis[rows])
    scales = _scales(width)
    expected = ((x @ basis.float().T)[:, rows] * scales).bfloat16()
    for nz in (False, True):
        layer = SimpleNamespace(
            weight=torch.nn.Parameter(codes.clone(), requires_grad=False),
            weight_scale=torch.nn.Parameter(scales.npu().view(-1, 1), requires_grad=False),
            skip_weight_nz_conversion=not nz,
        )
        with patch("vllm_ascend.utils._should_trans_nz", return_value=True):
            scheme.process_weights_after_loading(layer)
        assert (int(torch_npu.get_npu_format(layer.weight)) == ACL_FORMAT_FRACTAL_NZ) == nz
        assert layer.weight.shape == (HIDDEN, width)
        actual = scheme.apply(layer, x.bfloat16().npu())
        torch.testing.assert_close(actual.cpu(), expected, rtol=0.008, atol=0.001)


def _expert_stage(k, n, amplitude):
    x = _signs(5, k, seed=k).float() * amplitude
    basis = _signs(3, k, 17, seed=n)
    columns = torch.arange(n) % 17
    scales = _scales(3, n)
    # Prefix sums [2,2,5] leave the middle expert empty.
    expected = torch.cat(
        [(tokens @ basis[i].float())[:, columns] * scales[i] for i, tokens in ((0, x[:2]), (2, x[2:]))]
    )
    return x.bfloat16().npu(), _codes(basis[:, :, columns].contiguous()), scales.npu(), expected.bfloat16()


@pytest.mark.parametrize("quant_type", ["W8A8_HIF8_CAST", "W8A8_HIF8_DYNAMIC"])
@pytest.mark.parametrize("tp", [1, 2, 4, 8])
def test_routed_hif8_gmm(tp, quant_type):
    local = 2048 // tp
    scheme = _scheme(quant_type, "moe")
    scheme.in_dtype = torch.bfloat16
    x, w13, s13, first = _expert_stage(HIDDEN, 2 * local, 1.0)
    # Supply a known SwiGLU output so GMM2 has an independent activation scale.
    act, w2, s2, second = _expert_stage(local, HIDDEN, 0.5)
    layer = SimpleNamespace(w13_weight=w13, w13_weight_scale_fp32=s13, w2_weight=w2, w2_weight_scale=s2)
    inputs = SimpleNamespace(
        layer=layer,
        hidden_states=x,
        group_list=torch.tensor([2, 2, 5], device="npu", dtype=torch.int64),
        group_list_type=0,
    )
    torch.testing.assert_close(scheme.apply_gmm1(inputs).cpu(), first, rtol=0.008, atol=0.001)
    codes, scale = scheme.apply_act_quant(inputs, act)
    assert (scale is None) == (quant_type == "W8A8_HIF8_CAST")
    torch.testing.assert_close(scheme.apply_gmm2(inputs, codes, scale).cpu(), second, rtol=0.008, atol=0.001)

    # MC2 reserves more rows than the five routed tokens. Poison both tails
    # independently so an unmasked per-tensor reduction corrupts the result.
    inputs.hidden_states = torch.cat([x, x.new_full((27, HIDDEN), float("nan"))])
    padded_act = torch.cat([act, act.new_full((27, local), 65536.0)])
    torch.testing.assert_close(scheme.apply_gmm1(inputs)[:5].cpu(), first, rtol=0.008, atol=0.001)
    padded_codes, padded_scale = scheme.apply_act_quant(inputs, padded_act)
    torch.testing.assert_close(padded_scale, scale)
    actual = scheme.apply_gmm2(inputs, padded_codes, padded_scale)
    torch.testing.assert_close(actual[:5].cpu(), second, rtol=0.008, atol=0.001)

    inputs.hidden_states = x[:0]
    inputs.group_list.zero_()
    assert scheme.apply_gmm1(inputs).shape == (0, 2 * local)
    codes, scale = scheme.apply_act_quant(inputs, act[:0])
    assert scale is None
    assert scheme.apply_gmm2(inputs, codes, scale).shape == (0, HIDDEN)
