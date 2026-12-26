# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project

import pytest
import torch

from vllm_ascend.ops.triton.qwen4_exp import hc as hc_mod
from vllm_ascend.quantization.prepared_linear_input import PreparedLinearInput


def test_hc_gate_mix_quant_cpu_fallback():
    torch.manual_seed(0)
    x = torch.randn(4, 36, dtype=torch.bfloat16)
    gate = torch.randn(4, 36, dtype=torch.bfloat16)
    x[0].zero_()
    gate[1].zero_()
    x[1].zero_()
    x[1, 0::9] = 254.0
    for col, val in enumerate((1.0, -1.0, 3.0, -3.0, 5.0, -5.0, 7.0, -7.0), start=1):
        x[1, col::9] = val

    out = hc_mod.hc_gate_mix_quant(x, gate, hc_count=4)
    assert isinstance(out, PreparedLinearInput)
    assert out.quantized.shape == (4, 9)
    assert out.quantized.dtype == torch.int8
    assert out.scale is not None
    assert out.scale.shape == (4,)
    assert out.scale.dtype == torch.float32
    assert out.output_dtype == torch.bfloat16

    # Zero row -> scale 0.0 and quantized 0
    assert out.scale[0].item() == 0.0
    assert torch.all(out.quantized[0] == 0)
    # Rounding boundaries -> round-to-nearest-even
    assert out.scale[1].item() == 1.0
    assert out.quantized[1].tolist() == [127, 0, 0, 2, -2, 2, -2, 4, -4]

    mixed = hc_mod.hc_gate_mix(x, gate, hc_count=4)
    deq = out.quantized.float() * out.scale.unsqueeze(-1)
    assert torch.all((deq - mixed.float()).abs() <= 0.5 * out.scale.unsqueeze(-1) + 1e-5)


def test_hc_gate_mix_quant_fake():
    x = torch.empty((3, 16), dtype=torch.bfloat16, device="meta")
    gate = torch.empty((3, 16), dtype=torch.bfloat16, device="meta")
    q, scale = hc_mod._hc_gate_mix_quant_fake(x, gate, hc_count=4)
    assert q.shape == (3, 4)
    assert q.dtype == torch.int8
    assert scale.shape == (3,)
    assert scale.dtype == torch.float32


def test_hc_gate_mix_quant_validation():
    x_bad_stride = torch.randn(16, 4, dtype=torch.bfloat16).transpose(0, 1)
    gate_bad_stride = torch.randn(16, 4, dtype=torch.bfloat16).transpose(0, 1)
    with pytest.raises(ValueError, match="unit inner stride"):
        hc_mod._hc_gate_mix_quant(x_bad_stride, gate_bad_stride, hc_count=4)

    x_too_wide = torch.empty((2, 4 * 2560), dtype=torch.bfloat16)
    gate_too_wide = torch.empty((2, 4 * 2560), dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="UB limit"):
        hc_mod._hc_gate_mix_quant(x_too_wide, gate_too_wide, hc_count=4)
