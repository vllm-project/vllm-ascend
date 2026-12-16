# SPDX-License-Identifier: Apache-2.0
"""Real quantizer scale encodings for MoE prequant padding.

CPU unit tests mock the quantizers, so they cannot observe that MXFP8 scales
come back as raw uint8 E8M0 exponent bytes. This A5 test pads a scale tensor
produced by the real ``npu_dynamic_mx_quant`` and checks the neutral byte.
"""

import pytest
import torch
import torch_npu

from vllm_ascend.ops.fused_moe.prepare_finalize import (
    _E8M0_ONE_BYTES,
    _neutralize_scale_padding,
    _pad_scale_rows,
)
from vllm_ascend.utils import is_950

pytestmark = pytest.mark.skipif(not is_950(), reason="MXFP8 quantization requires Ascend 950")


@pytest.mark.parametrize("scale_alg", [0, 1], ids=["max-exponent", "ceil"])
def test_mxfp8_scale_padding_uses_e8m0_one(scale_alg):
    generator = torch.Generator().manual_seed(0)
    x = torch.randn(5, 128, generator=generator).bfloat16().npu()
    _, scale = torch_npu.npu_dynamic_mx_quant(x, dst_type=torch.float8_e4m3fn, scale_alg=scale_alg)

    # The operator documents an E8M0 logical dtype but returns raw bytes.
    assert scale.dtype == torch.uint8
    assert scale.element_size() == 1

    padded = _pad_scale_rows(scale, 11)
    assert padded.dtype == torch.uint8
    assert padded.shape[0] == 11
    torch.testing.assert_close(padded[:5], scale, rtol=0, atol=0)
    assert torch.all(padded[5:] == _E8M0_ONE_BYTES)
    # Byte 127 is scale 1.0, so the dequantized padding stays zero.
    neutral = padded[5:].contiguous().view(torch.float8_e8m0fnu).float()
    torch.testing.assert_close(neutral, torch.ones_like(neutral), rtol=0, atol=0)

    neutralized = _neutralize_scale_padding(scale.clone(), 3)
    torch.testing.assert_close(neutralized[:3], scale[:3], rtol=0, atol=0)
    assert torch.all(neutralized[3:] == _E8M0_ONE_BYTES)


def test_int8_scale_padding_uses_one():
    generator = torch.Generator().manual_seed(1)
    x = torch.randn(5, 128, generator=generator).bfloat16().npu()
    _, scale = torch_npu.npu_dynamic_quant(x)

    assert scale.dtype == torch.float32
    padded = _pad_scale_rows(scale, 11)
    torch.testing.assert_close(padded[:5], scale, rtol=0, atol=0)
    assert torch.all(padded[5:] == 1.0)

    neutralized = _neutralize_scale_padding(scale.clone(), 3)
    torch.testing.assert_close(neutralized[:3], scale[:3], rtol=0, atol=0)
    assert torch.all(neutralized[3:] == 1.0)
