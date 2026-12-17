# SPDX-License-Identifier: Apache-2.0
import torch
import triton
import triton.language as tl
from torch import nn
from vllm.models.deepseek_v41.common.mm_preprocess import _NORMALIZE_LUT


@triton.jit
def _v41_uint8_lut(x, lut, out, n, BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    valid = i < n
    idx = tl.load(x + i, mask=valid, other=0).to(tl.int32)
    tl.store(out + i, tl.load(lut + idx), mask=valid)


class V41LutNorm(nn.Module):
    input_dtype = torch.uint8

    def __init__(self, device):
        super().__init__()
        lut = torch.from_numpy(_NORMALIZE_LUT.copy()).view(torch.bfloat16)
        self.register_buffer("lut", lut.to(device), persistent=False)

    def forward(self, pixel_values, visual_dtype):
        if pixel_values.dtype != torch.uint8:
            return pixel_values.to(visual_dtype)
        x = pixel_values.contiguous()
        if x.numel() >= 2**31:
            raise ValueError("V4.1 LUT requires fewer than 2**31 elements")
        out = torch.empty_like(x, dtype=torch.bfloat16)
        if x.numel():
            block = 1024
            _v41_uint8_lut[(triton.cdiv(x.numel(), block),)](x, self.lut, out, x.numel(), BLOCK=block)
        return out.to(visual_dtype)
