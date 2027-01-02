#
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# This file is a part of the vllm-ascend project.
#

import pytest
import torch

from vllm_ascend.device.device_config import get_ascend_device_type
from vllm_ascend.device.hardware import AscendDeviceType
from vllm_ascend.ops.triton.dcp import dcp_a2a
from vllm_ascend.utils import enable_custom_op

enable_custom_op()

_SKIP_UNSUPPORTED_DEVICE = pytest.mark.skipif(
    get_ascend_device_type() not in (AscendDeviceType.A2, AscendDeviceType.A3),
    reason="Direct AscendC decode kernels are built only for A2/A3",
)


def _ref_pack_dcp_output_lse(
    partial_output: torch.Tensor,
    softmax_lse: torch.Tensor,
    dcp_size: int,
    softmax_sum: torch.Tensor | None = None,
    output_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Reference DCP BF16 pack matching dcp_a2a._encode_lse_fields."""
    num_tokens, num_heads, head_dim = partial_output.shape
    local_heads = num_heads // dcp_size
    out_f = partial_output.cpu()
    lse_f = softmax_lse.cpu().float().squeeze(-1)
    if softmax_sum is not None:
        lse_f = lse_f + torch.log(softmax_sum.cpu().float().squeeze(-1))
    if output_mask is not None:
        m = output_mask.cpu()
        out_f = out_f.clone()
        out_f[m] = 0
        lse_f = torch.where(m[:, None], torch.full_like(lse_f, -float("inf")), lse_f)

    bits = lse_f.contiguous().view(torch.int32).to(torch.int64) & 0xFFFFFFFF
    exp_u = (bits >> 23) & 0xFF
    frac = bits & 0x7FFFFF
    sig = frac | torch.where(exp_u == 0, torch.zeros_like(frac), torch.full_like(frac, 0x800000))
    invalid = exp_u >= 255
    is_zero = (bits & 0x7FFFFFFF) == 0
    c_int = torch.clamp(exp_u, min=1) + 1
    sign_f = torch.where((bits >> 31) != 0, -1.0, 1.0)
    f0 = torch.where(invalid, 0.0, torch.where(is_zero, 128.0, sign_f * c_int.float()))
    f1 = torch.where(invalid, 0.0, ((sig >> 16) & 0xFF).float())
    f2 = torch.where(invalid, 0.0, ((sig >> 8) & 0xFF).float())
    f3 = torch.where(invalid, 0.0, (sig & 0xFF).float())
    lse_bf16 = torch.stack([f0, f1, f2, f3], dim=-1).to(torch.bfloat16)
    packed = torch.cat([out_f, lse_bf16], dim=-1)
    return packed.permute(1, 0, 2).contiguous().view(dcp_size, local_heads, num_tokens, head_dim + 4)


def _decode_packed_lse_fp32(lse_bf16: torch.Tensor) -> torch.Tensor:
    """Decode the 4-BF16 packed LSE lane back to FP32."""
    c = lse_bf16[..., 0].float()
    hi = lse_bf16[..., 1].float()
    mid = lse_bf16[..., 2].float()
    lo = lse_bf16[..., 3].float()
    valid = c != 0.0
    sign = torch.where(c < 0.0, -1.0, 1.0)
    safe_exp = c.abs() - 128.0
    sig = hi * 65536.0 + mid * 256.0 + lo
    return torch.where(valid, sign * sig * torch.exp2(safe_exp - 23.0), torch.full_like(c, -float("inf")))


@_SKIP_UNSUPPORTED_DEVICE
@pytest.mark.parametrize(
    "num_tokens,num_heads,head_dim,dcp_size", [(1, 16, 512, 8), (13, 64, 512, 16), (36, 16, 128, 1), (512, 16, 1024, 8)]
)
@pytest.mark.parametrize("head_major", [False, True])
@pytest.mark.parametrize("from_stats", [False, True])
@pytest.mark.parametrize("use_mask", [False, True])
@torch.inference_mode()
def test_dcp_pack_output_lse_accuracy(num_tokens, num_heads, head_dim, dcp_size, head_major, from_stats, use_mask):
    torch.manual_seed(42)
    out = torch.randn(num_tokens, num_heads, head_dim, dtype=torch.bfloat16, device="npu")
    lse = torch.randn(num_tokens, num_heads, 1, dtype=torch.float32, device="npu") * 10.0 - 5.0
    if head_major:
        out = out.transpose(0, 1).contiguous().transpose(0, 1)
        lse = lse.transpose(0, 1).contiguous().transpose(0, 1)
    # Inject special values: 0.0, -0.0, -inf, NaN
    lse[0, 0, 0] = 0.0
    if num_heads > 1:
        lse[0, 1, 0] = -0.0
    if num_heads > 2:
        lse[0, 2, 0] = -float("inf")
    if num_heads > 3:
        lse[0, 3, 0] = float("nan")

    softmax_sum = None
    if from_stats:
        softmax_sum = torch.rand(num_tokens, num_heads, 1, dtype=torch.float32, device="npu") * 4.0 + 0.25
        # Mix strides: keep softmax_sum token-major even when lse is head-major.
    output_mask = None
    if use_mask:
        output_mask = (torch.arange(num_tokens, device="npu") % 5) == 0

    actual = dcp_a2a.pack_dcp_output_lse(
        out, lse, dcp_size, scatter_dim=1, softmax_sum=softmax_sum, output_mask=output_mask
    )
    expected = _ref_pack_dcp_output_lse(out, lse, dcp_size, softmax_sum=softmax_sum, output_mask=output_mask)
    if from_stats:
        # Hardware Ln may differ by <= 1 ULP in FP32; verify payload bit-exact and decoded LSE within 1e-5.
        assert torch.equal(actual.cpu()[..., :head_dim], expected[..., :head_dim])
        d_act = _decode_packed_lse_fp32(actual.cpu()[..., head_dim:])
        d_exp = _decode_packed_lse_fp32(expected[..., head_dim:])
        finite = torch.isfinite(d_exp)
        assert torch.equal(torch.isfinite(d_act), finite)
        torch.testing.assert_close(d_act[finite], d_exp[finite], atol=1e-5, rtol=1e-5)
    else:
        assert torch.equal(actual.cpu(), expected)
