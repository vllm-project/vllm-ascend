# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest
import torch
import torch_npu
from vllm.model_executor.kernels.mhc.torch import mhc_post_torch, mhc_pre_torch

from vllm_ascend.device.device_config import AscendDeviceType, get_ascend_device_type
from vllm_ascend.ops.triton import glm5_next_mhc
from vllm_ascend.utils import enable_custom_op


@pytest.mark.parametrize("tokens", [1, 3, 5, 9, 12, 13, 36, 48, 64, 65, glm5_next_mhc.MAX_MHC_TOKENS, 193])
@torch.inference_mode()
def test_glm5_next_mhc(tokens):
    if not torch_npu.npu.is_available() or get_ascend_device_type() != AscendDeviceType.A3:
        pytest.skip("GLM Split-K mHC requires A3")
    if tokens > glm5_next_mhc.MAX_MHC_TOKENS:
        enable_custom_op()
    torch.manual_seed(42)
    width = 4096
    x = (torch.randn(tokens, width) * 0.5).bfloat16()
    residual = (torch.randn(tokens, 4, width) * 0.5).bfloat16()
    post = torch.rand(tokens, 4, 1) * 2
    comb = torch.randn(tokens, 4, 4).softmax(-1)
    fn = (torch.randn(24, 4 * width) * 0.02).bfloat16()
    packed = torch.zeros(4 * width, 32, dtype=torch.bfloat16)
    packed[:, :24].copy_(fn.t())
    scale = torch.full((3,), 0.1)
    base = torch.randn(24) * 0.2
    if tokens in (1, 13):
        base[8:12] = -120
    weight = (torch.randn(width) + 1).bfloat16()

    mixed = mhc_post_torch(x, residual, post, comb)
    next_post, next_comb, y = mhc_pre_torch(mixed, fn.float(), scale, base, 1e-5, 1e-6, 1e-6, 2.0, 20)
    norm = torch.nn.functional.rms_norm(y.float(), (width,), weight.float(), eps=1e-5).bfloat16()
    inputs = (x, residual, post, comb, fn.float(), fn, packed, scale, base, weight)
    actual = torch.ops.vllm.glm5next_mhc_post_pre_rmsnorm(*(v.npu() for v in inputs), 1e-5, 1e-6, 20)
    torch.testing.assert_close(actual[0].cpu(), mixed, rtol=1e-2, atol=2e-2)
    torch.testing.assert_close(actual[1].cpu(), next_post, rtol=0, atol=5e-4)
    torch.testing.assert_close(actual[2].cpu(), next_comb, rtol=0, atol=5e-4)
    torch.testing.assert_close(actual[3].cpu(), norm, rtol=2e-2, atol=4e-2)
