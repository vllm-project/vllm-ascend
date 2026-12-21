# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest
import torch
import torch_npu

from vllm_ascend.device.device_config import AscendDeviceType, get_ascend_device_type
from vllm_ascend.ops.triton.glm5_next_mhc import MAX_MHC_TOKENS
from vllm_ascend.utils import enable_custom_op


@pytest.mark.parametrize("tokens", [1, 2, 3, 4, 5, 8, 12, 16, 17, 32, 33, 64, 65, MAX_MHC_TOKENS, MAX_MHC_TOKENS + 1])
@torch.inference_mode()
def test_mhc_split_k_against_native(tokens):
    if not torch_npu.npu.is_available() or get_ascend_device_type() != AscendDeviceType.A2:
        pytest.skip("GLM-5.3-Flash Split-K mHC targets A2")
    assert enable_custom_op()
    gen = torch.Generator().manual_seed(1000 + tokens)
    width = 4096
    rms_eps = hc_eps = 1e-6
    iters = 20
    x = torch.randn(tokens, width, generator=gen).bfloat16().npu()
    residual = torch.randn(tokens, 4, width, generator=gen).bfloat16().npu()
    # Match the projection precision on both paths to isolate the kernel arithmetic.
    fn16 = (torch.randn(24, 4 * width, generator=gen) * 0.01).bfloat16().npu()
    fn = fn16.float()
    packed = fn16.new_zeros((4 * width, 32))
    packed[:, :24].copy_(fn16.t())
    scale = torch.full((3,), 0.1, device=x.device)
    base = (torch.randn(24, generator=gen) * 0.2).npu()
    weight = torch.linspace(0.5, 1.5, width).bfloat16().npu()
    pre_args = (fn, scale, base, 4, iters, rms_eps, hc_eps)
    _, post, comb = torch.ops._C_ascend.npu_hc_pre_v2(residual, *pre_args)
    mixed = torch.ops._C_ascend.npu_hc_post(
        x.unsqueeze(0), residual.unsqueeze(0), post.unsqueeze(0), comb.unsqueeze(0)
    ).squeeze(0)
    layer_input, next_post, next_comb = torch.ops._C_ascend.npu_hc_pre_v2(mixed, *pre_args)
    y = torch_npu.npu_rms_norm(layer_input, weight, epsilon=rms_eps)[0]

    actual = torch.ops.vllm.glm5next_mhc_post_pre_rmsnorm(
        x, residual, post.unsqueeze(-1), comb, fn, fn16, packed, scale, base, weight, rms_eps, hc_eps, iters
    )
    for result, reference in zip(actual, (mixed, next_post.unsqueeze(-1), next_comb, y), strict=True):
        assert result.shape == reference.shape and result.dtype == reference.dtype
        if tokens > MAX_MHC_TOKENS:
            torch.testing.assert_close(result, reference, rtol=0, atol=0)
            continue
        if result.dtype == torch.bfloat16:
            rtol, atol, max_error = 2**-6, 2**-6, 1.0
        else:
            rtol, atol, max_error = 2**-10, 2**-16, 0.01
        delta = (result.float() - reference.float()).abs().cpu()
        assert delta.max() <= max_error
        assert (delta <= atol + rtol * reference.float().abs().cpu()).float().mean() >= 0.99
