# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest
import torch

from vllm_ascend.device.device_config import get_ascend_device_type
from vllm_ascend.device.hardware import AscendDeviceType
from vllm_ascend.ops.triton.linearnorm.fused_pre_fc_norms import fused_pre_fc_norms_split

TOLERANCES = {
    torch.float16: (2e-3, 2e-2),
    torch.bfloat16: (2e-2, 5e-2),
    torch.float32: (1e-4, 1e-4),
}


def gemma_rms_norm_ref(x: torch.Tensor, w: torch.Tensor, eps: float) -> torch.Tensor:
    """CPU fp32 Gemma RMSNorm reference: scale by (1 + w), fp32 accumulation."""
    x = x.float()
    var = x.pow(2).mean(-1, keepdim=True)
    return x * torch.rsqrt(var + eps) * (w.float() + 1.0)


@pytest.mark.skipif(
    get_ascend_device_type() not in (AscendDeviceType.A2, AscendDeviceType.A3, AscendDeviceType.A5),
    reason="Requires Ascend A2/A3/A5",
)
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
@pytest.mark.parametrize("strided_hidden", [False, True])
@pytest.mark.parametrize(
    ("num_tokens", "h_emb", "hc_count"),
    [
        # Qwen4Exp drafter widths: embedding [T, 2560], hidden [T, 4 * 2560].
        pytest.param(1, 2560, 4, id="decode"),
        pytest.param(7, 2560, 4, id="batch"),
        pytest.param(17, 2560, 4, id="prefill"),
        pytest.param(5, 513, 2, id="tail-widths"),
    ],
)
@torch.inference_mode()
def test_fused_pre_fc_norms_split_matches_reference(
    dtype: torch.dtype,
    strided_hidden: bool,
    num_tokens: int,
    h_emb: int,
    hc_count: int,
):
    h_hid = h_emb * hc_count
    eps = 1e-5
    generator = torch.Generator().manual_seed(42)
    embeds = torch.randn(num_tokens, h_emb, generator=generator).to(dtype)
    hidden = torch.randn(num_tokens, h_hid, generator=generator).to(dtype)
    emb_w = torch.randn(h_emb, generator=generator).mul(0.2).to(dtype)
    hid_w = torch.randn(h_hid, generator=generator).mul(0.2).to(dtype)

    # A row-strided hidden view detects accidental reliance on contiguity.
    if strided_hidden:
        backing = torch.randn(num_tokens, h_hid + 16, generator=generator).to(dtype)
        backing[:, :h_hid] = hidden
        hidden_npu = backing[:, :h_hid].to("npu")
    else:
        hidden_npu = hidden.to("npu")

    emb_out, hid_out = fused_pre_fc_norms_split(embeds.to("npu"), hidden_npu, emb_w.to("npu"), hid_w.to("npu"), eps)

    assert emb_out.shape == (num_tokens, h_emb)
    assert hid_out.shape == (num_tokens, h_hid)
    assert emb_out.is_contiguous() and hid_out.is_contiguous()
    assert emb_out.dtype == dtype and hid_out.dtype == dtype
    rtol, atol = TOLERANCES[dtype]
    torch.testing.assert_close(
        emb_out.float().cpu(),
        gemma_rms_norm_ref(embeds, emb_w, eps),
        rtol=rtol,
        atol=atol,
    )
    torch.testing.assert_close(
        hid_out.float().cpu(),
        gemma_rms_norm_ref(hidden, hid_w, eps),
        rtol=rtol,
        atol=atol,
    )
    # The kernel must not mutate its inputs.
    torch.testing.assert_close(hidden_npu.cpu(), hidden, rtol=0, atol=0)
