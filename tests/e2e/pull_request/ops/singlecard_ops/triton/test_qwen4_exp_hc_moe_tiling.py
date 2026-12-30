# SPDX-License-Identifier: Apache-2.0
"""Exercise measured Qwen HC/MoE tiling and fallback contracts."""

import pytest
import torch

from vllm_ascend.ops.triton.qwen4_exp.hc import _hc_combine_final


@pytest.mark.parametrize(
    "rows,dtype",
    [(rows, dtype) for dtype in (torch.bfloat16, torch.float16, torch.float32) for rows in (15, 16, 17)]
    + [(rows, torch.bfloat16) for rows in (0, 1, 1792)],
)
@torch.inference_mode()
def test_hc_channels_and_fallback(rows, dtype):
    r = torch.randn(rows, 10256, device="npu", dtype=dtype)[:, :10240]
    x = torch.randn(rows, 2576, device="npu", dtype=dtype)[:, :2560]
    g = torch.randn(rows, 6, device="npu", dtype=dtype)[:, 1:5]
    expected = (
        (r.reshape(rows, 4, 2560).float() + x.float()[:, None, :] * g.float()[:, :, None])
        .reshape(rows, 10240)
        .to(dtype)
    )
    torch.testing.assert_close(_hc_combine_final(r, x, g, 4), expected, rtol=1e-5, atol=1e-5)
    expected = (r.reshape(rows, 4, 2560).float() + x.float()[:, None, :]).reshape(rows, 10240).to(dtype)
    torch.testing.assert_close(_hc_combine_final(r, x, None, 4), expected, rtol=1e-5, atol=1e-5)
