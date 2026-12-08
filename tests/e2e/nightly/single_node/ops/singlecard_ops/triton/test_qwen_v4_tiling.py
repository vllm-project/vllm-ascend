# SPDX-License-Identifier: Apache-2.0
"""Exercise measured Qwen tiling and its boundary/fallback contracts."""

import pytest
import torch

from vllm_ascend.ops.triton.qwen4_exp.fused_gdn_prepare import fused_gdn_prepare


@pytest.mark.parametrize("rows", [0, 1, 31, 32, 33, 128, 307, 1792, 3892])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@torch.inference_mode()
def test_gdn_rows_and_padding(rows, dtype):
    packed = torch.randn(rows, 8208, device="npu", dtype=dtype)[:, :8192]
    ba = torch.randn(rows, 56, device="npu", dtype=torch.float32)[:, 4:52]
    core = torch.full((rows, 24, 128), float("nan"), device="npu", dtype=dtype)
    q, z, b, a, out = fused_gdn_prepare(packed, ba, 5120, 24, 128, core_attn_out=core)
    torch.testing.assert_close(q, packed[:, :5120], rtol=0, atol=0)
    torch.testing.assert_close(z, packed[:, 5120:].reshape(rows, 24, 128), rtol=0, atol=0)
    torch.testing.assert_close(b, ba[:, :24], rtol=0, atol=0)
    torch.testing.assert_close(a, ba[:, 24:], rtol=0, atol=0)
    assert out.data_ptr() == core.data_ptr()
    assert torch.count_nonzero(out).item() == 0
