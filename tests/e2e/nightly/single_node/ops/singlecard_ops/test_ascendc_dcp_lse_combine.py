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


def _ref_combine_fp32(
    partial_outputs: list[torch.Tensor],
    lses: list[torch.Tensor],
    local_output: torch.Tensor | None = None,
    local_lse: torch.Tensor | None = None,
    local_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Reference FP32 LSE-weighted combine."""
    outs = [t.cpu().float() for t in partial_outputs]
    lse_list = [lse_t.cpu().float().squeeze(-1) for lse_t in lses]
    if local_output is not None and local_lse is not None:
        loc_l = local_lse.cpu().float().squeeze(-1)
        if local_mask is not None:
            loc_l = torch.where(local_mask.cpu()[:, None], torch.full_like(loc_l, -float("inf")), loc_l)
        outs.append(local_output.cpu().float())
        lse_list.append(loc_l)
    stacked_o = torch.stack(outs, dim=0)  # [R, T, H, D]
    stacked_l = torch.stack(lse_list, dim=0)  # [R, T, H]
    valid = torch.isfinite(stacked_l)
    safe_l = torch.where(valid, stacked_l, torch.full_like(stacked_l, -float("inf")))
    max_l = safe_l.max(dim=0, keepdim=True).values
    any_valid = torch.isfinite(max_l)
    safe_max = torch.where(any_valid, max_l, torch.zeros_like(max_l))
    w = torch.where(valid, torch.exp(torch.where(valid, stacked_l - safe_max, torch.zeros_like(stacked_l))), 0.0)
    w_sum = w.sum(dim=0, keepdim=True)
    denom = torch.where(w_sum > 0, w_sum, torch.ones_like(w_sum))
    clean_o = torch.where(valid.unsqueeze(-1), stacked_o, torch.zeros_like(stacked_o))
    merged = (clean_o * w.unsqueeze(-1)).sum(dim=0) / denom.squeeze(0).unsqueeze(-1)
    return merged.to(torch.bfloat16)


@_SKIP_UNSUPPORTED_DEVICE
@pytest.mark.parametrize(
    "dcp_size,num_tokens,num_heads,head_dim",
    [(1, 4, 4, 128), (8, 13, 4, 512), (16, 36, 4, 512), (8, 4, 2, 1024), (16, 512, 1, 512)],
)
@pytest.mark.parametrize("has_local", [False, True])
@pytest.mark.parametrize("use_local_mask", [False, True])
@torch.inference_mode()
def test_dcp_lse_combine_accuracy_and_extreme_lse(dcp_size, num_tokens, num_heads, head_dim, has_local, use_local_mask):
    if use_local_mask and not has_local:
        return
    torch.manual_seed(123)
    partials = [
        torch.randn(num_tokens, num_heads, head_dim, dtype=torch.bfloat16, device="npu") for _ in range(dcp_size)
    ]
    lses = [
        torch.randn(num_tokens, num_heads, 1, dtype=torch.float32, device="npu") * 3.0 - 2.0 for _ in range(dcp_size)
    ]
    # Test extreme negative LSE (-200.0) with invalid peer rank to guard against exp(+inf) * 0 = NaN.
    if dcp_size >= 2:
        for r in range(dcp_size - 1):
            lses[r][0, 0, 0] = -200.0 - r
        lses[dcp_size - 1][0, 0, 0] = -float("inf")
        partials[dcp_size - 1][0, 0, :] = float("nan")
    # Test all-invalid row when num_tokens >= 2.
    if num_tokens >= 2:
        for r in range(dcp_size):
            lses[r][1, 0, 0] = -float("inf")

    packed_ranks = [
        dcp_a2a.pack_dcp_output_lse(partial, lse, 1, scatter_dim=1) for partial, lse in zip(partials, lses)
    ]
    recv = torch.cat(packed_ranks, dim=0).contiguous()

    local_out, local_lse, local_mask = None, None, None
    if has_local:
        local_out = torch.randn(num_tokens, num_heads, head_dim, dtype=torch.bfloat16, device="npu")
        local_out = local_out.transpose(0, 1).contiguous().transpose(0, 1)
        local_lse = torch.randn(num_tokens, num_heads, 1, dtype=torch.float32, device="npu") * 3.0 - 2.0
        if num_tokens >= 2:
            local_lse[1, 0, 0] = -float("inf")
        if use_local_mask:
            local_mask = (torch.arange(num_tokens, device="npu") % 3) == 0

    actual = dcp_a2a.fused_dcp_lse_combine(
        recv,
        head_dim,
        scatter_dim=1,
        return_lse=False,
        local_output=local_out,
        local_lse=local_lse,
        local_output_mask=local_mask,
    )
    expected = _ref_combine_fp32(partials, lses, local_out, local_lse, local_mask)
    assert not torch.isnan(actual.cpu()).any(), "dcp_lse_combine produced NaN"
    torch.testing.assert_close(actual.cpu().float(), expected.float(), atol=2e-2, rtol=2e-2)
