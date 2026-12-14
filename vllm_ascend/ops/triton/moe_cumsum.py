# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
"""Triton 1-D cumsum kernel for small MoE group_list tensors on Ascend Vector Core."""

import torch
from vllm.triton_utils import HAS_TRITON, tl, triton
from vllm.utils.torch_utils import direct_register_custom_op

_MAX_TRITON_CUMSUM_1D_ELEMS = 1024

if HAS_TRITON:

    @triton.jit(do_not_specialize=["n"])
    def _cumsum_1d_kernel(x_ptr, out_ptr, n, BLOCK: tl.constexpr) -> None:
        offs = tl.arange(0, BLOCK)
        mask = offs < n
        x = tl.load(x_ptr + offs, mask=mask, other=0)
        y = tl.cumsum(x, axis=0)
        tl.store(out_ptr + offs, y, mask=mask)


def _triton_cumsum_1d_impl(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    n = x.numel()
    block = triton.next_power_of_2(n)
    _cumsum_1d_kernel[(1,)](x, out, n, BLOCK=block)
    return out


def _triton_cumsum_1d_fake(x: torch.Tensor) -> torch.Tensor:
    return torch.empty_like(x)


if HAS_TRITON:
    direct_register_custom_op(
        op_name="ascend_triton_cumsum_1d",
        op_func=_triton_cumsum_1d_impl,
        fake_impl=_triton_cumsum_1d_fake,
        dispatch_key="PrivateUse1",
    )


def triton_cumsum_1d(x: torch.Tensor) -> torch.Tensor:
    """Compute 1-D prefix sum on NPU Vector Core to avoid INT64 aclnnCumsum AI_CPU fallback."""
    if (
        HAS_TRITON
        and x.ndim == 1
        and x.is_contiguous()
        and x.device.type == "npu"
        and 0 < x.numel() <= _MAX_TRITON_CUMSUM_1D_ELEMS
        and x.dtype in (torch.int32, torch.int64)
    ):
        return torch.ops.vllm.ascend_triton_cumsum_1d(x)
    return x.cumsum(dim=0)
