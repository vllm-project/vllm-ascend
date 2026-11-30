# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import torch
import torch.nn.functional as F
import torch_npu
from vllm.triton_utils import HAS_TRITON, tl, triton

from vllm_ascend.device.hardware_profile import HardwareCapability, get_current_hardware_profile
from vllm_ascend.utils import ACL_FORMAT_FRACTAL_ND

_MAX_PADDED_ROWS = 32
_MIN_WIDTH = 1024
_MAX_WIDTH = 8192
_BLOCK_ELEMENTS = 4096


if HAS_TRITON:

    @triton.jit(do_not_specialize=["live_elements", "output_elements"])
    def _decode_row_pad_kernel(input_ptr, output_ptr, live_elements, output_elements, BLOCK: tl.constexpr):
        offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        values = tl.load(input_ptr + offsets, mask=offsets < live_elements, other=0)
        tl.store(output_ptr + offsets, values, mask=offsets < output_elements)


def pad_rows_impl(x: torch.Tensor, pad_rows: int) -> torch.Tensor:
    """Copy the live rows and write the zero tail to fresh contiguous storage."""
    if (
        not HAS_TRITON
        or x.device.type != "npu"
        or x.ndim != 2
        or x.dtype not in (torch.bfloat16, torch.float16)
        or pad_rows <= 0
        or not 0 < x.shape[0] < x.shape[0] + pad_rows <= _MAX_PADDED_ROWS
        or not _MIN_WIDTH <= x.shape[1] <= _MAX_WIDTH
        or not x.is_contiguous()
        or x.is_neg()
        or torch.is_grad_enabled()
        or torch.is_autocast_enabled("npu")
        or not get_current_hardware_profile().supports(HardwareCapability.SMALL_ROW_PAD)
        or torch_npu.get_npu_format(x) != ACL_FORMAT_FRACTAL_ND
    ):
        return F.pad(x, (0, 0, 0, pad_rows))

    output = x.new_empty((x.shape[0] + pad_rows, x.shape[1]))
    _decode_row_pad_kernel[(triton.cdiv(output.numel(), _BLOCK_ELEMENTS),)](
        x, output, x.numel(), output.numel(), _BLOCK_ELEMENTS
    )
    return output


def pad_rows_fake(x: torch.Tensor, pad_rows: int) -> torch.Tensor:
    if x.ndim != 2:
        return F.pad(x, (0, 0, 0, pad_rows))
    return x.new_empty((x.shape[0] + pad_rows, x.shape[1]))


def pad_rows_for_reduce_scatter(x: torch.Tensor, pad_rows: int) -> torch.Tensor:
    if x.ndim == 2 and x.device.type == "npu" and not torch.is_grad_enabled():
        return torch.ops.vllm.ascend_pad_rows_for_reduce_scatter(x, pad_rows)
    return F.pad(x, (0, 0, 0, pad_rows))
