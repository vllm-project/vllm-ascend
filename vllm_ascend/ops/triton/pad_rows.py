# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import torch
import torch.nn.functional as F
from torch.library import wrap_triton
from vllm.triton_utils import HAS_TRITON, tl, triton

from vllm_ascend.utils import ACL_FORMAT_FRACTAL_ND

_BLOCK_ELEMENTS = 4096


if HAS_TRITON:

    @triton.jit(do_not_specialize=["live_elements", "output_elements"])
    def _pad_rows_kernel(input_ptr, output_ptr, live_elements, output_elements, BLOCK: tl.constexpr):
        offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        values = tl.load(input_ptr + offsets, mask=offsets < live_elements, other=0)
        tl.store(output_ptr + offsets, values, mask=offsets < output_elements)


def pad_rows(x: torch.Tensor, num_pad_rows: int) -> torch.Tensor:
    """Append zero rows to an NPU matrix, or crop rows for negative padding."""
    if not HAS_TRITON or x.device.type != "npu" or x.ndim != 2 or x.requires_grad:
        return F.pad(x, (0, 0, 0, num_pad_rows))

    with torch.autocast("npu", enabled=False):
        x = torch.ops.npu._npu_format_cast(x, ACL_FORMAT_FRACTAL_ND).resolve_neg().contiguous()
        output = x.new_empty((x.shape[0] + num_pad_rows, x.shape[1]))
        if output.numel():
            kernel = _pad_rows_kernel
            if not torch.compiler.is_dynamo_compiling():
                kernel = wrap_triton(kernel)
            kernel[(triton.cdiv(output.numel(), _BLOCK_ELEMENTS),)](
                x, output, x.numel(), output.numel(), _BLOCK_ELEMENTS
            )
    return output
