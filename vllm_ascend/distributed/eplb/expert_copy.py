# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

"""Layout checks and bounded slot copies for stacked NZ expert matrices."""

import torch
import torch_npu

from vllm_ascend.utils import ACL_FORMAT_FRACTAL_NZ, enable_custom_op

# Standard BF16/FP16 FRACTAL_NZ uses 16 rows and 32 bytes per row.
_NZ_16BIT_BLOCK_ROWS = 16
_NZ_16BIT_BLOCK_COLS = 16
_DEVICE_TO_DEVICE = 2  # swap_blocks_batch direction, not the ACL enum.


def is_stacked_nz(weight: torch.Tensor) -> bool:
    return (
        isinstance(weight, torch.Tensor)
        and weight.ndim == 3
        and weight.dtype in (torch.bfloat16, torch.float16)
        and weight.device.type == "npu"
        and weight.is_contiguous()
        and weight.storage_offset() == 0
        and weight.shape[-2] % _NZ_16BIT_BLOCK_ROWS == 0
        and weight.shape[-1] % _NZ_16BIT_BLOCK_COLS == 0
        and torch_npu.get_npu_format(weight) == ACL_FORMAT_FRACTAL_NZ
    )


def copy_nz_expert_rows(dst: torch.Tensor, dst_rows: list[int], src: torch.Tensor, src_rows: list[int]) -> None:
    """Copy rows between stacks already classified by is_stacked_nz on the current NPU stream."""
    if (
        src.device != dst.device
        or src.shape != dst.shape
        or src.stride() != dst.stride()
        or src.dtype != dst.dtype
        or src.data_ptr() == dst.data_ptr()
        or any(torch_npu.get_storage_size(t) != t.numel() for t in (src, dst))
    ):
        raise ValueError("EPLB requires independent matching NZ expert stacks without physical padding.")

    slots, k, n = dst.shape
    if (
        len(src_rows) != len(dst_rows)
        or len(set(dst_rows)) != len(dst_rows)
        or any(not isinstance(i, int) or not 0 <= i < slots for rows in (src_rows, dst_rows) for i in rows)
    ):
        raise ValueError("Invalid EPLB source or destination slots.")
    size = k * n * dst.element_size()
    if not hasattr(torch.ops._C_ascend, "swap_blocks_batch"):
        enable_custom_op()
    if not hasattr(torch.ops._C_ascend, "swap_blocks_batch"):
        raise RuntimeError("Stacked NZ expert writeback requires the Ascend swap_blocks_batch operator.")

    def addresses(tensor, rows):
        base = tensor.data_ptr()
        return torch.tensor([base + i * size for i in rows], dtype=torch.int64, device="cpu")

    with torch.npu.device(dst.device):
        torch.ops._C_ascend.swap_blocks_batch(
            addresses(src, src_rows),
            addresses(dst, dst_rows),
            torch.full((len(dst_rows),), size, dtype=torch.int64, device="cpu"),
            _DEVICE_TO_DEVICE,
        )
