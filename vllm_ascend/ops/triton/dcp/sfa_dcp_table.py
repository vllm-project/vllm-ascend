# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Expand rank-local SFA page IDs into the replicated indexer table."""

import torch
from vllm.model_executor.warmup.jit_warmup_triton_helper import TritonWarmupTensor
from vllm.triton_utils import tl, triton

from vllm_ascend.device.hardware_profile import HardwareCapability, get_current_hardware_profile
from vllm_ascend.ops.triton.dcp.dcp_jit import DcpJitKernel

_TILE = 128
# Indirect page loads lose to the tensor path on large replay grids on A2.
# Keep the 30-request, 1104-column layout (270 tiles) in the fused path.
_MAX_TILES = 288
_DYNAMIC = ("cols", "local_stride", "output_stride")


@triton.jit(do_not_specialize=list(_DYNAMIC))
def _replicated_table_kernel(
    local_ptr,
    lengths_ptr,
    columns_ptr,
    output_ptr,
    cols,
    local_stride,
    output_stride,
    DCP_SIZE: tl.constexpr,
    SUB_BLOCKS: tl.constexpr,
    TILE: tl.constexpr,
):
    program = tl.program_id(0)
    tiles_per_row = tl.cdiv(cols, TILE)
    row = program // tiles_per_row
    offsets = (program % tiles_per_row) * TILE + tl.arange(0, TILE)
    valid = offsets < cols
    column = tl.load(columns_ptr + offsets, valid, other=0)
    # Columns are ordered by physical page, then rank, then logical sub-block.
    local_col = column // (DCP_SIZE * SUB_BLOCKS) * SUB_BLOCKS + column % SUB_BLOCKS
    rank = column // SUB_BLOCKS % DCP_SIZE
    page = tl.load(local_ptr + row * local_stride + local_col, valid, other=0)
    # Keep the original floor-division semantics for unused negative page IDs.
    physical = page // SUB_BLOCKS
    physical = tl.where((page < 0) & (page % SUB_BLOCKS != 0), physical - 1, physical)
    address = page + (physical * (DCP_SIZE - 1) + rank) * SUB_BLOCKS
    active = tl.load(lengths_ptr + row) > 0
    tl.store(output_ptr + row * output_stride + offsets, tl.where(active, address, 0), valid)


_OWNER = DcpJitKernel(_replicated_table_kernel, _DYNAMIC)


def register_replicated_table_warmup(device: torch.device, dcp_size: int, sub_blocks: int) -> None:
    """Register the aligned metadata variants for the builder's fixed geometry."""
    if device.type != "npu" or not get_current_hardware_profile().supports(HardwareCapability.SFA_DCP_REPLICATED_TABLE):
        return
    table = TritonWarmupTensor(torch.int32)
    keys = []
    for dtype in (torch.int32, torch.int64):
        keys.append(
            _OWNER.key_from_launch(
                table,
                TritonWarmupTensor(dtype),
                table,
                table,
                2,
                2,
                2,
                DCP_SIZE=dcp_size,
                SUB_BLOCKS=sub_blocks,
                TILE=_TILE,
            )
        )
    _OWNER.register_warmup(tuple(keys))


def try_build_replicated_table(
    local: torch.Tensor,
    lengths: torch.Tensor,
    columns: torch.Tensor,
    output: torch.Tensor,
    dcp_size: int,
    sub_blocks: int,
) -> bool:
    """Write the caller's table in place, or decline before any write.

    As in the tensor path, columns must address valid local columns and the
    output must be separate from all inputs.
    """
    if output.numel() > _MAX_TILES * _TILE or output.ndim != 2:
        return False
    rows, cols = output.shape
    tiles = rows * triton.cdiv(cols, _TILE)
    if not tiles or tiles > _MAX_TILES:
        return False
    if output.device.type != "npu":
        return False
    if not get_current_hardware_profile().supports(HardwareCapability.SFA_DCP_REPLICATED_TABLE):
        return False
    if local.ndim != 2 or columns.ndim != 1 or lengths.ndim != 1:
        return False
    if (
        local.shape[0] != rows
        or lengths.numel() < rows
        or columns.numel() != cols
        or dcp_size <= 0
        or sub_blocks <= 0
        or local.shape[1] * dcp_size != cols
        or local.shape[1] % sub_blocks
        or lengths.dtype not in (torch.int32, torch.int64)
        or not lengths.is_contiguous()
        or not columns.is_contiguous()
        # The registered variants cover the aligned base pointers used by both builders.
        or any(t.data_ptr() % 16 for t in (local, lengths, columns, output))
        or output.untyped_storage().data_ptr()
        in (
            local.untyped_storage().data_ptr(),
            lengths.untyped_storage().data_ptr(),
            columns.untyped_storage().data_ptr(),
        )
        or any(t.device != output.device for t in (local, lengths, columns))
        or any(t.dtype != torch.int32 for t in (local, columns, output))
        or any(t.stride(1) != 1 or t.stride(0) < t.shape[1] or t.stride(0) * rows >= 2**31 for t in (local, output))
    ):
        return False
    _replicated_table_kernel[(tiles,)](
        local,
        lengths,
        columns,
        output,
        cols,
        local.stride(0),
        output.stride(0),
        DCP_SIZE=dcp_size,
        SUB_BLOCKS=sub_blocks,
        TILE=_TILE,
    )
    return True
