# SPDX-License-Identifier: Apache-2.0
"""Gather BF16 and globally scaled FP8 PLE rows from registered host memory."""

import torch
from vllm.triton_utils import tl, triton

from vllm_ascend.device.hardware_profile import WeightFormat, get_current_hardware_profile
from vllm_ascend.ops.triton.triton_utils import init_device_properties_triton


@triton.jit(do_not_specialize=["start", "end"])
def _lookup(
    ptrs,
    ids,
    out,
    start,
    end,
    GLOBAL_ROWS: tl.constexpr,
    WIDTH: tl.constexpr,
    CHUNK: tl.constexpr,
    BLOCK: tl.constexpr,
    IS_FP8: tl.constexpr = False,
):
    row = tl.program_id(0).to(tl.int64)
    index = tl.load(ids + row).to(tl.int64)
    owned = (index >= start) & (index < end)
    local = tl.where(owned, index if GLOBAL_ROWS else index - start, 0)
    col = tl.arange(0, BLOCK)
    if IS_FP8:
        if owned:
            base = tl.load(ptrs + local // CHUNK).to(tl.pointer_type(tl.uint8))
            bits = tl.load(base + (local % CHUNK) * WIDTH + col, mask=col < WIDTH, other=0)
            value = bits.to(tl.float8e4nv, bitcast=True).to(tl.float32)
            tl.store(out + row * WIDTH + col, value, mask=col < WIDTH)
        else:
            tl.store(out + row * WIDTH + col, 0, mask=col < WIDTH)
    else:
        base = tl.load(ptrs + local // CHUNK).to(tl.pointer_type(tl.bfloat16))
        value = tl.load(base + (local % CHUNK) * WIDTH + col, mask=owned & (col < WIDTH), other=0)
        tl.store(out + row * WIDTH + col, value, mask=col < WIDTH)


def lookup(ptrs, ids, output, start, end, chunk, *, global_rows=False, is_fp8=False):
    if not isinstance(global_rows, bool):
        raise ValueError("global_rows must be a bool")
    if not isinstance(is_fp8, bool):
        raise ValueError("is_fp8 must be a bool")
    if global_rows and is_fp8:
        raise ValueError("FP8 PLE host lookup does not support global_rows")
    if not all(isinstance(v, int) and not isinstance(v, bool) for v in (start, end, chunk)):
        raise ValueError("PLE shard bounds and chunk must be integers")
    if start < 0 or end <= start or chunk <= 0:
        raise ValueError("PLE requires 0 <= start < end and a positive chunk")
    if ids.dtype not in (torch.int32, torch.int64):
        raise ValueError("PLE IDs must have int32 or int64 dtype")
    if output.ndim != ids.ndim + 1 or tuple(output.shape[:-1]) != tuple(ids.shape):
        raise ValueError("PLE output shape must be (*ids.shape, width)")
    if output.dtype != torch.bfloat16 or not output.is_contiguous():
        raise ValueError("PLE output must be contiguous BF16")
    width = output.shape[-1]
    if width <= 0:
        raise ValueError("PLE embedding width must be positive")
    if ptrs.dtype != torch.int64 or ptrs.ndim != 1 or not ptrs.is_contiguous():
        raise ValueError("PLE pointer tables must be contiguous 1-D int64 tensors")
    chunks = triton.cdiv(end if global_rows else end - start, chunk)
    if ptrs.numel() < chunks:
        raise ValueError("PLE pointer tables must cover the requested row range")
    if ptrs.device != output.device or ids.device != output.device:
        raise ValueError("PLE IDs, pointer table, and output must be on the same device")
    if is_fp8 and not get_current_hardware_profile().supports_weight_format(WeightFormat.FP8):
        raise NotImplementedError("FP8 PLE host lookup requires Atlas A5 (native float8e4nv decode)")
    if ids.numel() == 0:
        return
    if output.device.type != "npu":
        raise ValueError("PLE IDs, pointer table, and output must be on an NPU")
    init_device_properties_triton()
    ids = ids.contiguous()
    _lookup[(ids.numel(),)](
        ptrs, ids, output, start, end, global_rows, width, chunk, triton.next_power_of_2(width), is_fp8
    )
