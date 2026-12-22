# SPDX-License-Identifier: Apache-2.0
"""Gather BF16 PLE rows from registered host memory."""

from vllm.triton_utils import tl, triton

from vllm_ascend.ops.triton.triton_utils import get_vectorcore_num, init_device_properties_triton


@triton.jit(do_not_specialize=["num_rows", "start", "end"])
def _lookup(
    ptrs,
    ids,
    out,
    num_rows,
    start,
    end,
    GLOBAL_ROWS: tl.constexpr,
    WIDTH: tl.constexpr,
    CHUNK: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    stride = tl.num_programs(0).to(tl.int64)
    col = tl.arange(0, BLOCK)
    col_mask = col < WIDTH
    zeros = tl.zeros((BLOCK,), dtype=tl.bfloat16)
    # A vector core owns every stride-th row, including the final partial wave.
    while row < num_rows:
        index = tl.load(ids + row).to(tl.int64)
        owned = (index >= start) & (index < end)
        if owned:
            local = index if GLOBAL_ROWS else index - start
            base = tl.load(ptrs + local // CHUNK).to(tl.pointer_type(tl.bfloat16))
            value = tl.load(base + (local % CHUNK) * WIDTH + col, mask=col_mask, other=0)
            tl.store(out + row * WIDTH + col, value, mask=col_mask)
        else:
            tl.store(out + row * WIDTH + col, zeros, mask=col_mask)
        row += stride


def lookup(ptrs, ids, output, start, end, chunk, *, global_rows=False):
    num_rows = ids.numel()
    if num_rows == 0:
        return
    init_device_properties_triton()
    ids = ids.contiguous()
    width = output.shape[-1]
    grid = (min(num_rows, get_vectorcore_num()),)
    _lookup[grid](ptrs, ids, output, num_rows, start, end, global_rows, width, chunk, triton.next_power_of_2(width))
