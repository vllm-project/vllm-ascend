# SPDX-License-Identifier: Apache-2.0
"""Gather BF16 PLE rows from registered host memory."""

from vllm.triton_utils import tl, triton

from vllm_ascend.ops.triton.triton_utils import init_device_properties_triton


@triton.jit(do_not_specialize=("start", "end", "out_row_stride"))
def _lookup(
    ptrs,
    ids,
    out,
    start,
    end,
    out_row_stride,
    out_col_stride,
    GLOBAL_ROWS: tl.constexpr,
    WIDTH: tl.constexpr,
    CHUNK: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    index = tl.load(ids + row).to(tl.int64)
    owned = (index >= start) & (index < end)
    local = tl.where(owned, index if GLOBAL_ROWS else index - start, 0)
    base = tl.load(ptrs + local // CHUNK).to(tl.pointer_type(tl.bfloat16))
    col = tl.arange(0, BLOCK)
    value = tl.load(base + (local % CHUNK) * WIDTH + col, mask=owned & (col < WIDTH), other=0)
    tl.store(out + row * out_row_stride + col.to(tl.int64) * out_col_stride, value, mask=col < WIDTH)


def _resolve_output_strides(output, ids) -> tuple[int, int]:
    if output.ndim != ids.ndim + 1 or tuple(output.shape[:-1]) != tuple(ids.shape):
        raise ValueError(
            f"PLE output shape must be (*ids.shape, width), got output={tuple(output.shape)} ids={tuple(ids.shape)}"
        )
    if output.ndim == 1:
        return 0, output.stride(0)
    row_stride = output.stride(-2)
    col_stride = output.stride(-1)
    expected = row_stride * output.shape[-2]
    for dim_size, dim_stride in zip(reversed(output.shape[:-2]), reversed(output.stride()[:-2])):
        if dim_size > 1 and dim_stride != expected:
            raise ValueError(
                f"PLE output leading dimensions must have a uniform row stride, "
                f"got shape={tuple(output.shape)} strides={output.stride()}"
            )
        expected *= dim_size
    return row_stride, col_stride


def lookup(ptrs, ids, output, start, end, chunk, *, global_rows=False):
    out_row_stride, out_col_stride = _resolve_output_strides(output, ids)
    if ids.numel() == 0:
        return
    init_device_properties_triton()
    ids = ids.contiguous()
    width = output.shape[-1]
    _lookup[(ids.numel(),)](
        ptrs,
        ids,
        output,
        start,
        end,
        out_row_stride,
        out_col_stride,
        global_rows,
        width,
        chunk,
        triton.next_power_of_2(width),
    )
