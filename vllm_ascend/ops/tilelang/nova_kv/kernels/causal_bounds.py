# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# mypy: disable-error-code="valid-type"
"""Ascend 950 SIMT verification bounds. Imported by the worker's TileLang JIT."""

import tilelang
import tilelang.ascend.language as T


def build_bounds(width, length_dtype, slot_dtype, slot_capacity):
    """Give each query its own causal end even if all candidates were already written."""
    threads = 128
    requests, rows = T.dynamic("requests rows")

    @tilelang.jit(target="ascend", execution_backend="tvm_ffi")
    def main(
        LENGTHS: T.Tensor((requests,), length_dtype),
        SLOTS: T.Tensor((rows,), slot_dtype),
        STARTS: T.Tensor((rows,), "int32"),
        ENDS: T.Tensor((rows,), "int32"),
    ):
        with T.Kernel(T.ceildiv(rows, threads)) as bx, T.SimtVF(threads=threads):
            for lane in T.Parallel(threads):
                row = bx * threads + lane
                if row < rows:
                    end = T.Cast("int32", LENGTHS[row // width]) - (width - 1 - row % width)
                    STARTS[row] = 0
                    slot = T.Cast("int64", SLOTS[row])
                    valid = slot >= 0 and slot < slot_capacity
                    ENDS[row] = T.if_then_else(valid, T.max(end, 0), 0)

    return main
