# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# mypy: disable-error-code="valid-type"
"""TileLang paged cache kernels for Ascend 950. All physical page indices use 64-bit arithmetic."""

import tilelang
import tilelang.ascend.language as T
from tilelang.ascend.language.kernel import get_thread_binding

from vllm_ascend.quantization.methods.kv_cache.nova_kv import SCALE_LANES


def build_write(pages, heads, groups, page, cs, ss, slot_dtype, index, tile):
    """SIMT scatter with independent slot validation, even in a contiguous prefill run."""
    code_layout = (cs, groups * page, page, 1)
    scale_layout = (ss, SCALE_LANES * page, page, 1)

    @tilelang.jit(target="ascend", execution_backend="tvm_ffi")
    def main(CODES, RMS, SLOTS, PLANE, SCALES):
        rows = T.dynamic("rows")
        CODES: T.Tensor((rows, heads, groups), "uint8")  # type: ignore[no-redef]
        RMS: T.Tensor((rows, heads), "float32")  # type: ignore[no-redef]
        SLOTS: T.Tensor((rows,), slot_dtype)  # type: ignore[no-redef]
        PLANE: T.StridedTensor((pages, heads, groups, page), code_layout, "uint8")  # type: ignore[no-redef]
        SCALES: T.StridedTensor((pages, heads, SCALE_LANES, page), scale_layout, "bfloat16")  # type: ignore[no-redef]

        with T.Kernel(T.ceildiv(rows, tile) * heads) as bx, T.SimtVF(threads=128):
            for g, token in T.Parallel(groups, tile):
                row = bx // heads * tile + token
                h = bx % heads
                if row < rows:
                    slot = T.Cast("int64", SLOTS[row])
                    if slot >= 0 and slot < pages * page:
                        block = slot // page
                        offset = T.Cast("int32", slot % page)
                        PLANE[block, h, g, offset] = CODES[row, h, g]
                        if g == 0:
                            SCALES[block, h, index, offset] = T.Cast("bfloat16", RMS[row, h])

    return main


def build_joint_write(pages, heads, groups, page, cs, ss, slot_dtype, length_dtype):
    """One SIMT block per token and local head handles both K and V."""
    rows = T.dynamic("rows")
    code_layout = (cs, groups * page, page, 1)
    scale_layout = (ss, SCALE_LANES * page, page, 1)

    @tilelang.jit(target="ascend", execution_backend="tvm_ffi")
    def main(
        CODES: T.Tensor((rows, 2 * heads, groups), "uint8"),
        RMS: T.Tensor((rows, 2 * heads), "float32"),
        SLOTS: T.Tensor((rows,), slot_dtype),
        LENGTHS: T.Tensor((rows,), length_dtype),
        K: T.StridedTensor((pages, heads, groups, page), code_layout, "uint8"),
        V: T.StridedTensor((pages, heads, groups, page), code_layout, "uint8"),
        SCALES: T.StridedTensor((pages, heads, SCALE_LANES, page), scale_layout, "bfloat16"),
        STARTS: T.Tensor((rows,), "int32"),
        ENDS: T.Tensor((rows,), "int32"),
    ):
        with T.Kernel(rows * heads) as bx, T.SimtVF(threads=128):
            for g in T.Parallel(groups):
                row = bx // heads
                h = bx % heads
                slot = T.Cast("int64", SLOTS[row])
                valid = slot >= 0 and slot < pages * page
                if g == 0 and h == 0:
                    STARTS[row] = 0
                    ENDS[row] = T.if_then_else(valid, T.max(T.Cast("int32", LENGTHS[row]), 0), 0)
                if valid:
                    block = slot // page
                    offset = T.Cast("int32", slot % page)
                    K[block, h, g, offset] = CODES[row, h, g]
                    V[block, h, g, offset] = CODES[row, heads + h, g]
                    if g == 0:
                        SCALES[block, h, 0, offset] = T.Cast("bfloat16", RMS[row, h])
                        SCALES[block, h, 1, offset] = T.Cast("bfloat16", RMS[row, heads + h])

    return main


def build_read(pages, heads, groups, page, cs, ss, table_dtype, index, first):
    """Gather arbitrary intervals directly, including unaligned starts and mixed-length tails."""
    code_layout = (cs, groups * page, page, 1)
    scale_layout = (ss, SCALE_LANES * page, page, 1)

    @tilelang.jit(target="ascend", execution_backend="tvm_ffi")
    def main(PLANE, SCALES, TABLE, CENTERS, OUT):
        rows, blocks = T.dynamic("rows blocks")
        PLANE: T.StridedTensor((pages, heads, groups, page), code_layout, "uint8")  # type: ignore[no-redef]
        SCALES: T.StridedTensor((pages, heads, SCALE_LANES, page), scale_layout, "bfloat16")  # type: ignore[no-redef]
        TABLE: T.Tensor((blocks,), table_dtype)  # type: ignore[no-redef]
        CENTERS: T.Tensor((heads * groups * 256 * 4,), "float16")  # type: ignore[no-redef]
        OUT: T.Tensor((rows, heads, groups * 4), "bfloat16")  # type: ignore[no-redef]

        with T.Kernel(rows * heads) as bx, T.SimtVF(threads=128):
            for d in T.Parallel(groups * 4):
                row = bx // heads
                h = bx % heads
                pos = first + row
                block = T.Cast("int64", TABLE[pos // page])
                code = T.Cast("int32", PLANE[block, h, d // 4, pos % page])
                scale = T.Cast("float32", SCALES[block, h, index, pos % page])
                loc = ((h * groups + d // 4) * 256 + code) * 4 + d % 4
                OUT[row, h, d] = T.Cast("bfloat16", T.Cast("float32", CENTERS[loc]) * scale)

    return main


def build_history(pages, heads, groups, page, cs, ss, table_dtype, index, first):
    """Stage 16 FP16 codebooks and 128 codes per group, then gather into TND output.

    A 128-aligned interval fits each tile within one real physical page. Even a
    partial final tile can load a full tile from that page, but only live rows
    participate in the arithmetic and stores.
    """
    code_layout = (cs, groups * page, page, 1)
    scale_layout = (ss, SCALE_LANES * page, page, 1)
    tokens, chunk = 128, 16
    chunks = groups // chunk
    lut_size = chunk * 256 * 4

    @tilelang.jit(target="ascend", execution_backend="tvm_ffi")
    def main(PLANE, SCALES, TABLE, CENTERS, OUT):
        rows, blocks = T.dynamic("rows blocks")
        PLANE: T.StridedTensor((pages, heads, groups, page), code_layout, "uint8")  # type: ignore[no-redef]
        SCALES: T.StridedTensor((pages, heads, SCALE_LANES, page), scale_layout, "bfloat16")  # type: ignore[no-redef]
        TABLE: T.Tensor((blocks,), table_dtype)  # type: ignore[no-redef]
        CENTERS: T.Tensor((heads * groups * 256 * 4,), "float16")  # type: ignore[no-redef]
        OUT: T.Tensor((rows, heads, groups * 4), "bfloat16")  # type: ignore[no-redef]

        with T.Kernel(T.ceildiv(rows, tokens) * heads * chunks) as bx:
            row = bx // (heads * chunks) * tokens
            h = bx // chunks % heads
            group = bx % chunks * chunk
            pos = first + row
            block = T.Cast("int64", TABLE[pos // page])
            offset = pos % page
            base = (h * groups + group) * 256 * 4
            lut = T.alloc_shared((lut_size,), "float16")
            codes = T.alloc_shared((chunk, tokens), "uint8")
            scales = T.alloc_shared((tokens,), "bfloat16")
            T.copy(CENTERS[base : base + lut_size], lut)
            T.copy(PLANE[block, h, group : group + chunk, offset : offset + tokens], codes)
            T.copy(SCALES[block, h, index, offset : offset + tokens], scales)
            with T.SimtVF(threads=128):
                tid = get_thread_binding(0)
                d = tid % (chunk * 4)
                for pair in T.serial(tokens // 2):
                    token = pair * 2 + tid // (chunk * 4)
                    if row + token < rows:
                        code = T.Cast("int32", codes[d // 4, token])
                        loc = (d // 4 * 256 + code) * 4 + d % 4
                        value = T.Cast("float32", lut[loc]) * T.Cast("float32", scales[token])
                        OUT[row + token, h, group * 4 + d] = T.Cast("bfloat16", value)

    return main
