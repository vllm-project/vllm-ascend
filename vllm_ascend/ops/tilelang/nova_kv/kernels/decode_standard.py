# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# mypy: disable-error-code="valid-type"
"""Ascend 950 TileLang factories. Imported only on the selected NPU worker."""

import tilelang
import tilelang.ascend.language as T
from tilelang.ascend.language import simd as S
from tilelang.layout import make_ascend_compact_nz_layout

from vllm_ascend.quantization.methods.kv_cache.nova_kv import SCALE_LANES


def build_prepare(batch_heads, groups, block_q):
    """Pad a variable number of grouped queries to one Cube tile."""

    @tilelang.jit(target="ascend", execution_backend="tvm_ffi")
    def main(
        Q: T.Tensor((batch_heads, groups, 256), "float32"),
        MEAN: T.Tensor((batch_heads, groups), "float32"),
        PADDED: T.Tensor((batch_heads, block_q, 256), "float16"),
        PADDED_MEAN: T.Tensor((batch_heads, block_q), "float32"),
    ):
        with T.Kernel(batch_heads) as bh, T.SimtVF(threads=128):
            for g, d in T.Parallel(block_q, 256):
                PADDED[bh, g, d] = T.if_then_else(g < groups, T.Cast("float16", Q[bh, g, d]), 0.0)
            for g in T.Parallel(block_q):
                PADDED_MEAN[bh, g] = T.if_then_else(g < groups, MEAN[bh, g], 0.0)

    return main


def build_merge(batch_heads, groups, splits, block_q):
    """Combine FP32 partials in their original logical order."""

    @tilelang.jit(target="ascend", execution_backend="tvm_ffi")
    def main(
        PARTIAL: T.Tensor((batch_heads, splits, block_q, 256), "float32"),
        LSE: T.Tensor((batch_heads, splits, block_q), "float32"),
        OUT: T.Tensor((batch_heads, groups, 256), "float32"),
        OUT_LSE: T.Tensor((batch_heads, groups), "float32"),
    ):
        with T.Kernel(batch_heads * groups) as bx:
            bh = bx // groups
            group = bx % groups
            with T.SimtVF(threads=128):
                for d in T.Parallel(256):
                    peak = T.alloc_var("float32", init=-1.0e30)
                    for s in T.serial(splits):
                        peak = T.max(peak, LSE[bh, s, group])
                    denominator = T.alloc_var("float32", init=0.0)
                    numerator = T.alloc_var("float32", init=0.0)
                    for s in T.serial(splits):
                        weight = T.exp(LSE[bh, s, group] - peak)
                        denominator += weight
                        numerator += weight * PARTIAL[bh, s, group, d]
                    OUT[bh, group, d] = numerator / T.max(denominator, 1.0e-30)
                    if d == 0:
                        OUT_LSE[bh, group] = T.if_then_else(
                            denominator > 0, peak + T.log(denominator), -T.infinity("float32")
                        )

    return main


def build_attention(
    batch,
    heads,
    pages,
    page_tokens,
    page_stride,
    scale_stride,
    table_rows,
    table_width,
    width,
    row_offset,
    splits,
    split_tokens,
    softmax_scale,
    block_q,
):
    """Split the visible prefix into independent work items across 32 cores."""
    num_blocks = 32
    dim = 256
    block_kv = 128
    rows = block_q // 2
    kv_columns = dim // 2
    dtype = "float16"
    book_elements = heads * 65536 * 2
    value_elements = 32768

    @T.macro
    def unpack_vq(idx, lut, scale_data, plane, bounds, tile_start, dst):
        with T.SimdVF():
            # Reconstruct directly in NZ order to avoid an ND transpose.
            decode_full = S.pset(32, "PAT_ALL")
            decode_half = S.pset(16, "PAT_ALL")
            token_positions = S.vci(T.int16(0), "int16")
            relative_start = T.max(0, T.min(block_kv, bounds[0] - tile_start))
            relative_end = T.max(0, T.min(block_kv, bounds[8] - tile_start))
            valid_tokens = S.pand(
                S.vcmps(token_positions, T.Cast("int16", relative_start), decode_half, op="ge"),
                S.vcmps(token_positions, T.Cast("int16", relative_end), decode_half, op="lt"),
                decode_half,
            )
            nz_ptr = S.make_ubuf_ptr(T.access_ptr(dst[0, 0], "w", kv_columns + 1, block_kv), dtype)
            rho_values = S.vld(scale_data[plane, 0], "NORM")
            rho_even = S.vcvt(rho_values, "float32", decode_half, part=0)
            rho_odd = S.vcvt(rho_values, "float32", decode_half, part=1)
            for component_group in range(32):
                code_vector = S.vunpack(S.vld(idx[component_group, 0], "NORM"), part=0)
                for component in range(4):
                    indices = S.vadds(
                        S.vshl(code_vector, S.vdup(T.int16(2), "int16"), decode_half),
                        T.uint16(component_group * 1024 + component),
                        decode_half,
                    )
                    lookup = S.vgather2(lut[0], indices, decode_half)
                    key_even = S.vmul(S.vcvt(lookup, "float32", decode_half, part=0), rho_even, decode_full)
                    key_odd = S.vmul(S.vcvt(lookup, "float32", decode_half, part=1), rho_odd, decode_full)
                    packed_key = S.vor(  # codespell:ignore vor
                        T.reinterpret(S.vcvt(key_even, dtype, decode_full, sat=False, part=0), "uint16x128"),
                        T.reinterpret(S.vcvt(key_odd, dtype, decode_full, sat=False, part=1), "uint16x128"),
                        decode_half,
                    )
                    key = T.reinterpret(packed_key, "float16x128")
                    key = S.vsel(key, S.vdup(T.float16(0), dtype), valid_tokens)
                    nz_ptr = S.vsstb(
                        key,
                        nz_ptr,
                        T.int32(((kv_columns + 1) << 16) | 1),
                        decode_half,
                        update=True,
                    )

    @T.macro
    def update_softmax(x, x1, r, maximum, denominator, alpha, softmax_full, softmax_one, softmax_half):
        old_max = S.vld(maximum[r], "BRC_B32")
        new_max = S.vmax(S.vdupv(S.vcmax(S.vmax(x, x1, softmax_full), softmax_full)), old_max, softmax_full)
        rescale = S.vexpdif(old_max, new_max, softmax_full)
        exponential = S.vexpdif(x, new_max, softmax_full)
        exponential1 = S.vexpdif(x1, new_max, softmax_full)
        zero = S.vdup(T.float32(0), "float32")
        exponential = S.vsel(
            exponential,
            zero,
            S.vcmps(x, T.float32(-1.0e29), softmax_full, op="gt"),
        )
        exponential1 = S.vsel(
            exponential1,
            zero,
            S.vcmps(x1, T.float32(-1.0e29), softmax_full, op="gt"),
        )
        total = S.vadd(
            S.vmul(S.vld(denominator[r], "BRC_B32"), rescale, softmax_full),
            S.vdupv(S.vcadd(S.vadd(exponential, exponential1, softmax_full), softmax_full)),
            softmax_full,
        )
        S.vsts(maximum[r], new_max, softmax_one, "ONEPT_B32")
        S.vsts(alpha[r], rescale, softmax_one, "ONEPT_B32")
        S.vsts(denominator[r], total, softmax_one, "ONEPT_B32")
        half_probability = S.vor(  # codespell:ignore vor
            T.reinterpret(S.vcvt(exponential, dtype, softmax_full, sat=False, part=0), "uint16x128"),
            T.reinterpret(S.vcvt(exponential1, dtype, softmax_full, sat=False, part=1), "uint16x128"),
            softmax_half,
        )
        return T.reinterpret(half_probability, "float16x128")

    @tilelang.jit(
        target="ascend",
        execution_backend="tvm_ffi",
        pass_configs={tilelang.PassConfigKey.TL_DISABLE_SHARED_MEMORY_REUSE: True},
    )
    def main(
        Q: T.Tensor((batch * heads, block_q, dim), dtype),
        MEAN: T.Tensor((batch * heads, block_q), "float32"),
        KC: T.StridedTensor((pages, heads, 64, page_tokens), (page_stride, 64 * page_tokens, page_tokens, 1), "uint8"),
        VC: T.StridedTensor((pages, heads, 64, page_tokens), (page_stride, 64 * page_tokens, page_tokens, 1), "uint8"),
        SC: T.StridedTensor(
            (pages, heads, SCALE_LANES, page_tokens),
            (scale_stride, SCALE_LANES * page_tokens, page_tokens, 1),
            "bfloat16",
        ),
        BOOK: T.Tensor((book_elements,), dtype),
        TABLE: T.Tensor((table_rows, table_width), "int32"),
        STARTS: T.Tensor((batch,), "int32"),
        ENDS: T.Tensor((batch,), "int32"),
        OUT: T.Tensor((batch * heads, splits, block_q, dim), "float32"),
        LSE: T.Tensor((batch * heads * splits * block_q,), "float32"),
    ):
        with T.MixedKernel(num_blocks) as (bx, sid):
            # D128 subproducts share L0B; each AIV owns half the codebook channels.
            q_l1 = T.alloc_l1((block_q, dim), dtype)
            k_l1 = T.alloc_l1((dim, block_kv), dtype)
            v_l1 = T.alloc_l1((dim, block_kv), dtype)
            p_l1 = T.alloc_l1((block_q, block_kv), dtype)
            q_l0 = T.alloc_l0a((block_q, kv_columns), dtype)
            k_l0 = T.alloc_l0b((block_kv, kv_columns), dtype)
            p_l0 = T.alloc_l0a((block_q, block_kv), dtype)
            qk_l0 = T.alloc_l0c((block_q, block_kv), "float32")
            pv_l0 = T.alloc_l0c((block_q, kv_columns), "float32")
            book_ub = T.alloc_shared((32 * 256 * 4,), dtype)
            vbook_ub = T.alloc_shared((value_elements,), dtype)
            codes_ub = T.alloc_shared((33, block_kv), "uint8")
            values_ub = T.alloc_shared((33, block_kv), "uint8")
            scales_ub = T.alloc_shared((SCALE_LANES, block_kv), "bfloat16")
            bounds_ub = T.alloc_shared((16,), "int32")
            k_ub = T.alloc_shared((kv_columns + 1, block_kv), dtype)
            T.annotate_layout({k_ub: make_ascend_compact_nz_layout(k_ub)})
            score = T.alloc_shared((rows, block_kv), "float32")
            prob_half = T.alloc_shared((rows + 1, block_kv), dtype)
            T.annotate_layout({prob_half: make_ascend_compact_nz_layout(prob_half)})
            output = T.alloc_shared((rows, dim), "float32")
            subtotal = T.alloc_shared((rows, dim), "float32")
            maximum = T.alloc_shared((rows,), "float32")
            denominator = T.alloc_shared((rows,), "float32")
            alpha = T.alloc_shared((rows,), "float32")
            final_lse = T.alloc_shared((rows,), "float32")

            for task in T.Persistent([batch * heads * splits], num_blocks, bx):
                bh = task // splits
                split = task % splits
                row = bh // heads
                request = (row_offset + row) // width
                head = bh % heads
                split_start = split * split_tokens
                stop_tile = T.ceildiv(
                    T.max(0, T.min(split_tokens, ENDS[row] - split_start)),
                    block_kv,
                )
                # Empty intervals can start inside a tile. Skip all reads even in that case.
                first_tile = T.min(stop_tile, T.max(0, STARTS[row] - split_start) // block_kv)
                tile_count = T.if_then_else(STARTS[row] < ENDS[row], stop_tile - first_tile, 0)
                if tile_count > 0:
                    T.copy(Q[bh, 0:block_q, 0:dim], q_l1)
                    T.copy(BOOK[head * 65536 + sid * 32768 : head * 65536 + (sid + 1) * 32768], book_ub)
                    voff = (heads + head) * 65536 + sid * 32768
                    T.copy(BOOK[voff : voff + 32768], vbook_ub)
                    T.copy(STARTS[row : row + 1], bounds_ub[0:1])
                    T.copy(ENDS[row : row + 1], bounds_ub[8:9])
                with T.SimtVF(threads=128):
                    for r, d in T.Parallel(rows, dim):
                        output[r, d] = 0.0
                    for r in T.Parallel(rows):
                        maximum[r] = -1.0e30
                        denominator[r] = 0.0

                for tile in T.serial(tile_count):
                    tile_start = split_start + (first_tile + tile) * block_kv
                    page = T.Cast("int64", TABLE[request, T.min(tile_start // page_tokens, table_width - 1)])
                    offset = tile_start % page_tokens
                    T.copy(
                        KC[page, head, sid * 32 : (sid + 1) * 32, offset : offset + block_kv],
                        codes_ub[0:32, 0:block_kv],
                    )
                    T.copy(
                        VC[page, head, sid * 32 : (sid + 1) * 32, offset : offset + block_kv],
                        values_ub[0:32, 0:block_kv],
                    )
                    T.copy(SC[page, head, 0:SCALE_LANES, offset : offset + block_kv], scales_ub)
                    # Both books remain resident. Reuse one NZ tile for the two transfers to L1.
                    unpack_vq(codes_ub, book_ub, scales_ub, 0, bounds_ub, tile_start, k_ub)
                    T.dual_copy(k_ub[0:kv_columns, 0:block_kv], k_l1)
                    unpack_vq(values_ub, vbook_ub, scales_ub, 1, bounds_ub, tile_start, k_ub)
                    T.dual_copy(k_ub[0:kv_columns, 0:block_kv], v_l1)
                    for key_channel in T.serial(2):
                        T.copy(q_l1[0:block_q, key_channel * kv_columns : (key_channel + 1) * kv_columns], q_l0)
                        T.copy(
                            k_l1[key_channel * kv_columns : (key_channel + 1) * kv_columns, 0:block_kv],
                            k_l0,
                            transpose=True,
                        )
                        T.gemm(q_l0, k_l0, qk_l0, transpose_B=True, clear_accum=key_channel == 0)
                    T.dual_copy(qk_l0, score)
                    with T.SimtVF(threads=128):
                        for r, n in T.Parallel(rows, block_kv):
                            pos = tile_start + n
                            valid = (pos >= STARTS[row]) & (pos < ENDS[row])
                            score[r, n] = T.if_then_else(
                                valid, (score[r, n] + MEAN[bh, sid * rows + r]) * softmax_scale, -1.0e30
                            )
                    with T.SimdVF():
                        softmax_full = S.pset(32, "PAT_ALL")
                        softmax_one = S.pset(32, "PAT_VL1")
                        softmax_half = S.pset(16, "PAT_ALL")
                        probability_ptr = S.make_ubuf_ptr(T.access_ptr(prob_half[0, 0], "w", rows + 1, block_kv), dtype)
                        for r in range(rows):
                            x, x1 = S.vld2(score[r, 0], "DINTLV_B32")
                            probability_ptr = S.vsstb(
                                update_softmax(
                                    x,
                                    x1,
                                    r,
                                    maximum,
                                    denominator,
                                    alpha,
                                    softmax_full,
                                    softmax_one,
                                    softmax_half,
                                ),
                                probability_ptr,
                                T.int32(((rows + 1) << 16) | 1),
                                softmax_half,
                                update=True,
                            )
                    T.dual_copy(prob_half[0:rows, 0:block_kv], p_l1)
                    T.copy(p_l1, p_l0)
                    for value_channel in T.serial(2):
                        T.copy(v_l1[value_channel * kv_columns : (value_channel + 1) * kv_columns, 0:block_kv], k_l0)
                        T.gemm(p_l0, k_l0, pv_l0, transpose_B=True, clear_accum=True)
                        T.dual_copy(
                            pv_l0, subtotal[0:rows, value_channel * kv_columns : (value_channel + 1) * kv_columns]
                        )
                    with T.SimdVF():
                        accumulate_full = S.pset(32, "PAT_ALL")
                        for r in range(rows):
                            factor = S.vld(alpha[r], "BRC_B32")
                            for d in range(0, dim, 64):
                                update = S.vadd(
                                    S.vmul(S.vld(output[r, d], "NORM"), factor, accumulate_full),
                                    S.vld(subtotal[r, d], "NORM"),
                                    accumulate_full,
                                )
                                S.vsts(output[r, d], update, accumulate_full, "NORM_B32")
                with T.SimtVF(threads=128):
                    for r, d in T.Parallel(rows, dim):
                        output[r, d] = output[r, d] / T.max(denominator[r], 1.0e-30)
                    for r in T.Parallel(rows):
                        final_lse[r] = T.if_then_else(
                            denominator[r] > 0, maximum[r] + T.log(denominator[r]), -T.infinity("float32")
                        )
                T.dual_copy(output, OUT[bh, split, 0:block_q, 0:dim])
                T.dual_copy(final_lse, LSE[(bh * splits + split) * block_q : (bh * splits + split + 1) * block_q])

    return main
