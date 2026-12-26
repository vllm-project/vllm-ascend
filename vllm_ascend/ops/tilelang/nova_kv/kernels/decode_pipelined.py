# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# mypy: disable-error-code="valid-type"
"""Pipelined VVQ decode for single-token GQA3/GQA6 on Ascend 950.

Each AIV reconstructs 128 channels. Cube consumes both channel halves in
the generic kernel's order. Workers keep Q and both codebooks on chip
while streaming one fixed-size logical split each.
Input lengths, starts and page-table entries must be valid device indices.
"""

import tilelang
import tilelang.ascend.language as T
from tilelang.ascend.language import simd as S
from tilelang.layout import make_ascend_compact_nz_layout

from vllm_ascend.ops.tilelang.nova_kv.schedule import pipeline_rows
from vllm_ascend.quantization.methods.kv_cache.nova_kv import SCALE_LANES


def build_pipelined_decode(
    batch,
    heads,
    groups,
    pages,
    page_tokens,
    page_stride,
    scale_stride,
    table_width,
    splits,
    split_tokens,
    softmax_scale,
):
    """Fuse FP16 table lookup, query packing, online softmax and the previous PV update."""
    query_tile, num_blocks = 16, batch * heads * splits
    active_rows, query_stride = pipeline_rows(groups)
    cube_k = 128
    dim = 256
    block_q = query_tile
    block_kv = 128
    rows = block_q // 2
    kv_columns = 64
    dtype = "float16"
    # Separate FP16 byte planes for each component. Only the static tables change.
    lut_dtype = "float16"
    half_book = 32768
    book_elements = heads * 4 * half_book

    # Padding can contain nonfinite RMS. Clear invalid scales before multiplying
    # so that a zero softmax weight never meets a nonfinite value on Cube.
    @T.macro
    def masked_scale(scale, plane, bounds, tile_start, mask):
        ids = S.vci(T.int16(0), "int16")
        start = T.max(0, T.min(128, bounds[0] - tile_start))
        stop = T.max(0, T.min(128, bounds[8] - tile_start))
        valid = S.pand(
            S.vcmps(ids, T.Cast("int16", start), mask, op="ge"),
            S.vcmps(ids, T.Cast("int16", stop), mask, op="lt"),
            mask,
        )
        bits = T.reinterpret(S.vld(scale[plane, 0], "NORM"), "float16x128")
        return T.reinterpret(S.vsel(bits, S.vdup(T.float16(0), dtype), valid), "bfloat16x128")

    @T.macro
    def pack_fp16(a, b, fp32, fp16):
        return T.reinterpret(
            S.vor(  # codespell:ignore vor
                T.reinterpret(S.vcvt(a, dtype, fp32, sat=False, part=0), "uint16x128"),
                T.reinterpret(S.vcvt(b, dtype, fp32, sat=False, part=1), "uint16x128"),
                fp16,
            ),
            "float16x128",
        )

    @T.macro
    def reconstruct(data, even, odd, mask, full):
        x = T.reinterpret(data, "float16x128")
        a = S.vmul(S.vcvt(x, "float32", mask, part=0), even, full)
        b = S.vmul(S.vcvt(x, "float32", mask, part=1), odd, full)
        return pack_fp16(a, b, full, mask)

    # A byte selects a four-component codeword. Read the two byte planes
    # separately. The extra index row makes the final 256-byte SIMD load
    # safe. Only the first 128 codes in each load belong to this group.
    @T.macro
    def unpack_vq(idx, lut, dst, segment, scale, plane, bounds, tile_start):
        with T.SimdVF():
            mask = S.pset(16, "PAT_ALL")
            full = S.pset(32, "PAT_ALL")
            rho = masked_scale(scale, plane, bounds, tile_start, mask)
            even = S.vcvt(rho, "float32", mask, part=0)
            odd = S.vcvt(rho, "float32", mask, part=1)
            out0 = S.make_ubuf_ptr(T.access_ptr(dst[0, 0], "w", kv_columns + 1, 128), dtype)
            for g in T.unroll(16, unroll_factor=4):
                codes = S.vld(idx[g + segment * 16, 0], "NORM")
                for comp in T.unroll(4, explicit=True):
                    base = (g + segment * 16) * 1024 + comp * 256
                    lo = T.reinterpret(S.vld(lut[base], "NORM"), "uint8x256")
                    hi = T.reinterpret(S.vld(lut[base + 128], "NORM"), "uint8x256")
                    u, _ = S.vintlv(S.vselr(lo, codes), S.vselr(hi, codes))
                    out0 = S.vsstb(
                        reconstruct(u, even, odd, mask, full),
                        out0,
                        T.int32(((kv_columns + 1) << 16) | 1),
                        mask,
                        update=True,
                    )

    @T.macro
    def logits(score, bias, start, stop, offset, fp32, invalid):
        shifted = S.vadd(score, bias, fp32)
        scaled = S.vmuls(shifted, softmax_scale, fp32)
        return S.vsel(
            scaled,
            invalid,
            S.pand(
                S.vcmps(offset, start, fp32, op="ge"),
                S.vcmps(offset, stop, fp32, op="lt"),
                fp32,
            ),
        )

    # Shift the PV update by one iteration. PV[t-1] has the same exponent
    # reference as the incoming numerator. Rescale their sum only once, with
    # the new maximum. The drain below consumes the very last PV separately.
    @T.macro
    def softmax128(score, prob, mean, bounds, tile_start, maximum, denominator, output, subtotal):
        with T.SimdVF():
            fp32 = S.pset(32, "PAT_ALL")
            fp16 = S.pset(16, "PAT_ALL")
            one = S.pset(32, "PAT_VL1")
            p0 = S.make_ubuf_ptr(T.access_ptr(prob[0, 0], "w", rows + 1, 128), dtype)
            start = bounds[0] - tile_start
            stop = bounds[8] - tile_start
            ids = S.vshl(S.vci(T.int32(0), "int32"), S.vdup(T.int32(1), "int32"), fp32)
            odd = S.vadds(ids, T.int32(1), fp32)
            neg_inf = S.vdup(-T.infinity("float32"), "float32")
            for r in range(active_rows):
                m = S.vld(mean[r], "BRC_B32")
                a, b = S.vld2(score[r, 0], "DINTLV_B32")
                x0 = logits(a, m, start, stop, ids, fp32, neg_inf)
                x1 = logits(b, m, start, stop, odd, fp32, neg_inf)
                old = S.vld(maximum[r], "BRC_B32")
                peak = S.vmax(x0, x1, fp32)
                top = S.vmax(S.vdupv(S.vcmax(peak, fp32)), old, fp32)
                factor = S.vexpdif(old, top, fp32)
                e0 = S.vexpdif(x0, top, fp32)
                e1 = S.vexpdif(x1, top, fp32)
                z = S.vadd(e0, e1, fp32)
                new_sum = S.vadd(
                    S.vmul(factor, S.vld(denominator[r], "BRC_B32"), fp32), S.vdupv(S.vcadd(z, fp32)), fp32
                )
                S.vsts(maximum[r], top, one, "ONEPT_B32")
                S.vsts(denominator[r], new_sum, one, "ONEPT_B32")
                for col_step in T.unroll(4, explicit=True):
                    old_vec = S.vadd(
                        S.vld(output[r, col_step * 64], "NORM"), S.vld(subtotal[r, col_step * 64], "NORM"), fp32
                    )
                    S.vsts(output[r, col_step * 64], S.vmul(old_vec, factor, fp32), fp32, "NORM_B32")
                p0 = S.vsstb(
                    pack_fp16(e0, e1, fp32, fp16),
                    p0,
                    T.int32(((rows + 1) << 16) | 1),
                    fp16,
                    update=True,
                )

            for r in range(active_rows, rows):
                p0 = S.vsstb(S.vdup(T.float16(0), dtype), p0, T.int32(((rows + 1) << 16) | 1), fp16, update=True)

    @tilelang.jit(
        target="ascend",
        execution_backend="tvm_ffi",
        pass_configs={
            tilelang.PassConfigKey.TL_DISABLE_SHARED_MEMORY_REUSE: True,
            tilelang.PassConfigKey.TL_ENABLE_AUTO_SCHEDULE: False,
        },
    )
    def main(
        Q: T.Tensor((batch * heads, groups, dim), "float32"),
        MEAN: T.Tensor((batch * heads, groups), "float32"),
        KC: T.StridedTensor((pages, heads, 64, page_tokens), (page_stride, 64 * page_tokens, page_tokens, 1), "uint8"),
        VC: T.StridedTensor((pages, heads, 64, page_tokens), (page_stride, 64 * page_tokens, page_tokens, 1), "uint8"),
        SC: T.StridedTensor(
            (pages, heads, SCALE_LANES, page_tokens),
            (scale_stride, SCALE_LANES * page_tokens, page_tokens, 1),
            "bfloat16",
        ),
        BOOK: T.Tensor((book_elements,), lut_dtype),
        TABLE: T.Tensor((batch, table_width), "int32"),
        STARTS: T.Tensor((batch,), "int32"),
        ENDS: T.Tensor((batch,), "int32"),
        OUT: T.Tensor((batch * heads, splits, block_q, dim), "float32"),
        LSE: T.Tensor((batch * heads * splits * block_q,), "float32"),
    ):
        with T.Kernel(num_blocks) as bx:
            q_l1 = T.alloc_l1((block_q, dim), dtype)
            k_l1 = T.alloc_l1((dim, block_kv), dtype)
            v_l1 = T.alloc_l1((dim, block_kv), dtype)
            p_l1 = T.alloc_l1((block_q, block_kv), dtype)
            q0_l0 = T.alloc_l0a((block_q, cube_k), dtype)
            q1_l0 = T.alloc_l0a((block_q, cube_k), dtype)
            p0_l0 = T.alloc_l0a((block_q, cube_k), dtype)
            b0_l0 = T.alloc_l0b((block_kv, cube_k), dtype)
            b1_l0 = T.alloc_l0b((block_kv, cube_k), dtype)
            qk_l0 = T.alloc_l0c((block_q, block_kv), "float32")
            pv_l0 = T.alloc_l0c((block_q, cube_k), "float32")
            book_ub = T.alloc_shared((half_book,), lut_dtype)
            vbook_ub = T.alloc_shared((half_book,), lut_dtype)
            codes_ub = T.alloc_shared((33, block_kv), "uint8")
            values_ub = T.alloc_shared((33, block_kv), "uint8")
            scales_ub = T.alloc_shared((SCALE_LANES, block_kv), "bfloat16")
            bounds_ub = T.alloc_shared((16,), "int32")
            query_mean_ub = T.alloc_shared((rows,), "float32")
            buf0 = T.alloc_shared((kv_columns + 1, block_kv), dtype)
            T.annotate_layout({buf0: make_ascend_compact_nz_layout(buf0)})
            buf1 = T.alloc_shared((kv_columns + 1, block_kv), dtype)
            T.annotate_layout({buf1: make_ascend_compact_nz_layout(buf1)})
            score = T.alloc_shared((rows, block_kv), "float32")
            query_half = T.alloc_shared((rows + 1, dim), dtype)
            T.annotate_layout({query_half: make_ascend_compact_nz_layout(query_half)})
            prob_half = T.alloc_shared((rows + 1, block_kv), dtype)
            T.annotate_layout({prob_half: make_ascend_compact_nz_layout(prob_half)})
            output = T.alloc_shared((rows, dim), "float32")
            subtotal = T.alloc_shared((rows, dim), "float32")
            maximum = T.alloc_shared((64,), "float32")
            denominator = T.alloc_shared((64,), "float32")
            final_lse = T.alloc_shared((64,), "float32")

            # Only the assignment to cores depends on occupancy. Split boundaries
            # and the order used by the FP32 merge agree with the generic path.
            bh = bx % (batch * heads)
            # Spread consecutive early splits over different worker groups.
            # The skew is a permutation for every split count, including
            # non-powers of two. Merge reads the original logical indices.
            split = (bx // (batch * heads) + bh * splits // (batch * heads)) % splits
            request = bh // heads
            head = bh % heads
            # A zero-length graph row can have no valid block table entries.
            begin = T.max(0, STARTS[request])
            split_base = split * (split_tokens // block_kv)
            first = T.max(split_base, begin // block_kv)
            last = T.min(split_base + split_tokens // block_kv, T.ceildiv(T.max(0, ENDS[request]), block_kv))
            tile_count = T.if_then_else(begin < ENDS[request], T.max(0, last - first), 0)
            # Producer/consumer flags use id and id+16 for the two vector cores.
            # Vector -> Cube: Q=6, K=0, V=2, weights=3.
            # Cube -> Vector: logits=1, weighted values=4.
            with T.Cube():
                if tile_count > 0:
                    T.ascend_cross_core_wait_flag(4, "PIPE_MTE1", 6)
                    T.ascend_cross_core_wait_flag(4, "PIPE_MTE1", 22)
                    T.copy(q_l1[0:block_q, 0:128], q0_l0)
                    T.copy(q_l1[0:block_q, 128:256], q1_l0)
                    for tile in T.serial(tile_count):
                        T.ascend_cross_core_wait_flag(4, "PIPE_MTE1", 0)
                        T.ascend_cross_core_wait_flag(4, "PIPE_MTE1", 16)
                        T.copy(k_l1[0:128, 0:block_kv], b0_l0, transpose=True)
                        T.ascend_set_flag("MTE1_M", 0)
                        T.copy(k_l1[128:256, 0:block_kv], b1_l0, transpose=True)
                        T.ascend_set_flag("MTE1_M", 1)
                        T.ascend_wait_flag("MTE1_M", 0)
                        T.gemm(q0_l0, b0_l0, qk_l0, transpose_B=True, clear_accum=True)
                        T.ascend_set_flag("M_MTE1", 0)
                        T.ascend_wait_flag("MTE1_M", 1)
                        T.gemm(q1_l0, b1_l0, qk_l0, transpose_B=True, clear_accum=False)
                        T.ascend_set_flag("M_FIX", 0)
                        T.ascend_wait_flag("M_FIX", 0)
                        T.dual_copy(qk_l0, score)
                        T.ascend_cross_core_set_flag(4, "PIPE_FIX", 1)
                        T.ascend_cross_core_set_flag(4, "PIPE_FIX", 17)
                        T.ascend_set_flag("M_MTE1", 1)
                        T.ascend_cross_core_wait_flag(4, "PIPE_MTE1", 2)
                        T.ascend_cross_core_wait_flag(4, "PIPE_MTE1", 18)
                        T.ascend_wait_flag("M_MTE1", 0)
                        T.copy(v_l1[0:128, 0:block_kv], b0_l0)
                        T.ascend_wait_flag("M_MTE1", 1)
                        T.copy(v_l1[128:256, 0:block_kv], b1_l0)
                        T.ascend_cross_core_wait_flag(4, "PIPE_MTE1", 3)
                        T.ascend_cross_core_wait_flag(4, "PIPE_MTE1", 19)
                        T.copy(p_l1[0:block_q, 0:block_kv], p0_l0)
                        T.ascend_set_flag("MTE1_M", 0)
                        T.ascend_wait_flag("MTE1_M", 0)
                        T.gemm(p0_l0, b0_l0, pv_l0, transpose_B=True, clear_accum=True)
                        T.ascend_set_flag("M_FIX", 0)
                        T.ascend_wait_flag("M_FIX", 0)
                        T.dual_copy(pv_l0, subtotal[0:rows, 0:128])
                        T.ascend_set_flag("FIX_M", 0)
                        T.ascend_wait_flag("FIX_M", 0)
                        T.gemm(p0_l0, b1_l0, pv_l0, transpose_B=True, clear_accum=True)
                        T.ascend_set_flag("M_FIX", 0)
                        T.ascend_wait_flag("M_FIX", 0)
                        T.dual_copy(pv_l0, subtotal[0:rows, 128:256])
                        T.ascend_cross_core_set_flag(4, "PIPE_FIX", 4)
                        T.ascend_cross_core_set_flag(4, "PIPE_FIX", 20)
                        T.ascend_set_flag("M_MTE1", 1)
                        T.ascend_wait_flag("M_MTE1", 1)

            # Use subtotal for the initial FP32 query before its first PV write.
            # MTE2 loads the books while vector instructions pad and convert Q.
            with T.Vector() as sid:
                if tile_count > 0:
                    q_begin = sid * query_stride
                    T.copy(Q[bh, q_begin : q_begin + active_rows, 0:dim], subtotal[0:active_rows, 0:dim])
                    T.ascend_set_flag("MTE2_V", 3)
                    koff = (head * 2 + sid) * half_book
                    T.copy(BOOK[koff : koff + half_book], book_ub)
                    voff = heads * 2 * half_book + koff
                    T.copy(STARTS[request : request + 1], bounds_ub[0:1])
                    T.copy(ENDS[request : request + 1], bounds_ub[8:9])
                    T.copy(MEAN[bh, q_begin : q_begin + active_rows], query_mean_ub[0:active_rows])
                    T.copy(BOOK[voff : voff + half_book], vbook_ub)
                    T.ascend_set_flag("MTE2_V", 2)
                    T.ascend_wait_flag("MTE2_V", 3)
                    with T.SimdVF():
                        f = S.pset(32, "PAT_ALL")
                        hmask = S.pset(16, "PAT_ALL")
                        for c in T.unroll(2, explicit=True):
                            dstq = S.make_ubuf_ptr(T.access_ptr(query_half[0, c * 128], "w", rows + 1, 128), dtype)
                            for g in range(active_rows):
                                qa, qb = S.vld2(subtotal[g, c * 128], "DINTLV_B32")
                                data = pack_fp16(qa, qb, f, hmask)
                                dstq = S.vsstb(data, dstq, T.int32(((rows + 1) << 16) | 1), hmask, update=True)
                            for g in range(active_rows, rows):
                                dstq = S.vsstb(
                                    S.vdup(T.float16(0), dtype),
                                    dstq,
                                    T.int32(((rows + 1) << 16) | 1),
                                    hmask,
                                    update=True,
                                )
                    T.ascend_set_flag("V_MTE3", 4)
                    T.ascend_wait_flag("V_MTE3", 4)
                    T.dual_copy(query_half[0:rows, 0:dim], q_l1)
                    T.ascend_cross_core_set_flag(4, "PIPE_MTE3", 6)
                    T.ascend_wait_flag("MTE2_V", 2)
                    tile_start = first * block_kv
                    page_id = T.Cast("int64", TABLE[request, T.min(tile_start // page_tokens, table_width - 1)])
                    p_offset = tile_start % page_tokens
                    T.copy(
                        KC[page_id, head, sid * 32 : (sid + 1) * 32, p_offset : p_offset + 128],
                        codes_ub[0:32, 0:block_kv],
                    )
                    T.copy(
                        VC[page_id, head, sid * 32 : (sid + 1) * 32, p_offset : p_offset + 128],
                        values_ub[0:32, 0:block_kv],
                    )
                    T.copy(SC[page_id, head, 0:SCALE_LANES, p_offset : p_offset + 128], scales_ub)
                    T.ascend_set_flag("MTE2_V", 0)
                    with T.SimdVF():
                        init_full = S.pset(32, "PAT_ALL")
                        init_zero = S.vdup(T.float32(0), "float32")
                        for row in range(rows):
                            for col in range(0, dim, 64):
                                S.vsts(output[row, col], init_zero, init_full, "NORM_B32")
                                S.vsts(subtotal[row, col], init_zero, init_full, "NORM_B32")
                        S.vsts(maximum[0], S.vdup(T.float32(-1.0e30), "float32"), init_full, "NORM_B32")
                        S.vsts(denominator[0], init_zero, init_full, "NORM_B32")

                    T.ascend_wait_flag("MTE2_V", 0)
                    unpack_vq(codes_ub, book_ub, buf0, 0, scales_ub, 0, bounds_ub, tile_start)
                    T.ascend_set_flag("V_MTE3", 0)
                    T.ascend_wait_flag("V_MTE3", 0)
                    T.copy(buf0[0:kv_columns, 0:block_kv], k_l1[sid * 128 : sid * 128 + 64, 0:block_kv])
                    T.ascend_set_flag("MTE3_V", 1)
                    unpack_vq(codes_ub, book_ub, buf1, 1, scales_ub, 0, bounds_ub, tile_start)
                    T.ascend_set_flag("V_MTE3", 0)
                    T.ascend_wait_flag("V_MTE3", 0)
                    T.copy(buf1[0:kv_columns, 0:block_kv], k_l1[sid * 128 + 64 : sid * 128 + 128, 0:block_kv])
                    T.ascend_set_flag("MTE3_V", 3)
                    T.ascend_cross_core_set_flag(4, "PIPE_MTE3", 0)
                    for tile in T.serial(tile_count):
                        tile_start = (first + tile) * block_kv
                        # K codes can be refilled now. V and scales stay live until
                        # the final V stripe. Do not reuse a stripe until MTE3 releases it.
                        next_start = (first + tile + 1) * block_kv
                        if tile + 1 < tile_count:
                            T.ascend_set_flag("V_MTE2", 0)
                            T.ascend_wait_flag("V_MTE2", 0)
                            page_id = T.Cast("int64", TABLE[request, T.min(next_start // page_tokens, table_width - 1)])
                            p_offset = next_start % page_tokens
                            T.copy(
                                KC[page_id, head, sid * 32 : (sid + 1) * 32, p_offset : p_offset + 128],
                                codes_ub[0:32, 0:block_kv],
                            )
                            T.ascend_set_flag("MTE2_V", 0)
                        T.ascend_wait_flag("MTE3_V", 1)
                        unpack_vq(values_ub, vbook_ub, buf0, 0, scales_ub, 1, bounds_ub, tile_start)
                        T.ascend_set_flag("V_MTE3", 0)
                        T.ascend_wait_flag("V_MTE3", 0)
                        T.copy(buf0[0:kv_columns, 0:block_kv], v_l1[sid * 128 : sid * 128 + 64, 0:block_kv])
                        if tile + 1 < tile_count:
                            T.ascend_set_flag("MTE3_V", 1)
                        T.ascend_wait_flag("MTE3_V", 3)
                        unpack_vq(values_ub, vbook_ub, buf1, 1, scales_ub, 1, bounds_ub, tile_start)
                        T.ascend_set_flag("V_MTE3", 0)
                        T.ascend_wait_flag("V_MTE3", 0)
                        T.copy(buf1[0:kv_columns, 0:block_kv], v_l1[sid * 128 + 64 : sid * 128 + 128, 0:block_kv])
                        if tile + 1 < tile_count:
                            T.ascend_set_flag("MTE3_V", 3)
                        T.ascend_cross_core_set_flag(4, "PIPE_MTE3", 2)
                        T.ascend_cross_core_wait_flag(4, "PIPE_V", 1)
                        softmax128(
                            score,
                            prob_half,
                            query_mean_ub,
                            bounds_ub,
                            tile_start,
                            maximum,
                            denominator,
                            output,
                            subtotal,
                        )
                        T.ascend_set_flag("V_MTE3", 2)
                        T.ascend_wait_flag("V_MTE3", 2)
                        T.dual_copy(prob_half[0:rows, 0:block_kv], p_l1)
                        T.ascend_cross_core_set_flag(4, "PIPE_MTE3", 3)
                        if tile + 1 < tile_count:
                            T.ascend_set_flag("V_MTE2", 1)
                            T.ascend_wait_flag("V_MTE2", 1)
                            page_id = T.Cast("int64", TABLE[request, T.min(next_start // page_tokens, table_width - 1)])
                            p_offset = next_start % page_tokens
                            T.copy(
                                VC[page_id, head, sid * 32 : (sid + 1) * 32, p_offset : p_offset + 128],
                                values_ub[0:32, 0:block_kv],
                            )
                            T.copy(
                                SC[page_id, head, 0:SCALE_LANES, p_offset : p_offset + 128],
                                scales_ub,
                            )
                            T.ascend_set_flag("MTE2_V", 1)
                            T.ascend_wait_flag("MTE2_V", 0)
                            # K reconstruction also consumes the incoming scale plane.
                            T.ascend_wait_flag("MTE2_V", 1)
                            T.ascend_wait_flag("MTE3_V", 1)
                            unpack_vq(codes_ub, book_ub, buf0, 0, scales_ub, 0, bounds_ub, next_start)
                            T.ascend_set_flag("V_MTE3", 0)
                            T.ascend_wait_flag("V_MTE3", 0)
                            T.copy(buf0[0:kv_columns, 0:block_kv], k_l1[sid * 128 : sid * 128 + 64, 0:block_kv])
                            T.ascend_set_flag("MTE3_V", 1)
                            T.ascend_wait_flag("MTE3_V", 3)
                            unpack_vq(codes_ub, book_ub, buf1, 1, scales_ub, 0, bounds_ub, next_start)
                            T.ascend_set_flag("V_MTE3", 0)
                            T.ascend_wait_flag("V_MTE3", 0)
                            T.copy(buf1[0:kv_columns, 0:block_kv], k_l1[sid * 128 + 64 : sid * 128 + 128, 0:block_kv])
                            T.ascend_set_flag("MTE3_V", 3)
                            T.ascend_cross_core_set_flag(4, "PIPE_MTE3", 0)
                        # Consume every PV completion on the same pipe, including
                        # the last tile. The next V write and the final drain must
                        # both follow this transfer from Cube into subtotal.
                        T.ascend_cross_core_wait_flag(4, "PIPE_V", 4)
                    with T.SimtVF(threads=128):
                        for r, d in T.Parallel(active_rows, dim):
                            output[r, d] = (output[r, d] + subtotal[r, d]) / T.max(denominator[r], 1.0e-30)
                        for r in T.Parallel(active_rows):
                            final_lse[r] = T.if_then_else(
                                denominator[r] > 0, maximum[r] + T.log(denominator[r]), -T.infinity("float32")
                            )
                    T.ascend_set_flag("V_MTE3", 0)
                    T.ascend_wait_flag("V_MTE3", 0)
                    T.dual_copy(output, OUT[bh, split, 0:block_q, 0:dim])
                    T.dual_copy(
                        final_lse[0:rows], LSE[(bh * splits + split) * block_q : (bh * splits + split + 1) * block_q]
                    )

    return main


def build_pipelined_merge(batch, heads, groups, splits, split_tokens):
    """Merge only the splits written on this replay, in ascending logical order."""
    block_q = 16
    active_rows, query_stride = pipeline_rows(groups)
    batch_heads = batch * heads

    @tilelang.jit(target="ascend", execution_backend="tvm_ffi")
    def main(
        PARTIAL: T.Tensor((batch_heads, splits, block_q, 256), "float32"),
        LSE: T.Tensor((batch_heads, splits, block_q), "float32"),
        OUT: T.Tensor((batch_heads, groups, 256), "float32"),
        OUT_LSE: T.Tensor((batch_heads, groups), "float32"),
        STARTS: T.Tensor((batch,), "int32"),
        ENDS: T.Tensor((batch,), "int32"),
    ):
        with T.Kernel(batch_heads * groups) as bx:
            bh = bx // groups
            group = bx % groups
            # GQA3 selects rows (0, 1, 9). Row 8 duplicates the middle
            # query. GQA6 retains the original (0, 1, 2, 8, 9, 10).
            row = group + group // active_rows * (block_q // 2 - query_stride)
            begin = T.max(0, STARTS[bh // heads])
            end = T.max(0, ENDS[bh // heads])
            start = begin // split_tokens
            stop = T.min(splits, T.ceildiv(end, split_tokens))
            split_count = T.if_then_else(end > begin, T.max(0, stop - start), 0)
            # Stage at most 136 KiB per AIV. Larger contexts read GM directly.
            if splits <= 128:
                # Stage live partials in UB once per head to avoid repeated
                # global loads. Preserve the order of the generic FP32 loop.
                x = T.alloc_shared((splits, 256), "float32")
                logs = T.alloc_shared((splits, block_q), "float32")
                if split_count > 0:
                    T.copy(PARTIAL[bh, start : start + split_count, row, 0:256], x[0:split_count, 0:256])
                    T.copy(LSE[bh, start : start + split_count, 0:block_q], logs[0:split_count, 0:block_q])
                with T.SimtVF(threads=128):
                    for d in T.Parallel(256):
                        peak = T.alloc_var("float32", init=-1.0e30)
                        for s in T.serial(split_count):
                            peak = T.max(peak, logs[s, row])
                        denominator = T.alloc_var("float32", init=0.0)
                        numerator = T.alloc_var("float32", init=0.0)
                        for s in T.serial(split_count):
                            weight = T.exp(logs[s, row] - peak)
                            denominator += weight
                            numerator += weight * x[s, d]
                        OUT[bh, group, d] = numerator / T.max(denominator, 1.0e-30)
                        if d == 0:
                            OUT_LSE[bh, group] = T.if_then_else(
                                denominator > 0, peak + T.log(denominator), -T.infinity("float32")
                            )
            else:
                with T.SimtVF(threads=128):
                    for d in T.Parallel(256):
                        peak = T.alloc_var("float32", init=-1.0e30)
                        for s in T.serial(split_count):
                            peak = T.max(peak, LSE[bh, start + s, row])
                        denominator = T.alloc_var("float32", init=0.0)
                        numerator = T.alloc_var("float32", init=0.0)
                        for s in T.serial(split_count):
                            weight = T.exp(LSE[bh, start + s, row] - peak)
                            denominator += weight
                            numerator += weight * PARTIAL[bh, start + s, row, d]
                        OUT[bh, group, d] = numerator / T.max(denominator, 1.0e-30)
                        if d == 0:
                            OUT_LSE[bh, group] = T.if_then_else(
                                denominator > 0, peak + T.log(denominator), -T.infinity("float32")
                            )

    return main
