# SPDX-License-Identifier: Apache-2.0
"""Pipelined VVQ decode for single-token GQA6 on Ascend 950.

Each AIV decodes 128 channels in four stripes, using separate byte
planes of the static FP16 codebooks. Publish K in 64-channel quarters 0,2,1,3 so Cube can start the
first dot product while both AIVs decode the rest. V keeps natural order.
Input lengths, starts and page-table entries must be valid device indices.
"""

import tilelang
import tilelang.ascend.language as T
from tilelang.ascend.language import simd as S
from tilelang.layout import make_ascend_compact_nz_layout


@tilelang.jit(
    target="ascend",
    pass_configs={
        tilelang.PassConfigKey.TL_DISABLE_SHARED_MEMORY_REUSE: True,
        tilelang.PassConfigKey.TL_ENABLE_AUTO_SCHEDULE: False,
    },
)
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
    softmax_scale,
):
    """Fuse FP16 table lookup, query packing, online softmax and the previous PV update."""
    query_tile, active_rows, num_blocks = 16, 3, batch * heads * splits
    cube_k = 64
    dim = 256
    block_q = query_tile
    block_kv = 256
    rows = block_q // 2
    kv_columns = 32
    dtype = "float16"
    # Separate FP16 byte planes for each component. Only the static tables change.
    lut_dtype = "float16"
    half_book = 32768
    book_elements = heads * 4 * half_book

    # One byte selects a four-dimensional FP16 codeword. Select low and high
    # bytes in registers for all 256 tokens, then restore the original FP16 bits.
    # Each stripe is NZ with one padding row. Its two halves are 128 tokens apart.
    @T.macro
    def unpack_vq(idx, lut, dst, segment):
        with T.SimdVF():
            mask = S.pset(16, "PAT_ALL")
            out0 = S.make_ubuf_ptr(T.access_ptr(dst[0, 0], "w", kv_columns + 1, 128), dtype)
            out1 = S.make_ubuf_ptr(T.access_ptr(dst[0, 128], "w", kv_columns + 1, 128), dtype)
            for g in T.unroll(8, unroll_factor=4):
                codes = S.vld(idx[g + segment * 8, 0], "NORM")
                for comp in T.unroll(4, explicit=True):
                    base = (g + segment * 8) * 1024 + comp * 256
                    lo = T.reinterpret(S.vld(lut[base], "NORM"), "uint8x256")
                    hi = T.reinterpret(S.vld(lut[base + 128], "NORM"), "uint8x256")
                    u, v = S.vintlv(S.vselr(lo, codes), S.vselr(hi, codes))
                    out0 = S.vsstb(
                        T.reinterpret(u, "float16x128"), out0, T.int32(((kv_columns + 1) << 16) | 1), mask, update=True
                    )
                    out1 = S.vsstb(
                        T.reinterpret(v, "float16x128"), out1, T.int32(((kv_columns + 1) << 16) | 1), mask, update=True
                    )

    @T.macro
    def logits(score, bias, kscale, start, stop, offset, lane, fp32, fp16, invalid):
        key = S.vcvt(kscale, "float32", fp16, part=lane)
        shifted = S.vadd(S.vmul(score, key, fp32), bias, fp32)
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

    # Scale only the numerator. Invalid lanes may contain NaNs in the last page.
    @T.macro
    def weigh(x0, x1, exp0, exp1, vscale, fp32, fp16):
        zero = S.vdup(T.float32(0), "float32")
        w0 = S.vmul(exp0, S.vcvt(vscale, "float32", fp16, part=0), fp32)
        w1 = S.vmul(exp1, S.vcvt(vscale, "float32", fp16, part=1), fp32)
        a = S.vsel(w0, zero, S.vcmps(x0, T.float32(-1.0e29), fp32, op="gt"))
        b = S.vsel(w1, zero, S.vcmps(x1, T.float32(-1.0e29), fp32, op="gt"))
        return T.reinterpret(
            S.vor(
                T.reinterpret(S.vcvt(a, dtype, fp32, sat=False, part=0), "uint16x128"),
                T.reinterpret(S.vcvt(b, dtype, fp32, sat=False, part=1), "uint16x128"),
                fp16,
            ),
            "float16x128",
        )

    # Shift the PV update by one iteration. PV[t-1] has the same exponent
    # reference as the incoming numerator. Rescale their sum only once, with
    # the new maximum. The drain below consumes the very last PV separately.
    @T.macro
    def softmax256(score, prob, mean, bounds, scale, tile_start, maximum, denominator, output, subtotal):
        with T.SimdVF():
            fp32 = S.pset(32, "PAT_ALL")
            fp16 = S.pset(16, "PAT_ALL")
            one = S.pset(32, "PAT_VL1")
            p0 = S.make_ubuf_ptr(T.access_ptr(prob[0, 0], "w", rows + 1, 128), dtype)
            p1 = S.make_ubuf_ptr(T.access_ptr(prob[0, 128], "w", rows + 1, 128), dtype)
            start = bounds[0] - tile_start
            stop = bounds[8] - tile_start
            ids = S.vshl(S.vci(T.int32(0), "int32"), S.vdup(T.int32(1), "int32"), fp32)
            odd = S.vadds(ids, T.int32(1), fp32)
            neg_inf = S.vdup(-T.infinity("float32"), "float32")
            sk0 = S.vld(scale[0, 0], "NORM")
            sk1 = S.vld(scale[0, 128], "NORM")
            for r in range(active_rows):
                m = S.vld(mean[r], "BRC_B32")
                a, b = S.vld2(score[r, 0], "DINTLV_B32")
                c, d = S.vld2(score[r, 128], "DINTLV_B32")
                x0 = logits(a, m, sk0, start, stop, ids, 0, fp32, fp16, neg_inf)
                x1 = logits(b, m, sk0, start, stop, odd, 1, fp32, fp16, neg_inf)
                x2 = logits(c, m, sk1, start - 128, stop - 128, ids, 0, fp32, fp16, neg_inf)
                x3 = logits(d, m, sk1, start - 128, stop - 128, odd, 1, fp32, fp16, neg_inf)
                old = S.vld(maximum[r], "BRC_B32")
                peak = S.vmax(S.vmax(x0, x1, fp32), S.vmax(x2, x3, fp32), fp32)
                top = S.vmax(S.vdupv(S.vcmax(peak, fp32)), old, fp32)
                factor = S.vexpdif(old, top, fp32)
                e0 = S.vexpdif(x0, top, fp32)
                e1 = S.vexpdif(x1, top, fp32)
                e2 = S.vexpdif(x2, top, fp32)
                e3 = S.vexpdif(x3, top, fp32)
                z = S.vadd(S.vadd(e0, e1, fp32), S.vadd(e2, e3, fp32), fp32)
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
                    weigh(x0, x1, e0, e1, S.vld(scale[1, 0], "NORM"), fp32, fp16),
                    p0,
                    T.int32(((rows + 1) << 16) | 1),
                    fp16,
                    update=True,
                )
                p1 = S.vsstb(
                    weigh(x2, x3, e2, e3, S.vld(scale[1, 128], "NORM"), fp32, fp16),
                    p1,
                    T.int32(((rows + 1) << 16) | 1),
                    fp16,
                    update=True,
                )

    # Complete tiles are known to contain no padding. Their fast path
    # omits the validity masks used by softmax256 for partial tiles.
    @T.macro
    def valid_logit(score, bias, kscale, lane, fp32, fp16):
        key = S.vcvt(kscale, "float32", fp16, part=lane)
        shifted = S.vadd(S.vmul(score, key, fp32), bias, fp32)
        scaled = S.vmuls(shifted, softmax_scale, fp32)
        return scaled

    @T.macro
    def probability(exp0, exp1, vscale, fp32, fp16):
        w0 = S.vmul(exp0, S.vcvt(vscale, "float32", fp16, part=0), fp32)
        w1 = S.vmul(exp1, S.vcvt(vscale, "float32", fp16, part=1), fp32)
        a = w0
        b = w1
        return T.reinterpret(
            S.vor(
                T.reinterpret(S.vcvt(a, dtype, fp32, sat=False, part=0), "uint16x128"),
                T.reinterpret(S.vcvt(b, dtype, fp32, sat=False, part=1), "uint16x128"),
                fp16,
            ),
            "float16x128",
        )

    @T.macro
    def full_softmax(score, prob, mean, scale, maximum, denominator, output, subtotal):
        with T.SimdVF():
            fp32 = S.pset(32, "PAT_ALL")
            fp16 = S.pset(16, "PAT_ALL")
            one = S.pset(32, "PAT_VL1")
            p0 = S.make_ubuf_ptr(T.access_ptr(prob[0, 0], "w", rows + 1, 128), dtype)
            p1 = S.make_ubuf_ptr(T.access_ptr(prob[0, 128], "w", rows + 1, 128), dtype)
            sk0 = S.vld(scale[0, 0], "NORM")
            sk1 = S.vld(scale[0, 128], "NORM")
            for r in range(active_rows):
                m = S.vld(mean[r], "BRC_B32")
                a, b = S.vld2(score[r, 0], "DINTLV_B32")
                c, d = S.vld2(score[r, 128], "DINTLV_B32")
                x0 = valid_logit(a, m, sk0, 0, fp32, fp16)
                x1 = valid_logit(b, m, sk0, 1, fp32, fp16)
                x2 = valid_logit(c, m, sk1, 0, fp32, fp16)
                x3 = valid_logit(d, m, sk1, 1, fp32, fp16)
                old = S.vld(maximum[r], "BRC_B32")
                peak = S.vmax(S.vmax(x0, x1, fp32), S.vmax(x2, x3, fp32), fp32)
                top = S.vmax(S.vdupv(S.vcmax(peak, fp32)), old, fp32)
                factor = S.vexpdif(old, top, fp32)
                e0 = S.vexpdif(x0, top, fp32)
                e1 = S.vexpdif(x1, top, fp32)
                e2 = S.vexpdif(x2, top, fp32)
                e3 = S.vexpdif(x3, top, fp32)
                z = S.vadd(S.vadd(e0, e1, fp32), S.vadd(e2, e3, fp32), fp32)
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
                    probability(e0, e1, S.vld(scale[1, 0], "NORM"), fp32, fp16),
                    p0,
                    T.int32(((rows + 1) << 16) | 1),
                    fp16,
                    update=True,
                )
                p1 = S.vsstb(
                    probability(e2, e3, S.vld(scale[1, 128], "NORM"), fp32, fp16),
                    p1,
                    T.int32(((rows + 1) << 16) | 1),
                    fp16,
                    update=True,
                )

    @T.prim_func
    def main(
        Q: T.Buffer((batch * heads, groups, dim), "float32"),
        MEAN: T.Buffer((batch * heads, groups), "float32"),
        KC: T.Buffer((pages, heads, 64, page_tokens), "uint8", strides=(page_stride, 64 * page_tokens, page_tokens, 1)),
        VC: T.Buffer((pages, heads, 64, page_tokens), "uint8", strides=(page_stride, 64 * page_tokens, page_tokens, 1)),
        SC: T.Buffer(
            (pages, heads, 3, page_tokens), "bfloat16", strides=(scale_stride, 3 * page_tokens, page_tokens, 1)
        ),
        BOOK: T.Buffer((book_elements,), lut_dtype),
        TABLE: T.Buffer((batch, table_width), "int32"),
        STARTS: T.Buffer((batch,), "int32"),
        ENDS: T.Buffer((batch,), "int32"),
        OUT: T.Buffer((batch * heads, splits, block_q, dim), "float32"),
        LSE: T.Buffer((batch * heads * splits * block_q,), "float32"),
    ):
        with T.Kernel(num_blocks) as bx:
            q_l1 = T.alloc_l1((block_q, dim), dtype)
            k_l1 = T.alloc_l1((dim, block_kv), dtype)
            v_l1 = T.alloc_l1((dim, block_kv), dtype)
            p_l1 = T.alloc_l1((block_q, block_kv), dtype)
            q0_l0 = T.alloc_l0a((block_q, cube_k), dtype)
            q1_l0 = T.alloc_l0a((block_q, cube_k), dtype)
            q2_l0 = T.alloc_l0a((block_q, cube_k), dtype)
            q3_l0 = T.alloc_l0a((block_q, cube_k), dtype)
            p0_l0 = T.alloc_l0a((block_q, cube_k), dtype)
            b0_l0 = T.alloc_l0b((block_kv, cube_k), dtype)
            p1_l0 = T.alloc_l0a((block_q, cube_k), dtype)
            b1_l0 = T.alloc_l0b((block_kv, cube_k), dtype)
            qk_l0 = T.alloc_l0c((block_q, block_kv), "float32")
            pv_l0 = T.alloc_l0c((block_q, dim), "float32")
            book_ub = T.alloc_shared((half_book,), lut_dtype)
            vbook_ub = T.alloc_shared((half_book,), lut_dtype)
            codes_ub = T.alloc_shared((32, block_kv), "uint8")
            values_ub = T.alloc_shared((32, block_kv), "uint8")
            scales_ub = T.alloc_shared((2, block_kv), "bfloat16")
            bounds_ub = T.alloc_shared((16,), "int32")
            query_mean_ub = T.alloc_shared((rows,), "float32")
            buf0 = T.alloc_shared((kv_columns + 1, block_kv), dtype)
            T.annotate_layout({buf0: make_ascend_compact_nz_layout(buf0)})
            buf1 = T.alloc_shared((kv_columns + 1, block_kv), dtype)
            T.annotate_layout({buf1: make_ascend_compact_nz_layout(buf1)})
            buf2 = T.alloc_shared((kv_columns + 1, block_kv), dtype)
            T.annotate_layout({buf2: make_ascend_compact_nz_layout(buf2)})
            buf3 = T.alloc_shared((kv_columns + 1, block_kv), dtype)
            T.annotate_layout({buf3: make_ascend_compact_nz_layout(buf3)})
            score = T.alloc_shared((rows, block_kv), "float32")
            # Q and P have disjoint lifetimes. The padded rows written on the
            # initial conversion stay zero for every subsequent P transfer.
            prob_half = T.alloc_shared((rows + 1, block_kv), dtype)
            T.annotate_layout({prob_half: make_ascend_compact_nz_layout(prob_half)})
            output = T.alloc_shared((rows, dim), "float32")
            subtotal = T.alloc_shared((rows, dim), "float32")
            maximum = T.alloc_shared((64,), "float32")
            denominator = T.alloc_shared((64,), "float32")
            final_lse = T.alloc_shared((64,), "float32")

            # Each core owns a consecutive range of pages. Splits never depend on a host read.
            bh = bx % (batch * heads)
            split = bx // (batch * heads)
            request = bh // heads
            head = bh % heads
            total = T.ceildiv(T.max(0, ENDS[request]), block_kv)
            first = total * split // splits
            tile_count = total * (split + 1) // splits - first
            # Producer/consumer flags use id and id+16 for the two vector cores.
            # Vector -> Cube: Q=6, K first/last=5/0, V=2, weights=3.
            # Cube -> Vector: logits=1, weighted values=4.
            with T.Cube():
                T.ascend_cross_core_wait_flag(4, "PIPE_MTE1", 6)
                T.ascend_cross_core_wait_flag(4, "PIPE_MTE1", 22)
                T.copy(q_l1[0:block_q, 0:64], q0_l0)
                T.copy(q_l1[0:block_q, 64:128], q1_l0)
                T.copy(q_l1[0:block_q, 128:192], q2_l0)
                T.copy(q_l1[0:block_q, 192:256], q3_l0)
                for tile in T.serial(tile_count):
                    T.ascend_cross_core_wait_flag(4, "PIPE_MTE1", 5)
                    T.ascend_cross_core_wait_flag(4, "PIPE_MTE1", 21)
                    T.copy(k_l1[0:64, 0:block_kv], b0_l0, transpose=True)
                    T.ascend_set_flag("MTE1_M", 0)
                    T.ascend_wait_flag("MTE1_M", 0)
                    T.gemm(q0_l0, b0_l0, qk_l0, transpose_B=True, clear_accum=True)
                    T.ascend_set_flag("M_MTE1", 0)
                    T.copy(k_l1[64:128, 0:block_kv], b1_l0, transpose=True)
                    T.ascend_set_flag("MTE1_M", 1)
                    T.ascend_wait_flag("MTE1_M", 1)
                    T.gemm(q1_l0, b1_l0, qk_l0, transpose_B=True, clear_accum=False)
                    T.ascend_set_flag("M_MTE1", 1)
                    T.ascend_wait_flag("M_MTE1", 0)
                    T.ascend_cross_core_wait_flag(4, "PIPE_MTE1", 0)
                    T.ascend_cross_core_wait_flag(4, "PIPE_MTE1", 16)
                    T.copy(k_l1[128:192, 0:block_kv], b0_l0, transpose=True)
                    T.ascend_set_flag("MTE1_M", 0)
                    T.ascend_wait_flag("MTE1_M", 0)
                    T.gemm(q2_l0, b0_l0, qk_l0, transpose_B=True, clear_accum=False)
                    T.ascend_wait_flag("M_MTE1", 1)
                    T.copy(k_l1[192:256, 0:block_kv], b1_l0, transpose=True)
                    T.ascend_set_flag("MTE1_M", 1)
                    T.ascend_wait_flag("MTE1_M", 1)
                    T.gemm(q3_l0, b1_l0, qk_l0, transpose_B=True, clear_accum=False)
                    T.ascend_set_flag("M_FIX", 0)
                    T.ascend_wait_flag("M_FIX", 0)
                    T.dual_copy(qk_l0, score)
                    T.ascend_cross_core_set_flag(4, "PIPE_FIX", 1)
                    T.ascend_cross_core_set_flag(4, "PIPE_FIX", 17)
                    T.ascend_set_flag("M_MTE1", 0)
                    T.ascend_wait_flag("M_MTE1", 0)
                    T.ascend_cross_core_wait_flag(4, "PIPE_MTE1", 2)
                    T.ascend_cross_core_wait_flag(4, "PIPE_MTE1", 18)
                    T.copy(v_l1[0:dim, 0:64], b0_l0)
                    T.copy(v_l1[0:dim, 64:128], b1_l0)
                    T.ascend_cross_core_wait_flag(4, "PIPE_MTE1", 3)
                    T.ascend_cross_core_wait_flag(4, "PIPE_MTE1", 19)
                    T.copy(p_l1[0:block_q, 0:64], p0_l0)
                    T.ascend_set_flag("MTE1_M", 0)
                    T.ascend_wait_flag("MTE1_M", 0)
                    T.gemm(p0_l0, b0_l0, pv_l0, transpose_B=True, clear_accum=True)
                    T.ascend_set_flag("M_MTE1", 0)
                    T.copy(p_l1[0:block_q, 64:128], p1_l0)
                    T.ascend_set_flag("MTE1_M", 1)
                    T.ascend_wait_flag("MTE1_M", 1)
                    T.gemm(p1_l0, b1_l0, pv_l0, transpose_B=True, clear_accum=False)
                    T.ascend_set_flag("M_MTE1", 1)
                    T.ascend_wait_flag("M_MTE1", 0)
                    T.copy(v_l1[0:dim, 128:192], b0_l0)
                    T.copy(p_l1[0:block_q, 128:192], p0_l0)
                    T.ascend_set_flag("MTE1_M", 0)
                    T.ascend_wait_flag("MTE1_M", 0)
                    T.gemm(p0_l0, b0_l0, pv_l0, transpose_B=True, clear_accum=False)
                    T.ascend_wait_flag("M_MTE1", 1)
                    T.copy(v_l1[0:dim, 192:256], b1_l0)
                    T.copy(p_l1[0:block_q, 192:256], p1_l0)
                    T.ascend_set_flag("MTE1_M", 1)
                    T.ascend_wait_flag("MTE1_M", 1)
                    T.gemm(p1_l0, b1_l0, pv_l0, transpose_B=True, clear_accum=False)
                    T.ascend_set_flag("M_FIX", 0)
                    T.ascend_wait_flag("M_FIX", 0)
                    T.dual_copy(pv_l0, subtotal)
                    T.ascend_cross_core_set_flag(4, "PIPE_FIX", 4)
                    T.ascend_cross_core_set_flag(4, "PIPE_FIX", 20)
                    T.ascend_set_flag("M_MTE1", 1)
                    T.ascend_wait_flag("M_MTE1", 1)

            # Use subtotal for the initial FP32 query before its first PV write.
            # MTE2 loads the books while vector instructions pad and convert Q.
            with T.Vector() as sid:
                T.copy(Q[bh, sid * 3 : sid * 3 + 3, 0:64], subtotal[0:3, 0:64])
                T.copy(Q[bh, sid * 3 : sid * 3 + 3, 128:192], subtotal[0:3, 64:128])
                T.copy(Q[bh, sid * 3 : sid * 3 + 3, 64:128], subtotal[0:3, 128:192])
                T.copy(Q[bh, sid * 3 : sid * 3 + 3, 192:256], subtotal[0:3, 192:256])
                T.ascend_set_flag("MTE2_V", 3)
                koff = (head * 2 + sid) * half_book
                T.copy(BOOK[koff : koff + half_book], book_ub)
                voff = heads * 2 * half_book + koff
                T.copy(STARTS[request : request + 1], bounds_ub[0:1])
                T.copy(ENDS[request : request + 1], bounds_ub[8:9])
                T.copy(MEAN[bh, sid * 3 : sid * 3 + 3], query_mean_ub[0:3])
                if tile_count > 0:
                    # If the second page is absent, reread the first and mask the
                    # duplicate by logical position. Never index an unallocated page.
                    tile_start = first * block_kv
                    for h in T.unroll(2, explicit=True):
                        at = T.if_then_else(tile_start + h * 128 < ENDS[request], tile_start + h * 128, tile_start)
                        page_id = T.Cast("int64", TABLE[request, T.min(at // page_tokens, table_width - 1)])
                        p_offset = at % page_tokens
                        T.copy(
                            KC[page_id, head, sid * 32 : (sid + 1) * 32, p_offset : p_offset + 128],
                            codes_ub[0:32, h * 128 : (h + 1) * 128],
                        )
                        T.copy(
                            VC[page_id, head, sid * 32 : (sid + 1) * 32, p_offset : p_offset + 128],
                            values_ub[0:32, h * 128 : (h + 1) * 128],
                        )
                        T.copy(
                            SC[page_id, head, 0:2, p_offset : p_offset + 128], scales_ub[0:2, h * 128 : (h + 1) * 128]
                        )
                T.ascend_set_flag("MTE2_V", 0)
                T.copy(BOOK[voff : voff + half_book], vbook_ub)
                T.ascend_set_flag("MTE2_V", 2)
                T.ascend_wait_flag("MTE2_V", 3)
                with T.SimdVF():
                    f = S.pset(32, "PAT_ALL")
                    hmask = S.pset(16, "PAT_ALL")
                    for c in T.unroll(2, explicit=True):
                        dstq = S.make_ubuf_ptr(T.access_ptr(prob_half[0, c * 128], "w", rows + 1, 128), dtype)
                        for g in range(active_rows):
                            qa, qb = S.vld2(subtotal[g, c * 128], "DINTLV_B32")
                            even = T.reinterpret(S.vcvt(qa, dtype, f, sat=False, part=0), "uint16x128")
                            odd = T.reinterpret(S.vcvt(qb, dtype, f, sat=False, part=1), "uint16x128")
                            data = T.reinterpret(S.vor(even, odd, hmask), "float16x128")
                            dstq = S.vsstb(data, dstq, T.int32(((rows + 1) << 16) | 1), hmask, update=True)
                        for g in range(active_rows, rows):
                            dstq = S.vsstb(
                                S.vdup(T.float16(0), dtype), dstq, T.int32(((rows + 1) << 16) | 1), hmask, update=True
                            )
                T.ascend_set_flag("V_MTE3", 4)
                T.ascend_wait_flag("V_MTE3", 4)
                T.dual_copy(prob_half[0:rows, 0:dim], q_l1)
                T.ascend_cross_core_set_flag(4, "PIPE_MTE3", 6)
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
                if tile_count > 0:
                    unpack_vq(codes_ub, book_ub, buf0, 0)
                    T.ascend_set_flag("V_MTE3", 0)
                    T.ascend_wait_flag("V_MTE3", 0)
                    T.copy(buf0[0:kv_columns, 0:block_kv], k_l1[sid * 64 : sid * 64 + 32, 0:block_kv])
                    unpack_vq(codes_ub, book_ub, buf1, 1)
                    T.ascend_set_flag("V_MTE3", 0)
                    T.ascend_wait_flag("V_MTE3", 0)
                    T.copy(buf1[0:kv_columns, 0:block_kv], k_l1[sid * 64 + 32 : sid * 64 + 64, 0:block_kv])
                    T.ascend_cross_core_set_flag(4, "PIPE_MTE3", 5)
                    T.ascend_set_flag("MTE3_V", 1)
                    unpack_vq(codes_ub, book_ub, buf2, 2)
                    T.ascend_set_flag("V_MTE3", 0)
                    T.ascend_wait_flag("V_MTE3", 0)
                    T.copy(buf2[0:kv_columns, 0:block_kv], k_l1[sid * 64 + 128 : sid * 64 + 160, 0:block_kv])
                    unpack_vq(codes_ub, book_ub, buf3, 3)
                    T.ascend_set_flag("V_MTE3", 0)
                    T.ascend_wait_flag("V_MTE3", 0)
                    T.copy(buf3[0:kv_columns, 0:block_kv], k_l1[sid * 64 + 160 : sid * 64 + 192, 0:block_kv])
                    T.ascend_set_flag("MTE3_V", 3)
                    T.ascend_cross_core_set_flag(4, "PIPE_MTE3", 0)
                T.ascend_wait_flag("MTE2_V", 2)
                for tile in T.serial(tile_count):
                    tile_start = (first + tile) * block_kv
                    # K codes can be refilled now. V and scales stay live until
                    # after softmax. Do not reuse a stripe until MTE3 releases it.
                    next_start = (first + tile + 1) * block_kv
                    if tile + 1 < tile_count:
                        T.ascend_set_flag("V_MTE2", 0)
                        T.ascend_wait_flag("V_MTE2", 0)
                        for h in T.unroll(2, explicit=True):
                            at = T.if_then_else(next_start + h * 128 < ENDS[request], next_start + h * 128, next_start)
                            page_id = T.Cast("int64", TABLE[request, T.min(at // page_tokens, table_width - 1)])
                            p_offset = at % page_tokens
                            T.copy(
                                KC[page_id, head, sid * 32 : (sid + 1) * 32, p_offset : p_offset + 128],
                                codes_ub[0:32, h * 128 : (h + 1) * 128],
                            )
                        T.ascend_set_flag("MTE2_V", 0)
                    T.ascend_wait_flag("MTE3_V", 1)
                    unpack_vq(values_ub, vbook_ub, buf0, 0)
                    T.ascend_set_flag("V_MTE3", 0)
                    T.ascend_wait_flag("V_MTE3", 0)
                    T.copy(buf0[0:kv_columns, 0:block_kv], v_l1[sid * 128 : sid * 128 + 32, 0:block_kv])
                    unpack_vq(values_ub, vbook_ub, buf1, 1)
                    T.ascend_set_flag("V_MTE3", 0)
                    T.ascend_wait_flag("V_MTE3", 0)
                    T.copy(buf1[0:kv_columns, 0:block_kv], v_l1[sid * 128 + 32 : sid * 128 + 64, 0:block_kv])
                    if tile + 1 < tile_count:
                        T.ascend_set_flag("MTE3_V", 1)
                    T.ascend_wait_flag("MTE3_V", 3)
                    unpack_vq(values_ub, vbook_ub, buf2, 2)
                    T.ascend_set_flag("V_MTE3", 0)
                    T.ascend_wait_flag("V_MTE3", 0)
                    T.copy(buf2[0:kv_columns, 0:block_kv], v_l1[sid * 128 + 64 : sid * 128 + 96, 0:block_kv])
                    unpack_vq(values_ub, vbook_ub, buf3, 3)
                    T.ascend_set_flag("V_MTE3", 0)
                    T.ascend_wait_flag("V_MTE3", 0)
                    T.copy(buf3[0:kv_columns, 0:block_kv], v_l1[sid * 128 + 96 : sid * 128 + 128, 0:block_kv])
                    if tile + 1 < tile_count:
                        T.ascend_set_flag("MTE3_V", 3)
                    T.ascend_cross_core_set_flag(4, "PIPE_MTE3", 2)
                    T.ascend_cross_core_wait_flag(4, "PIPE_V", 1)
                    if tile_start >= STARTS[request] and tile_start + block_kv <= ENDS[request]:
                        full_softmax(score, prob_half, query_mean_ub, scales_ub, maximum, denominator, output, subtotal)
                    else:
                        softmax256(
                            score,
                            prob_half,
                            query_mean_ub,
                            bounds_ub,
                            scales_ub,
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
                        for h in T.unroll(2, explicit=True):
                            at = T.if_then_else(next_start + h * 128 < ENDS[request], next_start + h * 128, next_start)
                            page_id = T.Cast("int64", TABLE[request, T.min(at // page_tokens, table_width - 1)])
                            p_offset = at % page_tokens
                            T.copy(
                                VC[page_id, head, sid * 32 : (sid + 1) * 32, p_offset : p_offset + 128],
                                values_ub[0:32, h * 128 : (h + 1) * 128],
                            )
                            T.copy(
                                SC[page_id, head, 0:2, p_offset : p_offset + 128],
                                scales_ub[0:2, h * 128 : (h + 1) * 128],
                            )
                        T.ascend_set_flag("MTE2_V", 1)
                        T.ascend_wait_flag("MTE2_V", 0)
                        T.ascend_wait_flag("MTE3_V", 1)
                        unpack_vq(codes_ub, book_ub, buf0, 0)
                        T.ascend_set_flag("V_MTE3", 0)
                        T.ascend_wait_flag("V_MTE3", 0)
                        T.copy(buf0[0:kv_columns, 0:block_kv], k_l1[sid * 64 : sid * 64 + 32, 0:block_kv])
                        unpack_vq(codes_ub, book_ub, buf1, 1)
                        T.ascend_set_flag("V_MTE3", 0)
                        T.ascend_wait_flag("V_MTE3", 0)
                        T.copy(buf1[0:kv_columns, 0:block_kv], k_l1[sid * 64 + 32 : sid * 64 + 64, 0:block_kv])
                        T.ascend_cross_core_set_flag(4, "PIPE_MTE3", 5)
                        T.ascend_set_flag("MTE3_V", 1)
                        T.ascend_wait_flag("MTE3_V", 3)
                        unpack_vq(codes_ub, book_ub, buf2, 2)
                        T.ascend_set_flag("V_MTE3", 0)
                        T.ascend_wait_flag("V_MTE3", 0)
                        T.copy(buf2[0:kv_columns, 0:block_kv], k_l1[sid * 64 + 128 : sid * 64 + 160, 0:block_kv])
                        unpack_vq(codes_ub, book_ub, buf3, 3)
                        T.ascend_set_flag("V_MTE3", 0)
                        T.ascend_wait_flag("V_MTE3", 0)
                        T.copy(buf3[0:kv_columns, 0:block_kv], k_l1[sid * 64 + 160 : sid * 64 + 192, 0:block_kv])
                        T.ascend_set_flag("MTE3_V", 3)
                        T.ascend_cross_core_set_flag(4, "PIPE_MTE3", 0)
                    # Consume every PV completion on the same pipe, including
                    # the last tile. The next V write and the final drain must
                    # both follow this transfer from Cube into subtotal.
                    T.ascend_cross_core_wait_flag(4, "PIPE_V", 4)
                    if tile + 1 < tile_count:
                        T.ascend_wait_flag("MTE2_V", 1)
                with T.SimdVF():
                    end_full = S.pset(32, "PAT_ALL")
                    for row in range(active_rows):
                        divisor = S.vmaxs(S.vld(denominator[row], "BRC_B32"), T.float32(1.0e-30), end_full)
                        for col in range(0, dim, 64):
                            normed = S.vdiv(
                                S.vadd(S.vld(output[row, col], "NORM"), S.vld(subtotal[row, col], "NORM"), end_full),
                                divisor,
                                end_full,
                            )
                            S.vsts(output[row, col], normed, end_full, "NORM_B32")
                    denom = S.vld(denominator[0], "NORM")
                    logged = S.vln(S.vmaxs(denom, T.float32(1.0e-30), end_full), end_full)
                    total_lse = S.vsel(
                        S.vadd(S.vld(maximum[0], "NORM"), logged, end_full),
                        S.vdup(-T.infinity("float32"), "float32"),
                        S.vcmps(denom, T.float32(0), end_full, op="gt"),
                    )
                    S.vsts(final_lse[0], total_lse, end_full, "NORM_B32")
                T.ascend_set_flag("V_MTE3", 0)
                T.ascend_wait_flag("V_MTE3", 0)
                T.dual_copy(output, OUT[bh, split, 0:block_q, 0:dim])
                T.dual_copy(
                    final_lse[0:rows], LSE[(bh * splits + split) * block_q : (bh * splits + split + 1) * block_q]
                )

    return main


@tilelang.jit(target="ascend")
def build_pipelined_merge(batch_heads, splits):
    @T.prim_func
    def main(
        PARTIAL: T.Buffer((batch_heads, splits, 16, 256), "float32"),
        LSE: T.Buffer((batch_heads, splits, 16), "float32"),
        OUT: T.Buffer((batch_heads, 6, 256), "float32"),
        OUT_LSE: T.Buffer((batch_heads, 6), "float32"),
    ):
        with T.Kernel(batch_heads * 6) as bx:
            bh = bx // 6
            g = bx % 6
            row = g // 3 * 8 + g % 3
            x = T.alloc_shared((splits, 256), "float32")
            logs = T.alloc_shared((splits, 16), "float32")
            T.copy(LSE[bh, 0:splits, 0:16], logs)
            T.copy(PARTIAL[bh, 0:splits, row, 0:256], x)
            with T.SimtVF(threads=256):
                for d in T.Parallel(256):
                    peak = T.alloc_var("float32", init=-1.0e30)
                    for s in T.unroll(splits, explicit=True):
                        peak = T.max(peak, logs[s, row])
                    denominator = T.alloc_var("float32", init=0.0)
                    numerator = T.alloc_var("float32", init=0.0)
                    for s in T.unroll(splits, explicit=True):
                        weight = T.exp(logs[s, row] - peak)
                        denominator += weight
                        numerator += weight * x[s, d]
                    OUT[bh, g, d] = numerator / T.max(denominator, 1.0e-30)
                    if d == 0:
                        OUT_LSE[bh, g] = T.if_then_else(
                            denominator > 0, peak + T.log(denominator), -T.infinity("float32")
                        )

    return main
