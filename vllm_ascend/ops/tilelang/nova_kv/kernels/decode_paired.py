# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# mypy: disable-error-code="valid-type"
"""Paired-tile VVQ decode for resident GQA3/GQA6 workers on Ascend 950.

Each AIV reconstructs 128 channels. Cube consumes both channel halves in
the generic kernel's order. Workers can keep both codebooks on chip
across several logical splits belonging to the same KV head.
Input lengths, starts and page-table entries must be valid device indices.
"""

import tilelang
import tilelang.ascend.language as T
from tilelang.ascend.language import simd as S
from tilelang.layout import make_ascend_compact_nz_layout

from vllm_ascend.ops.tilelang.nova_kv.schedule import pipeline_rows
from vllm_ascend.quantization.methods.kv_cache.nova_kv import SCALE_LANES


def build_paired_decode(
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
    lanes_per_head=0,
):
    """Fuse FP16 table lookup, query packing, online softmax and the previous PV update."""
    query_tile = 16
    active_rows, query_stride = pipeline_rows(groups)
    resident = lanes_per_head > 0
    lanes = max(lanes_per_head, 1)
    num_blocks = heads * lanes if resident else batch * heads * splits
    steps = (batch * splits + lanes - 1) // lanes if resident else 1
    cube_k = 128
    dim = 256
    block_q = query_tile
    # Each lookup returns two pages of 128 codes. Arithmetic stays per page.
    block_kv = 128
    pair_tokens = 2 * block_kv
    rows = block_q // 2
    kv_columns = 32
    dtype = "float16"
    # Separate FP16 byte planes for each component. Only the static tables change.
    lut_dtype = "float16"
    half_book = 32768
    book_elements = heads * 4 * half_book

    # Padding can contain nonfinite RMS. Clear invalid scales before multiplying
    # so that a zero softmax weight never meets a nonfinite value on Cube.
    @T.macro
    def masked_scale(scale, plane, column, bounds, tile_start, mask):
        ids = S.vci(T.int16(0), "int16")
        start = T.max(0, T.min(128, bounds[0] - tile_start))
        stop = T.max(0, T.min(128, bounds[8] - tile_start))
        valid = S.pand(
            S.vcmps(ids, T.Cast("int16", start), mask, op="ge"),
            S.vcmps(ids, T.Cast("int16", stop), mask, op="lt"),
            mask,
        )
        bits = T.reinterpret(S.vld(scale[plane, column], "NORM"), "float16x128")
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

    # All 512 K/V scales in a pair share one V-to-Scalar fence.
    # Only positive BF16 normal values in [2^-14, 2^16) are accepted. Their
    # eight significand bits fit exactly in the eleven available in FP16.
    # Inspect padding too. Invalid or uninitialized tails conservatively use
    # the masked FP32 path, without performing any arithmetic on raw NaNs.
    @T.macro
    def scale_ok(scale, plane, column, mask):
        bits = T.reinterpret(S.vld(scale[plane, column], "NORM"), "int16x128")
        return S.pand(
            S.vcmps(bits, T.int16(14464), mask, op="ge"),
            S.vcmps(bits, T.int16(18304), mask, op="lt"),
            mask,
        )

    @T.macro
    def check_scales(scale, unsafe, bank, ready, bounds, tile_start):
        with T.SimdVF():
            mask = S.pset(16, "PAT_ALL")
            full = S.pset(32, "PAT_ALL")
            one = S.pset(32, "PAT_VL1")
            left = S.pand(scale_ok(scale, bank, 0, mask), scale_ok(scale, bank + 1, 0, mask), mask)
            right = S.pand(scale_ok(scale, bank, block_kv, mask), scale_ok(scale, bank + 1, block_kv, mask), mask)
            ok = S.pand(left, right, mask)
            bad = S.vsel(S.vdup(T.float16(0), dtype), S.vdup(T.float16(1), dtype), ok)
            even = S.vcvt(bad, "float32", mask, part=0)
            odd = S.vcvt(bad, "float32", mask, part=1)
            fail = S.vdupv(S.vcmax(S.vmax(even, odd, full), full))
            S.vsts(unsafe[0], fail, one, "ONEPT_B32")
            # Convert once for all four stripes. Invalid tails map to +0.
            # These values are consumed only if all live scales pass the range guard.
            ids = S.vci(T.int16(0), "int16")
            for half in T.unroll(2, explicit=True):
                offset = tile_start + half * block_kv
                lo = T.max(0, T.min(128, bounds[0] - offset))
                hi = T.max(0, T.min(128, bounds[8] - offset))
                valid = S.pand(
                    S.vcmps(ids, T.Cast("int16", lo), mask, op="ge"),
                    S.vcmps(ids, T.Cast("int16", hi), mask, op="lt"),
                    mask,
                )
                for side in T.unroll(2, explicit=True):
                    raw = T.reinterpret(S.vld(scale[bank + side, half * block_kv], "NORM"), "float16x128")
                    safe = T.reinterpret(S.vsel(raw, S.vdup(T.float16(0.5), dtype), valid), "int16x128")
                    bits = S.vshl(S.vadds(safe, T.int16(-14336), mask), S.vdup(T.int16(3), "int16"), mask)
                    S.vsts(ready[side, half * block_kv], T.reinterpret(bits, "float16x128"), mask, "NORM_B16")
        T.ascend_set_flag("V_S", 0)

    # The two halves of a byte lookup address adjacent logical pages. Scale
    # each half independently in FP32, with the same FP16 rounding as before.
    @T.macro
    def unpack_fp32(idx, lut, dst, segment, scale, plane, bounds, tile_start):
        with T.SimdVF():
            mask = S.pset(16, "PAT_ALL")
            full = S.pset(32, "PAT_ALL")
            rho = masked_scale(scale, plane, 0, bounds, tile_start, mask)
            other = masked_scale(scale, plane, block_kv, bounds, tile_start + block_kv, mask)
            other_even = S.vcvt(other, "float32", mask, part=0)
            other_odd = S.vcvt(other, "float32", mask, part=1)
            even = S.vcvt(rho, "float32", mask, part=0)
            odd = S.vcvt(rho, "float32", mask, part=1)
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
                        reconstruct(u, even, odd, mask, full),
                        out0,
                        T.int32(((kv_columns + 1) << 16) | 1),
                        mask,
                        update=True,
                    )
                    out1 = S.vsstb(
                        reconstruct(v, other_even, other_odd, mask, full),
                        out1,
                        T.int32(((kv_columns + 1) << 16) | 1),
                        mask,
                        update=True,
                    )

    @T.macro
    def unpack_fp16(idx, lut, dst, segment, ready, plane):
        with T.SimdVF():
            mask = S.pset(16, "PAT_ALL")
            rho_half = S.vld(ready[plane % 2, 0], "NORM")
            other_half = S.vld(ready[plane % 2, block_kv], "NORM")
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
                        S.vmul(T.reinterpret(u, "float16x128"), rho_half, mask),
                        out0,
                        T.int32(((kv_columns + 1) << 16) | 1),
                        mask,
                        update=True,
                    )
                    out1 = S.vsstb(
                        S.vmul(T.reinterpret(v, "float16x128"), other_half, mask),
                        out1,
                        T.int32(((kv_columns + 1) << 16) | 1),
                        mask,
                        update=True,
                    )

    @T.macro
    def unpack_vq(idx, lut, dst, segment, scale, plane, bounds, tile_start, unsafe, ready):
        if unsafe[0] == T.float32(0):
            unpack_fp16(idx, lut, dst, segment, ready, plane)
        else:
            unpack_fp32(idx, lut, dst, segment, scale, plane, bounds, tile_start)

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
            # Ping-pong K in L1 while Cube consumes the previous pair's second page.
            k_l1 = T.alloc_l1((2 * dim, pair_tokens), dtype)
            v_l1 = T.alloc_l1((dim, pair_tokens), dtype)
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
            codes_ub = T.alloc_shared((32, pair_tokens), "uint8")
            values_ub = T.alloc_shared((32, pair_tokens), "uint8")
            scales_ub = T.alloc_shared((2 * SCALE_LANES, pair_tokens), "bfloat16")
            ready_ub = T.alloc_shared((2, pair_tokens), dtype)
            unsafe_ub = T.alloc_shared((8,), "float32")
            bounds_ub = T.alloc_shared((16,), "int32")
            query_mean_ub = T.alloc_shared((rows,), "float32")
            buf0 = T.alloc_shared((kv_columns + 1, pair_tokens), dtype)
            T.annotate_layout({buf0: make_ascend_compact_nz_layout(buf0)})
            buf1 = T.alloc_shared((kv_columns + 1, pair_tokens), dtype)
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

            # Both sides must visit the same active splits in the same order.
            # Resident workers own one head and stride through (split, request) pairs.
            # Otherwise each block runs one split with the original skew.
            head = bx // lanes if resident else bx % heads
            # Producer/consumer flags use id and id+16 for the two vector cores.
            # Vector -> Cube: Q=6, K=0, V=2, weights=3.
            # Cube -> Vector: logits=1, weighted values=4.
            with T.Cube():
                for step in T.serial(steps):
                    pair = step * lanes + bx % lanes
                    bh = (pair % batch) * heads + head if resident else bx % (batch * heads)
                    request = bh // heads
                    split = (
                        pair // batch if resident else (bx // (batch * heads) + bh * splits // (batch * heads)) % splits
                    )
                    # A zero-length graph row can have no valid block table entries.
                    begin = T.max(0, STARTS[request])
                    split_base = split * (split_tokens // block_kv)
                    first = T.max(split_base, begin // block_kv)
                    last = T.min(split_base + split_tokens // block_kv, T.ceildiv(T.max(0, ENDS[request]), block_kv))
                    live_tiles = T.if_then_else(begin < ENDS[request], T.max(0, last - first), 0)
                    tile_count = T.if_then_else(split < splits, live_tiles, 0) if resident else live_tiles
                    if tile_count > 0:
                        T.ascend_cross_core_wait_flag(4, "PIPE_MTE1", 6)
                        T.ascend_cross_core_wait_flag(4, "PIPE_MTE1", 22)
                        T.copy(q_l1[0:block_q, 0:128], q0_l0)
                        T.copy(q_l1[0:block_q, 128:256], q1_l0)
                        for tile in T.serial(tile_count):
                            k_row = (tile // 2 % 2) * dim
                            column = tile % 2 * block_kv
                            if tile % 2 == 0:
                                T.ascend_cross_core_wait_flag(4, "PIPE_MTE1", 0)
                                T.ascend_cross_core_wait_flag(4, "PIPE_MTE1", 16)
                            T.copy(k_l1[k_row + 0 : k_row + 128, column : column + block_kv], b0_l0, transpose=True)
                            T.ascend_set_flag("MTE1_M", 0)
                            T.copy(k_l1[k_row + 128 : k_row + 256, column : column + block_kv], b1_l0, transpose=True)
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
                            if tile % 2 == 0:
                                T.ascend_cross_core_wait_flag(4, "PIPE_MTE1", 2)
                                T.ascend_cross_core_wait_flag(4, "PIPE_MTE1", 18)
                            T.ascend_wait_flag("M_MTE1", 0)
                            T.copy(v_l1[0:128, column : column + block_kv], b0_l0)
                            T.ascend_wait_flag("M_MTE1", 1)
                            T.copy(v_l1[128:256, column : column + block_kv], b1_l0)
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
                        if resident:
                            T.ascend_pipe_barrier("PIPE_ALL")

            # Drain each split before reusing its temporary storage. Only the
            # resident K/V tables stay live across iterations.
            with T.Vector() as sid:
                koff = (head * 2 + sid) * half_book
                voff = heads * 2 * half_book + koff
                if resident:
                    T.copy(BOOK[koff : koff + half_book], book_ub)
                    T.copy(BOOK[voff : voff + half_book], vbook_ub)
                    T.ascend_set_flag("MTE2_V", 0)
                    T.ascend_wait_flag("MTE2_V", 0)
                for step in T.serial(steps):
                    pair = step * lanes + bx % lanes
                    bh = (pair % batch) * heads + head if resident else bx % (batch * heads)
                    request = bh // heads
                    split = (
                        pair // batch if resident else (bx // (batch * heads) + bh * splits // (batch * heads)) % splits
                    )
                    # A zero-length graph row can have no valid block table entries.
                    begin = T.max(0, STARTS[request])
                    split_base = split * (split_tokens // block_kv)
                    first = T.max(split_base, begin // block_kv)
                    last = T.min(split_base + split_tokens // block_kv, T.ceildiv(T.max(0, ENDS[request]), block_kv))
                    live_tiles = T.if_then_else(begin < ENDS[request], T.max(0, last - first), 0)
                    tile_count = T.if_then_else(split < splits, live_tiles, 0) if resident else live_tiles
                    if tile_count > 0:
                        q_begin = sid * query_stride
                        T.copy(Q[bh, q_begin : q_begin + active_rows, 0:dim], subtotal[0:active_rows, 0:dim])
                        T.ascend_set_flag("MTE2_V", 3)
                        if not resident:
                            T.copy(BOOK[koff : koff + half_book], book_ub)
                        T.copy(STARTS[request : request + 1], bounds_ub[0:1])
                        T.copy(ENDS[request : request + 1], bounds_ub[8:9])
                        T.copy(MEAN[bh, q_begin : q_begin + active_rows], query_mean_ub[0:active_rows])
                        if not resident:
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
                        for half in T.unroll(2, explicit=True):
                            pos = T.if_then_else(0 + half < tile_count, tile_start + half * block_kv, tile_start)
                            page_id = T.Cast("int64", TABLE[request, T.min(pos // page_tokens, table_width - 1)])
                            p_offset = pos % page_tokens
                            T.copy(
                                KC[page_id, head, sid * 32 : (sid + 1) * 32, p_offset : p_offset + block_kv],
                                codes_ub[0:32, half * block_kv : (half + 1) * block_kv],
                            )
                            T.copy(
                                VC[page_id, head, sid * 32 : (sid + 1) * 32, p_offset : p_offset + block_kv],
                                values_ub[0:32, half * block_kv : (half + 1) * block_kv],
                            )
                            T.copy(
                                SC[page_id, head, 0:SCALE_LANES, p_offset : p_offset + block_kv],
                                scales_ub[0:SCALE_LANES, half * block_kv : (half + 1) * block_kv],
                            )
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
                        check_scales(scales_ub, unsafe_ub, 0, ready_ub, bounds_ub, tile_start)
                        T.ascend_wait_flag("V_S", 0)
                        # Alternate two 32-channel NZ buffers. MTE3 must release each
                        # stripe before the vector kernel reuses its storage two stripes later.
                        unpack_vq(codes_ub, book_ub, buf0, 0, scales_ub, 0, bounds_ub, tile_start, unsafe_ub, ready_ub)
                        T.ascend_set_flag("V_MTE3", 0)
                        T.ascend_wait_flag("V_MTE3", 0)
                        T.copy(buf0[0:kv_columns, 0:pair_tokens], k_l1[sid * 128 + 0 : sid * 128 + 32, 0:pair_tokens])
                        T.ascend_set_flag("MTE3_V", 1)
                        unpack_vq(codes_ub, book_ub, buf1, 1, scales_ub, 0, bounds_ub, tile_start, unsafe_ub, ready_ub)
                        T.ascend_set_flag("V_MTE3", 0)
                        T.ascend_wait_flag("V_MTE3", 0)
                        T.copy(buf1[0:kv_columns, 0:pair_tokens], k_l1[sid * 128 + 32 : sid * 128 + 64, 0:pair_tokens])
                        T.ascend_set_flag("MTE3_V", 3)
                        T.ascend_wait_flag("MTE3_V", 1)
                        unpack_vq(codes_ub, book_ub, buf0, 2, scales_ub, 0, bounds_ub, tile_start, unsafe_ub, ready_ub)
                        T.ascend_set_flag("V_MTE3", 0)
                        T.ascend_wait_flag("V_MTE3", 0)
                        T.copy(buf0[0:kv_columns, 0:pair_tokens], k_l1[sid * 128 + 64 : sid * 128 + 96, 0:pair_tokens])
                        T.ascend_set_flag("MTE3_V", 1)
                        T.ascend_wait_flag("MTE3_V", 3)
                        unpack_vq(codes_ub, book_ub, buf1, 3, scales_ub, 0, bounds_ub, tile_start, unsafe_ub, ready_ub)
                        T.ascend_set_flag("V_MTE3", 0)
                        T.ascend_wait_flag("V_MTE3", 0)
                        T.copy(buf1[0:kv_columns, 0:pair_tokens], k_l1[sid * 128 + 96 : sid * 128 + 128, 0:pair_tokens])
                        T.ascend_set_flag("MTE3_V", 3)
                        T.ascend_cross_core_set_flag(4, "PIPE_MTE3", 0)
                        # Each pair shares one K/V lookup. Keep both PV and softmax
                        # updates in the original order. The next K stripe overlaps
                        # the preceding PV and the second QK of this pair.
                        for pair_index in T.serial(T.ceildiv(tile_count, 2)):
                            tile = pair_index * 2
                            next_k = ((pair_index + 1) % 2) * dim
                            tile_start = (first + tile) * block_kv
                            # Two 1 KiB banks allow next-pair K and RMS loads to run
                            # while V still reads both scale columns of the current pair.
                            current_bank = (pair_index % 2) * SCALE_LANES
                            next_bank = ((pair_index + 1) % 2) * SCALE_LANES
                            next_start = (first + tile + 2) * block_kv
                            if tile + 2 < tile_count:
                                T.ascend_set_flag("V_MTE2", 0)
                                T.ascend_wait_flag("V_MTE2", 0)
                                for half in T.unroll(2, explicit=True):
                                    pos = T.if_then_else(
                                        tile + 2 + half < tile_count, next_start + half * block_kv, next_start
                                    )
                                    page_id = T.Cast(
                                        "int64", TABLE[request, T.min(pos // page_tokens, table_width - 1)]
                                    )
                                    p_offset = pos % page_tokens
                                    T.copy(
                                        KC[page_id, head, sid * 32 : (sid + 1) * 32, p_offset : p_offset + block_kv],
                                        codes_ub[0:32, half * block_kv : (half + 1) * block_kv],
                                    )
                                    T.copy(
                                        SC[page_id, head, 0:SCALE_LANES, p_offset : p_offset + block_kv],
                                        scales_ub[
                                            next_bank : next_bank + SCALE_LANES, half * block_kv : (half + 1) * block_kv
                                        ],
                                    )
                                T.ascend_set_flag("MTE2_V", 0)
                            T.ascend_wait_flag("MTE3_V", 1)
                            unpack_vq(
                                values_ub,
                                vbook_ub,
                                buf0,
                                0,
                                scales_ub,
                                current_bank + 1,
                                bounds_ub,
                                tile_start,
                                unsafe_ub,
                                ready_ub,
                            )
                            T.ascend_set_flag("V_MTE3", 0)
                            T.ascend_wait_flag("V_MTE3", 0)
                            T.copy(
                                buf0[0:kv_columns, 0:pair_tokens], v_l1[sid * 128 + 0 : sid * 128 + 32, 0:pair_tokens]
                            )
                            T.ascend_set_flag("MTE3_V", 1)
                            T.ascend_wait_flag("MTE3_V", 3)
                            unpack_vq(
                                values_ub,
                                vbook_ub,
                                buf1,
                                1,
                                scales_ub,
                                current_bank + 1,
                                bounds_ub,
                                tile_start,
                                unsafe_ub,
                                ready_ub,
                            )
                            T.ascend_set_flag("V_MTE3", 0)
                            T.ascend_wait_flag("V_MTE3", 0)
                            T.copy(
                                buf1[0:kv_columns, 0:pair_tokens], v_l1[sid * 128 + 32 : sid * 128 + 64, 0:pair_tokens]
                            )
                            T.ascend_set_flag("MTE3_V", 3)
                            T.ascend_wait_flag("MTE3_V", 1)
                            unpack_vq(
                                values_ub,
                                vbook_ub,
                                buf0,
                                2,
                                scales_ub,
                                current_bank + 1,
                                bounds_ub,
                                tile_start,
                                unsafe_ub,
                                ready_ub,
                            )
                            T.ascend_set_flag("V_MTE3", 0)
                            T.ascend_wait_flag("V_MTE3", 0)
                            T.copy(
                                buf0[0:kv_columns, 0:pair_tokens], v_l1[sid * 128 + 64 : sid * 128 + 96, 0:pair_tokens]
                            )
                            if tile + 2 < tile_count:
                                T.ascend_set_flag("MTE3_V", 1)
                            T.ascend_wait_flag("MTE3_V", 3)
                            unpack_vq(
                                values_ub,
                                vbook_ub,
                                buf1,
                                3,
                                scales_ub,
                                current_bank + 1,
                                bounds_ub,
                                tile_start,
                                unsafe_ub,
                                ready_ub,
                            )
                            # All V stripes have consumed the old codes.
                            if tile + 2 < tile_count:
                                T.ascend_set_flag("V_MTE2", 1)
                                T.ascend_wait_flag("V_MTE2", 1)
                                for half in T.unroll(2, explicit=True):
                                    pos = T.if_then_else(
                                        tile + 2 + half < tile_count, next_start + half * block_kv, next_start
                                    )
                                    page_id = T.Cast(
                                        "int64", TABLE[request, T.min(pos // page_tokens, table_width - 1)]
                                    )
                                    p_offset = pos % page_tokens
                                    T.copy(
                                        VC[page_id, head, sid * 32 : (sid + 1) * 32, p_offset : p_offset + block_kv],
                                        values_ub[0:32, half * block_kv : (half + 1) * block_kv],
                                    )
                                T.ascend_set_flag("MTE2_V", 1)
                            T.ascend_set_flag("V_MTE3", 0)
                            T.ascend_wait_flag("V_MTE3", 0)
                            T.copy(
                                buf1[0:kv_columns, 0:pair_tokens], v_l1[sid * 128 + 96 : sid * 128 + 128, 0:pair_tokens]
                            )
                            if tile + 2 < tile_count:
                                T.ascend_set_flag("MTE3_V", 3)
                            T.ascend_cross_core_set_flag(4, "PIPE_MTE3", 2)
                            if tile + 2 < tile_count:
                                # The previous guard is dead after the last V unpack.
                                # Queue softmax and its P transfer before waiting on Scalar.
                                T.ascend_wait_flag("MTE2_V", 0)
                                check_scales(scales_ub, unsafe_ub, next_bank, ready_ub, bounds_ub, next_start)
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
                            if tile + 2 < tile_count:
                                T.ascend_wait_flag("MTE2_V", 1)
                                T.ascend_wait_flag("V_S", 0)
                                T.ascend_wait_flag("MTE3_V", 1)
                                unpack_vq(
                                    codes_ub,
                                    book_ub,
                                    buf0,
                                    0,
                                    scales_ub,
                                    next_bank,
                                    bounds_ub,
                                    next_start,
                                    unsafe_ub,
                                    ready_ub,
                                )
                                T.ascend_set_flag("V_MTE3", 0)
                                T.ascend_wait_flag("V_MTE3", 0)
                                T.copy(
                                    buf0[0:kv_columns, 0:pair_tokens],
                                    k_l1[next_k + sid * 128 + 0 : next_k + sid * 128 + 32, 0:pair_tokens],
                                )
                                T.ascend_set_flag("MTE3_V", 1)
                                T.ascend_wait_flag("MTE3_V", 3)
                                unpack_vq(
                                    codes_ub,
                                    book_ub,
                                    buf1,
                                    1,
                                    scales_ub,
                                    next_bank,
                                    bounds_ub,
                                    next_start,
                                    unsafe_ub,
                                    ready_ub,
                                )
                                T.ascend_set_flag("V_MTE3", 0)
                                T.ascend_wait_flag("V_MTE3", 0)
                                T.copy(
                                    buf1[0:kv_columns, 0:pair_tokens],
                                    k_l1[next_k + sid * 128 + 32 : next_k + sid * 128 + 64, 0:pair_tokens],
                                )
                                T.ascend_set_flag("MTE3_V", 3)
                            T.ascend_cross_core_wait_flag(4, "PIPE_V", 4)
                            if tile + 1 < tile_count:
                                T.ascend_cross_core_wait_flag(4, "PIPE_V", 1)
                                softmax128(
                                    score,
                                    prob_half,
                                    query_mean_ub,
                                    bounds_ub,
                                    tile_start + block_kv,
                                    maximum,
                                    denominator,
                                    output,
                                    subtotal,
                                )
                                T.ascend_set_flag("V_MTE3", 2)
                                T.ascend_wait_flag("V_MTE3", 2)
                                T.dual_copy(prob_half[0:rows, 0:block_kv], p_l1)
                                T.ascend_cross_core_set_flag(4, "PIPE_MTE3", 3)
                                if tile + 2 < tile_count:
                                    T.ascend_wait_flag("MTE3_V", 1)
                                    unpack_vq(
                                        codes_ub,
                                        book_ub,
                                        buf0,
                                        2,
                                        scales_ub,
                                        next_bank,
                                        bounds_ub,
                                        next_start,
                                        unsafe_ub,
                                        ready_ub,
                                    )
                                    T.ascend_set_flag("V_MTE3", 0)
                                    T.ascend_wait_flag("V_MTE3", 0)
                                    T.copy(
                                        buf0[0:kv_columns, 0:pair_tokens],
                                        k_l1[next_k + sid * 128 + 64 : next_k + sid * 128 + 96, 0:pair_tokens],
                                    )
                                    T.ascend_set_flag("MTE3_V", 1)
                                    T.ascend_wait_flag("MTE3_V", 3)
                                    unpack_vq(
                                        codes_ub,
                                        book_ub,
                                        buf1,
                                        3,
                                        scales_ub,
                                        next_bank,
                                        bounds_ub,
                                        next_start,
                                        unsafe_ub,
                                        ready_ub,
                                    )
                                    T.ascend_set_flag("V_MTE3", 0)
                                    T.ascend_wait_flag("V_MTE3", 0)
                                    T.copy(
                                        buf1[0:kv_columns, 0:pair_tokens],
                                        k_l1[next_k + sid * 128 + 96 : next_k + sid * 128 + 128, 0:pair_tokens],
                                    )
                                    T.ascend_set_flag("MTE3_V", 3)
                                    T.ascend_cross_core_set_flag(4, "PIPE_MTE3", 0)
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
                            final_lse[0:rows],
                            LSE[(bh * splits + split) * block_q : (bh * splits + split + 1) * block_q],
                        )
                        if resident:
                            T.ascend_pipe_barrier("PIPE_ALL")

    return main
