# SPDX-License-Identifier: Apache-2.0
"""Paged NOVA-KV attention with tile-local reconstruction and online softmax."""

import math

import tilelang
import tilelang.ascend.language as T
import torch
from tilelang.ascend.language import simd as S
from tilelang.layout import make_ascend_compact_nz_layout

from vllm_ascend.quantization.methods.kv_cache.nova_kv import DECODE_QUERY_TILE, MAX_CONTEXT_TOKENS, MAX_DECODE_REQUESTS

_QUERY_TILE = DECODE_QUERY_TILE


@tilelang.jit(target="ascend")
def _build_prepare(batch_heads, groups, block_q, active_rows):
    rows = block_q // 2

    @T.prim_func
    def main(
        Q: T.Buffer((batch_heads, groups, 256), "float32"),
        MEAN: T.Buffer((batch_heads, groups), "float32"),
        PADDED: T.Buffer((batch_heads, block_q, 256), "float16"),
        PADDED_MEAN: T.Buffer((batch_heads, block_q), "float32"),
    ):
        with T.Kernel(batch_heads) as bh, T.SimtVF(threads=128):
            for g, d in T.Parallel(block_q, 256):
                source = g // rows * active_rows + g % rows
                valid = (g % rows < active_rows) & (source < groups)
                PADDED[bh, g, d] = T.if_then_else(valid, T.Cast("float16", Q[bh, source, d]), 0.0)
            for g in T.Parallel(block_q):
                source = g // rows * active_rows + g % rows
                valid = (g % rows < active_rows) & (source < groups)
                PADDED_MEAN[bh, g] = T.if_then_else(valid, MEAN[bh, source], 0.0)

    return main


@tilelang.jit(target="ascend")
def _build_merge(
    batch,
    heads,
    groups,
    splits,
    split_tokens,
    block_q,
    active_rows,
    valid_splits_only,
    reuse_weights,
    stage_partials=False,
):
    batch_heads = batch * heads

    @T.prim_func
    def main(
        PARTIAL: T.Buffer((batch_heads, splits, block_q, 256), "float32"),
        LSE: T.Buffer((batch_heads, splits, block_q), "float32"),
        OUT: T.Buffer((batch_heads, groups, 256), "float32"),
        OUT_LSE: T.Buffer((batch_heads, groups), "float32"),
        ENDS: T.Buffer((batch,), "int32"),
    ):
        with T.Kernel(batch_heads * groups) as bx:
            bh = bx // groups
            group = bx % groups
            row = group // active_rows * (block_q // 2) + group % active_rows
            split_count = splits
            if valid_splits_only:
                split_count = T.min(splits, T.ceildiv(T.max(0, ENDS[bh // heads]), split_tokens))
            if reuse_weights:
                weights = T.alloc_shared((splits,), "float32")
                norm = T.alloc_shared((8,), "float32")
                # Each row reuses one set of weights across all 256 output channels.
                partial_ub = T.alloc_shared((splits, 256), "float32")
                T.copy(PARTIAL[bh, 0:split_count, row, 0:256], partial_ub[0:split_count, 0:256])
                with T.SimtVF(threads=128):
                    for s in T.Parallel(splits):
                        weights[s] = T.if_then_else(s < split_count, LSE[bh, s, row], -T.infinity("float32"))
                with T.SimtVF(threads=1):
                    peak = T.alloc_var("float32", init=-1.0e30)
                    for s in T.serial(split_count):
                        peak = T.max(peak, weights[s])
                    denominator = T.alloc_var("float32", init=0.0)
                    for s in T.serial(split_count):
                        weight = T.exp(weights[s] - peak)
                        weights[s] = weight
                        denominator += weight
                    norm[0] = T.max(denominator, 1.0e-30)
                    OUT_LSE[bh, group] = T.if_then_else(
                        denominator > 0, peak + T.log(denominator), -T.infinity("float32")
                    )
                with T.SimdVF():
                    mask = S.pset(32, "PAT_ALL")
                    for d in range(0, 256, 64):
                        numerator = S.alloc_local((64,), "float32")
                        numerator[0] = S.vdup(T.float32(0), "float32")
                        for s in T.serial(split_count):
                            weighted = S.vmul(S.vld(weights[s], "BRC_B32"), S.vld(partial_ub[s, d], "NORM"), mask)
                            numerator[0] = S.vadd(numerator[0], weighted, mask)
                        S.vsts(
                            partial_ub[0, d], S.vdiv(numerator[0], S.vld(norm[0], "BRC_B32"), mask), mask, "NORM_B32"
                        )
                T.copy(partial_ub[0, 0:256], OUT[bh, group, 0:256])
            elif stage_partials:
                # Stage live partials in UB once per head to avoid repeated
                # global loads. Preserve the order of the generic FP32 loop.
                x = T.alloc_shared((splits, 256), "float32")
                logs = T.alloc_shared((splits, block_q), "float32")
                if split_count > 0:
                    T.copy(PARTIAL[bh, 0:split_count, row, 0:256], x[0:split_count, 0:256])
                    T.copy(LSE[bh, 0:split_count, 0:block_q], logs[0:split_count, 0:block_q])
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
                            peak = T.max(peak, LSE[bh, s, row])
                        denominator = T.alloc_var("float32", init=0.0)
                        numerator = T.alloc_var("float32", init=0.0)
                        for s in T.serial(split_count):
                            weight = T.exp(LSE[bh, s, row] - peak)
                            denominator += weight
                            numerator += weight * PARTIAL[bh, s, row, d]
                        OUT[bh, group, d] = numerator / T.max(denominator, 1.0e-30)
                        if d == 0:
                            OUT_LSE[bh, group] = T.if_then_else(
                                denominator > 0, peak + T.log(denominator), -T.infinity("float32")
                            )

    return main


@tilelang.jit(
    target="ascend",
    pass_configs={
        tilelang.PassConfigKey.TL_DISABLE_SHARED_MEMORY_REUSE: True,
    },
)
def _build_nova_fia(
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
    query_tile,
    use_query_ends,
    active_rows,
    valid_splits_only,
    fuse_logits,
    stages=1,
    num_blocks=32,
):
    """Build a persistent mixed kernel with UB-resident books and streaming NZ tiles."""
    dim = 256
    block_q = query_tile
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
    def update_softmax(x, x1, r, maximum, denominator, alpha, softmax_full, softmax_one, softmax_half, masked):
        old_max = S.vld(maximum[r], "BRC_B32")
        new_max = S.vmax(S.vdupv(S.vcmax(S.vmax(x, x1, softmax_full), softmax_full)), old_max, softmax_full)
        rescale = S.vexpdif(old_max, new_max, softmax_full)
        exponential = S.vexpdif(x, new_max, softmax_full)
        exponential1 = S.vexpdif(x1, new_max, softmax_full)
        if masked:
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

    @T.prim_func
    def main(
        Q: T.Buffer((batch * heads, block_q, dim), dtype),
        MEAN: T.Buffer((batch * heads, block_q), "float32"),
        KC: T.Buffer((pages, heads, 64, page_tokens), "uint8", strides=(page_stride, 64 * page_tokens, page_tokens, 1)),
        VC: T.Buffer((pages, heads, 64, page_tokens), "uint8", strides=(page_stride, 64 * page_tokens, page_tokens, 1)),
        SC: T.Buffer(
            (pages, heads, 3, page_tokens), "bfloat16", strides=(scale_stride, 3 * page_tokens, page_tokens, 1)
        ),
        BOOK: T.Buffer((book_elements,), dtype),
        TABLE: T.Buffer((batch, table_width), "int32"),
        STARTS: T.Buffer((batch,), "int32"),
        ENDS: T.Buffer((batch,), "int32"),
        QUERY_ENDS: T.Buffer((batch, block_q), "int32"),
        OUT: T.Buffer((batch * heads, splits, block_q, dim), "float32"),
        LSE: T.Buffer((batch * heads * splits * block_q,), "float32"),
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
            scales_ub = T.alloc_shared((3, block_kv), "bfloat16")
            bounds_ub = T.alloc_shared((16,), "int32")
            query_bounds_ub = T.alloc_shared((block_q,), "int32")
            query_mean_ub = T.alloc_shared((rows,), "float32")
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
                if valid_splits_only and splits % num_blocks == 0:
                    # Spread the active prefix of each head across a different
                    # set of cores when its split count is below the graph cap.
                    split = (split + bh * max(1, num_blocks // (batch * heads))) % splits
                request = bh // heads
                head = bh % heads
                split_start = split * split_tokens
                tile_count = T.ceildiv(
                    T.max(0, T.min(split_tokens, ENDS[request] - split_start)),
                    block_kv,
                )
                if tile_count > 0:
                    T.copy(Q[bh, 0:block_q, 0:dim], q_l1)
                    T.copy(BOOK[head * 65536 + sid * 32768 : head * 65536 + (sid + 1) * 32768], book_ub)
                    voff = (heads + head) * 65536 + sid * 32768
                    T.copy(BOOK[voff : voff + 32768], vbook_ub)
                    T.copy(STARTS[request : request + 1], bounds_ub[0:1])
                    T.copy(ENDS[request : request + 1], bounds_ub[8:9])
                    if use_query_ends:
                        T.copy(QUERY_ENDS[request, 0:block_q], query_bounds_ub[0:block_q])
                    if fuse_logits:
                        T.copy(MEAN[bh, sid * rows : (sid + 1) * rows], query_mean_ub)
                if not valid_splits_only or tile_count > 0:
                    with T.SimtVF(threads=128):
                        for r, d in T.Parallel(rows, dim):
                            output[r, d] = 0.0
                        for r in T.Parallel(rows):
                            maximum[r] = -1.0e30
                            denominator[r] = 0.0

                # Empty splits have no tiles. Only the generic merge reads their neutral partials.
                for tile in T.serial(tile_count):
                    tile_start = split * split_tokens + tile * block_kv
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
                    T.copy(SC[page, head, 0:3, offset : offset + block_kv], scales_ub)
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
                    if not fuse_logits:
                        with T.SimtVF(threads=128):
                            for r, n in T.Parallel(active_rows, block_kv):
                                pos = tile_start + n
                                query_end = ENDS[request]
                                if use_query_ends:
                                    query_end = query_bounds_ub[sid * active_rows + r]
                                valid = (pos >= STARTS[request]) & (pos < query_end)
                                score[r, n] = T.if_then_else(
                                    valid, (score[r, n] + MEAN[bh, sid * rows + r]) * softmax_scale, -1.0e30
                                )
                    with T.SimdVF():
                        softmax_full = S.pset(32, "PAT_ALL")
                        softmax_one = S.pset(32, "PAT_VL1")
                        softmax_half = S.pset(16, "PAT_ALL")
                        probability_ptr = S.make_ubuf_ptr(T.access_ptr(prob_half[0, 0], "w", rows + 1, block_kv), dtype)
                        if fuse_logits:
                            even_pos = S.vshl(S.vci(T.int32(0), "int32"), S.vdup(T.int32(1), "int32"), softmax_full)
                            odd_pos = S.vadds(even_pos, T.int32(1), softmax_full)
                            # A finite running max makes exp(-inf - max) zero, including empty rows.
                            invalid = S.vdup(-T.infinity("float32"), "float32")
                        for r in range(active_rows):
                            x, x1 = S.vld2(score[r, 0], "DINTLV_B32")
                            if fuse_logits:
                                mean = S.vld(query_mean_ub[r], "BRC_B32")
                                query_end = query_bounds_ub[sid * active_rows + r]
                                even_logits = S.vmuls(S.vadd(x, mean, softmax_full), softmax_scale, softmax_full)
                                odd_logits = S.vmuls(S.vadd(x1, mean, softmax_full), softmax_scale, softmax_full)
                                even_valid = S.pand(
                                    S.vcmps(even_pos, bounds_ub[0] - tile_start, softmax_full, op="ge"),
                                    S.vcmps(even_pos, query_end - tile_start, softmax_full, op="lt"),
                                    softmax_full,
                                )
                                odd_valid = S.pand(
                                    S.vcmps(odd_pos, bounds_ub[0] - tile_start, softmax_full, op="ge"),
                                    S.vcmps(odd_pos, query_end - tile_start, softmax_full, op="lt"),
                                    softmax_full,
                                )
                                masked_even = S.vsel(even_logits, invalid, even_valid)
                                masked_odd = S.vsel(odd_logits, invalid, odd_valid)
                                probability_ptr = S.vsstb(
                                    update_softmax(
                                        masked_even,
                                        masked_odd,
                                        r,
                                        maximum,
                                        denominator,
                                        alpha,
                                        softmax_full,
                                        softmax_one,
                                        softmax_half,
                                        False,
                                    ),
                                    probability_ptr,
                                    T.int32(((rows + 1) << 16) | 1),
                                    softmax_half,
                                    update=True,
                                )
                            else:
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
                                        True,
                                    ),
                                    probability_ptr,
                                    T.int32(((rows + 1) << 16) | 1),
                                    softmax_half,
                                    update=True,
                                )
                        for r in range(active_rows, rows):
                            probability_ptr = S.vsstb(
                                S.vdup(T.float16(0), dtype),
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
                        for r in range(active_rows):
                            factor = S.vld(alpha[r], "BRC_B32")
                            for d in range(0, dim, 64):
                                update = S.vadd(
                                    S.vmul(S.vld(output[r, d], "NORM"), factor, accumulate_full),
                                    S.vld(subtotal[r, d], "NORM"),
                                    accumulate_full,
                                )
                                S.vsts(output[r, d], update, accumulate_full, "NORM_B32")
                if not valid_splits_only or tile_count > 0:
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


class NovaKVDecodeKernel:
    """Own fixed-shape scratch and a compiled compressed-attention kernel."""

    def __init__(
        self,
        max_tokens,
        heads,
        groups,
        views,
        table,
        device,
        *,
        batch=1,
        split_tokens=1024,
        query_tile=_QUERY_TILE,
        use_query_ends=False,
        pipelined=False,
        balance_mtp=True,
        skip_interior_mask=True,
        valid_splits_only=True,
        reuse_merge_weights=True,
        stages=1,
        num_blocks=32,
        scale=1 / 16,
    ):
        if heads < 1 or not 1 <= groups <= query_tile or query_tile % 2 or not 1 <= batch <= MAX_DECODE_REQUESTS:
            raise ValueError(
                f"NOVA-KV decode requires 1..{MAX_DECODE_REQUESTS} requests and an even query tile covering all groups"
            )
        if split_tokens % 128 or split_tokens < 128:
            raise ValueError("split_tokens must be a positive multiple of 128")
        if not 1 <= max_tokens <= MAX_CONTEXT_TOKENS or stages != 1 or not 1 <= num_blocks <= 32:
            raise ValueError("NOVA-KV decode requires a positive context, one pipeline stage and 1..32 blocks")
        key, value, scales = views
        if key.shape != value.shape or key.shape[1:3] != (heads, 64):
            raise ValueError("NOVA-KV decode requires planar D256 KV")
        pages, _, _, page_tokens = key.shape
        if page_tokens % 128 or scales.shape != (pages, heads, 3, page_tokens):
            raise ValueError("NOVA-KV decode requires 128-aligned pages and three scale planes")
        if key.dtype != torch.uint8 or value.dtype != torch.uint8 or scales.dtype != torch.bfloat16:
            raise ValueError("NOVA-KV decode requires uint8 payloads and BF16 scales")
        if (
            key.stride()[1:] != (64 * page_tokens, page_tokens, 1)
            or value.stride() != key.stride()
            or scales.stride()[1:] != (3 * page_tokens, page_tokens, 1)
        ):
            raise ValueError("NOVA-KV decode requires contiguous planes within each padded page")
        if table.ndim != 2 or table.shape[0] != batch or table.shape[1] * page_tokens < max_tokens:
            raise ValueError("NOVA-KV decode block table does not cover the configured context")
        self.batch, self.heads, self.groups = batch, heads, groups
        self.query_tile = query_tile
        self.use_query_ends = use_query_ends
        self.pipelined = pipelined
        if pipelined:
            if groups != 6 or query_tile != 16 or use_query_ends or batch * heads > num_blocks:
                raise ValueError("Pipelined decode requires single-token GQA6 and one core per batch head")
            if table.dtype != torch.int32 or not table.is_contiguous():
                raise ValueError("Pipelined decode requires a contiguous INT32 block table")
            self._init_pipelined(key, scales, table, device, scale, max_tokens, split_tokens)
            return
        is_mtp3_gqa6 = use_query_ends and groups == 24 and query_tile == 32
        active_rows = 12 if is_mtp3_gqa6 and balance_mtp else query_tile // 2
        self.valid_splits_only = is_mtp3_gqa6 and valid_splits_only
        self.split_tokens = split_tokens
        self.splits = math.ceil(max_tokens / split_tokens)
        self.query = torch.empty((batch * heads, query_tile, 256), dtype=torch.float16, device=device)
        self.mean = torch.empty((batch * heads, query_tile), device=device)
        self.partial = torch.empty((batch * heads, self.splits, query_tile, 256), device=device)
        self.partial_lse = torch.empty((batch * heads, self.splits, query_tile), device=device)
        self.query_ends = torch.empty((batch, query_tile), dtype=torch.int32, device=device)
        self.output = torch.empty((batch, heads, groups, 256), device=device)
        self.lse = torch.empty((batch, heads, groups), device=device)
        self.kernel = _build_nova_fia(
            batch,
            heads,
            groups,
            key.shape[0],
            key.shape[-1],
            key.stride(0),
            scales.stride(0),
            table.shape[1],
            self.splits,
            split_tokens,
            scale,
            query_tile,
            use_query_ends,
            active_rows,
            self.valid_splits_only,
            is_mtp3_gqa6 and skip_interior_mask,
            stages,
            num_blocks,
        )
        self.prepare = _build_prepare(batch * heads, groups, query_tile, active_rows)
        self.merge = _build_merge(
            batch,
            heads,
            groups,
            self.splits,
            split_tokens,
            query_tile,
            active_rows,
            self.valid_splits_only,
            is_mtp3_gqa6 and self.splits <= 64 and reuse_merge_weights,
        )

    def _init_pipelined(self, key, scales, table, device, scale, max_tokens, split_tokens):
        from vllm_ascend.ops.tilelang.nova_kv_pipelined_decode import build_pipelined_decode

        # Fixed logical boundaries keep online softmax rounding independent
        # of core assignment. The kernel reads live lengths on every replay.
        rows = self.batch * self.heads
        self.splits = math.ceil(max_tokens / split_tokens)
        shape = (rows, self.splits, self.query_tile)
        self.partial = torch.empty((*shape, 256), dtype=torch.float32, device=device)
        self.partial_lse = torch.empty(shape, dtype=torch.float32, device=device)
        self.output = torch.empty((self.batch, self.heads, self.groups, 256), dtype=torch.float32, device=device)
        self.lse = torch.empty(self.output.shape[:-1], dtype=torch.float32, device=device)
        self.kernel = build_pipelined_decode(
            self.batch,
            self.heads,
            self.groups,
            key.shape[0],
            key.shape[-1],
            key.stride(0),
            scales.stride(0),
            table.shape[1],
            self.splits,
            split_tokens,
            scale,
        )
        # Each staged split uses (256 + 16) FP32 elements. Larger contexts
        # use the same reduction directly from device memory.
        self.merge = _build_merge(
            self.batch,
            self.heads,
            self.groups,
            self.splits,
            split_tokens,
            self.query_tile,
            3,
            True,
            False,
            self.splits <= 128,
        )

    def __call__(self, query, mean, views, books, table, starts, ends, query_ends=None):
        if books.numel() != self.heads * 65536 * 2:
            raise ValueError("Incompatible NOVA-KV decode books")
        if books.dtype != torch.float16 or not books.is_contiguous():
            raise ValueError("Prepare contiguous FP16 NOVA-KV codebooks before graph capture")
        if table.shape[0] != self.batch or starts.shape != (self.batch,) or ends.shape != (self.batch,):
            raise ValueError(
                "NOVA-KV decode request dimensions disagree: "
                f"kernel batch={self.batch}, table={tuple(table.shape)}, "
                f"starts={tuple(starts.shape)}, ends={tuple(ends.shape)}"
            )
        if self.pipelined:
            if books.shape != (2, self.heads, 64, 4, 2, 128) or query_ends is not None:
                raise ValueError("Expected prepacked K/V byte planes and a single end per request")
            if query.dtype != torch.float32 or mean.dtype != torch.float32:
                raise ValueError("Expected FP32 projected queries and means")
            if not query.is_contiguous() or not mean.is_contiguous():
                raise ValueError("Projected queries and means must be contiguous")
            self.kernel(
                query.view(-1, self.groups, 256),
                mean.view(-1, self.groups),
                *views,
                books.view(-1),
                table,
                starts,
                ends,
                self.partial,
                self.partial_lse.view(-1),
            )
            self.merge(
                self.partial,
                self.partial_lse,
                self.output.view(-1, self.groups, 256),
                self.lse.view(-1, self.groups),
                ends,
            )
            return self.output, self.lse
        if self.use_query_ends:
            if query_ends is None or query_ends.shape != (self.batch, self.query_tile):
                raise ValueError("Grouped NOVA-KV verify requires one causal end per padded query row")
        elif query_ends is None:
            query_ends = self.query_ends
        self.prepare(query.reshape(-1, self.groups, 256), mean.reshape(-1, self.groups), self.query, self.mean)
        key, value, scales = views
        self.kernel(
            self.query,
            self.mean,
            key,
            value,
            scales,
            books.view(-1),
            table,
            starts,
            ends,
            query_ends,
            self.partial,
            self.partial_lse.view(-1),
        )
        self.merge(
            self.partial, self.partial_lse, self.output.view(-1, self.groups, 256), self.lse.view(-1, self.groups), ends
        )
        return self.output, self.lse
