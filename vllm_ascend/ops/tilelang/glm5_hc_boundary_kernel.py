# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# mypy: disable-error-code="valid-type"

import tilelang
import tilelang.ascend.language as T
from tilelang.layout import make_ascend_compact_nz_layout

_PANEL_K = 512
_VECTOR_WIDTH = 64
_PERSISTENT_CUBE_BLOCKS = 32
_PERSISTENT_VECTOR_BLOCKS = 64


@T.macro
def _split_k_gates(partial, scale, base, pre, post, logits, hidden, rms_eps, hc_eps, parts, group):
    with T.SimdVF():
        mask = T.simd.pset(32, "PAT_ALL")
        four = T.simd.pset(32, "PAT_VL4")
        eight = T.simd.pset(32, "PAT_VL8")
        sixteen = T.simd.pset(32, "PAT_VL16")
        gate_scale = T.simd.vsel(T.simd.vld(scale[0], "BRC_B32"), T.simd.vld(scale[1], "BRC_B32"), four)
        lane_scale = T.simd.vsel(gate_scale, T.simd.vld(scale[2], "BRC_B32"), eight)
        post_lanes = T.simd.vxor(T.simd.vci(0, "int32"), T.simd.vdup(4, "int32"))
        comb_lanes = T.simd.vand(T.simd.vci(8, "int32"), T.simd.vdup(_VECTOR_WIDTH - 1, "int32"))
        # A vector holds two padded partials. Combine the four independent
        # accumulators as (0 + 3) + (1 + 2), including the square sum in lane 24.
        swap = T.simd.vxor(T.simd.vci(0, "int32"), T.simd.vdup(32, "int32"))
        bias = T.simd.vld(base[0], "NORM_B32")
        one = T.simd.vdup(1.0, "float32")
        for t in T.unroll(group):
            lo = T.simd.alloc_var("float32")
            hi = T.simd.alloc_var("float32")
            lo = T.simd.vdup(0.0, "float32")
            hi = T.simd.vdup(0.0, "float32")
            for i in T.serial(parts // 4):
                lo = T.simd.vadd(lo, T.simd.vld(partial[t, i * 4, 0], "NORM_B32"))
                hi = T.simd.vadd(hi, T.simd.vld(partial[t, i * 4 + 2, 0], "NORM_B32"))
            pairs = T.simd.vadd(lo, T.simd.vselr(hi, swap))
            total = T.simd.vadd(pairs, T.simd.vselr(pairs, swap))
            squares = T.simd.vselr(total, T.simd.vdup(24, "int32"))
            denom = T.simd.vsqrt(
                T.simd.vadds(T.simd.vmuls(squares, 1.0 / (4 * hidden)), rms_eps), mask, precision="ftz_true"
            )
            inv = T.simd.vdiv(one, denom, mask, precision="ftz_true")
            mix = T.simd.vmul(total, inv)
            affine = T.simd.vadd(T.simd.vmul(mix, lane_scale), bias)
            gates = T.simd.vdiv(
                one, T.simd.vadd(one, T.simd.vexp(T.simd.vmuls(affine, -1.0), eight)), eight, precision="ftz_true"
            )
            T.simd.vsts(pre[t, 0], T.simd.vadds(gates, hc_eps), four)
            T.simd.vsts(post[t, 0], T.simd.vmuls(T.simd.vselr(gates, post_lanes), 2.0), four)
            T.simd.vsts(logits[t, 0], T.simd.vselr(affine, comb_lanes), sixteen)


@T.macro
def _prefill_gates(r, partial, scale, base, pre, post, logits, row_stats, hidden, rms_eps, hc_eps, parts, group):
    streams, coeffs = 4, 24
    with T.SimdVF():
        mask = T.simd.pset(32, "PAT_ALL")
        # Interleave independent rows without changing HCPre's accumulation order.
        s0 = T.simd.alloc_var("float32")
        s0 = T.simd.vdup(0.0, "float32")
        s1 = T.simd.alloc_var("float32")
        s1 = T.simd.vdup(0.0, "float32")
        s2 = T.simd.alloc_var("float32")
        s2 = T.simd.vdup(0.0, "float32")
        s3 = T.simd.alloc_var("float32")
        s3 = T.simd.vdup(0.0, "float32")
        for bank in T.unroll(streams):
            for j in T.serial(hidden // 64):
                d = j * 64
                v0 = T.simd.vcvt(T.simd.vld(r[0, bank, d], "UNPK_B16"), "float32", mask)
                s0 = T.simd.vadd(s0, T.simd.vmul(v0, v0))
                if group == 4:
                    v1 = T.simd.vcvt(T.simd.vld(r[1, bank, d], "UNPK_B16"), "float32", mask)
                    v2 = T.simd.vcvt(T.simd.vld(r[2, bank, d], "UNPK_B16"), "float32", mask)
                    v3 = T.simd.vcvt(T.simd.vld(r[3, bank, d], "UNPK_B16"), "float32", mask)
                    s1 = T.simd.vadd(s1, T.simd.vmul(v1, v1))
                    s2 = T.simd.vadd(s2, T.simd.vmul(v2, v2))
                    s3 = T.simd.vadd(s3, T.simd.vmul(v3, v3))
        T.simd.vsts(row_stats[0, 0], T.simd.vcadd(s0), mask, "ONEPT_B32")
        if group == 4:
            T.simd.vsts(row_stats[1, 0], T.simd.vcadd(s1), mask, "ONEPT_B32")
            T.simd.vsts(row_stats[2, 0], T.simd.vcadd(s2), mask, "ONEPT_B32")
            T.simd.vsts(row_stats[3, 0], T.simd.vcadd(s3), mask, "ONEPT_B32")
    if group == 1:
        T.clear(logits)
    with T.SimtVF(threads=32 * group):
        for tid in T.Parallel(32 * group):
            t = tid // 32
            lane = tid % 32
            if lane < coeffs:
                value = T.alloc_var("float32", init=0)
                for p in T.serial(parts):
                    value += partial[t, p, lane]
                squares = row_stats[t, 0]
                normalized = value * T.rsqrt(squares / (streams * hidden) + rms_eps)
                if lane < streams:
                    pre[t, lane] = 1.0 / (1.0 + T.exp(-(normalized * scale[0] + base[lane]))) + hc_eps
                elif lane < 2 * streams:
                    post[t, lane - streams] = 2.0 / (1.0 + T.exp(-(normalized * scale[1] + base[lane])))
                else:
                    logits[t, lane - 2 * streams] = normalized * scale[2] + base[lane]


@T.macro
def _rms_norm(collapse, row_stats, gamma, output, group, hidden, norm_eps):
    with T.SimdVF():
        for t in T.unroll(group):
            mask = T.simd.pset(32, "PAT_ALL")
            # Fold corresponding squares from both halves before the horizontal sum.
            for j in T.serial(hidden // 128):
                x0 = T.simd.vcvt(T.simd.vld(collapse[t, j * 64], "UNPK_B16"), "float32", mask)
                x1 = T.simd.vcvt(T.simd.vld(collapse[t, j * 64 + hidden // 2], "UNPK_B16"), "float32", mask)
                pair = T.simd.vadd(T.simd.vmul(x0, x0), T.simd.vmul(x1, x1))
                T.simd.vsts(row_stats[t, j], T.simd.vcadd(pair), mask, "ONEPT_B32")
    with T.SimdVF():
        for t in T.unroll(group):
            mask = T.simd.pset(32, "PAT_ALL")
            half = T.simd.pset(32, "PAT_VL32")
            squares = T.simd.vdupv(T.simd.vcadd(T.simd.vld(row_stats[t, 0], "NORM_B32"), half), mask)
            var = T.simd.vadds(T.simd.vmuls(squares, 1.0 / hidden), norm_eps)
            # Correct sqrt(1 / var) in FP32. FMA retains the two
            # residuals needed for 1 - var * inv**2 before rounding.
            rec = T.simd.alloc_var("float32")
            rec = T.simd.vdiv(T.simd.vdup(1.0, "float32"), var, mask, precision="ftz_true")
            inv = T.simd.alloc_var("float32")
            inv = T.simd.vsqrt(rec, mask, precision="ftz_true")
            zero = T.simd.vcmps(inv, 0.0, mask, "eq")
            error = T.simd.alloc_var("float32")
            error = T.simd.vdup(1.0, "float32")
            T.simd.vmula(error, T.simd.vmuls(var, -1.0), rec, mask)
            T.simd.vmula(rec, T.simd.vmuls(inv, -1.0), inv, mask)
            T.simd.vmula(error, var, rec, mask)
            T.simd.vmula(inv, T.simd.vmuls(inv, 0.5), error, mask)
            inv = T.simd.vsel(T.simd.vdup(0.0, "float32"), inv, zero)
            for j in T.serial(hidden // 64):
                d = j * 64
                value = T.simd.vcvt(T.simd.vld(collapse[t, d], "UNPK_B16"), "float32", mask)
                factor = T.simd.vcvt(T.simd.vld(gamma[d], "UNPK_B16"), "float32", mask)
                T.simd.vsts(
                    output[t, d],
                    T.simd.vcvt(T.simd.vmul(T.simd.vmul(value, inv), factor), "bfloat16", mask),
                    mask,
                    "PK_B32",
                )


@T.macro
def _sinkhorn(logits, comb, group, iterations, hc_eps):
    with T.SimdVF():
        mask = T.simd.pset(32, "PAT_VL16" if group == 1 else ("PAT_VL32" if group == 2 else "PAT_ALL"))
        # Native Sinkhorn uses pairwise row sums but adds rows in order for each column.
        lanes = T.simd.vci(0, "int32")
        adjacent_col = T.simd.vxor(lanes, T.simd.vdup(1, "int32"))
        opposite_col = T.simd.vxor(lanes, T.simd.vdup(2, "int32"))
        row0 = T.simd.vand(lanes, T.simd.vdup(~0b1100, "int32"))
        row1 = T.simd.vadd(row0, T.simd.vdup(4, "int32"))
        row2 = T.simd.vadd(row0, T.simd.vdup(8, "int32"))
        row3 = T.simd.vadd(row0, T.simd.vdup(12, "int32"))
        eps = T.simd.vdup(hc_eps, "float32")
        v = T.simd.alloc_var("float32")
        v = T.simd.vld(logits[0, 0], "NORM_B32")
        pair_max = T.simd.vmax(v, T.simd.vselr(v, adjacent_col))
        row_max = T.simd.vmax(pair_max, T.simd.vselr(pair_max, opposite_col))
        v = T.simd.vexp(T.simd.vsub(v, row_max), mask)
        row_pair = T.simd.vadd(v, T.simd.vselr(v, adjacent_col))
        v = T.simd.vadd(
            T.simd.vdiv(v, T.simd.vadd(row_pair, T.simd.vselr(row_pair, opposite_col)), mask, precision="ftz_true"), eps
        )
        col_sum = T.simd.vadd(T.simd.vselr(v, row0), T.simd.vselr(v, row1))
        col_sum = T.simd.vadd(col_sum, T.simd.vselr(v, row2))
        col_sum = T.simd.vadd(col_sum, T.simd.vselr(v, row3))
        v = T.simd.vdiv(v, T.simd.vadd(col_sum, eps), mask, precision="ftz_true")
        for _ in T.serial(iterations - 1):
            row_pair = T.simd.vadd(v, T.simd.vselr(v, adjacent_col))
            v = T.simd.vdiv(
                v,
                T.simd.vadd(T.simd.vadd(row_pair, T.simd.vselr(row_pair, opposite_col)), eps),
                mask,
                precision="ftz_true",
            )
            col_sum = T.simd.vadd(T.simd.vselr(v, row0), T.simd.vselr(v, row1))
            col_sum = T.simd.vadd(col_sum, T.simd.vselr(v, row2))
            col_sum = T.simd.vadd(col_sum, T.simd.vselr(v, row3))
            v = T.simd.vdiv(v, T.simd.vadd(col_sum, eps), mask, precision="ftz_true")
        T.simd.vsts(comb[0, 0], v, mask)


@tilelang.jit(out_idx=None, target="ascend", execution_backend="tvm_ffi")
def post_projection_kernel(HIDDEN: int, PARTS: int, PARTIAL_WIDTH: int, SQUARE_CHUNK: int):
    rows = T.dynamic("rows")
    tile_m, streams, coeffs, cube_n = 16, 4, 24, 32
    half = tile_m // 2
    split_streams = cube_n == PARTIAL_WIDTH
    persistent = SQUARE_CHUNK != _PANEL_K
    vectors = _PANEL_K // _VECTOR_WIDTH
    chunk = max(1, SQUARE_CHUNK // _VECTOR_WIDTH)
    # A single vector needs no inner accumulation. Keep the loop rolled in that case.
    block_size = chunk if chunk > 1 else vectors
    blocks = (vectors + block_size - 1) // block_size
    # Fully unroll short uniform chunks to expose independent vector loads.
    # Keep longer or partial chunks rolled to limit the instruction footprint.
    unroll_chunk = vectors % block_size == 0 and block_size < blocks
    # Two independent projections can reuse the same HCPost inputs without
    # changing the order of the contiguous K segments consumed by HCPre.
    outputs = (2 if SQUARE_CHUNK == _VECTOR_WIDTH else 1) if split_streams else streams
    tasks = PARTS // outputs if split_streams else PARTS
    width = _PANEL_K
    panels = streams * HIDDEN // (PARTS * width) if split_streams else 1
    steps = panels * outputs
    span = width * panels
    tiles_per_stream = HIDDEN // span
    # A single-vector square reduction lets both outputs share the input
    # conversions regardless of how many panels each projection spans.
    paired = outputs == 2
    panel_count = steps if paired else min(steps, 2)

    @T.prim_func
    def post_projection(
        X: T.Tensor((rows, HIDDEN), "bfloat16"),
        Residual: T.Tensor((rows, streams, HIDDEN), "bfloat16"),
        Post: T.Tensor((rows, streams), "float32"),
        Comb: T.Tensor((rows, streams, streams), "float32"),
        Weight: T.Tensor((coeffs, streams * HIDDEN), "float32"),
        Updated: T.Tensor((rows, streams, HIDDEN), "bfloat16"),
        Projection: T.Tensor((rows, PARTS, PARTIAL_WIDTH), "float32"),
    ):
        with T.MixedKernel(
            T.min(T.ceildiv(rows, tile_m) * tasks, _PERSISTENT_CUBE_BLOCKS)
            if persistent
            else T.ceildiv(rows, tile_m) * tasks,
            sids=2,
        ) as (core, sid):
            # A persistent core owns one hidden-dimension tile across all of its row blocks.
            panel_rows = steps * cube_n if persistent else cube_n
            right = T.alloc_l1((panel_rows, width), "float32")
            if persistent:
                for bank in T.serial(steps):
                    stream = core % tasks // tiles_per_stream * outputs + bank // panels
                    weight_col = stream * HIDDEN + core % tiles_per_stream * span + bank % panels * width
                    T.copy(Weight[:, weight_col : weight_col + width], right[bank * cube_n : bank * cube_n + coeffs, :])
            for wave in T.serial(
                T.ceildiv(T.ceildiv(rows, tile_m) * tasks - core, _PERSISTENT_CUBE_BLOCKS) if persistent else 1
            ):
                task = core + wave * _PERSISTENT_CUBE_BLOCKS
                row_base = task // tasks * tile_m
                part = task % tasks
                stream_start = part // tiles_per_stream * outputs
                col = part % tiles_per_stream * span
                x = T.alloc_shared((half, span), "bfloat16")
                residual = T.alloc_shared((half, streams, span), "bfloat16")
                post = T.alloc_shared((half, streams), "float32")
                comb = T.alloc_shared((half, streams, streams), "float32")
                rounded = T.alloc_shared((half, outputs, span), "bfloat16")
                cube_in = T.alloc_shared((panel_count, half + 1, width), "float32")
                T.annotate_layout({cube_in: make_ascend_compact_nz_layout(cube_in)})
                left = T.alloc_l1((tile_m, width), "float32")
                left_l0 = T.alloc_l0a((tile_m, width), "float32")
                right_l0 = T.alloc_l0b((cube_n, width), "float32")
                acc = T.alloc_l0c((tile_m, cube_n), "float32")
                second_acc = T.alloc_l0c((tile_m, cube_n), "float32")
                projected = T.alloc_shared((half, cube_n), "float32")
                square_part = T.alloc_shared((2 if paired else 1, half, cube_n - coeffs), "float32")

                first = row_base + sid * half
                valid = T.min(half, T.max(0, rows - first))
                if valid > 0:
                    T.copy(X[first : first + valid, col : col + span], x[:valid, :])
                    T.copy(Residual[first : first + valid, :, col : col + span], residual[:valid, :, :])
                    T.copy(Comb[first : first + valid, :, :], comb[:valid, :, :])
                    T.copy(Post[first : first + valid, :], post[:valid, :])
                T.set_hf32_mode("nearest_zero")
                # Each unrolled Vector-to-Cube handoff gets a distinct event.
                for slot in T.unroll(panels if paired else steps, explicit=True):
                    output_slot = 0 if paired else slot // panels
                    dst = stream_start + output_slot
                    offset = slot % panels * width
                    panel = slot * outputs if paired else slot % panel_count
                    with T.SimdVF():
                        mask = T.simd.pset(32, "PAT_ALL")
                        padding = T.simd.pset(32, "PAT_VL8")
                        for r in T.serial(valid):
                            norm_part = T.simd.alloc_var("float32")
                            if split_streams and slot % panels > 0:
                                norm_part = T.simd.vld(square_part[0, r, 0], "BRC_B32")
                            else:
                                norm_part = T.simd.vdup(0.0, "float32")
                            p = T.simd.vld(post[r, dst], "BRC_B32")
                            c0 = T.simd.vld(comb[r, 0, dst], "BRC_B32")
                            c1 = T.simd.vld(comb[r, 1, dst], "BRC_B32")
                            c2 = T.simd.vld(comb[r, 2, dst], "BRC_B32")
                            c3 = T.simd.vld(comb[r, 3, dst], "BRC_B32")
                            if paired:
                                second_norm = T.simd.alloc_var("float32")
                                if slot > 0:
                                    second_norm = T.simd.vld(square_part[1, r, 0], "BRC_B32")
                                else:
                                    second_norm = T.simd.vdup(0.0, "float32")
                                second_post = T.simd.vld(post[r, dst + 1], "BRC_B32")
                                second_c0 = T.simd.vld(comb[r, 0, dst + 1], "BRC_B32")
                                second_c1 = T.simd.vld(comb[r, 1, dst + 1], "BRC_B32")
                                second_c2 = T.simd.vld(comb[r, 2, dst + 1], "BRC_B32")
                                second_c3 = T.simd.vld(comb[r, 3, dst + 1], "BRC_B32")
                            for block in T.unroll(blocks, explicit=True):
                                square = T.simd.alloc_var("float32")
                                square = T.simd.vdup(0.0, "float32")
                                for lane in (
                                    T.unroll(block_size, explicit=True)
                                    if unroll_chunk
                                    else T.serial(block * block_size, T.min((block + 1) * block_size, vectors))
                                ):
                                    j = block * block_size + lane if unroll_chunk else lane
                                    k = offset + j * 64
                                    v = T.simd.vcvt(T.simd.vld(x[r, k], "UNPK_B16"), "float32", mask)
                                    v0 = T.simd.vcvt(T.simd.vld(residual[r, 0, k], "UNPK_B16"), "float32", mask)
                                    v1 = T.simd.vcvt(T.simd.vld(residual[r, 1, k], "UNPK_B16"), "float32", mask)
                                    v2 = T.simd.vcvt(T.simd.vld(residual[r, 2, k], "UNPK_B16"), "float32", mask)
                                    v3 = T.simd.vcvt(T.simd.vld(residual[r, 3, k], "UNPK_B16"), "float32", mask)
                                    # Match HCPost accumulation before the BF16 residual rounding.
                                    updated = T.simd.alloc_var("float32")
                                    updated = T.simd.vmul(v0, c0, mask)
                                    T.simd.vmula(updated, v3, c3, mask)
                                    T.simd.vmula(updated, v1, c1, mask)
                                    T.simd.vmula(updated, v2, c2, mask)
                                    T.simd.vmula(updated, v, p, mask)
                                    result = T.simd.vcvt(updated, "bfloat16", mask)
                                    T.simd.vsts(rounded[r, output_slot, k], result, mask, "PK_B32")
                                    value = T.simd.vcvt(result, "float32", mask)
                                    T.simd.vsstb(value, cube_in[panel, r, j * 64], (half + 1) << 16, mask)
                                    if split_streams:
                                        if chunk == 1:
                                            norm_part = T.simd.vadd(norm_part, T.simd.vcadd(T.simd.vmul(value, value)))
                                        else:
                                            square = T.simd.vadd(square, T.simd.vmul(value, value))
                                    if paired:
                                        second = T.simd.alloc_var("float32")
                                        second = T.simd.vmul(v0, second_c0, mask)
                                        T.simd.vmula(second, v3, second_c3, mask)
                                        T.simd.vmula(second, v1, second_c1, mask)
                                        T.simd.vmula(second, v2, second_c2, mask)
                                        T.simd.vmula(second, v, second_post, mask)
                                        second_bf16 = T.simd.vcvt(second, "bfloat16", mask)
                                        T.simd.vsts(rounded[r, 1, k], second_bf16, mask, "PK_B32")
                                        second_value = T.simd.vcvt(second_bf16, "float32", mask)
                                        T.simd.vsstb(
                                            second_value, cube_in[panel + 1, r, j * 64], (half + 1) << 16, mask
                                        )
                                        second_norm = T.simd.vadd(
                                            second_norm, T.simd.vcadd(T.simd.vmul(second_value, second_value))
                                        )
                                if split_streams and chunk > 1:
                                    norm_part = T.simd.vadd(norm_part, T.simd.vcadd(square))
                            if split_streams:
                                T.simd.vsts(square_part[0, r, 0], T.simd.vdupv(norm_part, mask), padding)
                            if paired:
                                T.simd.vsts(square_part[1, r, 0], T.simd.vdupv(second_norm, mask), padding)
                        # Cube consumes a full tile even when a subcore has no valid rows.
                        for r in T.serial(valid, half):
                            for j in T.serial(width // 64):
                                T.simd.vsstb(
                                    T.simd.vdup(0.0, "float32"), cube_in[panel, r, j * 64], (half + 1) << 16, mask
                                )
                                if paired:
                                    T.simd.vsstb(
                                        T.simd.vdup(0.0, "float32"),
                                        cube_in[panel + 1, r, j * 64],
                                        (half + 1) << 16,
                                        mask,
                                    )
                    T.dual_copy(cube_in[panel, :half, :], left)
                    wk = dst * HIDDEN + col + offset
                    if not persistent:
                        T.copy(Weight[:, wk : wk + width], right[:coeffs, :])
                    T.copy(left, left_l0)
                    bank_start = slot * cube_n if persistent else 0
                    T.copy(right[bank_start : bank_start + cube_n, :], right_l0)
                    T.gemm(
                        left_l0,
                        right_l0,
                        acc,
                        transpose_B=True,
                        clear_accum=slot % panels == 0 if split_streams else slot == 0,
                    )
                    # Cube and Vector write disjoint, 32-byte-aligned slices. This
                    # avoids a round trip through UB before starting the next stream.
                    count = T.min(tile_m, rows - row_base)
                    if split_streams and slot % panels == panels - 1:
                        result_part = dst * tiles_per_stream + col // span
                        T.copy(acc[:count, :coeffs], Projection[row_base : row_base + count, result_part, :coeffs])
                        if valid > 0:
                            T.copy(square_part[0, :valid, :], Projection[first : first + valid, result_part, coeffs:])
                    if paired:
                        T.dual_copy(cube_in[panel + 1, :half, :], left)
                        T.copy(left, left_l0)
                        next_bank = (panels + slot) * cube_n
                        T.copy(right[next_bank : next_bank + cube_n, :], right_l0)
                        T.gemm(left_l0, right_l0, second_acc, transpose_B=True, clear_accum=slot == 0)
                        if slot == panels - 1:
                            second_part = (dst + 1) * tiles_per_stream + col // span
                            T.copy(
                                second_acc[:count, :coeffs],
                                Projection[row_base : row_base + count, second_part, :coeffs],
                            )
                            if valid > 0:
                                T.copy(
                                    square_part[1, :valid, :], Projection[first : first + valid, second_part, coeffs:]
                                )
                T.set_hf32_mode(None)
                if valid > 0:
                    if split_streams:
                        for q in T.unroll(outputs):
                            T.copy(
                                rounded[:valid, q, :],
                                Updated[first : first + valid, stream_start + q, col : col + span],
                            )
                    else:
                        T.copy(rounded[:valid, :, :], Updated[first : first + valid, :, col : col + span])
                if not split_streams:
                    T.dual_copy(acc, projected)
                    if valid > 0:
                        T.copy(projected[:valid, :PARTIAL_WIDTH], Projection[first : first + valid, part, :])

    return post_projection


@tilelang.jit(out_idx=None, target="ascend", execution_backend="tvm_ffi")
def mix_norm_kernel(
    HIDDEN: int,
    PARTS: int,
    PARTIAL_WIDTH: int,
    ITERATIONS: int,
    RMS_EPS: float,
    HC_EPS: float,
    NORM_EPS: float,
    GROUP: int = 4,
    APPLY_NORM: bool = True,
):
    rows = T.dynamic("rows")
    streams, coeffs = 4, 24
    split_streams = coeffs < PARTIAL_WIDTH

    @T.prim_func
    def mix_norm(
        Residual: T.Tensor((rows, streams, HIDDEN), "bfloat16"),
        Projection: T.Tensor((rows, PARTS, PARTIAL_WIDTH), "float32"),
        Scale: T.Tensor((3,), "float32"),
        Base: T.Tensor((coeffs,), "float32"),
        Gamma: T.Tensor((HIDDEN,), "bfloat16"),
        Post: T.Tensor((rows, streams), "float32"),
        Comb: T.Tensor((rows, streams, streams), "float32"),
        Y: T.Tensor((rows, HIDDEN), "bfloat16"),
    ):
        with T.Kernel(T.min(T.ceildiv(rows, GROUP), _PERSISTENT_VECTOR_BLOCKS)) as core:
            for wave in T.serial(T.ceildiv(T.ceildiv(rows, GROUP) - core, _PERSISTENT_VECTOR_BLOCKS)):
                block = core + wave * _PERSISTENT_VECTOR_BLOCKS
                first = block * GROUP
                r = T.alloc_shared((GROUP, streams, HIDDEN), "bfloat16")
                partial = T.alloc_shared((GROUP, PARTS, PARTIAL_WIDTH), "float32")
                scale = T.alloc_shared((3,), "float32")
                base = T.alloc_shared((_VECTOR_WIDTH if split_streams else coeffs,), "float32")
                gamma = T.alloc_shared((HIDDEN,), "bfloat16")
                row_stats = T.alloc_shared((GROUP, 64), "float32")
                # Align each four-gate SIMD store to a 32-byte UB block.
                pre = T.alloc_shared((GROUP, 8), "float32")
                post = T.alloc_shared((GROUP, 8), "float32")
                logits = T.alloc_shared((4, 16), "float32")
                comb = T.alloc_shared((4, 16), "float32")
                collapse = T.alloc_shared((GROUP, HIDDEN), "bfloat16")
                output = T.alloc_shared((GROUP, HIDDEN), "bfloat16")

                if GROUP == 3:
                    T.clear(logits)
                if split_streams:
                    T.clear(base)
                if first + GROUP <= rows:
                    T.copy(Residual[first : first + GROUP, :, :], r)
                    T.copy(Projection[first : first + GROUP, :, :], partial)
                else:
                    for t in T.unroll(GROUP):
                        row = T.min(first + t, rows - 1)
                        T.copy(Residual[row, :, :], r[t, :, :])
                        T.copy(Projection[row, :, :], partial[t, :, :])
                T.copy(Scale, scale)
                T.copy(Base, base[:coeffs])
                if APPLY_NORM:
                    T.copy(Gamma, gamma)
                if split_streams:
                    _split_k_gates(partial, scale, base, pre, post, logits, HIDDEN, RMS_EPS, HC_EPS, PARTS, GROUP)
                else:
                    _prefill_gates(
                        r, partial, scale, base, pre, post, logits, row_stats, HIDDEN, RMS_EPS, HC_EPS, PARTS, GROUP
                    )
                _sinkhorn(logits, comb, GROUP, ITERATIONS, HC_EPS)
                with T.SimdVF():
                    for t in T.unroll(GROUP):
                        mask = T.simd.pset(32, "PAT_ALL")
                        g0 = T.simd.vld(pre[t, 0], "BRC_B32")
                        g1 = T.simd.vld(pre[t, 1], "BRC_B32")
                        g2 = T.simd.vld(pre[t, 2], "BRC_B32")
                        g3 = T.simd.vld(pre[t, 3], "BRC_B32")
                        for j in T.serial(HIDDEN // 64):
                            d = j * 64
                            r0 = T.simd.vcvt(T.simd.vld(r[t, 0, d], "UNPK_B16"), "float32", mask)
                            r1 = T.simd.vcvt(T.simd.vld(r[t, 1, d], "UNPK_B16"), "float32", mask)
                            r2 = T.simd.vcvt(T.simd.vld(r[t, 2, d], "UNPK_B16"), "float32", mask)
                            r3 = T.simd.vcvt(T.simd.vld(r[t, 3, d], "UNPK_B16"), "float32", mask)
                            total = T.simd.vadd(T.simd.vmul(r0, g0), T.simd.vmul(r1, g1))
                            total = T.simd.vadd(T.simd.vadd(total, T.simd.vmul(r2, g2)), T.simd.vmul(r3, g3))
                            rounded = T.simd.vcvt(total, "bfloat16", mask)
                            T.simd.vsts(collapse[t, d], rounded, mask, "PK_B32")
                if APPLY_NORM:
                    _rms_norm(collapse, row_stats, gamma, output, GROUP, HIDDEN, NORM_EPS)
                if first + GROUP <= rows:
                    T.copy(post[:, :streams], Post[first : first + GROUP, :])
                    T.copy(comb[:GROUP, :], Comb[first : first + GROUP, :, :])
                    if APPLY_NORM:
                        T.copy(output, Y[first : first + GROUP, :])
                    else:
                        T.copy(collapse, Y[first : first + GROUP, :])
                else:
                    valid = T.min(GROUP, T.max(0, rows - first))
                    if valid > 0:
                        T.copy(post[:valid, :streams], Post[first : first + valid, :])
                    for t in T.unroll(GROUP):
                        if first + t < rows:
                            T.copy(comb[t, :], Comb[first + t, :, :])
                            if APPLY_NORM:
                                T.copy(output[t, :], Y[first + t, :])
                            else:
                                T.copy(collapse[t, :], Y[first + t, :])

    return mix_norm
