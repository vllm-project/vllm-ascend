# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# mypy: disable-error-code=valid-type

from contextlib import nullcontext

from .pool_cache_layout import (
    HEAD_DIM,
    MAX_SCORE_ROWS,
    NUM_HEADS,
    POOL_SIZE,
    SCORE_CORES,
    SCORE_TILE_WIDTH,
    TOKEN_TOPK,
    VECTOR_CORES,
)

_GEMM_STAGES = 2


def make_pool_factors():
    import tilelang.ascend.language as T

    tokens = T.dynamic("tokens")
    threads = 128
    rows = threads // NUM_HEADS

    @T.prim_func
    def pool_factors(
        W: T.Tensor((tokens, NUM_HEADS), "bfloat16"),
        QScale: T.Tensor((tokens, NUM_HEADS), "float32"),
        Factors: T.Tensor((tokens, NUM_HEADS), "float32"),
    ):
        with T.Kernel(VECTOR_CORES) as core:
            for task in T.serial(core, T.ceildiv(tokens, rows), VECTOR_CORES):
                with T.SimtVF(threads=threads):
                    for lane in T.Parallel(threads):
                        r = task * rows + lane // NUM_HEADS
                        h = lane % NUM_HEADS
                        if r < tokens:
                            scale = QScale[r, h]
                            Factors[r, h] = T.cast(W[r, h], "float32") * T.if_then_else(scale == 0, 1.0, scale)

    return pool_factors


def make_pool_scores(page, key_stride, scale_stride):
    import tilelang.ascend.language as T

    heads, dim, width, cores = NUM_HEADS, HEAD_DIM, SCORE_TILE_WIDTH, SCORE_CORES
    pool, selected, buffer_rows = POOL_SIZE, TOKEN_TOPK // POOL_SIZE, MAX_SCORE_ROWS
    half = buffer_rows // 2
    prefetch = hasattr(T, "Stage")
    separate_single = prefetch and hasattr(T, "annotate_manual_multi_buffer")
    stage = T.Stage if prefetch else nullcontext
    gemm_stage = _GEMM_STAGES
    reduce_stage = gemm_stage + 1
    # Keep the scale paired with its K tile until the vector subblocks consume it.
    input_buffers = reduce_stage + 1
    probe_width = 4
    tokens, requests, columns, pages, rows, capacity = [
        T.dynamic(name) for name in ("tokens", "requests", "columns", "pages", "rows", "capacity")
    ]

    @T.macro
    def fragment_cost(Pos, start, end):
        # The two vector subblocks consume a pair of rows even for an odd tail.
        # A positive estimate keeps every fragment covered for arbitrary positions.
        last = T.alloc_var("int64", init=Pos[end - 1])
        pools = T.cast(T.min(T.max(last, 0), 2147483646) + 1, "int32") // pool
        blocks = T.ceildiv(T.min(capacity, pools), width)
        return T.max(1, blocks) * T.ceildiv(end - start, 2)

    @T.macro
    def request_for(Ends, row, lower, upper):
        lo = T.alloc_var("int32", init=lower)
        hi = T.alloc_var("int32", init=upper)
        while lo < hi:
            mid = (lo + hi) // 2
            if Ends[mid] <= row:
                lo = mid + 1
            else:
                hi = mid
        return lo

    @T.macro
    def score_tile(
        K,
        Scale,
        Table,
        Scores,
        keys,
        scales,
        k_tile,
        q_tile,
        dot,
        values,
        visibility,
        factors,
        result,
        req,
        tile_rows,
        rows_per_sid,
        sid,
        live_rows,
        first_output,
        offset,
        tile,
        stage,
        version,
    ):
        for part in T.unroll(width // page, explicit=False):
            logical = (tile * width) // page + part
            physical = T.alloc_var("int32", init=-1)
            if logical < columns:
                physical = Table[req, logical]
            if physical >= 0 and physical < pages:
                T.copy(K[T.cast(physical, "int64"), :, :], keys[part * page : (part + 1) * page, :])
                T.copy(Scale[T.cast(physical, "int64"), :], scales[part * page : (part + 1) * page])
            else:
                T.fill(keys[part * page : (part + 1) * page, :], 0)
                T.fill(scales[part * page : (part + 1) * page], -1.0)
        with stage(gemm_stage):
            T.copy(keys, k_tile)
            T.gemm(
                q_tile[:tile_rows, :],
                k_tile,
                dot[version, :tile_rows, :],
                transpose_B=True,
                clear_accum=True,
            )
        with stage(reduce_stage):
            T.dual_copy(dot[version, :tile_rows, :], values[: rows_per_sid * heads, :])
        if live_rows > 0:
            with stage(reduce_stage), T.SimdVF():
                for i in T.serial(live_rows):
                    local = sid * rows_per_sid + i
                    visible = T.simd.vld(visibility[local], "BRC_B32")
                    partial_sum = T.simd.alloc_local(4 * (width // 64), "float32")
                    for slot in T.unroll(4 * (width // 64)):
                        partial_sum[slot] = T.simd.vdup(0.0, "float32")
                    for group_h in T.serial(heads // 4):
                        for k in T.unroll(4):
                            h = group_h * 4 + k
                            weight = T.simd.vld(factors[local, h], "BRC_B32")
                            for v in T.unroll(width // 64):
                                value = T.simd.vmaxs(T.simd.vld(values[i * heads + h, v * 64]), 0.0)
                                T.simd.vmula(partial_sum[v * 4 + k], weight, value)
                    for v in T.unroll(width // 64):
                        total = T.simd.vadd(
                            T.simd.vadd(partial_sum[v * 4], partial_sum[v * 4 + 1]),
                            T.simd.vadd(partial_sum[v * 4 + 2], partial_sum[v * 4 + 3]),
                        )
                        scale = T.simd.vld(scales[v * 64])
                        valid = T.simd.vcmp(T.simd.vci(tile * width + v * 64, "int32"), visible, op="lt")
                        val = T.simd.vsel(
                            T.simd.vmul(total, scale),
                            T.simd.vdup(-T.infinity("float32"), "float32"),
                            T.simd.vcmps(scale, 0.0, op="ge"),
                        )
                        T.simd.vsts(
                            result[i, v * 64],
                            T.simd.vsel(val, T.simd.vdup(-T.infinity("float32"), "float32"), valid),
                        )
            with stage(reduce_stage + 1):
                T.copy(
                    result[:live_rows, :],
                    Scores[
                        first_output - offset : first_output - offset + live_rows,
                        tile * width : (tile + 1) * width,
                    ],
                )

    @T.prim_func
    def pool_scores(
        Q: T.Tensor((tokens, heads, dim), "float8_e4m3fn"),
        K: T.StridedTensor((pages, page, dim), (key_stride, dim, 1), "float8_e4m3fn"),
        W: T.Tensor((tokens, heads), "float32"),
        Scale: T.StridedTensor((pages, page), (scale_stride, 1), "float32"),
        Table: T.Tensor((requests, columns), "int32"),
        Ends: T.Tensor((requests,), "int64"),
        Pos: T.Tensor((tokens,), "int64"),
        Scores: T.Tensor((rows, capacity), "float32"),
        offset: T.int32,
        group_rows: T.int32,
    ):
        with T.MixedKernel(cores, sids=2) as (worker, sid):
            q_rows = T.reshape(Q, (tokens * heads, dim))
            query = T.alloc_l1((buffer_rows * heads, dim), "float8_e4m3fn")
            keys = T.alloc_l1((width, dim), "float8_e4m3fn")
            q_tile = T.alloc_l0a((buffer_rows * heads, dim), "float8_e4m3fn")
            k_tile = T.alloc_l0b((width, dim), "float8_e4m3fn")
            if separate_single:
                # Sharing the two L0C slots keeps a separate single-tile branch within L0C capacity.
                dot = T.alloc_l0c((2, buffer_rows * heads, width), "float32")
                T.annotate_manual_multi_buffer(dot)
            else:
                dot = T.alloc_l0c((1, buffer_rows * heads, width), "float32")
            values = T.alloc_shared((half * heads, width), "float32")
            factors = T.alloc_shared((buffer_rows, heads), "float32")
            scales = T.alloc_shared((width,), "float32")
            result = T.alloc_shared((half, width), "float32")
            visibility = T.alloc_shared((buffer_rows,), "int32")
            if separate_single:
                T.annotate_buffer_versions(
                    {keys: input_buffers, k_tile: 2, values: 2, scales: input_buffers, result: 2}
                )
            elif prefetch:
                T.annotate_buffer_versions(
                    {keys: input_buffers, k_tile: 2, dot: 2, values: 2, scales: input_buffers, result: 2}
                )
            else:
                T.annotate_buffer_versions({keys: 2, k_tile: 2, dot: 2, values: 2, scales: 2})
            # A shared buffer only bounds storage. Keep the planner's row boundaries on every replay.
            group = group_rows
            groups = T.ceildiv(rows, group)
            begin_bundle = T.alloc_var("int32", init=worker * groups // cores)
            end_bundle = T.alloc_var("int32", init=T.ceildiv((worker + 1) * groups, cores))
            first_row = T.alloc_var("int32", init=-1)
            last_row = T.alloc_var("int32", init=-1)
            left_tile = T.alloc_var("int32", init=0)
            right_tile = T.alloc_var("int32", init=0)
            even = T.alloc_var("bool", init=groups == 1)
            # Only aligned, full groups can use the standalone uniform split.
            if groups > 1 and tokens == requests * group and offset == 0 and rows == tokens:
                even = True
                anchor = T.alloc_var("int64", init=Pos[group - 1])
                span = width * pool
                lower = (anchor + 1 - pool) // span * span + pool - 1
                for wave in T.serial(T.ceildiv(requests, probe_width)):
                    for lane in T.unroll(probe_width, explicit=True):
                        req_id = T.min(wave * probe_width + lane, requests - 1)
                        stop = (req_id + 1) * group
                        position = T.alloc_var("int64", init=Pos[stop - 1])
                        if Ends[req_id] != stop or position < lower or position >= lower + span:
                            even = False
            if not even:
                origin = request_for(Ends, offset, 0, requests - 1)
                # The score workspace limits the sum to rows * capacity / width,
                # so multiplying by the core count also fits in int32.
                total = T.alloc_var("int32", init=0)
                pos = T.alloc_var("int32", init=offset)
                req_idx = T.alloc_var("int32", init=origin)
                while pos < offset + rows and req_idx < requests:
                    stop = T.min(T.cast(Ends[req_idx], "int32"), offset + rows)
                    while pos < stop:
                        next_pos = T.min(stop, pos + group - (pos - offset) % group)
                        total = total + fragment_cost(Pos, pos, next_pos)
                        pos = next_pos
                    req_idx = req_idx + 1
                # Both neighbours round a shared boundary down to a whole tile.
                left = worker * total // cores
                right = (worker + 1) * total // cores
                pos = offset
                req_idx = origin
                cursor = T.alloc_var("int32", init=0)
                end_bundle = 0
                while cursor < right and req_idx < requests:
                    stop = T.min(T.cast(Ends[req_idx], "int32"), offset + rows)
                    while pos < stop and cursor < right:
                        next_pos = T.min(stop, pos + group - (pos - offset) % group)
                        cost = fragment_cost(Pos, pos, next_pos)
                        pairs = T.ceildiv(next_pos - pos, 2)
                        if cursor <= left and left < cursor + cost:
                            begin_bundle = (pos - offset) // group
                            first_row = pos
                            left_tile = (left - cursor) // pairs
                        if right <= cursor + cost:
                            end_bundle = (pos - offset) // group + 1
                            last_row = next_pos
                            right_tile = T.if_then_else(
                                right == cursor + cost, capacity // width, (right - cursor) // pairs
                            )
                        cursor = cursor + cost
                        pos = next_pos
                    req_idx = req_idx + 1
                if left == right:
                    end_bundle = 0
            for bundle in T.serial(begin_bundle, end_bundle):
                first = offset + bundle * group
                limit = T.min(offset + rows, first + group)
                lo = request_for(Ends, first, 0, requests - 1)
                last = T.alloc_var("int32", init=lo)
                while last + 1 < requests and Ends[last] < limit:
                    last = last + 1
                for req in T.serial(lo, last + 1):
                    req_start = T.alloc_var("int32", init=0)
                    if req > 0:
                        req_start = T.cast(Ends[req - 1], "int32")
                    req_end = T.cast(Ends[req], "int32")
                    start = T.max(first, req_start)
                    end = T.min(limit, req_end)
                    if start < end and (first_row < 0 or start >= first_row) and (last_row < 0 or end <= last_row):
                        max_pools = T.alloc_var("int32", init=0)
                        for idx in T.serial(start, end):
                            position = T.alloc_var("int64", init=Pos[idx])
                            safe_pos = T.if_then_else(position < 2147483647, T.max(position, -1), -1)
                            visible = T.cast((safe_pos + 1) // pool, "int32")
                            max_pools = T.max(max_pools, visible)
                            visibility[idx - start] = visible
                        if max_pools > selected:
                            rows_per_sid = T.min(half, T.ceildiv(end - start, 2))
                            tiles = T.ceildiv(T.min(capacity, max_pools), width)
                            first_tile = T.if_then_else(
                                even,
                                T.if_then_else(bundle == begin_bundle, tiles * (worker * groups % cores) // cores, 0),
                                T.if_then_else(start == first_row, left_tile, 0),
                            )
                            last_tile = T.if_then_else(
                                even,
                                T.if_then_else(
                                    bundle == end_bundle - 1,
                                    tiles * (((worker + 1) * groups - 1) % cores + 1) // cores,
                                    tiles,
                                ),
                                T.if_then_else(end == last_row, T.min(tiles, right_tile), tiles),
                            )
                            count = T.max(0, last_tile - first_tile)
                            if count > 0:
                                # Keep end - start inline so TileLang can prove the copy extents match.
                                nrows = end - start
                                T.copy(q_rows[start * heads : end * heads, :], query[: (end - start) * heads, :])
                                T.copy(W[start:end, :], factors[: end - start, :])
                                if nrows % 2 != 0:
                                    T.copy(
                                        q_rows[(end - 1) * heads : end * heads, :],
                                        query[nrows * heads : (nrows + 1) * heads, :],
                                    )
                                    T.copy(W[end - 1, :], factors[nrows, :])
                                # The L0A row stride must match the active GEMM height, including one row of
                                # padding when the two vector subblocks split an odd number of queries.
                                tile_rows = 2 * rows_per_sid * heads
                                T.copy(query[:tile_rows, :], q_tile[:tile_rows, :])
                                first_output = start + sid * rows_per_sid
                                live_rows = T.min(rows_per_sid, T.max(0, end - first_output))
                                if separate_single and count == 1:
                                    single_keys = T.alloc_l1((width, dim), "float8_e4m3fn")
                                    single_scales = T.alloc_shared((width,), "float32")
                                    single_k_tile = T.alloc_l0b((width, dim), "float8_e4m3fn")
                                    single_values = T.alloc_shared((half * heads, width), "float32")
                                    single_result = T.alloc_shared((half, width), "float32")
                                    score_tile(
                                        K,
                                        Scale,
                                        Table,
                                        Scores,
                                        single_keys,
                                        single_scales,
                                        single_k_tile,
                                        q_tile,
                                        dot,
                                        single_values,
                                        visibility,
                                        factors,
                                        single_result,
                                        req,
                                        tile_rows,
                                        rows_per_sid,
                                        sid,
                                        live_rows,
                                        first_output,
                                        offset,
                                        first_tile,
                                        nullcontext,
                                        0,
                                    )
                                else:
                                    for step in T.Pipelined(count, annotations={"enable_offset": True}):
                                        tile = first_tile + step
                                        score_tile(
                                            K,
                                            Scale,
                                            Table,
                                            Scores,
                                            keys,
                                            scales,
                                            k_tile,
                                            q_tile,
                                            dot,
                                            values,
                                            visibility,
                                            factors,
                                            result,
                                            req,
                                            tile_rows,
                                            rows_per_sid,
                                            sid,
                                            live_rows,
                                            first_output,
                                            offset,
                                            tile,
                                            stage,
                                            step % 2 if separate_single else 0,
                                        )

    return pool_scores
