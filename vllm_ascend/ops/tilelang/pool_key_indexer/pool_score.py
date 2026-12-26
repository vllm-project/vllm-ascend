# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# mypy: disable-error-code=valid-type

from contextlib import nullcontext

import tilelang
import tilelang.ascend.language as T

from .pool_cache_layout import HEAD_DIM, NUM_HEADS, SCORE_CORES, SCORE_TILE_WIDTH

_GEMM_STAGES = 2


def _fits_score_pipeline(bundles: int, capacity: int) -> bool:
    return bundles * capacity <= SCORE_CORES * _GEMM_STAGES * SCORE_TILE_WIDTH


def compile_pool_scores(
    page,
    pool,
    selected,
    buffer_rows,
    key_stride,
    scale_stride,
    splits,
    split_history=True,
    prefetch=True,
    has_hint=False,
    short_history=False,
    has_prefix=False,
):
    heads, dim, width, cores = NUM_HEADS, HEAD_DIM, SCORE_TILE_WIDTH, SCORE_CORES
    half = buffer_rows // 2
    prefetch = prefetch and hasattr(T, "Stage")
    separate_single = prefetch and split_history and not has_prefix and hasattr(T, "annotate_manual_multi_buffer")
    stage = T.Stage if prefetch else nullcontext
    gemm_stage = _GEMM_STAGES
    reduce_stage = gemm_stage + 1
    # Keep the scale paired with its K tile until the vector subblocks consume it.
    input_buffers = reduce_stage + 1
    probe_width = 4
    tokens, requests, columns, pages, rows, capacity = [
        T.dynamic(name) for name in ("tokens", "requests", "columns", "pages", "rows", "capacity")
    ]

    hint_size = T.dynamic("hint_size") if has_prefix else 1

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
    def work_owner(Prefix, start, stop, work):
        lo = T.alloc_var("int32", init=start)
        hi = T.alloc_var("int32", init=stop - 1)
        while lo < hi:
            mid = (lo + hi) // 2
            if Prefix[mid + 2] <= work:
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
        for part in T.unroll(width // page, explicit=has_prefix):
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
        Uniform: T.Tensor((hint_size,), "int64"),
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
            group = group_rows if split_history and not has_prefix else buffer_rows
            groups = T.ceildiv(rows, group)
            begin_bundle = T.alloc_var("int32", init=worker * groups // cores)
            end_bundle = T.alloc_var("int32", init=T.ceildiv((worker + 1) * groups, cores))
            first_row = T.alloc_var("int32", init=-1)
            last_row = T.alloc_var("int32", init=-1)
            left_tile = T.alloc_var("int32", init=0)
            right_tile = T.alloc_var("int32", init=0)
            partitioned = T.alloc_var("bool", init=False)
            even = T.alloc_var("bool", init=groups == 1)
            if split_history:
                # A metadata hint can only change the partition, never the visibility of a row.
                if has_hint:
                    if Uniform[0] != 0:
                        even = True
                    if has_prefix:
                        # Prefix entries describe requests, not fixed-width groups.
                        if not even and Uniform[1] == 0:
                            partitioned = True
                            # Every request fits in a group. For row r, its owner lies
                            # between r // group and (r + unused rows) // group.
                            slack = requests * group - T.cast(Ends[requests - 1], "int32")
                            base = T.alloc_var("int32", init=0)
                            stop_req = T.alloc_var("int32", init=requests)
                            if offset > 0:
                                base = request_for(
                                    Ends, offset, offset // group, T.min(requests - 1, (offset + slack) // group)
                                )
                            if offset + rows < tokens:
                                final = offset + rows - 1
                                stop_req = (
                                    request_for(
                                        Ends, final, final // group, T.min(requests - 1, (final + slack) // group)
                                    )
                                    + 1
                                )
                            origin_work = T.alloc_var("int64", init=Uniform[base + 1])
                            volume = Uniform[stop_req + 1] - origin_work
                            begin_work = origin_work + volume * worker // cores
                            stop_work = origin_work + volume * (worker + 1) // cores
                            if begin_work < stop_work:
                                left_req = work_owner(Uniform, base, stop_req, begin_work)
                                right_req = work_owner(Uniform, left_req, stop_req, stop_work - 1)
                                begin_bundle = left_req
                                end_bundle = right_req + 1
                                left_tile = T.cast(begin_work - Uniform[left_req + 1], "int32")
                                right_tile = T.if_then_else(
                                    stop_work == Uniform[right_req + 2],
                                    capacity // width * half,
                                    T.cast(stop_work - Uniform[right_req + 1], "int32"),
                                )
                            else:
                                end_bundle = 0
                elif prefetch:
                    # Only aligned, full groups can use the standalone uniform split.
                    if groups > 1 and tokens == requests * group and offset == 0 and rows == tokens:
                        even = True
                        # Even a full table fits within the prefetch depth once the request boundaries align.
                        if short_history:
                            for req_id in T.serial(requests):
                                if Ends[req_id] != (req_id + 1) * group:
                                    even = False
                        else:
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
                if not even and not partitioned:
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
            else:
                begin_bundle = worker // splits
                end_bundle = groups
            bundle_stride = 1 if split_history else cores // splits
            for bundle in T.serial(begin_bundle, end_bundle, bundle_stride):
                first = T.if_then_else(partitioned, offset, offset + bundle * group)
                limit = T.if_then_else(partitioned, offset + rows, T.min(offset + rows, first + group))
                lo = T.alloc_var("int32", init=bundle)
                last = T.alloc_var("int32", init=bundle)
                if not partitioned:
                    if has_prefix and even and groups > 1:
                        # The uniform hint proves that every request has the same row count.
                        stride = tokens // requests
                        lo = first // stride
                        last = (limit - 1) // stride
                    else:
                        lo = request_for(Ends, first, 0, requests - 1)
                        last = lo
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
                            if split_history:
                                if has_prefix:
                                    if partitioned:
                                        # Both sides of a chunk cut use the full request's pair count.
                                        pairs = T.ceildiv(req_end - req_start, 2)
                                        if req == begin_bundle:
                                            first_row = start
                                            left_tile = left_tile // pairs
                                        if req == end_bundle - 1:
                                            last_row = end
                                            right_tile = right_tile // pairs
                                first_tile = T.if_then_else(
                                    even,
                                    T.if_then_else(
                                        bundle == begin_bundle, tiles * (worker * groups % cores) // cores, 0
                                    ),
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
                            else:
                                first_tile = worker % splits
                                last_tile = tiles
                            tile_stride = 1 if split_history else splits
                            count = T.ceildiv(T.max(0, last_tile - first_tile), tile_stride)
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
                                        tile = first_tile + step * tile_stride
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

    return tilelang.compile(pool_scores, target="ascend", execution_backend="tvm_ffi")
