# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# mypy: disable-error-code=valid-type

from .pool_cache_layout import (
    _RESIDENT_POOL_CAPACITY,
    SELECT_CORES,
    SHORT_POOL_CAPACITY,
)

_REFINE_POOL_CAPACITY = 8192


def make_pool_select(pool, topk, page, splits, use_histogram, pitch, *, merge=False):
    import tilelang.ascend.language as T

    take = topk // pool
    lanes = 64
    run = max(lanes, 1 << (take - 1).bit_length())
    batch_width = 4 * run
    levels = run.bit_length() - 1
    vector_pack = pool in (2, 4, 8, 16) and topk % lanes == 0
    shift = pool.bit_length() - 1
    histogram_capacity = _RESIDENT_POOL_CAPACITY if splits == 1 else SHORT_POOL_CAPACITY
    rows, capacity, tokens, requests, columns = [
        T.dynamic(name) for name in ("rows", "capacity", "tokens", "requests", "columns")
    ]

    @T.macro
    def lane_step(value, index, lane_ids, sequence_ids, level, distance):
        stride = 1 << distance
        bit = T.simd.vdup(stride, "int32")
        partner = T.simd.vxor(lane_ids, bit)
        other = T.simd.vselr(value[0], partner)
        other_id = T.simd.vselr(index[0], partner)
        direction = T.simd.vxor(sequence_ids, T.simd.vshrs(sequence_ids, level - distance))
        high = T.simd.vcmps(T.simd.vand(direction, bit), 0, op="eq")
        swap = T.simd.psel(T.simd.vcmp(value[0], other, op="lt"), T.simd.vcmp(value[0], other, op="gt"), high)
        value[0] = T.simd.vsel(other, value[0], swap)
        index[0] = T.simd.vsel(other_id, index[0], swap)

    @T.macro
    def sort_lanes(values, indices, lane_ids, sequence_ids):
        for level in T.unroll(6):
            for j in T.unroll(level + 1):
                lane_step(values, indices, lane_ids, sequence_ids, level + 1, level - j)

    @T.macro
    def merge_pairs(values, indices, level, hop):
        with T.SimdVF():
            for pair in T.serial(run // (2 * lanes)):
                left = (pair // hop * 2 * hop + pair % hop) * lanes
                right = left + hop * lanes
                a = T.simd.vld(values[left])
                b = T.simd.vld(values[right])
                ai = T.simd.vld(indices[left])
                bi = T.simd.vld(indices[right])
                descending = T.simd.vcmps(T.simd.vdup((left >> level) & 1, "int32"), 0, op="eq")
                swap = T.simd.psel(T.simd.vcmp(a, b, op="lt"), T.simd.vcmp(a, b, op="gt"), descending)
                T.simd.vsts(values[left], T.simd.vsel(b, a, swap))
                T.simd.vsts(values[right], T.simd.vsel(a, b, swap))
                T.simd.vsts(indices[left], T.simd.vsel(bi, ai, swap))
                T.simd.vsts(indices[right], T.simd.vsel(ai, bi, swap))

    @T.macro
    def merge_level(values, indices, level):
        if use_histogram:
            # Expand the possible strides so each vector pair uses a constant divisor.
            for step in T.unroll(levels - 6, explicit=True):
                if levels - step <= level:
                    hop = 1 << (levels - step - 7)
                    merge_pairs(values, indices, level, hop)
        else:
            for outer in T.unroll(level - 6):
                hop = 1 << (level - outer - 7)
                merge_pairs(values, indices, level, hop)
        with T.SimdVF():
            li = T.simd.vci(0, "int32")
            v = T.simd.alloc_local(1, "float32")
            ix = T.simd.alloc_local(1, "int32")
            for block in T.serial(run // lanes):
                base = block * lanes
                seq = T.simd.vadds(li, base)
                v[0] = T.simd.vld(values[base])
                ix[0] = T.simd.vld(indices[base])
                for j in T.unroll(6):
                    lane_step(v, ix, li, seq, level, 5 - j)
                T.simd.vsts(values[base], v[0])
                T.simd.vsts(indices[base], ix[0])

    @T.macro
    def append_candidates(
        raw,
        raw_offset,
        best,
        pending,
        pending_ids,
        accepted,
        available,
        begin,
        count,
        buffered,
        pivot,
        attempt,
        probe=False,
    ):
        with T.SimdVF():
            li = T.simd.vci(0, "int32")
            ones = T.simd.vdup(1, "int32")
            zero = T.simd.vdup(0, "int32")
            last = T.simd.vdup(lanes - 1, "int32")
            base_dest = T.simd.alloc_local(1, "int32")
            base_dest[0] = T.simd.vdup(buffered, "int32")
            cutoff = T.simd.vld(best[take - 1], "BRC_B32")
            for block in T.serial(count // lanes):
                base = block * lanes
                ids = T.simd.vadds(li, begin + base)
                cur = T.simd.vld(raw[raw_offset + base])
                valid = T.simd.vcmps(ids, available, op="lt")
                if probe:
                    keep = T.simd.vcmp(cur, cutoff, mask=valid, op="gt")
                else:
                    high = T.simd.vcmps(cur, pivot, mask=valid, op="ge")
                    if use_histogram:
                        keep = T.simd.vcmp(cur, cutoff, mask=high, op="gt")
                    else:
                        first_pass = T.simd.vcmps(T.simd.vdup(attempt, "int32"), 0, op="eq")
                        low = T.simd.vcmps(cur, pivot, mask=valid, op="lt")
                        keep = T.simd.vcmp(cur, cutoff, mask=T.simd.psel(high, low, first_pass), op="gt")
                offset = T.simd.vusqz(keep, "int32")
                dest = T.reinterpret(T.simd.vadd(base_dest[0], offset), "uint32x64")
                if probe:
                    write = T.simd.vcmps(T.reinterpret(dest, "int32x64"), run, mask=keep, op="lt")
                else:
                    write = keep
                T.simd.vscatter(cur, pending[0], dest, write)
                T.simd.vscatter(ids, pending_ids[0], dest, write)
                inclusive = T.simd.vadd(offset, T.simd.vsel(ones, zero, keep))
                base_dest[0] = T.simd.vadd(base_dest[0], T.simd.vselr(inclusive, last))
            T.simd.vsts(accepted[0], T.simd.vadds(base_dest[0], -buffered))

    @T.macro
    def sort_run(pending, pending_ids, values, indices, ready, source_offset):
        with T.Task():
            with T.SimdVF():
                li = T.simd.vci(0, "int32")
                v = T.simd.alloc_local(1, "float32")
                ix = T.simd.alloc_local(1, "int32")
                for block in T.serial(T.ceildiv(ready, lanes)):
                    base = block * lanes
                    seq = T.simd.vadds(li, base)
                    ix[0] = T.simd.vld(pending_ids[source_offset + base])
                    valid = T.simd.vcmps(seq, ready, op="lt")
                    v[0] = T.simd.vsel(
                        T.simd.vld(pending[source_offset + base]), T.simd.vdup(-T.infinity("float32"), "float32"), valid
                    )
                    sort_lanes(v, ix, li, seq)
                    T.simd.vsts(values[base], v[0])
                    T.simd.vsts(indices[base], ix[0])
                for block in T.serial(T.ceildiv(ready, lanes), run // lanes):
                    T.simd.vsts(values[block * lanes], T.simd.vdup(-T.infinity("float32"), "float32"))
                    T.simd.vsts(indices[block * lanes], T.simd.vdup(-1, "int32"))
            for level in T.unroll(levels - 6):
                # Each completed level leaves the first power-of-two prefix in descending order.
                if ready > (lanes << level):
                    merge_level(values, indices, level + 7)

    @T.macro
    def seed_run(values, indices, best, best_ids):
        with T.SimdVF():
            for block in T.serial(run // lanes):
                base = block * lanes
                T.simd.vsts(best[base], T.simd.vld(values[base]))
                T.simd.vsts(best_ids[base], T.simd.vld(indices[base]))

    @T.macro
    def merge_run(values, indices, best, best_ids):
        # Reversing the new run pairs its smallest entries with the largest retained entries.
        with T.SimdVF():
            reverse = T.simd.vxor(T.simd.vci(0, "int32"), T.simd.vdup(lanes - 1, "int32"))
            for block in T.serial(run // lanes):
                base = block * lanes
                other = run - base - lanes
                a = T.simd.vld(best[base])
                b = T.simd.vselr(T.simd.vld(values[other]), reverse)
                ai = T.simd.vld(best_ids[base])
                bi = T.simd.vselr(T.simd.vld(indices[other]), reverse)
                swap = T.simd.vcmp(a, b, op="lt")
                T.simd.vsts(best[base], T.simd.vsel(b, a, swap))
                T.simd.vsts(best_ids[base], T.simd.vsel(bi, ai, swap))
        merge_level(best, best_ids, levels)

    @T.macro
    def scan_runs(Scores, r, part, available, best, best_ids):
        raw = T.alloc_shared((run,), "float32")
        pending = T.alloc_shared((2 * run,), "float32")
        pending_ids = T.alloc_shared((2 * run,), "int32")
        accepted = T.alloc_shared((lanes,), "int32")
        values = T.alloc_shared((run,), "float32")
        indices = T.alloc_shared((run,), "int32")
        # The scan only sees positive lengths. A remainder test breaks Ascend lowering for 128-pool runs.
        total_runs = (available - 1) // run + 1
        runs = (total_runs + splits - 1 - part) // splits
        last_run = (runs - 1) * splits + part
        active = (runs - 1) * run + T.min(run, available - last_run * run)
        pivot = T.alloc_var("float32", init=-T.infinity("float32"))
        retry = T.alloc_var("bool", init=True)
        # The first run estimates a cutoff. If too few qualifying scores survive,
        # the second pass visits just the omitted score range and retains the first run.
        for attempt in T.unroll(2):
            if retry:
                buffered = T.alloc_var("int32", init=0)
                # The final iteration drains a partially filled run after the last input tile.
                for p in T.serial(attempt, runs + 1):
                    ready = T.alloc_var("int32", init=0)
                    if p < runs:
                        begin = (p * splits + part) * run
                        count = T.min(run, T.ceildiv(available - begin, lanes) * lanes)
                        T.copy(Scores[r, begin : begin + count], raw[:count])
                        if p == 0:
                            ready = T.min(available - begin, run)
                            with T.SimdVF():
                                for block in T.serial(run // lanes):
                                    base = block * lanes
                                    T.simd.vsts(pending[base], T.simd.vld(raw[base]))
                                    T.simd.vsts(pending_ids[base], T.simd.vci(begin + base, "int32"))
                        else:
                            append_candidates(
                                raw,
                                0,
                                best,
                                pending,
                                pending_ids,
                                accepted,
                                available,
                                begin,
                                count,
                                buffered,
                                pivot,
                                attempt,
                            )
                            buffered = buffered + T.cast(accepted[0], "int32")
                            if buffered >= run:
                                ready = run
                    else:
                        ready = buffered
                    if ready > 0:
                        sort_run(pending, pending_ids, values, indices, ready, 0)
                        if p == 0:
                            seed_run(values, indices, best, best_ids)
                            if active > 4 * run:
                                rank = T.min(take - 1, (3 * take * run // 2) // active + 3)
                                pivot = best[rank]
                        else:
                            merge_run(values, indices, best, best_ids)
                        if p > 0 and buffered >= run:
                            buffered = buffered - run
                            with T.SimdVF():
                                for block in T.serial(T.ceildiv(buffered, lanes)):
                                    base = block * lanes
                                    T.simd.vsts(pending[base], T.simd.vld(pending[run + base]))
                                    T.simd.vsts(pending_ids[base], T.simd.vld(pending_ids[run + base]))
                retry = best[take - 1] < pivot

    @T.macro
    def sort_boundary(raw, codes, aligned, bucket, sample):
        with T.SimdVF():
            T.simd.vsts(sample[0], T.simd.vdup(-T.infinity("float32"), "float32"))
        with T.SimdVF():
            last = T.simd.vdup(lanes - 1, "int32")
            offset = T.simd.alloc_local(1, "int32")
            offset[0] = T.simd.vdup(0, "int32")
            for block in T.serial(aligned // lanes):
                base = block * lanes
                code = T.reinterpret(T.simd.vld(codes[base], "UNPK4_B8"), "int32x64")
                keep = T.simd.vcmps(code, bucket, op="eq")
                dest = T.simd.vadd(offset[0], T.simd.vusqz(keep, "int32"))
                T.simd.vscatter(T.simd.vld(raw[base]), sample[0], T.reinterpret(dest, "uint32x64"), keep)
                end = T.simd.vsel(T.simd.vadds(dest, 1), dest, keep)
                offset[0] = T.simd.vselr(end, last)
        with T.SimdVF():
            li = T.simd.vci(0, "int32")
            v = T.simd.alloc_local(1, "float32")
            ix = T.simd.alloc_local(1, "int32")
            v[0] = T.simd.vld(sample[0])
            ix[0] = li
            sort_lanes(v, ix, li, li)
            T.simd.vsts(sample[0], v[0])

    @T.macro
    def histogram_select(Scores, r, start, available, best, best_ids):
        raw = T.alloc_shared((histogram_capacity,), "float32")
        codes = T.alloc_shared((histogram_capacity,), "uint8")
        cdf = T.alloc_shared((256,), "uint16")
        sample = T.alloc_shared((64,), "float32")
        pending = T.alloc_shared((batch_width + run,), "float32")
        pending_ids = T.alloc_shared((batch_width + run,), "int32")
        values = T.alloc_shared((run,), "float32")
        indices = T.alloc_shared((run,), "int32")
        accepted = T.alloc_shared((lanes,), "int32")
        aligned = T.ceildiv(available, lanes) * lanes
        T.copy(Scores[r, start : start + aligned], raw[:aligned])
        hits = T.alloc_var("int32", init=run + 1)
        # With at least twice as much history as this tile, the running cutoff
        # often leaves at most one run. Count every hit, storing only the first run.
        if start >= 2 * available:
            append_candidates(
                raw, 0, best, pending, pending_ids, accepted, start + available, start, aligned, 0, 0.0, 0, True
            )
            hits = accepted[0]
        floor = T.alloc_var("float32", init=-T.infinity("float32"))
        if hits > run:
            with T.SimdVF():
                magnitude = T.simd.vabs(T.simd.vld(raw[0]))
                finite = T.simd.vcmps(magnitude, T.infinity("float32"), op="lt")
                T.simd.vsts(sample[0], T.simd.vcmax(T.simd.vsel(magnitude, T.simd.vdup(0.0, "float32"), finite)))
            reference = T.if_then_else(sample[0] > 0.0, sample[0], 1.0)
            # Use the sample to place the finite-magnitude buckets. Saturated buckets stay ordered.
            bias = T.max(0, T.min(3968, T.cast(T.reinterpret(reference, "uint32") >> 19, "int32") - 96))
            pairs = T.ceildiv(available, 256)
            with T.SimdVF():
                T.simd.vsts(codes[(pairs - 1) * 256], T.simd.vdup(0, "uint8"))
                li = T.simd.vci(0, "int32")
                for block in T.serial(aligned // lanes):
                    base = block * lanes
                    cur = T.simd.vld(raw[base])
                    fields = T.simd.vshrs(T.reinterpret(T.simd.vabs(cur), "uint32x64"), 19)
                    mag = T.simd.vmins(T.simd.vmaxs(T.simd.vadds(T.reinterpret(fields, "int32x64"), -bias), 0), 127)
                    bucket = T.simd.vsel(
                        T.simd.vsub(T.simd.vdup(127, "int32"), mag),
                        T.simd.vadds(mag, 128),
                        T.simd.vcmps(cur, 0.0, op="lt"),
                    )
                    valid = T.simd.vcmps(li, available - base, op="lt")
                    valid = T.simd.vcmps(cur, -T.infinity("float32"), mask=valid, op="gt")
                    field8 = T.simd.vsel(bucket, T.simd.vdup(0, "int32"), valid)
                    T.simd.vsts(
                        codes[base],
                        T.reinterpret(field8, "uint8x256"),
                        mask=T.simd.vcmps(li, -1, op="gt"),
                        dist="PK4_B32",
                    )
            with T.SimdVF():
                low = T.simd.alloc_local(1, "uint16")
                high = T.simd.alloc_local(1, "uint16")
                low[0] = T.simd.vdup(0, "uint16")
                high[0] = T.simd.vdup(0, "uint16")
                for pair in T.serial(pairs):
                    data = T.simd.vld(codes[pair * 256])
                    T.simd.chistv2(low[0], data, bin=0)
                    T.simd.chistv2(high[0], data, bin=1)
                T.simd.vsts(cdf[0], low[0])
                T.simd.vsts(cdf[128], high[0])
            # Padding maps to bucket zero, so rank includes the final vector's padding.
            rank = pairs * 256 - T.min(take, available) + 1
            lo = T.alloc_var("int32", init=0)
            hi = T.alloc_var("int32", init=255)
            for iteration in T.serial(8):
                mid = (lo + hi) // 2
                if T.cast(cdf[mid], "int32") < rank:
                    lo = mid + 1
                else:
                    hi = mid
            if lo > 128:
                floor = T.reinterpret(T.cast(bias + lo - 128, "uint32") << 19, "float32")
            elif lo == 128:
                floor = 0.0
            elif lo > 0:
                floor = -T.reinterpret(T.cast(bias + 128 - lo, "uint32") << 19, "float32")
            if available <= _REFINE_POOL_CAPACITY and lo > 0:
                # The CDF counts up from the lowest score, while the register is sorted in descending order.
                upper = T.cast(cdf[lo], "int32")
                if upper - T.cast(cdf[lo - 1], "int32") <= lanes:
                    sort_boundary(raw, codes, aligned, lo, sample)
                    floor = sample[upper - rank]
        if start == 0:
            with T.SimdVF():
                for block in T.serial(run // lanes):
                    T.simd.vsts(best[block * lanes], T.simd.vdup(-T.infinity("float32"), "float32"))
                    T.simd.vsts(best_ids[block * lanes], T.simd.vdup(-1, "int32"))
        buffered = T.alloc_var("int32", init=T.if_then_else(hits > run, 0, hits))
        remaining = T.alloc_var("int32", init=T.if_then_else(hits > run, aligned, 0))
        seeded = T.alloc_var("bool", init=start > 0)
        for p in T.serial(T.max(1, T.ceildiv(remaining, batch_width))):
            begin = p * batch_width
            count = T.min(batch_width, T.max(0, remaining - begin))
            if count > 0:
                append_candidates(
                    raw,
                    begin,
                    best,
                    pending,
                    pending_ids,
                    accepted,
                    start + available,
                    start + begin,
                    count,
                    buffered,
                    floor,
                    0,
                )
                buffered = buffered + T.cast(accepted[0], "int32")
            last_batch = begin + batch_width >= remaining
            runs = T.alloc_var("int32", init=T.if_then_else(last_batch, T.ceildiv(buffered, run), buffered // run))
            for batch in T.serial(runs):
                ready = T.min(run, buffered - batch * run)
                sort_run(pending, pending_ids, values, indices, ready, batch * run)
                if seeded:
                    merge_run(values, indices, best, best_ids)
                else:
                    seed_run(values, indices, best, best_ids)
                    seeded = True
            if runs > 0 and not last_batch:
                buffered = buffered - runs * run
                with T.SimdVF():
                    for block in T.serial(T.ceildiv(buffered, lanes)):
                        base = block * lanes
                        T.simd.vsts(pending[base], T.simd.vld(pending[runs * run + base]))
                        T.simd.vsts(pending_ids[base], T.simd.vld(pending_ids[runs * run + base]))

    @T.macro
    def pack_indices(Ends, Table, requests, columns, row, visible, full, available, pages, best, best_ids, out):
        req = T.alloc_var("int32", init=0)
        if full > 0 and full <= take:
            high = T.alloc_var("int32", init=requests - 1)
            while req < high:
                mid = (req + high) // 2
                if Ends[mid] <= row:
                    req = mid + 1
                else:
                    high = mid
        history = T.min(full, take) * pool
        if vector_pack and full > take and available > 0:
            with T.SimdVF():
                li = T.simd.vci(0, "int32")
                pool_lanes = T.simd.vshrs(li, shift)
                tok = T.simd.vand(li, T.simd.vdup(pool - 1, "int32"))
                minus_one = T.simd.vdup(-1, "int32")
                for j in T.serial(topk // lanes):
                    first = j * (lanes // pool)
                    base = first // lanes * lanes
                    picks = T.simd.vadds(pool_lanes, first % lanes)
                    score = T.simd.vselr(T.simd.vld(best[base]), picks)
                    pool_ids = T.simd.vselr(T.simd.vld(best_ids[base]), picks)
                    valid = T.simd.vcmps(score, -T.infinity("float32"), op="gt")
                    expanded = T.simd.vadd(T.simd.vshls(pool_ids, shift), tok)
                    T.simd.vsts(out[j * lanes], T.simd.vsel(expanded, minus_one, valid))
                tail = T.simd.vcmps(li, visible % pool, op="lt")
                T.simd.vsts(out[topk], T.simd.vsel(T.simd.vadds(li, full * pool), minus_one, tail))
                if pitch > topk + lanes:
                    T.simd.vsts(out[topk + lanes], minus_one)
        else:
            with T.SimtVF(threads=128):
                for c in T.Parallel(pitch):
                    value = T.alloc_var("int32", init=-1)
                    if c < history:
                        if full <= take:
                            logical = (c // pool) // page
                            if logical < columns:
                                phys = Table[req, logical]
                                if phys >= 0 and phys < pages:
                                    value = c
                        elif available > 0:
                            ix = c // pool
                            if best[ix] > -T.infinity("float32"):
                                value = best_ids[ix] * pool + c % pool
                    elif c - history < visible % pool:
                        value = full * pool + c - history
                    out[c] = value

    if splits == 1:

        @T.prim_func
        def pool_select(
            Scores: T.Tensor((rows, capacity), "float32"),
            Pos: T.Tensor((tokens,), "int64"),
            Ends: T.Tensor((requests,), "int64"),
            Table: T.Tensor((requests, columns), "int32"),
            Output: T.Tensor((rows, pitch), "int32"),
            offset: T.int32,
            pages: T.int32,
        ):
            with T.Kernel(SELECT_CORES) as core:
                best = T.alloc_shared((run,), "float32")
                best_ids = T.alloc_shared((run,), "int32")
                out = T.alloc_shared(((pitch + 63) // 64 * 64,), "int32")
                for r in T.serial(core, rows, SELECT_CORES):
                    row = offset + r
                    visible = T.alloc_var("int32", init=0)
                    if row < Ends[requests - 1] and Pos[row] >= 0 and Pos[row] < 2147483647:
                        visible = T.cast(Pos[row] + 1, "int32")
                    full = visible // pool
                    available = T.if_then_else(pages > 0, T.min(full, T.min(columns * page, capacity)), 0)
                    if full > take and available > 0:
                        if use_histogram:
                            # Each tile's local cutoff is a lower bound on the global top-k cutoff.
                            for start in T.serial(0, available, histogram_capacity):
                                size = T.min(histogram_capacity, available - start)
                                histogram_select(Scores, r, start, size, best, best_ids)
                        else:
                            scan_runs(Scores, r, 0, available, best, best_ids)
                    pack_indices(
                        Ends, Table, requests, columns, row, visible, full, available, pages, best, best_ids, out
                    )
                    T.copy(out[:pitch], Output[r, :])

        return pool_select

    @T.prim_func
    def pool_part(
        Scores: T.Tensor((rows, capacity), "float32"),
        Pos: T.Tensor((tokens,), "int64"),
        Ends: T.Tensor((requests,), "int64"),
        PartialValues: T.Tensor((rows, splits, run), "float32"),
        PartialIds: T.Tensor((rows, splits, run), "int32"),
        offset: T.int32,
        logical_capacity: T.int32,
    ):
        with T.Kernel(SELECT_CORES) as core:
            best = T.alloc_shared((run,), "float32")
            best_ids = T.alloc_shared((run,), "int32")
            for task in T.serial(core, rows * splits, SELECT_CORES):
                r = task // splits
                part = task % splits
                row = offset + r
                visible = T.alloc_var("int32", init=0)
                if row < Ends[requests - 1] and Pos[row] >= 0 and Pos[row] < 2147483647:
                    visible = T.cast(Pos[row] + 1, "int32")
                full = visible // pool
                available = T.min(full, logical_capacity)
                if available > SHORT_POOL_CAPACITY and part * run < available:
                    scan_runs(Scores, r, part, available, best, best_ids)
                    T.copy(best[:], PartialValues[r, part, :])
                    T.copy(best_ids[:], PartialIds[r, part, :])

    if not merge:
        return pool_part

    @T.prim_func
    def pool_merge(
        Scores: T.Tensor((rows, capacity), "float32"),
        PartialValues: T.Tensor((rows, splits, run), "float32"),
        PartialIds: T.Tensor((rows, splits, run), "int32"),
        Pos: T.Tensor((tokens,), "int64"),
        Ends: T.Tensor((requests,), "int64"),
        Table: T.Tensor((requests, columns), "int32"),
        Output: T.Tensor((rows, pitch), "int32"),
        offset: T.int32,
        pages: T.int32,
    ):
        with T.Kernel(SELECT_CORES) as core:
            values = T.alloc_shared((run,), "float32")
            indices = T.alloc_shared((run,), "int32")
            best = T.alloc_shared((run,), "float32")
            best_ids = T.alloc_shared((run,), "int32")
            out = T.alloc_shared(((pitch + 63) // 64 * 64,), "int32")
            for r in T.serial(core, rows, SELECT_CORES):
                row = offset + r
                visible = T.alloc_var("int32", init=0)
                if row < Ends[requests - 1] and Pos[row] >= 0 and Pos[row] < 2147483647:
                    visible = T.cast(Pos[row] + 1, "int32")
                full = visible // pool
                available = T.if_then_else(pages > 0, T.min(full, T.min(columns * page, capacity)), 0)
                if full > take and available > 0:
                    if available <= SHORT_POOL_CAPACITY:
                        histogram_select(Scores, r, 0, available, best, best_ids)
                    else:
                        used = T.min(splits, T.ceildiv(available, run))
                        T.copy(PartialValues[r, 0, :], best[:])
                        T.copy(PartialIds[r, 0, :], best_ids[:])
                        for j in T.serial(1, used):
                            T.copy(PartialValues[r, j, :], values[:])
                            T.copy(PartialIds[r, j, :], indices[:])
                            merge_run(values, indices, best, best_ids)
                pack_indices(Ends, Table, requests, columns, row, visible, full, available, pages, best, best_ids, out)
                T.copy(out[:pitch], Output[r, :])

    return pool_merge


def make_pool_merge(pool, topk, page, splits, use_histogram, pitch):
    return make_pool_select(pool, topk, page, splits, use_histogram, pitch, merge=True)


def split_selection(part, merge, pool, topk, page, splits):
    def select(scores, positions, ends, table, out, offset, pages):
        rows, capacity = scores.shape
        shape = (rows, splits, topk // pool)
        values = scores.new_empty(shape)
        indices = out.new_empty(shape)
        logical_capacity = min(capacity, table.shape[1] * page) if pages else 0
        part(scores, positions, ends, values, indices, offset, logical_capacity)
        merge(scores, values, indices, positions, ends, table, out, offset, pages)

    return select
