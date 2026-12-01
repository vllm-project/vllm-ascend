from __future__ import annotations

from dataclasses import dataclass

import catlass.tla as tla
import torch

from vllm_ascend.ops.catlass.qli.compile import compile_kernel
from vllm_ascend.ops.catlass.qli.quant_lightning_indexer_v2_metadata_li_ld import (
    _SCRATCH_RESERVED,
    LD_FIXED_COST,
    LD_RECORD_START,
    METADATA_ELEMENTS,
    METADATA_FIELDS,
    QUERY_ROWS,
    ROW_BASE_COST,
    S2_TILE_TOKENS,
    _qli_check_cu,
    _qli_check_cu_used,
    _qli_check_nonnegative,
)
from vllm_ascend.ops.catlass.qli.quant_lightning_indexer_v2_strict_plan import (
    CONTROL_OVERFLOW,
    CONTROL_SEG_COUNT,
    CONTROL_SLOT_COUNT,
    CONTROL_SLOTS,
    CONTROL_TASK_COUNT,
    LD_RECORD_COUNT,
    MAX_TOPK,
    S1_TASK_FIELDS,
    TASK_BATCH,
    TASK_K_BASE,
    TASK_K_LEN,
    TASK_Q_ROWS,
    TASK_Q_START,
    TASK_TILE_BEGIN,
    TASK_TILE_END,
    TASK_WORKER,
    _plan_capacities,
    _qli_plan_k_base,
    _qli_plan_offset,
    _qli_plan_row_visible,
    _qli_plan_sequence,
    _qli_plan_visible,
)

_COMPILE_OPTIONS = "--npu-arch 3510"


_PLAN_CACHE: dict[tuple, object] = {}


_GROUP_FIELDS = 5


_GROUP_BATCH = 0


_GROUP_ACTIVE = 1


_GROUP_TILES = 2


_GROUP_WEIGHT = 3


_GROUP_RUN_END = 4


@tla.jit
def _qli_ld_advance(group_cache, g, at, groups, left):
    """Advance one LD worker's greedy partition without revisiting equal rows."""
    zero = tla.Int64(0)
    one = tla.Int64(1)
    fixed = tla.Int64(LD_FIXED_COST)
    stop = zero
    while g < groups and stop == zero:
        base = g * tla.Int64(_GROUP_FIELDS)
        n = group_cache[base + tla.Int64(_GROUP_TILES)].to(tla.Int64)
        run_end = group_cache[base + tla.Int64(_GROUP_RUN_END)].to(tla.Int64)
        if n == zero:
            g = run_end
            at = zero
        else:
            weight = group_cache[base + tla.Int64(_GROUP_WEIGHT)].to(tla.Int64)
            row_cost = (n + fixed) * weight
            if at == zero and left >= row_cost:
                # Taking complete rows never changes the per-group LD charge.
                take = left // row_cost
                if take > run_end - g:
                    take = run_end - g
                left = left - take * row_cost
                g = g + take
            else:
                # The reference retries after any partial take, but the
                # remainder is smaller than weight, so that retry must stop.
                room = left // weight - fixed
                if room <= zero:
                    stop = one
                elif room < n - at:
                    at = at + room
                    stop = one
                else:
                    left = left - (n - at + fixed) * weight
                    at = zero
                    g = g + one
    return g, at


@tla.jit
def qli_v2_metadata_body(
    cu_seqlens_q: tla.Tensor,  # i32 [B+1] or placeholder
    cu_seqlens_k: tla.Tensor,  # i32 [B+1] or placeholder
    seqused_q: tla.Tensor,  # i32 [B] or placeholder
    seqused_k: tla.Tensor,  # i32 [B] or placeholder
    cmp_residual_k: tla.Tensor,  # i32 [B] or placeholder
    metadata: tla.Tensor,  # i32 [1024] LI/LD records (GM or UB)
    scratch: tla.Tensor,  # i64 [B+1+6] caller-owned
    state: tla.Tensor,  # i64 [workers*(8+4)] caller-owned
    group_cache: tla.Tensor,  # i32 [groups * _GROUP_FIELDS] caller-owned scratch
    batch_size: tla.Constexpr[int],
    total_q: tla.Constexpr[int],
    capacity: tla.Constexpr[int],
    num_heads: tla.Constexpr[int],
    workers: tla.Constexpr[int],
    query_rows: tla.Constexpr[int],
    s2_tile: tla.Constexpr[int],
    mask_mode: tla.Constexpr[int],
    cmp_ratio: tla.Constexpr[int],
    has_cuq: tla.Constexpr[bool],
    has_cuk: tla.Constexpr[bool],
    has_squ: tla.Constexpr[bool],
    has_sku: tla.Constexpr[bool],
    has_residual: tla.Constexpr[bool],
) -> None:
    """Build the LI/LD metadata records with pure scalar loops.

    The caller must already be inside a ``tla.vector()`` (or an equivalent
    scalar) region and must supply the prefix, worker state and group buffers.
    """
    state_entries = workers * (METADATA_FIELDS + 4)
    fd_offset = tla.Int64(workers * METADATA_FIELDS)
    for i in tla.range(0, METADATA_ELEMENTS, 1):
        metadata[i] = 0
    for s in tla.range(0, batch_size + 1 + _SCRATCH_RESERVED, 1):
        scratch[s] = tla.Int64(0)
    for w in tla.range(0, state_entries, 1):
        state[w] = tla.Int64(0)

    # TLA scalar SSA requires every name that is reassigned by a dynamic
    # loop/if to exist before that region.  Predeclare the planner scalars
    # once; this is a frontend requirement, not extra scheduling state.
    zero_wide = tla.Int64(0)
    one_wide = tla.Int64(1)
    two_wide = tla.Int64(2)
    three_wide = tla.Int64(3)
    four_wide = tla.Int64(4)
    five_wide = tla.Int64(5)
    six_wide = tla.Int64(6)
    seven_wide = tla.Int64(7)
    eight_wide = tla.Int64(8)
    workers_wide = tla.Int64(workers)
    ratio_wide = tla.Int64(cmp_ratio)
    valid = tla.Int64(1)
    b = tla.Int64(0)
    rb = tla.Int64(0)
    rem = tla.Int64(0)
    groups = tla.Int64(0)
    all_groups_scheduled = tla.Int64(0)
    count = tla.Int64(0)
    physical = tla.Int64(0)
    used = tla.Int64(0)
    total_cost = tla.Int64(0)
    g = tla.Int64(0)
    at = tla.Int64(0)
    remaining = tla.Int64(0)
    used_cores = tla.Int64(0)
    c = tla.Int64(0)
    limit = tla.Int64(0)
    blocks = tla.Int64(0)
    batch_stop = tla.Int64(0)
    batch_idx = tla.Int64(0)
    group = tla.Int64(0)
    end = tla.Int64(0)
    batch_cost = tla.Int64(0)
    batch_blocks = tla.Int64(0)
    batch_last = tla.Int64(0)
    row_stop = tla.Int64(0)
    row_cost = tla.Int64(0)
    room = tla.Int64(0)
    take = tla.Int64(0)
    n = tla.Int64(0)
    weight = tla.Int64(0)
    split_groups = tla.Int64(0)
    upper = tla.Int64(0)
    lower = tla.Int64(0)
    candidate = tla.Int64(0)
    fd_num = tla.Int64(0)
    workspace = tla.Int64(0)
    total_fd_load = tla.Int64(0)
    first = tla.Int64(0)
    parts = tla.Int64(0)
    extend = tla.Int64(0)
    fd_base = tla.Int64(0)
    active = tla.Int64(0)
    owner = tla.Int64(0)
    cursor = tla.Int64(0)
    f = tla.Int64(0)
    found = tla.Int64(0)
    fg = tla.Int64(0)
    previous = tla.Int64(0)
    vectors = tla.Int64(0)
    average = tla.Int64(0)
    spare = tla.Int64(0)
    vector = tla.Int64(0)
    v = tla.Int64(0)
    dst = tla.Int64(0)
    rows = tla.Int64(0)
    row_chunk = tla.Int64(0)
    max_count = tla.Int64(0)
    out_rows = tla.Int64(0)
    sb = tla.Int64(0)
    eb = tla.Int64(0)
    start_group = tla.Int64(0)
    end_group = tla.Int64(0)
    base = tla.Int64(0)
    batch_end = tla.Int64(0)
    run_end = tla.Int64(0)
    run_blocks = tla.Int64(0)
    fb = tla.Int64(0)
    m = tla.Int64(0)

    # Validate Q and K with statically specialized helpers.  Keeping the
    # constexpr branches outside dynamic loops avoids TLA SSA origin issues.
    valid = one_wide
    q_valid = one_wide
    if tla.const_expr(has_cuq):
        if tla.const_expr(has_squ):
            q_valid = _qli_check_cu_used(cu_seqlens_q, seqused_q, batch_size)
        else:
            q_valid = _qli_check_cu(cu_seqlens_q, batch_size)
    else:
        if tla.const_expr(has_squ):
            q_valid = _qli_check_nonnegative(seqused_q, batch_size)
    k_valid = one_wide
    if tla.const_expr(has_cuk):
        if tla.const_expr(has_sku):
            k_valid = _qli_check_cu_used(cu_seqlens_k, seqused_k, batch_size)
        else:
            k_valid = _qli_check_cu(cu_seqlens_k, batch_size)
    else:
        if tla.const_expr(has_sku):
            k_valid = _qli_check_nonnegative(seqused_k, batch_size)
    valid = q_valid * k_valid
    if tla.const_expr(has_residual):
        rb = tla.Int64(0)
        while rb < tla.Int64(batch_size):
            rem = cmp_residual_k[rb].to(tla.Int64)
            if rem < zero_wide or rem >= ratio_wide:
                valid = tla.Int64(0)
            rb = rb + one_wide

    if valid != zero_wide:
        # Walk batches in order: read each extent once and populate group
        # descriptors directly rather than binary-searching the Q prefix for
        # every group.  Empty batches have identical adjacent prefixes.
        groups = tla.Int64(0)
        all_groups_scheduled = one_wide
        b = tla.Int64(0)
        total_cost = tla.Int64(0)
        ld_extra_cost = tla.Int64(0)
        ld_min_cost = tla.Int64(0)
        q_begin = tla.Int64(0)
        q_end = tla.Int64(0)
        actual = tla.Int64(0)
        residual = tla.Int64(0)
        qoff = tla.Int64(0)
        visible = tla.Int64(0)
        rows_wide = tla.Int64(query_rows)
        tile_wide = tla.Int64(s2_tile)
        fields = tla.Int64(_GROUP_FIELDS)
        while b < tla.Int64(batch_size):
            q_begin, q_end, used, actual, residual = _qli_plan_sequence(
                cu_seqlens_q,
                cu_seqlens_k,
                seqused_q,
                seqused_k,
                cmp_residual_k,
                b,
                total_q,
                capacity,
                has_cuq,
                has_cuk,
                has_squ,
                has_sku,
                has_residual,
            )
            physical = q_end - q_begin
            count = (used + rows_wide - one_wide) // rows_wide
            if count * rows_wide < physical:
                all_groups_scheduled = tla.Int64(0)
            qoff = tla.Int64(0)
            while qoff < used:
                active = used - qoff
                if active > rows_wide:
                    active = rows_wide
                # With CU, validation implies used <= physical.  Without CU,
                # the standalone ABI also accepts a seqused_q beyond total_q.
                if active > physical - qoff:
                    active = physical - qoff
                if active < zero_wide:
                    active = zero_wide
                visible = _qli_plan_visible(
                    actual,
                    residual,
                    used,
                    qoff,
                    active,
                    mask_mode,
                    cmp_ratio,
                )
                n = (visible + tile_wide - one_wide) // tile_wide
                weight = tla.Int64(LD_FIXED_COST) * (
                    (active * tla.Int64(num_heads) + tla.Int64(15)) // tla.Int64(16)
                ) + tla.Int64(ROW_BASE_COST)
                base = groups * fields
                group_cache[base + tla.Int64(_GROUP_BATCH)] = b.to(tla.Int32)
                group_cache[base + tla.Int64(_GROUP_ACTIVE)] = active.to(tla.Int32)
                group_cache[base + tla.Int64(_GROUP_TILES)] = n.to(tla.Int32)
                group_cache[base + tla.Int64(_GROUP_WEIGHT)] = weight.to(tla.Int32)
                total_cost = total_cost + n * weight
                if n == zero_wide:
                    all_groups_scheduled = tla.Int64(0)
                else:
                    ld_extra_cost = ld_extra_cost + tla.Int64(LD_FIXED_COST) * weight
                    candidate = tla.Int64(LD_FIXED_COST + 1) * weight
                    if candidate > ld_min_cost:
                        ld_min_cost = candidate
                groups = groups + one_wide
                qoff = qoff + rows_wide
            scratch[b + one_wide] = groups
            b = b + one_wide

        # Equal tile counts and weights charge exactly the same for complete
        # rows.  Mark their run ends for both batch packing and LD feasibility.
        g = groups
        end = groups
        run_tiles = tla.Int64(-1)
        run_weight = tla.Int64(-1)
        while g > zero_wide:
            g = g - one_wide
            base = g * fields
            n = group_cache[base + tla.Int64(_GROUP_TILES)].to(tla.Int64)
            weight = group_cache[base + tla.Int64(_GROUP_WEIGHT)].to(tla.Int64)
            if n != run_tiles or weight != run_weight:
                end = g + one_wide
                run_tiles = n
                run_weight = weight
            group_cache[base + tla.Int64(_GROUP_RUN_END)] = end.to(tla.Int32)

        # AssignByBatch -> AssignByRow -> AssignByBlock.
        g = tla.Int64(0)
        at = tla.Int64(0)
        remaining = total_cost
        used_cores = tla.Int64(0)
        c = tla.Int64(0)
        while c < workers_wide and g < groups and remaining > zero_wide:
            state[c * eight_wide + tla.Int64(0)] = g
            state[c * eight_wide + two_wide] = at
            limit = remaining // (workers_wide - c)
            used = tla.Int64(0)
            blocks = tla.Int64(0)

            # Complete batches.  Stop flag replaces the reference break.
            batch_stop = tla.Int64(0)
            while g < groups and batch_stop == zero_wide:
                batch_idx = group_cache[g * fields + tla.Int64(_GROUP_BATCH)].to(tla.Int64)
                batch_end = scratch[batch_idx + one_wide]
                end = g
                batch_cost = tla.Int64(0)
                batch_blocks = tla.Int64(0)
                batch_last = tla.Int64(0)
                while end < batch_end:
                    base = end * fields
                    n = group_cache[base + tla.Int64(_GROUP_TILES)].to(tla.Int64)
                    weight = group_cache[base + tla.Int64(_GROUP_WEIGHT)].to(tla.Int64)
                    run_end = group_cache[base + tla.Int64(_GROUP_RUN_END)].to(tla.Int64)
                    if run_end > batch_end:
                        run_end = batch_end
                    run_blocks = (run_end - end) * n
                    if end == g and at < n:
                        run_blocks = run_blocks - at
                    if run_blocks > zero_wide:
                        batch_cost = batch_cost + run_blocks * weight
                        batch_blocks = batch_blocks + run_blocks
                        batch_last = weight
                    end = run_end
                if batch_cost != zero_wide and used + batch_cost > limit + batch_last // two_wide:
                    batch_stop = one_wide
                else:
                    used = used + batch_cost
                    blocks = blocks + batch_blocks
                    g = end
                    at = tla.Int64(0)

            # Complete M rows.
            row_stop = tla.Int64(0)
            while g < groups and row_stop == zero_wide:
                base = g * fields
                n = group_cache[base + tla.Int64(_GROUP_TILES)].to(tla.Int64)
                weight = group_cache[base + tla.Int64(_GROUP_WEIGHT)].to(tla.Int64)
                row_cost = tla.Int64(0)
                if n > at:
                    row_cost = (n - at) * weight
                if used + row_cost > limit + weight // two_wide:
                    row_stop = one_wide
                else:
                    used = used + row_cost
                    blocks = blocks + n - at
                    g = g + one_wide
                    at = tla.Int64(0)

            # S2 tiles from a partial M row (LD is always enabled here).
            if g < groups:
                base = g * fields
                n = group_cache[base + tla.Int64(_GROUP_TILES)].to(tla.Int64)
                weight = group_cache[base + tla.Int64(_GROUP_WEIGHT)].to(tla.Int64)
                room = (limit + weight // two_wide - used) // weight
                if room < zero_wide:
                    room = tla.Int64(0)
                take = n - at
                if take > room:
                    take = room
                used = used + take * weight
                blocks = blocks + take
                at = at + take
                if blocks == zero_wide and at < n:
                    used = used + weight
                    at = at + one_wide
                if at >= n:
                    g = g + one_wide
                    at = tla.Int64(0)

            remaining = remaining - used
            if remaining <= zero_wide:
                g = groups
                at = tla.Int64(0)
            state[c * eight_wide + one_wide] = g
            state[c * eight_wide + three_wide] = at
            used_cores = c + one_wide
            c = c + one_wide

        split_groups = tla.Int64(0)
        c = tla.Int64(0)
        while c < used_cores:
            if state[c * eight_wide + two_wide] != zero_wide or state[c * eight_wide + three_wide] != zero_wide:
                split_groups = one_wide
            c = c + one_wide

        # Cost-aware LD contiguous repartition (binary-search feasibility).
        if split_groups != zero_wide:
            upper = total_cost + ld_extra_cost
            lower = (total_cost + workers_wide - one_wide) // workers_wide
            if lower < ld_min_cost:
                lower = ld_min_cost

            while lower < upper:
                limit = (lower + upper) // two_wide
                g = tla.Int64(0)
                at = tla.Int64(0)
                c = tla.Int64(0)
                while c < workers_wide and g < groups:
                    g, at = _qli_ld_advance(group_cache, g, at, groups, limit)
                    c = c + one_wide
                if g >= groups:
                    upper = limit
                else:
                    lower = limit + one_wide

            # Greedy partition at the minimal feasible cost.
            g = tla.Int64(0)
            at = tla.Int64(0)
            used_cores = tla.Int64(0)
            c = tla.Int64(0)
            while c < workers_wide and g < groups:
                state[c * eight_wide + tla.Int64(0)] = g
                state[c * eight_wide + two_wide] = at
                g, at = _qli_ld_advance(group_cache, g, at, groups, upper)
                state[c * eight_wide + one_wide] = g
                state[c * eight_wide + three_wide] = at
                used_cores = c + one_wide
                c = c + one_wide

        if used_cores == zero_wide:
            used_cores = one_wide
            state[0] = tla.Int64(0)
            state[one_wide] = groups

        # LI records.
        c = tla.Int64(0)
        while c < used_cores:
            base = c * tla.Int64(METADATA_FIELDS)
            metadata[base] = 1
            start_group = state[c * eight_wide]
            end_group = state[c * eight_wide + one_wide]
            if start_group < groups:
                sb = group_cache[start_group * fields + tla.Int64(_GROUP_BATCH)].to(tla.Int64)
                metadata[base + one_wide] = sb.to(tla.Int32)
                metadata[base + two_wide] = (start_group - scratch[sb]).to(tla.Int32)
                metadata[base + three_wide] = state[c * eight_wide + two_wide].to(tla.Int32)
            if end_group < groups:
                eb = group_cache[end_group * fields + tla.Int64(_GROUP_BATCH)].to(tla.Int64)
                metadata[base + four_wide] = eb.to(tla.Int32)
                metadata[base + five_wide] = (end_group - scratch[eb]).to(tla.Int32)
                metadata[base + six_wide] = state[c * eight_wide + three_wide].to(tla.Int32)
            else:
                metadata[base + four_wide] = batch_size
            c = c + one_wide

        # Compact FD descriptors in owner order.
        fd_num = tla.Int64(0)
        workspace = tla.Int64(0)
        total_fd_load = tla.Int64(0)
        c = tla.Int64(0)
        while c < used_cores - one_wide:
            if state[c * eight_wide + three_wide] > zero_wide:
                group = state[c * eight_wide + one_wide]
                first = c
                end = c + one_wide
                extend = one_wide
                while end < used_cores - one_wide and extend != zero_wide:
                    if state[end * eight_wide + one_wide] == group and state[end * eight_wide + three_wide] > zero_wide:
                        end = end + one_wide
                    else:
                        extend = tla.Int64(0)
                parts = end - first + one_wide
                active = group_cache[group * fields + tla.Int64(_GROUP_ACTIVE)].to(tla.Int64)
                fd_base = fd_offset + fd_num * four_wide
                state[fd_base] = group
                state[fd_base + one_wide] = parts
                state[fd_base + two_wide] = workspace
                state[fd_base + three_wide] = active
                total_fd_load = total_fd_load + parts * active
                workspace = workspace + parts
                fd_num = fd_num + one_wide
                c = end
            else:
                c = c + one_wide

        # LI first_ld_slot running cursor, including unsplit owners.
        owner = tla.Int64(0)
        while owner < used_cores:
            cursor = workspace
            f = tla.Int64(0)
            found = tla.Int64(0)
            while f < fd_num and found == zero_wide:
                fg = state[fd_offset + f * four_wide]
                if state[owner * eight_wide] <= fg:
                    cursor = state[fd_offset + f * four_wide + two_wide]
                    if state[owner * eight_wide] == fg:
                        previous = tla.Int64(0)
                        while previous < owner:
                            if (
                                state[previous * eight_wide + one_wide] == fg
                                and state[previous * eight_wide + three_wide] > zero_wide
                            ):
                                cursor = cursor + one_wide
                            previous = previous + one_wide
                    found = one_wide
                else:
                    f = f + one_wide
            metadata[owner * tla.Int64(METADATA_FIELDS) + seven_wide] = cursor.to(tla.Int32)
            owner = owner + one_wide

        # SplitFD: balance parts*rows over 2*workers vectors.
        vectors = tla.Int64(workers * 2)
        average = (total_fd_load + vectors - one_wide) // vectors
        spare = vectors - fd_num
        vector = tla.Int64(0)
        f = tla.Int64(0)
        while f < fd_num:
            count = one_wide
            rows = state[fd_offset + f * four_wide + three_wide]
            row_chunk = rows
            if spare > zero_wide:
                count = state[fd_offset + f * four_wide + one_wide] * rows // average
                if count < one_wide:
                    count = one_wide
                row_chunk = (rows + count - one_wide) // count
                count = (rows + row_chunk - one_wide) // row_chunk
                max_count = spare + one_wide
                if count > max_count:
                    count = max_count
            group = state[fd_offset + f * four_wide]
            fb = group_cache[group * fields + tla.Int64(_GROUP_BATCH)].to(tla.Int64)
            m = group - scratch[fb]
            v = tla.Int64(0)
            while v < count:
                dst = tla.Int64(LD_RECORD_START * METADATA_FIELDS) + vector * tla.Int64(METADATA_FIELDS)
                metadata[dst] = 1
                metadata[dst + one_wide] = fb.to(tla.Int32)
                metadata[dst + two_wide] = m.to(tla.Int32)
                metadata[dst + three_wide] = state[fd_offset + f * four_wide + two_wide].to(tla.Int32)
                metadata[dst + four_wide] = state[fd_offset + f * four_wide + one_wide].to(tla.Int32)
                metadata[dst + five_wide] = (v * row_chunk).to(tla.Int32)
                out_rows = row_chunk
                if v + one_wide == count:
                    out_rows = rows - v * row_chunk
                metadata[dst + six_wide] = out_rows.to(tla.Int32)
                vector = vector + one_wide
                v = v + one_wide
            spare = spare - (count - one_wide)
            f = f + one_wide

        metadata[METADATA_ELEMENTS - 2] = all_groups_scheduled.to(tla.Int32)


@tla.jit
def qli_v2_plan_body(
    cu_seqlens_q: tla.Tensor,  # i32 [B+1] or placeholder
    cu_seqlens_k: tla.Tensor,  # i32 [B+1] or placeholder
    seqused_q: tla.Tensor,  # i32 [B] or placeholder
    seqused_k: tla.Tensor,  # i32 [B] or placeholder
    cmp_residual_k: tla.Tensor,  # i32 [B] or placeholder
    metadata: tla.Tensor,  # i32 [1024] LI/LD records (GM or UB)
    s1_tasks: tla.Tensor,  # i32 [max_tasks * 8]
    s1_control: tla.Tensor,  # i32 [1 + 2*workers]
    seg_valid: tla.Tensor,  # i32 [max_segments]
    seg_qrow: tla.Tensor,  # i32 [max_segments]
    seg_visible: tla.Tensor,  # i32 [max_segments]
    seg_kbegin: tla.Tensor,  # i32 [max_segments]
    seg_klocal: tla.Tensor,  # i32 [max_segments]
    seg_active: tla.Tensor,  # i32 [max_segments]
    seg_slot: tla.Tensor,  # i32 [max_segments]
    seg_span: tla.Tensor,  # i32 [max_segments]
    seg_row_visible: tla.Tensor,  # i32 [max_segments * query_rows]
    ld_base: tla.Tensor,  # i32 [total_q]
    ld_parts: tla.Tensor,  # i32 [total_q]
    ld_m: tla.Tensor,  # i32 [total_q]
    control: tla.Tensor,  # i32 [8]
    batch_size: tla.Constexpr[int],
    total_q: tla.Constexpr[int],
    capacity: tla.Constexpr[int],
    workers: tla.Constexpr[int],
    query_rows: tla.Constexpr[int],
    s2_tile: tla.Constexpr[int],
    mask_mode: tla.Constexpr[int],
    cmp_ratio: tla.Constexpr[int],
    has_cuq: tla.Constexpr[bool],
    has_cuk: tla.Constexpr[bool],
    has_squ: tla.Constexpr[bool],
    has_sku: tla.Constexpr[bool],
    has_residual: tla.Constexpr[bool],
    max_tasks: tla.Constexpr[int],
    max_segments: tla.Constexpr[int],
    max_slots: tla.Constexpr[int],
) -> None:
    """Expand LI/LD records into S1 tasks, segments and LD row arrays.

    Pure scalar loops; the body clears every output first, exactly like the
    reference plan kernel.  The caller must already be inside a vector/scalar
    region.  ``metadata`` may live in GM (fused kernel) or UB (persistent use).
    """
    # TLA scalar SSA requires every name reassigned by a dynamic loop/if
    # to exist before that region.  Predeclare all planner scalars once.
    zero = tla.Int64(0)
    one = tla.Int64(1)
    two = tla.Int64(2)
    three = tla.Int64(3)
    four = tla.Int64(4)
    five = tla.Int64(5)
    six = tla.Int64(6)
    seven = tla.Int64(7)
    eight = tla.Int64(8)
    workers_wide = tla.Int64(workers)
    rows_wide = tla.Int64(query_rows)
    tile_wide = tla.Int64(s2_tile)
    max_tasks_wide = tla.Int64(max_tasks)
    max_segments_wide = tla.Int64(max_segments)
    max_slots_wide = tla.Int64(max_slots)
    total_q_wide = tla.Int64(total_q)
    batch_wide = tla.Int64(batch_size)

    index = tla.Int64(0)
    index2 = tla.Int64(0)
    base = tla.Int64(0)

    w = tla.Int64(0)
    task_count = tla.Int64(0)
    seg_count = tla.Int64(0)
    max_cursor = tla.Int64(0)
    task_start = tla.Int64(0)
    cursor = tla.Int64(0)
    wbase = tla.Int64(0)
    first_b = tla.Int64(0)
    last_b = tla.Int64(0)
    first_m_li = tla.Int64(0)
    last_m_li = tla.Int64(0)
    end_s2 = tla.Int64(0)
    first_tile = tla.Int64(0)
    b = tla.Int64(0)
    q_begin = tla.Int64(0)
    q_end = tla.Int64(0)
    used_q = tla.Int64(0)
    actual = tla.Int64(0)
    residual = tla.Int64(0)
    m_first = tla.Int64(0)
    m_last = tla.Int64(0)
    m = tla.Int64(0)
    query_offset = tla.Int64(0)
    public_row = tla.Int64(0)
    span = tla.Int64(0)
    active = tla.Int64(0)
    visible = tla.Int64(0)
    tiles = tla.Int64(0)
    tile_begin = tla.Int64(0)
    tile_end = tla.Int64(0)
    row_ld = tla.Int64(0)
    task_base = tla.Int64(0)
    k_base = tla.Int64(0)
    klocal = tla.Int64(0)
    slot = tla.Int64(0)
    seg_base = tla.Int64(0)
    r = tla.Int64(0)
    row_vis = tla.Int64(0)
    f = tla.Int64(0)
    ld_batch = tla.Int64(0)
    ld_mrec = tla.Int64(0)
    ld_ws = tla.Int64(0)
    ld_parts_rec = tla.Int64(0)
    ld_ms = tla.Int64(0)
    ld_rows = tla.Int64(0)
    ld_qb = tla.Int64(0)
    row_base = tla.Int64(0)
    out_row = tla.Int64(0)
    j = tla.Int64(0)

    # Clear every output so unused entries have a defined value.
    index = zero
    while index < total_q_wide:
        ld_base[index] = 0
        ld_parts[index] = 0
        ld_m[index] = 0
        index = index + one
    index = zero
    while index < max_tasks_wide:
        base = index * tla.Int64(S1_TASK_FIELDS)
        index2 = zero
        while index2 < tla.Int64(S1_TASK_FIELDS):
            s1_tasks[base + index2] = 0
            index2 = index2 + one
        index = index + one
    index = zero
    while index < max_segments_wide:
        seg_valid[index] = 0
        seg_qrow[index] = 0
        seg_visible[index] = 0
        seg_kbegin[index] = 0
        seg_klocal[index] = 0
        seg_active[index] = 0
        seg_slot[index] = -1
        seg_span[index] = 0
        index2 = zero
        while index2 < rows_wide:
            seg_row_visible[index * rows_wide + index2] = 0
            index2 = index2 + one
        index = index + one
    index = zero
    while index < tla.Int64(1 + 2 * workers):
        s1_control[index] = 0
        index = index + one
    index = zero
    while index < tla.Int64(CONTROL_SLOTS):
        control[index] = 0
        index = index + one

    # ------------------------------------------------------------------
    # LI consumption: rebind every row_ld group of every worker.
    # ------------------------------------------------------------------
    w = zero
    while w < workers_wide:
        wbase = w * eight
        task_start = task_count
        cursor = zero
        if metadata[wbase] != 0:
            first_b = metadata[wbase + one].to(tla.Int64)
            last_b = metadata[wbase + four].to(tla.Int64)
            first_m_li = metadata[wbase + two].to(tla.Int64)
            last_m_li = metadata[wbase + five].to(tla.Int64)
            end_s2 = metadata[wbase + six].to(tla.Int64)
            first_tile = metadata[wbase + three].to(tla.Int64)
            cursor = metadata[wbase + seven].to(tla.Int64)
            b = first_b
            while b <= last_b and b < batch_wide:
                q_begin, q_end, used_q, actual, residual = _qli_plan_sequence(
                    cu_seqlens_q,
                    cu_seqlens_k,
                    seqused_q,
                    seqused_k,
                    cmp_residual_k,
                    b,
                    total_q,
                    capacity,
                    has_cuq,
                    has_cuk,
                    has_squ,
                    has_sku,
                    has_residual,
                )

                m_first = zero
                m_last = (q_end - q_begin + rows_wide - one) // rows_wide
                if b == first_b:
                    m_first = first_m_li
                if b == last_b:
                    m_last = last_m_li
                    if end_s2 > zero:
                        m_last = last_m_li + one

                m = m_first
                while m < m_last:
                    query_offset = m * rows_wide
                    public_row = q_begin + query_offset
                    span = q_end - public_row
                    if span > rows_wide:
                        span = rows_wide
                    if span < zero:
                        span = zero
                    active = used_q - query_offset
                    if active < zero:
                        active = zero
                    if active > span:
                        active = span
                    visible = _qli_plan_visible(
                        actual,
                        residual,
                        used_q,
                        query_offset,
                        active,
                        mask_mode,
                        cmp_ratio,
                    )
                    tiles = (visible + tile_wide - one) // tile_wide
                    tile_begin = zero
                    tile_end = tiles
                    if b == first_b and m == m_first:
                        tile_begin = first_tile
                    if b == last_b and m == last_m_li:
                        tile_end = tiles
                        if end_s2 < tile_end:
                            tile_end = end_s2
                    row_ld = zero
                    if tile_begin > zero:
                        row_ld = one
                    if tile_end < tiles:
                        row_ld = one

                    # cannBot gate: nonempty local tile window only.  Groups
                    # that are empty after the LI clamps emit no task.
                    if visible > tile_begin * tile_wide and tile_end > tile_begin:
                        if task_count < max_tasks_wide:
                            task_base = task_count * tla.Int64(S1_TASK_FIELDS)
                            s1_tasks[task_base + tla.Int64(TASK_Q_START)] = public_row.to(tla.Int32)
                            s1_tasks[task_base + tla.Int64(TASK_Q_ROWS)] = span.to(tla.Int32)
                            k_base = _qli_plan_k_base(cu_seqlens_k, b, has_cuk)
                            s1_tasks[task_base + tla.Int64(TASK_K_BASE)] = k_base.to(tla.Int32)
                            s1_tasks[task_base + tla.Int64(TASK_K_LEN)] = visible.to(tla.Int32)
                            s1_tasks[task_base + tla.Int64(TASK_BATCH)] = b.to(tla.Int32)
                            s1_tasks[task_base + tla.Int64(TASK_WORKER)] = w.to(tla.Int32)
                            s1_tasks[task_base + tla.Int64(TASK_TILE_BEGIN)] = tile_begin.to(tla.Int32)
                            s1_tasks[task_base + tla.Int64(TASK_TILE_END)] = tile_end.to(tla.Int32)
                            task_count = task_count + one
                        else:
                            control[tla.Int64(CONTROL_OVERFLOW)] = 1

                        if seg_count < max_segments_wide:
                            seg_valid[seg_count] = 1
                            seg_qrow[seg_count] = public_row.to(tla.Int32)
                            seg_visible[seg_count] = visible.to(tla.Int32)
                            seg_kbegin[seg_count] = (tile_begin * tile_wide).to(tla.Int32)
                            klocal = visible
                            if tile_end * tile_wide < klocal:
                                klocal = tile_end * tile_wide
                            klocal = klocal - tile_begin * tile_wide
                            if klocal < zero:
                                klocal = zero
                            seg_klocal[seg_count] = klocal.to(tla.Int32)
                            seg_active[seg_count] = active.to(tla.Int32)
                            slot = tla.Int64(-1)
                            if row_ld != zero:
                                slot = cursor
                                if slot >= max_slots_wide:
                                    control[tla.Int64(CONTROL_OVERFLOW)] = 1
                                    slot = tla.Int64(-1)
                            seg_slot[seg_count] = slot.to(tla.Int32)
                            seg_span[seg_count] = span.to(tla.Int32)
                            seg_base = seg_count * rows_wide
                            r = zero
                            while r < rows_wide:
                                row_vis = zero
                                if r < active:
                                    row_vis = _qli_plan_row_visible(
                                        actual,
                                        residual,
                                        used_q,
                                        query_offset,
                                        r,
                                        mask_mode,
                                        cmp_ratio,
                                    )
                                seg_row_visible[seg_base + r] = row_vis.to(tla.Int32)
                                r = r + one
                            seg_count = seg_count + one
                        else:
                            control[tla.Int64(CONTROL_OVERFLOW)] = 1

                    if row_ld != zero:
                        cursor = cursor + one
                        if cursor > max_cursor:
                            max_cursor = cursor
                    m = m + one
                b = b + one
        if cursor > max_cursor:
            max_cursor = cursor
        s1_control[one + two * w] = task_start.to(tla.Int32)
        s1_control[two + two * w] = task_count.to(tla.Int32)
        w = w + one

    # ------------------------------------------------------------------
    # LD expansion: one output row per (record, local row).
    # ------------------------------------------------------------------
    f = zero
    while f < tla.Int64(LD_RECORD_COUNT):
        base = tla.Int64(LD_RECORD_START * METADATA_FIELDS) + f * eight
        if metadata[base] != 0:
            ld_batch = metadata[base + one].to(tla.Int64)
            ld_mrec = metadata[base + two].to(tla.Int64)
            ld_ws = metadata[base + three].to(tla.Int64)
            ld_parts_rec = metadata[base + four].to(tla.Int64)
            ld_ms = metadata[base + five].to(tla.Int64)
            ld_rows = metadata[base + six].to(tla.Int64)
            if ld_batch >= zero and ld_batch < batch_wide:
                ld_qb = _qli_plan_offset(cu_seqlens_q, ld_batch, has_cuq)
                row_base = ld_qb + ld_mrec * rows_wide + ld_ms
                j = zero
                while j < ld_rows:
                    out_row = row_base + j
                    if out_row >= zero and out_row < total_q_wide:
                        ld_base[out_row] = ld_ws.to(tla.Int32)
                        ld_parts[out_row] = ld_parts_rec.to(tla.Int32)
                        ld_m[out_row] = (ld_ms + j).to(tla.Int32)
                    j = j + one
        f = f + one

    control[tla.Int64(CONTROL_SEG_COUNT)] = seg_count.to(tla.Int32)
    control[tla.Int64(CONTROL_TASK_COUNT)] = task_count.to(tla.Int32)
    control[tla.Int64(CONTROL_SLOT_COUNT)] = max_cursor.to(tla.Int32)
    s1_control[zero] = task_count.to(tla.Int32)
    if max_cursor > max_slots_wide:
        control[tla.Int64(CONTROL_OVERFLOW)] = 1


@tla.kernel
def qli_v2_metadata_plan(
    cu_seqlens_q: tla.Tensor,  # i32 [B+1] or placeholder
    cu_seqlens_k: tla.Tensor,  # i32 [B+1] or placeholder
    seqused_q: tla.Tensor,  # i32 [B] or placeholder
    seqused_k: tla.Tensor,  # i32 [B] or placeholder
    cmp_residual_k: tla.Tensor,  # i32 [B] or placeholder
    metadata: tla.Tensor,  # i32 [1024]
    s1_tasks: tla.Tensor,  # i32 [max_tasks * 8]
    s1_control: tla.Tensor,  # i32 [1 + 2*workers]
    seg_valid: tla.Tensor,  # i32 [max_segments]
    seg_qrow: tla.Tensor,  # i32 [max_segments]
    seg_visible: tla.Tensor,  # i32 [max_segments]
    seg_kbegin: tla.Tensor,  # i32 [max_segments]
    seg_klocal: tla.Tensor,  # i32 [max_segments]
    seg_active: tla.Tensor,  # i32 [max_segments]
    seg_slot: tla.Tensor,  # i32 [max_segments]
    seg_span: tla.Tensor,  # i32 [max_segments]
    seg_row_visible: tla.Tensor,  # i32 [max_segments * query_rows]
    ld_base: tla.Tensor,  # i32 [total_q]
    ld_parts: tla.Tensor,  # i32 [total_q]
    ld_m: tla.Tensor,  # i32 [total_q]
    control: tla.Tensor,  # i32 [8]
    batch_size: tla.Constexpr[int],
    total_q: tla.Constexpr[int],
    capacity: tla.Constexpr[int],
    num_heads: tla.Constexpr[int],
    workers: tla.Constexpr[int],
    query_rows: tla.Constexpr[int],
    s2_tile: tla.Constexpr[int],
    mask_mode: tla.Constexpr[int],
    cmp_ratio: tla.Constexpr[int],
    has_cuq: tla.Constexpr[bool],
    has_cuk: tla.Constexpr[bool],
    has_squ: tla.Constexpr[bool],
    has_sku: tla.Constexpr[bool],
    has_residual: tla.Constexpr[bool],
    max_tasks: tla.Constexpr[int],
    max_segments: tla.Constexpr[int],
    max_slots: tla.Constexpr[int],
) -> None:
    """One AIV computes the LI/LD metadata and then the whole strict plan."""
    state_entries = workers * (METADATA_FIELDS + 4)
    scratch_entries = batch_size + 1 + _SCRATCH_RESERVED
    state_ptr = tla.allocate(state_entries, tla.Int64, tla.AddressSpace.ub, 256)
    state = tla.make_tensor(
        state_ptr,
        tla.make_layout(tla.make_shape(state_entries), tla.make_stride(1)),
    )
    scratch_ptr = tla.allocate(scratch_entries, tla.Int64, tla.AddressSpace.ub, 256)
    scratch = tla.make_tensor(
        scratch_ptr,
        tla.make_layout(tla.make_shape(scratch_entries), tla.make_stride(1)),
    )
    group_entries = max_segments * _GROUP_FIELDS
    group_cache = tla.make_tensor(
        tla.allocate(group_entries, tla.Int32, tla.AddressSpace.ub, 256),
        tla.make_layout(tla.make_shape(group_entries), tla.make_stride(1)),
    )
    with tla.vector():
        qli_v2_metadata_body(
            cu_seqlens_q,
            cu_seqlens_k,
            seqused_q,
            seqused_k,
            cmp_residual_k,
            metadata,
            scratch,
            state,
            group_cache,
            batch_size,
            total_q,
            capacity,
            num_heads,
            workers,
            query_rows,
            s2_tile,
            mask_mode,
            cmp_ratio,
            has_cuq,
            has_cuk,
            has_squ,
            has_sku,
            has_residual,
        )
        tla.pipe_barrier(tla.pipes.ALL)
        qli_v2_plan_body(
            cu_seqlens_q,
            cu_seqlens_k,
            seqused_q,
            seqused_k,
            cmp_residual_k,
            metadata,
            s1_tasks,
            s1_control,
            seg_valid,
            seg_qrow,
            seg_visible,
            seg_kbegin,
            seg_klocal,
            seg_active,
            seg_slot,
            seg_span,
            seg_row_visible,
            ld_base,
            ld_parts,
            ld_m,
            control,
            batch_size,
            total_q,
            capacity,
            workers,
            query_rows,
            s2_tile,
            mask_mode,
            cmp_ratio,
            has_cuq,
            has_cuk,
            has_squ,
            has_sku,
            has_residual,
            max_tasks,
            max_segments,
            max_slots,
        )
        tla.pipe_barrier(tla.pipes.ALL)


@dataclass(frozen=True)
class QliV2MetadataPlan:
    """Outputs of the fused LI/LD metadata + strict plan kernel."""

    metadata: torch.Tensor
    s1_tasks: torch.Tensor
    s1_control: torch.Tensor
    seg_valid: torch.Tensor
    seg_qrow: torch.Tensor
    seg_visible: torch.Tensor
    seg_kbegin: torch.Tensor
    seg_klocal: torch.Tensor
    seg_active: torch.Tensor
    seg_slot: torch.Tensor
    seg_span: torch.Tensor
    seg_row_visible: torch.Tensor
    ld_base: torch.Tensor
    ld_parts: torch.Tensor
    ld_m: torch.Tensor
    control: torch.Tensor
    batch_size: int
    total_q: int
    capacity: int
    num_heads: int
    workers: int
    topk: int
    query_rows: int
    s2_tile: int
    max_tasks: int
    max_segments: int
    max_slots: int
    groups_upper: int
    device: torch.device

    @property
    def batch(self) -> int:
        return self.batch_size

    def run(self, **kwargs) -> QliV2MetadataPlan:
        return run_qli_v2_metadata_plan(self, **kwargs)


def alloc_qli_v2_metadata_plan(
    batch_size: int,
    total_q: int,
    capacity: int,
    *,
    num_heads: int = 32,
    workers: int = 28,
    topk: int = 2048,
    query_rows: int = QUERY_ROWS,
    s2_tile: int = S2_TILE_TOKENS,
    device=None,
) -> QliV2MetadataPlan:
    """Allocate the LI/LD metadata and plan output tensors (no launch)."""
    batch_size = int(batch_size)
    total_q = int(total_q)
    capacity = int(capacity)
    num_heads = int(num_heads)
    workers = int(workers)
    topk = int(topk)
    query_rows = int(query_rows)
    s2_tile = int(s2_tile)
    if batch_size < 1:
        raise ValueError("batch_size must be positive")
    if total_q < 1:
        raise ValueError("total_q must be positive")
    if capacity < 0:
        raise ValueError("capacity must be nonnegative")
    if not 1 <= workers <= 36:
        raise ValueError("workers must be in [1,36]")
    if not 1 <= num_heads <= 64:
        raise ValueError("num_heads must be in [1,64]")
    if not 1 <= topk <= MAX_TOPK:
        raise ValueError(f"topk must be in [1,{MAX_TOPK}]")
    if query_rows != QUERY_ROWS:
        raise ValueError(f"this fused kernel requires query_rows={QUERY_ROWS}")
    if s2_tile != S2_TILE_TOKENS:
        raise ValueError(f"this fused kernel requires s2_tile={S2_TILE_TOKENS}")
    if device is None:
        raise ValueError("device is required")

    groups_upper, max_tasks, max_segments, max_slots = _plan_capacities(total_q, batch_size, workers, query_rows)

    def _i32(shape):
        return torch.empty(shape, dtype=torch.int32, device=device)

    return QliV2MetadataPlan(
        metadata=_i32((METADATA_ELEMENTS,)),
        s1_tasks=_i32((max_tasks, S1_TASK_FIELDS)),
        s1_control=_i32((1 + 2 * workers,)),
        seg_valid=_i32((max_segments,)),
        seg_qrow=_i32((max_segments,)),
        seg_visible=_i32((max_segments,)),
        seg_kbegin=_i32((max_segments,)),
        seg_klocal=_i32((max_segments,)),
        seg_active=_i32((max_segments,)),
        seg_slot=_i32((max_segments,)),
        seg_span=_i32((max_segments,)),
        seg_row_visible=_i32((max_segments, query_rows)),
        ld_base=_i32((total_q,)),
        ld_parts=_i32((total_q,)),
        ld_m=_i32((total_q,)),
        control=_i32((8,)),
        batch_size=batch_size,
        total_q=total_q,
        capacity=capacity,
        num_heads=num_heads,
        workers=workers,
        topk=topk,
        query_rows=query_rows,
        s2_tile=s2_tile,
        max_tasks=max_tasks,
        max_segments=max_segments,
        max_slots=max_slots,
        groups_upper=groups_upper,
        device=device,
    )


def _check_sequence(
    tensor: torch.Tensor | None,
    name: str,
    length: int,
    device: torch.device,
) -> bool:
    if tensor is None:
        return False
    if not isinstance(tensor, torch.Tensor):
        raise TypeError(f"{name} must be a torch.Tensor or None")
    if tensor.dtype != torch.int32 or tensor.ndim != 1 or tensor.shape[0] != length:
        raise ValueError(f"{name} must be int32[{length}], got {tensor.dtype}/{tensor.shape}")
    if tensor.device != device:
        raise ValueError(f"{name} must be on plan device {device}")
    if not tensor.is_contiguous():
        raise ValueError(f"{name} must be contiguous")
    return True


def _view(tensor: torch.Tensor):
    return tla.from_dlpack(tensor, layout_tag=tla.arch.RowMajor)


def _flat(tensor: torch.Tensor) -> torch.Tensor:
    return tensor if tensor.ndim == 1 else tensor.reshape(-1)


def _prepare_launch(
    plan: QliV2MetadataPlan,
    *,
    cu_seqlens_q: torch.Tensor | None = None,
    cu_seqlens_k: torch.Tensor | None = None,
    seqused_q: torch.Tensor | None = None,
    seqused_k: torch.Tensor | None = None,
    cmp_residual_k: torch.Tensor | None = None,
    mask_mode: int = 0,
    cmp_ratio: int = 1,
    layout_k: str = "PA_BBND",
    total_k: int | None = None,
):
    """Validate device tensors and build descriptors without reading their data."""
    if not isinstance(plan, QliV2MetadataPlan):
        raise TypeError("plan must come from alloc_qli_v2_metadata_plan")
    if layout_k == "PA":
        layout_k = "PA_BBND"
    if layout_k not in ("TND", "PA_BBND"):
        raise ValueError("layout_k must be TND or PA_BBND")
    mask_mode = int(mask_mode)
    cmp_ratio = int(cmp_ratio)
    if mask_mode not in (0, 3):
        raise ValueError("mask_mode must be 0 or 3")
    if not 1 <= cmp_ratio <= 128:
        raise ValueError("cmp_ratio must be in [1,128]")

    batch = plan.batch_size
    device = plan.device
    has_cuq = _check_sequence(cu_seqlens_q, "cu_seqlens_q", batch + 1, device)
    has_squ = _check_sequence(seqused_q, "seqused_q", batch, device)
    has_sku = _check_sequence(seqused_k, "seqused_k", batch, device)
    has_residual = _check_sequence(cmp_residual_k, "cmp_residual_k", batch, device)
    if batch > 1 and not has_cuq:
        raise ValueError("multi-batch TND Q requires cu_seqlens_q")

    has_cuk = False
    if layout_k == "PA_BBND":
        if cu_seqlens_k is not None:
            raise ValueError("PA K does not accept cu_seqlens_k")
        if not has_sku:
            raise ValueError("PA K requires seqused_k")
    else:
        has_cuk = _check_sequence(cu_seqlens_k, "cu_seqlens_k", batch + 1, device)
        if batch > 1 and not has_cuk:
            raise ValueError("multi-batch TND K requires cu_seqlens_k")

    if mask_mode == 3 and cmp_ratio != 1:
        if not has_residual:
            raise ValueError("cmp_residual_k is required for mask_mode=3 and cmp_ratio!=1")
    elif has_residual:
        raise ValueError("cmp_residual_k is only valid for mask_mode=3 and cmp_ratio!=1")
    if mask_mode != 3 or cmp_ratio == 1:
        has_residual = False

    if total_k is not None:
        total_k = int(total_k)
        if total_k < 0:
            raise ValueError("total_k must be nonnegative")
        if not has_cuk and not has_sku and total_k != plan.capacity:
            raise ValueError("total_k must equal capacity when neither cu_seqlens_k nor seqused_k is supplied")

    dummy = plan.metadata
    tensors = (
        cu_seqlens_q if has_cuq else dummy,
        cu_seqlens_k if has_cuk else dummy,
        seqused_q if has_squ else dummy,
        seqused_k if has_sku else dummy,
        cmp_residual_k if has_residual else dummy,
        plan.metadata,
        _flat(plan.s1_tasks),
        plan.s1_control,
        plan.seg_valid,
        plan.seg_qrow,
        plan.seg_visible,
        plan.seg_kbegin,
        plan.seg_klocal,
        plan.seg_active,
        plan.seg_slot,
        plan.seg_span,
        _flat(plan.seg_row_visible),
        plan.ld_base,
        plan.ld_parts,
        plan.ld_m,
        plan.control,
    )
    views = tuple(_view(tensor) for tensor in tensors)
    constexpr = (
        batch,
        plan.total_q,
        plan.capacity,
        plan.num_heads,
        plan.workers,
        plan.query_rows,
        plan.s2_tile,
        mask_mode,
        cmp_ratio,
        has_cuq,
        has_cuk,
        has_squ,
        has_sku,
        has_residual,
        plan.max_tasks,
        plan.max_segments,
        plan.max_slots,
    )
    return views, constexpr


def _cached_artifact(plan, views, constexpr, plan_cache):
    key = constexpr + (str(plan.device),)
    cache = _PLAN_CACHE if plan_cache is None else plan_cache
    artifact = cache.get(key)
    if artifact is None:
        artifact = compile_kernel(
            qli_v2_metadata_plan,
            *views,
            *constexpr,
            options=_COMPILE_OPTIONS,
        )
        if len(cache) >= 128:
            cache.clear()
        cache[key] = artifact
    return artifact


def run_qli_v2_metadata_plan(
    plan: QliV2MetadataPlan,
    *,
    cu_seqlens_q: torch.Tensor | None = None,
    cu_seqlens_k: torch.Tensor | None = None,
    seqused_q: torch.Tensor | None = None,
    seqused_k: torch.Tensor | None = None,
    cmp_residual_k: torch.Tensor | None = None,
    mask_mode: int = 0,
    cmp_ratio: int = 1,
    layout_k: str = "PA_BBND",
    total_k: int | None = None,
    stream=None,
    plan_cache: dict | None = None,
) -> QliV2MetadataPlan:
    """Enqueue one fused metadata+plan launch and return the same plan object."""
    views, constexpr = _prepare_launch(
        plan,
        cu_seqlens_q=cu_seqlens_q,
        cu_seqlens_k=cu_seqlens_k,
        seqused_q=seqused_q,
        seqused_k=seqused_k,
        cmp_residual_k=cmp_residual_k,
        mask_mode=mask_mode,
        cmp_ratio=cmp_ratio,
        layout_k=layout_k,
        total_k=total_k,
    )
    artifact = _cached_artifact(plan, views, constexpr, plan_cache)
    launch_kwargs = {"block_num": 1}
    if stream is not None:
        launch_kwargs["stream"] = stream
    artifact(*views, **launch_kwargs)
    return plan
