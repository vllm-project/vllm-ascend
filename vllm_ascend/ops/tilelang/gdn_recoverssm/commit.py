# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# mypy: disable-error-code="valid-type"
"""Tensor-only acceptance planning and state/convolution commit."""

from functools import lru_cache, partial

import tilelang
import tilelang.ascend.language as T
from tilelang.ascend.language.kernel import get_thread_binding

from .compact import compact_kernel
from .verify import layout

# Block zero is the reserved vLLM Mamba null page.
NULL_BLOCK_ID = 0


def plan_kernel(desc, batch, capacity, width, window, block_size, mapped, align):
    sizes, strides, types = zip(*desc)

    @T.prim_func
    def plan(
        A: T.Tensor((sizes[0],), types[0]),
        PageIds: T.Tensor((sizes[1],), types[1]),
        Offsets: T.Tensor((sizes[2],), types[2]),
        M: T.Tensor((sizes[3],), types[3]),
        Table: T.Tensor((sizes[4],), types[4]),
        N: T.Tensor((sizes[5],), types[5]),
        P: T.Tensor((6 * capacity,), "int32"),
    ):
        with T.Kernel((batch + 31) // 32) as block:  # noqa: SIM117 - preserve nested TileLang IR scopes
            with T.SimtVF(threads=32):
                row = block * 32 + get_thread_binding(0)
                if row < batch:
                    request = T.cast(M[row * strides[3][0]], "int64") if mapped else T.cast(row, "int64")
                    source = PageIds[row * strides[1][0]]
                    length = T.min(
                        window,
                        T.min(
                            T.max(A[request * strides[0][0]], 0),
                            Offsets[(row + 1) * strides[2][0]] - Offsets[row * strides[2][0]],
                        ),
                    )
                    boundary = T.alloc_var("int32", init=0)
                    recovery = T.alloc_var("int32", init=0)
                    final = T.alloc_var("int32", init=T.cast(source, "int32"))
                    if align:
                        start = T.cast(N[request * strides[5][0]], "int64")
                        end = start + length
                        col = T.min(T.max(end - 1, 0) // block_size, width - 1)
                        final = T.cast(Table[request * strides[4][0] + col * strides[4][-1]], "int32")
                        boundary_col = start // block_size
                        next_end = (boundary_col + 1) * block_size
                        recovery = T.cast(next_end - start, "int32")
                        if end >= next_end and boundary_col < width:
                            boundary = T.cast(Table[request * strides[4][0] + boundary_col * strides[4][-1]], "int32")
                    valid = source > 0 and length > 0
                    has_boundary = boundary > 0 and recovery > 0
                    # At an exact block end the boundary page is the final
                    # destination. It needs only the ordinary final write.
                    # Preserve boundary metadata for the common compact ABI.
                    needs_snapshot = has_boundary and boundary != final
                    P[row] = T.cast(T.if_then_else(valid, length, 0), "int32")
                    P[capacity + row] = T.cast(T.if_then_else(valid and not needs_snapshot, length, 0), "int32")
                    P[2 * capacity + row] = T.cast(T.if_then_else(valid and needs_snapshot, length, 0), "int32")
                    P[3 * capacity + row] = T.if_then_else(valid, final, 0)
                    P[4 * capacity + row] = T.if_then_else(valid, boundary, 0)
                    P[5 * capacity + row] = T.if_then_else(valid, recovery, 0)

    return plan


def commit_kernel(
    batch,
    layers,
    pages,
    hv,
    window,
    channels,
    hist,
    capacity,
    index_layout,
    state_dtype,
    conv_dtype,
    ss,
    rs,
    align,
    conv,
    value_tile=None,
    threads=512,
    cap=None,
):
    value_tile = (64 if window <= 4 else 32) if value_tile is None else value_tile
    cap = (64 if window <= 4 else 128) if cap is None else cap
    size, index_stride, index_dtype = index_layout
    state_tasks = hv * (128 // value_tile)
    rows_per_warp_group = threads // 128
    reg_rows = value_tile // rows_per_warp_group
    conv_tasks = (channels + threads - 1) // threads if conv else 0
    per_layer = state_tasks + conv_tasks
    tasks = batch * layers * per_layer
    blocks = min(cap, tasks) if cap else tasks

    @T.prim_func
    def commit(
        ST: T.Tensor((4 * layers,), "int64"),
        CT: T.Tensor((4 * layers,), "int64"),
        PageIds: T.Tensor((size,), index_dtype),
        P: T.Tensor((6 * capacity,), "int32"),
    ):
        with T.Kernel(blocks) as block:  # noqa: SIM117 - preserve nested TileLang IR scopes
            with T.SimtVF(threads=threads):
                tid = get_thread_binding(0)
                lane = tid % 128
                for wave in T.serial((tasks - 1 - block) // blocks + 1):
                    task = wave * blocks + block
                    row = task // (layers * per_layer)
                    layer = (task // per_layer) % layers
                    part = task % per_layer
                    count = P[row]
                    src = T.cast(PageIds[row * index_stride[0]], "int64")
                    dst = T.cast(P[3 * capacity + row], "int64")
                    mid = T.cast(P[4 * capacity + row], "int64")
                    cut = P[5 * capacity + row]
                    boundary = align and mid > 0 and mid < pages and cut > 0 and cut <= count and mid != dst
                    if count > 0 and src > 0 and src < pages and dst > 0 and dst < pages:
                        if part < state_tasks:
                            head = part // (128 // value_tile)
                            v0 = (part % (128 // value_tile)) * value_tile + tid // 128
                            state = T.make_tensor_from_addr(
                                ST[0 * layers + layer],
                                (pages, hv, 128, 128),
                                state_dtype,
                                strides=(ST[1 * layers + layer], ss[0], ss[1], ss[2]),
                            )
                            replay = T.make_tensor_from_addr(
                                ST[2 * layers + layer],
                                (pages, hv, window, 257),
                                "float32",
                                strides=(ST[3 * layers + layer], rs[0], rs[1], rs[2]),
                            )
                            reg = T.alloc_local((reg_rows,), "float32")
                            for j in T.unroll(reg_rows):
                                reg[j] = T.cast(state[src, head, v0 + j * rows_per_warp_group, lane], "float32")
                            for pos in T.unroll(window) if window <= 4 else T.serial(count):
                                if window > 4 or pos < count:
                                    decay = replay[src, head, pos, 256]
                                    key = replay[src, head, pos, 128 + lane]
                                    for j in T.unroll(reg_rows):
                                        reg[j] = (
                                            reg[j] * decay + replay[src, head, pos, v0 + j * rows_per_warp_group] * key
                                        )
                                    if boundary and pos + 1 == cut:
                                        for j in T.unroll(reg_rows):
                                            state[mid, head, v0 + j * rows_per_warp_group, lane] = T.cast(
                                                reg[j], state_dtype
                                            )
                            for j in T.unroll(reg_rows):
                                state[dst, head, v0 + j * rows_per_warp_group, lane] = T.cast(reg[j], state_dtype)
                        elif conv:
                            channel = (part - state_tasks) * threads + tid
                            if channel < channels:
                                cache = T.make_tensor_from_addr(
                                    CT[0 * layers + layer],
                                    (pages, channels, hist + window - 1),
                                    conv_dtype,
                                    strides=(
                                        CT[1 * layers + layer],
                                        CT[2 * layers + layer],
                                        CT[3 * layers + layer],
                                    ),
                                )
                                final_hist = T.alloc_local((hist,), conv_dtype)
                                mid_hist = T.alloc_local((hist,), conv_dtype)
                                for j in T.unroll(hist):
                                    final_hist[j] = cache[src, channel, count - 1 + j]
                                    if boundary:
                                        mid_hist[j] = cache[src, channel, cut - 1 + j]
                                if boundary:
                                    for j in T.unroll(hist):
                                        cache[mid, channel, j] = mid_hist[j]
                                for j in T.unroll(hist):
                                    cache[dst, channel, j] = final_hist[j]

    return commit


@lru_cache(maxsize=512)
def compiled_plan(*config):
    return tilelang.compile(plan_kernel(*config), target="ascend")


def state_task_geometry(batch, layers, heads, value_tile, cap, group_limit=4):
    """Reuse one request/layer metadata load across a bounded head group.

    Keep at least the original launch extent and cap the group at four state
    tiles, avoiding the long-tail imbalance of assigning all heads to a core.
    """
    parts = heads * (128 // value_tile)
    target = min(cap, batch * layers * parts)
    group = next(
        g for g in range(min(group_limit, parts), 0, -1) if parts % g == 0 and batch * layers * (parts // g) >= target
    )
    groups = parts // group
    return group, groups, min(cap, batch * layers * groups)


def state_commit_kernel(
    batch,
    layers,
    pages,
    hv,
    window,
    channels,
    hist,
    capacity,
    index_layout,
    state_dtype,
    conv_dtype,
    ss,
    rs,
    align,
    conv,
    value_tile=128,
    threads=256,
    cap=64,
):
    commit_lens_row = 0
    row_group = 4
    size, index_stride, index_dtype = index_layout
    parts_per_task, part_groups, blocks = state_task_geometry(batch, layers, hv, value_tile, cap)
    tasks = batch * layers * part_groups

    @T.macro
    def recur(state_ub, smid, records, slot, count, vbase, snapshot):
        with T.SimdVF():
            # These records are identical for every value row.
            # Keep their vectors live instead of loading and
            # permuting K again for each pair of state rows.
            keys0 = T.simd.alloc_local((window,), "float32")
            keys1 = T.simd.alloc_local((window,), "float32")
            decays = T.simd.alloc_local((window,), "float32")
            for pos in T.unroll(window, explicit=True):
                if pos < count:
                    decays[pos] = T.simd.vld(records[slot, pos, 256], dist="BRC_B32")
                    # Packed BF16 conversion selects even/odd
                    # lanes, so apply the same permutation to K.
                    key0, key1 = T.simd.vdintlv(
                        T.simd.vld(records[slot, pos, 128]),
                        T.simd.vld(records[slot, pos, 192]),
                    )
                    keys0[pos] = key0
                    keys1[pos] = key1
            # Four independent V rows share the same K/decay vectors and
            # one acceptance branch. BF16 feedback uses the native scale/FMA
            # order; the unrounded policy retains multiply, multiply, add.
            for vr in T.serial(value_tile // row_group):
                even_state = T.simd.alloc_local((row_group,), "float32")
                odd_state = T.simd.alloc_local((row_group,), "float32")
                for r in T.unroll(row_group, explicit=True):
                    packed = T.simd.vld(state_ub[slot, vr * row_group + r, 0])
                    even_state[r] = T.simd.vcvt(packed, "float32", part=0)
                    odd_state[r] = T.simd.vcvt(packed, "float32", part=1)
                for pos in T.unroll(window, explicit=True):
                    if pos < count:
                        decay = decays[pos]
                        key0 = keys0[pos]
                        key1 = keys1[pos]
                        for r in T.unroll(row_group, explicit=True):
                            delta = T.simd.vld(records[slot, pos, vbase + vr * row_group + r], dist="BRC_B32")
                            even_state[r] = T.simd.vadd(T.simd.vmul(even_state[r], decay), T.simd.vmul(delta, key0))
                            odd_state[r] = T.simd.vadd(T.simd.vmul(odd_state[r], decay), T.simd.vmul(delta, key1))
                        if snapshot > 0 and pos + 1 == snapshot:
                            for r in T.unroll(row_group, explicit=True):
                                even = T.reinterpret("uint16x128", T.simd.vcvt(even_state[r], "bfloat16", part=0))
                                odd = T.reinterpret("uint16x128", T.simd.vcvt(odd_state[r], "bfloat16", part=1))
                                T.simd.vsts(
                                    smid[slot, vr * row_group + r, 0],
                                    T.reinterpret("bfloat16x128", T.simd.vor(even, odd)),  # codespell:ignore vor
                                    dist="NORM_B16",
                                )
                for r in T.unroll(row_group, explicit=True):
                    even = T.reinterpret("uint16x128", T.simd.vcvt(even_state[r], "bfloat16", part=0))
                    odd = T.reinterpret("uint16x128", T.simd.vcvt(odd_state[r], "bfloat16", part=1))
                    T.simd.vsts(
                        state_ub[slot, vr * row_group + r, 0],
                        T.reinterpret("bfloat16x128", T.simd.vor(even, odd)),  # codespell:ignore vor
                        dist="NORM_B16",
                    )

    @T.prim_func
    def commit(
        ST: T.Tensor((4 * layers,), "int64"),
        CT: T.Tensor((4 * layers,), "int64"),
        PageIds: T.Tensor((size,), index_dtype),
        P: T.Tensor((6 * capacity,), "int32"),
    ):
        with T.Kernel(blocks) as block:  # noqa: SIM117 - preserve TileLang scopes
            state_ub = T.alloc_shared((2, value_tile, 128), state_dtype)
            smid = T.alloc_shared((2, value_tile, 128), state_dtype)
            records = T.alloc_shared((2, window, 264), "float32")
            # A 264-float pitch keeps each packed 257-float replay row 32-byte aligned.
            # The checkpoint is read and updated in the same slot. A previous
            # writeback must finish before that slot is reused two waves later.
            for slot in T.unroll(2):
                T.ascend_set_flag("MTE3_MTE2", slot)
            for wave in T.serial((tasks - 1 - block) // blocks + 1):
                task = wave * blocks + block
                row = task // (layers * part_groups)
                layer = (task // part_groups) % layers
                part_group = task % part_groups
                count = P[commit_lens_row * capacity + row]
                if count > 0:
                    src = T.cast(PageIds[row * index_stride[0]], "int64")
                    dst = T.cast(P[3 * capacity + row], "int64")
                    mid = T.cast(P[4 * capacity + row], "int64") if align else T.int64(0)
                    cut = P[5 * capacity + row] if align else 0
                    boundary = align and mid > 0 and mid < pages and cut > 0 and cut <= count and mid != dst
                    if src > 0 and src < pages and dst > 0 and dst < pages:
                        state = T.make_tensor_from_addr(
                            ST[layer],
                            (pages, hv, 128, 128),
                            state_dtype,
                            strides=(ST[layers + layer], ss[0], ss[1], ss[2]),
                        )
                        replay = T.make_tensor_from_addr(
                            ST[2 * layers + layer],
                            (pages, hv, window, 257),
                            "float32",
                            strides=(ST[3 * layers + layer], rs[0], rs[1], rs[2]),
                        )
                        for local_part in T.serial(parts_per_task):
                            part = part_group * parts_per_task + local_part
                            head = part // (128 // value_tile)
                            vbase = (part % (128 // value_tile)) * value_tile
                            slot = (wave * parts_per_task + local_part) % 2
                            T.ascend_wait_flag("MTE3_MTE2", slot)
                            T.copy(state[src, head, vbase : vbase + value_tile, 0:128], state_ub[slot, :, :])
                            # One strided DMA of the accepted records, not window
                            # separate copies and not reads of rejected records.
                            T.copy(replay[src, head, 0:count, 0:257], records[slot, 0:count, 0:257])
                            T.ascend_set_flag("MTE2_V", slot)
                            T.ascend_wait_flag("MTE2_V", slot)
                            if boundary and cut < count:
                                for snapshot in T.unroll(1, window, explicit=True):
                                    if cut == snapshot:
                                        recur(state_ub, smid, records, slot, count, vbase, snapshot)
                            else:
                                recur(state_ub, smid, records, slot, count, vbase, 0)
                            T.ascend_set_flag("V_MTE3", slot)
                            T.ascend_wait_flag("V_MTE3", slot)
                            if boundary:
                                if window == 1:
                                    T.copy(state_ub[slot, :, :], state[mid, head, vbase : vbase + value_tile, 0:128])
                                else:
                                    if cut == count:
                                        T.copy(
                                            state_ub[slot, :, :], state[mid, head, vbase : vbase + value_tile, 0:128]
                                        )
                                    else:
                                        T.copy(smid[slot, :, :], state[mid, head, vbase : vbase + value_tile, 0:128])
                            T.copy(state_ub[slot, :, :], state[dst, head, vbase : vbase + value_tile, 0:128])
                            T.ascend_set_flag("MTE3_MTE2", slot)
            for slot in T.unroll(2):
                T.ascend_wait_flag("MTE3_MTE2", slot)

    return commit.with_attr("global_symbol", "state_commit_r4_g" + str(parts_per_task))


@lru_cache(maxsize=512)
def compiled_commit(*config, conv_dim_stride=None, block_cap=64):
    (
        batch,
        layers,
        pages,
        hv,
        window,
        channels,
        history,
        capacity,
        index_layout,
        state_dtype,
        conv_dtype,
        ss,
        rs,
        align,
        conv,
    ) = config
    if window > 4 or state_dtype != "bfloat16" or ss[-2:] != (128, 1) or rs[-1] != 1:
        generic_kwargs = {}
        if block_cap != 64:
            generic_kwargs["cap"] = block_cap if window <= 4 else max(block_cap, 128)
        return tilelang.compile(
            commit_kernel(*config, **generic_kwargs),
            target="ascend",
        )
    state_kwargs = {}
    if block_cap != 64:
        state_kwargs["cap"] = block_cap
    state = tilelang.compile(
        state_commit_kernel(
            batch,
            layers,
            pages,
            hv,
            window,
            channels,
            history,
            capacity,
            index_layout,
            state_dtype,
            conv_dtype,
            ss,
            rs,
            align,
            False,
            **state_kwargs,
        ),
        target="ascend",
        pass_configs={"tl.enable_auto_schedule": False},
    )
    if not config[14]:
        return state
    compact_kwargs = {"shared_dim_stride": conv_dim_stride}
    if block_cap != 64:
        compact_kwargs["cap"] = block_cap
    compact = tilelang.compile(
        compact_kernel(
            batch,
            layers,
            pages,
            hv,
            window,
            channels,
            history,
            capacity,
            index_layout,
            state_dtype,
            conv_dtype,
            ss,
            rs,
            align,
            conv,
            **compact_kwargs,
        ),
        target="ascend",
        pass_configs={"tl.enable_auto_schedule": False},
    )

    def run(*inputs):
        compact(*inputs)
        state(*inputs)

    return run


def commit(
    accepted,
    indices,
    offsets,
    mapping=None,
    table=None,
    computed=None,
    block_size=None,
    commit_conv=True,
    *,
    plan,
    state_table,
    conv_table,
    capacity,
    pages,
    hv,
    num_layers,
    spec_query_len,
    channels,
    history_len,
    conv_dim_stride,
    state_layout,
    block_cap=64,
):
    batch = indices.numel()
    if not batch:
        return
    align = table is not None
    args = (
        accepted,
        indices,
        offsets,
        mapping if mapping is not None else indices,
        table if align else indices,
        computed if align else indices,
    )
    desc = tuple(layout(t) for t in args)
    cfg = (
        desc,
        batch,
        capacity,
        table.shape[1] if align else 1,
        spec_query_len,
        block_size if align else 1,
        mapping is not None,
        align,
    )
    inputs = tuple(t.as_strided((d[0],), (1,)) for t, d in zip(args, desc)) + (plan,)
    compiled_plan(*cfg)(*inputs)
    dtype, conv_dtype, ss, rs = state_layout
    commit_cfg = (
        batch,
        num_layers,
        pages,
        hv,
        spec_query_len,
        channels,
        history_len,
        capacity,
        desc[1],
        dtype,
        conv_dtype,
        ss,
        rs,
        align,
        commit_conv,
    )
    commit_kwargs = {"conv_dim_stride": conv_dim_stride}
    if block_cap != 64:
        commit_kwargs["block_cap"] = block_cap
    compiled_commit(
        *commit_cfg,
        **commit_kwargs,
    )(state_table, conv_table, inputs[1], plan)


def bind_commit(
    *,
    plan,
    state_table,
    conv_table,
    checkpoint,
    replay,
    conv,
    window,
    history,
    conv_dim_stride=None,
    block_cap=64,
):
    if block_cap < 1:
        raise ValueError("invalid block_cap")
    return partial(
        commit,
        plan=plan.view(-1),
        state_table=state_table.view(-1),
        conv_table=conv_table.view(-1),
        capacity=plan.shape[1],
        pages=checkpoint.shape[0],
        hv=checkpoint.shape[1],
        num_layers=state_table.shape[-1],
        spec_query_len=window,
        channels=conv.shape[1],
        history_len=history,
        conv_dim_stride=conv_dim_stride,
        block_cap=block_cap,
        state_layout=(
            str(checkpoint.dtype).removeprefix("torch."),
            str(conv.dtype).removeprefix("torch."),
            tuple(checkpoint.stride()[1:]),
            tuple(replay.stride()[1:]),
        ),
    )
