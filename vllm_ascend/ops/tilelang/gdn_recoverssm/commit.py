# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# mypy: disable-error-code="valid-type"
"""Tensor-only acceptance planning and state/convolution commit."""

from collections.abc import Mapping
from dataclasses import dataclass
from functools import lru_cache
from typing import Any

import torch
from vllm.model_executor.warmup.jit_warmup_tilelang_helper import kernel_launcher, make_tilelang_warmup_tensor

from . import (
    DEFAULT_VECTOR_BLOCKS,
    DMA_SLOTS,
    HEAD_DIM,
    MAX_WINDOW,
    PLAN_BOUNDARY_PAGE,
    PLAN_BOUNDARY_STEP,
    PLAN_FINAL_PAGE,
    PLAN_ROWS,
    REPLAY_DECAY_OFFSET,
    REPLAY_DIM,
    REPLAY_KEY_OFFSET,
    TABLE_ROWS,
)
from ._jit import (
    DEVICE_CACHE_SIZE,
    WARMUP_ELEMENTS,
    _CommitTableJitKernel,
    _GDNTileLangJitKernel,
    device_index_for,
    dtype_name,
    flatten_strided,
    tensor_layout,
    torch_dtype_from_name,
    validate_write_layout,
)
from .compact import CompactJitKernel, CompactKey

# Keep the generic fallback's short-window cutoff independent of W8 SIMD.
_SIMD_MAX_WINDOW = 4
_WIDE_SIMD_WINDOW = 8
_PLAN_THREADS = 32  # One warp handles one request per lane.
_SIMD_ROW_GROUP = 4  # Update four value rows per vector loop iteration.
# Smaller tiles reduce the number of live state rows per thread on long windows.
# Keep the existing grid floor to expose more parallel work on that path.
_GENERIC_VALUE_TILE = 64
_LONG_WINDOW_VALUE_TILE = 32
_LONG_WINDOW_MIN_BLOCKS = 128
# SIMD loads the key in two halves. Align each FP32 replay row to a 32-byte UB boundary.
_KEY_SECOND_HALF = REPLAY_KEY_OFFSET + HEAD_DIM // 2
_FP32_ALIGNMENT = 32 // 4
_REPLAY_UB_STRIDE = (REPLAY_DIM + _FP32_ALIGNMENT - 1) // _FP32_ALIGNMENT * _FP32_ALIGNMENT


def plan_grid_blocks(capacity: int, block_cap: int) -> int:
    return max(1, min((capacity + _PLAN_THREADS - 1) // _PLAN_THREADS, block_cap))


def static_state_parts_per_task(
    layers: int,
    hv: int,
    value_tile: int,
    cap: int,
    group_limit: int = 4,
) -> int:
    """Limit head grouping to keep enough tasks for the target block count."""
    parts = hv * (HEAD_DIM // value_tile)
    target_blocks = min(cap, layers * parts) if cap else layers * parts
    parts_per_task = 1
    for group in range(2, min(group_limit, parts) + 1):
        if parts % group == 0 and layers * (parts // group) >= target_blocks:
            parts_per_task = group
    return parts_per_task


@dataclass(frozen=True)
class PlanKey:
    dtypes: tuple[str, ...]
    strides: tuple[tuple[int, ...], ...]
    table_col_stride: int
    capacity: int
    window: int
    block_size: int
    mapped: bool
    align: bool
    grid_blocks: int


@dataclass(frozen=True)
class StateCommitKey:
    layers: int
    hv: int
    window: int
    capacity: int
    index_stride: tuple[int, ...]
    index_dtype: str
    state_dtype: str
    ss_inner: tuple[int, int, int]
    rs_inner: tuple[int, int, int]
    align: bool
    block_cap: int
    value_tile: int
    parts_per_task: int


@dataclass(frozen=True)
class GenericCommitKey:
    layers: int
    hv: int
    window: int
    channels: int
    hist: int
    capacity: int
    index_stride: tuple[int, ...]
    index_dtype: str
    state_dtype: str
    conv_dtype: str
    ss_inner: tuple[int, int, int]
    rs_inner: tuple[int, int, int]
    align: bool
    conv: bool
    block_cap: int
    value_tile: int
    threads: int = 512  # Four complete head rows per SIMT block.


def commit_keys(
    *,
    num_layers: int,
    hv: int,
    spec_query_len: int,
    channels: int,
    history_len: int,
    capacity: int,
    index_stride: tuple[int, ...],
    index_dtype: str,
    state_dtype: str,
    conv_dtype: str,
    ss: tuple[int, int, int],
    rs: tuple[int, int, int],
    align: bool,
    commit_conv: bool,
    block_cap: int,
    conv_dim_stride: int | None,
) -> tuple[CompactKey | None, StateCommitKey | GenericCommitKey]:
    """Build the same static keys for warmup and launch, without request data."""
    long_window = spec_query_len > _SIMD_MAX_WINDOW
    simd_window = not long_window or spec_query_len == _WIDE_SIMD_WINDOW
    if not simd_window or state_dtype != "bfloat16" or ss[-2:] != (HEAD_DIM, 1) or rs[-1] != 1:
        value_tile = _LONG_WINDOW_VALUE_TILE if long_window else _GENERIC_VALUE_TILE
        effective_cap = max(block_cap, _LONG_WINDOW_MIN_BLOCKS) if long_window else block_cap
        generic_key = GenericCommitKey(
            num_layers,
            hv,
            spec_query_len,
            channels,
            history_len,
            capacity,
            index_stride,
            index_dtype,
            state_dtype,
            conv_dtype,
            ss,
            rs,
            align,
            commit_conv,
            effective_cap,
            value_tile,
        )
        return None, generic_key

    compact_key = None
    if commit_conv:
        compact_key = CompactKey(
            num_layers,
            hv,
            spec_query_len,
            channels,
            history_len,
            capacity,
            index_stride,
            index_dtype,
            conv_dtype,
            align,
            block_cap,
            conv_dim_stride,
        )

    value_tile = HEAD_DIM
    parts_per_task = static_state_parts_per_task(num_layers, hv, value_tile, block_cap)
    state_key = StateCommitKey(
        num_layers,
        hv,
        spec_query_len,
        capacity,
        index_stride,
        index_dtype,
        state_dtype,
        ss,
        rs,
        align,
        block_cap,
        value_tile,
        parts_per_task,
    )
    return compact_key, state_key


def _make_plan_jit() -> Any:
    import tilelang
    import tilelang.ascend.language as T
    from tilelang.ascend.language.kernel import get_thread_binding

    @tilelang.jit(target="ascend", execution_backend="tvm_ffi")
    def gdn_recoverssm_plan(
        A,
        PageIds,
        Offsets,
        M,
        Table,
        N,
        P,
        batch: T.int32,
        width: T.int32,
        table_stride0: T.int32,
        requests: T.int32,
        pages: T.int32,
        *,
        key: PlanKey,
    ):
        types = key.dtypes
        strides = key.strides
        table_col_stride = key.table_col_stride
        capacity = key.capacity
        window = key.window
        block_size = key.block_size
        mapped = key.mapped
        align = key.align
        grid_blocks = key.grid_blocks
        na, ni, no, nm, nt, nc = T.dynamic("na ni no nm nt nc")

        A: T.Tensor((na,), types[0])  # type: ignore[no-redef]
        PageIds: T.Tensor((ni,), types[1])  # type: ignore[no-redef]
        Offsets: T.Tensor((no,), types[2])  # type: ignore[no-redef]
        M: T.Tensor((nm,), types[3])  # type: ignore[no-redef]
        Table: T.Tensor((nt,), types[4])  # type: ignore[no-redef]
        N: T.Tensor((nc,), types[5])  # type: ignore[no-redef]
        P: T.Tensor((PLAN_ROWS * capacity,), "int32")  # type: ignore[no-redef]

        with T.Kernel(grid_blocks) as block:  # noqa: SIM117 - preserve nested TileLang IR scopes
            with T.SimtVF(threads=_PLAN_THREADS):
                for wave in T.serial((batch + grid_blocks * _PLAN_THREADS - 1) // (grid_blocks * _PLAN_THREADS)):
                    row = (wave * grid_blocks + block) * _PLAN_THREADS + get_thread_binding(0)
                    if row < batch:
                        # Mapping refers to the original sampler batch, not the compacted batch.
                        mapped_row = T.cast(M[row * strides[3][0]], "int64") if mapped else T.cast(row, "int64")
                        valid_request = mapped_row >= 0 and mapped_row < requests
                        request = T.if_then_else(valid_request, mapped_row, T.int64(0))
                        source = T.cast(PageIds[row * strides[1][0]], "int64")
                        begin = T.cast(Offsets[row * strides[2][0]], "int64")
                        end = T.cast(Offsets[(row + 1) * strides[2][0]], "int64")
                        valid_span = begin >= 0 and begin <= end and end - begin <= window
                        length = T.min(
                            T.max(T.cast(A[request * strides[0][0]], "int64"), 0),
                            T.if_then_else(valid_span, end - begin, T.int64(0)),
                        )
                        boundary_page = T.alloc_var("int64", init=0)
                        boundary_step = T.alloc_var("int32", init=0)
                        final_page = T.alloc_var("int64", init=source)
                        if align:
                            computed = T.cast(N[request * strides[4][0]], "int64")
                            limit = T.cast(width, "int64") * block_size
                            in_table = computed >= 0 and computed <= limit - length
                            start = T.if_then_else(in_table, computed, T.int64(0))
                            stop = start + length
                            col = T.max(stop - 1, 0) // block_size
                            destination = Table[request * table_stride0 + col * table_col_stride]
                            final_page = T.if_then_else(in_table, T.cast(destination, "int64"), T.int64(0))
                            boundary_col = start // block_size
                            next_end = (boundary_col + 1) * block_size
                            boundary_step = T.cast(next_end - start, "int32")
                            if stop >= next_end and boundary_col < width:
                                boundary_page = T.cast(
                                    Table[request * table_stride0 + boundary_col * table_col_stride], "int64"
                                )
                        # Check full-width IDs before packing the int32 plan. Page zero is reserved.
                        valid = (
                            valid_request
                            and source > 0
                            and source < pages
                            and length > 0
                            and final_page > 0
                            and final_page < pages
                            and boundary_page >= 0
                            and boundary_page < pages
                        )
                        has_boundary = boundary_page > 0 and boundary_step > 0
                        # At an exact block end the boundary page is the final
                        # destination. It needs only the ordinary final write.
                        # Preserve boundary metadata for the common compact ABI.
                        needs_snapshot = has_boundary and boundary_page != final_page
                        # The first three plan rows retain the Triton split by snapshot requirement.
                        P[row] = T.cast(T.if_then_else(valid, length, 0), "int32")
                        P[capacity + row] = T.cast(T.if_then_else(valid and not needs_snapshot, length, 0), "int32")
                        P[2 * capacity + row] = T.cast(T.if_then_else(valid and needs_snapshot, length, 0), "int32")
                        P[PLAN_FINAL_PAGE * capacity + row] = T.cast(
                            T.if_then_else(valid, final_page, T.int64(0)), "int32"
                        )
                        P[PLAN_BOUNDARY_PAGE * capacity + row] = T.cast(
                            T.if_then_else(valid, boundary_page, T.int64(0)), "int32"
                        )
                        P[PLAN_BOUNDARY_STEP * capacity + row] = T.if_then_else(valid, boundary_step, 0)

    return gdn_recoverssm_plan


def _make_state_commit_jit() -> Any:
    import tilelang
    import tilelang.ascend.language as T

    @T.macro
    def recur(state_ub, boundary_state_ub, replay_ub, slot, count, vbase, snapshot, window, value_tile, row_group):
        with T.SimdVF():
            keys0 = T.simd.alloc_local((window,), "float32")
            keys1 = T.simd.alloc_local((window,), "float32")
            decays = T.simd.alloc_local((window,), "float32")
            if window != _WIDE_SIMD_WINDOW:
                for pos in T.unroll(window, explicit=True):
                    if pos < count:
                        decays[pos] = T.simd.vld(replay_ub[slot, pos, REPLAY_DECAY_OFFSET], dist="BRC_B32")
                        key0, key1 = T.simd.vdintlv(
                            T.simd.vld(replay_ub[slot, pos, REPLAY_KEY_OFFSET]),
                            T.simd.vld(replay_ub[slot, pos, _KEY_SECOND_HALF]),
                        )
                        keys0[pos] = key0
                        keys1[pos] = key1
            for vr in T.serial(value_tile // row_group):
                even_state = T.simd.alloc_local((row_group,), "float32")
                odd_state = T.simd.alloc_local((row_group,), "float32")
                for r in T.unroll(row_group, explicit=True):
                    packed = T.simd.vld(state_ub[slot, vr * row_group + r, 0])
                    even_state[r] = T.simd.vcvt(packed, "float32", part=0)
                    odd_state[r] = T.simd.vcvt(packed, "float32", part=1)
                if window == _WIDE_SIMD_WINDOW:
                    # Stream replay from UB in two groups, keeping the same FP32
                    # accumulators across position four. Skip the second group on
                    # short prefixes without reading rejected records.
                    for part in T.unroll(2, explicit=True):
                        if count > part * 4:
                            for local_pos in T.unroll(4, explicit=True):
                                pos = part * 4 + local_pos
                                if pos < count:
                                    decay = T.simd.vld(replay_ub[slot, pos, REPLAY_DECAY_OFFSET], dist="BRC_B32")
                                    key0, key1 = T.simd.vdintlv(
                                        T.simd.vld(replay_ub[slot, pos, REPLAY_KEY_OFFSET]),
                                        T.simd.vld(replay_ub[slot, pos, _KEY_SECOND_HALF]),
                                    )
                                    for r in T.unroll(row_group, explicit=True):
                                        delta = T.simd.vld(
                                            replay_ub[slot, pos, vbase + vr * row_group + r], dist="BRC_B32"
                                        )
                                        # Match the SIMT rounding order: round delta * key,
                                        # then fuse state * decay + product.
                                        T.simd.vmadd(even_state[r], decay, T.simd.vmul(delta, key0))
                                        T.simd.vmadd(odd_state[r], decay, T.simd.vmul(delta, key1))
                                    # A snapshot rounds a copy, never the live FP32 accumulators.
                                    # The direct path passes a compile-time zero.
                                    if pos + 1 == snapshot:
                                        for r in T.unroll(row_group, explicit=True):
                                            even = T.simd.vcvt(even_state[r], "bfloat16", part=0)
                                            odd = T.simd.vcvt(odd_state[r], "bfloat16", part=1)
                                            packed_boundary = T.simd.vor(  # codespell:ignore vor
                                                T.reinterpret("uint16x128", even), T.reinterpret("uint16x128", odd)
                                            )
                                            T.simd.vsts(
                                                boundary_state_ub[slot, vr * row_group + r, 0],
                                                T.reinterpret("bfloat16x128", packed_boundary),
                                                dist="NORM_B16",
                                            )
                else:
                    for pos in T.unroll(window, explicit=True):
                        if pos < count:
                            decay = decays[pos]
                            key0 = keys0[pos]
                            key1 = keys1[pos]
                            for r in T.unroll(row_group, explicit=True):
                                delta = T.simd.vld(replay_ub[slot, pos, vbase + vr * row_group + r], dist="BRC_B32")
                                even_state[r] = T.simd.vadd(T.simd.vmul(even_state[r], decay), T.simd.vmul(delta, key0))
                                odd_state[r] = T.simd.vadd(T.simd.vmul(odd_state[r], decay), T.simd.vmul(delta, key1))
                            if snapshot > 0 and pos + 1 == snapshot:
                                for r in T.unroll(row_group, explicit=True):
                                    even = T.reinterpret("uint16x128", T.simd.vcvt(even_state[r], "bfloat16", part=0))
                                    odd = T.reinterpret("uint16x128", T.simd.vcvt(odd_state[r], "bfloat16", part=1))
                                    T.simd.vsts(
                                        boundary_state_ub[slot, vr * row_group + r, 0],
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

    @tilelang.jit(
        target="ascend",
        execution_backend="tvm_ffi",
        pass_configs={"tl.enable_auto_schedule": False},
    )
    def gdn_recoverssm_state_commit(ST, CT, PageIds, P, batch: T.int32, pages: T.int32, *, key: StateCommitKey):
        layers = key.layers
        hv = key.hv
        window = key.window
        capacity = key.capacity
        index_stride = key.index_stride
        state_dtype = key.state_dtype
        ss = key.ss_inner
        rs = key.rs_inner
        align = key.align
        block_cap = key.block_cap
        value_tile = key.value_tile
        parts_per_task = key.parts_per_task
        commit_lens_row = 0  # Replay every accepted prefix, including boundary snapshots.
        row_group = _SIMD_ROW_GROUP
        parts = hv * (HEAD_DIM // value_tile)
        part_groups = parts // parts_per_task
        ni = T.dynamic("ni")

        # ST holds checkpoint address, checkpoint page stride, replay address and replay page stride.
        ST: T.Tensor((TABLE_ROWS * layers,), "int64")  # type: ignore[no-redef]
        CT: T.Tensor((TABLE_ROWS * layers,), "int64")  # type: ignore[no-redef]
        PageIds: T.Tensor((ni,), key.index_dtype)  # type: ignore[no-redef]
        P: T.Tensor((PLAN_ROWS * capacity,), "int32")  # type: ignore[no-redef]
        tasks = batch * (layers * part_groups)
        with T.Kernel(block_cap) as block:  # noqa: SIM117 - preserve TileLang scopes
            state_ub = T.alloc_shared((DMA_SLOTS, value_tile, HEAD_DIM), state_dtype)
            boundary_state_ub = T.alloc_shared((DMA_SLOTS, value_tile, HEAD_DIM), state_dtype)
            replay_ub = T.alloc_shared((DMA_SLOTS, window, _REPLAY_UB_STRIDE), "float32")
            # The checkpoint is read and updated in the same slot. A previous
            # writeback must finish before that slot is reused two waves later.
            for slot in T.unroll(DMA_SLOTS):
                T.ascend_set_flag("MTE3_MTE2", slot)
            for wave in T.serial((tasks + block_cap - 1) // block_cap):
                task = wave * block_cap + block
                safe_task = T.min(task, T.max(tasks - 1, 0))
                row = safe_task // (layers * part_groups)
                layer = (safe_task // part_groups) % layers
                part_group = safe_task % part_groups
                if task < tasks:
                    count = P[commit_lens_row * capacity + row]
                    if count > 0:
                        src = T.cast(PageIds[row * index_stride[0]], "int64")
                        dst = T.cast(P[PLAN_FINAL_PAGE * capacity + row], "int64")
                        boundary_page = T.cast(P[PLAN_BOUNDARY_PAGE * capacity + row], "int64") if align else T.int64(0)
                        boundary_step = P[PLAN_BOUNDARY_STEP * capacity + row] if align else 0
                        write_boundary = (
                            align
                            and boundary_page > 0
                            and boundary_page < pages
                            and boundary_step > 0
                            and boundary_step <= count
                            and boundary_page != dst
                        )
                        if src > 0 and src < pages and dst > 0 and dst < pages:
                            state = T.make_tensor_from_addr(
                                ST[layer],
                                (pages, hv, HEAD_DIM, HEAD_DIM),
                                state_dtype,
                                strides=(ST[layers + layer], ss[0], ss[1], ss[2]),
                            )
                            replay = T.make_tensor_from_addr(
                                ST[2 * layers + layer],
                                (pages, hv, window, REPLAY_DIM),
                                "float32",
                                strides=(ST[3 * layers + layer], rs[0], rs[1], rs[2]),
                            )
                            for local_part in T.serial(parts_per_task):
                                part = part_group * parts_per_task + local_part
                                head = part // (HEAD_DIM // value_tile)
                                vbase = (part % (HEAD_DIM // value_tile)) * value_tile
                                slot = (wave * parts_per_task + local_part) % DMA_SLOTS
                                T.ascend_wait_flag("MTE3_MTE2", slot)
                                T.copy(state[src, head, vbase : vbase + value_tile, 0:HEAD_DIM], state_ub[slot, :, :])
                                # One strided DMA of the accepted records, not window
                                # separate copies and not reads of rejected records.
                                T.copy(replay[src, head, 0:count, 0:REPLAY_DIM], replay_ub[slot, 0:count, 0:REPLAY_DIM])
                                T.ascend_set_flag("MTE2_V", slot)
                                T.ascend_wait_flag("MTE2_V", slot)
                                if window == _WIDE_SIMD_WINDOW and write_boundary and boundary_step < count:
                                    # Only crossing rows need a dynamic snapshot. Avoid seven
                                    # copies of the entire eight-position recurrence.
                                    recur(
                                        state_ub,
                                        boundary_state_ub,
                                        replay_ub,
                                        slot,
                                        count,
                                        vbase,
                                        boundary_step,
                                        window,
                                        value_tile,
                                        row_group,
                                    )
                                elif window != _WIDE_SIMD_WINDOW and write_boundary and boundary_step < count:
                                    for snapshot in T.unroll(1, window, explicit=True):
                                        if boundary_step == snapshot:
                                            recur(
                                                state_ub,
                                                boundary_state_ub,
                                                replay_ub,
                                                slot,
                                                count,
                                                vbase,
                                                snapshot,
                                                window,
                                                value_tile,
                                                row_group,
                                            )
                                else:
                                    recur(
                                        state_ub,
                                        boundary_state_ub,
                                        replay_ub,
                                        slot,
                                        count,
                                        vbase,
                                        0,
                                        window,
                                        value_tile,
                                        row_group,
                                    )
                                T.ascend_set_flag("V_MTE3", slot)
                                T.ascend_wait_flag("V_MTE3", slot)
                                if write_boundary:
                                    if window == 1:
                                        T.copy(
                                            state_ub[slot, :, :],
                                            state[boundary_page, head, vbase : vbase + value_tile, 0:HEAD_DIM],
                                        )
                                    else:
                                        if boundary_step == count:
                                            T.copy(
                                                state_ub[slot, :, :],
                                                state[boundary_page, head, vbase : vbase + value_tile, 0:HEAD_DIM],
                                            )
                                        else:
                                            T.copy(
                                                boundary_state_ub[slot, :, :],
                                                state[boundary_page, head, vbase : vbase + value_tile, 0:HEAD_DIM],
                                            )
                                T.copy(state_ub[slot, :, :], state[dst, head, vbase : vbase + value_tile, 0:HEAD_DIM])
                                T.ascend_set_flag("MTE3_MTE2", slot)
            for slot in T.unroll(DMA_SLOTS):
                T.ascend_wait_flag("MTE3_MTE2", slot)

    return gdn_recoverssm_state_commit


def _make_generic_commit_jit() -> Any:
    import tilelang
    import tilelang.ascend.language as T
    from tilelang.ascend.language.kernel import get_thread_binding

    @tilelang.jit(target="ascend", execution_backend="tvm_ffi")
    def gdn_recoverssm_generic_commit(ST, CT, PageIds, P, batch: T.int32, pages: T.int32, *, key: GenericCommitKey):
        layers = key.layers
        hv = key.hv
        window = key.window
        channels = key.channels
        hist = key.hist
        capacity = key.capacity
        index_stride = key.index_stride
        state_dtype = key.state_dtype
        conv_dtype = key.conv_dtype
        ss = key.ss_inner
        rs = key.rs_inner
        align = key.align
        conv = key.conv
        block_cap = key.block_cap
        value_tile = key.value_tile
        threads = key.threads
        state_tasks = hv * (HEAD_DIM // value_tile)
        rows_per_warp_group = threads // HEAD_DIM
        reg_rows = value_tile // rows_per_warp_group
        conv_tasks = (channels + threads - 1) // threads if conv else 0
        per_layer = state_tasks + conv_tasks
        ni = T.dynamic("ni")

        ST: T.Tensor((TABLE_ROWS * layers,), "int64")  # type: ignore[no-redef]
        CT: T.Tensor((TABLE_ROWS * layers,), "int64")  # type: ignore[no-redef]
        PageIds: T.Tensor((ni,), key.index_dtype)  # type: ignore[no-redef]
        P: T.Tensor((PLAN_ROWS * capacity,), "int32")  # type: ignore[no-redef]
        tasks = batch * (layers * per_layer)
        with T.Kernel(block_cap) as block:  # noqa: SIM117 - preserve nested TileLang IR scopes
            with T.SimtVF(threads=threads):
                tid = get_thread_binding(0)
                lane = tid % HEAD_DIM
                for wave in T.serial((tasks + block_cap - 1) // block_cap):
                    task = wave * block_cap + block
                    safe_task = T.min(task, T.max(tasks - 1, 0))
                    row = safe_task // (layers * per_layer)
                    layer = (safe_task // per_layer) % layers
                    part = safe_task % per_layer
                    if task < tasks:
                        count = P[row]
                        src = T.cast(PageIds[row * index_stride[0]], "int64")
                        dst = T.cast(P[PLAN_FINAL_PAGE * capacity + row], "int64")
                        boundary_page = T.cast(P[PLAN_BOUNDARY_PAGE * capacity + row], "int64")
                        boundary_step = P[PLAN_BOUNDARY_STEP * capacity + row]
                        write_boundary = (
                            align
                            and boundary_page > 0
                            and boundary_page < pages
                            and boundary_step > 0
                            and boundary_step <= count
                            and boundary_page != dst
                        )
                        if count > 0 and src > 0 and src < pages and dst > 0 and dst < pages:
                            if part < state_tasks:
                                head = part // (HEAD_DIM // value_tile)
                                v0 = (part % (HEAD_DIM // value_tile)) * value_tile + tid // HEAD_DIM
                                state = T.make_tensor_from_addr(
                                    ST[0 * layers + layer],
                                    (pages, hv, HEAD_DIM, HEAD_DIM),
                                    state_dtype,
                                    strides=(ST[1 * layers + layer], ss[0], ss[1], ss[2]),
                                )
                                replay = T.make_tensor_from_addr(
                                    ST[2 * layers + layer],
                                    (pages, hv, window, REPLAY_DIM),
                                    "float32",
                                    strides=(ST[3 * layers + layer], rs[0], rs[1], rs[2]),
                                )
                                state_values = T.alloc_local((reg_rows,), "float32")
                                for j in T.unroll(reg_rows):
                                    state_values[j] = T.cast(
                                        state[src, head, v0 + j * rows_per_warp_group, lane], "float32"
                                    )
                                for pos in T.unroll(window) if window <= _SIMD_MAX_WINDOW else T.serial(count):
                                    if window > _SIMD_MAX_WINDOW or pos < count:
                                        decay = replay[src, head, pos, REPLAY_DECAY_OFFSET]
                                        key_val = replay[src, head, pos, REPLAY_KEY_OFFSET + lane]
                                        for j in T.unroll(reg_rows):
                                            state_values[j] = (
                                                state_values[j] * decay
                                                + replay[src, head, pos, v0 + j * rows_per_warp_group] * key_val
                                            )
                                        if write_boundary and pos + 1 == boundary_step:
                                            for j in T.unroll(reg_rows):
                                                state[boundary_page, head, v0 + j * rows_per_warp_group, lane] = T.cast(
                                                    state_values[j], state_dtype
                                                )
                                for j in T.unroll(reg_rows):
                                    state[dst, head, v0 + j * rows_per_warp_group, lane] = T.cast(
                                        state_values[j], state_dtype
                                    )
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
                                    boundary_hist = T.alloc_local((hist,), conv_dtype)
                                    for j in T.unroll(hist):
                                        final_hist[j] = cache[src, channel, count - 1 + j]
                                        if write_boundary:
                                            boundary_hist[j] = cache[src, channel, boundary_step - 1 + j]
                                    if write_boundary:
                                        for j in T.unroll(hist):
                                            cache[boundary_page, channel, j] = boundary_hist[j]
                                    for j in T.unroll(hist):
                                        cache[dst, channel, j] = final_hist[j]

    return gdn_recoverssm_generic_commit


class PlanJitKernel(_GDNTileLangJitKernel[PlanKey]):
    """AscendTileLangJitKernel wrapper for acceptance commit planning."""

    def _build_jit(self) -> Any:
        return _make_plan_jit()

    def warmup_inputs(self, compile_key: PlanKey) -> dict[str, Any]:
        tensors = tuple(
            make_tilelang_warmup_tensor(torch_dtype_from_name(dt), WARMUP_ELEMENTS) for dt in compile_key.dtypes
        )
        plan = make_tilelang_warmup_tensor(torch.int32, PLAN_ROWS * compile_key.capacity)
        return {
            "compile_key": compile_key,
            "inputs": (*tensors, plan),
            "batch": 1,
            "width": 1,
            "table_stride0": 1,
            "requests": 1,
            "pages": 2,
        }

    @kernel_launcher
    def __call__(
        self,
        compile_key: PlanKey,
        inputs: tuple[Any, ...],
        batch: int,
        width: int,
        table_stride0: int,
        requests: int,
        pages: int,
    ) -> tuple[tuple[()], tuple[Any, ...], Mapping[str, Any]]:
        return (), (*inputs, batch, width, table_stride0, requests, pages), {"key": compile_key}


class StateCommitJitKernel(_CommitTableJitKernel[StateCommitKey]):
    """AscendTileLangJitKernel wrapper for vectorized BF16 state commit."""

    def _build_jit(self) -> Any:
        return _make_state_commit_jit()


class GenericCommitJitKernel(_CommitTableJitKernel[GenericCommitKey]):
    """AscendTileLangJitKernel wrapper for general SIMT state/conv commit."""

    def _build_jit(self) -> Any:
        return _make_generic_commit_jit()


@lru_cache(maxsize=DEVICE_CACHE_SIZE)
def _default_commit_kernels(
    device_index: int,
) -> tuple[PlanJitKernel, StateCommitJitKernel, CompactJitKernel, GenericCommitJitKernel]:
    del device_index
    return PlanJitKernel(), StateCommitJitKernel(), CompactJitKernel(), GenericCommitJitKernel()


@dataclass(frozen=True)
class CommitDescriptors:
    """Static tensor views and layout for a group. Owns no dispatch callbacks."""

    plan: torch.Tensor
    state_table: torch.Tensor
    conv_table: torch.Tensor
    capacity: int
    pages: int
    hv: int
    num_layers: int
    spec_query_len: int
    channels: int
    history_len: int
    conv_dim_stride: int | None
    state_layout: tuple[str, str, tuple[int, int, int], tuple[int, int, int]]


def commit(
    descriptors: CommitDescriptors,
    accepted: torch.Tensor,
    indices: torch.Tensor,
    offsets: torch.Tensor,
    mapping: torch.Tensor | None = None,
    table: torch.Tensor | None = None,
    computed: torch.Tensor | None = None,
    block_size: int | None = None,
    commit_conv: bool = True,
    *,
    block_cap: int = DEFAULT_VECTOR_BLOCKS,
    plan_jit: PlanJitKernel | None = None,
    state_jit: StateCommitJitKernel | None = None,
    compact_jit: CompactJitKernel | None = None,
    generic_jit: GenericCommitJitKernel | None = None,
) -> None:
    batch = indices.numel()
    if not batch:
        return
    plan = descriptors.plan
    state_table = descriptors.state_table
    conv_table = descriptors.conv_table
    capacity = descriptors.capacity
    pages = descriptors.pages
    hv = descriptors.hv
    num_layers = descriptors.num_layers
    spec_query_len = descriptors.spec_query_len
    channels = descriptors.channels
    history_len = descriptors.history_len
    conv_dim_stride = descriptors.conv_dim_stride
    state_layout = descriptors.state_layout
    if plan_jit is None or state_jit is None or compact_jit is None or generic_jit is None:
        d_plan, d_state, d_compact, d_generic = _default_commit_kernels(device_index_for(plan))
        plan_jit = plan_jit or d_plan
        state_jit = state_jit or d_state
        compact_jit = compact_jit or d_compact
        generic_jit = generic_jit or d_generic
    align = table is not None
    args = (
        accepted,
        indices,
        offsets,
        mapping if mapping is not None else indices,
        table if table is not None else indices,
        computed if computed is not None else indices,
    )
    if batch > capacity or indices.ndim != 1 or offsets.shape != (batch + 1,) or accepted.ndim != 1:
        raise ValueError("invalid GDN commit batch or offsets")
    if mapping is not None and (mapping.ndim != 1 or mapping.numel() < batch):
        raise ValueError("GDN mapping must cover the commit batch")
    requests = accepted.numel()
    if table is not None:
        if computed is None or computed.ndim != 1 or block_size is None or block_size < spec_query_len:
            raise ValueError("GDN alignment requires computed lengths and a block covering one window")
        if table.ndim != 2 or not table.shape[1]:
            raise ValueError("GDN block table must have at least one column")
        requests = min(requests, table.shape[0], computed.numel())
    elif computed is not None or block_size is not None:
        raise ValueError("incomplete GDN alignment metadata")
    if not requests or (mapping is None and requests < batch):
        raise ValueError("GDN sampler metadata is too short")
    if any(t.device != plan.device or t.dtype not in (torch.int32, torch.int64) for t in args):
        raise ValueError("GDN metadata must be int32 or int64 on the plan device")
    if (
        mapping is not None
        and mapping.device.type == "cpu"
        and any(not 0 <= row < requests for row in mapping[:batch].tolist())
    ):
        raise ValueError("GDN mapping exceeds sampler metadata")
    desc = tuple(tensor_layout(t) for t in args)
    _, strides, dtypes = zip(*desc)
    grid_blocks = plan_grid_blocks(capacity, block_cap)
    width = table.shape[1] if table is not None else 1
    table_stride0 = int(strides[4][0]) if align else 1
    table_col_stride = int(strides[4][-1]) if align else 1
    plan_key = PlanKey(
        tuple(dtypes),
        (strides[0], strides[1], strides[2], strides[3], strides[5]),
        table_col_stride,
        capacity,
        spec_query_len,
        int(block_size) if align and block_size is not None else 1,
        mapping is not None,
        align,
        grid_blocks,
    )
    flat_inputs = tuple(flatten_strided(t) for t in args) + (plan,)
    plan_jit(plan_key, flat_inputs, batch, width, table_stride0, requests, pages)

    state_dtype, conv_dtype, ss, rs = state_layout
    _, index_stride, index_dtype = desc[1]
    compact_key, state_key = commit_keys(
        num_layers=num_layers,
        hv=hv,
        spec_query_len=spec_query_len,
        channels=channels,
        history_len=history_len,
        capacity=capacity,
        index_stride=index_stride,
        index_dtype=index_dtype,
        state_dtype=state_dtype,
        conv_dtype=conv_dtype,
        ss=ss,
        rs=rs,
        align=align,
        commit_conv=commit_conv,
        block_cap=block_cap,
        conv_dim_stride=conv_dim_stride,
    )
    if isinstance(state_key, GenericCommitKey):
        generic_jit(state_key, state_table, conv_table, flat_inputs[1], plan, batch, pages)
        return
    if compact_key is not None:
        compact_jit(compact_key, state_table, conv_table, flat_inputs[1], plan, batch, pages)
    state_jit(state_key, state_table, conv_table, flat_inputs[1], plan, batch, pages)


def prepare_commit(
    *,
    plan: torch.Tensor,
    state_table: torch.Tensor,
    conv_table: torch.Tensor,
    checkpoint: torch.Tensor,
    replay: torch.Tensor,
    conv: torch.Tensor,
    window: int,
    history: int,
    conv_dim_stride: int | None = None,
) -> CommitDescriptors:
    if plan.ndim != 2 or plan.shape[0] != PLAN_ROWS or not plan.shape[1] or plan.dtype != torch.int32:
        raise ValueError("GDN plan must be int32 with shape [6, capacity]")
    if any(t.device != plan.device for t in (state_table, conv_table, checkpoint, replay, conv)):
        raise ValueError("GDN commit tensors must share the plan device")
    if not all(t.is_contiguous() for t in (plan, state_table, conv_table)):
        raise ValueError("GDN plan and pointer tables must be contiguous")
    layers, remainder = divmod(state_table.numel(), TABLE_ROWS)
    if not layers or remainder or state_table.dtype != torch.int64 or conv_table.dtype != torch.int64:
        raise ValueError("GDN pointer tables require four int64 fields per layer")
    flat = (TABLE_ROWS * layers,)
    if state_table.shape not in (flat, (2, 2, layers), (TABLE_ROWS, layers)) or conv_table.shape not in (
        flat,
        (TABLE_ROWS, layers),
    ):
        raise ValueError("GDN pointer tables must describe the same layers")
    if checkpoint.ndim != 4 or not 1 <= window <= MAX_WINDOW or history < 1:
        raise ValueError("invalid GDN checkpoint or window")
    pages, heads, v_dim, k_dim = checkpoint.shape
    if not 0 < pages <= torch.iinfo(torch.int32).max or not heads or (v_dim, k_dim) != (HEAD_DIM, HEAD_DIM):
        raise ValueError("invalid GDN checkpoint geometry")
    if replay.shape != (pages, heads, window, REPLAY_DIM) or replay.dtype != torch.float32:
        raise ValueError("invalid GDN replay layout")
    if conv.ndim != 3 or conv.shape[0] != pages or not conv.shape[1] or conv.shape[2] != history + window - 1:
        raise ValueError("invalid GDN convolution layout")
    if checkpoint.dtype not in (torch.bfloat16, torch.float32) or conv.dtype not in (
        torch.bfloat16,
        torch.float16,
        torch.float32,
    ):
        raise ValueError("invalid GDN checkpoint or convolution dtype")
    for tensor in (checkpoint, replay, conv):
        validate_write_layout(tuple(tensor.shape), tuple(tensor.stride()))
    return CommitDescriptors(
        plan=plan.reshape(-1),
        state_table=state_table.reshape(-1),
        conv_table=conv_table.reshape(-1),
        capacity=plan.shape[1],
        pages=checkpoint.shape[0],
        hv=checkpoint.shape[1],
        num_layers=layers,
        spec_query_len=window,
        channels=conv.shape[1],
        history_len=history,
        conv_dim_stride=conv_dim_stride,
        state_layout=(
            dtype_name(checkpoint.dtype),
            dtype_name(conv.dtype),
            (checkpoint.stride(1), checkpoint.stride(2), checkpoint.stride(3)),
            (replay.stride(1), replay.stride(2), replay.stride(3)),
        ),
    )
