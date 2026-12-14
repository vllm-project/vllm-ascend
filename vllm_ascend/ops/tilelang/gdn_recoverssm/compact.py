# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# mypy: disable-error-code="valid-type"
"""Copy contiguous-channel histories with two DMA staging slots.

Checkpoint and convolution cache ABIs are unchanged. Both histories are loaded
before any destination is overwritten, including source/destination aliasing.
Non-contiguous channels retain a scalar SIMT path for correctness.
"""

from dataclasses import dataclass
from typing import Any

from . import DMA_SLOTS, PLAN_BOUNDARY_PAGE, PLAN_BOUNDARY_STEP, PLAN_FINAL_PAGE, PLAN_ROWS, TABLE_ROWS
from ._jit import _CommitTableJitKernel

# Reserve 128 KiB for staged histories. Tile whole SIMT blocks for the strided fallback.
_HISTORY_UB_BYTES = 128 * 1024
_COMPACT_THREADS = 256


def compact_geometry(
    channels: int, hist: int, conv_dtype: str, align: bool, threads: int = _COMPACT_THREADS
) -> tuple[int, int]:
    """Budget at most 128 KiB UB; use a whole channel row when it fits.

    Two rotating slots each hold final and, for align, boundary history.
    Round to a SIMT thread block so the existing strided fallback has no
    uncovered channels. No runtime device query or cache layout change.
    """
    item_bytes = 2 if conv_dtype in ("bfloat16", "float16") else 4
    histories = 2 if align else 1
    bytes_per_channel = DMA_SLOTS * histories * hist * item_bytes
    max_channels = (_HISTORY_UB_BYTES // bytes_per_channel // threads) * threads
    if max_channels < threads:
        raise ValueError("convolution history exceeds the UB budget")
    tile = min(((channels + threads - 1) // threads) * threads, max_channels)
    return tile, tile * bytes_per_channel


@dataclass(frozen=True)
class CompactKey:
    layers: int
    hv: int
    window: int
    channels: int
    hist: int
    capacity: int
    index_stride: tuple[int, ...]
    index_dtype: str
    conv_dtype: str
    align: bool
    block_cap: int
    shared_dim_stride: int | None
    threads: int = _COMPACT_THREADS
    channel_tile: int | None = None


def _make_compact_jit() -> Any:
    import tilelang
    import tilelang.ascend.language as T
    from tilelang.ascend.language.kernel import get_thread_binding

    @tilelang.jit(
        target="ascend",
        execution_backend="tvm_ffi",
        pass_configs={"tl.enable_auto_schedule": False},
    )
    def compact_dma(ST, CT, PageIds, P, batch: T.int32, pages: T.int32, *, key: CompactKey):
        channel_tile = key.channel_tile
        if channel_tile is None:
            channel_tile, _ = compact_geometry(key.channels, key.hist, key.conv_dtype, key.align, key.threads)
        layers = key.layers
        window = key.window
        channels = key.channels
        hist = key.hist
        capacity = key.capacity
        index_stride = key.index_stride
        conv_dtype = key.conv_dtype
        align = key.align
        block_cap = key.block_cap
        shared_dim_stride = key.shared_dim_stride
        threads = key.threads
        chunks = (channels + channel_tile - 1) // channel_tile
        ni = T.dynamic("ni")

        ST: T.Tensor((TABLE_ROWS * layers,), "int64")  # type: ignore[no-redef]
        CT: T.Tensor((TABLE_ROWS * layers,), "int64")  # type: ignore[no-redef]
        PageIds: T.Tensor((ni,), key.index_dtype)  # type: ignore[no-redef]
        P: T.Tensor((PLAN_ROWS * capacity,), "int32")  # type: ignore[no-redef]

        tasks = batch * (layers * chunks)
        with T.Kernel(block_cap) as block:  # noqa: SIM117 - TileLang scopes
            final_ub = T.alloc_shared((DMA_SLOTS, hist, channel_tile), conv_dtype)
            boundary_ub = T.alloc_shared((DMA_SLOTS, hist, channel_tile), conv_dtype)
            for slot in T.unroll(DMA_SLOTS):
                T.ascend_set_flag("MTE3_MTE2", slot)
            for wave in T.serial((tasks + block_cap - 1) // block_cap):
                slot = wave % DMA_SLOTS
                task = wave * block_cap + block
                safe_task = T.min(task, T.max(tasks - 1, 0))
                row = safe_task // (layers * chunks)
                layer = (safe_task // chunks) % layers
                cbase = (safe_task % chunks) * channel_tile
                width = T.min(channel_tile, channels - cbase)
                if task < tasks:
                    count = P[row]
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
                            # CT stores the base address, then page, channel and history strides.
                            if CT[2 * layers + layer] == 1 if shared_dim_stride is None else shared_dim_stride == 1:
                                cache = T.make_tensor_from_addr(
                                    CT[layer],
                                    (pages, hist + window - 1, channels),
                                    conv_dtype,
                                    strides=(CT[layers + layer], CT[3 * layers + layer], 1),
                                )
                                T.ascend_wait_flag("MTE3_MTE2", slot)
                                T.copy(
                                    cache[src, count - 1 : count - 1 + hist, cbase : cbase + width],
                                    final_ub[slot, :, 0:width],
                                )
                                if write_boundary and boundary_step < count:
                                    T.copy(
                                        cache[src, boundary_step - 1 : boundary_step - 1 + hist, cbase : cbase + width],
                                        boundary_ub[slot, :, 0:width],
                                    )
                                T.ascend_set_flag("MTE2_MTE3", slot)
                                T.ascend_wait_flag("MTE2_MTE3", slot)
                                if write_boundary:
                                    if boundary_step == count:
                                        T.copy(
                                            final_ub[slot, :, 0:width],
                                            cache[boundary_page, 0:hist, cbase : cbase + width],
                                        )
                                    else:
                                        T.copy(
                                            boundary_ub[slot, :, 0:width],
                                            cache[boundary_page, 0:hist, cbase : cbase + width],
                                        )
                                T.copy(final_ub[slot, :, 0:width], cache[dst, 0:hist, cbase : cbase + width])
                                T.ascend_set_flag("MTE3_MTE2", slot)
                            else:
                                cache_fallback = T.make_tensor_from_addr(
                                    CT[layer],
                                    (pages, channels, hist + window - 1),
                                    conv_dtype,
                                    strides=(CT[layers + layer], CT[2 * layers + layer], CT[3 * layers + layer]),
                                )
                                with T.SimtVF(threads=threads):
                                    tid = get_thread_binding(0)
                                    for ci in T.unroll(channel_tile // threads):
                                        channel = cbase + tid + ci * threads
                                        if channel < channels:
                                            final_hist = T.alloc_local((hist,), conv_dtype)
                                            boundary_hist = T.alloc_local((hist,), conv_dtype)
                                            for j in T.unroll(hist):
                                                final_hist[j] = cache_fallback[src, channel, count - 1 + j]
                                                if write_boundary:
                                                    boundary_hist[j] = cache_fallback[
                                                        src, channel, boundary_step - 1 + j
                                                    ]
                                            if write_boundary:
                                                for j in T.unroll(hist):
                                                    cache_fallback[boundary_page, channel, j] = boundary_hist[j]
                                            for j in T.unroll(hist):
                                                cache_fallback[dst, channel, j] = final_hist[j]
                                T.ascend_pipe_barrier("PIPE_ALL")
            for slot in T.unroll(DMA_SLOTS):
                T.ascend_wait_flag("MTE3_MTE2", slot)

    return compact_dma


class CompactJitKernel(_CommitTableJitKernel[CompactKey]):
    """AscendTileLangJitKernel wrapper for convolution history DMA compaction."""

    def _build_jit(self) -> Any:
        return _make_compact_jit()
