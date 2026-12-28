# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Batch recycled Host-slot invalidation within Core's worker lifecycle."""

import operator
from bisect import bisect_left

import numpy as np
import regex as re
import torch
from vllm.distributed import get_tensor_model_parallel_rank
from vllm.logger import logger
from vllm.triton_utils import triton
from vllm.utils.torch_utils import async_tensor_h2d

from vllm_ascend.hisparse.tiered.runtime import residency_classes_of
from vllm_ascend.ops.triton.hisparse import (
    RECYCLED_BLOCK_BUCKET,
    RECYCLED_FLAG_COUNT,
    _invalidate_recycled_flags,
    _invalidate_recycled_groups,
    _invalidate_recycled_range,
)
from vllm_ascend.utils import AscendDeviceType, get_ascend_device_type

_TILE = 2048
_INT32_MAX = 2**31 - 1
_JIT_POINTER_ALIGNMENT = 16


def _normalize_blocks(block_ids, block_size):
    try:
        blocks = sorted({operator.index(block) for block in block_ids})
    except TypeError:
        return None
    if not blocks or blocks[0] < 0 or blocks[-1] * block_size + block_size - 1 > _INT32_MAX:
        return None
    return blocks


def _slot_maps(worker):
    """The slot maps recycled Host slots must be dropped from, in group order:
    every residency class of the role-tiered runtimes, or each index group's
    own map for runtimes Core built."""
    classes = residency_classes_of(worker.leader_runtimes)
    if classes:
        return classes
    return [runtime.index_group for runtime in worker.leader_runtimes]


class RecycledGroupInvalidator:
    def __init__(self, tables, block_size):
        self._rank = get_tensor_model_parallel_rank()
        # Retain the bound tensors and their storage through queued invalidations.
        self._tables = tables
        self._addresses = tuple(table.data_ptr() for table in tables)
        self._device = tables[0].device
        self._states, self._hot = tables[0].shape
        self._block_size = block_size
        self._stream = torch.accelerator.current_stream()
        self._pointer_table = async_tensor_h2d(list(self._addresses), self._device, torch.int64)

    @classmethod
    def bind(cls, worker):
        kernel_config = getattr(worker.vllm_config, "kernel_config", None)
        if (
            not getattr(kernel_config, "enable_jit_warmup", True)
            or get_ascend_device_type() not in (AscendDeviceType.A3, AscendDeviceType.A5)
            or worker.backend.is_current_stream_capturing()
            or worker.kernel_block_size <= 0
            or not worker.leader_runtimes
        ):
            return None
        # Every residency class owns a slot map; recycled Host slots must be
        # dropped from all of them. A class shared by layers of several
        # index groups appears once.
        classes = _slot_maps(worker)
        tables = tuple(cls.device_global_indices for cls in classes)
        first = tables[0]
        if first.device.type != "npu" or first.ndim != 2 or not first.numel():
            return None
        if any(
            table.device != first.device
            or table.dtype != torch.int32
            or table.shape != first.shape
            or not table.is_contiguous()
            for table in tables
        ):
            return None
        ranges = sorted((table.data_ptr(), table.data_ptr() + table.numel() * table.element_size()) for table in tables)
        if any(left[1] > right[0] for left, right in zip(ranges, ranges[1:])):
            return None
        owner = cls(tables, worker.kernel_block_size)
        # Compile the live ABI before serving. The device state sentinel masks
        # every table read/write while preserving the real dtype and geometry.
        dummy_states = async_tensor_h2d([-1], first.device, torch.int64)
        if dummy_states.data_ptr() % _JIT_POINTER_ALIGNMENT:
            return None
        owner._prewarm(dummy_states)
        logger.info(
            "HiSparse recycled invalidation prewarmed: rank=%d slot_maps=%d state_dtype=int64 bucket=%d",
            owner._rank,
            len(tables),
            RECYCLED_BLOCK_BUCKET,
        )
        return owner

    def _prewarm(self, dummy_states: torch.Tensor) -> None:
        self._tiles = triton.cdiv(self._hot, _TILE)
        constants = (self._states, self._hot, self._block_size, _TILE)
        grid = (len(self._tables), 1, self._tiles)
        self._range_kernel = _invalidate_recycled_range[grid](self._pointer_table, dummy_states, 0, 0, *constants)
        blocks = (0,) * RECYCLED_BLOCK_BUCKET
        self._kernel = _invalidate_recycled_groups.warmup(
            self._pointer_table, dummy_states, blocks, *constants, grid=grid
        )
        # Triton versions differ in whether a compiled launcher takes constexpr arguments.
        self._constants = constants if "constexpr" in self._kernel.src.signature.values() else ()
        # Recent Ascend launchers unpack the tuple themselves. Older ones
        # reject it before dispatch and require one argument per block.
        launch = self._kernel[grid]
        self._flat_blocks = False
        try:
            launch(self._pointer_table, dummy_states, blocks, *self._constants)
        except TypeError as exc:
            mismatch = re.fullmatch(r"launch expects (\d+) arguments, got (\d+)", str(exc))
            if not mismatch or int(mismatch[1]) - int(mismatch[2]) != RECYCLED_BLOCK_BUCKET - 1:
                raise
            self._flat_blocks = True
            launch(self._pointer_table, dummy_states, *blocks, *self._constants)

        # Use power-of-two subpages to keep addressing exact for 1792-row pages too.
        shift = (self._block_size & -self._block_size).bit_length() - 1
        self._flags_per_block = self._block_size >> shift
        self._flag_capacity = RECYCLED_FLAG_COUNT // self._flags_per_block
        flag_constants = (self._states, self._hot, shift, _TILE)
        self._flags = torch.empty(RECYCLED_FLAG_COUNT, dtype=torch.uint8, device=self._device)
        self._flag_kernel = _invalidate_recycled_flags[grid](
            self._pointer_table, dummy_states, self._flags, 0, *flag_constants
        )
        self._flag_constants = flag_constants if self._constants else ()

    def _launch_flags(self, grid, indices, blocks):
        # The device buffer is reused in stream order. Each async copy owns fresh pinned input.
        flags = torch.zeros(RECYCLED_FLAG_COUNT, dtype=torch.uint8, pin_memory=True)
        rows = flags.numpy()[: self._flag_capacity * self._flags_per_block]
        rows.reshape(-1, self._flags_per_block)[np.asarray(blocks) - blocks[0]] = 1
        self._flags.copy_(flags, non_blocking=True)
        base = blocks[0] * self._flags_per_block
        self._flag_kernel[grid](self._pointer_table, indices, self._flags, base, *self._flag_constants)

    def try_call(self, worker, block_ids, indices) -> bool:
        # The pinned caller passes unique, live scheduler indices, not the
        # resolver's padded state table. External callers retain Core errors.
        if (
            block_ids is not worker._pending_invalid_block_ids
            or worker.kernel_block_size != self._block_size
            or worker.backend.is_current_stream_capturing()
            or torch.accelerator.current_stream() != self._stream
            or indices.ndim != 1
            or indices.dtype != torch.int64
            or indices.device != self._device
            or not indices.is_contiguous()
            or indices.storage_offset() != 0
            or not 0 < indices.numel() <= self._states
            or indices.data_ptr() % _JIT_POINTER_ALIGNMENT
        ):
            return False
        # Re-derive the bound classes; a class added since binding or a
        # replaced slot map falls back to Core's path.
        classes = _slot_maps(worker)
        if len(classes) != len(self._tables):
            return False
        for cls, table, address in zip(classes, self._tables, self._addresses, strict=True):
            current = cls.device_global_indices
            if (
                current is not table
                or current.data_ptr() != address
                or current.shape != (self._states, self._hot)
                or not current.is_contiguous()
            ):
                return False
        blocks = _normalize_blocks(block_ids, self._block_size)
        if blocks is None:
            return False
        grid = (len(self._tables), indices.numel(), self._tiles)
        # Sorted unique IDs span a single interval iff there are no gaps.
        if blocks[-1] - blocks[0] + 1 == len(blocks):
            self._range_kernel[grid](self._pointer_table, indices, blocks[0], blocks[-1], *self._constants)
            return True
        # Two ranges save launches only when sparse batching needs at least three.
        if len(blocks) > 2 * RECYCLED_BLOCK_BUCKET:
            # blocks[i] - i increases only at gaps. Find the first, then check the suffix.
            lo, hi = 0, len(blocks) - 1
            while hi - lo > 1:
                mid = (lo + hi) // 2
                if blocks[mid] == blocks[0] + mid:
                    lo = mid
                else:
                    hi = mid
            if blocks[-1] - blocks[hi] == len(blocks) - 1 - hi:
                launch = self._range_kernel[grid]
                launch(self._pointer_table, indices, blocks[0], blocks[lo], *self._constants)
                launch(self._pointer_table, indices, blocks[hi], blocks[-1], *self._constants)
                return True
        # Amortize the flag upload over more IDs when only a few state rows are active.
        min_flags = 2 * RECYCLED_BLOCK_BUCKET + 1 if grid[1] >= 8 else 8 * RECYCLED_BLOCK_BUCKET
        launch = self._kernel[grid]
        start = 0
        while start < len(blocks):
            if start + min_flags <= len(blocks):
                end = bisect_left(blocks, blocks[start] + self._flag_capacity, start)
                if end - start >= min_flags:
                    self._launch_flags(grid, indices, blocks[start:end])
                    start = end
                    continue
            chunk = blocks[start : start + RECYCLED_BLOCK_BUCKET]
            # Repeating the last ID preserves membership without a sentinel.
            chunk.extend([chunk[-1]] * (RECYCLED_BLOCK_BUCKET - len(chunk)))
            block_args = chunk if self._flat_blocks else (tuple(chunk),)
            launch(self._pointer_table, indices, *block_args, *self._constants)
            start += RECYCLED_BLOCK_BUCKET
        return True
