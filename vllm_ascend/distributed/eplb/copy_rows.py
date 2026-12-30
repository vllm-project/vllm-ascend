# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

"""Batch EPLB writes from the receive buffer into the layer's expert weights."""

import importlib
from collections.abc import Callable, Sequence
from itertools import groupby
from operator import is_
from typing import Any, Literal

import numpy as np
import torch
import torch_npu
from vllm.utils.torch_utils import PIN_MEMORY

from vllm_ascend.ops.triton.copy_rows import (
    BYTES_PER_UINT64,
    can_launch_triton_copy_rows,
    iter_u64_chunks,
    launch_packed_copy_rows,
    launch_triton_copy_rows,
)
from vllm_ascend.utils import ACL_FORMAT_FRACTAL_ND

_Block = tuple[int, int, int]  # Source address, destination address, byte count.
CopyBackend = Literal["auto", "triton", "sdma", "serial"]
FallbackCopyFn = Callable[[Sequence[Any], list[int], Sequence[Any], list[int]], None]

# Direction code shared with csrc/torch_binding.cpp::swap_blocks_batch.
_DIRECTION_D2D = 2
# Four 32 KiB iterations per program balance the large weights and small scales.
_REGISTERED_CHUNK_BYTES = 128 * 1024


def view_device(view: Any) -> torch.device | None:
    if isinstance(view, torch.Tensor):
        return view.device
    return view[0].device if len(view) and isinstance(view[0], torch.Tensor) else None


def is_npu_view(view: Any) -> bool:
    device = view_device(view)
    return device is not None and device.type == "npu"


def _packed_format(tensor: torch.Tensor) -> int | None:
    """A padded or unknown physical layout requires format-aware copy_."""
    if tensor.device.type != "npu":
        return ACL_FORMAT_FRACTAL_ND
    try:
        if int(torch_npu.get_storage_size(tensor)) != tensor.numel():
            return None
        return int(torch_npu.get_npu_format(tensor))
    except (RuntimeError, TypeError):
        # Some torch_npu versions cannot describe every internal format.
        return None


class ExpertBufferLayout:
    """Register the shared receive addresses and one slot's chunk sizes once per layout."""

    def __init__(self, buffer: Sequence[Any]):
        self.buffer = buffer
        self.src: np.ndarray | None = None
        if not all(isinstance(view, tuple) for view in buffer):
            return
        if not is_npu_view(buffer[0]) or not can_launch_triton_copy_rows():
            return

        self.device = buffer[0][0].device
        slots = len(buffer[0])
        sizes = []
        self._formats = []
        for view in buffer:
            first = view[0]
            if len(view) != slots or first.dtype != torch.uint8 or not first.is_contiguous():
                return
            if not first.nbytes or first.nbytes % BYTES_PER_UINT64:
                return
            fmt = _packed_format(first)
            if fmt is None:
                return
            self._formats.append(fmt)
            sizes.append(first.nbytes)

        # Each expert has the same chunk layout. Only the base addresses vary.
        chunks = iter_u64_chunks(sizes, _REGISTERED_CHUNK_BYTES)
        self._indices, self._offsets, self.sizes = (np.asarray(column, dtype=np.int64) for column in zip(*chunks))
        self._intervals: list[tuple[int, int]] = []
        self.src = self._addresses(buffer, self._intervals)

    def _addresses(self, views: Sequence[Any], intervals: list[tuple[int, int]]) -> np.ndarray | None:
        # The communicator matches shape, stride, dtype and cast recipe. Each
        # independent allocation must also match the physical format without padding.
        bases = []
        for view, fmt in zip(views, self._formats):
            if not isinstance(view, tuple):
                return None
            pointers = []
            for t in view:
                ptr = t.data_ptr()
                if t.device != self.device or t.storage_offset() or ptr % BYTES_PER_UINT64:
                    return None
                if _packed_format(t) != fmt:
                    return None
                intervals.append((ptr, ptr + t.nbytes))
                pointers.append(ptr)
            bases.append(pointers)
        return np.take(np.asarray(bases, dtype=np.int64).T, self._indices, axis=1) + self._offsets

    def bind(self, weights: Sequence[Any]) -> Sequence[Any]:
        if self.src is None:
            return self.buffer
        intervals = self._intervals.copy()
        dst = self._addresses(weights, intervals)
        if dst is None:
            return self.buffer
        intervals.sort()
        if any(end > start for (_, end), (start, _) in zip(intervals, intervals[1:])):
            return self.buffer
        return RegisteredExpertBuffer(self.buffer, weights, self.src, dst, self.sizes)


class RegisteredExpertBuffer(list[Any]):
    """Bind a shared receive buffer to one layer for the communicator's lifetime.

    As with HIXL registrations, changing the underlying storage requires rebuilding
    the communicator. Rebalancing and supported weight refreshes write in place.
    """

    def __init__(
        self, buffer: Sequence[Any], weights: Sequence[Any], src: np.ndarray, dst: np.ndarray, sizes: np.ndarray
    ):
        super().__init__(buffer)
        self._device = buffer[0][0].device
        self._views = (*self, *weights)
        self._src = src
        self._dst = dst
        self._sizes = sizes

    def _try_copy(self, dst: Sequence[Any], dst_rows: list[int], src_rows: list[int]) -> bool:
        # Check whole views only. Their slot order is immutable and EPLB writes in place.
        views = (*self, *dst)
        if len(views) != len(self._views) or not all(map(is_, views, self._views)):
            return False
        rows = src_rows + dst_rows
        if len(set(dst_rows)) != len(dst_rows) or min(rows) < 0 or max(rows) >= self._dst.shape[0]:
            return False
        if torch.npu.current_device() != self._device.index or torch.npu.is_current_stream_capturing():
            return False

        # An asynchronous upload must not share mutable scratch space with the next call.
        host = torch.empty((3, len(dst_rows), len(self._sizes)), dtype=torch.int64, device="cpu", pin_memory=PIN_MEMORY)
        src_ptrs, dst_ptrs, sizes = host.numpy()
        # Indices are in bounds. NumPy's default 'raise' mode buffers the output.
        self._src.take(src_rows, axis=0, out=src_ptrs, mode="clip")
        self._dst.take(dst_rows, axis=0, out=dst_ptrs, mode="clip")
        sizes[:] = self._sizes
        launch_packed_copy_rows(host, self._device)
        return True


def _view_format(view: Any, rows: list[int]) -> int | None:
    if isinstance(view, torch.Tensor):
        # A stacked allocation must have no gap between consecutive rows.
        if view.ndim == 0 or (len(view) > 1 and view[1].data_ptr() - view[0].data_ptr() != view[0].nbytes):
            return None
        return _packed_format(view)
    # Parameterized NZ needs the matching cast recipe verified at registration.
    if getattr(view, "nz_cast_spec", None) is not None:
        return None
    formats = {_packed_format(view[row]) for row in rows}
    return formats.pop() if len(formats) == 1 else None


def _view_blocks(dst: Any, src: Any, dst_rows: list[int], src_rows: list[int]) -> list[_Block] | None:
    """Keep the whole view on format-aware copy_ if any selected row is unsafe."""
    fmt = _view_format(dst, dst_rows)
    if fmt is None or fmt != _view_format(src, src_rows):
        return None
    blocks = []
    for i, j in zip(dst_rows, src_rows):
        d, s = dst[i], src[j]
        if d.device != s.device or d.shape != s.shape or d.dtype != s.dtype:
            return None
        if not d.is_contiguous() or not s.is_contiguous():
            return None
        if d.nbytes:
            blocks.append((s.data_ptr(), d.data_ptr(), d.nbytes))
    return blocks


def _has_address_hazard(blocks: list[_Block]) -> bool:
    """Overlapping reads are safe. A write must not overlap any other access."""
    intervals = [(s, s + size, False) for s, _, size in blocks]
    intervals.extend((d, d + size, True) for _, d, size in blocks)
    read_end = write_end = 0
    for start, end, write in sorted(intervals):
        if start < write_end or (write and start < read_end):
            return True
        if write:
            write_end = end
        else:
            read_end = max(read_end, end)
    return False


def _batch_memcpy_op() -> Callable[..., Any] | None:
    try:
        if not hasattr(getattr(torch.ops, "_C_ascend", None), "swap_blocks_batch"):
            importlib.import_module("vllm_ascend.vllm_ascend_C")
        return torch.ops._C_ascend.swap_blocks_batch
    except (ImportError, AttributeError):
        return None


def _serial_copy(dst: Sequence[Any], dst_rows: list[int], src: Sequence[Any], src_rows: list[int]) -> None:
    for d, s in zip(dst, src):
        for i, j in zip(dst_rows, src_rows):
            d[i].copy_(s[j], non_blocking=True)


def _copy_views(
    dst: Sequence[Any],
    dst_rows: list[int],
    src: Sequence[Any],
    src_rows: list[int],
    device: torch.device | None,
    fallback: FallbackCopyFn,
) -> None:
    plans: list[tuple[str, Any, Any, list[_Block]]] = []
    for d, s in zip(dst, src):
        blocks = _view_blocks(d, s, dst_rows, src_rows)
        if blocks is None:
            plans.append(("serial", d, s, []))
            continue
        blocks = [block for block in blocks if block[0] != block[1]]
        if blocks:
            aligned = device is not None and all((a | b | size) % BYTES_PER_UINT64 == 0 for a, b, size in blocks)
            plans.append(("triton" if aligned else "sdma", d, s, blocks))

    # Check across views before submitting the first write.
    if _has_address_hazard([block for _, _, _, blocks in plans for block in blocks]):
        fallback(dst, dst_rows, src, src_rows)
        return

    # A format-aware copy can change a later source. Batch only consecutive views.
    for backend, group in groupby(plans, key=lambda plan: plan[0]):
        _, targets, sources, parts = zip(*group)
        blocks = [block for part in parts for block in part]
        if backend == "triton" and device is not None:
            src_ptrs, dst_ptrs, sizes = map(list, zip(*blocks))
            launch_triton_copy_rows(src_ptrs, dst_ptrs, sizes, device)
        elif backend == "sdma" and (op := _batch_memcpy_op()) is not None:
            # The C++ binding reads all three tables on the host.
            tables = [torch.tensor(column, dtype=torch.int64, device="cpu") for column in zip(*blocks)]
            op(*tables, _DIRECTION_D2D)
        else:
            fallback(list(targets), dst_rows, list(sources), src_rows)


def npu_copy_rows(
    dst: Sequence[Any],
    dst_rows: Sequence[int],
    src: Sequence[Any],
    src_rows: Sequence[int],
    *,
    backend: CopyBackend = "auto",
    fallback: FallbackCopyFn | None = None,
) -> None:
    """Copy the selected expert slots, using the upstream row order for unsafe views."""
    if not dst_rows or not dst:
        return
    # The upstream callback and registered gather both use lists of slot indices.
    if not isinstance(dst_rows, list) or not isinstance(src_rows, list):
        dst_rows, src_rows = list(dst_rows), list(src_rows)
    if fallback is None:
        fallback = _serial_copy
    if backend == "serial" or len(dst) != len(src) or len(dst_rows) != len(src_rows):
        fallback(dst, dst_rows, src, src_rows)
        return

    prefer_triton = backend in ("auto", "triton")
    if isinstance(src, RegisteredExpertBuffer) and prefer_triton:
        # Never retry stale registered pointers through the generic batch path.
        if not src._try_copy(dst, dst_rows, src_rows):
            fallback(dst, dst_rows, src, src_rows)
        return

    device = view_device(dst[0]) if prefer_triton and can_launch_triton_copy_rows() else None
    if device is not None and dst is src and dst_rows == src_rows:
        # add_model requests a self-copy for JIT warmup. Only touch one aligned uint64.
        for view in dst:
            for ptr, _, size in _view_blocks(view, view, dst_rows, src_rows) or ():
                if size >= BYTES_PER_UINT64 and ptr % BYTES_PER_UINT64 == 0:
                    launch_triton_copy_rows([ptr], [ptr], [BYTES_PER_UINT64], device)
                    return
        return

    _copy_views(dst, dst_rows, src, src_rows, device, fallback)
