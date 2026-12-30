# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
"""Registered scratch space for rotating linear-attention state in Mooncake Push."""

import threading
from concurrent.futures import Future
from dataclasses import dataclass
from typing import Any, TypeAlias

import numpy as np
import numpy.typing as npt
import torch

from vllm_ascend.distributed.kv_transfer.utils.utils import validate_uint64_transfer_columns

_Column: TypeAlias = npt.NDArray[np.uint64]
_ALIGNMENT = 512
_DEVICE_TO_DEVICE = 3


@dataclass(frozen=True)
class StagedWrite:
    pool: "PushStagingPool"
    offset: int
    size: int
    ready: Any
    columns: tuple[_Column, _Column, _Column]

    def release(self, future: Future | None) -> None:
        # A cancelled or rejected job may never have waited for the copy.
        if future is None or future.cancelled() or future.exception() or future.result():
            self.ready.synchronize()
        self.pool.release(self.offset, self.size)


class PushStagingPool:
    """Reserve on the forward thread, return ranges from WRITE callbacks."""

    def __init__(self, capacity: int):
        self.buffer = torch.empty(capacity, dtype=torch.uint8, device="npu")
        self._free = [(0, capacity)]
        self._lock = threading.Lock()

    def _reserve(self, size: int) -> int | None:
        with self._lock:
            for i, (start, end) in enumerate(self._free):
                if end - start >= size:
                    if end - start == size:
                        self._free.pop(i)
                    else:
                        self._free[i] = (start + size, end)
                    return start
        return None

    def release(self, offset: int, size: int) -> None:
        with self._lock:
            merged: list[tuple[int, int]] = []
            for start, end in sorted([*self._free, (offset, offset + size)]):
                if merged and merged[-1][1] == start:
                    merged[-1] = (merged[-1][0], end)
                else:
                    merged.append((start, end))
            self._free = merged

    def stage(self, event: Any, src: _Column, dst: _Column, lengths: _Column) -> StagedWrite | None:
        import acl

        if not src.size:
            return None
        validate_uint64_transfer_columns(src, dst, lengths)
        sizes = [(int(n) + _ALIGNMENT - 1) // _ALIGNMENT * _ALIGNMENT for n in lengths]
        size = sum(sizes)
        stream = torch.npu.current_stream()
        offset = self._reserve(size)
        if offset is None:
            return None
        try:
            stream.wait_event(event)
            ptr = self.buffer.data_ptr() + offset
            staged = np.empty_like(src)
            for i, capacity in enumerate(sizes):
                ret = acl.rt.memcpy_async(
                    ptr, capacity, int(src[i]), int(lengths[i]), _DEVICE_TO_DEVICE, stream.npu_stream
                )
                if ret:
                    raise RuntimeError(f"Mooncake Push staging copy failed with ACL error {ret}")
                staged[i] = ptr
                ptr += capacity
            ready = torch.npu.Event()
            ready.record(stream)
            return StagedWrite(self, offset, size, ready, (staged, dst, lengths))
        except BaseException:
            # Earlier copies in the same batch may already be in flight.
            stream.synchronize()
            self.release(offset, size)
            raise
