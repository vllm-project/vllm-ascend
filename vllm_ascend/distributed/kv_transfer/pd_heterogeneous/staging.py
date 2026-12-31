# SPDX-License-Identifier: Apache-2.0
"""Staging buffers that decouple Mooncake READs from device conversion."""

from __future__ import annotations

import threading
from dataclasses import dataclass
from typing import Any

import torch
from vllm.logger import logger

# Each buffer starts with a canonical BF16 DSA row per staged row, which doubles
# as the dequantization scratch of the indexer branch, followed by the widest
# raw source row (INT8 key plus FP16 scale).
CANONICAL_ROW_BYTES = 1024
STAGING_ROW_BYTES = CANONICAL_ROW_BYTES + 128 + 2
STAGING_ALIGNMENT_BYTES = 2 * 1024 * 1024


@dataclass
class StagingBuffer:
    storage: torch.Tensor
    stream: Any | None = None
    event: Any | None = None
    # False while a writeback enqueued on ``stream`` may still be reading the buffer.
    ready: bool = True


@dataclass(frozen=True)
class StagingAllocation:
    storage: torch.Tensor
    buffers: list[torch.Tensor]
    registered_base_addr: int
    registered_size_bytes: int


def allocate_staging(device: torch.device, per_buffer_bytes: int, buffer_count: int) -> StagingAllocation:
    if per_buffer_bytes <= 0 or buffer_count <= 0:
        raise ValueError("Invalid heterogeneous staging dimensions")
    total_bytes = per_buffer_bytes * buffer_count
    storage = torch.empty(total_bytes + STAGING_ALIGNMENT_BYTES, dtype=torch.uint8, device=device)
    offset = (-storage.data_ptr()) % STAGING_ALIGNMENT_BYTES
    aligned = storage[offset : offset + total_bytes]
    if aligned.data_ptr() % STAGING_ALIGNMENT_BYTES:
        raise RuntimeError(f"Heterogeneous KV staging region is not aligned: addr=0x{aligned.data_ptr():x}")
    buffers = [aligned[index * per_buffer_bytes : (index + 1) * per_buffer_bytes] for index in range(buffer_count)]
    return StagingAllocation(
        storage=storage,
        buffers=buffers,
        registered_base_addr=aligned.data_ptr(),
        registered_size_bytes=aligned.numel(),
    )


class StagingPool:
    """Hand out staging buffers whose preceding writeback has finished.

    Mooncake's ``batch_transfer_sync_read`` is a host submission: its return
    means the RoCE DMA already wrote the device buffer, so a stream wait cannot
    delay it. A buffer with an incomplete writeback event must therefore be
    waited on by the host before it is handed to Mooncake again.
    """

    def __init__(self, buffers: list[torch.Tensor], max_rows: int) -> None:
        if not buffers:
            raise ValueError("At least one heterogeneous staging buffer is required")
        if max_rows < 1:
            raise ValueError(f"max_rows must be positive, got {max_rows}")
        required = max_rows * STAGING_ROW_BYTES
        smallest = min(int(buffer.numel()) for buffer in buffers)
        if smallest < required:
            raise ValueError(
                f"Heterogeneous staging buffer holds {smallest} bytes but one batch needs {required} bytes"
            )
        self.max_rows = max_rows
        self._single = len(buffers) == 1
        self._total = len(buffers)
        self._condition = threading.Condition()
        self._free: list[StagingBuffer] = []
        for buffer in buffers:
            if self._single:
                self._free.append(StagingBuffer(buffer))
            else:
                self._free.append(StagingBuffer(buffer, stream=torch.npu.Stream(), event=torch.npu.Event()))
        self._quarantined = 0
        self._event_query_unsupported_logged = False

    def _event_query(self, event: Any) -> bool | None:
        try:
            return bool(event.query())
        except Exception:  # noqa: BLE001 - query support is a runtime property
            if not self._event_query_unsupported_logged:
                logger.warning("NPU event query is unavailable; staging buffers fall back to host waits")
                self._event_query_unsupported_logged = True
            return None

    def acquire(self) -> StagingBuffer:
        """Take a buffer, preferring one whose writeback already completed."""
        wait_state: StagingBuffer | None = None
        with self._condition:
            while wait_state is None:
                if not self._free:
                    if self._quarantined >= self._total:
                        raise RuntimeError("Every heterogeneous staging buffer is quarantined after a failure")
                    self._condition.wait()
                    continue
                for index, candidate in enumerate(self._free):
                    if candidate.ready or self._event_query(candidate.event) is True:
                        self._free.pop(index)
                        candidate.ready = False
                        return candidate
                # Every free buffer still has an outstanding writeback: wait on the
                # oldest one outside the lock, without pinning the others.
                wait_state = self._free.pop(0)
        wait_state.event.synchronize()
        wait_state.ready = False
        return wait_state

    def release(self, state: StagingBuffer, writeback_submitted: bool) -> Any | None:
        """Return a buffer to the pool; the event is None when it is reusable at once."""
        event: Any | None = None
        if writeback_submitted:
            if self._single:
                # One buffer means every conversion shares the current stream, so
                # only a host wait keeps the next READ from overwriting live input.
                torch.npu.current_stream().synchronize()
            else:
                try:
                    state.event.record(state.stream)
                    event = state.event
                except Exception:  # noqa: BLE001 - fall back to a host wait
                    logger.warning("Failed to record the staging writeback event; waiting on the stream instead")
                    state.stream.synchronize()
        state.ready = event is None
        with self._condition:
            self._free.append(state)
            self._condition.notify()
        return event

    def discard(self, state: StagingBuffer) -> None:
        """Quarantine a buffer whose transfer failed; its contents are unknown."""
        logger.error("Quarantining a heterogeneous staging buffer after a failed transfer")
        with self._condition:
            self._quarantined += 1
            self._condition.notify_all()

    def wait(self, pending_events: dict[int, Any]) -> None:
        """Block until every recorded writeback event has completed on the device."""
        for event in pending_events.values():
            if self._event_query(event) is True:
                continue
            event.synchronize()
