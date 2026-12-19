# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Cross-parameter batching for the HCCL M2N transport."""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Generator, Iterator, Sequence
from itertools import islice
from typing import TYPE_CHECKING, ClassVar

import torch

from vllm_ascend.distributed.weight_transfer.hccl_m2n_transport import TransferPiece, transfer_parameter

if TYPE_CHECKING:
    from vllm.distributed.weight_transfer.m2n_common import M2NParamMeta

    from vllm_ascend.distributed.device_communicators.pyhccl import PyHcclCommunicator


# Byte alignment for mixed-dtype views packed into a single uint8 staging buffer.
_PACK_ALIGNMENT_BYTES = 16


def _aligned_nbytes(nbytes: int) -> int:
    return ((nbytes + _PACK_ALIGNMENT_BYTES - 1) // _PACK_ALIGNMENT_BYTES) * _PACK_ALIGNMENT_BYTES


def plan_batches(metas: Sequence[M2NParamMeta], max_bytes: int) -> tuple[range, ...]:
    """Partition the shared parameter order without using rank-local sizes."""
    batches = []
    start = 0
    total_bytes = 0
    for index, meta in enumerate(metas):
        size = math.prod(meta.shape) * meta.dtype.itemsize
        if start < index and total_bytes + size > max_bytes:
            batches.append(range(start, index))
            start = index
            total_bytes = 0
        total_bytes += size
    if start < len(metas):
        batches.append(range(start, len(metas)))
    return tuple(batches)


def plan_packed_batches(metas: Sequence[M2NParamMeta], max_bytes: int) -> tuple[range, ...]:
    """Return packed batches only when batching is enabled and merges at least two params."""
    if max_bytes <= 0:
        return ()
    batches = plan_batches(metas, max_bytes)
    return batches if any(len(batch) > 1 for batch in batches) else ()


class _PackedSlot:
    # A failed drain does not prove that HCCL released the raw device pointers.
    # Keep affected slots alive until process exit instead of recycling storage.
    _unsynchronized_slots: ClassVar[list[_PackedSlot]] = []

    def __init__(self) -> None:
        self.buffers: dict[int, torch.Tensor] = {}
        self.tensors: list[torch.Tensor] = []
        self.needs_sync: bool = False
        self._ready: torch.npu.Event | None = None

    def wait(self) -> None:
        if self._ready is not None:
            self._ready.synchronize()
            self._ready = None

    def drain(self) -> list[torch.Tensor]:
        if self.needs_sync:
            self.wait()
        yielded = self.tensors
        self.tensors = []
        return yielded

    def submit(
        self,
        group: PyHcclCommunicator,
        stream: torch.npu.Stream,
        comm_stream: torch.npu.Stream,
        tensors: list[torch.Tensor],
        pieces: Sequence[tuple[TransferPiece, ...]],
        *,
        send: bool,
        needs_sync: bool = False,
    ) -> None:
        self.wait()
        self.tensors = tensors
        self.needs_sync = needs_sync

        peer_pieces: dict[int, list[tuple[int, tuple[slice, ...]]]] = defaultdict(list)
        for index, (_, tensor_pieces) in enumerate(zip(tensors, pieces, strict=True)):
            for piece in tensor_pieces:
                peer_pieces[piece.peer].append((index, piece.local_slice))

        # The parameter index identifies a tensor within this submission only.
        # Keep signatures local so slots retain capacity, never old batch keys.
        shared: dict[tuple, torch.Tensor] = {}
        buffers = []
        copies = []
        # Allocate uint8 staging buffers on the first stream to access them so
        # mixed-dtype parameters can share one P2P transfer per peer and a
        # receive can proceed while the caller stream unpacks the previous slot.
        with torch.npu.stream(stream if send else comm_stream):
            for peer, entries in sorted(peer_pieces.items()):
                if send:
                    key = tuple((i, tuple((s.start, s.stop, s.step) for s in region)) for i, region in entries)
                    if key in shared:
                        buffers.append((peer, shared[key]))
                        continue
                slot_index = len(shared) if send else len(buffers)
                views = [tensors[i][region] for i, region in entries]
                total_bytes = sum(_aligned_nbytes(view.numel() * view.element_size()) for view in views)
                buffer = self.buffers.get(slot_index)
                if buffer is None or buffer.numel() < total_bytes:
                    buffer = torch.empty((total_bytes,), dtype=torch.uint8, device=views[0].device)
                    self.buffers[slot_index] = buffer
                wire = buffer[:total_bytes]
                if send:
                    shared[key] = wire
                buffers.append((peer, wire))
                offset = 0
                for view in views:
                    nbytes = view.numel() * view.element_size()
                    end = offset + nbytes
                    copies.append((view, buffer[offset:end].view(view.dtype).view(view.shape)))
                    offset += _aligned_nbytes(nbytes)
                    if send and end < offset:
                        # A reused slot may contain payload from a previous batch.
                        buffer[end:offset].zero_()

        if not buffers:
            return

        if send:
            with torch.npu.stream(stream):
                for view, payload in copies:
                    payload.copy_(view)
            comm_stream.wait_event(stream.record_event())
        group.batch_send_recv(buffers, send=send, stream=comm_stream)
        comm_done = comm_stream.record_event()
        if not send:
            stream.wait_event(comm_done)
            with torch.npu.stream(stream):
                for view, payload in copies:
                    view.copy_(payload)
        self._ready = comm_done if send else stream.record_event()


def _drain_streams(
    comm_stream: torch.npu.Stream,
    stream: torch.npu.Stream,
    slots: tuple[_PackedSlot, ...],
    keepalive: list[torch.Tensor],
) -> None:
    try:
        try:
            comm_stream.synchronize()
        finally:
            stream.synchronize()
        keepalive.clear()
    except BaseException:
        _PackedSlot._unsynchronized_slots.extend(slots)
        if keepalive:
            failed_slot = _PackedSlot()
            failed_slot.tensors = keepalive
            _PackedSlot._unsynchronized_slots.append(failed_slot)
        raise


def transfer_packed_parameters(
    group: PyHcclCommunicator,
    stream: torch.npu.Stream,
    tensors: Iterator[torch.Tensor],
    pieces: Sequence[tuple[TransferPiece, ...]],
    batches: Sequence[range],
    *,
    send: bool,
    comm_stream: torch.npu.Stream | None = None,
    slots: tuple[_PackedSlot, _PackedSlot] | None = None,
    needs_host_sync: Sequence[bool] | None = None,
) -> Generator[torch.Tensor, None, None]:
    """Alternate two staging slots while preserving loader parameter order."""
    if comm_stream is None:
        comm_stream = torch.npu.Stream(device=group.device)
    if slots is None:
        slots = (_PackedSlot(), _PackedSlot())
    keepalive: list[torch.Tensor] = []
    single_ready: torch.npu.Event | None = None
    next_slot = 0
    pending: _PackedSlot | None = None
    try:
        for batch in batches:
            batch_needs_sync = not send and (needs_host_sync is None or any(needs_host_sync[i] for i in batch))
            if len(batch) == 1:
                if pending is not None:
                    yield from pending.drain()
                    pending = None
                if single_ready is not None:
                    # Release previous oversized staging tensor before allocating the next.
                    single_ready.synchronize()
                    keepalive.clear()
                    single_ready = None
                tensor = next(tensors, None)
                if tensor is None:
                    raise RuntimeError("hccl_m2n packed update ended before the negotiated parameter list")
                if send:
                    comm_stream.wait_event(stream.record_event())
                # Keep all HCCL P2P operations on comm_stream in FIFO order.
                transfer_parameter(
                    group,
                    comm_stream,
                    tensor,
                    pieces[batch.start],
                    send=send,
                    sync=batch_needs_sync,
                    keepalive=keepalive,
                )
                if batch_needs_sync:
                    keepalive.clear()
                else:
                    single_ready = comm_stream.record_event()
                    if not send:
                        # Ensure caller-side staged/direct ops on stream wait for comm_stream.
                        stream.wait_event(single_ready)
                yield tensor
                continue

            batch_tensors = list(islice(tensors, len(batch)))
            if len(batch_tensors) != len(batch):
                raise RuntimeError("hccl_m2n packed update ended before the negotiated parameter list")
            slot = slots[next_slot]
            next_slot = 1 - next_slot
            slot.submit(
                group,
                stream,
                comm_stream,
                batch_tensors,
                pieces[batch.start : batch.stop],
                send=send,
                needs_sync=batch_needs_sync,
            )
            if pending is not None:
                yield from pending.drain()
            pending = slot

        if pending is not None:
            yield from pending.drain()
        if next(tensors, None) is not None:
            raise RuntimeError("hccl_m2n packed update exceeded the negotiated parameter list")
    finally:
        _drain_streams(comm_stream, stream, slots, keepalive)
        for slot in slots:
            # A cancelled iterator may still have a pending batch.
            slot.tensors = []
