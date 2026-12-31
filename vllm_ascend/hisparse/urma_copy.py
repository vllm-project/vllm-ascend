# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Card-issued URMA H2D from the canonical Host KV rows, one local rank."""

import torch

from vllm_ascend.hisparse import urma_sync as sync
from vllm_ascend.hisparse.urma_layout import MAX_BATCH, NUM_FOLLOWERS, urma_packet_layout


class UrmaDescriptorFrame:
    """Views of a single device descriptor packet."""

    def __init__(self, npu, capacity):
        self.capacity = capacity
        self.layout = urma_packet_layout(capacity)
        self.npu = npu[: self.layout.used_bytes]
        src, dst, sizes, counts = self.columns(self.npu)
        self.batches = [
            (src[i : i + MAX_BATCH], dst[i : i + MAX_BATCH], sizes[i : i + MAX_BATCH], counts[j : j + 1])
            for j, i in enumerate(range(0, capacity, MAX_BATCH))
        ]

    def columns(self, raw):
        layout = self.layout
        return (
            raw[layout.src_offset_bytes : layout.dst_offset_bytes].view(torch.int64),
            raw[layout.dst_offset_bytes : layout.sizes_offset_bytes].view(torch.int64),
            raw[layout.sizes_offset_bytes : layout.counts_offset_bytes].view(torch.int32),
            raw[layout.counts_offset_bytes : layout.used_bytes].view(torch.int32),
        )


def allocate_descriptor_bank(device, capacity: int) -> torch.Tensor:
    """Allocate one aligned packet per follower, independently of the Host KV pool."""
    layout = urma_packet_layout(capacity)
    return torch.empty((NUM_FOLLOWERS, layout.aligned_stride_bytes), dtype=torch.uint8, device=device)


class UrmaPrefetchResources:
    """Own the pool's prefetch stream. WorkspaceManager owns the descriptor banks."""

    def __init__(self, device):
        # Use the priority stream pool so prefetch never aliases the plan producer.
        self.stream = torch.npu.Stream(device=device, priority=-1)
        sync._pointer(self.stream)
        self.device = device
        self._closed = False

    def close(self):
        if not self._closed:
            torch.npu.synchronize(self.device)
            self._closed = True


def capture_device(ws, rows, topk, bindings, stream, build, *, limit: int | None = None):
    """Build all follower packets on the producer, then submit on one URMA stream."""
    lane = ws.urma_resources.stream
    producer = sync._pointer(stream)
    if sync._pointer(lane) == producer:
        raise RuntimeError("The plan producer shares an ACL stream with the URMA prefetch lane")
    if producer != ws.descriptor_producer_ptr:
        raise RuntimeError("The producer differs from the stream that owns the descriptor bank")
    bank = ws.descriptor_bank
    slots = rows * topk
    ticket = sync.capture_device_waits(stream, bank)
    build(bank, slots)
    descriptor_ready = torch.npu.Event()
    descriptor_ready.record(stream)
    ticket.descriptor_ready = descriptor_ready
    lane.wait_event(descriptor_ready)
    events = []
    # Keep full packet offsets and one empty submission for the zero-budget control.
    batches = None if limit is None else max(1, (limit + MAX_BATCH - 1) // MAX_BATCH)
    with torch.npu.stream(lane):
        for layer, (arena, *_addresses) in enumerate(bindings):
            frame = UrmaDescriptorFrame(bank[layer], slots)
            for args in frame.batches[:batches]:
                rc = arena.sparse_copy(*args, frame.npu.device)
                if rc != 0:
                    raise RuntimeError(f"A5 AICPU follower {layer + 2} sparse_copy returned {rc}")
            finished = torch.npu.Event()
            finished.record(lane)
            events.append([finished])
    ticket.payload_events = events
    return ticket
