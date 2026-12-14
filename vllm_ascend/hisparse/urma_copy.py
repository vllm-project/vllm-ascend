# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Card-issued URMA H2D from the canonical Host KV rows, one local rank."""

import torch

from vllm_ascend.hisparse import urma_sync as sync

MAX_BATCH = 65536  # public DeviceCopy descriptor limit


class UrmaDescriptorFrame:
    """Views of a single device descriptor packet."""

    def __init__(self, npu, capacity):
        self.capacity = capacity
        bins = (capacity + MAX_BATCH - 1) // MAX_BATCH
        used = 20 * capacity + 4 * bins
        self.npu = npu[:used]
        src, dst, sizes, counts = self.columns(self.npu)
        self.batches = [
            (src[i : i + MAX_BATCH], dst[i : i + MAX_BATCH], sizes[i : i + MAX_BATCH], counts[j : j + 1])
            for j, i in enumerate(range(0, capacity, MAX_BATCH))
        ]

    def columns(self, raw):
        n = self.capacity
        return (
            raw[: 8 * n].view(torch.int64),
            raw[8 * n : 16 * n].view(torch.int64),
            raw[16 * n : 20 * n].view(torch.int32),
            raw[20 * n :].view(torch.int32),
        )


class UrmaPrefetchResources:
    """Keep a rank's URMA prefetch stream and device descriptor banks alive."""

    def __init__(self, device):
        # Use the priority stream pool so prefetch never aliases the plan producer.
        self.stream = torch.npu.Stream(device=device, priority=-1)
        sync._pointer(self.stream)
        self.device_banks = {}
        self.device = device

    def close(self):
        if self.device_banks:
            torch.npu.synchronize(self.device)
            self.device_banks.clear()

    def device_bank(self, stream, capacity):
        if capacity <= 0:
            raise ValueError("Captured follower plan must have positive capacity")
        key = (sync._pointer(stream), capacity)
        if key not in self.device_banks:
            packet_bytes = 20 * capacity + 4 * ((capacity + MAX_BATCH - 1) // MAX_BATCH)
            packet_stride = (packet_bytes + 63) // 64 * 64
            self.device_banks[key] = torch.empty((3, packet_stride), dtype=torch.uint8, device=self.device)
        return self.device_banks[key]


def capture_device(ws, rows, topk, bindings, stream, build):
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
    with torch.npu.stream(lane):
        for layer, (arena, *_addresses) in enumerate(bindings):
            frame = UrmaDescriptorFrame(bank[layer], slots)
            for args in frame.batches:
                rc = arena.sparse_copy(*args, frame.npu.device)
                if rc != 0:
                    raise RuntimeError(f"A5 AICPU follower {layer + 2} sparse_copy returned {rc}")
            finished = torch.npu.Event()
            finished.record(lane)
            events.append([finished])
    ticket.payload_events = events
    return ticket
