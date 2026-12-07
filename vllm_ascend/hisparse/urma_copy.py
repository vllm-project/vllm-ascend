# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Card-issued URMA H2D from the canonical Host KV rows, one local rank."""

import numpy as np
import torch

from vllm_ascend.hisparse import urma_sync as sync

MAX_BATCH = 65536  # public DeviceCopy descriptor limit

_ZERO = np.iinfo(np.uintp).max


class Frame:
    """Views of a single descriptor packet. The graph captures one metadata copy."""

    def __init__(self, cpu, npu, capacity):
        self.capacity = capacity
        bins = (capacity + MAX_BATCH - 1) // MAX_BATCH
        used = 20 * capacity + 4 * bins
        self.npu = npu[:used]
        if cpu is not None:
            self.cpu = cpu[:used]
            self.sources, self.destinations, self.lengths, self.counts = (
                tensor.numpy() for tensor in self.columns(self.cpu)
            )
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


def fill_frame(frame, src, dst, lengths, *, host_base, hot_base, zero_base):
    """Host writes descriptors only; no KV bytes are read or staged here."""
    count = len(lengths)
    if count > frame.capacity or len(src) != count or len(dst) != count:
        raise ValueError("Descriptor count exceeds captured geometry")
    if count:
        if np.any(lengths > np.iinfo(np.int32).max) or not lengths.all():
            raise ValueError("Invalid AICPU copy length")
        src_out = frame.sources[:count].view(np.uint64)
        np.add(src, np.uint64(host_base), out=src_out)
        src_out[src == _ZERO] = zero_base
        np.add(dst, np.uint64(hot_base), out=frame.destinations[:count].view(np.uint64))
        frame.lengths[:count] = lengths
    for i in range(len(frame.counts)):
        frame.counts[i] = max(0, min(MAX_BATCH, count - MAX_BATCH * i))


class Resources:
    """Keep a rank's transport streams stable across all groups and graph buckets."""

    def __init__(self, device):
        # The normal Torch stream pool can wrap after eight allocations and
        # includes the model's plan producer. Keep payload on the priority pool.
        self.streams = tuple(torch.npu.Stream(device=device, priority=-1) for _ in range(sync.SHARDS))
        pointers = tuple(sync._pointer(lane) for lane in self.streams)
        if len(set(pointers)) != len(pointers):
            raise RuntimeError("AICPU prefetch requires distinct ACL streams for its transport lanes")
        self.frames = {}
        self.device_banks = {}
        self.workspaces = set()
        self.device = device

    def close(self):
        if self.workspaces or self.device_banks:
            torch.npu.synchronize(self.device)
            for workspace in self.workspaces:
                workspace.mapping.close()
            self.workspaces.clear()
        self.frames.clear()
        self.device_banks.clear()

    def reserve(self, capacity):
        if capacity not in self.frames:
            slots = _lane_capacity(capacity, len(self.streams))
            nbytes = 20 * slots + 4 * ((slots + MAX_BATCH - 1) // MAX_BATCH)
            self.frames[capacity] = [
                [
                    (
                        torch.zeros(nbytes, dtype=torch.uint8, device="cpu", pin_memory=True),
                        torch.empty(nbytes, dtype=torch.uint8, device=lane.device),
                    )
                    for lane in self.streams
                ]
                for _ in range(3)
            ]

    def device_bank(self, stream, capacity):
        # Every group waits for all three payloads on its producer stream
        # before a later producer task on that stream can overwrite the bank.
        # Distinct producers have distinct banks. Model graph replays are ordered.
        key = (sync._pointer(stream), capacity)
        if key not in self.device_banks:
            slots = _lane_capacity(capacity, sync.SHARDS)
            packet_bytes = 20 * slots + 4 * ((slots + MAX_BATCH - 1) // MAX_BATCH)
            packet_stride = (packet_bytes + 63) // 64 * 64
            bank = torch.empty((3, sync.SHARDS, packet_stride), dtype=torch.uint8, device=self.device)
            self.device_banks[key] = bank
        return self.device_banks[key]


def _lane_capacity(rows, lanes):
    if rows <= 0:
        raise ValueError("Captured follower plan must have positive capacity")
    return (rows + lanes - 1) // lanes


def capture(ws, rows, k, layouts, bindings, stream, prepare_spans):
    streams = ws.payload.streams
    producer = sync._pointer(stream)
    if any(sync._pointer(lane) == producer for lane in streams):
        raise RuntimeError("The plan producer shares an ACL stream with an AICPU prefetch lane")
    slots = _lane_capacity(rows * k, len(streams))
    frames = [[Frame(cpu, npu, slots) for cpu, npu in packets] for packets in ws.payload.frames[ws.capacity]]

    def prepare():
        spans = {layout: prepare_spans(ws, rows, k, layout) for layout in dict.fromkeys(layouts)}

        def submit(layer, lane):
            _, host_base, hot_base, zero_base = bindings[layer]
            fill_frame(
                frames[layer][lane],
                *spans[layouts[layer]][lane],
                host_base=host_base,
                hot_base=hot_base,
                zero_base=zero_base,
            )
            # The worker signals descriptors-ready after this returns. Each
            # frame stays immutable until the device releases the last one.

        return submit

    ticket = sync.publish_group(stream, layers=3, prepare=prepare)
    events = [[] for _ in bindings]
    for shard, lane in enumerate(streams):
        lane.wait_stream(stream)
        with torch.npu.stream(lane):
            for layer, packets in enumerate(frames):
                frame = packets[shard]
                sync._acl().consume(ticket.completion_flag(layer, shard), sync._pointer(lane))
                frame.npu.copy_(frame.cpu, non_blocking=True)
                for args in frame.batches:
                    rc = bindings[layer][0].sparse_copy(*args, frame.npu.device)
                    if rc != 0:
                        raise RuntimeError(f"A5 AICPU follower {layer + 2} lane {shard} sparse_copy returned {rc}")
                if layer == len(bindings) - 1:
                    sync._acl().write(ticket.completion_flag(len(bindings), shard), 1, sync._pointer(lane))
                event = torch.npu.Event()
                event.record(lane)
                events[layer].append(event)
    ticket.payload_events = events
    return ticket


def capture_device(ws, rows, topk, bindings, stream, build):
    """Build all packets once on the producer, then launch the existing eight lanes."""
    streams = ws.payload.streams
    producer = sync._pointer(stream)
    if any(sync._pointer(lane) == producer for lane in streams):
        raise RuntimeError("The plan producer shares an ACL stream with an AICPU prefetch lane")
    if producer != ws.bank_producer:
        raise RuntimeError("The producer differs from the stream that owns the descriptor bank")
    bank = ws.bank
    slots = _lane_capacity(rows * topk, len(streams))
    build(bank, slots)
    descriptor_ready = torch.npu.Event()
    descriptor_ready.record(stream)
    ticket = sync.capture_device_waits(stream)
    ticket.descriptor_ready = descriptor_ready
    events = [[] for _ in bindings]
    for shard, lane in enumerate(streams):
        lane.wait_event(descriptor_ready)
        with torch.npu.stream(lane):
            for layer, (arena, *_addresses) in enumerate(bindings):
                frame = Frame(None, bank[layer, shard], slots)
                for args in frame.batches:
                    rc = arena.sparse_copy(*args, frame.npu.device)
                    if rc != 0:
                        raise RuntimeError(f"A5 AICPU follower {layer + 2} lane {shard} sparse_copy returned {rc}")
                finished = torch.npu.Event()
                finished.record(lane)
                events[layer].append(finished)
    ticket.payload_events = events
    return ticket
