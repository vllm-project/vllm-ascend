# SPDX-License-Identifier: Apache-2.0
"""Per-stream descriptor staging with explicit asynchronous lifetime protection."""

import torch

MAX_CHUNKS = 256
MAX_SEQUENCES = 128
RING_SIZE = 8
DESC_ELEMENTS = MAX_CHUNKS * 3
OFFSET_ELEMENTS = MAX_SEQUENCES + 1
SLOT_ELEMENTS = ((DESC_ELEMENTS + OFFSET_ELEMENTS + 31) // 32) * 32


class DescriptorRing:
    def __init__(self, device):
        self.host = torch.zeros((RING_SIZE, SLOT_ELEMENTS), dtype=torch.int32, pin_memory=True)
        self.device = torch.empty((RING_SIZE, SLOT_ELEMENTS), dtype=torch.int32, device=device)
        self.host_array = self.host.numpy()
        self.slots = [{"cu": None, "event": None, "dirty": False, "pair": None} for _ in range(RING_SIZE)]
        self.lookup = {}
        self.cursor = 0
        self.hits = 0
        self.uploads = 0
        self.overflow_waits = 0
        self.active_index = None

    def protect_previous(self, cu):
        # Record only at a descriptor change, after all preceding consumers on
        # this stream. Repeated calls with identical cu never rewrite the data,
        # and do not need a per-layer NPU EventRecord.
        if self.active_index is None:
            return
        slot = self.slots[self.active_index]
        if slot["cu"] == cu or not slot["dirty"]:
            return
        if slot["event"] is None:
            slot["event"] = torch.npu.Event(enable_timing=False)
        slot["event"].record()
        slot["dirty"] = False

    def get(self, cu, rows, offsets):
        self.protect_previous(cu)
        index = self.lookup.get(cu)
        if index is not None:
            self.hits += 1
        else:
            index = None
            for step in range(RING_SIZE):
                candidate = (self.cursor + step) % RING_SIZE
                event = self.slots[candidate]["event"]
                if event is None or event.query():
                    index = candidate
                    break
            if index is None:
                index = self.cursor
                self.slots[index]["event"].synchronize()
                self.overflow_waits += 1
            old = self.slots[index]["cu"]
            if old is not None:
                del self.lookup[old]
            self.host_array[index, :DESC_ELEMENTS].reshape(MAX_CHUNKS, 3)[: len(rows)] = rows
            self.host_array[index, DESC_ELEMENTS : DESC_ELEMENTS + len(offsets)] = offsets
            self.device[index].copy_(self.host[index], non_blocking=True)
            self.slots[index]["cu"] = cu
            self.lookup[cu] = index
            self.cursor = (index + 1) % RING_SIZE
            self.uploads += 1
            desc = self.device[index, :DESC_ELEMENTS].view(MAX_CHUNKS, 3)[: len(rows)]
            off = self.device[index, DESC_ELEMENTS : DESC_ELEMENTS + len(offsets)]
            self.slots[index]["pair"] = (desc, off, index)
        self.active_index = index
        return self.slots[index]["pair"]

    def consumed(self, index):
        self.slots[index]["dirty"] = True

    def statistics(self):
        return {
            "host_allocations": 1,
            "device_allocations": 1,
            "slots": RING_SIZE,
            "hits": self.hits,
            "uploads": self.uploads,
            "overflow_waits": self.overflow_waits,
        }
