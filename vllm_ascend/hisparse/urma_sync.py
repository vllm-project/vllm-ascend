# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Per-replay Host handoff for HiSparse follower prefetch on Ascend 950.

The graph writes a plan-ready flag after publishing the mapped mailbox. A
private Host coordinator waits for it and snapshots the plan. The DMA lanes
per device context process their own shards of layers 2, 3, and 4 in order.
A follower's graph event waits for every lane's writes to its Hot cache.
"""

from __future__ import annotations

import contextlib
import ctypes as C
import functools
import os
import queue
import threading
import traceback
from collections.abc import Callable, Iterator

import torch

_SCOPE = threading.local()
_GRAPH_ATTR = "_urma_prefetch_slots"
_DEVICE_WAITS_ATTR = "_urma_device_waits"
_FLAG_STRIDE = 64  # Give each independently updated uint64 its own line.
_EQ = 1  # ACL_STREAM_WAIT_VALUE_EQ, as defined in acl_rt.h.
_TIMEOUT_MS = 120_000


class _Acl:
    def __init__(self) -> None:
        self.lib = C.CDLL("libascendcl.so")
        ptr = C.c_void_p
        signatures = {
            "aclrtGetCurrentContext": [C.POINTER(ptr)],
            "aclrtSetCurrentContext": [ptr],
            "aclrtCreateStream": [C.POINTER(ptr)],
            "aclrtDestroyStream": [ptr],
            "aclrtValueWait": [ptr, C.c_uint64, C.c_uint32, ptr],
            "aclrtValueWrite": [ptr, C.c_uint64, C.c_uint32, ptr],
            "aclrtSynchronizeStreamWithTimeout": [ptr, C.c_int32],
            "aclrtMemsetAsync": [ptr, C.c_size_t, C.c_int32, C.c_size_t, ptr],
        }
        for name, args in signatures.items():
            fn = getattr(self.lib, name)
            fn.argtypes = args
            fn.restype = C.c_int

    def call(self, name: str, *args) -> None:
        rc = getattr(self.lib, name)(*args)
        if rc:
            raise RuntimeError(f"{name} returned ACL error {rc}")

    def get_pointer(self, name: str) -> int:
        result = C.c_void_p()
        self.call(name, C.byref(result))
        if not result.value:
            raise RuntimeError(f"{name} returned a null pointer")
        return result.value

    def write(self, addr: int, value: int, stream: int) -> None:
        self.call("aclrtValueWrite", addr, value, 0, stream)

    def consume(self, addr: int, stream: int) -> None:
        self.call("aclrtValueWait", addr, 1, _EQ, stream)
        self.write(addr, 0, stream)

    def sync(self, stream: int) -> None:
        self.call("aclrtSynchronizeStreamWithTimeout", stream, _TIMEOUT_MS)


@functools.lru_cache(maxsize=1)
def _acl() -> _Acl:
    return _Acl()


def _pointer(stream) -> int:
    # Obtain the pointer *after* the preceding PyTorch tasks were issued. This
    # flushes pending Host submissions in torch_npu with task queues enabled.
    ptr = int(stream.npu_stream)
    if ptr == 0:
        raise RuntimeError("Follower prefetch requires a non-null NPU stream")
    return ptr


class LayerWaits:
    """Join the payload lanes only when their follower consumes Hot KV."""

    layers = 3

    def __init__(self, copy_stream) -> None:
        self._recorded = 0
        self.payload_events = None
        self._producer_id = copy_stream.stream_id
        self._device = copy_stream.device
        self.bank_release = None
        self.bank_release_stream = None

    def wait_layer(self, layer: int, compute_stream) -> None:
        """Capture this follower's H2D completion on its attention stream."""
        if not capturing() or layer != self._recorded or not 0 <= layer < self.layers:
            raise RuntimeError(f"Unexpected follower stage {layer}, expected {self._recorded}")
        if compute_stream.device != self._device or compute_stream.stream_id == self._producer_id:
            raise RuntimeError("The follower must wait on a separate attention stream on its NPU")
        if self.payload_events is None:
            raise RuntimeError("Missing AICPU follower payload events")
        for event in self.payload_events[layer]:
            compute_stream.wait_event(event)
        self._recorded += 1
        if self._recorded == self.layers and self.bank_release is not None:
            self.bank_release.record(compute_stream)
            self.bank_release_stream = compute_stream


class Ticket(LayerWaits):
    def __init__(self, copy_stream, prepare: Callable, layers: int, num_streams: int) -> None:
        if layers != self.layers or not callable(prepare):
            raise ValueError("Expected three followers and a per-replay plan callback")
        super().__init__(copy_stream)
        self.prepare = prepare
        self.num_streams = num_streams
        self.context = _acl().get_pointer("aclrtGetCurrentContext")
        self.flags = torch.empty(
            (1 + (layers + 1) * num_streams) * _FLAG_STRIDE, dtype=torch.uint8, device=copy_stream.device
        )
        self.base = self.flags.data_ptr()
        if self.base % 8:
            raise RuntimeError("Unaligned follower synchronization flags")

    def completion_flag(self, layer: int, shard: int) -> int:
        # Three host descriptor-ready flags and one device reuse acknowledgement per lane.
        return self.base + (1 + layer * self.num_streams + shard) * _FLAG_STRIDE

    def _transfer(self, stream: int, lanes) -> None:
        acl = _acl()
        acl.consume(self.base, stream)
        # Host visibility of the exported mailbox. This is a control-only
        # stream, so no pending H2D copy delays the next plan notification.
        acl.sync(stream)
        submit = self.prepare()
        for lane in lanes:
            lane.pending.put((self, submit))


class _Captured:
    def __init__(self, graph) -> None:
        self.graph = graph
        self.tickets: list[LayerWaits] = []
        self.follower_waits: dict[object, tuple[LayerWaits, int]] = {}
        self.device_banks: dict[int, LayerWaits] = {}


def capturing() -> bool:
    return getattr(_SCOPE, "active", None) is not None


def defer_follower_wait(ops, ticket: LayerWaits, layer: int) -> None:
    waits = _SCOPE.active.follower_waits
    if ops in waits:
        raise RuntimeError("A HiSparse follower has an unconsumed prefetch")
    waits[ops] = (ticket, layer)


def wait_for_follower(ops) -> None:
    if capturing():
        wait = _SCOPE.active.follower_waits.pop(ops, None)
        if wait is not None:
            ticket, layer = wait
            ticket.wait_layer(layer, torch.npu.current_stream())


@contextlib.contextmanager
def capture_scope(graph, *, require_arm_hook: bool = False) -> Iterator[None]:
    """Wrap the very same graph object whose replay function calls arm_replay."""
    if capturing():
        if _SCOPE.active.graph is not graph:
            raise RuntimeError("Nested follower captures on different graphs")
        yield
        return
    if hasattr(graph, _GRAPH_ATTR) or hasattr(graph, _DEVICE_WAITS_ATTR):
        raise RuntimeError("The follower graph already has a capture")
    group = _Captured(graph)
    _SCOPE.active = group
    try:
        yield
        if group.follower_waits or any(t._recorded != t.layers for t in group.tickets):
            raise RuntimeError("Missing follower completion wait during graph capture")
        host_tickets = tuple(ticket for ticket in group.tickets if isinstance(ticket, Ticket))
        device_waits = tuple(ticket for ticket in group.tickets if not isinstance(ticket, Ticket))
        if host_tickets:
            if require_arm_hook and not getattr(graph, "_urma_prefetch_replay_hook", False):
                raise RuntimeError(f"Missing follower replay hook on {type(graph).__qualname__}")
            setattr(graph, _GRAPH_ATTR, (host_tickets, False))
            if getattr(graph, "_urma_prefetch_replay_hook", False):
                graph._arm_urma_replay = arm_replay
        if device_waits:
            setattr(graph, _DEVICE_WAITS_ATTR, device_waits)
    finally:
        del _SCOPE.active


def publish_group(copy_stream, *, prepare: Callable, num_streams: int, layers: int = 3) -> Ticket:
    """Record a publication; a per-replay prepare callback snapshots dynamic input."""
    if not capturing():
        raise RuntimeError("publish_group requires FULL capture_scope")
    ticket = Ticket(copy_stream, prepare, layers, num_streams)
    _SCOPE.active.tickets.append(ticket)
    _acl().write(ticket.base, 1, _pointer(copy_stream))
    return ticket


def capture_device_waits(copy_stream, bank) -> LayerWaits:
    if not capturing():
        raise RuntimeError("Device descriptor prefetch requires a tracked FULL capture")
    group = _SCOPE.active
    address = bank.data_ptr()
    previous = group.device_banks.get(address)
    if previous is not None:
        if previous._recorded != previous.layers:
            raise RuntimeError("Cannot reuse a URMA descriptor bank before all follower waits")
        # The next writer may run on the shared producer as soon as this
        # packet's consumers finish. The producer can resolve before this wait.
        _pointer(previous.bank_release_stream)
        copy_stream.wait_event(previous.bank_release)
    ticket = LayerWaits(copy_stream)
    ticket.bank_release = torch.npu.Event()
    group.device_banks[address] = ticket
    group.tickets.append(ticket)
    return ticket


def _fatal_worker():
    # Releasing a graph consumer after a failed H2D would corrupt attention.
    message = "HiSparse follower transfer failed; stopping this worker process\n" + traceback.format_exc()
    try:
        os.write(2, message.encode(errors="replace"))
    finally:
        os._exit(70)


class _Lane:
    def __init__(self, context: int, device: int, shard: int) -> None:
        self.context = context
        self.device = device
        self.shard = shard
        self.pending: queue.SimpleQueue = queue.SimpleQueue()
        self.thread = threading.Thread(target=self._run, name=f"HiSparse-H2D-{shard}", daemon=True)
        self.thread.start()

    def _run(self):
        try:
            acl = _acl()
            acl.call("aclrtSetCurrentContext", self.context)
            stream = acl.get_pointer("aclrtCreateStream")
            while True:
                job = self.pending.get()
                if job is None:
                    break
                ticket, submit = job
                for layer in range(ticket.layers):
                    submit(layer, self.shard)
                    acl.write(ticket.completion_flag(layer, self.shard), 1, stream)
                # All three descriptor frames are reusable only after the graph
                # acknowledges this lane's final payload notification.
                acl.consume(ticket.completion_flag(ticket.layers, self.shard), stream)
                acl.sync(stream)
                del submit, ticket, job
            acl.call("aclrtDestroyStream", stream)
        except BaseException:
            _fatal_worker()


class _Worker:
    def __init__(self, context: int, stream_id: int) -> None:
        self.context = context
        self.stream_id = stream_id
        self.dispatcher = threading.get_ident()
        self.lanes: list[_Lane] = []
        self.pending: queue.SimpleQueue = queue.SimpleQueue()
        self.thread = threading.Thread(target=self._run, name="HiSparse-Plan", daemon=True)
        self.thread.start()

    def initialize(self, tickets: tuple[Ticket, ...]) -> None:
        # Capture allocates but does not initialize the flags. Clear them
        # out-of-graph before the FIRST replay can submit its first write or
        # the worker can issue its first wait. Never clear on later replays.
        num_streams = tickets[0].num_streams
        if any(ticket.num_streams != num_streams for ticket in tickets) or (
            self.lanes and len(self.lanes) != num_streams
        ):
            raise RuntimeError("Captured HiSparse graphs in one context must use the same URMA stream count")
        if not self.lanes:
            device = tickets[0].flags.device.index
            self.lanes = [_Lane(self.context, device, shard) for shard in range(num_streams)]
        acl = _acl()
        stream = acl.get_pointer("aclrtCreateStream")
        try:
            for ticket in tickets:
                size = ticket.flags.numel()
                acl.call("aclrtMemsetAsync", ticket.base, size, 0, size, stream)
            acl.sync(stream)
        finally:
            acl.call("aclrtDestroyStream", stream)

    def _run(self) -> None:
        try:
            acl = _acl()
            acl.call("aclrtSetCurrentContext", self.context)
            # A raw, independently created stream cannot alias a pooled
            # PyTorch stream already captured by the model.
            stream = acl.get_pointer("aclrtCreateStream")
            while True:
                tickets = self.pending.get()
                if tickets is None:
                    break
                for ticket in tickets:
                    ticket._transfer(stream, self.lanes)
                del tickets, ticket
            acl.call("aclrtDestroyStream", stream)
            for lane in self.lanes:
                lane.pending.put(None)
            for lane in self.lanes:
                lane.thread.join()
        except BaseException:
            _fatal_worker()


_workers: dict[int, _Worker] = {}


def arm_replay(graph) -> None:
    """Call once, immediately before enqueueing each real model replay."""
    entry = getattr(graph, _GRAPH_ATTR, None)
    if entry is None:
        return
    tickets, initialized = entry
    context = tickets[0].context
    replay_stream_id = torch.npu.current_stream().stream_id
    worker = _workers.get(context)
    if worker is None:
        worker = _Worker(context, replay_stream_id)
        _workers[context] = worker
    if worker.dispatcher != threading.get_ident() or worker.stream_id != replay_stream_id:
        raise RuntimeError("Follower graph replays require one ordered dispatch stream per device context")
    if not initialized:
        if any(t.context != context for t in tickets) or _acl().get_pointer("aclrtGetCurrentContext") != context:
            raise RuntimeError("The capture and replay must use the same NPU context")
        worker.initialize(tickets)
        setattr(graph, _GRAPH_ATTR, (tickets, True))
    worker.pending.put(tickets)


def close_graph(graph) -> None:
    """Release ticket references only after the caller synchronized this graph."""
    if hasattr(graph, _GRAPH_ATTR):
        delattr(graph, _GRAPH_ATTR)
        if getattr(graph, "_urma_prefetch_replay_hook", False):
            graph._arm_urma_replay = None
    if hasattr(graph, _DEVICE_WAITS_ATTR):
        delattr(graph, _DEVICE_WAITS_ATTR)


def close_workers() -> None:
    """Join transfer threads after all graphs finished, before device teardown."""
    for worker in _workers.values():
        worker.pending.put(None)
    for worker in _workers.values():
        worker.thread.join()
    _workers.clear()
