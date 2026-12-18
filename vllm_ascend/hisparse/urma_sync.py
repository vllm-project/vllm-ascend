# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Graph-capture synchronization for HiSparse URMA follower prefetch on Ascend 950."""

from __future__ import annotations

import contextlib
import threading
from collections.abc import Iterator

import torch
from vllm.logger import logger

_SCOPE = threading.local()
_DEVICE_WAITS_ATTR = "_urma_device_waits"


def _pointer(stream) -> int:
    # Obtain the pointer after preceding PyTorch ops to flush torch_npu task queues.
    ptr = int(stream.npu_stream)
    if ptr == 0:
        raise RuntimeError("Follower prefetch requires a non-null NPU stream")
    return ptr


class LayerWaits:
    """Join the URMA prefetch stream only when each follower consumes Hot KV."""

    layers = 3

    def __init__(self, copy_stream) -> None:
        self._recorded = 0
        self.descriptor_ready: torch.Event
        self.payload_events: list[list[torch.Event]] | None = None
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
def capture_scope(graph) -> Iterator[None]:
    """Track URMA follower prefetch waits across one FULL graph capture."""
    if capturing():
        if _SCOPE.active.graph is not graph:
            raise RuntimeError("Nested follower captures on different graphs")
        yield
        return
    if hasattr(graph, _DEVICE_WAITS_ATTR):
        raise RuntimeError("The follower graph already has a capture")
    group = _Captured(graph)
    _SCOPE.active = group
    try:
        yield
        if group.follower_waits or any(t._recorded != t.layers for t in group.tickets):
            raise RuntimeError("Missing follower completion wait during graph capture")
        if group.tickets:
            setattr(graph, _DEVICE_WAITS_ATTR, tuple(group.tickets))
            logger.info_once(
                "HiSparse URMA captured %d follower prefetch group(s) into FULL graph.",
                len(group.tickets),
                scope="process",
            )
    finally:
        del _SCOPE.active


def capture_device_waits(copy_stream, bank) -> LayerWaits:
    if not capturing():
        raise RuntimeError("Device descriptor prefetch requires a tracked FULL capture")
    group = _SCOPE.active
    address = bank.data_ptr()
    previous = group.device_banks.get(address)
    if previous is not None:
        if previous._recorded != previous.layers:
            raise RuntimeError("Cannot reuse a URMA descriptor bank before all follower waits")
        _pointer(previous.bank_release_stream)
        copy_stream.wait_event(previous.bank_release)
    ticket = LayerWaits(copy_stream)
    ticket.bank_release = torch.npu.Event()
    group.device_banks[address] = ticket
    group.tickets.append(ticket)
    return ticket
