# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from __future__ import annotations

import os
import threading
from typing import NoReturn

import torch
from vllm.logger import logger

from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.attention_fence import AttentionLoadGate


def abort_npu_load_protocol(operation: str) -> NoReturn:
    """Exit without device teardown when a submitted wait cannot be serviced."""
    logger.exception("Layerwise NPU load protocol failed during %s; terminating worker", operation)
    # A failed Event call may already have submitted a wait or a record. Its
    # state is unknown, so retrying or fabricating signals is unsafe. Raising
    # into normal worker teardown can hang on those outstanding device waits.
    os._exit(1)


class LayerLoadCompletion:
    """One use of a layer-owned ExternalEvent on the compute stream.

    Layers have distinct signals so multiple consumer waits may be submitted
    before any producer record. Each signal is kept for the worker lifetime
    and reused only for that layer in subsequent steps. The receiver records
    it after synchronous GET and consumer wait submission, then waits for the
    load gate. Ordering the host calls as wait then record also clears legacy
    ExternalEvent single-wait bookkeeping for the next step; reset() is a
    no-op on the value-write path. The gate protects device-side consumption.
    Only the receiver blocks on this acknowledgement; model dispatch does not.
    """

    def __init__(
        self,
        done: torch.npu.ExternalEvent,
        producer_stream: torch.npu.Stream,
        load_gate: AttentionLoadGate,
    ) -> None:
        self.done = done
        self.producer_stream = producer_stream
        self.load_gate = load_gate
        self._wait_submitted = False
        self._consumer_ready = threading.Event()

    def wait(self) -> None:
        if self._wait_submitted:
            return
        try:
            stream = torch.npu.current_stream()
            self.done.wait(stream)
            self.load_gate.record(stream)
        except Exception:
            abort_npu_load_protocol("consumer wait/acknowledgement submission")
        self._wait_submitted = True
        self._consumer_ready.set()

    def record(self) -> None:
        # The backend must finish its writes before returning from GET. An
        # unrelated stream event cannot order backend-internal async copies.
        # Only the receiver waits on the CPU. Even a fast GET must not record
        # before wait(): a late wait would leave the legacy host-side guard
        # set, and reset() cannot clear it on the value-write implementation.
        self._consumer_ready.wait()
        self.done.record(self.producer_stream)


class LayerLoadSignalPool:
    """Keep one completion signal per layer for the worker lifetime.

    A single ExternalEvent cannot serve simultaneous pending layer waits.
    Completion objects are step-local, but their layer signals and producer
    stream survive until worker shutdown. The receiver acknowledgement and
    step drain must finish before a layer signal is used again.
    """

    def __init__(self, num_layers: int) -> None:
        self._done_events = [torch.npu.ExternalEvent() for _ in range(num_layers)]
        # Compute can already be waiting when GET finishes on the host.
        self._producer_stream = torch.npu.Stream()

    def create_completion(self, layer_id: int, load_gate: AttentionLoadGate) -> LayerLoadCompletion:
        return LayerLoadCompletion(self._done_events[layer_id], self._producer_stream, load_gate)
