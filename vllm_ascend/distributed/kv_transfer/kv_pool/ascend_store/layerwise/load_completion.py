# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from __future__ import annotations

import os
import threading
from collections.abc import Callable
from typing import NoReturn

import torch
from vllm.logger import logger


def abort_npu_load_protocol(operation: str) -> NoReturn:
    """Exit without device teardown when a submitted wait cannot be serviced."""
    logger.exception("Layerwise NPU load protocol failed during %s; terminating worker", operation)
    # A failed Event call may already have submitted a wait or a record. Its
    # state is unknown, so retrying or fabricating signals is unsafe. Raising
    # into normal worker teardown can hang on those outstanding device waits.
    os._exit(1)


class LayerLoadCompletion:
    """A layer-owned ExternalEvent and its current step's consumption state.

    Completed synchronous GETs need no device signal. Otherwise the consumer
    submits a wait before the receiver records, even across reuse of the same
    ExternalEvent. The step fence retires both paths after draining the queue.
    """

    def __init__(
        self,
        done: torch.npu.ExternalEvent,
        producer_stream: torch.npu.SyncLaunchStream,
        wait_stream: torch.npu.Stream | None = None,
        *,
        async_get: bool = False,
    ) -> None:
        self.done = done
        self.producer_stream = producer_stream
        self._wait_stream = wait_stream
        self._lock = threading.Lock()
        self._async_get = async_get
        self._record_first: torch.npu.Event | None = None
        self._ready = False
        self._event_used = False
        self.submitted = False
        self.consumer_stream: torch.npu.Stream | None = None
        self._observed = False
        self._reset_fence: tuple[torch.npu.Stream, torch.npu.Event] | None = None

    def prepare(self) -> None:
        """Activate the reusable completion for this step's layer load."""
        if self.submitted:
            raise RuntimeError("Layer load completion was already submitted in this step")
        self.submitted = True

    def reset(self) -> None:
        """Clear host bookkeeping while preserving any device reuse dependency."""
        if self.submitted and (not self._observed or self.consumer_stream is not None):
            raise RuntimeError("Cannot reset an unconsumed layer load completion")
        self._ready = False
        self._event_used = False
        self.submitted = False
        self._observed = False
        self._record_first = None

    def wait(self, failure_checker: Callable[[], None] | None = None) -> torch.npu.Stream | None:
        if not self.submitted or self._observed:
            return self.consumer_stream
        if failure_checker is not None:
            failure_checker()
        try:
            stream = torch.npu.current_stream()
            waiter = self._wait_stream if self._wait_stream is not None else stream
            if self._reset_fence is not None:
                previous_stream, reset_done = self._reset_fence
                if waiter != previous_stream:
                    waiter.wait_event(reset_done)
                self._reset_fence = None
            # Serialize only the decision and wait submission, never the GET.
            # A record-first round followed by wait-first can look like two
            # consecutive waits to the ExternalEvent implementation.
            with self._lock:
                if not self._ready:
                    self.done.wait(waiter)
                    self._event_used = True
                elif self._record_first is not None:
                    stream.wait_event(self._record_first)
            if self._event_used and waiter != stream:
                stream.wait_stream(waiter)
        except Exception:
            abort_npu_load_protocol("consumer wait submission")
        self.consumer_stream = stream
        self._observed = True
        return stream

    def mark_consumed(self, reset_done: torch.npu.Event | None = None) -> None:
        """Retire this wait after synchronous reset or a queued reset fence."""
        if self.submitted and not self._observed:
            raise RuntimeError("Cannot consume a layer load completion before submitting its wait")
        if reset_done is not None and self.consumer_stream is not None:
            self._reset_fence = (self.consumer_stream, reset_done)
        self.consumer_stream = None

    def reset_device_event(self, stream: torch.npu.Stream) -> None:
        """Submit reset on the stream that consumed this step's signal."""
        if not self.submitted or not self._observed or self.consumer_stream != stream:
            raise RuntimeError("Cannot reset a layer load event before its consumer wait")
        if self._event_used:
            self.done.reset(stream)

    def record(self) -> None:
        # Async GET has enqueued all shards, but the device may still be writing.
        with self._lock:
            if not self.submitted or self._ready:
                raise RuntimeError("Expected one record per submitted layer load")
            if self._event_used:
                self.done.record(self.producer_stream)
            elif self._async_get:
                # Snapshot this layer only. Waiting on the producer stream later
                # could include future layers that need the current buffer.
                self._record_first = self.producer_stream.record_event()
            self._ready = True
