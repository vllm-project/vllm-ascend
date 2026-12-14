# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from __future__ import annotations

import os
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

    The compute stream may wait before the receiver records on a separate
    stream after synchronous GET. A reset queued on the consuming stream
    must complete before either side can reuse the signal.
    """

    def __init__(
        self,
        done: torch.npu.ExternalEvent,
        producer_stream: torch.npu.Stream,
    ) -> None:
        self.done = done
        self.producer_stream = producer_stream
        self.submitted = False
        self.consumer_stream: torch.npu.Stream | None = None
        self._wait_submitted = False
        self._reset_fence: tuple[torch.npu.Stream, torch.npu.Event] | None = None

    def prepare(self) -> None:
        """Activate the reusable completion for this step's layer load."""
        if self.submitted:
            raise RuntimeError("Layer load completion was already submitted in this step")
        self.submitted = True

    def reset(self) -> None:
        """Clear host bookkeeping while preserving any device reuse dependency."""
        if self.submitted and (not self._wait_submitted or self.consumer_stream is not None):
            raise RuntimeError("Cannot reset an unconsumed layer load completion")
        self.submitted = False
        self._wait_submitted = False

    def wait(self, failure_checker: Callable[[], None] | None = None) -> torch.npu.Stream | None:
        if not self.submitted or self._wait_submitted:
            return self.consumer_stream
        if failure_checker is not None:
            failure_checker()
        try:
            stream = torch.npu.current_stream()
            if self._reset_fence is not None:
                previous_stream, reset_done = self._reset_fence
                if stream != previous_stream:
                    stream.wait_event(reset_done)
                self._reset_fence = None
            self.done.wait(stream)
        except Exception:
            abort_npu_load_protocol("consumer wait submission")
        self.consumer_stream = stream
        self._wait_submitted = True
        return stream

    def mark_consumed(self, reset_done: torch.npu.Event | None = None) -> None:
        """Retire this wait after synchronous reset or a queued reset fence."""
        if self.submitted and not self._wait_submitted:
            raise RuntimeError("Cannot consume a layer load completion before submitting its wait")
        if reset_done is not None and self.consumer_stream is not None:
            self._reset_fence = (self.consumer_stream, reset_done)
        self.consumer_stream = None

    def reset_device_event(self, stream: torch.npu.Stream) -> None:
        """Submit reset on the stream that consumed this step's signal."""
        if not self.submitted or not self._wait_submitted or self.consumer_stream != stream:
            raise RuntimeError("Cannot reset a layer load event before its consumer wait")
        self.done.reset(stream)

    def record(self) -> None:
        assert self.submitted
        # The backend must finish its writes before returning from GET. An
        # unrelated stream event cannot order backend-internal async copies.
        self.done.record(self.producer_stream)
