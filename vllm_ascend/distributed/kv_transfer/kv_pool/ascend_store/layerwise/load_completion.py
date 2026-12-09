# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from __future__ import annotations

import os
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
    """One use of a worker-owned ExternalEvent, consumed by the compute stream.

    The receiver records ``done`` after the synchronous GET returns. Unlike a
    regular Event, ExternalEvent supports a consumer wait submitted before the
    producer record. Before recording the next layer, the receiver waits for
    the layer's load gate, recorded after the wait (and automatic reset).
    Multiple pending waits on this shared signal require validation against
    the deployed Torch-NPU ExternalEvent implementation.
    Only the receiver blocks on the acknowledgement; model dispatch does not.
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

    def record(self) -> None:
        # The backend must finish its writes before returning from GET. An
        # unrelated stream event cannot order backend-internal async copies.
        self.done.record(self.producer_stream)
