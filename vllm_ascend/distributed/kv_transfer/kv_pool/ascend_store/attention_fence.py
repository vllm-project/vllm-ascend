#
# Copyright (c) 2025 Huawei Technologies Co., Ltd. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#

from __future__ import annotations

import threading
from collections.abc import Callable
from contextlib import contextmanager

import torch

_lock = threading.RLock()
_attention_load_gate: AttentionLoadGate | None = None
_attention_compute_start_gate: AttentionComputeStartGate | None = None


class AttentionLoadGate:
    """Release future-layer loads after the current layer's load has completed.

    MemCache worker threads wait for this compute-stream event before starting
    the next layer's H2D/L2G transfer.
    """

    def __init__(self) -> None:
        self._condition = threading.Condition()
        self._event: torch.npu.Event | None = None
        self._cancelled = False
        self.on_attention_enter: Callable[[], None] | None = None

    def record(
        self,
        stream: torch.npu.Stream | None = None,
    ) -> None:
        with self._condition:
            if self._event is None:
                event = torch.npu.Event()
                event.record(stream or torch.npu.current_stream())
                self._event = event
                self._condition.notify_all()

    def cancel(self) -> None:
        """Release gated tasks after their caller has set its transfer abort flag."""
        self.record()

    def wait(self, timeout: float = 10.0) -> bool:
        with self._condition:
            while self._event is None and not self._cancelled:
                if not self._condition.wait(timeout=timeout):
                    return False
            if self._cancelled:
                return True
            event = self._event

        assert event is not None
        event.synchronize()
        return True


class AttentionComputeStartGate(AttentionLoadGate):
    """Start V1 transfers at the attention boundary."""

    def __init__(self) -> None:
        super().__init__()
        self.on_start: Callable[[], None] | None = None
        self.on_finish: Callable[[], None] | None = None

    def record(self, stream: torch.npu.Stream | None = None) -> None:
        with self._condition:
            if self._event is None and not self._cancelled:
                super().record(stream)
                if self.on_start is not None:
                    self.on_start()

    def cancel(self) -> None:
        """Release host waiters even when device event recording has failed."""
        with self._condition:
            self._cancelled = True
            self.on_start = None
            self.on_finish = None
            self._condition.notify_all()


def reset_attention_load_gate() -> AttentionLoadGate:
    """Create a per-layer load gate for future-layer prefetch tasks."""
    global _attention_load_gate
    load_gate = AttentionLoadGate()
    with _lock:
        _attention_load_gate = load_gate
    return load_gate


def get_attention_load_gate() -> AttentionLoadGate:
    with _lock:
        gate = _attention_load_gate
    if gate is None:
        gate = reset_attention_load_gate()
    return gate


def record_attention_load_kv() -> None:
    """Allow future-layer loads after the current layer's load has completed."""
    with _lock:
        gate = _attention_load_gate
    if gate is not None:
        gate.record()


def reset_attention_compute_start_gate() -> AttentionComputeStartGate:
    global _attention_compute_start_gate
    gate = AttentionComputeStartGate()
    with _lock:
        _attention_compute_start_gate = gate
    return gate


@contextmanager
def attention_transfer_window():
    """Release future-layer prefetches and V1 compute-gated transfers."""
    with _lock:
        load_gate = _attention_load_gate
        compute_gate = _attention_compute_start_gate
    if load_gate is not None:
        load_gate.record()
        on_attention_enter = load_gate.on_attention_enter
        if on_attention_enter is not None:
            load_gate.on_attention_enter = None
            on_attention_enter()
    if compute_gate is None:
        yield
        return
    try:
        compute_gate.record()
        yield
    finally:
        on_finish = compute_gate.on_finish
        if on_finish is not None:
            on_finish()
