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


class AttentionLoadGate:
    """Release future-layer loads after the current layer's load has completed.

    MemCache worker threads wait for this compute-stream event before starting
    the next layer's H2D/L2G transfer.
    """

    def __init__(self) -> None:
        self._condition = threading.Condition()
        self._event: torch.npu.Event | None = None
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

    def readiness(self) -> tuple[bool, bool]:
        """Nonblocking diagnostic query; does not record or synchronize events."""
        with self._condition:
            event = self._event
        return (False, False) if event is None else (True, bool(event.query()))

    def wait(self, timeout: float = 10.0, observer: Callable[[str], None] | None = None) -> bool:
        if observer is not None:
            observer("gate_record_wait_begin")
        with self._condition:
            while self._event is None:
                if not self._condition.wait(timeout=timeout):
                    if observer is not None:
                        observer("gate_record_wait_timeout")
                    return False
            event = self._event

        if observer is not None:
            observer("gate_record_wait_end")
            observer("gate_npu_wait_begin")
        event.synchronize()
        if observer is not None:
            observer("gate_npu_wait_end")
        return True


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


@contextmanager
def attention_transfer_window():
    """Allow transfers that can overlap attention."""
    with _lock:
        load_gate = _attention_load_gate
    if load_gate is not None:
        load_gate.record()
        on_attention_enter = load_gate.on_attention_enter
        if on_attention_enter is not None:
            load_gate.on_attention_enter = None
            on_attention_enter()
    yield
