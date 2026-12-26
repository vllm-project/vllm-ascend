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
from typing import TYPE_CHECKING

import torch

from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.layerwise.layerwise_cache_layout import (
    has_shared_kv_sources,
)

if TYPE_CHECKING:
    from vllm.config import VllmConfig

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

    def wait(self, timeout: float = 10.0) -> bool:
        with self._condition:
            while self._event is None:
                if not self._condition.wait(timeout=timeout):
                    return False
            event = self._event

        event.synchronize()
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


def uses_attention_prefetch_gate(vllm_config: VllmConfig, *, use_layerwise: bool) -> bool:
    """Return True when layerwise AscendStore uses per-layer attention load gates."""
    if not use_layerwise:
        return False
    kv_transfer_config = getattr(vllm_config, "kv_transfer_config", None)
    if kv_transfer_config is None:
        return False
    extra_config = getattr(kv_transfer_config, "kv_connector_extra_config", None) or {}
    return "store_tp_size" not in extra_config and not has_shared_kv_sources(vllm_config)
