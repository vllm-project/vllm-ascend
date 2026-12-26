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
import time
from unittest.mock import MagicMock, patch

from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store import attention_fence


def test_get_attention_load_gate_returns_single_instance_under_concurrency():
    attention_fence._attention_load_gate = None
    barrier = threading.Barrier(4)
    gates: list[attention_fence.AttentionLoadGate] = []
    gates_lock = threading.Lock()

    def worker() -> None:
        barrier.wait()
        gate = attention_fence.get_attention_load_gate()
        with gates_lock:
            gates.append(gate)

    threads = [threading.Thread(target=worker) for _ in range(4)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=2.0)

    assert len(gates) == 4
    assert len({id(gate) for gate in gates}) == 1


def test_attention_load_gate_wait_honors_monotonic_deadline_under_spurious_wakeups():
    gate = attention_fence.AttentionLoadGate()
    stop = threading.Event()

    def spurious_notifier() -> None:
        while not stop.is_set():
            with gate._condition:
                gate._condition.notify_all()
            time.sleep(0.01)

    notifier = threading.Thread(target=spurious_notifier, daemon=True)
    notifier.start()
    try:
        start = time.monotonic()
        assert gate.wait(timeout=0.05) is False
        elapsed = time.monotonic() - start
        assert elapsed < 0.5
    finally:
        stop.set()
        notifier.join(timeout=1.0)


def test_attention_transfer_window_invokes_on_attention_enter_once():
    gate = attention_fence.reset_attention_load_gate()
    calls = 0
    calls_lock = threading.Lock()
    barrier = threading.Barrier(4)

    def callback() -> None:
        nonlocal calls
        with calls_lock:
            calls += 1

    gate.on_attention_enter = callback
    fake_event = MagicMock()

    def enter_window() -> None:
        barrier.wait()
        with attention_fence.attention_transfer_window():
            pass

    with (
        patch(
            "vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.attention_fence.torch.npu.Event",
            return_value=fake_event,
        ),
        patch("vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.attention_fence.torch.npu.current_stream"),
    ):
        threads = [threading.Thread(target=enter_window) for _ in range(4)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(timeout=2.0)

    assert calls == 1
