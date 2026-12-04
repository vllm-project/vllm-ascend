"""Cancellation of the shared attention gate is independent of device event health."""

import threading
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store import attention_fence
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.attention_fence import AttentionComputeStartGate


@pytest.mark.parametrize("record_failed", (False, True))
def test_cancel_wakes_host_waiters_without_creating_an_event(monkeypatch, record_failed):
    event = Mock(side_effect=RuntimeError("device event unavailable"))
    monkeypatch.setattr(torch, "npu", SimpleNamespace(Event=event, current_stream=lambda: object()), raising=False)
    gate = AttentionComputeStartGate()
    gate.on_start, gate.on_finish = Mock(), Mock()
    if record_failed:
        with pytest.raises(RuntimeError, match="unavailable"):
            gate.record()
    entered = threading.Event()

    def wait():
        entered.set()
        return gate.wait(timeout=5)

    with ThreadPoolExecutor(1) as threads:
        waiting = threads.submit(wait)
        assert entered.wait(2)
        gate.cancel()
        assert waiting.result(timeout=2)
    gate.cancel()
    gate.record()
    assert gate.wait(timeout=0)
    assert gate.on_start is None and gate.on_finish is None
    assert event.call_count == int(record_failed)


def test_normal_gate_wait_still_synchronizes_the_recorded_device_event(monkeypatch):
    event, started = Mock(), Mock()
    monkeypatch.setattr(torch, "npu", SimpleNamespace(Event=lambda: event, current_stream=lambda: 7), raising=False)
    gate = AttentionComputeStartGate()
    gate.on_start = started
    assert not gate.wait(timeout=0)
    gate.record()
    assert gate.wait(timeout=0)
    event.record.assert_called_once_with(7)
    event.synchronize.assert_called_once()
    started.assert_called_once()
    gate.cancel()
    assert gate.wait(timeout=0)
    event.synchronize.assert_called_once()


def test_load_boundary_keeps_v1_transfers_gated_until_attention(monkeypatch):
    load_event, compute_event, started = Mock(), Mock(), Mock()
    monkeypatch.setattr(
        torch, "npu", SimpleNamespace(Event=Mock(side_effect=[load_event, compute_event]), current_stream=lambda: 7)
    )
    monkeypatch.setattr(attention_fence, "_attention_load_gate", None)
    monkeypatch.setattr(attention_fence, "_attention_compute_start_gate", None)
    load_gate = attention_fence.reset_attention_load_gate()
    compute_gate = attention_fence.reset_attention_compute_start_gate()
    compute_gate.on_start = started

    attention_fence.record_attention_load_kv()

    assert load_gate.wait(timeout=0)
    assert not compute_gate.wait(timeout=0)
    started.assert_not_called()
    with attention_fence.attention_transfer_window():
        assert compute_gate.wait(timeout=0)
        started.assert_called_once()
    load_event.record.assert_called_once_with(7)
    compute_event.record.assert_called_once_with(7)
