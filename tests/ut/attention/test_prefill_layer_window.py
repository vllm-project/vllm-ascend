# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from vllm_ascend.attention.context_parallel import prefill_layer_window as plw


class _FakeEvent:
    def __init__(self, idx: int, *, ready: bool = False):
        self.idx = idx
        self.ready = ready
        self.sync_calls = 0

    def query(self) -> bool:
        return self.ready

    def synchronize(self) -> None:
        self.sync_calls += 1


def test_prefill_layer_window_rejects_non_positive():
    with pytest.raises(ValueError, match="positive"):
        plw.PrefillLayerWindow(0)
    with pytest.raises(ValueError, match="positive"):
        plw.PrefillLayerWindow(-1)


def test_prefill_layer_window_bounds_inflight_and_reuses_events(monkeypatch):
    created: list[_FakeEvent] = []
    recorded: list[_FakeEvent] = []

    def record_event(event=None):
        if event is None:
            event = _FakeEvent(len(created), ready=False)
            created.append(event)
        recorded.append(event)
        return event

    stream = SimpleNamespace(record_event=record_event)
    fake_npu = MagicMock()
    fake_npu.current_stream.return_value = stream
    monkeypatch.setattr(plw.torch, "npu", fake_npu, raising=False)

    window = plw.PrefillLayerWindow(max_inflight_layers=2)

    # First 2 layers allocate fresh events without synchronizing.
    for _ in range(2):
        with window.layer():
            pass
    assert len(created) == 2
    assert [e.sync_calls for e in created] == [0, 0]

    # 3rd layer synchronizes event 0 (not ready) and reuses it.
    with window.layer():
        pass
    assert len(created) == 2
    assert created[0].sync_calls == 1
    assert created[1].sync_calls == 0
    assert recorded[-1] is created[0]

    # 4th layer sees event 1 already ready -> skips synchronize, still reuses it.
    created[1].ready = True
    with window.layer():
        pass
    assert len(created) == 2
    assert created[1].sync_calls == 0
    assert recorded[-1] is created[1]
