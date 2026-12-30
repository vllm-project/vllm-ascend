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

# mypy: ignore-errors
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from vllm_ascend.observability.runtime_guard import processor as processor_mod
from vllm_ascend.observability.runtime_guard import state as state_mod
from vllm_ascend.observability.runtime_guard.action.queue import ActionQueue
from vllm_ascend.observability.runtime_guard.processor import RuntimeGuardProcessor
from vllm_ascend.observability.runtime_guard.state import DumpQuota, RequestGuardStore, WaveTracker

from ._helpers import bare_processor


class _Cfg:
    def auto_dump_max_times(self):
        return 2

    def auto_dump_cooldown_seconds(self):
        return 0


def test_wave_tracker_sample_stamp():
    wt = WaveTracker()
    wt.advance(has_scheduled_tokens=True)
    wt.record_sample_waves(["a", "b"])
    assert wt.take_sample_wave("a") == 1
    assert wt.take_sample_wave("a") is None


def test_dump_quota_consume():
    q = DumpQuota(_Cfg())
    assert q.can_consume()
    assert q.try_consume()
    assert q.total_count == 1


def test_processor_singleton_bind_get_reset():
    RuntimeGuardProcessor.reset_for_tests()
    assert RuntimeGuardProcessor.try_get() is None

    inits: list[object] = []
    rebinds: list[object] = []

    def _fake_init(self, runner):
        self.runner = runner
        self.action_executor = MagicMock()
        inits.append(runner)

    def _fake_rebind(self, runner):
        self.runner = runner
        rebinds.append(runner)

    def _fake_shutdown(self):
        return None

    r1, r2 = object(), object()
    with (
        patch.object(RuntimeGuardProcessor, "_init_from_runner", _fake_init),
        patch.object(RuntimeGuardProcessor, "_rebind_runner", _fake_rebind),
        patch.object(RuntimeGuardProcessor, "shutdown", _fake_shutdown),
    ):
        p1 = RuntimeGuardProcessor.bind(r1)
        p2 = RuntimeGuardProcessor.bind(r2)
        p3 = RuntimeGuardProcessor(r2)

    assert p1 is p2 is p3
    assert RuntimeGuardProcessor.get() is p1
    assert inits == [r1]
    assert rebinds == [r2, r2]
    assert p1.runner is r2

    RuntimeGuardProcessor.reset_for_tests()
    assert RuntimeGuardProcessor.try_get() is None


def test_action_queue_runs_job_async():
    done = threading.Event()
    seen: list[int] = []

    def job():
        seen.append(1)
        done.set()

    q = ActionQueue(maxsize=8, name="ut-runtime-guard-actions")
    q.start()
    try:
        q.submit(job)
        assert done.wait(timeout=2.0)
        assert seen == [1]
    finally:
        q.stop()


def test_action_queue_full_light_runs_inline_heavy_drops():
    # Light jobs still run inline on a full queue; heavy jobs are dropped
    # (never inline) — see also test_v9a in regressions.
    q = ActionQueue(maxsize=1, name="ut-runtime-guard-full")
    q.start()
    try:
        gate = threading.Event()

        def blocker():
            gate.wait(timeout=2.0)

        q.submit(blocker)
        time.sleep(0.05)
        q.submit(lambda: None)
        ran: list[int] = []
        q.submit(lambda: ran.append(1))
        assert ran == [1]
        heavy_ran: list[int] = []
        assert q.submit(lambda: heavy_ran.append(1), heavy=True) is False
        assert heavy_ran == []
        gate.set()
    finally:
        q.stop()


@pytest.mark.parametrize("reuse", ["late_append", "mark_finished"])
def test_reused_req_id_keeps_its_reaped_mark(monkeypatch, reuse):
    monkeypatch.setattr(state_mod, "REAPED_RING_MAX", 3)
    store = RequestGuardStore()
    store.get_or_create("a")
    store.clear("a")
    store.get_or_create("b")
    store.clear("b")
    if reuse == "late_append":
        store.append_output_ids("a", [1])
    else:
        store.mark_finished(["a"], wave=1)  # finish before the first sample
    assert store.kv_dump_allowed("a") is True
    reapable = store.list_reapable(current_wave=1)
    assert reapable == ["a"]
    store.clear_many(reapable)
    for rid in ("c", "d"):
        store.get_or_create(rid)
        store.clear(rid)
    # "a" was re-marked after "b", so only "b" is evicted.
    assert store.kv_dump_allowed("b") is True
    assert store.kv_dump_allowed("a") is False


def test_drain_probe_runs_outside_store_lock():
    store = RequestGuardStore()
    store.get_or_create("a")
    store.get_or_create("b")
    store.mark_finished(["a", "b"], wave=1)
    lock_free: list[bool] = []

    def _probe(rid):
        acquired = store._lock.acquire(blocking=False)
        lock_free.append(acquired)
        if acquired:
            store._lock.release()
            if rid == "b":
                store.add_cpu_jobs(["b"])  # pinned while probing
        return False

    store.set_drain_probe(_probe)
    assert store.list_reapable(current_wave=1) == ["a"]
    assert lock_free == [True, True]


def test_drain_probe_rechecks_forced_reap_after_id_reuse():
    store = RequestGuardStore()
    wave = 1 + store.max_deferred_waves
    store.mark_finished(["reused", "expired"], wave=1)
    store.mark_finished(["probe"], wave=wave)

    def _probe(rid):
        # Simulate a concurrent reap and reuse while the store lock is released.
        store.clear("reused")
        store.mark_finished(["reused"], wave=wave)
        return False

    store.set_drain_probe(_probe)
    reapable = store.list_reapable(current_wave=wave)
    replacement = store.get_state("reused")
    assert replacement is not None and replacement.finish_mark_wave == wave
    assert set(reapable) == {"expired", "probe"}
    store.clear_many(reapable)
    assert store.get_state("reused") is replacement


def test_reap_skips_replaced_pinned_and_newly_stamped_requests():
    store = RequestGuardStore()
    tracker = WaveTracker()
    wave = 1 + store.max_deferred_waves
    store.mark_finished(["reused", "expired"], wave=1)
    store.mark_finished(["cpu", "dump", "stamp", "drained"], wave=wave)
    probing = threading.Event()
    resume = threading.Event()
    cleared = []
    store.register_on_clear(cleared.append)
    detectors = MagicMock()
    # Failure on the first committed row must not skip hooks or the next row.
    detectors.clear_history.side_effect = [RuntimeError("cleanup failed"), None]

    def probe(rid):
        pending = tracker.pending(rid)
        if rid == "stamp":
            probing.set()
            resume.wait(timeout=5)
        return pending

    store.set_drain_probe(probe)
    with ThreadPoolExecutor(max_workers=1) as pool:
        sweep = pool.submit(store.reap_finished, current_wave=wave, detectors=detectors, wave_tracker=tracker)
        try:
            assert probing.wait(timeout=5)
            store.clear("reused")
            replacement = store.get_or_create("reused")
            store.add_cpu_jobs(["cpu"])
            store.add_dump_jobs(["dump"])
            tracker.record_sample_waves(["stamp", "reused"])
        finally:
            resume.set()
        sweep.result(timeout=5)

    assert store.get_state("reused") is replacement
    assert set(store.list_req_ids()) == {"reused", "cpu", "dump", "stamp"}
    assert tracker.pending("stamp") and tracker.pending("reused")
    assert sorted(cleared) == ["drained", "expired", "reused"]
    assert sorted(call.args[0] for call in detectors.clear_history.call_args_list) == ["drained", "expired"]


def test_reap_failure_does_not_skip_end_of_wave(monkeypatch):
    monkeypatch.setattr(processor_mod, "should_run_wave_sync_on_rank", lambda: True)
    p = bare_processor()
    p.runtime_config = SimpleNamespace(
        hot_reload_enabled=False, manual_dump_armed=lambda: False, dump_enabled=lambda: False
    )
    p._reap_finished_requests.side_effect = RuntimeError("reap boom")
    p.begin_wave(has_scheduled_tokens=False, scheduler_output=None)
    p.end_of_wave.assert_called_once()


def test_failed_alert_does_not_drop_later_alerts():
    p = bare_processor()
    del p._handle_alert
    p._handle_alert_impl = MagicMock(side_effect=[RuntimeError("alert boom"), None])
    alerts = [SimpleNamespace(incident_type="t", req_id=r) for r in ("a", "b")]
    p.detectors.check_before_sample.return_value = alerts
    p.check_before_sample(logits=None)
    assert [c.args[0] for c in p._handle_alert_impl.call_args_list] == alerts
