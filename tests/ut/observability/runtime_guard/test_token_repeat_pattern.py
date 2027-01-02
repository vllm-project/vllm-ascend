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

"""Production Store -> manager CPU batch -> token_repeat lifecycle regressions."""

import importlib.util
import json
import subprocess
import sys
import unittest
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event, Lock, get_ident
from types import SimpleNamespace
from typing import TYPE_CHECKING
from unittest.mock import MagicMock, patch
from weakref import ref

import pytest

from vllm_ascend.observability.runtime_config.config import RuntimeConfig
from vllm_ascend.observability.runtime_guard.detector.manager import AfterSampleCpuSnapshot, DetectorManager
from vllm_ascend.observability.runtime_guard.io import RequestIoSnapshotManager
from vllm_ascend.observability.runtime_guard.native_pattern import rules
from vllm_ascend.observability.runtime_guard.native_pattern.pattern_config import PATTERN_RULES
from vllm_ascend.observability.runtime_guard.state import Incident, RequestGuardStore, WaveTracker

if TYPE_CHECKING:
    from vllm_ascend.observability.runtime_guard.processor import RuntimeGuardProcessor


BACKEND_LOADER = "vllm_ascend.observability.runtime_guard.detector.pattern_backend.load_pattern_backend"


class Backend:
    def __init__(self):
        self.calls = []
        self.fail = False
        self.bad_token = None

    def start(self):
        return SimpleNamespace(received=0, fired_at=-1, reason="", rule="", failed=False)

    def feed_events(self, states, rows):
        self.calls.append(rows)
        events = []
        for slot, (state, row) in enumerate(zip(states, rows)):
            if self.bad_token in row:
                state.failed = True
                raise ValueError("invalid token in this request")
            state.received += len(row)
            if row and row[-1] == 9:
                state.fired_at, state.reason, state.rule = state.received, "test reason", "test.rule"
                events.append((slot, state.fired_at, state.reason, state.rule))
            if self.fail:
                raise ValueError("partial consumption")
        return events

    def finish(self, state):
        return SimpleNamespace(is_ill=True, fired_at=state.received, reason="tail", rule="tail.rule")

    def progress(self, state):
        if state.failed:
            return None
        return state.received, state.received, state.fired_at, state.reason, state.rule


class _PatternFixture(unittest.TestCase):
    def setUp(self):
        RequestGuardStore.reset_for_tests()
        self.backend = Backend()
        loader = patch(BACKEND_LOADER, return_value=self.backend)
        self.load_backend = loader.start()
        self.addCleanup(loader.stop)
        self.config = RuntimeConfig(
            ensure_file=False, hot_reload=False, startup_overlay={"detector": {"token_repeat": {"enabled": True}}}
        )
        self.manager = DetectorManager(runtime_config=self.config, runner=None)
        self.det = self.manager._token_repeat_det
        self.addCleanup(RequestGuardStore.reset_for_tests)

    def configure(self, **values):
        # Inject a hot-reload revision, including invalid values used to test rollback.
        self.config._data["detector"]["token_repeat"].update(values)
        self.config._invalidate_hot_path_gates()
        self.config._version += 1

    def apply_config(self, **values):
        self.configure(**values)
        self.det.refresh_from_config()

    def snapshot(self, keys, rows, *, wave_by_req=None) -> AfterSampleCpuSnapshot:
        _, snap = self.manager.after_sample_hot_path(rows, keys, wave_by_req=wave_by_req)
        assert snap is not None
        return snap

    def sampled(self, keys, rows):
        return self.manager.run_after_sample_cpu(self.snapshot(keys, rows))

    def processor(self) -> "RuntimeGuardProcessor":
        from tests.ut.observability.runtime_guard._helpers import bare_processor

        processor = bare_processor()
        processor.detectors = self.manager
        del processor._reap_finished_requests  # Exercise the real reaper.
        return processor

    @contextmanager
    def paused_queue(self, processor):
        """Hold the only worker so each test can arrange its pending jobs."""
        from vllm_ascend.observability.runtime_guard.action.queue import ActionQueue

        queue = processor.action_executor.action_queue = ActionQueue(maxsize=1)
        entered, release = Event(), Event()
        try:
            self.assertTrue(queue.submit(lambda: (entered.set(), release.wait(5)), heavy=True))
            self.assertTrue(entered.wait(2))
            yield queue, release
        finally:
            release.set()
            queue.stop()

    def replace_method(self, obj, name, **kwargs):
        replacement = patch.object(obj, name, **kwargs)
        self.addCleanup(replacement.stop)
        return replacement.start()


class ProductionPatternTests(_PatternFixture):
    def test_wave_ranges_keep_the_pending_tail_and_clear_on_disable(self):
        store = RequestGuardStore.get()
        for wave in range(32):
            snap = self.snapshot(["r"], [[1]], wave_by_req={"r": wave})
            self.manager.run_after_sample_cpu(snap)
        owner = store.get_state("r")
        assert owner is not None and owner.output_waves is not None
        self.assertLessEqual(len(owner.output_waves), 2)
        self.assertEqual(owner.sample_at_token(32), (31, 32))
        self.assertEqual(owner.sample_at_token(33), (None, None))
        self.det.on_disabled()
        self.assertIsNone(owner.output_waves)

    def test_delayed_job_reads_and_reports_only_its_sampling_step(self):
        first = self.snapshot(["a"], [[1]])
        repeated = self.snapshot(["a"], [[1]])
        hit = self.snapshot(["a"], [[9]])
        self.snapshot(["a"], [[7]])
        self.assertEqual(self.manager.run_after_sample_cpu(first), [])
        self.assertEqual(self.manager.run_after_sample_cpu(repeated), [])
        (alert,) = self.manager.run_after_sample_cpu(hit)
        self.assertEqual((alert.req_id, alert.detail["fired_at"]), ("a", 3))
        self.assertEqual(self.manager.run_after_sample_cpu(first), [])
        self.assertEqual(self.backend.calls, [[[1]], [[1]], [[9]]])
        self.assertEqual(self.det._consumed_len["a"], 3)
        processor = self.processor()
        del processor._handle_alert
        processor.runner = SimpleNamespace()
        processor.runtime_config.report_save_sensitive_info.return_value = True
        processor.runtime_config.report_decode_token_ids.return_value = False
        processor._handle_alert(alert)
        detail = processor.action_executor.handle.call_args.kwargs["detail"]
        self.assertEqual((detail["output_token_ids"], detail["output_token_count"]), ([1, 1, 9], 3))

    def test_old_row_keeps_other_snapshot_indices(self):
        snap = self.snapshot(["old", "live", "clean", "stopped"], [[4, 4], [1, 9], [2], [9]])
        store = RequestGuardStore.get()
        store.mark_detection_stopped("stopped")
        store.clear("old", detectors=self.manager)
        self.sampled(["old"], [[5]])
        # The stale snapshot reaches an unread token in the new request with the same ID.
        store.append_output_ids("old", [9])
        alerts = self.manager.run_after_sample_cpu(snap)
        (hit,) = alerts
        self.assertEqual(
            (hit.req_id, hit.req_idx, hit.detail["fired_at"], hit.detail["reason"]), ("live", 1, 2, "test reason")
        )
        self.assertEqual(self.manager.run_after_sample_cpu(snap), [])
        self.assertEqual(self.backend.calls, [[[5]], [[1, 9], [2]]])
        self.det.check_all([[7], [8], [6]], ["old", "live", "clean"], expected_states=snap.request_states)
        self.assertEqual(self.backend.calls[-1], [[6]])
        self.assertEqual(store.new_output_ids_since("old", 0)[1], [5, 9])
        self.assertEqual(store.new_output_ids_since("live", 0)[1], [1, 9, 8])

    def test_repeat_report_uses_current_request_after_batch_reorder(self):
        import numpy as np

        def batch(ids, values):
            data = np.array(values).reshape(-1, 1)
            table = SimpleNamespace(block_table=SimpleNamespace(np=data), num_blocks_per_row=[1] * len(ids))
            return SimpleNamespace(
                req_ids=ids,
                req_id_to_index={rid: i for i, rid in enumerate(ids)},
                block_table=[table],
                token_ids_cpu=data,
                num_prompt_tokens=[1] * len(ids),
            )

        processor = self.processor()
        del processor._handle_alert
        processor.runtime_config.report_decode_token_ids.return_value = False
        processor.runtime_config.report_save_sensitive_info.return_value = True
        processor._last_input_batch = batch(["a", "b"], [10, 20])
        for live_ids, values, expected in [
            (["b", "a"], [22, 11], [11]),
            (["b"], [22], []),
        ]:
            processor.runner = SimpleNamespace(
                input_batch=batch(live_ids, values),
                requests={rid: SimpleNamespace(block_ids=([value],)) for rid, value in zip(live_ids, values)},
            )
            for idx in (0, None):  # queued CPU incident and terminal flush
                alert = Incident(incident_type="token_repeat", req_id="a", req_idx=idx)
                processor._handle_alert(alert)
                detail = processor.action_executor.handle.call_args.kwargs["detail"]
                self.assertEqual(
                    (alert.block_ids, detail["block_ids"], detail["prompt_token_ids"]),
                    (expected, expected, expected),
                )

    def test_old_warmup_failure_during_config_change(self):
        with self._while_building_backend(self.det.refresh_from_config, fail=True):
            self.apply_config(think_end=7)
        self.assertFalse(self.det.warmup_failed)
        self.assertEqual(len(self.sampled(["live"], [[9]])), 1)

    def test_discarded_reap_can_be_submitted_after_queue_restart(self):
        processor = self.processor()
        store = RequestGuardStore.get()
        snap = self.snapshot(["tail"], [[1, 2, 3]])
        owner = store.get_state("tail")
        assert owner is not None
        reset = processor._reap_discarded

        with self.paused_queue(processor) as (queue, release):

            def discarded():
                reset()
                release.set()

            processor._enqueue_after_sample_cpu(snap)
            self.assertEqual(owner.cpu_jobs, 1)
            store.mark_finished(["tail"], wave=0)
            with patch.object(processor, "_reap_discarded", side_effect=discarded) as callback:
                processor._reap_finished_requests()
                queue.stop()
                callback.assert_called_once()
            self.assertEqual(owner.cpu_jobs, 0)
            self.assertEqual(self.backend.calls, [])
            processor._reap_finished_requests()
            queue._queue.join()
            processor._handle_alert.assert_called_once()
            alert = processor._handle_alert.call_args.args[0]
            self.assertEqual((alert.req_id, alert.detail["fired_at"], alert.detail["reason"]), ("tail", 3, "tail"))
            self.assertIsNone(store.get_state("tail"))

    def test_cpu_job_pins_only_active_rows_with_output(self):
        processor = self.processor()
        store = RequestGuardStore.get()
        ids = ["empty", "padding", "stopped", "live"]
        owners = [store.get_or_create(rid) for rid in ids]
        store.mark_detection_stopped("stopped")
        with self.paused_queue(processor) as (queue, release):
            processor._enqueue_after_sample_cpu(self.snapshot(ids, [[], [-1], [8], [9]]))
            self.assertEqual([owner.cpu_jobs for owner in owners], [0, 0, 0, 1])
            release.set()
            queue._queue.join()
        self.assertEqual([owner.cpu_jobs for owner in owners], [0, 0, 0, 0])
        self.assertEqual(processor._handle_alert.call_args.args[0].req_idx, 3)

    def test_cpu_submit_error_releases_only_its_pin(self):
        processor = self.processor()
        processor.action_executor.action_queue.submit.side_effect = RuntimeError("worker unavailable")
        snap = self.snapshot(["live"], [[1]])
        store = RequestGuardStore.get()
        store.add_cpu_jobs(["live"])
        owner = store.get_state("live")
        assert owner is not None
        with self.assertRaisesRegex(RuntimeError, "worker unavailable"):
            processor._enqueue_after_sample_cpu(snap)
        self.assertEqual(owner.cpu_jobs, 1)

    def test_start_retry_preserves_monitored_suffix(self):
        self.apply_config(enabled=False)
        RequestIoSnapshotManager.get().append_batch(["live"], [[4, 5]])
        self.apply_config(enabled=True)
        with patch.object(self.backend, "start", side_effect=MemoryError):
            self.assertEqual(self.sampled(["live"], [[7]]), [])
        alerts = self.sampled(["live"], [[9]])
        self.assertEqual(self.backend.calls, [[[7, 9]]])
        self.assertEqual([(alert.req_id, alert.detail["fired_at"]) for alert in alerts], [("live", 4)])

    def test_disable_reenable_rejects_queued_old_snapshot(self):
        old = self.snapshot(["a"], [[1]])
        epoch = self.det.epoch
        self.configure(enabled=False)
        self.assertEqual(self.manager.finish_requests(["a"]), [])
        self.assertFalse(self.det._states)
        self.assertIsNone(self.det._backend)
        self.assertEqual(self.det.epoch, epoch + 1)
        state = RequestGuardStore.get().get_state("a")
        assert state is not None
        state.output_token_ids.clear()
        self.apply_config(enabled=True)
        self.assertEqual(self.manager.run_after_sample_cpu(old), [])
        self.assertFalse(self.backend.calls)
        self.sampled(["a"], [[9]])
        self.assertEqual(self.backend.calls, [[[9]]])

    def test_buffer_shrink_restarts_alert_state(self):
        self.sampled(["a"], [[1, 9]])
        state = RequestGuardStore.get().get_state("a")
        assert state is not None
        state.output_token_ids.clear()
        alerts = self.sampled(["a"], [[9]])
        self.assertEqual(alerts[0].detail["fired_at"], 1)

    def test_reap_cleans_up_after_finish_error(self):
        if importlib.util.find_spec("vllm") is None:
            self.skipTest("full vLLM runtime unavailable")
        processor = self.processor()
        self.replace_method(processor, "_current_wave", return_value=1)
        RequestIoSnapshotManager.get().append_batch(["bad-resource"], [[1]])
        RequestGuardStore.get().mark_finished(["bad-resource"], wave=0)
        with patch.object(self.manager, "finish_requests", side_effect=ValueError("invalid token_repeat resource")):
            processor._reap_finished_requests()
        self.assertIsNone(RequestGuardStore.get().get_state("bad-resource"))

    def test_real_queue_drains_tail_and_invalidates_force_reaped_snapshot(self):
        processor = self.processor()
        store = RequestGuardStore.get()
        now = store.max_deferred_waves
        self.replace_method(processor, "_current_wave", return_value=now)
        routed = []
        processor._handle_alert.side_effect = lambda alert, **kw: routed.append(
            (alert.req_id, alert.detail["reason"], store.get_state(alert.req_id) is not None)
        )
        with self.paused_queue(processor) as (queue, release):
            processor._enqueue_after_sample_cpu(self.snapshot(["expired", "live"], [[9], [1, 2]]))
            store.mark_finished(["expired"], wave=0)
            store.mark_finished(["live"], wave=now)
            with self.assertLogs("vllm_ascend.observability.runtime_guard.processor", level="WARNING") as logs:
                processor._run_reap_locked()
            self.assertIn("forced reap skips terminal token_repeat check", " ".join(logs.output))
            self.assertIsNone(store.get_state("expired"))
            self.assertEqual(store.get_state("live").cpu_jobs, 1)
            release.set()
            queue._queue.join()
        self.assertEqual(routed, [("live", "tail", True)])
        self.assertIsNone(store.get_state("live"))
        self.assertFalse(self.det._states)

    def test_reap_terminal_flush_runs_on_cpu_queue_not_engine_thread(self):
        processor = self.processor()
        store = RequestGuardStore.get()
        processor._reap_finished_requests()
        processor.action_executor.action_queue.submit.assert_not_called()
        order, finish_threads = [], []
        finish = self.manager.finish_requests

        def record_finish(*args, **kwargs):
            order.append("reap")
            finish_threads.append(get_ident())
            return finish(*args, **kwargs)

        self.replace_method(self.manager, "finish_requests", side_effect=record_finish)
        for expected in (["reap", "ordinary"], ["ordinary", "reap"]):
            with self.subTest(order=expected), self.paused_queue(processor) as (queue, release):
                order.clear()
                self.sampled(["a"], [[1, 2, 3]])
                store.mark_finished(["a"], wave=0)
                for kind in expected:
                    if kind == "ordinary":
                        self.assertTrue(queue.submit(lambda: order.append("ordinary"), heavy=True))
                        self.assertFalse(queue.submit(lambda: None, heavy=True))
                    else:
                        with patch.object(queue, "submit", wraps=queue.submit) as submitted:
                            processor._reap_finished_requests()
                            processor._reap_finished_requests()
                            submitted.assert_called_once()
                self.assertEqual(order, [])
                self.assertIsNotNone(store.get_state("a"))
                release.set()
                queue._queue.join()
                self.assertEqual(order, expected)
                self.assertIsNone(store.get_state("a"))
                self.assertFalse(self.det._states)
        self.assertNotIn(get_ident(), finish_threads)

    @contextmanager
    def _while_building_backend(self, operation, *, fail=False):
        self.apply_config(enabled=False)
        self.configure(enabled=True)
        entered, resume = Event(), Event()

        blocked_boundary = self.det._think_end

        def build(runner, think_end):
            if think_end != blocked_boundary:
                return self.backend
            entered.set()
            if not resume.wait(5):
                raise TimeoutError("test did not release the vocabulary build")
            if fail:
                raise ValueError("vocabulary build failed")
            return self.backend

        with patch(BACKEND_LOADER, side_effect=build), ThreadPoolExecutor(1) as pool:
            task = pool.submit(operation)
            try:
                self.assertTrue(entered.wait(2), "vocabulary build did not start")
                yield
            finally:
                resume.set()
                task.result(timeout=5)

    @patch("vllm_ascend.observability.runtime_guard.rank_gate.should_run_anomaly_check_on_rank", new=lambda _: True)
    def test_warmup_build_releases_guard_locks(self):
        processor = self.processor()
        processor.report_writer = MagicMock()
        runner = SimpleNamespace(ascend_config=SimpleNamespace(runtime_config=self.config))
        for entry, operation in (
            ("refresh", self.det.refresh_from_config),
            ("check_all", lambda: self.det.check_all(None, ["r"])),
            ("cascade", lambda: processor._apply_config_cascade(prev_needs_sample_hooks=False)),
            ("rebind", lambda: processor._rebind_runner(runner)),
        ):
            with self.subTest(entry=entry):
                with self._while_building_backend(operation):
                    for name, lock in (("reap", processor._reap_lock), ("detector", self.det._lock)):
                        self.assertTrue(lock.acquire(blocking=False), f"{entry} held the {name} lock during warmup")
                        lock.release()
                    self.assertIsInstance(self.det.epoch, int)
                self.assertIs(self.det._backend, self.backend)

    def test_finished_request_keeps_its_tail_during_warmup(self):
        from vllm_ascend.observability.runtime_guard.action.queue import ActionQueue

        processor = self.processor()
        processor.report_writer = MagicMock()
        queue = ActionQueue()
        self.addCleanup(queue.stop)
        processor.action_executor.action_queue = queue
        store = RequestGuardStore.get()
        wave = store.max_deferred_waves
        self.replace_method(processor, "_current_wave", return_value=wave)
        for fail in (False, True):
            with self.subTest(fail=fail):
                processor._handle_alert.reset_mock()
                store.append_output_ids("history", [1])
                with self._while_building_backend(
                    lambda: processor._apply_config_cascade(prev_needs_sample_hooks=False), fail=fail
                ):
                    self.snapshot(["tail", "forced"], [[1, 2, 3], [1]])
                    store.mark_finished(["tail", "history"], wave=wave)
                    store.mark_finished(["forced"], wave=0)
                    processor._run_reap_locked()
                    self.assertEqual(store.list_req_ids(), ["tail"])
                # The cascade itself schedules the last reap, even without a later sample.
                done = Event()
                self.assertTrue(queue.submit(done.set))
                self.assertTrue(done.wait(2))
                self.assertIsNone(store.get_state("tail"))
                if fail:
                    processor._handle_alert.assert_not_called()
                else:
                    processor._handle_alert.assert_called_once()
                    alert = processor._handle_alert.call_args.args[0]
                    self.assertEqual(
                        (alert.req_id, alert.detail["fired_at"], alert.detail["reason"]), ("tail", 3, "tail")
                    )

    def test_cpu_alert_delivery_rechecks_request_generation_and_config(self):
        store = RequestGuardStore.get()
        run = self.manager.run_after_sample_cpu
        for change in ("healthy", "reuse", "stop", "disable"):
            with self.subTest(change=change):
                processor = self.processor()
                snap = self.snapshot([change], [[9]])

                def change_after_detection(snapshot, change=change):
                    alerts = run(snapshot)
                    self.assertEqual(len(alerts), 1)
                    if change == "reuse":
                        store.clear(change, detectors=self.manager)
                        store.get_or_create(change)
                    elif change == "stop":
                        store.mark_detection_stopped(change)
                    elif change == "disable":
                        self.apply_config(enabled=False)
                    return alerts

                with patch.object(self.manager, "run_after_sample_cpu", side_effect=change_after_detection) as run_cpu:
                    processor._enqueue_after_sample_cpu(snap)
                    with self.assertNoLogs("vllm_ascend.observability.runtime_guard.processor", "ERROR"):
                        processor.action_executor.action_queue.submit.call_args.args[0]()
                run_cpu.assert_called_once_with(snap)
                self.assertEqual(processor._handle_alert.call_count, int(change == "healthy"))

    def test_delivery_lock_serializes_rebind_and_config_cascade(self):
        processor = self.processor()
        processor.detectors = MagicMock()
        processor.report_writer = MagicMock()
        lock = processor._reap_lock = Lock()
        runner = SimpleNamespace(ascend_config=SimpleNamespace(runtime_config=self.config))

        def assert_locked(*args, **kwargs):
            self.assertTrue(lock.locked())

        for method in ("apply_runtime_config", "rebind_runner"):
            action = getattr(processor.action_executor, method)
            detector = getattr(processor.detectors, method)
            action.side_effect = detector.side_effect = assert_locked
            if method == "rebind_runner":
                processor._rebind_runner(runner)
            else:
                processor._apply_config_cascade(prev_needs_sample_hooks=False)
            action.assert_called_once()
            detector.assert_called_once()

    def test_stale_jobs_cannot_pin_unpin_or_clear_a_reused_id(self):
        store = RequestGuardStore.get()
        self.sampled(["a"], [[1]])
        old = store.get_or_create("a")
        store.add_cpu_jobs(["a"])
        store.clear("a", detectors=self.manager)
        self.assertNotIn("a", self.det._states)

        (alert,) = self.sampled(["a"], [[9]])
        self.assertEqual(alert.detail["fired_at"], 1)
        native = self.det._states["a"]
        new = store.get_or_create("a")
        store.add_cpu_jobs(["a"])
        stale = {"a": ref(old)}
        store.add_cpu_jobs(["a"], expected_states=stale)
        self.assertEqual(new.cpu_jobs, 1)
        store.finish_cpu_jobs(["a"], expected_states=stale)
        self.assertEqual(new.cpu_jobs, 1)
        self.manager.clear_finished("a", expected_state=old)
        self.assertIs(self.det._states["a"], native)

    def test_terminal_drain_preserves_healthy_alert_when_other_requests_fail(self):
        ids = ["bad_feed", "healthy", "bad_finish"]
        self.sampled(["healthy"], [[1]])
        RequestIoSnapshotManager.get().append_batch(ids, [[0], [2, 3], [1, 2]])
        self.backend.bad_token = 0
        finish = self.backend.finish

        def finish_one(state):
            if state.received == 2:
                raise ValueError("finish failed")
            return finish(state)

        with patch.object(self.backend, "finish", side_effect=finish_one):
            (hit,) = self.manager.finish_requests(ids)
        self.assertEqual((hit.req_id, hit.detail), ("healthy", dict(fired_at=3, reason="tail", rule="tail.rule")))
        self.assertEqual(self.det._failed, {"bad_feed", "bad_finish"})
        self.assertEqual(self.det._consumed_len["healthy"], 3)
        self.assertEqual(self.manager.finish_requests(ids), [])

    def test_skipped_request_without_native_state_is_fully_cleaned(self):
        store = RequestGuardStore.get()
        self.assertEqual(self.det.check_all([[], ()], ["empty", "skipped"]), [])
        self.assertFalse(self.det._states)
        RequestIoSnapshotManager.get().append_batch(["skipped"], [[1, 2]])
        self.det.check_all(None, ["skipped"], {"skipped"})
        self.assertNotIn("skipped", self.det._states)
        self.assertEqual(self.det._consumed_len["skipped"], 2)
        store.clear("skipped", detectors=self.manager)
        self.assertNotIn("skipped", self.det._consumed_len)
        self.assertNotIn("skipped", self.det._owners)

    def test_reenable_does_not_replay_output_retained_for_other_detectors(self):
        self.sampled(["a"], [[1, 2]])
        self.apply_config(enabled=False)
        RequestIoSnapshotManager.get().append_batch(["a"], [[3]])
        self.assertIsNone(RequestGuardStore.get().get_or_create("a").output_waves)
        self.apply_config(enabled=True)
        self.backend.fail = True
        (hit,) = self.sampled(["a", "b"], [[9], [2]])
        self.assertEqual((hit.req_id, hit.detail["fired_at"]), ("a", 4))
        self.assertFalse(self.det._failed)
        self.backend.fail = False
        self.det.check_all(None, ["a", "b"])
        self.assertEqual(self.det._consumed_len, {"a": 4, "b": 1})
        self.manager.finish_requests(["a", "b"])
        self.assertEqual(self.backend.calls, [[[1, 2]], [[9], [2]], [[2]]])

    def test_detector_and_snapshot_do_not_retain_reaped_token_buffers(self):
        snap = self.snapshot(["a"], [[1] * 1024])
        self.manager.run_after_sample_cpu(snap)
        store = RequestGuardStore.get()
        old = ref(store.get_state("a"))
        store.clear("a")  # Even without detector cleanup, both references must be weak.
        self.assertIsNone(old())
        store.add_cpu_jobs(["a"], expected_states=snap.request_states)
        self.assertIsNone(store.get_state("a"))
        self.assertEqual(self.manager.run_after_sample_cpu(snap), [])
        (hit,) = self.sampled(["a"], [[9]])
        self.assertEqual(hit.detail["fired_at"], 1)

    def test_failed_slot_does_not_disable_untouched_or_completed_requests(self):
        self.backend.bad_token = 2
        with self.assertLogs("vllm_ascend.observability.runtime_guard.detector.token_repeat", "WARNING") as logs:
            self.sampled(["a", "bad", "c"], [[1], [2], [3]])
        self.assertIn("retrying once from the suffix start", " ".join(logs.output))
        # First strike: state discarded, one bounded retry armed, not quarantined.
        self.assertEqual(self.det._failed, set())
        # Second strike quarantines for the request lifetime (one log line).
        with self.assertLogs("vllm_ascend.observability.runtime_guard.detector.token_repeat", "WARNING") as logs2:
            self.sampled(["a", "bad", "c"], [[9], [9], [9]])
        self.assertIn("stopping repeat detection for this request", " ".join(logs2.output))
        self.assertEqual(self.det._failed, {"bad"})

        class NoSuffixRead(list):
            def __getitem__(self, index):
                raise AssertionError("read suffix of a settled request")

        for rid in ("a", "bad"):
            state = RequestGuardStore.get().get_state(rid)
            assert state is not None
            state.output_token_ids = NoSuffixRead(state.output_token_ids)
        alerts = self.sampled(["a", "bad", "c"], [[9], [9], [9]])
        # Quarantined: unread suffix never copied again. "c" was never fed in
        # batch 2 (the exception fired before its slot), so it re-consumes
        # [3, 9, 9] now and alerts at 3 ("a" already alerted via batch 2's
        # receipt recovery).
        self.assertEqual(self.backend.calls[-1], [[3, 9, 9]])
        self.assertEqual([(a.req_id, a.detail["fired_at"]) for a in alerts], [("c", 3)])

    def test_failed_slot_retry_recovers_after_transient_failure(self):
        self.backend.bad_token = 2
        self.sampled(["a", "bad", "c"], [[1], [2], [3]])
        self.backend.bad_token = None  # transient backend failure only
        alerts = self.sampled(["a", "bad", "c"], [[9], [9], [9]])
        # "bad" re-consumes its monitored suffix with a fresh state and alerts.
        self.assertEqual(self.det._failed, set())
        self.assertEqual(self.backend.calls[-1], [[9], [2, 9], [3, 9]])
        self.assertEqual([(a.req_id, a.detail["fired_at"]) for a in alerts], [("a", 2), ("bad", 2), ("c", 2)])

    def test_invalid_then_valid_config_change_preserves_the_monitored_suffix(self):
        self.sampled(["a"], [[1, 2]])
        state, epoch = self.det._states["a"], self.det.epoch
        self.configure(enabled=False, think_end=True)  # invalid type
        with self.assertRaises(ValueError):
            self.det.refresh_from_config()
        self.assertTrue(self.det.enabled)
        self.assertEqual(self.det.epoch, epoch)
        self.assertIs(self.det._states["a"], state)
        self.apply_config(enabled=True, think_end=17)
        (hit,) = self.sampled(["a"], [[9]])
        self.assertEqual(self.backend.calls[-1], [[9]])
        self.assertEqual(hit.detail["fired_at"], 3)

    @patch("vllm_ascend.observability.runtime_guard.rank_gate.should_run_anomaly_check_on_rank", new=lambda _: True)
    def test_warmup_only_on_enable_and_model_rebind(self):
        self.sampled(["a"], [[1]])
        self.det.check_all(None, ["a"])
        self.det.refresh_from_config()
        self.load_backend.assert_called_once()
        sections = {"token_repeat": {"enabled": True, "think_end": 7}, "spec_acceptance": {"enabled": True}}
        new = RuntimeConfig(ensure_file=False, hot_reload=False, startup_overlay={"detector": sections})
        self.assertEqual(self.config.config_version, new.config_version)
        runner = SimpleNamespace(ascend_config=SimpleNamespace(runtime_config=new))
        epoch = self.det.epoch
        self.manager.rebind_runner(runner)
        self.config = new
        self.assertTrue(all(det._runtime_config is new for det in self.manager._registry))
        self.assertTrue(self.manager._spec_det.enabled)
        self.assertGreater(self.det.epoch, epoch)
        self.assertEqual(self.load_backend.call_args.args, (runner, 7))
        self.assertEqual(self.load_backend.call_count, 2)
        self.load_backend.side_effect = RuntimeError("extension unavailable")
        with self.assertLogs("vllm_ascend.observability.runtime_guard.detector.token_repeat", level="WARNING"):
            self.det.rebind_runner(None)
        self.assertTrue(self.det.warmup_failed)
        self.assertIsNone(self.det._backend)
        self.assertFalse(self.manager.token_repeat_enabled())
        _, snap = self.manager.after_sample_hot_path([[9]], ["b"])
        self.assertIsNone(snap)
        self.assertEqual(self.backend.calls, [[[1]]])
        # Latched: refresh must not retry until disable/re-enable (or rebind clears latch).
        self.det.refresh_from_config()
        self.assertEqual(self.load_backend.call_count, 3)
        # Disable then re-enable clears latch and retries.
        self.apply_config(enabled=False)
        self.assertFalse(self.det.warmup_failed)
        self.load_backend.side_effect = None
        self.apply_config(enabled=True)
        self.assertFalse(self.det.warmup_failed)
        self.assertIs(self.det._backend, self.backend)
        self.assertTrue(self.manager.token_repeat_enabled())


class ResourceValidationTests(unittest.TestCase):
    def test_pattern_rule_loading(self):
        with TemporaryDirectory() as tmp:
            cfg = deepcopy(PATTERN_RULES)
            first = cfg["exact"][0]
            first["reason"] = first.pop("rule_id")
            legacy = Path(tmp) / "legacy.json"
            legacy.write_text(json.dumps(cfg), encoding="utf-8")
            self.assertEqual(rules.load_pattern_rules(str(legacy))["rules"][0], first["reason"])

            for section, key, value in (
                ("exact", "rule_id", ""),
                ("exact", "reason", "conflicting-id"),
                ("feature_windows", "wrep_long", 4096),
                ("feature_windows", "sdup", 17),
                ("exact", "pmin", 501),
                ("exact", "pmax", 1201),
                ("exact", "copies", 2**31),
            ):
                with self.subTest(key=key):
                    cfg = deepcopy(PATTERN_RULES)
                    target = cfg["exact"][0] if section == "exact" else cfg[section]
                    target[key] = value
                    path = Path(tmp) / f"{key}.json"
                    path.write_text(json.dumps(cfg), encoding="utf-8")
                    with self.assertRaisesRegex(ValueError, key):
                        rules.load_pattern_rules(str(path))

            # Keep the overflowing numbers as JSON literals instead of serializing them as Infinity.
            for op, literal in (("ge", "1e999"), ("le", "-1e999"), ("ge", "9" * 400)):
                with self.subTest(op=op, literal=literal):
                    cfg = deepcopy(PATTERN_RULES)
                    cfg["feature_rules"][0]["all"] = [{"f": 0, op: "LIMIT"}]
                    path = Path(tmp) / f"{op}.json"
                    path.write_text(json.dumps(cfg).replace('"LIMIT"', literal), encoding="utf-8")
                    with self.assertRaisesRegex(ValueError, rf"\.{op} must be a finite float"):
                        rules.load_pattern_rules(str(path))

    def test_warmup_covers_sparse_token_ids_and_model_padding(self):
        from tokenizers import Tokenizer, decoders, models  # type: ignore[import-untyped]

        from vllm_ascend.observability.runtime_guard.detector.pattern_backend import load_pattern_backend

        with self.assertRaisesRegex(ValueError, "requires"):
            load_pattern_backend(None, -1)
        with TemporaryDirectory() as tmp:
            source = Path(tmp) / "tokenizer.json"
            tokenizer = Tokenizer(models.BPE({"a": 0, "b": 1, "wait": 5}, []))
            tokenizer.decoder = decoders.ByteLevel()
            tokenizer.save(str(source))
            runner = SimpleNamespace(model_config=SimpleNamespace(tokenizer=tmp, get_vocab_size=lambda: 9))
            adapter = SimpleNamespace(PatternDetector=MagicMock())
            module = "vllm_ascend.observability.runtime_guard.native_pattern.adapter"
            with patch.dict(sys.modules, {module: adapter}):
                load_pattern_backend(runner, 5)
                args, kwargs = adapter.PatternDetector.call_args
                tables = args[0]
                self.assertEqual(kwargs, {"think_end": 5})
                self.assertTrue(tables["marker"][5])
                defaults = dict(norm=-1, chars=0, ws=0, run_char=-1, marker=False, sentence_end=False)
                for column, default in defaults.items():
                    self.assertEqual(len(tables[column]), 9)
                    self.assertEqual(tables[column][3], default)  # hole in the tokenizer
                    self.assertEqual(tables[column][8], default)  # padding in the model head
                for unmapped in (3, 8, 9):
                    with self.subTest(think_end=unmapped), self.assertRaisesRegex(ValueError, "outside"):
                        load_pattern_backend(runner, unmapped)
                with self.assertRaisesRegex(ValueError, "think_end"):
                    load_pattern_backend(runner, True)
                runner.model_config.get_vocab_size = lambda: 3
                load_pattern_backend(runner, -1)
                self.assertEqual(len(adapter.PatternDetector.call_args.args[0]["norm"]), 6)
            with patch.dict(sys.modules, {module: None}), self.assertRaisesRegex(RuntimeError, "compiled vllm-ascend"):
                load_pattern_backend(runner, -1)


@pytest.fixture(scope="class")
def native_pattern_extension(request, tmp_path_factory):
    module = "vllm_ascend.token_repeat_native"
    if importlib.util.find_spec(module) is not None:
        return

    import pybind11
    from filelock import FileLock

    import vllm_ascend

    # CPU installs skip the Ascend build. Share one temporary build across xdist workers.
    root = tmp_path_factory.getbasetemp()
    if hasattr(request.config, "workerinput"):
        root = root.parent
    build = root / "pattern-build"
    prefix = root / "pattern-install"
    with (
        FileLock(str(root / "pattern.lock")),
        patch.object(vllm_ascend, "__path__", [str(prefix), *vllm_ascend.__path__]),
    ):
        if importlib.util.find_spec(module) is None:
            source = Path(__file__).resolve().parents[4] / "csrc" / "observability"
            options = [
                "-DCMAKE_BUILD_TYPE=Release",
                f"-DPython_EXECUTABLE={sys.executable}",
                f"-Dpybind11_DIR={pybind11.get_cmake_dir()}",
                f"-DCMAKE_INSTALL_PREFIX={prefix}",
            ]
            subprocess.run(["cmake", "-S", source, "-B", build, *options], check=True)
            subprocess.run(["cmake", "--build", build, "--config", "Release", "--target", "install"], check=True)
            importlib.invalidate_caches()
        importlib.import_module(module)


@pytest.mark.usefixtures("native_pattern_extension")
class NativePatternTests(_PatternFixture):
    def setUp(self):
        import numpy as np

        from vllm_ascend.observability.runtime_guard.native_pattern import PatternDetector
        from vllm_ascend.observability.runtime_guard.native_pattern.reference import ReferenceDetector

        super().setUp()
        self.native, self.reference = PatternDetector, ReferenceDetector
        self.tables: dict[str, np.ndarray] = dict(
            norm=np.arange(256, dtype=np.int32),
            chars=np.ones(256, np.int16),
            ws=np.zeros(256, np.int16),
            run_char=np.full(256, -1, np.int32),
            marker=np.zeros(256, bool),
            sentence_end=np.zeros(256, bool),
        )

    def test_native_block_boundaries_tail_and_first_alert(self):
        from vllm_ascend.observability.runtime_guard.native_pattern import REASONS, RULES

        self.det._backend = self.native(self.tables)
        ref = self.reference(self.tables)
        self.assertEqual((REASONS[1], RULES[1]), ("exact_x3", "vllm[32,2000]x3"))

        def events(alerts):
            return [(a.detail["fired_at"], a.detail["reason"], a.detail["rule"]) for a in alerts]

        # At 96 tokens only finish can fire. From 128 onwards sampling must
        # keep the first hit even if the same chunk continues with clean tokens.
        stream = list(range(32)) * 4 + list(range(128, 190))
        for tokens, width, fired_at in (
            ([], 1, None),
            (stream[:63], 17, None),
            (stream[:64], 64, None),
            (stream[:65], 1, None),
            (list(range(1, 80)), 17, None),
            (stream[:95], 17, None),
            (stream[:96], 96, 96),
            (stream[:127], 64, 127),
            (stream[:128], 1, 128),
            (stream[:128], 128, 128),
            (stream[:129], 17, 128),
            (stream, len(stream), 128),
        ):
            with self.subTest(length=len(tokens), width=width):
                rid = f"{len(tokens)}-{width}"
                state, alerts = ref.start(), []
                for offset in range(0, len(tokens), width):
                    rows = [tokens[offset : offset + width]]
                    batch = self.sampled([rid], rows)
                    self.assertEqual(events(batch), [event[1:] for event in ref.feed_events([state], rows)])
                    alerts.extend(batch)
                self.assertEqual(len(alerts), int(fired_at == 128))
                if alerts:
                    self.assertEqual(alerts[0].detail["output_token_count"], len(tokens))
                alerts.extend(self.manager.finish_requests([rid]))
                result = ref.finish(state)
                self.assertEqual(
                    events(alerts), [(result.fired_at, result.reason, result.rule)] if result.is_ill else []
                )
                self.assertEqual(
                    events(alerts), [] if fired_at is None else [(fired_at, "exact_x3", "vllm[32,2000]x3")]
                )

    def sample_next_wave(self, processor, ids, rows):
        processor.wave_tracker.advance()
        processor.wave_tracker.record_sample_waves(ids)
        processor.check_after_sample(rows, ids)

    def test_queued_alert_uses_the_wave_containing_fired_at(self):
        self.det._backend = self.native(self.tables)
        processor = self.processor()
        tracker = processor.wave_tracker = WaveTracker()
        ids = ["late", "early"]
        tokens = list(range(32)) * 4
        self.assertEqual(self.sampled(ids, [tokens[:126], tokens[:127]]), [])
        with self.paused_queue(processor) as (queue, release):
            for _ in range(9):
                tracker.advance()
            self.sample_next_wave(processor, ids, [[30], [31]])
            # Wave 11 is dropped; the queued wave 10 job must stop at its own end.
            self.sample_next_wave(processor, ids, [[31, -1, 0], [0, 1]])
            release.set()
            queue._queue.join()
            self.assertEqual([call.args[0].req_id for call in processor._handle_alert.call_args_list], ["early"])
            self.sample_next_wave(processor, ids, [[1], [1]])
            queue._queue.join()
            self.assertEqual(
                [
                    (
                        call.args[0].req_id,
                        call.args[0].detail["fired_at"],
                        call.kwargs["arm_wave"],
                        call.args[0].detail["output_token_count"],
                    )
                    for call in processor._handle_alert.call_args_list
                ],
                [("early", 128, 10, 128), ("late", 128, 11, 129)],
            )

    def test_terminal_catchup_keeps_the_triggering_sample_without_a_wave_stamp(self):
        self.det._backend = self.native(self.tables)
        tokens = list(range(32)) * 4
        self.sampled(["r"], [tokens[:127]])
        # Neither CPU job runs. The first sample hits at 128 and also accepts token 129.
        self.snapshot(["r"], [[31, -1, 100]])
        self.snapshot(["r"], [[101]], wave_by_req={"r": 12})
        (alert,) = self.manager.finish_requests(["r"])
        self.assertIsNone(alert.wave)
        self.assertEqual((alert.detail["fired_at"], alert.detail["output_token_count"]), (128, 129))

    def test_reap_uses_last_token_wave_after_id_reuse_and_dropped_jobs(self):
        self.det._backend = self.native(self.tables)
        processor = self.processor()
        tracker = processor.wave_tracker = WaveTracker()
        processor.action_executor.action_queue.submit.return_value = False
        store = RequestGuardStore.get()
        ids = ["reused"]
        tokens = list(range(32)) * 3
        self.sample_next_wave(processor, ids, [tokens])
        store.clear("reused", detectors=self.manager)
        self.sample_next_wave(processor, ids, [tokens])
        self.sample_next_wave(processor, ids, [[]])
        store.mark_finished(ids, wave=tracker.current_wave())
        processor._run_reap_locked()
        processor._handle_alert.assert_called_once()
        alert = processor._handle_alert.call_args.args[0]
        self.assertEqual((alert.detail["fired_at"], alert.wave), (96, 2))
        self.assertIsNone(store.get_state("reused"))

    def test_failed_tail_restart_preserves_other_native_alert(self):
        detector = self.native(self.tables)
        store = RequestGuardStore.get()
        ids = ["healthy", "interrupted"]
        tokens = list(range(32)) * 3
        for failure in ("before_commit", "after_commit", "restart_oom"):
            with self.subTest(failure=failure):
                backend = self.det._backend = MagicMock(wraps=detector)
                snap = self.snapshot(ids, [tokens, tokens], wave_by_req=dict.fromkeys(ids, 0))
                self.assertEqual(self.manager.run_after_sample_cpu(snap), [])
                interrupted = self.det._states["interrupted"]

                def finish(state, interrupted=interrupted, failure=failure):
                    if state is interrupted:
                        if failure == "after_commit":
                            detector.finish(state)
                        raise ValueError("interrupted finish")
                    return detector.finish(state)

                backend.finish.side_effect = finish
                if failure == "restart_oom":
                    backend.start.side_effect = MemoryError
                store.mark_finished(ids, wave=1)
                processor = self.processor()
                processor._run_reap_locked()
                hits = [call.args[0] for call in processor._handle_alert.call_args_list]
                expected = ["healthy"] if failure == "restart_oom" else ids
                self.assertCountEqual([hit.req_id for hit in hits], expected)
                for hit in hits:
                    self.assertEqual(hit.wave, 0)
                    self.assertEqual(hit.detail, dict(fired_at=96, reason="exact_x3", rule="vllm[32,2000]x3"))
                self.assertEqual(backend.start.call_count, 2 if failure == "after_commit" else 3)
                self.assertEqual(backend.finish.call_count, 3 if failure == "before_commit" else 2)
                self.assertEqual(backend.feed_events.call_count, 2 if failure == "before_commit" else 1)
                self.assertFalse(store.list_req_ids())

    def test_native_bad_slot_preserves_other_requests(self):
        self.det._backend = self.native(self.tables)
        self.sampled(["before", "bad", "after"], [[1], [2, 256], list(range(32)) * 3])
        # Out-of-range token: first strike discards "bad"'s state and arms the
        # single retry; healthy cursors are untouched.
        self.assertEqual(self.det._failed, set())
        self.assertEqual(self.det._consumed_len["before"], 1)
        self.assertEqual(self.det._consumed_len.get("after", 0), 0)
        alerts = self.manager.finish_requests(["before", "bad", "after"])
        # The retried suffix hits the same out-of-range token: quarantined.
        self.assertEqual(self.det._failed, {"bad"})
        self.assertEqual(
            [(a.req_id, a.detail["fired_at"], a.detail["reason"], a.detail["rule"]) for a in alerts],
            [("after", 96, "exact_x3", "vllm[32,2000]x3")],
        )

    def test_native_rejects_invalid_compiled_rules(self):
        from vllm_ascend.observability.runtime_guard.native_pattern import adapter

        for key, index, value, error in (
            ("exact_params", (0, 2), 0, "exact"),
            ("exact_params", (0, 1), 2**31 - 1, "exact"),
            ("feature_windows", 4, 4096, "feature_windows"),
        ):
            with self.subTest(key=key, index=index):
                params = rules.load_pattern_rules().copy()
                params[key] = params[key].copy()
                params[key][index] = value
                with (
                    patch.object(adapter, "load_pattern_rules", return_value=params),
                    self.assertRaisesRegex(ValueError, error),
                ):
                    self.native(self.tables)

    def test_native_preflight_rejects_invalid_batch_before_consumption(self):
        backend = self.native(self.tables)
        foreign = self.native(self.tables)
        first, second = backend.start(), backend.start()
        for name, states, num_rows in (
            ("duplicate", [first, second, first], 3),
            ("foreign", [first, foreign.start()], 2),
            ("null", [first, None], 2),
            ("length", [first, second], 1),
        ):
            with self.subTest(name=name):
                with self.assertRaises((ValueError, RuntimeError, TypeError)):
                    backend.feed_events(states, [[1]] * num_rows)
                self.assertEqual((backend.progress(first)[0], backend.progress(second)[0]), (0, 0))

    def test_native_feed_events_releases_gil(self):
        from random import Random

        det = self.native(self.tables)
        rng = Random(97)
        row = rng.choices(range(256), k=20000)
        converted = Event()

        def last_row():
            yield from row
            converted.set()  # The worker can only finish once Python row conversion ends.

        with ThreadPoolExecutor(1) as pool:
            observer = pool.submit(converted.wait)
            interval = sys.getswitchinterval()
            try:
                sys.setswitchinterval(1.0)  # Avoid a Python timeslice between the signal and the native fold.
                events = det.feed_events([det.start(), det.start()], [row, last_row()])
                progressed = observer.done()
            finally:
                sys.setswitchinterval(interval)
                converted.set()
        self.assertTrue(progressed)
        self.assertEqual(events, [])

    def test_think_end_preserves_run_across_block_boundary(self):
        # Different raw IDs avoid exact repeats. Each contributes five copies
        # of the same character, so the 500th character lands in the tail.
        self.tables["chars"][:] = 5
        self.tables["run_char"][:] = ord("x")
        for think_end in (62, 63, 64):
            for detector_cls in (self.native, self.reference):
                with self.subTest(think_end=think_end, detector=detector_cls):
                    detector = detector_cls(self.tables, think_end=think_end)
                    state = detector.start()
                    self.assertEqual(detector.feed_events([state], [list(range(100))]), [])
                    result = detector.finish(state)
                    self.assertEqual((result.is_ill, result.fired_at, result.reason), (True, 100, "run_char"))

    def test_ngram_history_includes_only_the_last_4096_positions(self):
        from random import Random

        # Check only the last 4-gram for novelty at each 64-token boundary.
        cfg = deepcopy(PATTERN_RULES)
        cfg["feature_windows"]["novel_n4"] = 1
        cfg["feature_rules"] = [dict(title="repeat", rule_id="repeat", persist=1, all=[{"f": 2, "le": 0}])]
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "rules.json"
            path.write_text(json.dumps(cfg), encoding="utf-8")
            self.det._backend = self.native(self.tables, rules_path=str(path))

        # The intervening [0, 1, 6, 107] shares a bucket with key but has a different tag.
        key = [0, 1, 2, 3]
        gap = Random(42).choices(range(4, 256), k=4088) + [0, 1, 6, 107]
        rows = [[4] * 60 + key + gap + key, [4] * 59 + key + [4] + gap + key]
        (hit,) = self.sampled(["edge", "expired"], rows)
        self.assertEqual((hit.req_id, hit.detail["fired_at"], hit.detail["reason"]), ("edge", 4160, "repeat"))

    def test_think_end_limits_ngram_history_at_block_boundary(self):
        from random import Random

        # The normalized sequence repeats every 32 positions. Vary its raw
        # spellings so the exact-sequence rules do not mask the n-gram rule.
        self.tables["norm"] %= 32
        rng = Random(42)
        tokens = [i % 32 + 32 * rng.randrange(7) for i in range(1280)]
        tokens[511] = 255  # distinct boundary ID with the same normalized spelling
        for think_end, expected_at in ((None, 768), (255, 1280)):
            for detector_cls in (self.native, self.reference):
                with self.subTest(think_end=think_end, detector=detector_cls):
                    detector = detector_cls(self.tables, think_end=think_end)
                    events = detector.feed_events([detector.start()], [tokens])
                    self.assertEqual([(pos, reason) for _, pos, reason, _ in events], [(expected_at, "a5_dense")])
