# Copyright (c) 2025 Huawei Technologies Co., Ltd. All Rights Reserved.
# Copyright 2023 The vLLM team.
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
# This file is a part of the vllm-ascend project.
#
"""Unit tests for the AscendStore PUT failure policy and its fail-closed split.

The tests cover three layers that must agree on the same policy:

* ``resolve_store_failure_policy``: precedence and fallback to ``preserve``.
* ``KVCacheStoreSendingThread``: which failures may release source blocks.
* ``BaseKVPoolScheduler``: the one-way degraded latch and its lookup gate.
"""

import os
import threading
import unittest
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import MagicMock, patch

import vllm.envs as core_envs

from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.backend.base import PutResult
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.kv_transfer import (
    KVCacheStoreSendingThread,
    QuiescedStoreError,
    UnknownStoreOwnership,
)
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.metadata import (
    AscendStoreKVConnectorWorkerMetadata,
    ChunkedTokenDatabase,
    KeyMetadata,
    ReqMeta,
)
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.pool_scheduler import BaseKVPoolScheduler
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.pool_worker import BaseKVPoolWorker
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.store_failure_policy import (
    GRACEFUL_DEGRADE_ENV_VAR,
    resolve_store_failure_policy,
)

_SUPPORTED = {"use_layerwise": False, "tp_mismatch": False}


def _make_thread(hbm_on_failure: bool) -> KVCacheStoreSendingThread:
    token_database = MagicMock()
    token_database.group_block_len = [[16]]
    token_database.hash_block_size = 16
    thread = KVCacheStoreSendingThread(MagicMock(), token_database, 16, 0)
    thread.hbm_on_failure = hbm_on_failure
    return thread


class TestResolveStoreFailurePolicy(unittest.TestCase):
    def setUp(self) -> None:
        self._previous = os.environ.pop(GRACEFUL_DEGRADE_ENV_VAR, None)
        core_flag = patch.object(core_envs, GRACEFUL_DEGRADE_ENV_VAR, None, create=True)
        core_flag.start()
        self.addCleanup(core_flag.stop)

    def tearDown(self) -> None:
        os.environ.pop(GRACEFUL_DEGRADE_ENV_VAR, None)
        if self._previous is not None:
            os.environ[GRACEFUL_DEGRADE_ENV_VAR] = self._previous

    @patch("vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.store_failure_policy.logger")
    def test_defaults_to_hbm_only(self, mocked_logger: MagicMock) -> None:
        self.assertTrue(resolve_store_failure_policy({}, **_SUPPORTED))
        self.assertFalse(mocked_logger.warning.called)
        mocked_logger.info.assert_called_once_with("store_failure_policy=%s (source=%s%s)", "hbm_only", "default", "")

    def test_process_env_zero_selects_preserve(self) -> None:
        for value in ("0", "false", "FALSE", " 0 "):
            with self.subTest(value=value):
                os.environ[GRACEFUL_DEGRADE_ENV_VAR] = value
                self.assertFalse(resolve_store_failure_policy({}, **_SUPPORTED))

    def test_process_env_one_selects_hbm_only(self) -> None:
        for value in ("1", "true", " TRUE "):
            with self.subTest(value=value):
                os.environ[GRACEFUL_DEGRADE_ENV_VAR] = value
                self.assertTrue(resolve_store_failure_policy({}, **_SUPPORTED))

    @patch("vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.store_failure_policy.logger")
    def test_core_policy_reports_its_source_for_both_values(self, mocked_logger: MagicMock) -> None:
        for value, policy in ((True, "hbm_only"), (False, "preserve")):
            with self.subTest(value=value), patch.object(core_envs, GRACEFUL_DEGRADE_ENV_VAR, value):
                mocked_logger.reset_mock()
                self.assertEqual(resolve_store_failure_policy({}, **_SUPPORTED), value)
                mocked_logger.info.assert_called_once_with(
                    "store_failure_policy=%s (source=%s%s)", policy, "vllm_envs", ""
                )

    def test_process_environment_overrides_core_policy(self) -> None:
        for raw, core_value, expected in (("1", False, True), ("0", True, False)):
            with self.subTest(raw=raw), patch.object(core_envs, GRACEFUL_DEGRADE_ENV_VAR, core_value):
                os.environ[GRACEFUL_DEGRADE_ENV_VAR] = raw
                self.assertEqual(resolve_store_failure_policy({}, **_SUPPORTED), expected)

    def test_blank_process_env_counts_as_unset(self) -> None:
        for value in ("", "   "):
            with self.subTest(value=value):
                os.environ[GRACEFUL_DEGRADE_ENV_VAR] = value
                self.assertTrue(resolve_store_failure_policy({}, **_SUPPORTED))

    def test_invalid_process_env_is_rejected(self) -> None:
        os.environ[GRACEFUL_DEGRADE_ENV_VAR] = "maybe"
        with self.assertRaisesRegex(ValueError, GRACEFUL_DEGRADE_ENV_VAR):
            resolve_store_failure_policy({}, **_SUPPORTED)

    def test_explicit_extra_config_overrides_env(self) -> None:
        os.environ[GRACEFUL_DEGRADE_ENV_VAR] = "1"
        self.assertFalse(resolve_store_failure_policy({"store_failure_policy": "preserve"}, **_SUPPORTED))
        self.assertTrue(resolve_store_failure_policy({"store_failure_policy": "hbm_only"}, **_SUPPORTED))

    def test_invalid_extra_config_is_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "preserve or hbm_only"):
            resolve_store_failure_policy({"store_failure_policy": "bogus"}, **_SUPPORTED)

    @patch("vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.store_failure_policy.logger")
    def test_layerwise_falls_back_to_preserve_with_reason(self, mocked_logger: MagicMock) -> None:
        self.assertFalse(resolve_store_failure_policy({}, use_layerwise=True, tp_mismatch=False))
        mocked_logger.info.assert_called_once_with(
            "store_failure_policy=%s (source=%s%s)",
            "preserve",
            "default",
            ", fell back from hbm_only: layerwise",
        )

    def test_tp_mismatch_falls_back_to_preserve(self) -> None:
        self.assertFalse(resolve_store_failure_policy({}, use_layerwise=False, tp_mismatch=True))

    def test_explicit_hbm_only_in_layerwise_fails_fast(self) -> None:
        with self.assertRaisesRegex(ValueError, "non-layerwise"):
            resolve_store_failure_policy({"store_failure_policy": "hbm_only"}, use_layerwise=True, tp_mismatch=False)

    def test_explicit_hbm_only_in_tp_mismatch_fails_fast(self) -> None:
        with self.assertRaisesRegex(ValueError, "matched TP"):
            resolve_store_failure_policy({"store_failure_policy": "hbm_only"}, use_layerwise=False, tp_mismatch=True)


class TestSendingThreadFailureContract(unittest.TestCase):
    def test_submitted_timeout_keeps_bulk_and_boundary_sources_reserved(self) -> None:
        for boundary in (False, True):
            with self.subTest(boundary=boundary), ThreadPoolExecutor(max_workers=1) as executor:
                reading = threading.Event()
                release = threading.Event()

                def source_read(reading=reading, release=release):
                    reading.set()
                    if not release.wait(timeout=10):
                        raise TimeoutError("source read was not released")

                pending = executor.submit(source_read)
                self.assertTrue(reading.wait(timeout=5))
                database = ChunkedTokenDatabase([KeyMetadata("timeout", 0, 0, 0)], [16], None)
                database.set_group_buffers({0: [0x1000]}, {0: [64]}, {0: [64]})
                backend = MagicMock(requires_exists_before_put=False)
                backend.put.return_value = [False]
                sender = KVCacheStoreSendingThread(backend, database, 16, 0)
                sender.hbm_on_failure = True
                request = ReqMeta(
                    "timed-out",
                    token_len_chunk=16,
                    can_save=True,
                    event_id=7,
                    block_ids=[1],
                    block_hashes=[bytes(32)],
                    boundary_puts=[(0, 1, 16)] if boundary else None,
                )
                sender.add_stored_request(request)
                sender.request_queue.put(request)
                try:
                    with self.assertRaises(UnknownStoreOwnership):
                        sender._handle_request(sender.request_queue.get_nowait())
                    self.assertFalse(pending.done())
                    self.assertTrue(sender.is_stored_request(request.req_id))
                    self.assertEqual(sender.completed_events, {})
                    self.assertNotIn(request.req_id, sender.finished_requests)
                    self.assertEqual(backend.put.call_count, 1)
                    self.assertEqual(sender.request_queue.unfinished_tasks, 0)
                finally:
                    release.set()
                    pending.result(timeout=5)

    def test_explicit_terminal_put_evidence_controls_source_release(self) -> None:
        for boundary in (False, True):
            for completed in (False, True):
                with self.subTest(boundary=boundary, completed=completed):
                    database = ChunkedTokenDatabase([KeyMetadata("terminal", 0, 0, 0)], [16], None)
                    database.set_group_buffers({0: [0x1000]}, {0: [64]}, {0: [64]})
                    backend = MagicMock(requires_exists_before_put=False)
                    backend.put.return_value = PutResult((False,), source_reads_complete=completed)
                    sender = KVCacheStoreSendingThread(backend, database, 16, 0)
                    sender.hbm_on_failure = True
                    request = ReqMeta(
                        "terminal",
                        token_len_chunk=16,
                        can_save=True,
                        event_id=7,
                        block_ids=[1],
                        block_hashes=[bytes(32)],
                        boundary_puts=[(0, 1, 16)] if boundary else None,
                    )
                    sender.add_stored_request(request)
                    sender.request_queue.put(request)
                    expected = QuiescedStoreError if completed else UnknownStoreOwnership
                    with self.assertRaises(expected):
                        sender._handle_request(sender.request_queue.get_nowait())
                    self.assertEqual(sender.is_stored_request(request.req_id), not completed)
                    self.assertEqual(sender.completed_events, {7: 1} if completed else {})
                    self.assertEqual(sender.save_disabled.is_set(), completed)

    def test_quiesced_failure_is_silent_under_hbm_fallback(self) -> None:
        thread = _make_thread(hbm_on_failure=True)
        thread._fatal_error = QuiescedStoreError("put failed keys")
        thread.raise_if_failed()

    def test_quiesced_failure_still_raises_under_preserve(self) -> None:
        thread = _make_thread(hbm_on_failure=False)
        thread._fatal_error = QuiescedStoreError("put failed keys")
        with self.assertRaisesRegex(RuntimeError, "failed during asynchronous transfer"):
            thread.raise_if_failed()

    def test_unknown_ownership_still_raises_under_hbm_fallback(self) -> None:
        thread = _make_thread(hbm_on_failure=True)
        thread._fatal_error = UnknownStoreOwnership("bare false")
        with self.assertRaisesRegex(RuntimeError, "failed during asynchronous transfer"):
            thread.raise_if_failed()

    def test_add_save_batch_is_rejected_after_failed_put(self) -> None:
        thread = _make_thread(hbm_on_failure=True)
        thread.save_disabled.set()
        request = ReqMeta("req-1", event_id=7)

        batch = thread.add_save_batch([request])

        self.assertTrue(batch.done.is_set())
        self.assertTrue(thread.request_queue.empty())
        self.assertEqual(thread.completed_events, {7: 1})
        self.assertEqual(thread.stored_requests, {})

    def test_add_save_batch_queues_when_healthy(self) -> None:
        thread = _make_thread(hbm_on_failure=True)
        request = ReqMeta("req-1", event_id=7)

        batch = thread.add_save_batch([request])

        self.assertFalse(batch.done.is_set())
        self.assertEqual(thread.request_queue.qsize(), 2)
        self.assertTrue(thread.is_live_store_job(request))

    @patch("vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.kv_transfer.logger")
    def test_boundary_put_bare_false_is_unknown(self, _mocked_logger: MagicMock) -> None:
        thread = _make_thread(hbm_on_failure=True)
        thread.m_store.put.return_value = False
        thread._get_block_size = MagicMock(return_value=16)
        thread._prepare_value = MagicMock(return_value=([1], [2], None))
        thread._get_missing_indices = MagicMock(return_value=[0])
        thread.token_database._get_key_prefix = MagicMock(return_value="group0:")
        request = ReqMeta("req-1")
        request.boundary_puts = [(0, 1, 16)]
        request.block_hashes = [bytes(32)]

        with self.assertRaises(UnknownStoreOwnership):
            thread._store_boundary_puts(request)

    @patch("vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.kv_transfer.logger")
    def test_boundary_put_partial_failure_is_quiesced(self, _mocked_logger: MagicMock) -> None:
        thread = _make_thread(hbm_on_failure=True)
        thread.m_store.put.return_value = PutResult((False,), source_reads_complete=True)
        thread._get_block_size = MagicMock(return_value=16)
        thread._prepare_value = MagicMock(return_value=([1], [2], None))
        thread._get_missing_indices = MagicMock(return_value=[0])
        thread.token_database._get_key_prefix = MagicMock(return_value="group0:")
        request = ReqMeta("req-1")
        request.boundary_puts = [(0, 1, 16)]
        request.block_hashes = [bytes(32)]

        with self.assertRaises(QuiescedStoreError):
            thread._store_boundary_puts(request)
        self.assertTrue(thread.save_disabled.is_set())

    def test_boundary_put_exception_keeps_source_blocks_reserved(self) -> None:
        token_database = ChunkedTokenDatabase([KeyMetadata("test", 0, 0, 0)], [16], None)
        token_database.set_group_buffers({0: [0x1000]}, {0: [64]}, {0: [64]})
        thread = KVCacheStoreSendingThread(MagicMock(), token_database, 16, 0)
        thread.hbm_on_failure = True
        thread.m_store.requires_exists_before_put = False
        thread.m_store.put.side_effect = OSError("PUT failed after dispatch")
        request = ReqMeta(
            "req-1",
            token_len_chunk=16,
            can_save=True,
            event_id=7,
            boundary_puts=[(0, 1, 16)],
            block_hashes=[bytes(32)],
        )
        thread.add_stored_request(request)
        thread.request_queue.put(request)
        queued_request = thread.request_queue.get_nowait()

        with self.assertRaises(UnknownStoreOwnership) as raised:
            thread._handle_request(queued_request)

        self.assertIsInstance(raised.exception.__cause__, OSError)
        self.assertTrue(thread.is_stored_request(request.req_id))
        self.assertNotIn(request.req_id, thread.finished_requests)
        self.assertEqual(thread.completed_events, {})
        self.assertEqual(thread.request_queue.unfinished_tasks, 0)

    def test_missing_boundary_put_status_respects_failure_policy(self) -> None:
        for hbm_on_failure in (False, True):
            with self.subTest(hbm_on_failure=hbm_on_failure):
                database = ChunkedTokenDatabase([KeyMetadata("test", 0, 0, 0)], [16], None)
                database.set_group_buffers({0: [0x1000]}, {0: [64]}, {0: [64]})
                store = MagicMock(requires_exists_before_put=False)
                store.put.return_value = None
                thread = KVCacheStoreSendingThread(store, database, 16, 0)
                thread.hbm_on_failure = hbm_on_failure
                request = ReqMeta(
                    "missing-status",
                    token_len_chunk=16,
                    can_save=True,
                    event_id=7,
                    boundary_puts=[(0, 1, 16)],
                    block_hashes=[bytes(32)],
                )
                thread.add_stored_request(request)
                thread.request_queue.put(request)
                queued_request = thread.request_queue.get_nowait()
                if hbm_on_failure:
                    with self.assertRaises(UnknownStoreOwnership):
                        thread._handle_request(queued_request)
                    self.assertTrue(thread.is_stored_request(request.req_id))
                    self.assertEqual(thread.completed_events, {})
                else:
                    thread._handle_request(queued_request)
                    self.assertFalse(thread.is_stored_request(request.req_id))
                    self.assertEqual(thread.completed_events, {7: 1})
                self.assertEqual(thread.request_queue.unfinished_tasks, 0)
                self.assertEqual(store.put.call_count, 1)

    @patch("vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.kv_transfer.logger")
    def test_handle_request_keeps_blocks_on_unknown_ownership(self, _mocked_logger: MagicMock) -> None:
        thread = _make_thread(hbm_on_failure=True)
        request = ReqMeta("req-1")
        thread.add_stored_request(request)
        thread._handle_stored_request = MagicMock(side_effect=UnknownStoreOwnership("bare false"))
        # _handle_request always calls request_queue.task_done() in its finally,
        # so the item it consumes must exist in the queue.
        thread.request_queue.put(request)

        with self.assertRaises(UnknownStoreOwnership):
            thread._handle_request(request)

        self.assertNotIn("req-1", thread.finished_requests)

    @patch("vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.kv_transfer.logger")
    def test_handle_request_releases_blocks_after_quiesced_failure(self, _mocked_logger: MagicMock) -> None:
        thread = _make_thread(hbm_on_failure=True)
        request = ReqMeta("req-1")
        thread.add_stored_request(request)
        thread._handle_stored_request = MagicMock(side_effect=QuiescedStoreError("put failed keys"))
        # _handle_request always calls request_queue.task_done() in its finally,
        # so the item it consumes must exist in the queue.
        thread.request_queue.put(request)

        with self.assertRaises(QuiescedStoreError):
            thread._handle_request(request)

        self.assertIn("req-1", thread.finished_requests)

    @patch("vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.kv_transfer.logger")
    def test_handle_request_exception_skips_publish_on_unknown(self, _mocked_logger: MagicMock) -> None:
        thread = _make_thread(hbm_on_failure=True)
        thread._fatal_error = UnknownStoreOwnership("bare false")
        request = ReqMeta("req-1")
        thread.add_stored_request(request)

        thread._handle_request_exception(request)

        self.assertNotIn("req-1", thread.finished_requests)


class TestMetadataAggregation(unittest.TestCase):
    def test_store_unavailable_is_ored_across_ranks(self) -> None:
        local = AscendStoreKVConnectorWorkerMetadata({1: 1}, False)
        peer = AscendStoreKVConnectorWorkerMetadata({2: 1}, True)

        merged = local.aggregate(peer)

        self.assertIsInstance(merged, AscendStoreKVConnectorWorkerMetadata)
        self.assertTrue(merged.store_unavailable)
        self.assertEqual(merged.completed_events, {1: 1, 2: 1})


class _StubKVPoolScheduler(BaseKVPoolScheduler):
    """Concrete subclass: object.__new__ refuses abstract classes."""

    def _lookup_external_hit_tokens(self, request: object, num_computed_tokens: int) -> tuple[int, bool]:
        return 0, False


class _ConcreteKVPoolWorker(BaseKVPoolWorker):
    """Concrete shell: only ``build_connector_worker_meta`` is exercised."""


# Assigning ``__abstractmethods__`` inside the class body does not work:
# ``ABCMeta.__new__`` recomputes the set from the base classes and overwrites
# it, leaving ``Py_TPFLAGS_IS_ABSTRACT`` set, so ``object.__new__`` still
# raises. Writing it after class creation clears both and makes the shell
# instantiable; the abstract methods are never called by these tests.
_ConcreteKVPoolWorker.__abstractmethods__ = frozenset()  # type: ignore[attr-defined]


class TestWorkerMetadataNormalisation(unittest.TestCase):
    """The "nothing to report" signal must never reach ``.items()`` as ``None``.

    ``KVCacheStoreSendingThread.get_completed_events`` returns ``None`` when a
    rank has no events, and the scheduler iterates
    ``meta.completed_events.items()`` on every step. Both the call site and the
    metadata type must therefore coerce ``None`` to ``{}``.
    """

    def test_none_completed_events_are_normalised(self) -> None:
        meta = AscendStoreKVConnectorWorkerMetadata(None)  # type: ignore[arg-type]
        self.assertEqual(meta.completed_events, {})

        merged = meta.aggregate(AscendStoreKVConnectorWorkerMetadata({7: 2}, True))
        self.assertEqual(merged.completed_events, {7: 2})
        self.assertTrue(merged.store_unavailable)

    def test_build_connector_worker_meta_keeps_empty_dict_when_degraded(self) -> None:
        worker = object.__new__(_ConcreteKVPoolWorker)
        worker._hbm_on_failure = True
        thread = _make_thread(hbm_on_failure=True)
        # Empty completed_events is the real "nothing to report" state.
        self.assertIsNone(thread.get_completed_events())
        thread.save_disabled.set()
        worker.kv_send_thread = thread

        meta = BaseKVPoolWorker.build_connector_worker_meta(worker)

        self.assertIsNotNone(meta)
        self.assertEqual(meta.completed_events, {})
        self.assertTrue(meta.store_unavailable)


class TestSchedulerDegradedLatch(unittest.TestCase):
    def _make_scheduler(self, hbm_on_failure: bool) -> BaseKVPoolScheduler:
        scheduler = object.__new__(_StubKVPoolScheduler)
        scheduler._hbm_on_failure = hbm_on_failure
        scheduler._degraded = False
        scheduler.enable_lookup = True
        scheduler.load_specs = {}
        scheduler._async_loading_req_ids = set()
        return scheduler

    def test_latch_is_one_way_and_gates_lookups(self) -> None:
        scheduler = self._make_scheduler(hbm_on_failure=True)
        output = MagicMock()
        output.finished_recving = set()
        output.kv_connector_worker_meta = AscendStoreKVConnectorWorkerMetadata({}, True)

        with patch("vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.pool_scheduler.logger") as mocked_logger:
            BaseKVPoolScheduler.update_connector_output(scheduler, output)
            BaseKVPoolScheduler.update_connector_output(scheduler, output)

        self.assertTrue(scheduler._degraded)
        self.assertEqual(mocked_logger.warning.call_count, 1)

        request = MagicMock()
        request.request_id = "req-1"
        self.assertEqual(
            scheduler.get_num_new_matched_tokens(request, 0),
            (0, False),
        )
        self.assertEqual(scheduler.load_specs, {})

    def test_preserve_mode_ignores_store_unavailable(self) -> None:
        scheduler = self._make_scheduler(hbm_on_failure=False)
        output = MagicMock()
        output.finished_recving = set()
        output.kv_connector_worker_meta = AscendStoreKVConnectorWorkerMetadata({}, True)

        BaseKVPoolScheduler.update_connector_output(scheduler, output)

        self.assertFalse(scheduler._degraded)
