# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

"""CPU-safe coverage for Mooncake PD / AscendStore recovery orchestration.

The AST suite pins the module structure; these tests exercise the real
recovery flow on fake workers: engine rebind guards, drain timeouts,
handler selection by connector module and the release/restore ordering
used by the sentinel recovery loop.
"""

import dataclasses
import sys
import threading
import types
import unittest
from unittest.mock import MagicMock, patch

from vllm_ascend.worker.sentinel import mooncake_recovery as mr


def _fake_engine(port=7000):
    engine = MagicMock()
    engine.get_rpc_port.return_value = port
    return engine


class _FakeCondition:
    """threading.Condition stand-in with a configurable wait_for result."""

    def __init__(self, result=True):
        self._result = result
        self.wait_for_calls = []

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False

    def wait_for(self, predicate, timeout=None):
        self.wait_for_calls.append(timeout)
        return self._result


def _receiver(*, queue_result=True, shutdown_blocks=False):
    receiver = MagicMock()
    receiver.request_queue.all_tasks_done = _FakeCondition(queue_result)
    receiver.request_queue.unfinished_tasks = 0
    if shutdown_blocks:
        release = threading.Event()
        receiver._shutdown_release = release

        def blocking_shutdown(wait):
            release.wait(timeout=5)

        receiver.executor.shutdown.side_effect = blocking_shutdown
    return receiver


class TestRestoreMooncakeTransferResources(unittest.TestCase):
    def test_requires_rebuilt_engine_and_released_connector(self):
        worker = MagicMock()
        worker.engine = None
        with patch.object(mr, "global_te", MagicMock(transfer_engine=None)):
            with self.assertRaisesRegex(RuntimeError, "rebuilt Mooncake engine"):
                mr.restore_mooncake_transfer_resources(worker, None, lambda: None)
        worker = MagicMock()
        worker.engine = _fake_engine()
        with patch.object(mr, "global_te", MagicMock(transfer_engine=_fake_engine())):
            with self.assertRaisesRegex(RuntimeError, "rebuilt Mooncake engine"):
                mr.restore_mooncake_transfer_resources(worker, None, lambda: None)

    def test_rebinds_worker_and_receiver_endpoint(self):
        engine = _fake_engine(port=8123)
        worker = MagicMock(engine=None)
        receiver = MagicMock()
        factory = MagicMock(return_value="executor")
        with patch.object(mr, "global_te", MagicMock(transfer_engine=engine)):
            mr.restore_mooncake_transfer_resources(worker, receiver, factory)
        self.assertIs(worker.engine, engine)
        self.assertEqual(worker.te_rpc_port, 8123)
        self.assertIs(receiver.engine, engine)
        self.assertEqual(receiver.executor, "executor")
        factory.assert_called_once_with()

    def test_receiver_none_skips_executor_construction(self):
        engine = _fake_engine()
        worker = MagicMock(engine=None)
        factory = MagicMock()
        with patch.object(mr, "global_te", MagicMock(transfer_engine=engine)):
            mr.restore_mooncake_transfer_resources(worker, None, factory)
        factory.assert_not_called()
        self.assertIs(worker.engine, engine)


class TestReleaseMooncakeTransferResources(unittest.TestCase):
    def test_requires_the_shared_engine(self):
        shared, other = _fake_engine(), _fake_engine()
        worker = MagicMock(engine=other)
        with patch.object(mr, "global_te", MagicMock(transfer_engine=shared)):
            with self.assertRaisesRegex(RuntimeError, "shared Mooncake transfer engine"):
                mr.release_mooncake_transfer_resources(worker, None, 0.1)

    def test_receiver_none_drops_only_the_worker_engine(self):
        shared = _fake_engine()
        worker = MagicMock(engine=shared)
        with patch.object(mr, "global_te", MagicMock(transfer_engine=shared)):
            mr.release_mooncake_transfer_resources(worker, None, 0.1)
        self.assertIsNone(worker.engine)

    def test_pending_receive_queue_times_out(self):
        shared = _fake_engine()
        worker = MagicMock(engine=shared)
        receiver = _receiver(queue_result=False)
        with patch.object(mr, "global_te", MagicMock(transfer_engine=shared)):
            with self.assertRaisesRegex(RuntimeError, "KV receives did not exit"):
                mr.release_mooncake_transfer_resources(worker, receiver, 0.01)
        # The configured timeout is forwarded to the queue condition.
        self.assertTrue(receiver.request_queue.all_tasks_done.wait_for_calls[0] > 0)

    def test_stalled_executor_shutdown_times_out(self):
        shared = _fake_engine()
        worker = MagicMock(engine=shared)
        receiver = _receiver(queue_result=True, shutdown_blocks=True)
        try:
            with patch.object(mr, "global_te", MagicMock(transfer_engine=shared)):
                with self.assertRaisesRegex(RuntimeError, "executor did not exit"):
                    mr.release_mooncake_transfer_resources(worker, receiver, 0.05)
        finally:
            receiver._shutdown_release.set()
        self.assertIsNotNone(receiver.engine)

    def test_successful_drain_clears_both_engines(self):
        shared = _fake_engine()
        worker = MagicMock(engine=shared)
        receiver = _receiver(queue_result=True)
        with patch.object(mr, "global_te", MagicMock(transfer_engine=shared)):
            mr.release_mooncake_transfer_resources(worker, receiver, 1.0)
        receiver.executor.shutdown.assert_called_once_with(wait=True)
        self.assertIsNone(receiver.engine)
        self.assertIsNone(worker.engine)


class TestReceiverTransfersRestore(unittest.TestCase):
    def _recv(self):
        recv = MagicMock()
        recv.kv_caches = {"layer0": (MagicMock(),)}
        recv.request_task_counts = {}
        recv.finished_request_markers = {}
        recv.proc_not_transfer_request = {"stale": 1}
        recv.proc_not_transfer_request_lock = threading.Lock()
        return recv

    def test_restore_receiver_publishes_port_and_resets_trackers(self):
        recv = self._recv()
        worker = MagicMock(kv_recv_thread=recv, te_rpc_port=9001, engine=None)
        worker.xfer_handshake_metadata = types.SimpleNamespace()
        engine = _fake_engine(port=9001)
        tracker = object()
        with patch.object(mr, "global_te", MagicMock(transfer_engine=engine)), patch.object(
            mr, "ThreadPoolExecutor"
        ) as executor_cls:
            mr._restore_receiver_transfers(worker, lambda: tracker)
        self.assertIs(recv.task_tracker, tracker)
        self.assertEqual(recv.proc_not_transfer_request, {})
        self.assertEqual(worker.xfer_handshake_metadata.te_rpc_port, 9001)
        # The live receiver rebuilds its executor pool for the new engine.
        executor_cls.assert_called_once()
        self.assertEqual(
            executor_cls.call_args.kwargs["max_workers"], mr.MOONCAKE_RECEIVE_MAX_WORKERS
        )

    def test_restore_hybrid_and_v1_select_their_tracker_types(self):
        hybrid_tracker = MagicMock(name="HybridTracker")
        v1_tracker = MagicMock(name="V1Tracker")
        hybrid_module = types.ModuleType("vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake_hybrid_connector")
        hybrid_module.KVCacheTaskTracker = hybrid_tracker
        v1_module = types.ModuleType("vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake_connector")
        v1_module.KVCacheTaskTracker = v1_tracker

        with patch.dict(sys.modules, {hybrid_module.__name__: hybrid_module, v1_module.__name__: v1_module}):
            recv = self._recv()
            recv.pending_reformat = {"stale": 1}
            recv.pending_reformat_lock = threading.Lock()
            recv.failed_recv_requests = set()
            recv.invalid_block_ids = set()
            worker = MagicMock(kv_recv_thread=recv, te_rpc_port=1, engine=None)
            worker.xfer_handshake_metadata = types.SimpleNamespace()
            engine = _fake_engine(port=1)
            with patch.object(mr, "global_te", MagicMock(transfer_engine=engine)), patch.object(
                mr, "ThreadPoolExecutor"
            ):
                mr._restore_hybrid_transfers(worker)
            self.assertIs(recv.task_tracker, hybrid_tracker.return_value)

            recv2 = self._recv()
            recv2.pending_reformat = {"stale": 1}
            recv2.pending_reformat_lock = threading.Lock()
            recv2.failed_recv_requests = set()
            recv2.invalid_block_ids = set()
            worker2 = MagicMock(kv_recv_thread=recv2, te_rpc_port=2, engine=None)
            worker2.xfer_handshake_metadata = types.SimpleNamespace()
            with patch.object(mr, "global_te", MagicMock(transfer_engine=_fake_engine(port=2))), patch.object(
                mr, "ThreadPoolExecutor"
            ):
                mr._restore_v1_transfers(worker2)
            self.assertIs(recv2.task_tracker, v1_tracker.return_value)
            # The V1 receiver additionally drops its reformat backlog.
            self.assertEqual(recv2.pending_reformat, {})
            self.assertEqual(recv2.failed_recv_requests, set())


@dataclasses.dataclass
class _FakeTransferMetadata:
    te_rpc_port: int = 0


class TestPullTransfersRestore(unittest.TestCase):
    def _worker(self):
        recv = MagicMock()
        recv.device = "cpu"
        recv.remote_metadata = {"stale": 1}
        recv.remote_tp_rank_groups = {"stale": 1}
        recv.remote_layer_index_pairs = {"stale": 1}
        worker = MagicMock()
        worker._recving_thread = recv
        worker.vllm_config = object()
        worker._get_transfer_max_workers.return_value = 4
        worker.transfer_metadata = _FakeTransferMetadata(te_rpc_port=11)
        worker.xfer_handshake_metadata = None
        worker.te_rpc_port = 22
        return worker, recv

    def test_restore_rebinds_metadata_and_clears_remote_state(self):
        worker, recv = self._worker()
        engine = _fake_engine(port=22)
        with patch.object(mr, "global_te", MagicMock(transfer_engine=engine)), patch.object(mr, "ThreadPoolExecutor"):
            mr._restore_pull_transfers(worker)
        self.assertIs(worker.engine, engine)
        # replace() keeps the dataclass contract while updating the port.
        self.assertEqual(worker.transfer_metadata.te_rpc_port, 22)
        self.assertIs(worker.xfer_handshake_metadata, worker.transfer_metadata)
        self.assertIs(recv.local_metadata, worker.transfer_metadata)
        self.assertEqual(recv.remote_metadata, {})
        self.assertEqual(recv.remote_tp_rank_groups, {})
        self.assertEqual(recv.remote_layer_index_pairs, {})
        recv.get_and_clear_finished_requests.assert_called_once_with()
        recv.get_and_clear_invalid_block_ids.assert_called_once_with()


class TestPoolTransfersRestoreAndRelease(unittest.TestCase):
    def test_restore_reinitializes_store_and_threads(self):
        worker = MagicMock()
        mr._restore_pool_transfers(worker)
        worker.m_store.ensure_initialized.assert_called_once_with()
        worker.m_store.register_buffer.assert_called_once_with(worker._registered_buffers)
        worker._start_kv_transfer_threads.assert_called_once_with()

    def test_release_stops_threads_and_resets_state(self):
        worker = MagicMock()
        send, recv = MagicMock(), MagicMock()
        send.is_alive.return_value = False
        recv.is_alive.return_value = False
        worker.kv_send_thread = send
        worker.kv_recv_thread = recv
        worker._previous_save_batch = object()
        mr._release_pool_transfers(worker, 1.0)
        send.stop.assert_called_once_with()
        recv.stop.assert_called_once_with()
        recv.join.assert_called_once()
        worker.m_store.release_for_recovery.assert_called_once_with()
        self.assertIsNone(worker.kv_send_thread)
        self.assertIsNone(worker.kv_recv_thread)
        self.assertFalse(worker._transfer_threads_started)
        self.assertIsNone(worker._previous_save_batch)

    def test_release_fails_when_a_thread_stays_alive(self):
        worker = MagicMock()
        alive = MagicMock()
        alive.is_alive.return_value = True
        worker.kv_send_thread = alive
        worker.kv_recv_thread = None
        with self.assertRaisesRegex(RuntimeError, "did not exit after device stop"):
            mr._release_pool_transfers(worker, 0.01)
        worker.m_store.release_for_recovery.assert_not_called()


def _fake_connector_module(module_name, class_name="MooncakeConnectorWorker"):
    module = types.ModuleType(module_name)
    cls = type(class_name, (), {})
    cls.__module__ = module_name
    setattr(module, class_name, cls)
    return module, cls


class TestTransferRecoveryHandlers(unittest.TestCase):
    HYBRID = "vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake_hybrid_connector"
    V1 = "vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake_connector"
    PULL = "vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake.pull_worker"
    POOL = "vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.pool_worker"

    def _handlers_for(self, module_name, class_name):
        module, cls = _fake_connector_module(module_name, class_name)
        with patch.dict(sys.modules, {module_name: module}):
            return mr._transfer_recovery_handlers(cls())

    def test_hybrid_connector_selects_receiver_handlers(self):
        release, restore = self._handlers_for(self.HYBRID, "MooncakeConnectorWorker")
        self.assertIs(release, mr._release_receiver_transfers)
        self.assertIs(restore, mr._restore_hybrid_transfers)

    def test_v1_connector_selects_v1_restore(self):
        release, restore = self._handlers_for(self.V1, "MooncakeConnectorWorker")
        self.assertIs(release, mr._release_receiver_transfers)
        self.assertIs(restore, mr._restore_v1_transfers)

    def test_pull_worker_selects_pull_handlers(self):
        release, restore = self._handlers_for(self.PULL, "MooncakePullConnectorWorker")
        self.assertIs(release, mr._release_pull_transfers)
        self.assertIs(restore, mr._restore_pull_transfers)

    def test_pool_worker_subclass_selects_pool_handlers(self):
        module = types.ModuleType(self.POOL)
        base = type("BaseKVPoolWorker", (), {})
        base.__module__ = self.POOL
        module.BaseKVPoolWorker = base

        class PoolWorker(base):
            pass

        with patch.dict(sys.modules, {self.POOL: module}):
            release, restore = mr._transfer_recovery_handlers(PoolWorker())
        self.assertIs(release, mr._release_pool_transfers)
        self.assertIs(restore, mr._restore_pool_transfers)

    def test_subclass_of_supported_worker_is_rejected(self):
        module, cls = _fake_connector_module(self.V1)

        class Derived(cls):
            pass

        with patch.dict(sys.modules, {self.V1: module}):
            with self.assertRaisesRegex(RuntimeError, "unsupported for Derived"):
                mr._transfer_recovery_handlers(Derived())
            self.assertIsNone(mr._transfer_recovery_handlers(Derived(), require_supported=False))

    def test_unsupported_worker_raises_or_returns_none(self):
        worker = object()
        with self.assertRaisesRegex(RuntimeError, "Transfer recovery is unsupported for object"):
            mr._transfer_recovery_handlers(worker)
        self.assertIsNone(mr._transfer_recovery_handlers(worker, require_supported=False))


class TestGetConnectorWorkers(unittest.TestCase):
    def test_runner_without_any_connector_yields_no_workers(self):
        runner = types.SimpleNamespace(kv_connector=None)
        with patch("vllm.distributed.kv_transfer.has_kv_transfer_group", return_value=False):
            self.assertEqual(mr.get_connector_workers(runner, require_supported=False), [])

    def test_unwraps_wrapped_runner_connectors(self):
        module, cls = _fake_connector_module(self.V1)
        worker = cls()
        inner = types.SimpleNamespace(kv_connector=types.SimpleNamespace(connector_worker=worker))
        wrapper = types.SimpleNamespace(_connector=inner)
        runner = types.SimpleNamespace(kv_connector=wrapper)
        with patch.dict(sys.modules, {self.V1: module}):
            workers = mr.get_connector_workers(runner)
        self.assertEqual(workers, [worker])

    def test_falls_back_to_the_global_transfer_group(self):
        module, cls = _fake_connector_module(self.V1)
        worker = cls()
        connector = types.SimpleNamespace(connector_worker=worker)
        runner = types.SimpleNamespace(kv_connector=None)
        with patch.dict(sys.modules, {self.V1: module}), patch(
            "vllm.distributed.kv_transfer.has_kv_transfer_group", return_value=True
        ), patch("vllm.distributed.kv_transfer.get_kv_transfer_group", return_value=connector):
            workers = mr.get_connector_workers(runner)
        self.assertEqual(workers, [worker])

    def test_unsupported_child_short_circuits_to_empty(self):
        connector = types.SimpleNamespace(connector_worker=object())
        runner = types.SimpleNamespace(kv_connector=connector)
        self.assertEqual(mr.get_connector_workers(runner, require_supported=False), [])
        with self.assertRaises(RuntimeError):
            mr.get_connector_workers(runner)

    def test_pool_clients_are_sorted_before_pd_workers(self):
        pool_module = types.ModuleType(self.POOL)
        base = type("BaseKVPoolWorker", (), {})
        base.__module__ = self.POOL
        pool_module.BaseKVPoolWorker = base

        class PoolWorker(base):
            pass

        v1_module, v1_cls = _fake_connector_module(self.V1)
        pool_worker = PoolWorker()
        pool_worker.m_store = MagicMock()
        pd_worker = v1_cls()
        connector = types.SimpleNamespace(sub_connectors=(
            types.SimpleNamespace(connector_worker=pd_worker),
            types.SimpleNamespace(connector_worker=pool_worker),
        ))
        runner = types.SimpleNamespace(kv_connector=connector)
        with patch.dict(sys.modules, {self.POOL: pool_module, self.V1: v1_module}):
            workers = mr.get_connector_workers(runner)
        # The pool client must release the shared engine before the PD owner.
        self.assertEqual(workers, [pool_worker, pd_worker])


class TestCancelledRequestCleanup(unittest.TestCase):
    def test_workers_without_send_trackers_are_skipped(self):
        plain = types.SimpleNamespace()
        no_tracker = types.SimpleNamespace(kv_send_thread=types.SimpleNamespace())
        # Neither worker raises; the cleanup simply skips them.
        mr.clear_cancelled_transfer_requests([plain, no_tracker])

    def test_sender_trackers_are_cleared_under_locks(self):
        tracker = types.SimpleNamespace(
            reqs_to_process={"old": 1},
            finished_requests={"old": 2},
            delayed_free_requests={"old": 3},
            done_task_lock=threading.Lock(),
        )
        sender = types.SimpleNamespace(task_tracker=tracker, recovery_lock=threading.Lock(), port_send_num={"p": 2})
        worker = types.SimpleNamespace(kv_send_thread=sender)
        mr.clear_cancelled_transfer_requests([worker])
        self.assertEqual(tracker.reqs_to_process, {})
        self.assertEqual(tracker.finished_requests, {})
        self.assertEqual(tracker.delayed_free_requests, {})
        self.assertEqual(sender.port_send_num, {})


class TestReleaseRestoreOrchestration(unittest.TestCase):
    def test_release_releases_clients_then_frees_regions(self):
        c1, c2 = types.SimpleNamespace(), types.SimpleNamespace()
        release = MagicMock()
        te = MagicMock()
        te.transfer_engine = object()
        te.release_engine_and_registrations.return_value = ["region"]
        with patch.object(mr, "_transfer_recovery_handlers", return_value=(release, MagicMock())), patch.object(
            mr, "global_te", te
        ):
            regions = mr.release_kv_transfer_resources([c1, c2], 0.5)
        self.assertEqual(regions, ["region"])
        self.assertEqual(release.call_args_list[0][0], (c1, 0.5))
        self.assertEqual(release.call_args_list[1][0], (c2, 0.5))

    def test_release_without_connectors_returns_no_regions(self):
        with patch.object(mr, "global_te", MagicMock(transfer_engine=object())):
            self.assertEqual(mr.release_kv_transfer_resources([], 0.5), [])

    def test_restore_rebuilds_engine_and_restores_in_reverse(self):
        c1, c2 = types.SimpleNamespace(), types.SimpleNamespace()
        restore = MagicMock()
        te = MagicMock()
        te.transfer_engine = object()
        te.initialization_args = ("arg1", 2)
        ptr1, ptr2 = object(), object()
        runner = types.SimpleNamespace(kv_connector=types.SimpleNamespace(set_disabled=MagicMock()))
        with patch.object(mr, "_transfer_recovery_handlers", return_value=(MagicMock(), restore)), patch.object(
            mr, "global_te", te
        ):
            mr.restore_kv_transfer_resources(runner, [c1, c2], [(ptr1, 8), (ptr2, 16)])
        te.get_transfer_engine.assert_called_once_with("arg1", 2)
        te.register_buffer.assert_called_once_with([ptr1, ptr2], [8, 16])
        # Clients are restored in reverse release order.
        self.assertEqual([call[0][0] for call in restore.call_args_list], [c2, c1])
        runner.kv_connector.set_disabled.assert_called_once_with(False)

    def test_restore_without_regions_keeps_engine_untouched(self):
        restore = MagicMock()
        te = MagicMock()
        te.transfer_engine = object()
        runner = types.SimpleNamespace(kv_connector=types.SimpleNamespace())
        with patch.object(mr, "_transfer_recovery_handlers", return_value=(MagicMock(), restore)), patch.object(
            mr, "global_te", te
        ):
            mr.restore_kv_transfer_resources(runner, [], [])
        te.get_transfer_engine.assert_not_called()
        restore.assert_not_called()

    def test_restore_requires_initialization_args_for_regions(self):
        te = MagicMock()
        te.initialization_args = None
        with patch.object(mr, "global_te", te):
            with self.assertRaisesRegex(RuntimeError, "initialization parameters"):
                mr.restore_kv_transfer_resources(types.SimpleNamespace(kv_connector=None), [], [(object(), 8)])


if __name__ == "__main__":
    unittest.main()