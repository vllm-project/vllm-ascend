"""Lifecycle/shutdown tests for the pull mooncake v1 connector.

The tests build thread/worker/connector instances with ``__new__`` and only wire
the fields that the lifecycle code touches, so no vLLM worker bootstrap or
network handshake is required. No ZMQ sockets are created here.
"""

import queue
import threading
import time
from unittest.mock import MagicMock, call

from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake_connector import (
    SHUTDOWN_JOIN_TIMEOUT_SECONDS,
    KVCacheRecvingThread,
    KVCacheSendingThread,
    MooncakeConnector,
    MooncakeConnectorWorker,
)
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake_v1.base import worker as base_worker
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake_v1.pull import worker as pull_worker


def _make_worker(recv_thread, send_thread):
    worker = MooncakeConnectorWorker.__new__(MooncakeConnectorWorker)
    worker._shutdown_lock = threading.Lock()
    worker.engine_id = "engine-test"
    worker.kv_recv_thread = recv_thread
    worker.kv_send_thread = send_thread
    return worker


def _make_thread_mock():
    thread = MagicMock(fatal_error=None)
    thread.is_alive.return_value = False
    return thread


def test_worker_shutdown_stops_threads_and_resources():
    recv_thread, send_thread = _make_thread_mock(), _make_thread_mock()
    teardown = MagicMock()
    recv_thread.stop = teardown.stop_recv
    send_thread.stop = teardown.stop_send
    recv_thread.join = teardown.join_recv
    send_thread.join = teardown.join_send
    recv_thread.executor.shutdown = teardown.shutdown_executor
    recv_thread.remote_socket_pool.close = teardown.close_pool

    worker = _make_worker(recv_thread, send_thread)
    worker.shutdown()
    worker.shutdown()

    # Each action runs once, in order, even across repeated shutdowns.
    assert teardown.mock_calls == [
        call.stop_recv(),
        call.stop_send(),
        call.join_recv(timeout=SHUTDOWN_JOIN_TIMEOUT_SECONDS),
        call.join_send(timeout=SHUTDOWN_JOIN_TIMEOUT_SECONDS),
        call.shutdown_executor(wait=True),
        call.close_pool(),
    ]


def test_worker_shutdown_without_registered_threads_is_safe():
    worker = _make_worker(None, None)
    worker.shutdown()
    worker.shutdown()


def test_worker_shutdown_tolerates_resource_failures():
    recv_thread, send_thread = _make_thread_mock(), _make_thread_mock()
    send_thread.fatal_error = RuntimeError("send failed")
    send_thread.stop.side_effect = RuntimeError("stop failed")
    recv_thread.join.side_effect = RuntimeError("join failed")

    worker = _make_worker(recv_thread, send_thread)
    worker.shutdown()  # best-effort: exceptions are logged, never raised

    # Still try joining every thread, but do not close resources that may be in use.
    assert worker.get_thread_fatal_error() is send_thread.fatal_error
    send_thread.stop.assert_called_once_with()
    recv_thread.join.assert_called_once_with(timeout=SHUTDOWN_JOIN_TIMEOUT_SECONDS)
    send_thread.join.assert_called_once_with(timeout=SHUTDOWN_JOIN_TIMEOUT_SECONDS)
    recv_thread.executor.shutdown.assert_not_called()
    recv_thread.remote_socket_pool.close.assert_not_called()
    assert not worker._can_rollback_registration()
    assert worker._shutdown_started and not worker.shutdown_complete


def test_worker_shutdown_bounds_hanging_recv_executor(monkeypatch):
    """A stuck in-flight native transfer must not hang worker shutdown."""
    recv_thread, send_thread = _make_thread_mock(), _make_thread_mock()
    release = threading.Event()
    recv_thread.executor.shutdown.side_effect = lambda wait: release.wait()
    closed = threading.Event()
    recv_thread.remote_socket_pool.close.side_effect = closed.set
    worker = _make_worker(recv_thread, send_thread)
    monkeypatch.setattr(base_worker, "SHUTDOWN_JOIN_TIMEOUT_SECONDS", 0.05)
    monkeypatch.setattr(pull_worker, "SHUTDOWN_JOIN_TIMEOUT_SECONDS", 0.05)
    warning = MagicMock()
    monkeypatch.setattr(base_worker.logger, "warning", warning)
    monkeypatch.setattr(pull_worker.logger, "warning", warning)

    shutdown_worker = threading.Thread(target=worker.shutdown)
    started = time.monotonic()
    shutdown_worker.start()
    shutdown_worker.join(timeout=5.0)
    try:
        assert not shutdown_worker.is_alive(), "shutdown() blocked on the stuck recv executor"
        assert time.monotonic() - started < 2.0
        worker.shutdown()
        assert recv_thread.executor.shutdown.call_count == 1
        recv_thread.remote_socket_pool.close.assert_not_called()
        assert worker.shutdown_complete is False
        assert not worker._can_rollback_registration()
    finally:
        release.set()
        shutdown_worker.join(timeout=5.0)

    assert recv_thread.executor.shutdown.call_count == 1
    assert any("did not shut down" in str(item.args[0]) for item in warning.call_args_list)
    assert closed.wait(2)
    worker.shutdown()
    worker.shutdown()
    assert worker.shutdown_complete is True
    assert worker._can_rollback_registration()
    recv_thread.executor.shutdown.assert_called_once_with(wait=True)
    recv_thread.remote_socket_pool.close.assert_called_once_with()


def test_connector_retries_failed_executor_before_closing_pool():
    recv_thread = _make_thread_mock()
    recv_thread.executor.shutdown.side_effect = [RuntimeError("executor failed"), None]
    worker = _make_worker(recv_thread, None)
    connector = MooncakeConnector.__new__(MooncakeConnector)
    connector.connector_worker = worker
    connector.connector_scheduler = None

    connector.shutdown()
    recv_thread.remote_socket_pool.close.assert_not_called()
    assert not worker._can_rollback_registration()
    connector.shutdown()
    connector.shutdown()
    assert worker._can_rollback_registration()
    assert recv_thread.executor.shutdown.call_count == 2
    recv_thread.remote_socket_pool.close.assert_called_once_with()


def test_connector_shutdown_delegates_and_is_idempotent():
    connector = MooncakeConnector.__new__(MooncakeConnector)
    connector._shutdown_complete = False
    connector.connector_worker = MagicMock()
    connector.connector_scheduler = None

    connector.shutdown()
    connector.shutdown()

    connector.connector_worker.shutdown.assert_called_once_with()


def test_connector_shutdown_scheduler_side_is_safe():
    connector = MooncakeConnector.__new__(MooncakeConnector)
    connector._shutdown_complete = False
    connector.connector_worker = None
    connector.connector_scheduler = MagicMock()

    connector.shutdown()
    connector.connector_scheduler.shutdown.assert_not_called()


def _make_recving_thread():
    thread = KVCacheRecvingThread.__new__(KVCacheRecvingThread)
    thread._stop_event = threading.Event()
    thread.request_queue = queue.Queue()
    thread.ready_event = threading.Event()
    return thread


def test_recving_thread_stop_exits_run_loop():
    thread = _make_recving_thread()
    thread._submit_request = MagicMock()
    runner = threading.Thread(target=thread.run, name="KVCacheRecvingThreadTest")
    runner.start()
    try:
        assert thread.ready_event.wait(2.0)
    finally:
        thread.stop()
        runner.join(2.0)
    assert not runner.is_alive()
    thread._submit_request.assert_not_called()


def test_recving_thread_run_consumes_requests_and_none_marker():
    thread = _make_recving_thread()
    received = []
    consumed = threading.Event()

    def submit(request):
        received.append(request)
        if len(received) == 2:
            consumed.set()

    thread._submit_request = submit
    thread.request_queue.put({"request_id": "r1"})
    thread.request_queue.put(None)
    thread.request_queue.put({"request_id": "r2"})

    runner = threading.Thread(target=thread.run, name="KVCacheRecvingThreadConsumeTest")
    runner.start()
    try:
        assert thread.ready_event.wait(2.0)
        assert consumed.wait(2.0)
    finally:
        thread.stop()
        runner.join(2.0)
    assert not runner.is_alive()
    assert received == [{"request_id": "r1"}, {"request_id": "r2"}]


def test_sending_thread_stop_sets_event_and_is_idempotent():
    thread = KVCacheSendingThread.__new__(KVCacheSendingThread)
    thread._stop_event = threading.Event()

    thread.stop()
    assert thread._stop_event.is_set()
    thread.stop()
    assert thread._stop_event.is_set()


def test_shutdown_defaults_work_for_subclass_without_super_init():
    # Mirrors the d2rh facade, which overrides __init__ without super().__init__()
    # and therefore does not initialize the shutdown flag itself.
    class _D2RHStyleFacade(MooncakeConnector):
        def __init__(self):
            self.connector_worker = MagicMock()
            self.connector_scheduler = None

    facade = _D2RHStyleFacade.__new__(_D2RHStyleFacade)
    _D2RHStyleFacade.__init__(facade)

    assert facade._shutdown_complete is False
    facade.shutdown()
    facade.shutdown()

    assert facade.connector_worker.shutdown.call_count == 1
