"""Pull-specific executor, dispatcher and shutdown tests."""

import queue
import threading
import time
from unittest.mock import Mock

import pytest

from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake_connector import (
    KVCacheRecvingThread,
    KVCacheSendingThread,
    MooncakeConnector,
    MooncakeConnectorWorker,
)
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake_v1.base import worker as base_worker
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake_v1.pull import threads as pull_threads
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake_v1.pull import worker as pull_worker


@pytest.fixture
def worker():
    worker = object.__new__(MooncakeConnectorWorker)
    worker._shutdown_lock = threading.Lock()
    worker.engine_id = "engine-test"
    worker.kv_recv_thread = Mock(fatal_error=None, is_alive=lambda: False)
    worker.kv_send_thread = Mock(fatal_error=None, is_alive=lambda: False)
    return worker


def test_worker_shutdown_bounds_hanging_recv_executor(monkeypatch, worker):
    """A stuck in-flight native transfer must not hang worker shutdown."""
    recv_thread = worker.kv_recv_thread
    release = threading.Event()
    recv_thread.executor.shutdown.side_effect = lambda wait: release.wait()
    closed = threading.Event()
    recv_thread.remote_socket_pool.close.side_effect = closed.set
    monkeypatch.setattr(base_worker, "SHUTDOWN_JOIN_TIMEOUT_SECONDS", 0.05)
    monkeypatch.setattr(pull_worker, "SHUTDOWN_JOIN_TIMEOUT_SECONDS", 0.05)
    warning = Mock()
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


def test_connector_retries_failed_executor_before_closing_pool(worker):
    worker.kv_send_thread = None
    recv_thread = worker.kv_recv_thread
    recv_thread.executor.shutdown.side_effect = [RuntimeError("executor failed"), None]
    connector = object.__new__(MooncakeConnector)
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


@pytest.mark.parametrize("with_requests", [False, True], ids=["idle", "skip-none"])
def test_recving_thread_stop_exits_run_loop(with_requests):
    thread = object.__new__(KVCacheRecvingThread)
    thread._stop_event = threading.Event()
    thread.request_queue = queue.Queue()
    thread.ready_event = threading.Event()
    consumed = threading.Event()
    received = []

    def submit(request):
        received.append(request)
        if len(received) == 2:
            consumed.set()

    thread._submit_request = submit
    if with_requests:
        thread.request_queue.put({"request_id": "r1"})
        thread.request_queue.put(None)
        thread.request_queue.put({"request_id": "r2"})

    runner = threading.Thread(target=thread.run)
    runner.start()
    try:
        assert thread.ready_event.wait(2)
        if with_requests:
            assert consumed.wait(2)
    finally:
        thread.stop()
        runner.join(2)
    assert not runner.is_alive()
    assert received == ([{"request_id": "r1"}, {"request_id": "r2"}] if with_requests else [])


def test_pull_result_reports_background_fatal_before_consuming_completions(worker):
    error = RuntimeError("pull listener failed")
    worker.kv_send_thread.fatal_error = error
    worker.kv_recv_thread = None
    with pytest.raises(RuntimeError, match="transfer thread failed") as raised:
        worker.get_transfer_results()
    assert raised.value.__cause__ is error


def test_pull_sending_thread_run_records_fatal_error(monkeypatch):
    monkeypatch.setattr(pull_threads, "zmq_ctx", Mock(side_effect=RuntimeError("zmq setup failed")))

    thread = object.__new__(KVCacheSendingThread)
    thread.tp_rank = thread.pp_rank = thread.pcp_rank = 0
    thread.pcp_size = thread.tp_size = 1
    thread.side_channel_port = 30000
    thread.side_channel_host = "127.0.0.1"
    thread.ready_event = threading.Event()
    thread.fatal_error = None

    thread.run()

    assert isinstance(thread.fatal_error, RuntimeError)
    assert str(thread.fatal_error) == "zmq setup failed"


def test_shutdown_defaults_work_for_subclass_without_super_init():
    # Mirrors the d2rh facade, which overrides __init__ without super().__init__()
    # and therefore does not initialize the shutdown flag itself.
    class _D2RHStyleFacade(MooncakeConnector):
        def __init__(self):
            self.connector_worker = Mock()
            self.connector_scheduler = None

    facade = _D2RHStyleFacade()

    assert facade._shutdown_complete is False
    facade.shutdown()
    facade.shutdown()

    assert facade.connector_worker.shutdown.call_count == 1
