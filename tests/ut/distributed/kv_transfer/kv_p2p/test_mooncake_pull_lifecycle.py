"""Pull-specific executor, dispatcher and shutdown tests."""

import queue
import threading
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import Mock

import pytest

from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake_connector import (
    KVCacheRecvingThread,
    KVCacheSendingThread,
    MooncakeConnector,
    MooncakeConnectorWorker,
)
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake_v1.pull import threads as pull_threads
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake_v1.pull import worker as pull_worker


@pytest.fixture
def worker():
    worker = object.__new__(MooncakeConnectorWorker)
    worker._shutdown_lock = threading.Lock()
    worker.engine_id = "engine-test"
    worker.kv_recv_thread = Mock(fatal_error=None, is_alive=lambda: False)
    worker.kv_send_thread = None
    return worker


def test_worker_shutdown_bounds_hanging_recv_executor(monkeypatch, worker):
    """A stuck in-flight native transfer must not hang worker shutdown."""
    recv_thread = worker.kv_recv_thread
    release = threading.Event()
    recv_thread.executor.shutdown.side_effect = lambda wait: release.wait()
    closed = threading.Event()
    recv_thread.remote_socket_pool.close.side_effect = closed.set
    monkeypatch.setattr(pull_worker, "SHUTDOWN_JOIN_TIMEOUT_SECONDS", 0.05)
    with ThreadPoolExecutor(max_workers=1) as pool:
        try:
            for _ in range(2):
                pool.submit(worker.shutdown).result(timeout=2)
            assert not worker.shutdown_complete
            recv_thread.remote_socket_pool.close.assert_not_called()
        finally:
            release.set()
    assert closed.wait(2)
    worker.shutdown()
    assert worker.shutdown_complete
    recv_thread.executor.shutdown.assert_called_once_with(wait=True)
    recv_thread.remote_socket_pool.close.assert_called_once_with()


def test_connector_retries_failed_executor_before_closing_pool(worker):
    recv_thread = worker.kv_recv_thread
    recv_thread.executor.shutdown.side_effect = [RuntimeError("executor failed"), None]
    connector = object.__new__(MooncakeConnector)
    connector.connector_worker = worker
    connector.connector_scheduler = None

    connector.shutdown()
    recv_thread.remote_socket_pool.close.assert_not_called()
    assert not worker.shutdown_complete
    connector.shutdown()
    connector.shutdown()
    assert worker.shutdown_complete
    assert recv_thread.executor.shutdown.call_count == 2
    recv_thread.remote_socket_pool.close.assert_called_once_with()


@pytest.mark.parametrize("with_requests", [False, True], ids=["idle", "skip-none"])
def test_recving_thread_stop_exits_run_loop(with_requests):
    thread = object.__new__(KVCacheRecvingThread)
    thread._stop_event = threading.Event()
    thread.request_queue = queue.Queue()
    thread.ready_event = threading.Event()
    received: queue.Queue[dict[str, str]] = queue.Queue()

    def receive(request):
        received.put(request)
        thread.request_queue.task_done()

    thread._submit_request = receive
    if with_requests:
        for request in ({"request_id": "r1"}, None, {"request_id": "r2"}):
            thread.request_queue.put(request)

    runner = threading.Thread(target=thread.run)
    runner.start()
    try:
        assert thread.ready_event.wait(2)
        if with_requests:
            assert received.get(timeout=2) == {"request_id": "r1"}
            assert received.get(timeout=2) == {"request_id": "r2"}
    finally:
        thread.stop()
        runner.join(2)
    assert not runner.is_alive()
    assert received.empty()
    assert thread.request_queue.unfinished_tasks == 0


def test_pull_listener_failure_reaches_worker_before_consuming_completions(monkeypatch, worker):
    error = RuntimeError("zmq setup failed")
    monkeypatch.setattr(pull_threads, "zmq_ctx", Mock(side_effect=error))
    thread = worker.kv_send_thread = object.__new__(KVCacheSendingThread)
    thread.tp_rank = thread.pp_rank = thread.pcp_rank = 0
    thread.handshake_port = 30000
    thread.side_channel_host = "127.0.0.1"
    thread.ready_event = threading.Event()
    thread.fatal_error = None

    thread.run()

    assert not thread.ready_event.is_set()
    with pytest.raises(RuntimeError, match="transfer thread failed") as raised:
        worker.get_transfer_results()
    assert raised.value.__cause__ is error
