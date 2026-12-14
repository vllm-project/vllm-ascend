"""Lifecycle/shutdown tests for the layerwise mooncake connector.

Instances are built with ``__new__`` and only the fields touched by the
lifecycle code are wired, so no vLLM worker bootstrap, NPU device or ZMQ socket
is required.
"""

import queue
import threading
import time
import types
from collections import defaultdict, deque
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from unittest.mock import MagicMock, call, patch

import pytest

from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake_layerwise_connector import (
    SHUTDOWN_JOIN_TIMEOUT_SECONDS,
    KVCacheRecvingLayerThread,
    KVCacheSendingLayerThread,
    MooncakeLayerwiseConnector,
    MooncakeLayerwiseConnectorScheduler,
    MooncakeLayerwiseConnectorWorker,
)
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake_v1.layerwise import metaserver
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake_v1.layerwise import scheduler as layerwise_scheduler
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake_v1.layerwise import worker as layerwise_worker
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake_v1.layerwise.metaserver import MetaserverClient


def _make_scheduler(client, executor):
    scheduler = MooncakeLayerwiseConnectorScheduler.__new__(MooncakeLayerwiseConnectorScheduler)
    scheduler._shutdown_complete = False
    scheduler.engine_id = "engine-test"
    scheduler.executor = executor
    scheduler.metaserver_client = client
    return scheduler


def _fake_vllm_config():
    return types.SimpleNamespace(
        kv_transfer_config=types.SimpleNamespace(get_from_extra_config=lambda *args, **kwargs: {})
    )


@pytest.mark.parametrize("fails", [False, True], ids=["success", "client-and-executor-fail"])
def test_scheduler_shutdown_order_and_idempotent(fails):
    resources = MagicMock()
    scheduler = _make_scheduler(resources.client, resources.executor)
    if fails:
        resources.client.close.side_effect = RuntimeError("client failed")
        resources.executor.shutdown.side_effect = RuntimeError("executor failed")

    scheduler.shutdown()
    scheduler.shutdown()

    assert resources.mock_calls == [call.client.close(), call.executor.shutdown(wait=True, cancel_futures=True)]


def test_shutdown_allows_slow_abandon_queue_to_drain_while_progressing():
    scheduler = _make_scheduler(MagicMock(), MagicMock())
    first, second = MagicMock(), MagicMock()
    scheduler._abandon_futures = {first, second}
    # Two batches together can exceed a single HTTP read deadline.
    with patch.object(layerwise_scheduler, "wait", side_effect=[({first}, {second}), ({second}, set())]) as wait:
        scheduler.shutdown()
    assert [call.args[0] for call in wait.call_args_list] == [{first, second}, {second}]


def _assert_bounded_scheduler_shutdown(client, url, request_started):
    scheduler = _make_scheduler(client, ThreadPoolExecutor(max_workers=1))
    future = scheduler.executor.submit(scheduler._access_metaserver, url, {"request_id": "req-1"})
    assert request_started.wait(2.0), "metaserver request never arrived"

    start = time.monotonic()
    scheduler.shutdown()

    assert time.monotonic() - start < 5.0
    assert client._closed is True
    assert future.done()
    with pytest.raises(RuntimeError):
        scheduler.executor.submit(lambda: None)


class _BlockingHttpClient:
    """Fake httpx client whose ``post`` blocks until ``close`` wakes it."""

    def __init__(self):
        self.post_entered = threading.Event()
        self._closed_event = threading.Event()

    def post(self, url, json):
        self.post_entered.set()
        self._closed_event.wait(timeout=10.0)
        raise RuntimeError("request aborted by close")

    def close(self):
        self._closed_event.set()
        raise RuntimeError("close failed")


def test_scheduler_shutdown_bounded_when_metaserver_hangs():
    fake_http = _BlockingHttpClient()
    with patch.object(metaserver.httpx, "Client", return_value=fake_http):
        client = MetaserverClient(_fake_vllm_config())
    _assert_bounded_scheduler_shutdown(client, "http://metaserver", fake_http.post_entered)


class _BlockingMetaserverHandler(BaseHTTPRequestHandler):
    """HTTP handler that blocks until the test releases it."""

    received = threading.Event()
    release = threading.Event()

    def do_POST(self):
        type(self).received.set()
        type(self).release.wait(timeout=10.0)

    def log_message(self, format, *args):
        pass


def test_scheduler_shutdown_bounded_with_real_httpx(monkeypatch):
    """A hung metaserver must not block shutdown when the read timeout fires."""
    monkeypatch.setattr(metaserver, "METASERVER_CONNECT_TIMEOUT_SECONDS", 0.1)
    monkeypatch.setattr(metaserver, "METASERVER_READ_TIMEOUT_SECONDS", 0.2)
    monkeypatch.setattr(metaserver, "METASERVER_WRITE_TIMEOUT_SECONDS", 0.2)
    monkeypatch.setattr(metaserver, "METASERVER_POOL_TIMEOUT_SECONDS", 0.1)
    _BlockingMetaserverHandler.received.clear()
    _BlockingMetaserverHandler.release.clear()
    server = ThreadingHTTPServer(("127.0.0.1", 0), _BlockingMetaserverHandler)
    server.daemon_threads = True
    server_thread = threading.Thread(target=server.serve_forever, daemon=True)
    server_thread.start()
    try:
        client = MetaserverClient(_fake_vllm_config())
        url = f"http://127.0.0.1:{server.server_address[1]}/metaserver"
        _assert_bounded_scheduler_shutdown(client, url, _BlockingMetaserverHandler.received)
    finally:
        _BlockingMetaserverHandler.release.set()
        server.shutdown()
        server.server_close()
        server_thread.join(2.0)


def _make_layer_thread_mock():
    thread = MagicMock(fatal_error=None)
    thread.is_alive.return_value = False
    return thread


def _make_worker(recv_thread, send_thread):
    worker = MooncakeLayerwiseConnectorWorker.__new__(MooncakeLayerwiseConnectorWorker)
    worker._shutdown_lock = threading.Lock()
    worker.engine_id = "engine-test"
    worker.kv_recv_layer_thread = recv_thread
    worker.kv_send_layer_thread = send_thread
    return worker


def test_worker_shutdown_stops_layer_threads():
    recv_thread, send_thread = _make_layer_thread_mock(), _make_layer_thread_mock()
    teardown = MagicMock()
    recv_thread.stop = teardown.stop_recv
    send_thread.stop = teardown.stop_send
    recv_thread.join = teardown.join_recv
    send_thread.join = teardown.join_send
    worker = _make_worker(recv_thread, send_thread)

    worker.shutdown()
    worker.shutdown()

    assert teardown.mock_calls == [
        call.stop_recv(),
        call.stop_send(),
        call.join_recv(timeout=SHUTDOWN_JOIN_TIMEOUT_SECONDS),
        call.join_send(timeout=SHUTDOWN_JOIN_TIMEOUT_SECONDS),
    ]


def test_worker_shutdown_without_threads_is_safe():
    worker = _make_worker(None, None)
    worker.shutdown()
    worker.shutdown()


@pytest.mark.parametrize(
    "pooled,fail_cleanup",
    [(True, False), (False, False), (True, True)],
    ids=["pooled", "tracked-without-pool-entry", "cleanup-failures"],
)
def test_worker_shutdown_closes_remote_sockets_and_contexts(pooled, fail_cleanup):
    worker = _make_worker(None, None)
    sock, ctx = MagicMock(), MagicMock()
    worker.remote_sockets_lock = threading.Lock()
    # update_decoder_info can leave a tracked socket outside the pool.
    worker.remote_sockets = {"tcp://remote-host:1234": deque([sock])} if pooled else {}
    worker.remote_socket_contexts = {sock: ctx}
    worker.remote_poller = MagicMock()
    if fail_cleanup:
        worker.remote_poller.unregister.side_effect = RuntimeError("unregister failed")
        sock.close.side_effect = RuntimeError("close failed")
        ctx.destroy.side_effect = RuntimeError("destroy failed")

    for _ in range(2):
        worker.shutdown()
        worker.remote_poller.unregister.assert_called_once_with(sock)
        sock.close.assert_called_once_with(linger=0)
        ctx.destroy.assert_called_once_with(linger=0)
        assert not worker.remote_sockets
        assert not worker.remote_socket_contexts


@pytest.fixture
def socket_worker(monkeypatch):
    worker = _make_worker(None, None)
    worker.remote_sockets_lock = threading.Lock()
    worker.remote_sockets = defaultdict(deque)
    worker.remote_socket_contexts = {}
    worker.remote_poller = MagicMock()
    worker.timeout = 1.0
    zmq = MagicMock(spec=["Context", "REQ", "SNDTIMEO", "RCVTIMEO", "POLLIN"])
    make_socket = MagicMock()
    monkeypatch.setattr(layerwise_worker, "zmq", zmq)
    monkeypatch.setattr(layerwise_worker, "make_zmq_socket", make_socket)
    return worker, zmq, make_socket


def test_get_remote_socket_tracks_context_and_registers_poller(socket_worker):
    worker, fake_zmq, make_socket = socket_worker
    ctx = fake_zmq.Context.return_value
    sock = make_socket.return_value

    returned = worker._get_remote_socket("host", 1234)

    assert returned is sock
    assert worker.remote_socket_contexts[sock] is ctx
    worker.remote_poller.register.assert_called_once_with(sock, fake_zmq.POLLIN)
    # Both send and recv must be bounded: the shared poller can wake on another
    # peer's socket, so an unbounded recv() would stall the worker thread.
    sock.setsockopt.assert_any_call(fake_zmq.SNDTIMEO, 1000)
    sock.setsockopt.assert_any_call(fake_zmq.RCVTIMEO, 1000)
    assert sock.setsockopt.call_count == 2

    worker._close_remote_sockets()

    worker.remote_poller.unregister.assert_called_once_with(sock)
    sock.close.assert_called_once_with(linger=0)
    ctx.destroy.assert_called_once_with(linger=0)
    assert not worker.remote_socket_contexts


@pytest.mark.parametrize("stage", ["recv", "recv-error", "create-link"])
def test_shutdown_waits_for_foreground_decoder_handshake(monkeypatch, stage):
    worker = _make_worker(None, _make_layer_thread_mock())
    worker._register_kv_caches = lambda views: None
    worker.register_kv_caches({"layer0": MagicMock()})
    sock, ctx = MagicMock(), MagicMock()
    worker.remote_socket_contexts = {sock: ctx}
    worker.remote_poller = MagicMock()
    worker.remote_layer_metadata = defaultdict(dict)
    worker.remote_te_port = defaultdict(dict)
    worker._get_remote_socket = MagicMock(return_value=sock)
    worker.encoder = MagicMock()
    worker.decoder = MagicMock()
    worker.layer_metadata = {"layer0": types.SimpleNamespace(kv_caches_base_addr=[0x1000])}
    worker.decoder.decode.return_value = types.SimpleNamespace(layer_metadata=worker.layer_metadata, te_rpc_port=4567)
    worker.pd_head_ratio = 2 if stage == "create-link" else 1
    worker.engine = MagicMock()
    entered, resume = threading.Event(), threading.Event()

    def blocked(*args):
        entered.set()
        assert resume.wait(3)
        if stage == "recv-error":
            raise RuntimeError("metadata failure")
        return 0

    monkeypatch.setattr(layerwise_worker, "ensure_zmq_send", MagicMock())
    monkeypatch.setattr(
        layerwise_worker, "ensure_zmq_recv_with_poller", MagicMock() if stage == "create-link" else blocked
    )
    worker.engine.batch_transfer_sync_write.side_effect = blocked
    req_meta = types.SimpleNamespace(remote_engine_id="remote", remote_host="host", remote_port=1234)
    with ThreadPoolExecutor(max_workers=1) as pool:
        handshake = pool.submit(worker.update_decoder_info, "req", req_meta)
        try:
            assert entered.wait(2)
            worker.shutdown()
            assert not worker.shutdown_complete
            assert worker.kv_caches
            sock.close.assert_not_called()
            ctx.destroy.assert_not_called()
            with pytest.raises(RuntimeError, match="shutting down"):
                worker.update_decoder_info("late", req_meta)
        finally:
            resume.set()
        if stage == "recv-error":
            with pytest.raises(RuntimeError, match="metadata failure"):
                handshake.result(timeout=2)
        else:
            assert handshake.result(timeout=2) is req_meta
    assert worker.shutdown_complete and not worker.kv_caches
    sock.close.assert_called_once_with(linger=0)
    ctx.destroy.assert_called_once_with(linger=0)


def test_update_decoder_info_discards_socket_when_query_fails(monkeypatch, socket_worker):
    """A failed metadata query must release its socket, context and poller entry."""
    worker, fake_zmq, make_socket = socket_worker
    registered = set()
    worker.remote_poller.register.side_effect = lambda sock, event: registered.add(sock)
    worker.remote_poller.unregister.side_effect = registered.discard
    worker.remote_layer_metadata = defaultdict(dict)
    worker.remote_te_port = defaultdict(dict)
    worker.encoder = MagicMock()
    monkeypatch.setattr(layerwise_worker, "ensure_zmq_send", MagicMock(side_effect=RuntimeError("send failed")))
    req_meta = types.SimpleNamespace(remote_engine_id="engine-remote", remote_host="host", remote_port=1234)

    # Repeated failures must not accumulate poller entries or contexts.
    for req_id in ("req-1", "req-2"):
        sock, ctx = MagicMock(), MagicMock()
        fake_zmq.Context.return_value = ctx
        make_socket.return_value = sock
        with pytest.raises(RuntimeError, match="send failed"):
            worker.update_decoder_info(req_id, req_meta)

        assert not worker.remote_socket_contexts
        assert not registered
        sock.close.assert_called_once_with(linger=0)
        ctx.destroy.assert_called_once_with(linger=0)

        # Discarding again must not destroy the already released context.
        worker._discard_remote_socket(sock)
        assert sock.close.call_count == 2
        ctx.destroy.assert_called_once_with(linger=0)


def test_worker_shutdown_tolerates_failures():
    recv_thread, send_thread = _make_layer_thread_mock(), _make_layer_thread_mock()
    recv_thread.join.side_effect = RuntimeError("join failed")
    send_thread.stop.side_effect = RuntimeError("stop failed")
    worker = _make_worker(recv_thread, send_thread)

    worker.shutdown()

    send_thread.stop.assert_called_once_with()
    recv_thread.join.assert_called_once_with(timeout=SHUTDOWN_JOIN_TIMEOUT_SECONDS)
    send_thread.join.assert_called_once_with(timeout=SHUTDOWN_JOIN_TIMEOUT_SECONDS)
    assert worker._shutdown_started and not worker.shutdown_complete


@pytest.mark.parametrize("role", ["scheduler", "worker", "neither"])
def test_connector_shutdown_delegates_by_role(role):
    connector = MooncakeLayerwiseConnector.__new__(MooncakeLayerwiseConnector)
    resource = MagicMock(shutdown_complete=True)
    connector.connector_scheduler = resource if role == "scheduler" else None
    connector.connector_worker = resource if role == "worker" else None

    connector.shutdown()
    connector.shutdown()

    assert connector._shutdown_complete
    if role != "neither":
        resource.shutdown.assert_called_once_with()


def test_connector_shutdown_uses_class_default_without_init():
    class _SubclassWithoutSuperInit(MooncakeLayerwiseConnector):
        def __init__(self):
            self.connector_scheduler = None
            self.connector_worker = MagicMock()

    connector = _SubclassWithoutSuperInit.__new__(_SubclassWithoutSuperInit)
    _SubclassWithoutSuperInit.__init__(connector)

    assert connector._shutdown_complete is False
    connector.shutdown()
    connector.shutdown()

    assert connector.connector_worker.shutdown.call_count == 1


@pytest.mark.parametrize("thread_cls", [KVCacheSendingLayerThread, KVCacheRecvingLayerThread])
def test_layer_threads_stop_is_idempotent(thread_cls):
    thread = thread_cls.__new__(thread_cls)
    thread._stop_event = threading.Event()
    thread.stop()
    thread.stop()
    assert thread._stop_event.is_set()


def test_worker_refuses_new_remote_socket_after_shutdown():
    worker = MooncakeLayerwiseConnectorWorker.__new__(MooncakeLayerwiseConnectorWorker)
    worker.remote_sockets_lock = threading.Lock()
    worker.remote_sockets = defaultdict(deque)
    worker._shutdown_started = True

    with pytest.raises(RuntimeError, match="shutting down"):
        worker._get_remote_socket("127.0.0.1", 30000)


def test_sending_thread_drops_queued_tasks_at_shutdown():
    sending_thread = KVCacheSendingLayerThread.__new__(KVCacheSendingLayerThread)
    sending_thread.send_queue = queue.Queue()
    sending_thread.send_queue.put(object())
    sending_thread.send_queue.put(object())

    assert sending_thread._drop_queued_send_tasks() == 2
    assert sending_thread.send_queue.empty()


@pytest.mark.parametrize("finished", [False, True])
def test_shutdown_relinquishes_prefill_before_closing_client(finished):
    # Immediate engine shutdown can queue abandonment behind a claim whose
    # reply has not arrived. Neither operation has handed blocks to a worker.
    client = MagicMock()
    scheduler = _make_scheduler(client, ThreadPoolExecutor(max_workers=1))
    scheduler._reqs_need_send_layerwise = {}
    scheduler._abandon_futures = set()
    request = types.SimpleNamespace(request_id="queued")
    message = {"prefill_claim": "ticket", "claim_id": "owner"}
    entered = threading.Event()

    def claim(url, data):
        if not data.get("abandon"):
            entered.set()
            threading.Event().wait(0.15)
        return {}

    client.claim.side_effect = claim
    future = scheduler._submit_metaserver("proxy", message)
    scheduler._prefill_claims = {request.request_id: ("proxy", message, future)}
    assert entered.wait(2)
    if finished:
        scheduler.request_finished(request, [])
    scheduler.shutdown()
    assert client.mock_calls == [
        call.claim("proxy", message),
        call.claim("proxy", dict(message, abandon=True)),
        call.close(),
    ]
    assert not scheduler._abandon_futures and not scheduler._prefill_claims
