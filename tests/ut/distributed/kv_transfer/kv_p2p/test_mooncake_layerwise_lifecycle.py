"""Layerwise scheduler, socket and handshake shutdown tests."""

import queue
import threading
import time
from collections import defaultdict, deque
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from types import SimpleNamespace
from unittest.mock import Mock, call, patch

import pytest

from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake_layerwise_connector import (
    KVCacheSendingLayerThread,
    MooncakeLayerwiseConnector,
    MooncakeLayerwiseConnectorScheduler,
    MooncakeLayerwiseConnectorWorker,
)
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake_v1.layerwise import metaserver
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake_v1.layerwise import worker as layerwise_worker
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake_v1.layerwise.metaserver import MetaserverClient


def _make_scheduler(client, executor):
    scheduler = object.__new__(MooncakeLayerwiseConnectorScheduler)
    scheduler._shutdown_complete = False
    scheduler.engine_id = "engine-test"
    scheduler.executor = executor
    scheduler.metaserver_client = client
    return scheduler


@pytest.mark.parametrize("fails", [False, True], ids=["success", "client-and-executor-fail"])
def test_scheduler_shutdown_order_and_idempotent(fails):
    resources = Mock()
    scheduler = _make_scheduler(resources.client, resources.executor)
    if fails:
        resources.client.close.side_effect = RuntimeError("client failed")
        resources.executor.shutdown.side_effect = RuntimeError("executor failed")

    scheduler.shutdown()
    scheduler.shutdown()

    assert resources.mock_calls == [call.client.close(), call.executor.shutdown(wait=True, cancel_futures=True)]


def _assert_bounded_scheduler_shutdown(url, request_started):
    config = SimpleNamespace(kv_transfer_config=SimpleNamespace(get_from_extra_config=lambda *_: {}))
    client = MetaserverClient(config)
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


def test_scheduler_shutdown_bounded_when_metaserver_hangs():
    entered, closed = threading.Event(), threading.Event()

    def post(url, json):
        entered.set()
        closed.wait(timeout=10)
        raise RuntimeError("request aborted by close")

    def close():
        closed.set()
        raise RuntimeError("close failed")

    with patch.object(metaserver.httpx, "Client", return_value=SimpleNamespace(post=post, close=close)):
        _assert_bounded_scheduler_shutdown("http://metaserver", entered)


def test_scheduler_shutdown_bounded_with_real_httpx(monkeypatch):
    """A hung metaserver must not block shutdown when the read timeout fires."""
    received, release = threading.Event(), threading.Event()

    class BlockingHandler(BaseHTTPRequestHandler):
        def do_POST(self):
            received.set()
            release.wait(timeout=10)

        def log_message(self, format, *args):
            pass

    monkeypatch.setattr(metaserver, "METASERVER_CONNECT_TIMEOUT_SECONDS", 0.1)
    monkeypatch.setattr(metaserver, "METASERVER_READ_TIMEOUT_SECONDS", 0.2)
    monkeypatch.setattr(metaserver, "METASERVER_WRITE_TIMEOUT_SECONDS", 0.2)
    monkeypatch.setattr(metaserver, "METASERVER_POOL_TIMEOUT_SECONDS", 0.1)
    server = ThreadingHTTPServer(("127.0.0.1", 0), BlockingHandler)
    server.daemon_threads = True
    server_thread = threading.Thread(target=server.serve_forever, daemon=True)
    server_thread.start()
    try:
        url = f"http://127.0.0.1:{server.server_address[1]}/metaserver"
        _assert_bounded_scheduler_shutdown(url, received)
    finally:
        release.set()
        server.shutdown()
        server.server_close()
        server_thread.join(2.0)


@pytest.fixture
def socket_worker(monkeypatch):
    worker = object.__new__(MooncakeLayerwiseConnectorWorker)
    worker._shutdown_lock = threading.Lock()
    worker.engine_id = "engine-test"
    worker.kv_recv_layer_thread = worker.kv_send_layer_thread = None
    worker.remote_sockets_lock = threading.Lock()
    worker.remote_sockets = defaultdict(deque)
    worker.remote_socket_contexts = {}
    worker.remote_poller = Mock()
    worker.remote_layer_metadata = defaultdict(dict)
    worker.remote_te_port = defaultdict(dict)
    worker.encoder = Mock()
    worker.timeout = 1.0
    zmq = Mock(spec=["Context", "REQ", "SNDTIMEO", "RCVTIMEO", "POLLIN"])
    make_socket = Mock()
    monkeypatch.setattr(layerwise_worker, "zmq", zmq)
    monkeypatch.setattr(layerwise_worker, "make_zmq_socket", make_socket)
    return worker, zmq, make_socket


@pytest.mark.parametrize(
    "pooled,fail_cleanup",
    [(True, False), (False, False), (True, True)],
    ids=["pooled", "tracked-without-pool-entry", "cleanup-failures"],
)
def test_worker_shutdown_closes_remote_sockets_and_contexts(socket_worker, pooled, fail_cleanup):
    worker, _, _ = socket_worker
    sock, ctx = Mock(), Mock()
    # update_decoder_info can leave a tracked socket outside the pool.
    if pooled:
        worker.remote_sockets["tcp://remote-host:1234"].append(sock)
    worker.remote_socket_contexts[sock] = ctx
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
def test_shutdown_waits_for_foreground_decoder_handshake(monkeypatch, socket_worker, stage):
    worker, fake_zmq, make_socket = socket_worker
    sock, ctx = make_socket.return_value, fake_zmq.Context.return_value
    worker.kv_send_layer_thread = Mock(fatal_error=None, is_alive=lambda: False)
    worker._register_kv_caches = lambda views: None
    worker.register_kv_caches({"layer0": object()})
    worker.decoder = Mock()
    worker.layer_metadata = {"layer0": SimpleNamespace(kv_caches_base_addr=[0x1000])}
    worker.decoder.decode.return_value = SimpleNamespace(layer_metadata=worker.layer_metadata, te_rpc_port=4567)
    worker.pd_head_ratio = 2 if stage == "create-link" else 1
    worker.engine = Mock()
    entered, resume = threading.Event(), threading.Event()

    def blocked(*args):
        entered.set()
        assert resume.wait(3)
        if stage == "recv-error":
            raise RuntimeError("metadata failure")
        return 0

    monkeypatch.setattr(layerwise_worker, "ensure_zmq_send", Mock())
    monkeypatch.setattr(layerwise_worker, "ensure_zmq_recv_with_poller", Mock() if stage == "create-link" else blocked)
    worker.engine.batch_transfer_sync_write.side_effect = blocked
    req_meta = SimpleNamespace(remote_engine_id="remote", remote_host="host", remote_port=1234)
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
            with pytest.raises(RuntimeError, match="shutting down"):
                worker._get_remote_socket("127.0.0.1", 30000)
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
    monkeypatch.setattr(layerwise_worker, "ensure_zmq_send", Mock(side_effect=RuntimeError("send failed")))
    req_meta = SimpleNamespace(remote_engine_id="engine-remote", remote_host="host", remote_port=1234)

    # Repeated failures must not accumulate poller entries or contexts.
    for req_id in ("req-1", "req-2"):
        sock, ctx = Mock(), Mock()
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


def test_connector_shutdown_uses_class_default_without_init():
    class _SubclassWithoutSuperInit(MooncakeLayerwiseConnector):
        def __init__(self):
            self.connector_scheduler = None
            self.connector_worker = Mock()

    connector = _SubclassWithoutSuperInit()

    assert connector._shutdown_complete is False
    connector.shutdown()
    connector.shutdown()

    assert connector.connector_worker.shutdown.call_count == 1


def test_worker_refuses_new_remote_socket_after_shutdown(socket_worker):
    worker, _, _ = socket_worker
    worker.shutdown()

    with pytest.raises(RuntimeError, match="shutting down"):
        worker._get_remote_socket("127.0.0.1", 30000)


def test_sending_thread_drops_queued_tasks_at_shutdown():
    sending_thread = object.__new__(KVCacheSendingLayerThread)
    sending_thread.send_queue = queue.Queue()
    sending_thread.send_queue.put(object())
    sending_thread.send_queue.put(object())

    assert sending_thread._drop_queued_send_tasks() == 2
    assert sending_thread.send_queue.empty()
