"""Layerwise scheduler, socket and handshake shutdown tests."""

import threading
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from types import SimpleNamespace
from unittest.mock import Mock, call, patch

import pytest

from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake_layerwise_connector import (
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
    future = scheduler._submit_metaserver(url, {"request_id": "req-1"})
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


@pytest.mark.parametrize("stage", ["send-error", "recv", "recv-error", "create-link"])
def test_shutdown_waits_for_foreground_decoder_handshake(monkeypatch, stage):
    worker = object.__new__(MooncakeLayerwiseConnectorWorker)
    worker._shutdown_lock = threading.Lock()
    worker.engine_id = "engine-test"
    worker.remote_layer_metadata = defaultdict(dict)
    worker.remote_te_port = defaultdict(dict)
    worker.encoder = Mock()
    worker.timeout = 1.0
    worker.kv_send_layer_thread = Mock(fatal_error=None, is_alive=lambda: False)
    worker._register_kv_caches = lambda views: None
    worker.register_kv_caches({"layer0": object()})
    worker.decoder = Mock()
    worker.layer_metadata = {"layer0": SimpleNamespace(kv_caches_base_addr=[0x1000])}
    worker.decoder.decode.return_value = SimpleNamespace(layer_metadata=worker.layer_metadata, te_rpc_port=4567)
    worker.pd_head_ratio = 2 if stage == "create-link" else 1
    worker.engine = Mock()
    entered, resume = threading.Event(), threading.Event()

    def blocked(*args, **kwargs):
        entered.set()
        assert resume.wait(3)
        if stage.endswith("-error"):
            raise RuntimeError("metadata failure")
        return 0

    def send(sock, *_):
        assert sock.sndtimeo == sock.rcvtimeo == 1000
        if stage == "send-error":
            blocked()

    send_request = Mock(side_effect=send)
    monkeypatch.setattr(layerwise_worker, "ensure_zmq_send", send_request)
    monkeypatch.setattr(layerwise_worker, "ensure_zmq_recv_with_poller", Mock() if stage == "create-link" else blocked)
    worker.engine.batch_transfer_sync_write.side_effect = blocked
    req_meta = SimpleNamespace(remote_engine_id="remote", remote_host="127.0.0.1", remote_port=1234)
    with ThreadPoolExecutor(max_workers=1) as pool:
        handshake = pool.submit(worker.update_decoder_info, "req", req_meta)
        try:
            assert entered.wait(2)
            worker.shutdown()
            assert not worker.shutdown_complete
            assert worker.kv_caches
            sock = send_request.call_args.args[0]
            assert sock.context.closed == (stage == "create-link")
            with pytest.raises(RuntimeError, match="shutting down"):
                worker.update_decoder_info("late", req_meta)
        finally:
            resume.set()
        if stage.endswith("-error"):
            with pytest.raises(RuntimeError, match="metadata failure"):
                handshake.result(timeout=2)
        else:
            assert handshake.result(timeout=2) is req_meta
    assert worker.shutdown_complete and not worker.kv_caches
    assert sock.closed and sock.context.closed
