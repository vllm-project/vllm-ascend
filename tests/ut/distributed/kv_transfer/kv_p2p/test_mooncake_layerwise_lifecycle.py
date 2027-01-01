"""Layerwise scheduler, socket and handshake shutdown tests."""

import threading
import time
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from types import SimpleNamespace
from unittest.mock import Mock, call, patch

import pytest

from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake_layerwise_connector import (
    MooncakeLayerwiseConnectorScheduler,
)
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake_v1.layerwise import metaserver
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
