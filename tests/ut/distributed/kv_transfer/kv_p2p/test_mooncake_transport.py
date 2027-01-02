"""Mooncake V1 transport behavior and socket ownership."""

from unittest.mock import Mock

import pytest
import zmq

from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake_v1.common import transport


def test_zmq_ctx_allows_dealer():
    with transport.zmq_ctx(zmq.DEALER, "inproc://mooncake-dealer") as sock:  # type: ignore[attr-defined]
        assert sock.type == zmq.DEALER  # type: ignore[attr-defined]
    assert sock.closed and sock.context.closed


@pytest.fixture
def pool(monkeypatch):
    # Use real socket options and lifetimes without connecting to a peer.
    def make_socket(*, ctx, path, socket_type, bind):
        assert path == "tcp://host:1234"
        assert bind is False
        return ctx.socket(socket_type)

    monkeypatch.setattr(transport, "make_zmq_socket", make_socket)
    pool = transport.RemoteSocketPool(timeout=2.5)
    yield pool
    pool.close()


def test_socket_pool_reuses_and_closes_idle_sockets(pool):
    sock = pool.get("host", 1234)
    assert sock.type == zmq.REQ  # type: ignore[attr-defined]
    assert sock.sndtimeo == sock.rcvtimeo == 2500
    pool.return_socket(sock, "host", 1234)
    assert pool.get("host", 1234) is sock

    failing = Mock()
    failing.close.side_effect = RuntimeError("close failed")
    pool.return_socket(failing, "host", 1234)
    pool.return_socket(sock, "host", 1234)
    pool.close()
    pool.close()
    failing.close.assert_called_once_with(linger=0)
    assert sock.closed and sock.context.closed
    with pytest.raises(RuntimeError, match="closed"):
        pool.get("host", 1234)


@pytest.mark.parametrize("discard", [True, False], ids=["discard", "return-after-close"])
def test_checked_out_socket_releases_its_context(pool, discard):
    sock = pool.get("host", 1234)
    if discard:
        pool.discard(sock)
        pool.discard(sock)
    else:
        pool.close()
        assert not sock.closed and not sock.context.closed
        pool.return_socket(sock, "host", 1234)
    assert sock.closed and sock.context.closed
