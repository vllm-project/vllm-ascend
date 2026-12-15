"""Mooncake V1 transport behavior and socket ownership."""

from unittest.mock import MagicMock, patch

import pytest
import zmq

from vllm_ascend.distributed.kv_transfer.kv_p2p import mooncake_layerwise_connector as layerwise_connector
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake_v1.common import transport


def test_layerwise_group_ids_behavior():
    src_groups, dst_groups = layerwise_connector.group_contiguous_ids([1, 2, 3, 5, 6], [10, 11, 12, 14, 15])
    assert src_groups == [[1, 2, 3], [5, 6]]
    assert dst_groups == [[10, 11, 12], [14, 15]]


def test_zmq_ctx_rejects_unknown_type():
    with (
        pytest.raises(ValueError),
        transport.zmq_ctx("INVALID", "tcp://127.0.0.1:5555"),
    ):
        pass


def test_zmq_ctx_allows_dealer():
    """V1 accepts DEALER sockets, which is why its zmq_ctx is not the V2 one."""
    mock_socket = MagicMock()
    with (
        patch.object(transport, "make_zmq_socket", return_value=mock_socket) as mock_make_socket,
        transport.zmq_ctx(zmq.DEALER, "tcp://localhost:1234") as sock,  # type: ignore[attr-defined]  # pyzmq stubs omit DEALER
    ):
        assert sock is mock_socket
    mock_make_socket.assert_called_once()


def test_ensure_zmq_recv_retries_with_mock_socket():
    mock_socket = MagicMock()
    mock_socket.recv.side_effect = zmq.ZMQError("Receive timeout")  # type: ignore[attr-defined]  # pyzmq stubs omit ZMQError
    with (
        patch.object(transport, "logger") as mock_logger,
        patch.object(transport.time, "sleep") as mock_sleep,
        pytest.raises(RuntimeError, match="after 2 retries"),
    ):
        transport.ensure_zmq_recv(mock_socket, "tcp://localhost:1234", max_retries=2)
    assert mock_socket.recv.call_count == 2
    mock_logger.warning.assert_called_once()
    mock_logger.error.assert_called_once()
    mock_sleep.assert_called_once()


@pytest.fixture
def socket_pool():
    pool = transport.RemoteSocketPool(timeout=2.5)
    with patch.object(transport.zmq, "Context") as context, patch.object(transport, "make_zmq_socket") as create:
        yield pool, context, create


def test_socket_pool_returns_and_closes(socket_pool):
    pool, context, create = socket_pool
    path = transport.make_zmq_path("tcp", "host", 1234)
    sock = pool.get("host", 1234)
    assert sock is create.return_value
    context.assert_called_once()
    create.assert_called_once()
    pool.return_socket(sock, "host", 1234)
    assert len(pool.sockets[path]) == 1
    assert pool.get("host", 1234) is sock
    create.assert_called_once()
    pool.return_socket(sock, "host", 1234)
    failing = MagicMock()
    failing.close.side_effect = RuntimeError("close failed")
    pool.sockets[path].append(failing)
    for _ in range(2):
        pool.close()
        sock.close.assert_called_once_with(linger=0)
        context.return_value.destroy.assert_called_once_with(linger=0)
        failing.close.assert_called_once_with(linger=0)
        assert not pool.sockets
    with pytest.raises(RuntimeError, match="closed"):
        pool.get("host", 1234)


@pytest.mark.parametrize("discard", [True, False], ids=["discard", "return-after-close"])
def test_checked_out_socket_releases_its_context(socket_pool, discard):
    pool, context, create = socket_pool
    sock = pool.get("host", 1234)
    ctx = context.return_value
    assert sock is create.return_value
    assert pool._contexts[sock] is ctx
    if discard:
        pool.discard(sock)
    else:
        pool.close()
        sock.close.assert_not_called()
        ctx.destroy.assert_not_called()
        assert pool._contexts[sock] is ctx
        pool.return_socket(sock, "host", 1234)
        assert not pool.sockets
    sock.close.assert_called_once_with(linger=0)
    ctx.destroy.assert_called_once_with(linger=0)
    assert not pool._contexts
    assert not any(pool.sockets.values())
    if discard:
        pool.discard(sock)
        pool.close()
        ctx.destroy.assert_called_once_with(linger=0)


def test_socket_pool_timeout_is_applied(socket_pool):
    pool, _, create = socket_pool
    sock = pool.get("host", 1234)
    assert sock is create.return_value
    sock.setsockopt.assert_any_call(transport.zmq.SNDTIMEO, 2500)
    sock.setsockopt.assert_any_call(transport.zmq.RCVTIMEO, 2500)
