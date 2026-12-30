# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project

from collections import deque
from unittest.mock import MagicMock, patch

import msgspec
import pytest
import zmq

from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake import heartbeat as hb


def test_request_registry_and_wake_event() -> None:
    thread = hb.MooncakeHeartbeatThread(interval=5.0)
    assert not thread.wake_event.is_set()

    thread.add_request("req-1", "10.0.0.1", 5555, "remote-1")
    assert thread.wake_event.is_set()
    assert thread.requests == {"req-1": ("10.0.0.1", 5555, "remote-1")}

    thread.wake_event.clear()
    thread.add_request("req-2", "10.0.0.1", 5555, "remote-2")
    # Adding to a non-empty registry should not re-trigger wake_event.
    assert not thread.wake_event.is_set()

    assert thread.remove_request("req-1") == ("10.0.0.1", 5555, "remote-1")
    assert thread.remove_request("missing") is None

    thread.shutdown()
    assert thread.stop_event.is_set()
    assert thread.wake_event.is_set()
    assert thread.requests == {}


def test_connect_and_close_peer_success_and_failure() -> None:
    poller = MagicMock()
    sock = MagicMock()
    with (
        patch.object(hb, "make_zmq_path", return_value="tcp://10.0.0.1:5555") as mock_path,
        patch.object(hb, "make_zmq_socket", return_value=sock) as mock_socket,
    ):
        peer = hb.MooncakeHeartbeatThread._connect_peer(MagicMock(), ("10.0.0.1", 5555), poller)

    assert peer is not None
    assert peer.socket is sock
    mock_path.assert_called_once_with("tcp", "10.0.0.1", 5555)
    mock_socket.assert_called_once()
    sock.setsockopt.assert_called_once_with(zmq.LINGER, 0)
    poller.register.assert_called_once_with(sock, zmq.POLLIN)

    hb.MooncakeHeartbeatThread._close_peer(peer, poller)
    poller.unregister.assert_called_once_with(sock)
    sock.close.assert_called_once_with(linger=0)

    # Failure during setsockopt closes the socket and returns None.
    failing_sock = MagicMock()
    failing_sock.setsockopt.side_effect = RuntimeError("boom")
    with (
        patch.object(hb, "make_zmq_path", return_value="tcp://10.0.0.2:5555"),
        patch.object(hb, "make_zmq_socket", return_value=failing_sock),
    ):
        assert hb.MooncakeHeartbeatThread._connect_peer(MagicMock(), ("10.0.0.2", 5555), poller) is None
    failing_sock.close.assert_called_once_with(linger=0)


def test_run_groups_chunks_sends_and_handles_ack() -> None:
    thread = hb.MooncakeHeartbeatThread(interval=10.0)
    # 5 requests with MAX_HEARTBEAT_REQUESTS=2 -> 3 chunks (2, 2, 1)
    for i in range(5):
        thread.add_request(f"local-{i}", "10.0.0.1", 6000, f"remote-{i}")

    sent_payloads: list[bytes] = []
    sock = MagicMock()

    def fake_send(payload: bytes, flags: int = 0) -> None:
        assert flags == zmq.NOBLOCK
        sent_payloads.append(payload)

    sock.send.side_effect = fake_send
    sock.recv.return_value = b"ACK"

    poller = MagicMock()
    poll_calls = 0

    def fake_poll(timeout: int) -> list:
        nonlocal poll_calls
        poll_calls += 1
        if poll_calls >= 4:
            thread.stop_event.set()
        return []

    poller.poll.side_effect = fake_poll

    fake_ctx = MagicMock()
    fake_ctx.__enter__.return_value = fake_ctx
    fake_ctx.__exit__.return_value = False

    with (
        patch.object(hb, "MAX_HEARTBEAT_REQUESTS", 2),
        patch.object(hb.zmq, "Context", return_value=fake_ctx),
        patch.object(hb.zmq, "Poller", return_value=poller),
        patch.object(hb.MooncakeHeartbeatThread, "_connect_peer", return_value=hb._Peer(sock)),
        patch.object(hb.MooncakeHeartbeatThread, "_close_peer") as mock_close,
    ):
        thread.run()

    assert len(sent_payloads) == 3
    decoded_ids: set[str] = set()
    for payload in sent_payloads:
        msg_type, chunk_ids = msgspec.msgpack.decode(payload)
        assert msg_type == hb.HEARTBEAT_MSG
        assert 1 <= len(chunk_ids) <= 2
        decoded_ids.update(chunk_ids)
    assert decoded_ids == {f"remote-{i}" for i in range(5)}
    mock_close.assert_called_once()


@pytest.mark.parametrize("recv_behavior", [b"NACK", zmq.Again()])
def test_run_closes_peer_on_invalid_ack_or_timeout(recv_behavior: bytes | Exception) -> None:
    thread = hb.MooncakeHeartbeatThread(interval=10.0)
    thread.add_request("local-1", "10.0.0.9", 7000, "remote-1")

    sock = MagicMock()
    if isinstance(recv_behavior, Exception):
        sock.recv.side_effect = recv_behavior
    else:
        sock.recv.return_value = recv_behavior

    peer = hb._Peer(sock, pending=deque(), ack_deadline=0.0)
    poller = MagicMock()
    times = iter([100.0, 100.0 + hb.HEARTBEAT_ACK_TIMEOUT + 1.0, 105.0])

    def fake_monotonic() -> float:
        try:
            return next(times)
        except StopIteration:
            thread.stop_event.set()
            return 200.0

    def fake_wake_wait(timeout: float | None = None) -> bool:
        thread.stop_event.set()
        return True

    fake_ctx = MagicMock()
    fake_ctx.__enter__.return_value = fake_ctx
    fake_ctx.__exit__.return_value = False

    with (
        patch.object(hb.zmq, "Context", return_value=fake_ctx),
        patch.object(hb.zmq, "Poller", return_value=poller),
        patch.object(hb.time, "monotonic", side_effect=fake_monotonic),
        patch.object(hb.MooncakeHeartbeatThread, "_connect_peer", return_value=peer),
        patch.object(hb.MooncakeHeartbeatThread, "_close_peer") as mock_close,
        patch.object(thread.wake_event, "wait", side_effect=fake_wake_wait),
    ):
        thread.run()

    mock_close.assert_called_once_with(peer, poller)
