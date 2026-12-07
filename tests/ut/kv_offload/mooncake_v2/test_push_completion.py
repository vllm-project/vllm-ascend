# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project

import time
from concurrent.futures import ThreadPoolExecutor
from queue import Queue
from threading import Event
from types import SimpleNamespace
from unittest.mock import Mock

import msgspec
import pytest
from zmq.constants import SocketOption, SocketType
from zmq.error import Again
from zmq.sugar.context import Context

from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake import push_worker


@pytest.fixture
def producer():
    with Context() as context:
        worker = push_worker.MooncakePushConnectorWorker.__new__(push_worker.MooncakePushConnectorWorker)
        worker._zmq_context = context
        worker.pp_size = worker.pcp_size = worker.tp_size = 1
        yield worker


@pytest.fixture
def done_params():
    return {
        "completion_address": "tcp://127.0.0.1:1",
        "request_id": "d-request",
        "producer_engine_id": "p",
        "producer_rank": [0, 0, 0],
        "consumer_engine_id": "d",
        "consumer_rank": [0, 0, 0],
    }


@pytest.fixture
def consumer(done_params):
    worker = push_worker.MooncakePushConnectorWorker.__new__(push_worker.MooncakePushConnectorWorker)
    worker._stop_event = Event()
    worker.engine_id = done_params["consumer_engine_id"]
    worker.pp_rank, worker.pcp_rank, worker.tp_rank = done_params["consumer_rank"]
    worker.side_channel_host = "127.0.0.1"
    worker.handshake_port = 0
    worker.kv_transfer_config = SimpleNamespace(is_kv_producer=False)
    worker._result_queue = Queue()
    worker._finished_requests = {}
    worker._pending_completions = {}
    request_id = done_params["request_id"]
    worker._reqs_recv_state = {request_id: push_worker._ReceiveState(request_id, time.monotonic())}
    worker._decode_listener_thread = push_worker.MooncakeDecodeListenerThread(worker)
    return worker


@pytest.mark.parametrize("error", [None, "WRITE failed"])
def test_done_retries_on_fresh_socket_after_lost_ack(producer, consumer, done_params, monkeypatch, error):
    monkeypatch.setattr(push_worker.envs, "VLLM_MOONCAKE_CONNECTOR_TIMEOUT", 0.1)
    with Context() as context, context.socket(SocketType.ROUTER) as listener, ThreadPoolExecutor(1) as executor:
        listener.setsockopt(SocketOption.RCVTIMEO, 2000)
        listener.setsockopt(SocketOption.SNDTIMEO, 2000)
        listener.bind("tcp://127.0.0.1:*")
        done_params["completion_address"] = listener.getsockopt(SocketOption.LAST_ENDPOINT).decode()
        completion = executor.submit(producer._send_done, done_params, error)

        first_frames = listener.recv_multipart()
        failed_ack = Mock()
        failed_ack.send_multipart.side_effect = Again()
        consumer._decode_listener_thread._handle_done_message(failed_ack, first_frames)
        failed_ack.send_multipart.assert_called_once()
        first_result = consumer.get_transfer_results()

        second_frames = listener.recv_multipart()
        first_id, first_delimiter, first_payload = first_frames
        second_id, second_delimiter, second_payload = second_frames
        assert first_id != second_id
        assert first_delimiter == second_delimiter == b""
        assert first_payload == second_payload
        assert msgspec.msgpack.decode(second_payload) == {
            **{key: value for key, value in done_params.items() if key != "completion_address"},
            "kind": "done",
            "status": "error" if error else "ok",
            "producer_sizes": [1, 1, 1],
            **({"error": error} if error else {}),
        }

        consumer._decode_listener_thread._handle_done_message(listener, second_frames)
        assert completion.result(timeout=2)

        request_id = done_params["request_id"]
        assert first_result.finished_recving == {request_id}
        assert first_result.failed_recving == ({request_id} if error else set())
        replay_result = consumer.get_transfer_results()
        assert not replay_result.finished_recving
        assert not replay_result.failed_recving


@pytest.mark.parametrize("request_id", ["d-request", "wrong-request"])
def test_done_accepts_only_matching_ack_without_retry(producer, done_params, monkeypatch, request_id):
    socket = Mock()
    socket.recv.return_value = msgspec.msgpack.encode({"kind": "done_ack", "request_id": request_id})
    make_socket = Mock(return_value=socket)
    monkeypatch.setattr(push_worker, "make_zmq_socket", make_socket)

    assert producer._send_done(done_params, None) == (request_id == done_params["request_id"])
    make_socket.assert_called_once()
    socket.send.assert_called_once()
    socket.close.assert_called_once_with(linger=0)


@pytest.mark.parametrize(
    ("connector_timeout", "send_elapsed", "send_timeout_ms", "recv_timeout_ms"),
    [(30.0, 0.625, 1000, 375), (0.25, 0.125, 250, 125)],
)
def test_done_shares_timeout_between_send_and_ack(
    producer, done_params, monkeypatch, connector_timeout, send_elapsed, send_timeout_ms, recv_timeout_ms
):
    monkeypatch.setattr(push_worker.envs, "VLLM_MOONCAKE_CONNECTOR_TIMEOUT", connector_timeout)
    monkeypatch.setattr(push_worker, "time", SimpleNamespace(monotonic=Mock(side_effect=[0.0, send_elapsed])))
    socket = Mock()
    socket.recv.return_value = msgspec.msgpack.encode({"kind": "done_ack", "request_id": done_params["request_id"]})
    monkeypatch.setattr(push_worker, "make_zmq_socket", Mock(return_value=socket))

    assert producer._send_done(done_params, None)
    socket.setsockopt.assert_any_call(SocketOption.SNDTIMEO, send_timeout_ms)
    socket.setsockopt.assert_any_call(SocketOption.RCVTIMEO, recv_timeout_ms)


def test_done_retries_when_send_exhausts_attempt_budget(producer, done_params, monkeypatch):
    monkeypatch.setattr(push_worker.envs, "VLLM_MOONCAKE_CONNECTOR_TIMEOUT", 30.0)
    monkeypatch.setattr(push_worker, "time", SimpleNamespace(monotonic=Mock(side_effect=[0.0, 1.0, 2.0, 2.25])))
    first, second = Mock(), Mock()
    second.recv.return_value = msgspec.msgpack.encode({"kind": "done_ack", "request_id": done_params["request_id"]})
    monkeypatch.setattr(push_worker, "make_zmq_socket", Mock(side_effect=[first, second]))

    assert producer._send_done(done_params, None)
    first.send.assert_called_once()
    first.recv.assert_not_called()
    first.close.assert_called_once_with(linger=0)
    second.send.assert_called_once()
    second.setsockopt.assert_any_call(SocketOption.RCVTIMEO, 750)


def test_done_stops_after_bounded_attempts(producer, done_params, monkeypatch):
    sockets = [Mock() for _ in range(push_worker._DONE_ACK_MAX_ATTEMPTS)]
    for socket in sockets:
        socket.recv.side_effect = Again()
    make_socket = Mock(side_effect=sockets)
    monkeypatch.setattr(push_worker, "make_zmq_socket", make_socket)

    assert not producer._send_done(done_params, None)
    assert make_socket.call_count == len(sockets)
    for socket in sockets:
        socket.send.assert_called_once()
        socket.close.assert_called_once_with(linger=0)
