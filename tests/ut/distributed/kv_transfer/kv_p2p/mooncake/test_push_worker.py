# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
"""P discovery and D completion with real sockets and mocked NPU registration."""

import time
from types import SimpleNamespace
from unittest.mock import MagicMock

import msgspec
import pytest
from zmq.constants import SocketOption, SocketType
from zmq.error import Again
from zmq.sugar.context import Context

from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake import push_worker
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake.base_worker import MooncakeBaseConnectorWorker
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake.metadata import (
    GET_PREFILL_WORKER_MSG,
    MooncakeConnectorMetadata,
)

from .helpers import make_transfer_metadata


@pytest.mark.parametrize("options,expected", [({}, 64), ({"transfer_max_workers": 32}, 32)])
def test_push_executor_uses_configured_max_workers(monkeypatch, options, expected):
    worker = push_worker.MooncakePushConnectorWorker.__new__(push_worker.MooncakePushConnectorWorker)
    worker._transfer_partition_cache = {}
    worker.kv_transfer_config = SimpleNamespace(is_kv_producer=True, get_from_extra_config=options.get)
    worker.vllm_config = SimpleNamespace(
        kv_transfer_config=worker.kv_transfer_config,
        compilation_config=SimpleNamespace(static_forward_context={}),
        model_config=SimpleNamespace(hf_text_config=SimpleNamespace(model_type="llama")),
    )
    worker.ascend_config = SimpleNamespace(kvpp_config=SimpleNamespace(size=1))
    worker.transfer_metadata = SimpleNamespace(
        layer_names=["model.layers.0.attn"], kv_caches_base_addr=[], block_shapes=[], block_strides=[], block_lens=[]
    )
    monkeypatch.setattr(MooncakeBaseConnectorWorker, "register_kv_caches", lambda *args: None)
    monkeypatch.setattr(push_worker.torch.npu, "current_device", lambda: 0)
    monkeypatch.setattr(push_worker, "Context", MagicMock())
    executor = MagicMock()
    monkeypatch.setattr(push_worker, "ThreadPoolExecutor", executor)
    worker.register_kv_caches({})
    executor.assert_called_once_with(
        max_workers=expected,
        initializer=push_worker.torch.npu.set_device,
        initargs=(0,),
        thread_name_prefix="MooncakePushSending",
    )
    assert worker._sender_executor is executor.return_value


@pytest.fixture
def producer(monkeypatch):
    def create(enabled):
        options = {"use_layerwise_bootstrap": enabled}
        config = SimpleNamespace(
            kv_transfer_config=SimpleNamespace(is_kv_producer=True, get_from_extra_config=options.get),
            compilation_config=SimpleNamespace(static_forward_context={}),
            model_config=SimpleNamespace(hf_text_config=SimpleNamespace(model_type="llama")),
        )

        def initialize(self, *args):
            self.vllm_config = config
            self.kv_transfer_config = config.kv_transfer_config
            self.engine_id = "p"
            self.pp_rank, self.pcp_rank, self.tp_rank = 1, 0, 2
            self.side_channel_host = "127.0.0.1"
            self.handshake_port = 0
            self.xfer_handshake_metadata = None

        monkeypatch.setattr(MooncakeBaseConnectorWorker, "__init__", initialize)
        return push_worker.MooncakePushConnectorWorker(config, "p", None)

    def register(self, *args):
        self.transfer_metadata = make_transfer_metadata(
            engine_id="p", local_ip=self.side_channel_host, handshake_port=self.handshake_port
        )
        self.xfer_handshake_metadata = self.transfer_metadata

    monkeypatch.setattr(MooncakeBaseConnectorWorker, "register_kv_caches", register)
    monkeypatch.setattr(push_worker.torch.npu, "current_device", lambda: 0)
    return create


def test_prefill_probe_returns_current_registration_without_accepting_done(producer):
    worker = producer(True)
    try:
        worker.register_kv_caches({})
        metadata = worker.get_handshake_metadata()
        assert metadata.prefill_generation
        assert metadata.handshake_port > 0
        listener = worker._prefill_listener_thread
        with Context() as ctx, ctx.socket(SocketType.REQ) as sock:
            sock.setsockopt(SocketOption.LINGER, 0)
            sock.setsockopt(SocketOption.RCVTIMEO, 2000)
            sock.connect(f"tcp://{metadata.local_ip}:{metadata.handshake_port}")
            for payload in (
                b"\xc1",
                msgspec.msgpack.encode((GET_PREFILL_WORKER_MSG, "other")),
                msgspec.msgpack.encode(completion()),
            ):
                sock.send(payload)
                assert msgspec.msgpack.decode(sock.recv())["kind"] == "error"

            def query():
                sock.send(msgspec.msgpack.encode((GET_PREFILL_WORKER_MSG, "p")))
                return msgspec.msgpack.decode(sock.recv())

            assert query() == {"engine_id": "p", "rank": [1, 0, 2], "generation": metadata.prefill_generation}
            worker.register_kv_caches({})
            updated = worker.get_handshake_metadata()
            assert updated.handshake_port == metadata.handshake_port
            assert updated.prefill_generation != metadata.prefill_generation
            assert query()["generation"] == updated.prefill_generation
            assert worker._result_queue.empty()
    finally:
        worker.shutdown()
    assert not listener.is_alive()


@pytest.mark.parametrize("stage", ["registration", "layer_setup"])
def test_failed_prefill_reregistration_withdraws_old_worker(producer, monkeypatch, stage):
    worker = producer(True)
    try:
        worker.register_kv_caches({})
        previous = worker.get_handshake_metadata()
        with Context() as ctx, ctx.socket(SocketType.REQ) as sock:
            sock.setsockopt(SocketOption.LINGER, 0)
            sock.setsockopt(SocketOption.RCVTIMEO, 2000)
            sock.connect(worker._prefill_listener_thread.address)

            def fail(*args):
                assert worker.get_handshake_metadata() is None
                sock.send(msgspec.msgpack.encode((GET_PREFILL_WORKER_MSG, "p")))
                assert msgspec.msgpack.decode(sock.recv())["kind"] == "error"
                raise RuntimeError("cannot replace KV")

            with monkeypatch.context() as patch:
                if stage == "registration":
                    patch.setattr(MooncakeBaseConnectorWorker, "register_kv_caches", fail)
                else:
                    patch.setattr(worker, "_register_composite_layer_aliases", fail)
                with pytest.raises(RuntimeError, match="cannot replace KV"):
                    worker.register_kv_caches({})
            assert worker.get_handshake_metadata() is None
            sock.send(msgspec.msgpack.encode((GET_PREFILL_WORKER_MSG, "p")))
            assert msgspec.msgpack.decode(sock.recv())["kind"] == "error"
            worker.register_kv_caches({})
            updated = worker.get_handshake_metadata()
            assert updated.prefill_generation and updated.prefill_generation != previous.prefill_generation
    finally:
        worker.shutdown()


def test_prefill_probe_is_opt_in_and_bind_failure_is_not_advertised(producer):
    worker = producer(False)
    try:
        worker.register_kv_caches({})
        assert worker._prefill_listener_thread is None
        assert worker.get_handshake_metadata().prefill_generation == ""
    finally:
        worker.shutdown()

    with Context() as ctx, ctx.socket(SocketType.ROUTER) as occupied:
        worker = producer(True)
        worker.handshake_port = occupied.bind_to_random_port("tcp://127.0.0.1")
        with pytest.raises(RuntimeError, match="failed to start"):
            worker.register_kv_caches({})
        assert worker.get_handshake_metadata() is None
        assert worker._sender_executor is None


@pytest.fixture(params=[1, 2])
def worker(monkeypatch, request):
    def initialize(self, *args):
        self.vllm_config = SimpleNamespace(speculative_config=None)
        self.engine_id = "d"
        self.pp_rank = self.pcp_rank = self.tp_rank = 0
        self.num_blocks = 100
        self.side_channel_host = "127.0.0.1"
        self.handshake_port = 0
        self.kv_transfer_config = SimpleNamespace(is_kv_producer=False)

    monkeypatch.setattr(MooncakeBaseConnectorWorker, "__init__", initialize)
    monkeypatch.setattr(MooncakeBaseConnectorWorker, "register_kv_caches", lambda *args: None)
    obj = push_worker.MooncakePushConnectorWorker(
        SimpleNamespace(
            parallel_config=SimpleNamespace(
                decode_context_parallel_size=request.param, prefill_context_parallel_size=1, tensor_parallel_size=2
            ),
            kv_transfer_config=SimpleNamespace(is_kv_producer=False),
        ),
        "d",
        None,
    )
    obj.register_kv_caches({})
    yield obj
    obj.shutdown()
    assert not obj._decode_listener_thread.is_alive()


def metadata():
    result = MooncakeConnectorMetadata()
    result.add_new_push_req("d-request", ([1, 2],), 32, {"num_computed_tokens": 0})
    return result


def completion(**changes):
    return dict(
        kind="done",
        request_id="d-request",
        producer_engine_id="p",
        producer_rank=[0, 0, 0],
        producer_sizes=[1, 1, 1],
        consumer_engine_id="d",
        consumer_rank=[0, 0, 0],
        status="ok",
        **changes,
    )


def send(worker, message):
    with Context() as ctx, ctx.socket(SocketType.REQ) as sock:
        sock.setsockopt(SocketOption.LINGER, 0)
        sock.setsockopt(SocketOption.RCVTIMEO, 2000)
        sock.connect(worker._decode_listener_thread.address)
        sock.send(msgspec.msgpack.encode(message))
        reply = msgspec.msgpack.decode(sock.recv())
    # ACK precedes result publication; wait before inspecting main-thread state.
    deadline = time.monotonic() + 3
    while worker._result_queue.empty() and time.monotonic() < deadline:
        time.sleep(0.001)
    return reply


def finish(worker):
    deadline = time.monotonic() + 3
    while time.monotonic() < deadline:
        result = worker.get_transfer_results()
        if result.finished_recving:
            return result
        time.sleep(0.005)
    pytest.fail("No terminal receive result")


@pytest.mark.parametrize("early", [False, True])
@pytest.mark.parametrize("batched", [False, True])
def test_completion_before_or_after_allocation_and_duplicates(worker, early, batched):
    meta = metadata()
    message = completion()
    expected = {"d-request"}
    expected_failed = set()
    reply: dict[str, object] = {"kind": "done_ack", "request_id": "d-request"}
    if batched:
        meta.add_new_push_req("other", ([3, 4],), 32, {"num_computed_tokens": 0})
        message.pop("request_id")
        message.pop("status")
        message.update(
            kind="done_batch",
            requests=[
                {"request_id": "d-request", "status": "ok"},
                {"request_id": "other", "status": "error", "error": "WRITE failed"},
            ],
        )
        expected.add("other")
        expected_failed.add("other")
        reply = {"kind": "done_batch_ack", "request_ids": ["d-request", "other"]}
    if not early:
        worker.start_load_kv(meta)
    assert send(worker, message) == reply
    if early:
        assert not worker.get_transfer_results().finished_recving
        worker.start_load_kv(meta)
    worker.start_load_kv(meta)
    result = finish(worker)
    assert result.finished_recving == expected
    assert result.failed_recving == expected_failed
    send(worker, message)
    worker.start_load_kv(meta)
    assert not worker.get_transfer_results().finished_recving

    failed = MooncakeConnectorMetadata()
    failed.push_failed_requests = {"d-request": False, "no-external-kv": True}
    worker.start_load_kv(failed)
    result = worker.get_transfer_results()
    assert not result.finished_recving
    assert not result.failed_recving
    assert not worker._reqs_recv_state


def test_all_sources_required_and_error_is_reported(worker):
    worker.start_load_kv(metadata())
    first = dict(completion(), producer_sizes=[1, 1, 2], status="error")
    send(worker, first)
    send(worker, first)
    assert not worker.get_transfer_results().finished_recving
    send(worker, dict(first, producer_rank=[0, 0, 1], status="ok"))
    result = finish(worker)
    assert result.finished_recving == result.failed_recving == {"d-request"}


@pytest.mark.parametrize("failure", ["write", "timeout", "dispatch_timeout"])
def test_receive_failure_finishes_request_and_keeps_service_running(worker, failure):
    worker.start_load_kv(metadata())
    if failure == "write":
        send(worker, dict(completion(), status="error", error="P WRITE failed"))
    else:
        if failure == "dispatch_timeout":
            meta = MooncakeConnectorMetadata()
            meta.push_failed_requests = {"d-request": False}
            worker.start_load_kv(meta)
        worker._reqs_recv_state["d-request"].start_time -= push_worker.envs.VLLM_MOONCAKE_ABORT_REQUEST_TIMEOUT + 1
    result = worker.get_transfer_results()
    assert result.finished_recving == result.failed_recving == {"d-request"}
    assert not worker._reqs_recv_state
    assert not worker.get_transfer_results().failed_recving
    assert not worker._stop_event.is_set()

    next_meta = MooncakeConnectorMetadata()
    next_meta.add_new_push_req("next", ([3, 4],), 32, {"num_computed_tokens": 0})
    worker.start_load_kv(next_meta)
    send(worker, dict(completion(), request_id="next"))
    result = finish(worker)
    assert result.finished_recving == {"next"}
    assert not result.failed_recving

    # A late DONE must not reopen a request already retired by timeout.
    send(worker, completion())
    result = worker.get_transfer_results()
    assert not result.finished_recving
    assert not result.failed_recving
    assert "d-request" not in worker._reqs_recv_state


@pytest.mark.parametrize("early", [False, True])
def test_failed_done_is_not_lost_when_same_source_reports_success(worker, early):
    if not early:
        worker.start_load_kv(metadata())
    send(worker, dict(completion(), status="error"))
    send(worker, completion())
    if early:
        assert not worker.get_transfer_results().finished_recving
        worker.start_load_kv(metadata())
    result = finish(worker)
    assert result.finished_recving == result.failed_recving == {"d-request"}


@pytest.mark.parametrize(
    "frames",
    [
        [b"\xc1"],
        [b"\x91" * 10000 + b"\xc0"],
        [msgspec.msgpack.encode({"kind": "done"})],
        [b"extra", b"payload"],
        [msgspec.msgpack.encode(dict(completion(), kind="done_batch", requests=[]))],
        [
            msgspec.msgpack.encode(
                dict(
                    completion(),
                    kind="done_batch",
                    requests=[
                        {"request_id": "d-request", "status": "ok"},
                        {"request_id": "other", "status": "invalid"},
                    ],
                )
            )
        ],
    ],
    ids=[
        "malformed-msgpack",
        "decoder-recursion",
        "missing-fields",
        "multipart-payload",
        "empty-batch",
        "invalid-batch-entry",
    ],
)
def test_invalid_done_does_not_stop_listener_or_finish_request(worker, frames):
    worker.start_load_kv(metadata())
    with Context() as ctx, ctx.socket(SocketType.REQ) as sock:
        sock.setsockopt(SocketOption.LINGER, 0)
        sock.setsockopt(SocketOption.RCVTIMEO, 2000)
        sock.connect(worker._decode_listener_thread.address)
        sock.send_multipart(frames)
        reply = msgspec.msgpack.decode(sock.recv())
        assert reply["kind"] == "error"
        assert worker._decode_listener_thread.is_alive()
        assert worker._decode_listener_thread.error is None
        result = worker.get_transfer_results()
        assert not result.finished_recving
        assert not result.failed_recving
        # Use the same connection to verify the listener continues serving.
        sock.send(msgspec.msgpack.encode(completion()))
        assert msgspec.msgpack.decode(sock.recv()) == {"kind": "done_ack", "request_id": "d-request"}
    result = finish(worker)
    assert result.finished_recving == {"d-request"}
    assert not result.failed_recving


def test_done_ack_send_error_reports_request_failure(worker):
    worker.start_load_kv(metadata())

    def fail_send(frames):
        raise Again()

    worker._decode_listener_thread._handle_message(
        SimpleNamespace(send_multipart=fail_send), [b"producer", b"", msgspec.msgpack.encode(completion())]
    )
    result = finish(worker)
    assert result.finished_recving == result.failed_recving == {"d-request"}


def test_push_thread_start_failure_is_reported_and_stopped(worker, monkeypatch):
    def fail(*args, **kwargs):
        raise OSError("Cannot initialize control transport")

    monkeypatch.setattr(push_worker, "zmq_ctx", fail)
    thread = push_worker.MooncakeDecodeListenerThread(worker)
    with pytest.raises(RuntimeError, match="failed to start"):
        thread.start()
    assert isinstance(thread.error, OSError)
    assert not thread.is_alive()
    thread.shutdown()


@pytest.mark.parametrize("same_step", [False, True])
def test_unstarted_metaserver_failure_finishes_receive_without_done(worker, same_step):
    meta = metadata()
    if not same_step:
        worker.start_load_kv(meta)
        meta = MooncakeConnectorMetadata()
    meta.push_failed_requests = {"d-request": True}
    worker.start_load_kv(meta)
    result = worker.get_transfer_results()
    assert result.finished_recving == result.failed_recving == {"d-request"}
    assert not worker._reqs_recv_state
    worker.start_load_kv(meta)
    assert not worker.get_transfer_results().finished_recving


@pytest.mark.parametrize("done_queued", [False, True])
def test_uncertain_metaserver_failure_waits_for_all_writes(worker, done_queued):
    worker.start_load_kv(metadata())
    first = dict(completion(), producer_sizes=[1, 1, 2])
    if done_queued:
        send(worker, first)
    failed = MooncakeConnectorMetadata()
    failed.push_failed_requests = {"d-request": False}
    worker.start_load_kv(failed)
    assert not worker.get_transfer_results().finished_recving
    assert "d-request" in worker._reqs_recv_state
    if not done_queued:
        send(worker, first)
    send(worker, dict(first, producer_rank=[0, 0, 1]))
    result = finish(worker)
    assert result.finished_recving == result.failed_recving == {"d-request"}
