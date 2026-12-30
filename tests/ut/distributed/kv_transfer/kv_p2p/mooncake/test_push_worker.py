# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
"""P discovery and D completion with real sockets and mocked NPU registration."""

import time
from types import SimpleNamespace
from unittest.mock import MagicMock

import msgspec
import numpy as np
import pytest
import torch
from vllm.v1.core.single_type_kv_cache_manager import CircularBufferManager
from zmq.constants import SocketOption, SocketType
from zmq.error import Again
from zmq.sugar.context import Context

from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake import push_worker
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake.base_worker import MooncakeBaseConnectorWorker
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake.metadata import (
    GET_PREFILL_WORKER_MSG,
    MooncakeConnectorMetadata,
)

from .helpers import (
    make_circular_spec,
    make_full_spec,
    make_group,
    make_metadata_groups,
    make_pp_metadata,
    make_transfer_metadata,
)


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
                msgspec.msgpack.encode((GET_PREFILL_WORKER_MSG, 123)),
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

    # Retry after the port is free, then register again after a clean shutdown.
    for _ in range(2):
        try:
            worker.register_kv_caches({})
            metadata = worker.get_handshake_metadata()
            with Context() as ctx, ctx.socket(SocketType.REQ) as sock:
                sock.setsockopt(SocketOption.LINGER, 0)
                sock.setsockopt(SocketOption.RCVTIMEO, 2000)
                sock.connect(f"tcp://{metadata.local_ip}:{metadata.handshake_port}")
                sock.send(msgspec.msgpack.encode((GET_PREFILL_WORKER_MSG, "p")))
                assert msgspec.msgpack.decode(sock.recv())["generation"] == metadata.prefill_generation
        finally:
            worker.shutdown()
        assert worker.get_handshake_metadata() is None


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
        # Window confirmations belong to individual requests, not the entire batch.
        meta.add_new_push_req("w0", ([5, 6],), 32, {"num_computed_tokens": 0, "retained_window_start": 0})
        meta.add_new_push_req("w12", ([7, 8],), 32, {"num_computed_tokens": 0, "retained_window_start": 12})
        message.pop("request_id")
        message.pop("status")
        message.update(
            kind="done_batch",
            requests=[
                {"request_id": "d-request", "status": "ok"},
                {"request_id": "other", "status": "error", "error": "WRITE failed"},
                {"request_id": "w0", "status": "ok", "retained_window_start": 0},
                {"request_id": "w12", "status": "ok", "retained_window_start": 12},
            ],
        )
        expected.update(("other", "w0", "w12"))
        expected_failed.add("other")
        reply = {"kind": "done_batch_ack", "request_ids": ["d-request", "other", "w0", "w12"]}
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


@pytest.mark.parametrize("confirmed", [None, 0, 12])
def test_retained_window_receive_requires_producer_confirmation(worker, confirmed):
    meta = MooncakeConnectorMetadata()
    meta.add_new_push_req("d-request", ([1, 2],), 32, {"num_computed_tokens": 0, "retained_window_start": 0})
    worker.start_load_kv(meta)
    send(worker, completion(retained_window_start=confirmed))
    result = finish(worker)
    assert result.finished_recving == {"d-request"}
    assert result.failed_recving == (set() if confirmed == 0 else {"d-request"})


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


def test_push_build_attention_transfer_arrays_coalesces_packed_components() -> None:
    lens = [512, 512, 32, 32]
    stride = sum(lens)
    offsets = [0, 512, 1024, 1056]
    shapes: list[tuple[int, ...]] = [(2, 16, 16), (2, 16, 16), (2, 16, 1), (2, 2, 8)]
    worker = push_worker.MooncakePushConnectorWorker.__new__(push_worker.MooncakePushConnectorWorker)
    worker.transfer_metadata = SimpleNamespace(
        group_indices=[0],
        kv_caches_base_addr=[[10000 + off for off in offsets]],
        block_strides=[[stride] * 4],
        block_lens=[lens],
        block_shapes=[shapes],
    )
    pp = SimpleNamespace(
        block_strides=[[stride] * 4],
        block_lens=[lens],
        block_shapes=[shapes],
    )
    remote_worker = SimpleNamespace(kv_caches_base_addr=[[20000 + off for off in offsets]])
    req = push_worker.LayerTransferRequest(
        "d-req",
        np.array([1, 2], dtype=np.uint64),
        np.array([4, 5], dtype=np.uint64),
        0,
        32,
    )
    spec = make_full_spec(block_size=16, num_kv_heads=2)
    worker.kv_cache_config = SimpleNamespace(kv_cache_groups=[make_group(spec)])

    remote_meta = make_metadata_groups()

    # All 2 heads transferred: 4 packed components merge into 1 span and coalesce 2 contiguous blocks.
    equal_batch = push_worker.LayerTransferBatch(
        layer_name="layer.0",
        remote_rank=(0, 0, 0),
        remote_metadata=remote_meta,
        requests=(req,),
        event=None,
        partition=(0, 0, 2),
    )
    src, dst, lengths = worker._build_attention_transfer_arrays(equal_batch, 0, 0, pp, remote_worker, spec)
    assert src.tolist() == [10000 + stride]
    assert dst.tolist() == [20000 + 4 * stride]
    assert lengths.tolist() == [2 * stride]

    # Whole-block specs (MLA / circular) keep their existing per-entry path untouched.
    whole_batch = push_worker.LayerTransferBatch(
        layer_name="layer.0",
        remote_rank=(0, 0, 0),
        remote_metadata=remote_meta,
        requests=(req,),
        event=None,
        partition=(0, 0, 1),
    )
    circular_spec = make_circular_spec(block_size=16)
    worker.kv_cache_config.kv_cache_groups = [make_group(circular_spec, CircularBufferManager.config())]
    src_w, dst_w, lengths_w = worker._build_attention_transfer_arrays(
        whole_batch, 0, 0, pp, remote_worker, circular_spec
    )
    assert len(lengths_w) == 8
    assert lengths_w.tolist() == [512, 512, 512, 512, 32, 32, 32, 32]
    assert src_w[0] == 10000 + stride
    assert dst_w[0] == 20000 + 4 * stride

    # Unequal-TP (1 of 2 heads): must stay per-component and slice head 1 only.
    worker.kv_cache_config.kv_cache_groups = [make_group(spec)]
    unequal_batch = push_worker.LayerTransferBatch(
        layer_name="layer.0",
        remote_rank=(0, 0, 0),
        remote_metadata=remote_meta,
        requests=(req,),
        event=None,
        partition=(1, 1, 1),
    )
    src_u, dst_u, lengths_u = worker._build_attention_transfer_arrays(unequal_batch, 0, 0, pp, remote_worker, spec)
    assert len(lengths_u) == 8
    assert lengths_u.tolist() == [256, 256, 256, 256, 16, 16, 16, 16]
    assert src_u[0] == 10000 + 256 + stride
    assert dst_u[0] == 20000 + 256 + 4 * stride


def test_push_unequal_tp_p_tp4_to_d_tp2_packed_components() -> None:
    # 4 total KV heads: P TP4 (1 head/rank) -> D TP2 rank 0 (2 heads/rank).
    # P rank 0 gets partition (0, 0, 1): both offsets are 0, yet D holds 2 heads so all
    # 4 packed components must stay separate and P ranks 0 and 1 must write disjoint,
    # exact head slices into D rank 0.
    p_lens = [256, 256, 16, 16]
    d_lens = [512, 512, 32, 32]
    p_stride = sum(p_lens)
    d_stride = sum(d_lens)
    p_offsets = [0, 256, 512, 528]
    d_offsets = [0, 512, 1024, 1056]
    p_shapes: list[tuple[int, ...]] = [(1, 16, 16), (1, 16, 16), (1, 16, 1), (1, 2, 8)]
    d_shapes: list[tuple[int, ...]] = [(2, 16, 16), (2, 16, 16), (2, 16, 1), (2, 2, 8)]

    d_raw = torch.full((4 * d_stride,), 255, dtype=torch.uint8)
    p0_raw = torch.arange(2 * p_stride, dtype=torch.int64).remainder(251).to(torch.uint8)
    p1_raw = (torch.arange(2 * p_stride, dtype=torch.int64) + 73).remainder(251).to(torch.uint8)
    d_base = d_raw.data_ptr()
    p0_base = p0_raw.data_ptr()
    p1_base = p1_raw.data_ptr()

    d_pp = make_pp_metadata(
        layer_names=["layer.0"],
        block_strides=[[d_stride] * 4],
        block_lens=[d_lens],
        block_shapes=[d_shapes],
        tp_base_addrs={0: [[d_base + off for off in d_offsets]]},
    )
    remote_meta = make_metadata_groups(engine_id="engine-d", tp_size=2, pp_metadata=d_pp)
    d_worker = d_pp.metadata_by_pcp_rank[0].metadata_by_tp_rank[0]
    spec = make_full_spec(block_size=16, num_kv_heads=1)
    req = push_worker.LayerTransferRequest(
        "d-req",
        np.array([0, 1], dtype=np.uint64),
        np.array([2, 3], dtype=np.uint64),
        0,
        32,
    )

    def make_p_worker(tp_rank: int, base_addr: int) -> push_worker.MooncakePushConnectorWorker:
        worker = push_worker.MooncakePushConnectorWorker.__new__(push_worker.MooncakePushConnectorWorker)
        worker.tp_size = 4
        worker.tp_rank = tp_rank
        worker.pcp_size = 1
        worker.pcp_rank = 0
        worker.dcp_size = 1
        worker.dcp_rank = 0
        worker._layer_indices = {"layer.0": 0}
        worker.layer_name_to_spec_index = {"layer.0": 0}
        worker.kv_cache_specs = [spec]
        worker.kv_cache_config = SimpleNamespace(kv_cache_groups=[make_group(spec)])
        worker.transfer_metadata = SimpleNamespace(
            group_indices=[0],
            kv_caches_base_addr=[[base_addr + off for off in p_offsets]],
            block_strides=[[p_stride] * 4],
            block_lens=[p_lens],
            block_shapes=[p_shapes],
        )
        return worker

    assert make_p_worker(2, p0_base)._compute_transfer_partition("layer.0", remote_meta, (0, 0, 0)) is None
    assert make_p_worker(3, p0_base)._compute_transfer_partition("layer.0", remote_meta, (0, 0, 0)) is None

    written_intervals: list[tuple[int, int]] = []
    for p_rank, p_raw, p_base, expected_partition in (
        (0, p0_raw, p0_base, (0, 0, 1)),
        (1, p1_raw, p1_base, (0, 1, 1)),
    ):
        worker = make_p_worker(p_rank, p_base)
        partition = worker._compute_transfer_partition("layer.0", remote_meta, (0, 0, 0))
        assert partition == expected_partition
        batch = push_worker.LayerTransferBatch(
            layer_name="layer.0",
            remote_rank=(0, 0, 0),
            remote_metadata=remote_meta,
            requests=(req,),
            event=None,
            partition=partition,
        )
        src, dst, lengths = worker._build_attention_transfer_arrays(batch, 0, 0, d_pp, d_worker, spec)
        assert lengths.tolist() == [256, 256, 256, 256, 16, 16, 16, 16]
        expected_src = [p_base + p_blk * p_stride + p_off for p_off in p_offsets for p_blk in (0, 1)]
        expected_dst = [
            d_base + d_blk * d_stride + d_off + p_rank * p_len
            for d_off, p_len in zip(d_offsets, p_lens)
            for d_blk in (2, 3)
        ]
        assert src.tolist() == expected_src
        assert dst.tolist() == expected_dst
        for src_addr, dst_addr, length in zip(src.tolist(), dst.tolist(), lengths.tolist()):
            s_off = src_addr - p_base
            d_off = dst_addr - d_base
            written_intervals.append((d_off, d_off + length))
            d_raw[d_off : d_off + length].copy_(p_raw[s_off : s_off + length])

    written_intervals.sort()
    assert len(written_intervals) == 16
    assert written_intervals[0][0] == 2 * d_stride
    assert written_intervals[-1][1] == 4 * d_stride
    assert all(
        prev_end == next_start for (_, prev_end), (next_start, _) in zip(written_intervals, written_intervals[1:])
    )

    expected = torch.full((4 * d_stride,), 255, dtype=torch.uint8)
    for p_blk, d_blk in ((0, 2), (1, 3)):
        for d_off, p_off, p_len in zip(d_offsets, p_offsets, p_lens):
            expected[d_blk * d_stride + d_off : d_blk * d_stride + d_off + p_len].copy_(
                p0_raw[p_blk * p_stride + p_off : p_blk * p_stride + p_off + p_len]
            )
            expected[d_blk * d_stride + d_off + p_len : d_blk * d_stride + d_off + 2 * p_len].copy_(
                p1_raw[p_blk * p_stride + p_off : p_blk * p_stride + p_off + p_len]
            )
    torch.testing.assert_close(d_raw, expected, atol=0, rtol=0)
