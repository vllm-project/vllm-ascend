# SPDX-License-Identifier: Apache-2.0
"""Real CPU thread coverage for Mooncake ownership and step completion."""

import contextlib
import ctypes
import queue
import threading
from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock

import msgspec
import pytest
import zmq
from vllm.v1.core.sched.scheduler import Scheduler

from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake_v1.common.protocol import LayerMetadata
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake_v1.layerwise import threads as layerwise_threads
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake_v1.layerwise import worker as layerwise_worker
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake_v1.layerwise.connector import MooncakeLayerwiseConnector
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake_v1.layerwise.protocol import SendTask
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake_v1.layerwise.step import LayerwiseStepController


def make_worker(sender=None, receiver=None):
    worker = object.__new__(layerwise_worker.MooncakeLayerwiseConnectorWorker)
    worker.kv_send_layer_thread = sender
    worker.kv_recv_layer_thread = receiver
    return worker


@pytest.fixture
def receiver(monkeypatch):
    monkeypatch.setattr(layerwise_threads, "get_ip", lambda: "127.0.0.1")
    return layerwise_threads.KVCacheRecvingLayerThread(
        tp_rank=0,
        side_channel_port=30000,
        tp_size=1,
        pd_head_ratio=1,
        local_engine_id="decoder",
        metadata=layerwise_threads.MooncakeAgentMetadata(te_rpc_port=30001, layer_metadata={}),
        ready_event=threading.Event(),
    )


def test_runtime_receiver_fatal_reaches_worker_without_completing_pending_requests(monkeypatch, receiver):
    context = zmq.Context()  # type: ignore[attr-defined]

    @contextlib.contextmanager
    def socket_context(*_args):
        sock = context.socket(zmq.ROUTER)  # type: ignore[attr-defined]
        sock.bind("inproc://mooncake-runtime-fatal")
        try:
            yield sock
        finally:
            sock.close(linger=0)

    monkeypatch.setattr(layerwise_threads, "zmq_ctx", socket_context)
    worker = make_worker(receiver=receiver)
    worker.vllm_config = SimpleNamespace(kv_transfer_config=SimpleNamespace(is_kv_consumer=True))
    worker.request_map = {"pending": "pending-12345678"}
    worker._recving_metadata = {"pending-12345678": SimpleNamespace(local_block_ids=[[7]])}
    worker.virtual_request = set()
    worker._invalid_block_ids = set()
    receiver.start()
    assert receiver.ready_event.wait(2)
    terminator = threading.Thread(target=context.term, daemon=True)
    terminator.start()
    receiver.join(2)
    terminator.join(2)
    assert not receiver.is_alive()
    assert not terminator.is_alive()
    assert isinstance(receiver.fatal_error, zmq.ContextTerminated)  # type: ignore[attr-defined]
    with pytest.raises(RuntimeError, match="transfer thread failed"):
        worker.get_transfer_results()
    assert worker.request_map == {"pending": "pending-12345678"}
    assert receiver.done_requests == set()


def test_layerwise_recv_thread_setup_failure_records_fatal_error(monkeypatch, receiver):
    monkeypatch.setattr(layerwise_threads, "zmq_ctx", Mock(side_effect=RuntimeError("zmq setup failed")))

    receiver.run()

    assert isinstance(receiver.fatal_error, RuntimeError)
    assert str(receiver.fatal_error) == "zmq setup failed"
    assert not receiver.ready_event.is_set()

    worker = make_worker(receiver=receiver)
    assert worker.get_thread_fatal_error() is receiver.fatal_error


@pytest.fixture
def recv_socket(monkeypatch):
    sock = Mock()
    monkeypatch.setattr(layerwise_threads, "zmq_ctx", lambda *args: contextlib.nullcontext(sock))
    return sock


def test_layerwise_recv_thread_transport_failure_is_fatal(receiver, recv_socket):
    recv_socket.poll.side_effect = RuntimeError("poll broke")

    receiver.run()

    assert isinstance(receiver.fatal_error, RuntimeError)
    assert str(receiver.fatal_error) == "poll broke"
    assert receiver.ready_event.is_set()


def test_layerwise_recv_thread_send_failure_is_fatal(receiver, recv_socket):
    encoded_done = msgspec.msgpack.encode((layerwise_threads.DONE_SENDING_MSG, "req-send", 1, "path1"))
    recv_socket.poll.side_effect = [1, RuntimeError("did not attempt to ACK the first notification")]
    recv_socket.recv_multipart.return_value = [b"identity", b"", encoded_done]
    recv_socket.send_multipart.side_effect = RuntimeError("send broke")

    receiver.run()

    assert isinstance(receiver.fatal_error, RuntimeError)
    assert str(receiver.fatal_error) == "send broke"
    assert receiver.done_requests == {"req-send"}
    recv_socket.send_multipart.assert_called_once_with((b"identity", b"", b"ACK"))


def test_layerwise_recv_thread_decode_error_is_not_fatal(receiver, recv_socket):
    def poll(timeout):
        if recv_socket.poll.call_count == 1:
            return 1
        receiver.stop()
        return 0

    recv_socket.poll.side_effect = poll
    recv_socket.recv_multipart.return_value = [b"identity", b"", b"\xc1"]

    receiver.run()

    assert receiver._stop_event.is_set()
    assert recv_socket.poll.call_count == 2
    recv_socket.recv_multipart.assert_called_once_with()
    recv_socket.send_multipart.assert_not_called()
    assert receiver.fatal_error is None


def make_sender(monkeypatch, engine=None, callback=None, *, pd_head_ratio=1):
    monkeypatch.setattr(layerwise_threads, "get_world_group", lambda: SimpleNamespace(local_rank=0))
    monkeypatch.setattr(layerwise_threads.torch.npu, "set_device", lambda device: None)
    return layerwise_threads.KVCacheSendingLayerThread(
        engine=engine,
        vllm_config=SimpleNamespace(),
        kv_cache_config=SimpleNamespace(),
        kv_cache_specs=[SimpleNamespace()],
        attn_resharding_group_idx=set(),
        total_layers=1,
        ready_event=threading.Event(),
        tp_size=1,
        tp_rank=0,
        pd_head_ratio=pd_head_ratio,
        num_head_replica=1,
        layer_metadata={},
        use_mla=False,
        use_attn_mamba_hybrid=False,
        k_buffer=None,
        v_buffer=None,
        enable_kv_quant=False,
        enable_c8_quant=False,
        resharding_stream=None,
        callback_func=callback or (lambda *args, **kwargs: None),
    )


def test_layerwise_sending_thread_run_records_fatal_error(monkeypatch):
    sender = make_sender(monkeypatch)
    sender.send_queue = Mock()
    sender.send_queue.get.side_effect = RuntimeError("queue broke")
    sender.send_queue.get_nowait.side_effect = queue.Empty
    sender._handle_request = Mock()

    with pytest.raises(RuntimeError) as excinfo:
        sender.run()

    assert str(excinfo.value) == "queue broke"
    assert sender.fatal_error is excinfo.value
    assert sender.ready_event.is_set()
    sender._handle_request.assert_not_called()


@pytest.mark.parametrize("cancelled", [False, True])
def test_wait_for_save_prevents_next_forward_overwriting_source(monkeypatch, cancelled):
    source = ctypes.create_string_buffer(b"OLD!", 4)
    destination = ctypes.create_string_buffer(4)
    native_entered, native_release = threading.Event(), threading.Event()

    class DelayedCpuEngine:
        def batch_transfer_sync_write(self, session, sources, destinations, lengths):
            native_entered.set()
            assert native_release.wait(2)
            for src, dst, size in zip(sources, destinations, lengths, strict=True):
                ctypes.memmove(dst, src, size)
            return 0

    sender = make_sender(monkeypatch, DelayedCpuEngine())
    sender.layer_metadata = {"layer0": LayerMetadata([0], [ctypes.addressof(source)], [4], [1])}
    request: Any = SimpleNamespace(
        planning_error=None,
        local_block_ids=[[0]],
        remote_block_ids=[[0]],
        remote_block_id_scale=[1],
        remote_layer_metadata={"layer0": LayerMetadata([0], [ctypes.addressof(destination)], [4], [1])},
        remote_host="decoder",
        remote_te_rpc_port=30001,
        chunk_finish=True,
    )
    task = SendTask(
        send_request={"req": request},
        layer_idx=0,
        layer_name="layer0",
        wait_event=SimpleNamespace(synchronize=lambda: None),
    )
    sender.send_queue.put(task)
    worker = make_worker(sender=sender)
    facade = object.__new__(MooncakeLayerwiseConnector)
    facade.connector_worker = worker
    returned = threading.Event()
    errors = []

    def finish_then_next_forward():
        try:
            facade.wait_for_save()
            # Both a normal finish and cancellation can release the block;
            # the next worker forward must still follow the save barrier.
            source.raw = b"NEW!"
        except Exception as error:
            errors.append(error)
        finally:
            returned.set()

    sender.start()
    assert native_entered.wait(2)
    waiter = threading.Thread(target=finish_then_next_forward, daemon=True)
    waiter.start()
    try:
        if cancelled:
            # A pure producer has no upstream consumer deferred-free fence.
            # Even if cancellation returns its blocks immediately, subsequent
            # worker execution must not overwrite them before this barrier.
            freed: list[Any] = []
            scheduler = object.__new__(Scheduler)
            scheduler.defer_block_free = False
            scheduler.kv_cache_manager = SimpleNamespace(free=freed.append)
            scheduler._free_request_blocks(request)
            assert freed == [request]
        assert not returned.wait(0.05)
        assert source.raw == b"OLD!"
    finally:
        native_release.set()
        waiter.join(2)
        sender.stop()
        sender.join(2)
    assert not errors
    assert returned.is_set()
    assert destination.raw == b"OLD!"
    assert source.raw == b"NEW!"


def test_transfer_result_poll_does_not_wait_for_sender(monkeypatch):
    sender = make_sender(monkeypatch)
    sender.send_queue.put(SendTask())
    worker = make_worker(sender=sender)
    worker.vllm_config = SimpleNamespace(kv_transfer_config=SimpleNamespace(is_kv_consumer=False))
    worker.request_map = {}
    worker.virtual_request = set()
    worker._recving_metadata = {}
    result = worker.get_transfer_results()
    assert result.finished_sending == set()
    assert sender.send_queue.unfinished_tasks == 1


def _unavailable_sender(monkeypatch, state, pd_head_ratio=1):
    sender = make_sender(monkeypatch, pd_head_ratio=pd_head_ratio)
    sender.send_queue.put(SendTask())
    if state == "stopped":
        sender.stop()
    elif state == "fatal":
        sender.fatal_error = RuntimeError("callback failed")
    return sender


def _enqueue(sender):
    controller = object.__new__(LayerwiseStepController)
    controller.kv_send_layer_thread = sender
    controller._enqueue_send_task(SendTask())


@pytest.mark.parametrize("state", ["dead", "stopped", "fatal"])
def test_save_barrier_refuses_stopped_sender(monkeypatch, state):
    sender = _unavailable_sender(monkeypatch, state)
    if state == "stopped":
        sender._drop_queued_send_tasks()
        assert sender.send_queue.unfinished_tasks == 0
    worker = make_worker(sender=sender)
    with pytest.raises(RuntimeError, match="transfer thread failed|send thread stopped"):
        worker.wait_for_save()


@pytest.mark.parametrize("state", ["dead", "stopped", "fatal"])
def test_full_send_queue_rejects_unavailable_sender(monkeypatch, state):
    sender = _unavailable_sender(monkeypatch, state, pd_head_ratio=2)
    with pytest.raises(RuntimeError, match="transfer thread failed|send thread stopped"):
        _enqueue(sender)


def test_layer_reuse_wait_rejects_shutdown_with_sender_still_alive(monkeypatch):
    worker = make_worker(sender=SimpleNamespace(is_alive=lambda: True))
    worker._shutdown_started = True
    worker.layer_storage_slots = {0: (0,)}
    event = threading.Event()
    worker.storage_send_done_events = [event]
    # Fail instead of hanging if the waiter attempts another poll.
    monkeypatch.setattr(event, "wait", Mock(side_effect=[False]))
    with pytest.raises(RuntimeError, match="send thread stopped"):
        worker.wait_for_layer_reuse(0)
    assert not event.is_set()


def test_empty_send_queue_rejects_publication_after_stop(monkeypatch):
    sender = make_sender(monkeypatch)
    sender.stop()
    sender.run()
    with pytest.raises(RuntimeError, match="send thread stopped"):
        _enqueue(sender)
    assert sender.send_queue.empty()
    assert sender.send_queue.unfinished_tasks == 0


def test_callback_error_reaches_save_barrier(monkeypatch):
    error = RuntimeError("completion callback failed")
    sender = make_sender(monkeypatch, callback=Mock(side_effect=error))
    sender.layer_metadata = {"layer0": LayerMetadata([0], [1000], [16], [1])}
    monkeypatch.setattr(sender, "_transfer_kv_cache", lambda task: None)
    request: Any = SimpleNamespace(chunk_finish=True)
    task = SendTask(send_request={"req": request}, layer_name="layer0")
    sender.send_queue.put(task)
    sender.send_queue.put(SendTask())
    # Exercise run directly: pytest should not mask a real unhandled thread warning.
    with pytest.raises(RuntimeError, match="completion callback failed"):
        sender.run()
    worker = make_worker(sender=sender)
    with pytest.raises(RuntimeError, match="transfer thread failed"):
        worker.wait_for_save()
    assert sender.send_queue.empty()
    assert sender.send_queue.unfinished_tasks == 0
    with pytest.raises(RuntimeError, match="send thread stopped"):
        sender.send_queue.put_nowait(SendTask())


def test_send_device_initialization_error_is_fatal(monkeypatch):
    sender = make_sender(monkeypatch)
    error = RuntimeError("device setup failed")
    monkeypatch.setattr(layerwise_threads.torch.npu, "set_device", Mock(side_effect=error))
    with pytest.raises(RuntimeError, match="device setup failed"):
        sender.run()
    assert sender.fatal_error is error


@pytest.mark.parametrize("action", ["progress", "stop", "stop-and-drain"])
def test_full_queue_wait_observes_sender_progress_or_stop(monkeypatch, action):
    entered, release, published = threading.Event(), threading.Event(), threading.Event()
    sender = make_sender(monkeypatch, pd_head_ratio=2)
    sender.send_queue.put(SendTask())

    def handle_request(task):
        entered.set()
        assert release.wait(2)
        sender.send_queue.task_done()

    monkeypatch.setattr(sender, "_handle_request", handle_request)
    sender.start()
    assert entered.wait(2)
    sender.send_queue.put(SendTask())
    errors = []

    def publish():
        try:
            _enqueue(sender)
        except RuntimeError as error:
            errors.append(error)
        finally:
            published.set()

    blocked = threading.Event()
    wait = sender.send_queue.not_full.wait

    def wait_for_space(timeout=None):
        blocked.set()
        # Force the pending put to wake on the final drain, not its poll timeout.
        return wait(2 if action == "stop-and-drain" else timeout)

    monkeypatch.setattr(sender.send_queue.not_full, "wait", wait_for_space)
    publisher = threading.Thread(target=publish, daemon=True)
    publisher.start()
    try:
        assert blocked.wait(1)
        if action != "progress":
            sender.stop()
        if action != "stop":
            release.set()
        assert published.wait(1)
        if action != "progress":
            assert len(errors) == 1
            assert "send thread stopped" in str(errors[0])
        else:
            assert errors == []
            make_worker(sender=sender).wait_for_save()
    finally:
        release.set()
        sender.stop()
        publisher.join(2)
        sender.join(2)
    assert not publisher.is_alive()
    assert not sender.is_alive()
    assert sender.send_queue.empty()
    assert sender.send_queue.unfinished_tasks == 0
