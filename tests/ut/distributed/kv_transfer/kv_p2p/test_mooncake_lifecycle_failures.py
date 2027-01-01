# SPDX-License-Identifier: Apache-2.0
"""Real CPU thread coverage for Mooncake ownership and step completion."""

import contextlib
import ctypes
import threading
from concurrent.futures import ThreadPoolExecutor, TimeoutError
from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock

import msgspec
import pytest
import zmq
from vllm.v1.core.sched.scheduler import Scheduler

from tests.ut.distributed.kv_transfer.kv_p2p.mooncake_layerwise_helpers import make_facade, make_worker
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake_v1.common.protocol import LayerMetadata
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake_v1.layerwise import threads as layerwise_threads
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake_v1.layerwise.protocol import SendTask
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake_v1.layerwise.step import LayerwiseStepController


def producer(sender):
    worker, _ = make_worker(consumer=False)
    worker.kv_recv_layer_thread = None
    worker.kv_send_layer_thread = sender
    return worker


def test_runtime_receiver_fatal_reaches_worker_without_completing_pending_requests(monkeypatch):
    worker, receiver = make_worker({"pending": [[7]]})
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


def test_layerwise_recv_thread_setup_failure_records_fatal_error(monkeypatch):
    worker, receiver = make_worker()
    error = RuntimeError("zmq setup failed")
    monkeypatch.setattr(layerwise_threads, "zmq_ctx", Mock(side_effect=error))
    receiver.run()
    assert not receiver.ready_event.is_set()
    assert worker.get_thread_fatal_error() is error


def test_receiver_skips_bad_message_then_reports_fatal_ack_failure(monkeypatch):
    worker, receiver = make_worker()
    sock = Mock()
    monkeypatch.setattr(layerwise_threads, "zmq_ctx", lambda *args: contextlib.nullcontext(sock))
    done = msgspec.msgpack.encode((layerwise_threads.DONE_SENDING_MSG, "req-send", 1, "path1"))
    sock.poll.side_effect = [1, 1, RuntimeError("missed ACK")]
    sock.recv_multipart.side_effect = [[b"identity", b"", payload] for payload in (b"\xc1", done)]
    error = RuntimeError("send broke")
    sock.send_multipart.side_effect = error

    receiver.run()

    assert worker.get_thread_fatal_error() is error
    assert receiver.done_requests == {"req-send"}
    sock.send_multipart.assert_called_once_with((b"identity", b"", b"ACK"))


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
    facade = make_facade(producer(sender))
    saving = threading.Event()

    def finish_then_next_forward():
        saving.set()
        facade.wait_for_save()
        source.raw = b"NEW!"

    sender.start()
    with ThreadPoolExecutor(max_workers=1) as pool:
        try:
            assert native_entered.wait(2)
            waiter = pool.submit(finish_then_next_forward)
            assert saving.wait(1)
            if cancelled:
                # Cancellation can return a producer's blocks before its last save finishes.
                freed: list[Any] = []
                scheduler = object.__new__(Scheduler)
                scheduler.defer_block_free = False
                scheduler.kv_cache_manager = SimpleNamespace(free=freed.append)
                scheduler._free_request_blocks(request)
                assert freed == [request]
            with pytest.raises(TimeoutError):
                waiter.result(timeout=0.05)
            assert source.raw == b"OLD!"
            native_release.set()
            waiter.result(timeout=2)
        finally:
            native_release.set()
            sender.stop()
            sender.join(2)
    assert destination.raw == b"OLD!"
    assert source.raw == b"NEW!"


def test_transfer_result_poll_does_not_wait_for_sender(monkeypatch):
    sender = make_sender(monkeypatch)
    sender.send_queue.put(SendTask())
    result = producer(sender).get_transfer_results()
    assert result.finished_sending == set()
    assert sender.send_queue.unfinished_tasks == 1


def _enqueue(sender):
    controller = object.__new__(LayerwiseStepController)
    controller.kv_send_layer_thread = sender
    controller._enqueue_send_task(SendTask())


@pytest.mark.parametrize("state", ["dead", "stopped", "fatal"])
def test_save_and_full_queue_reject_unavailable_sender(monkeypatch, state):
    sender = make_sender(monkeypatch, pd_head_ratio=2)
    sender.send_queue.put(SendTask())
    if state == "stopped":
        sender.stop()
    elif state == "fatal":
        sender.fatal_error = RuntimeError("callback failed")

    message = "transfer thread failed" if state == "fatal" else "send thread stopped"
    with pytest.raises(RuntimeError, match=message):
        _enqueue(sender)
    if state == "stopped":
        sender.run()  # A drained queue must still reject both saves and new tasks.
        assert sender.send_queue.unfinished_tasks == 0
        with pytest.raises(RuntimeError, match=message):
            _enqueue(sender)
    with pytest.raises(RuntimeError, match=message):
        producer(sender).wait_for_save()


def test_layer_reuse_wait_rejects_shutdown_with_sender_still_alive(monkeypatch):
    worker = producer(SimpleNamespace(is_alive=lambda: True))
    worker._shutdown_started = True
    worker.layer_storage_slots = {0: (0,)}
    event = threading.Event()
    worker.storage_send_done_events = [event]
    # Fail instead of hanging if the waiter attempts another poll.
    monkeypatch.setattr(event, "wait", Mock(side_effect=[False]))
    with pytest.raises(RuntimeError, match="send thread stopped"):
        worker.wait_for_layer_reuse(0)
    assert not event.is_set()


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
    with pytest.raises(RuntimeError, match="transfer thread failed"):
        producer(sender).wait_for_save()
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
    entered, release = threading.Event(), threading.Event()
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
    blocked = threading.Event()
    wait = sender.send_queue.not_full.wait

    def wait_for_space(timeout=None):
        blocked.set()
        # Force the pending put to wake on the final drain, not its poll timeout.
        return wait(2 if action == "stop-and-drain" else timeout)

    monkeypatch.setattr(sender.send_queue.not_full, "wait", wait_for_space)
    with ThreadPoolExecutor(max_workers=1) as pool:
        publisher = pool.submit(_enqueue, sender)
        try:
            assert blocked.wait(1)
            if action != "progress":
                sender.stop()
            if action != "stop":
                release.set()
            if action == "progress":
                publisher.result(timeout=1)
                producer(sender).wait_for_save()
            else:
                with pytest.raises(RuntimeError, match="send thread stopped"):
                    publisher.result(timeout=1)
        finally:
            release.set()
            sender.stop()
            sender.join(2)
    assert not sender.is_alive()
    assert sender.send_queue.empty()
    assert sender.send_queue.unfinished_tasks == 0
