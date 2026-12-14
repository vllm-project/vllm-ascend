# SPDX-License-Identifier: Apache-2.0
"""Real CPU thread coverage for Mooncake ownership and step completion."""

import contextlib
import ctypes
import threading
from types import SimpleNamespace
from typing import Any, cast
from unittest.mock import Mock, call

import pytest
import zmq
from vllm.v1.core.sched.scheduler import Scheduler

from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake_v1.base import worker as base_worker
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake_v1.common.protocol import LayerMetadata
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake_v1.layerwise import threads as layerwise_threads
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake_v1.layerwise import worker as layerwise_worker
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake_v1.layerwise.connector import MooncakeLayerwiseConnector
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake_v1.layerwise.protocol import SendTask
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake_v1.layerwise.step import LayerwiseStepController
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake_v1.pull import worker as pull_worker
from vllm_ascend.distributed.kv_transfer.utils.mooncake_transfer_engine import GlobalTE


def make_worker(sender=None, receiver=None):
    worker = object.__new__(layerwise_worker.MooncakeLayerwiseConnectorWorker)
    worker.kv_send_layer_thread = sender
    worker.kv_recv_layer_thread = receiver
    return worker


@pytest.mark.parametrize("worker_module", [pull_worker, layerwise_worker])
def test_partial_registration_failure_keeps_regions_for_worker_retry(worker_module, monkeypatch):
    engine = SimpleNamespace(
        register_memory=lambda ptr, size: -1 if ptr == 0x3000 else 0,
        unregister_memory=Mock(side_effect=[-1, 0]),
    )
    global_engine = GlobalTE()
    global_engine.transfer_engine = engine
    worker_class = (
        pull_worker.MooncakeConnectorWorker
        if worker_module is pull_worker
        else layerwise_worker.MooncakeLayerwiseConnectorWorker
    )
    # Construct only the lifecycle state shared by these two concrete workers.
    worker = cast(Any, worker_class.__new__(worker_class))
    worker._registered_kv_buffers = []
    worker._registered_engine_buffers = []
    worker.engine = engine
    monkeypatch.setattr(base_worker, "global_te", global_engine)
    monkeypatch.setattr(worker_module, "global_te", global_engine)

    with pytest.raises(RuntimeError, match="registration failed"):
        worker._claim_kv_buffer_registration(SimpleNamespace(ptrs=[0x2000, 0x3000], lengths=[16, 16]))
    assert worker._registered_kv_buffers == [(0x2000, 16)]
    worker._rollback_registration()
    worker._rollback_registration()
    assert worker._registered_kv_buffers == []
    assert global_engine.registered_buffers == []
    assert engine.unregister_memory.call_args_list == [call(0x2000), call(0x2000)]


def test_runtime_receiver_fatal_reaches_worker_without_completing_pending_requests(monkeypatch):
    context = zmq.Context()  # type: ignore[attr-defined]

    @contextlib.contextmanager
    def socket_context(*_args):
        sock = context.socket(zmq.ROUTER)  # type: ignore[attr-defined]
        sock.bind("inproc://mooncake-runtime-fatal")
        try:
            yield sock
        finally:
            sock.close(linger=0)

    monkeypatch.setattr(layerwise_threads, "get_ip", lambda: "127.0.0.1")
    monkeypatch.setattr(layerwise_threads, "zmq_ctx", socket_context)
    receiver = layerwise_threads.KVCacheRecvingLayerThread(
        0,
        30000,
        1,
        1,
        "decoder",
        layerwise_threads.MooncakeAgentMetadata(te_rpc_port=30001, layer_metadata={}),
        threading.Event(),
    )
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
    request = cast(
        Any,
        SimpleNamespace(
            planning_error=None,
            local_block_ids=[[0]],
            remote_block_ids=[[0]],
            remote_block_id_scale=[1],
            remote_layer_metadata={"layer0": LayerMetadata([0], [ctypes.addressof(destination)], [4], [1])},
            remote_host="decoder",
            remote_te_rpc_port=30001,
            chunk_finish=True,
        ),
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


def test_pull_result_reports_background_fatal_before_consuming_completions():
    worker = object.__new__(pull_worker.MooncakeConnectorWorker)
    error = RuntimeError("pull listener failed")
    worker.kv_send_thread = cast(Any, SimpleNamespace(fatal_error=error))
    worker.kv_recv_thread = None
    with pytest.raises(RuntimeError, match="transfer thread failed") as raised:
        worker.get_transfer_results()
    assert raised.value.__cause__ is error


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


@pytest.mark.parametrize("state", ["dead", "stopped", "fatal"])
def test_full_send_queue_rejects_unavailable_sender(monkeypatch, state):
    sender = _unavailable_sender(monkeypatch, state, pd_head_ratio=2)
    with pytest.raises(RuntimeError, match="transfer thread failed|send thread stopped"):
        _enqueue(sender)


def test_callback_error_reaches_save_barrier(monkeypatch):
    error = RuntimeError("completion callback failed")
    sender = make_sender(monkeypatch, callback=Mock(side_effect=error))
    sender.layer_metadata = {"layer0": LayerMetadata([0], [1000], [16], [1])}
    monkeypatch.setattr(sender, "_transfer_kv_cache", lambda task: None)
    request = cast(Any, SimpleNamespace(chunk_finish=True))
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
