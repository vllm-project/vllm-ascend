# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import threading
from types import SimpleNamespace
from unittest.mock import Mock, patch

import tests.ut.distributed.ascend_store._mock_deps  # noqa: F401, E402

# isort: split
import pytest

from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store import attention_fence
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.ascend_store_connector import AscendStoreConnector
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.layerwise import load_completion
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.layerwise import pool_worker as layerwise_worker
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.layerwise.kv_transfer import (
    KVCacheStoreLayerRecvingThread,
)
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.layerwise.metadata import LayerBatchReqMeta, LayerLoadTask
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.layerwise.pool_worker import LayerwiseKVPoolWorker


def make_receiver():
    return KVCacheStoreLayerRecvingThread(
        Mock(),
        SimpleNamespace(group_block_len=[[64]]),
        16,
        0,
        1,
        64,
        threading.Event(),
        None,
        [],
        [],
        3,
        group_builders=[Mock()],
    )


def test_compute_wait_precedes_ack_without_host_synchronization(monkeypatch):
    calls = []
    done = Mock()
    done.wait.side_effect = lambda stream: calls.append(("wait", stream))
    load_gate = Mock()
    load_gate.record.side_effect = lambda stream: calls.append(("gate", stream))
    monkeypatch.setattr(load_completion.torch.npu, "current_stream", lambda: "compute")
    completion = load_completion.LayerLoadCompletion(done, "load", load_gate)

    completion.wait()
    completion.wait()
    completion.record()

    assert calls == [("wait", "compute"), ("gate", "compute")]
    done.record.assert_called_once_with("load")
    done.synchronize.assert_not_called()
    load_gate.wait.assert_not_called()
    assert completion.load_gate is load_gate
    assert not hasattr(completion, "consumed")


def test_receiver_waits_for_consumption_before_reusing_signal():
    receiver = make_receiver()
    order = []
    shared_done = Mock()
    tasks = []
    for layer in range(2):
        completion = Mock()
        completion.done = shared_done
        completion.record.side_effect = lambda layer=layer: order.append(("record", layer))
        load_gate = Mock()
        load_gate.wait.side_effect = lambda layer=layer, **_kwargs: order.append(("gate", layer)) or True
        completion.load_gate = load_gate
        tasks.append(LayerLoadTask((), [], layer, load_gate=load_gate, completion=completion))
    receiver._copy_gva_layers = Mock(side_effect=lambda task: order.append(("get", task.layer_id)) or True)
    for task in tasks:
        receiver.request_queue.put(task)
    for _ in tasks:
        receiver._handle_request(receiver.request_queue.get())

    assert order == [("get", 0), ("record", 0), ("gate", 0), ("get", 1), ("record", 1), ("gate", 1)]
    assert receiver.request_queue.unfinished_tasks == 0


@pytest.mark.parametrize("operation", ["wait", "acknowledgement"])
def test_consumer_event_failure_terminates_worker_without_retry(monkeypatch, operation):
    done = Mock()
    load_gate = Mock()
    failing_call = done.wait if operation == "wait" else load_gate.record
    failing_call.side_effect = RuntimeError("injected consumer Event failure")
    monkeypatch.setattr(load_completion.torch.npu, "current_stream", lambda: "compute")
    completion = load_completion.LayerLoadCompletion(done, "load", load_gate)

    with (
        patch.object(load_completion.os, "_exit", side_effect=SystemExit(1)) as terminate,
        pytest.raises(SystemExit) as error,
    ):
        completion.wait()

    assert error.value.code == 1
    terminate.assert_called_once_with(1)
    done.wait.assert_called_once_with("compute")
    done.record.assert_not_called()
    if operation == "wait":
        load_gate.record.assert_not_called()


@pytest.mark.parametrize("operation", ["record", "acknowledgement"])
def test_receiver_event_failure_terminates_instead_of_leaving_a_dead_consumer(operation):
    receiver = make_receiver()
    receiver._copy_gva_layers = Mock(return_value=True)
    completions = []
    for layer in range(2):
        completion = Mock()
        load_gate = Mock()
        load_gate.wait.return_value = True
        completions.append(completion)
        receiver.add_request(LayerLoadTask((), [], layer, load_gate=load_gate, completion=completion))
        if layer == 0:
            failing_call = completion.record if operation == "record" else load_gate.wait
            failing_call.side_effect = RuntimeError("injected producer Event failure")

    with (
        patch.object(load_completion.os, "_exit", side_effect=SystemExit(1)) as terminate,
        pytest.raises(SystemExit) as error,
    ):
        receiver.run()

    assert error.value.code == 1
    terminate.assert_called_once_with(1)
    receiver._copy_gva_layers.assert_called_once()
    completions[0].record.assert_called_once()
    # Do not fabricate another record on an Event whose state is unknown.
    completions[1].record.assert_not_called()
    assert receiver._async_load_error is None


@pytest.mark.parametrize("get_error", [False, True])
def test_shutdown_consumes_prefetch_before_stopping_and_closes_after_get_error(get_error):
    receiver = make_receiver()
    first_get = threading.Event()
    receiver._copy_gva_layers = Mock(side_effect=lambda _task: first_get.set() or True)
    if get_error:
        receiver._async_load_error = RuntimeError("deferred GET failure")
    worker = LayerwiseKVPoolWorker.__new__(LayerwiseKVPoolWorker)
    worker.__dict__.update(
        _closed=False,
        kv_recv_thread=receiver,
        kv_send_thread=None,
        _layer_load_completions={},
        _step_load_keys={"leased-key"},
        m_store=Mock(),
    )
    worker.m_store.batch_remove_lease.return_value = 0
    # Neither prefetched layer reaches its forward hook. Shutdown must submit
    # their waits/acknowledgements while the receiver can still record signals.
    for layer in range(2):
        gate = threading.Event()
        completion = Mock()
        completion.wait.side_effect = gate.set
        worker._layer_load_completions[layer] = completion
        receiver.add_request(LayerLoadTask((), [], layer, load_gate=gate, completion=completion))
    original_stop = receiver.stop

    def checked_stop():
        assert receiver.request_queue.unfinished_tasks == 0
        for completion in worker._layer_load_completions.values():
            completion.record.assert_called_once()
        original_stop()

    errors = []
    finished = threading.Event()

    def shutdown():
        try:
            worker.shutdown()
        except BaseException as error:
            errors.append(error)
        finally:
            finished.set()

    receiver.start()
    shutdown_thread = threading.Thread(target=shutdown, daemon=True)
    try:
        assert first_get.wait(timeout=5)
        with patch.object(receiver, "stop", side_effect=checked_stop):
            shutdown_thread.start()
            assert finished.wait(timeout=5), "shutdown did not finish pending load consumers"
        shutdown_thread.join(timeout=5)
        assert len(errors) == int(get_error)
        if get_error:
            assert isinstance(errors[0], RuntimeError)
            assert "asynchronous GET failed" in str(errors[0])
        assert worker._closed
        assert not receiver.is_alive()
        assert receiver.request_queue.unfinished_tasks == 0
        assert not worker._step_load_keys
        worker.m_store.batch_remove_lease.assert_called_once_with(["leased-key"])
        worker.m_store.close.assert_called_once()
        worker.shutdown()
        worker.m_store.close.assert_called_once()
    finally:
        # Keep a failed regression bounded, including the old discard-on-stop
        # implementation. These are host-only stand-ins for NPU gate events.
        for completion in worker._layer_load_completions.values():
            completion.wait()
        original_stop()
        receiver.join(timeout=5)


@pytest.mark.parametrize("asynchronous", [False, True])
def test_load_gate_orders_before_legacy_get_and_after_async_get(asynchronous):
    receiver = make_receiver()
    receiver.layer_load_finished_events = None if asynchronous else [threading.Event() for _ in range(3)]
    receiver.group_builders[0].build.return_value = LayerBatchReqMeta(req_ids=[], layer_id=0)
    order = []
    receiver._batch_copy = Mock(side_effect=lambda *_args: order.append("get") or 0)
    receiver._wait_for_event = Mock(side_effect=lambda _gate: order.append("gate") or True)
    completion = Mock() if asynchronous else None
    if completion is not None:
        completion.record.side_effect = lambda: order.append("record")
    transfer = SimpleNamespace(shared_block_data=None, group_id=0, block_ranges=[], use_key_major_ranges=False)
    task = LayerLoadTask((), [transfer], 0, load_gate=Mock(), completion=completion)
    receiver.request_queue.put(task)

    receiver._handle_request(receiver.request_queue.get())

    assert order == (["get", "record", "gate"] if asynchronous else ["gate", "get"])
    assert receiver.request_queue.unfinished_tasks == 0


@pytest.mark.parametrize("failure", [False, RuntimeError("GET failed")])
def test_failed_get_releases_consumer_and_preserves_error(failure):
    receiver = make_receiver()
    completion = Mock()
    load_gate = Mock()
    load_gate.wait.return_value = True
    request = SimpleNamespace(req_id="failed", can_save=True, block_ids_by_group=[[1, 2]])
    block_range = SimpleNamespace(request=request, start_block=0, end_block=2, partial_block_index=None)
    transfer = SimpleNamespace(group_id=0, block_ranges=[block_range])
    task = LayerLoadTask((), [transfer], 0, load_gate=load_gate, completion=completion)
    receiver._copy_gva_layers = Mock(return_value=False)
    if failure:
        receiver._copy_gva_layers.side_effect = failure
    receiver.request_queue.put(task)
    receiver._handle_request(receiver.request_queue.get())

    completion.record.assert_called_once()
    load_gate.wait.assert_called_once()
    assert receiver.load_disabled.is_set()
    assert receiver.save_disabled.is_set()
    assert receiver._invalid_block_ids == {1, 2}
    assert request.can_save is False
    assert receiver.request_queue.unfinished_tasks == 0
    # Expected GET errors retain the scheduler's block-recompute policy;
    # unexpected exceptions are raised at the model-output boundary.
    if failure:
        with pytest.raises(RuntimeError, match="asynchronous GET failed"):
            receiver.raise_if_async_load_failed()
    else:
        receiver.raise_if_async_load_failed()


def test_prefetched_layers_have_independent_signals_and_acknowledgements():
    worker = LayerwiseKVPoolWorker.__new__(LayerwiseKVPoolWorker)
    worker.current_layer = 0
    worker.next_layer_to_submit = 0
    worker.num_layers = 3
    worker.num_prefetch_layers = 2
    worker.layer_load_tasks = [[Mock()] for _ in range(3)]
    worker.prefetch_layer_map = {}
    worker.has_shared_kv = False
    worker._load_done_events = [Mock() for _ in range(3)]
    worker._load_done_stream = Mock()
    worker._layer_load_completions = {}
    worker.kv_recv_thread = Mock()

    worker._submit_ready_layer_loads()

    submitted = [call.args[0] for call in worker.kv_recv_thread.add_request.call_args_list]
    assert [task.layer_id for task in submitted] == [0, 1, 2]
    assert all(task.completion.done is worker._load_done_events[task.layer_id] for task in submitted)
    assert len({id(task.load_gate) for task in submitted}) == 3
    assert all(task.completion.load_gate is task.load_gate for task in submitted)


def test_shared_sources_submit_only_registered_layers_with_device_completions():
    worker = LayerwiseKVPoolWorker.__new__(LayerwiseKVPoolWorker)
    worker.__dict__.update(
        current_layer=0,
        next_layer_to_submit=0,
        num_layers=5,
        has_shared_kv=True,
        use_layerwise_transfer=True,
        hf_config=SimpleNamespace(kv_source_layer_ids=[10, 12, 14]),
        _global_to_local_layer={10: 0, 11: 1, 12: 2, 13: 3, 14: 4},
        layer_load_tasks=[[], [], [Mock()], [], [Mock()]],
        prefetch_layer_map={},
        _load_done_events=[Mock() for _ in range(5)],
        _load_done_stream=Mock(),
        _layer_load_completions={},
        kv_recv_thread=Mock(),
        _data_plane=SimpleNamespace(_retain_running_prefix=False),
    )

    worker._submit_ready_layer_loads()
    worker.current_layer = 2
    worker._submit_ready_layer_loads()

    submitted = [call.args[0] for call in worker.kv_recv_thread.add_request.call_args_list]
    assert [task.layer_id for task in submitted] == [2, 4]
    assert all(task.completion.done is worker._load_done_events[task.layer_id] for task in submitted)
    assert len({id(task.load_gate) for task in submitted}) == 2


@pytest.mark.parametrize("reuse", [False, True])
def test_worker_layer_hook_only_submits_device_wait(reuse):
    worker = LayerwiseKVPoolWorker.__new__(LayerwiseKVPoolWorker)
    worker.pp_size = 1
    worker.num_layers = 1
    worker.current_layer = 0
    worker.use_block_key_layerwise = False
    worker.use_kvpp = False
    worker.layerwise_offload = reuse
    worker._check_hybrid_load_errors = Mock()
    worker.layer_load_tasks = [[Mock()]]
    worker.prefetch_layer_map = {}
    worker.layer_load_finished_events = None
    worker._load_done_events = [Mock()]
    completion = Mock()
    worker._layer_load_completions = {0: completion}
    worker.kv_recv_thread = Mock()
    worker.external_slot_release_waiter = None

    with patch.object(worker, "_submit_ready_layer_loads"):
        worker.wait_for_layer_load()

    completion.wait.assert_called_once()


def test_layer_hooks_rebind_prefetched_gates_without_duplicate_events(monkeypatch):
    worker = LayerwiseKVPoolWorker.__new__(LayerwiseKVPoolWorker)
    worker.__dict__.update(
        pp_size=1,
        num_layers=3,
        current_layer=0,
        next_layer_to_submit=0,
        num_prefetch_layers=2,
        use_block_key_layerwise=False,
        use_kvpp=False,
        has_shared_kv=False,
        layer_load_tasks=[[Mock()] for _ in range(3)],
        prefetch_layer_map={},
        layer_load_finished_events=None,
        _load_done_events=[Mock() for _ in range(3)],
        _load_done_stream=Mock(),
        _layer_load_completions={},
        kv_recv_thread=Mock(),
        external_slot_release_waiter=None,
    )
    events = []

    def make_event():
        event = Mock()
        events.append(event)
        return event

    monkeypatch.setattr(attention_fence.torch.npu, "Event", make_event)
    monkeypatch.setattr(attention_fence.torch.npu, "current_stream", lambda: "compute")
    monkeypatch.setattr(layerwise_worker, "get_attention_load_gate", attention_fence.get_attention_load_gate)
    monkeypatch.setattr(layerwise_worker, "reset_attention_load_gate", attention_fence.reset_attention_load_gate)

    for layer in range(3):
        worker.current_layer = layer
        worker.wait_for_layer_load()
        completion = worker._layer_load_completions[layer]
        assert attention_fence.get_attention_load_gate() is completion.load_gate
        attention_fence.record_attention_load_kv()
        assert len(events) == layer + 1
        events[layer].record.assert_called_once_with("compute")

    submitted = [call.args[0] for call in worker.kv_recv_thread.add_request.call_args_list]
    assert all(task.load_gate is worker._layer_load_completions[task.layer_id].load_gate for task in submitted)
    assert sum(event.wait.call_count for event in worker._load_done_events) == 3


def test_step_fence_consumes_prefetch_without_layer_hook():
    worker = LayerwiseKVPoolWorker.__new__(LayerwiseKVPoolWorker)
    receiver = make_receiver()
    receiver._async_load_error = RuntimeError("backend failed")
    worker.kv_recv_thread = receiver
    worker._layer_load_completions = {0: Mock(), 1: Mock()}

    with pytest.raises(RuntimeError, match="asynchronous GET failed"):
        worker._finish_npu_layer_loads()

    for completion in worker._layer_load_completions.values():
        completion.wait.assert_called_once()


@pytest.mark.parametrize("reuse", [False, True])
@pytest.mark.parametrize("shared_source", [False, True])
def test_npu_wait_startup_does_not_allocate_layer_host_events(reuse, shared_source):
    worker = SimpleNamespace(
        use_layerwise_transfer=True,
        use_block_key_layerwise=False,
        layerwise_offload=reuse,
        has_shared_kv=shared_source,
        m_store=Mock(),
        layer_load_tasks=[[], []],
        layer_save_tasks=[[], []],
        num_layers=2,
        _transfer_threads_started=False,
        _can_use_npu_load_wait=lambda: True,
        _build_group_layer_builders=lambda: [Mock()],
        kv_role="kv_consumer",
        save_decode_cache=False,
        kv_send_thread=None,
        token_database=Mock(),
        block_size=16,
        tp_rank=0,
        dcp_size=1,
        page_size_bytes=64,
        external_slot_release_waiter=None,
        _invalid_block_ids=set(),
        _invalid_block_ids_lock=threading.Lock(),
        _layer_load_aborted=threading.Event(),
        _load_session_lock=threading.Lock(),
        _save_disabled=threading.Event(),
    )
    module = "vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.layerwise.pool_worker"

    def ready_receiver(*args, **kwargs):
        assert args[7] is None  # no per-layer threading.Event array
        assert kwargs["abort_on_load_failure"] is (reuse or shared_source)
        args[6].set()
        return Mock()

    with patch(f"{module}.KVCacheStoreLayerRecvingThread", side_effect=ready_receiver):
        LayerwiseKVPoolWorker._start_kv_transfer_threads(worker)

    assert worker.layer_load_finished_events is None
    assert len(worker._load_done_events) == worker.num_layers
    assert worker._load_done_stream is not None


@pytest.mark.parametrize(
    "override",
    [
        {},
        {"use_layerwise_transfer": False},
        {"use_hybrid": True},
        {"use_hybrid": True, "use_mamba": True},
        {"use_kvpp": True},
        {"num_kv_cache_groups": 2},
        {"_recurrent_layers": {0}},
        {"dflash_draft_layer_names": {"draft"}},
        {"_dspark_draft_layer_names": {"draft"}},
        {"vllm_config": SimpleNamespace(model_config=SimpleNamespace(enforce_eager=False))},
    ],
)
@pytest.mark.parametrize("reuse", [False, True])
def test_npu_wait_only_enabled_for_supported_dense_gva(override, reuse):
    worker = LayerwiseKVPoolWorker.__new__(LayerwiseKVPoolWorker)
    worker.__dict__.update(
        use_layerwise_transfer=True,
        num_kv_cache_groups=1,
        use_hybrid=False,
        use_mamba=False,
        layerwise_offload=reuse,
        has_shared_kv=False,
        use_kvpp=False,
        _recurrent_layers=set(),
        dflash_draft_layer_names=set(),
        _dspark_draft_layer_names=set(),
        vllm_config=SimpleNamespace(model_config=SimpleNamespace(enforce_eager=True)),
    )
    worker.__dict__.update(override)
    assert worker._can_use_npu_load_wait() == (not override)


@pytest.mark.parametrize("failure", [False, RuntimeError("GET failed")])
def test_reuse_get_failure_terminates_before_releasing_compute(failure):
    receiver = make_receiver()
    receiver.abort_on_load_failure = True
    receiver._copy_gva_layers = Mock(return_value=False)
    if failure:
        receiver._copy_gva_layers.side_effect = failure
    completion, gate = Mock(), Mock()
    task = LayerLoadTask((0,), [], 1, load_gate=gate, completion=completion)
    receiver.request_queue.put(task)

    with (
        patch.object(load_completion.os, "_exit", side_effect=SystemExit(1)) as terminate,
        pytest.raises(SystemExit),
    ):
        receiver._handle_request(receiver.request_queue.get())

    terminate.assert_called_once_with(1)
    completion.record.assert_not_called()
    gate.wait.assert_not_called()
    assert receiver._load_abort_event.is_set()
    assert receiver.load_disabled.is_set()
    assert receiver.save_disabled.is_set()
    assert receiver.request_queue.unfinished_tasks == 0


def test_reuse_put_failure_terminates_before_get_or_completion():
    receiver = make_receiver()
    receiver.abort_on_load_failure = True
    receiver.layer_save_finished_events = [threading.Event()]
    receiver.layer_save_finished_events[0].set()
    receiver.save_disabled.set()
    receiver.sync_save_events = [Mock()]
    receiver._batch_copy = Mock()
    completion, gate = Mock(), Mock()
    receiver.add_request(LayerLoadTask((0,), [], 1, load_gate=gate, completion=completion))

    with (
        patch.object(load_completion.os, "_exit", side_effect=SystemExit(1)) as terminate,
        pytest.raises(SystemExit),
    ):
        receiver._handle_request(receiver.request_queue.get())

    terminate.assert_called_once_with(1)
    receiver.sync_save_events[0].synchronize.assert_not_called()
    receiver._batch_copy.assert_not_called()
    completion.record.assert_not_called()


@pytest.mark.parametrize("failure_flag", ["save_disabled", "load_disabled", "_load_abort_event"])
def test_reuse_rechecks_failure_after_get_before_signaling(failure_flag):
    receiver = make_receiver()
    receiver.abort_on_load_failure = True
    receiver._copy_gva_layers = Mock(side_effect=lambda _task: getattr(receiver, failure_flag).set() or True)
    completion = Mock()
    receiver.add_request(LayerLoadTask((), [], 0, load_gate=Mock(), completion=completion))

    with (
        patch.object(load_completion.os, "_exit", side_effect=SystemExit(1)),
        pytest.raises(SystemExit),
    ):
        receiver._handle_request(receiver.request_queue.get())

    completion.record.assert_not_called()


def test_reuse_receiver_waits_for_save_and_layer_end_before_signaling():
    receiver = make_receiver()
    receiver.abort_on_load_failure = True
    saved = threading.Event()
    waiting_for_save = threading.Event()
    loaded = threading.Event()
    receiver.layer_save_finished_events = [saved]
    receiver.sync_save_events = [Mock()]
    order = []
    receiver.sync_save_events[0].synchronize.side_effect = lambda: order.append("layer_end")
    completion, gate = Mock(), Mock()
    gate.wait.return_value = True

    def record():
        order.append("load_done")
        loaded.set()

    completion.record.side_effect = record
    original_wait = receiver._wait_for_event

    def wait(event, failure_checker=None):
        if event is saved:
            waiting_for_save.set()
        return original_wait(event, failure_checker)

    receiver._wait_for_event = wait
    # Even an empty GET must wait for the prior owner before releasing writes
    # to a reused slot. The model thread only enqueues the task and may advance.
    receiver.add_request(LayerLoadTask((0,), [], 1, load_gate=gate, completion=completion))
    receiver.start()
    try:
        assert waiting_for_save.wait(timeout=5)
        assert not loaded.is_set()
        saved.set()
        assert loaded.wait(timeout=5)
        assert order == ["layer_end", "load_done"]
    finally:
        saved.set()
        receiver.stop()
        receiver.join(timeout=5)
    assert not receiver.is_alive()
    assert receiver.request_queue.unfinished_tasks == 0


@pytest.mark.parametrize("current_layer", [0, 1, 3])
def test_reuse_forward_must_finish_before_draining_device_waits(current_layer):
    worker = LayerwiseKVPoolWorker.__new__(LayerwiseKVPoolWorker)
    worker.layerwise_offload = True
    worker.use_block_key_layerwise = False
    worker.pp_size = 1
    worker.num_layers = 3
    worker.current_layer = current_layer
    worker._layer_load_completions = {0: Mock()}

    with patch.object(load_completion.os, "_exit", side_effect=SystemExit(1)) as terminate:
        if current_layer < worker.num_layers:
            with pytest.raises(SystemExit):
                worker._finish_npu_layer_loads()
            terminate.assert_called_once_with(1)
            worker._layer_load_completions[0].wait.assert_not_called()
        else:
            worker._check_npu_reuse_forward_complete()
            terminate.assert_not_called()


def test_reuse_layer_hook_failure_terminates_instead_of_teardown():
    worker = LayerwiseKVPoolWorker.__new__(LayerwiseKVPoolWorker)
    worker.__dict__.update(
        use_block_key_layerwise=False,
        pp_size=1,
        num_layers=1,
        current_layer=0,
        layerwise_offload=True,
        layer_load_finished_events=None,
        _load_done_events=[Mock()],
        _layer_load_completions={},
        kv_recv_thread=Mock(),
    )
    worker.kv_recv_thread.raise_if_failed.side_effect = RuntimeError("sender failed")

    with (
        patch.object(load_completion.os, "_exit", side_effect=SystemExit(1)) as terminate,
        pytest.raises(SystemExit),
    ):
        worker.wait_for_layer_load()

    terminate.assert_called_once_with(1)


def test_reuse_save_hook_failure_terminates_before_leaving_unsent_sources():
    worker = LayerwiseKVPoolWorker.__new__(LayerwiseKVPoolWorker)
    worker.__dict__.update(
        use_block_key_layerwise=False,
        pp_size=1,
        num_layers=2,
        current_layer=0,
        layerwise_offload=True,
        _load_done_events=[Mock(), Mock()],
    )
    worker._submit_layer_save = Mock(side_effect=RuntimeError("sender failed"))

    with (
        patch.object(load_completion.os, "_exit", side_effect=SystemExit(1)) as terminate,
        pytest.raises(SystemExit),
    ):
        worker.save_kv_layer(Mock())

    terminate.assert_called_once_with(1)
    assert worker.current_layer == 0


@pytest.mark.parametrize("hook", ["finish_forward", "wait_for_save"])
def test_connector_finalization_rejects_interrupted_reuse_forward(hook):
    worker = LayerwiseKVPoolWorker.__new__(LayerwiseKVPoolWorker)
    worker.__dict__.update(
        layerwise_offload=True,
        use_block_key_layerwise=False,
        pp_size=1,
        num_layers=3,
        current_layer=1,
        _layer_load_completions={0: Mock()},
    )
    connector = AscendStoreConnector.__new__(AscendStoreConnector)
    connector.use_layerwise = True
    connector.can_put = True
    connector.connector_worker = worker
    connector.has_connector_metadata = lambda: True

    with (
        patch.object(load_completion.os, "_exit", side_effect=SystemExit(1)) as terminate,
        pytest.raises(SystemExit),
    ):
        getattr(connector, hook)()

    terminate.assert_called_once_with(1)
