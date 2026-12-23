# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import threading
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

import tests.ut.distributed.ascend_store._mock_deps  # noqa: F401, E402

# isort: split
import pytest

from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.ascend_store_connector import AscendStoreConnector
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.layerwise import kv_transfer as layerwise_kv_transfer
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.layerwise import load_completion
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.layerwise import pool_worker as layerwise_worker
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.layerwise.kv_transfer import (
    KVCacheStoreLayerRecvingThread,
)
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.layerwise.metadata import (
    LayerBatchReqMeta,
    LayerLoadTask,
    LayerRangeReqMeta,
    LayerTransferTask,
    SharedBlockData,
)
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


def make_completions(num_layers):
    producer_stream = Mock()
    return {layer: load_completion.LayerLoadCompletion(Mock(), producer_stream) for layer in range(num_layers)}


@pytest.mark.parametrize(
    "enabled,layer,recurrent,tasks,can_put",
    [
        (True, 1, False, True, True),
        (False, 1, False, True, True),
        (True, 0, False, True, True),
        (True, 1, True, True, True),
        (True, 1, False, False, True),
        (True, 1, False, True, False),
    ],
)
def test_early_tail_save_is_armed_only_for_eligible_layers(enabled, layer, recurrent, tasks, can_put):
    worker = LayerwiseKVPoolWorker.__new__(LayerwiseKVPoolWorker)
    worker.__dict__.update(
        pp_size=1,
        num_layers=2,
        current_layer=layer,
        _enable_early_tail_save=enabled,
        _early_tail_save_layer=None,
        can_put=can_put,
        kv_role="kv_producer",
        use_kvpp=False,
        use_block_key_layerwise=False,
        layerwise_offload=False,
        _recurrent_layers={layer} if recurrent else set(),
        layer_save_tasks=[[], [Mock()] if tasks else []],
        layer_load_tasks=[[], []],
        prefetch_layer_map={},
        _layer_load_completions=make_completions(2),
        kv_recv_thread=Mock(),
        external_slot_release_waiter=None,
        _submit_ready_layer_loads=Mock(),
        _submit_layer_save=Mock(),
    )
    worker.wait_for_layer_load()
    worker._submit_layer_save.assert_not_called()
    worker.submit_early_tail_save()
    worker.submit_early_tail_save()
    expected = enabled and layer == 1 and not recurrent and tasks and can_put
    assert worker._submit_layer_save.call_count == int(expected)
    if expected:
        worker._submit_layer_save.assert_called_once_with(layer)


def test_early_tail_save_ignores_stale_layer():
    worker = LayerwiseKVPoolWorker.__new__(LayerwiseKVPoolWorker)
    worker._early_tail_save_layer = 1
    worker.current_layer = 2
    worker._submit_layer_save = Mock()
    worker.submit_early_tail_save()
    worker._submit_layer_save.assert_not_called()


def test_early_tail_save_and_layer_end_submit_only_once():
    worker = LayerwiseKVPoolWorker.__new__(LayerwiseKVPoolWorker)
    worker.__dict__.update(
        pp_size=1,
        num_layers=1,
        current_layer=0,
        _early_tail_save_layer=0,
        _attention_saved_layers=set(),
        sync_save_events=[Mock()],
        layer_save_finished_events=[threading.Event()],
        layer_save_tasks=[[SimpleNamespace(block_ranges=[])]],
        kv_send_thread=Mock(),
        block_key_hybrid=False,
        use_block_key_layerwise=False,
        layerwise_offload=False,
    )
    worker.submit_early_tail_save()
    worker.save_kv_layer(Mock())
    worker.sync_save_events[0].record.assert_called_once_with()
    worker.kv_send_thread.add_request.assert_called_once()
    assert worker.current_layer == 1


def test_completion_reuses_event_and_rearms_consumption_for_each_step():
    done = Mock()
    completion = load_completion.LayerLoadCompletion(done, Mock())
    completion.wait()
    done.wait.assert_not_called()

    for step in range(3):
        completion.prepare()
        completion.wait()
        completion.record()
        completion.wait()
        assert completion.done is done
        assert done.wait.call_count == step + 1
        assert done.record.call_count == step + 1
        completion.mark_consumed()
        completion.reset()
        assert not completion.submitted
        assert completion.consumer_stream is None
        completion.wait()
        assert done.wait.call_count == step + 1


def test_completion_rejects_duplicate_submission_and_unconsumed_reset():
    completion = load_completion.LayerLoadCompletion(Mock(), Mock())
    completion.prepare()

    with pytest.raises(RuntimeError, match="already submitted"):
        completion.prepare()
    with pytest.raises(RuntimeError, match="unconsumed"):
        completion.reset()

    assert completion.submitted
    completion.wait()
    completion.record()
    with pytest.raises(RuntimeError, match="unconsumed"):
        completion.reset()
    completion.mark_consumed()
    completion.reset()


def test_reused_external_event_alternates_ready_and_pending_gets(monkeypatch):
    done = Mock()
    completion = load_completion.LayerLoadCompletion(done, "load")
    monkeypatch.setattr(load_completion.torch.npu, "current_stream", lambda: "compute")
    for ready in (True, False, False, True, False):
        completion.prepare()
        if ready:
            completion.record()
        completion.wait()
        if not ready:
            completion.record()
        with pytest.raises(RuntimeError, match="one record"):
            completion.record()
        assert completion.wait() == "compute"
        completion.reset_device_event("compute")
        if ready:
            assert not done.mock_calls
        else:
            done.wait.assert_called_once_with("compute")
            done.record.assert_called_once_with("load")
            done.reset.assert_called_once_with("compute")
        completion.mark_consumed()
        completion.reset()
        done.reset_mock()


def test_step_fence_skips_registered_but_unsubmitted_layers():
    worker = LayerwiseKVPoolWorker.__new__(LayerwiseKVPoolWorker)
    worker._layer_load_completions = make_completions(3)
    worker.layerwise_offload = True
    worker._check_npu_reuse_forward_complete()
    worker._finish_npu_layer_loads()

    for completion in worker._layer_load_completions.values():
        completion.done.wait.assert_not_called()


def test_step_fence_deduplicates_equal_streams_without_hashing(monkeypatch):
    class ConsumerStream:
        def __init__(self):
            self.record_event = Mock()
            self.synchronize = Mock()

        def __eq__(self, other):
            return isinstance(other, ConsumerStream)

        def __hash__(self):
            raise AssertionError("Consumer streams must not be hashed")

    worker = LayerwiseKVPoolWorker.__new__(LayerwiseKVPoolWorker)
    worker.kv_recv_thread = make_receiver()
    worker._layer_load_completions = make_completions(2)
    first, second = ConsumerStream(), ConsumerStream()
    monkeypatch.setattr(load_completion.torch.npu, "current_stream", Mock(side_effect=[first, second]))
    monkeypatch.setattr(layerwise_worker, "abort_npu_load_protocol", pytest.fail)
    for completion in worker._layer_load_completions.values():
        completion.prepare()
        completion.wait()
        completion.record()

    worker._finish_npu_layer_loads()

    first.record_event.assert_called_once_with()
    first.record_event.return_value.synchronize.assert_called_once_with()
    second.record_event.assert_not_called()
    first.synchronize.assert_called_once_with()
    second.synchronize.assert_not_called()
    for completion in worker._layer_load_completions.values():
        completion.done.reset.assert_called_once()


def test_step_fence_waits_for_each_consumer_stream_before_reuse(monkeypatch):
    worker = LayerwiseKVPoolWorker.__new__(LayerwiseKVPoolWorker)
    receiver = make_receiver()
    worker.kv_recv_thread = receiver
    receiver.request_queue.put(object())
    worker.layerwise_offload = False
    worker.use_block_key_layerwise = False
    worker._layer_load_completions = make_completions(3)
    compute_stream_a, compute_stream_b, prefetch_stream = (Mock() for _ in range(3))
    current_stream = Mock(side_effect=[compute_stream_a, compute_stream_b, prefetch_stream])
    monkeypatch.setattr(load_completion.torch.npu, "current_stream", current_stream)
    for completion in worker._layer_load_completions.values():
        completion.prepare()
    worker._layer_load_completions[0].wait()
    worker._layer_load_completions[1].wait()

    release = threading.Event()
    fence_started = threading.Event()
    fences_recorded = threading.Event()
    recorded_streams = []
    synchronized_streams = []

    def record_event(stream):
        recorded_streams.append(stream)
        if len(recorded_streams) == 3:
            fences_recorded.set()

        def synchronize():
            fence_started.set()
            assert release.wait(timeout=5)
            synchronized_streams.append(stream)

        return SimpleNamespace(synchronize=synchronize)

    for stream in (compute_stream_a, compute_stream_b, prefetch_stream):
        stream.record_event.side_effect = lambda stream=stream: record_event(stream)
    errors = []

    def finish():
        try:
            worker._finish_npu_layer_loads()
        except BaseException as error:
            errors.append(error)

    thread = threading.Thread(target=finish, daemon=True)
    thread.start()
    try:
        assert fences_recorded.wait(timeout=5)
        assert not fence_started.is_set()
        for completion in worker._layer_load_completions.values():
            completion.record()
        receiver.request_queue.get_nowait()
        receiver.request_queue.task_done()
        assert fence_started.wait(timeout=5)
        assert set(recorded_streams) == {compute_stream_a, compute_stream_b, prefetch_stream}
        for completion in worker._layer_load_completions.values():
            completion.done.reset.assert_not_called()
            with pytest.raises(RuntimeError, match="unconsumed"):
                completion.reset()
    finally:
        if receiver.request_queue.unfinished_tasks:
            receiver.request_queue.task_done()
        release.set()
        thread.join(timeout=5)

    assert not thread.is_alive()
    assert not errors
    assert set(synchronized_streams) == set(recorded_streams)
    for stream in recorded_streams:
        stream.synchronize.assert_called_once_with()
    for completion in worker._layer_load_completions.values():
        completion.done.reset.assert_called_once_with(completion.done.wait.call_args.args[0])
        completion.reset()
        assert not completion.submitted


@pytest.mark.parametrize("failure", ["reset", "stream_synchronize"])
def test_device_reset_failure_terminates_without_rearming(monkeypatch, failure):
    worker = LayerwiseKVPoolWorker.__new__(LayerwiseKVPoolWorker)
    worker.kv_recv_thread = make_receiver()
    worker.layerwise_offload = False
    stream = Mock()
    completion = load_completion.LayerLoadCompletion(Mock(), Mock())
    worker._layer_load_completions = {0: completion}
    monkeypatch.setattr(load_completion.torch.npu, "current_stream", lambda: stream)
    completion.prepare()
    completion.wait()
    completion.record()
    failing_call = completion.done.reset if failure == "reset" else stream.synchronize
    failing_call.side_effect = RuntimeError("device reset failed")

    with (
        patch.object(layerwise_worker, "abort_npu_load_protocol", side_effect=SystemExit(1)) as abort,
        pytest.raises(SystemExit),
    ):
        worker._finish_npu_layer_loads()

    abort.assert_called_once_with("step load event reset")
    assert completion.submitted
    assert completion.consumer_stream is stream
    with pytest.raises(RuntimeError, match="unconsumed"):
        completion.reset()


def test_repeated_step_fence_does_not_reset_event_twice(monkeypatch):
    worker = LayerwiseKVPoolWorker.__new__(LayerwiseKVPoolWorker)
    worker.kv_recv_thread = make_receiver()
    worker.layerwise_offload = False
    worker.use_block_key_layerwise = False
    stream = Mock()
    completion = load_completion.LayerLoadCompletion(Mock(), Mock())
    worker._layer_load_completions = {0: completion}
    monkeypatch.setattr(load_completion.torch.npu, "current_stream", lambda: stream)
    completion.prepare()
    completion.wait()
    completion.record()

    worker._finish_npu_layer_loads()
    worker._finish_npu_layer_loads()

    completion.done.reset.assert_called_once_with(stream)
    stream.synchronize.assert_called_once_with()


def test_step_fence_does_not_rearm_until_device_reset_completes(monkeypatch):
    worker = LayerwiseKVPoolWorker.__new__(LayerwiseKVPoolWorker)
    worker.kv_recv_thread = make_receiver()
    worker.layerwise_offload = False
    worker.use_block_key_layerwise = False
    reset_started = threading.Event()
    finish_reset = threading.Event()
    stream = Mock()
    completion = load_completion.LayerLoadCompletion(Mock(), Mock())
    worker._layer_load_completions = {0: completion}
    monkeypatch.setattr(load_completion.torch.npu, "current_stream", lambda: stream)

    def synchronize():
        reset_started.set()
        assert finish_reset.wait(timeout=5)

    stream.synchronize.side_effect = synchronize
    completion.prepare()
    completion.wait()
    completion.record()
    errors = []

    def finish():
        try:
            worker._finish_npu_layer_loads()
        except BaseException as error:
            errors.append(error)

    thread = threading.Thread(target=finish, daemon=True)
    thread.start()
    try:
        assert reset_started.wait(timeout=5)
        completion.done.reset.assert_called_once_with(stream)
        with pytest.raises(RuntimeError, match="unconsumed"):
            completion.reset()
    finally:
        finish_reset.set()
        thread.join(timeout=5)
    assert not thread.is_alive()
    assert not errors
    completion.reset()
    assert not completion.submitted


@pytest.mark.parametrize("kvpp", [False, True])
def test_step_binding_preserves_completion_ownership_and_resets_after_drain(kvpp):
    completions = make_completions(4)
    original_completions = dict(completions)
    host_events = [threading.Event() for _ in completions]
    worker = SimpleNamespace(
        use_layerwise=True,
        layerwise_offload=False,
        use_kvpp=kvpp,
        _layer_load_completions=completions,
        layer_load_finished_events=host_events if kvpp else None,
        _save_disabled=threading.Event(),
        kv_recv_thread=SimpleNamespace(load_disabled=threading.Event()),
        process_layer_data=Mock(),
    )

    def drain():
        for completion in completions.values():
            completion.wait()
            completion.mark_consumed()

    worker.wait_for_previous_save = Mock(side_effect=drain)
    for step, layer in enumerate((0, 2, 0)):
        completions[layer].prepare()
        completions[layer].wait()
        completions[layer].record()
        for event in host_events:
            event.set()
        LayerwiseKVPoolWorker.prepare_layerwise_step(
            worker, SimpleNamespace(requests=[], snapshot_batch_id=step, scheduler_gva_read_lease=None)
        )

        assert worker._layer_load_completions is completions
        assert all(completions[index] is original_completions[index] for index in completions)
        assert not any(completion.submitted for completion in completions.values())
        assert all(completion.consumer_stream is None for completion in completions.values())
        if kvpp:
            assert all(not event.is_set() for event in host_events)

    assert completions[0].done.wait.call_count == 2
    assert completions[2].done.wait.call_count == 1
    completions[1].done.wait.assert_not_called()
    completions[3].done.wait.assert_not_called()


def make_range_load(receiver, layer_id=0, completion=None):
    shared = SharedBlockData(np.array([7, 8]), None, ["request"], [True])
    receiver.group_builders[0].build_addrs.return_value = LayerRangeReqMeta(
        req_ids=["request"],
        layer_id=layer_id,
        block_ids=[7, 8],
        keys=["key0", "key1"],
        all_buffers=[[100], [200]],
        all_sizes=[[16], [16]],
        all_offsets=[[0], [16]],
    )
    transfer = LayerTransferTask(layer_id, [], shared_block_data=shared, use_key_major_ranges=True)
    return LayerLoadTask((), [transfer], layer_id, completion=completion)


def make_multi_group_load(receiver, block_key, group_ids=(0, 1)):
    receiver.group_builders = [Mock() for _ in range(max(group_ids) + 1)]
    transfers = []
    for group_id in group_ids:
        shared = SharedBlockData(np.array([7 + group_id]), None, ["request"], [True])
        if block_key:
            metadata = LayerRangeReqMeta(
                req_ids=["request"],
                layer_id=0,
                block_ids=[7 + group_id],
                keys=[f"group{group_id}"],
                all_buffers=[[100 + group_id]],
                all_sizes=[[16]],
                all_offsets=[[group_id * 16]],
            )
        else:
            metadata = LayerBatchReqMeta(
                req_ids=["request"],
                layer_id=0,
                is_last_chunks=[True],
                gvas_array=np.array([1000 + group_id]),
                addr_array=np.array([100 + group_id]),
                size_array=np.array([16]),
            )
        receiver.group_builders[group_id].build_addrs.return_value = metadata
        transfers.append(
            LayerTransferTask(0, [], shared_block_data=shared, group_id=group_id, use_key_major_ranges=block_key)
        )
    return LayerLoadTask((), transfers, 0, completion=Mock())


@pytest.mark.parametrize("block_key", [False, True])
@pytest.mark.parametrize("group_ids", [(0, 1), (0, 2)])
def test_multi_group_completion_waits_for_every_group(block_key, group_ids):
    receiver = make_receiver()
    receiver.abort_on_load_failure = True
    receiver.layer_load_finished_events = [threading.Event() for _ in range(3)]
    task = make_multi_group_load(receiver, block_key, group_ids)
    second_group_entered, release_second_group, finished = (threading.Event() for _ in range(3))
    order, errors = [], []

    def get_range(keys, *_args):
        order.append(keys[0])
        if keys == [f"group{group_ids[-1]}"]:
            second_group_entered.set()
            assert release_second_group.wait(timeout=5)
        return [16]

    def get_gva(gvas, addrs, sizes, direction, *, uses_scheduler_lease, stream=0, async_get_flag=0):
        assert stream == async_get_flag == 0
        assert not uses_scheduler_lease
        assert gvas.tolist() == [1000 + group_id for group_id in group_ids]
        assert addrs.tolist() == [100 + group_id for group_id in group_ids]
        assert sizes.tolist() == [16] * len(group_ids)
        assert direction == 1
        order.extend(f"group{group_id}" for group_id in group_ids)
        second_group_entered.set()
        assert release_second_group.wait(timeout=5)
        return 0

    receiver.m_store.batch_copy_get.side_effect = get_range
    receiver._batch_copy = Mock(side_effect=get_gva)
    task.completion.record.side_effect = lambda: order.append("record")
    receiver.add_request(task)

    def load():
        try:
            receiver._handle_request(receiver.request_queue.get())
        except BaseException as error:
            errors.append(error)
        finally:
            finished.set()

    thread = threading.Thread(target=load, daemon=True)
    with patch.object(load_completion.os, "_exit", side_effect=SystemExit(1)):
        thread.start()
        try:
            assert second_group_entered.wait(timeout=5)
            task.completion.record.assert_not_called()
            assert not receiver.layer_load_finished_events[0].is_set()
            release_second_group.set()
            assert finished.wait(timeout=5)
            assert not errors
            assert order == [f"group{group_id}" for group_id in group_ids] + ["record"]
            task.completion.record.assert_called_once()
            assert receiver.layer_load_finished_events[0].is_set()
            assert receiver.request_queue.unfinished_tasks == 0
        finally:
            release_second_group.set()
            thread.join(timeout=5)


@pytest.mark.parametrize("block_key", [False, True])
@pytest.mark.parametrize("failure", ["status", "exception", "metadata_first", "metadata_second"])
def test_multi_group_failure_never_signals_compute_or_kvpp(block_key, failure):
    receiver = make_receiver()
    receiver.abort_on_load_failure = True
    receiver.layer_load_finished_events = [threading.Event() for _ in range(3)]
    task = make_multi_group_load(receiver, block_key)

    def get_range(keys, *_args):
        if keys == ["group1"]:
            if failure == "exception":
                raise RuntimeError("second group GET failed")
            if failure == "status":
                return [-1]
        return [16]

    receiver.m_store.batch_copy_get.side_effect = get_range
    receiver._batch_copy = Mock(return_value=-1 if failure == "status" else 0)
    if failure == "exception":
        receiver._batch_copy.side_effect = RuntimeError("multi-group GET failed")
    elif failure.startswith("metadata"):
        failed_group = 0 if failure == "metadata_first" else 1
        receiver.group_builders[failed_group].build_addrs.side_effect = RuntimeError("group metadata failed")
    receiver.add_request(task)

    with (
        patch.object(load_completion.os, "_exit", side_effect=SystemExit(1)) as terminate,
        pytest.raises(SystemExit),
    ):
        receiver._handle_request(receiver.request_queue.get())

    terminate.assert_called_once_with(1)
    task.completion.record.assert_not_called()
    assert not receiver.layer_load_finished_events[0].is_set()
    assert receiver.load_disabled.is_set()
    assert receiver.save_disabled.is_set()
    assert receiver._load_abort_event.is_set()
    assert receiver.request_queue.unfinished_tasks == 0
    if block_key and failure == "status":
        assert receiver._invalid_block_ids == {8}


@pytest.mark.parametrize("failure", ["invalid_blocks", "failed_requests", "load_disabled", "save_disabled"])
def test_multi_group_prepared_load_errors_are_checked_even_without_tasks(failure):
    receiver = make_receiver()
    worker = LayerwiseKVPoolWorker.__new__(LayerwiseKVPoolWorker)
    worker.__dict__.update(
        num_layers=1,
        pp_size=1,
        current_layer=0,
        num_kv_cache_groups=2,
        use_layerwise_transfer=True,
        use_block_key_layerwise=False,
        use_kvpp=False,
        layerwise_offload=False,
        layer_load_tasks=[[]],
        prefetch_layer_map={},
        _layer_load_completions=make_completions(1),
        kv_recv_thread=receiver,
        external_slot_release_waiter=None,
        _submit_ready_layer_loads=Mock(),
        _invalid_block_ids={7} if failure == "invalid_blocks" else set(),
        _invalid_block_ids_lock=threading.Lock(),
        _failed_requests={"request"} if failure == "failed_requests" else set(),
        _layer_load_aborted=threading.Event(),
        _save_disabled=threading.Event(),
    )
    if failure == "load_disabled":
        receiver.load_disabled.set()
    elif failure == "save_disabled":
        worker._save_disabled.set()

    with patch.object(load_completion.os, "_exit", side_effect=SystemExit(1)) as terminate:
        with pytest.raises(SystemExit):
            worker.wait_for_layer_load()
        terminate.assert_called_once_with(1)
        assert worker._layer_load_aborted.is_set()


def test_save_window_failure_aborts_before_closing_sessions_with_pending_device_waits():
    worker = LayerwiseKVPoolWorker.__new__(LayerwiseKVPoolWorker)
    worker.__dict__.update(
        _drain_attention_transfers=Mock(side_effect=RuntimeError("PUT failed")),
        _layer_load_aborted=threading.Event(),
        _data_plane=Mock(),
    )

    with patch.object(load_completion.os, "_exit", side_effect=SystemExit(1)) as terminate:
        with pytest.raises(SystemExit):
            worker._finish_attention_window()
        terminate.assert_called_once_with(1)
        worker._data_plane.finish_sessions.assert_not_called()
    assert worker._layer_load_aborted.is_set()


@pytest.mark.parametrize("asynchronous", [False, True])
@pytest.mark.parametrize("kvpp", [False, True])
def test_range_get_orders_completion_before_kvpp_broadcast(asynchronous, kvpp):
    receiver = make_receiver()
    receiver.abort_on_load_failure = asynchronous
    receiver.layer_load_finished_events = [threading.Event() for _ in range(3)] if kvpp or not asynchronous else None
    order = []
    receiver._copy_gva_layers = Mock(side_effect=AssertionError("range GET must not use GVA"))
    receiver.external_slot_release_waiter = Mock(side_effect=lambda _layer: order.append("slot"))
    receiver.m_store.batch_copy_get.side_effect = lambda *_args, **_kwargs: order.append("get") or [16, 16]
    completion = Mock() if asynchronous else None
    if completion is not None:
        completion.record.side_effect = lambda: order.append("record")
    if receiver.layer_load_finished_events is not None:
        receiver.layer_load_finished_events[0].set = Mock(side_effect=lambda: order.append("host"))
    task = make_range_load(receiver, completion=completion)
    task.compute_boundary = Mock()
    task.compute_boundary.synchronize.side_effect = lambda: order.append("boundary")
    receiver.add_request(task)

    receiver._handle_request(receiver.request_queue.get())

    expected = ["boundary", "slot", "get"]
    if asynchronous:
        expected += ["record"] + (["host"] if kvpp else [])
    else:
        expected += ["host"]
    assert order == expected
    receiver.m_store.batch_copy_get.assert_called_once_with(["key0", "key1"], [[100], [200]], [[16], [16]], [[0], [16]])
    assert receiver.request_queue.unfinished_tasks == 0


@pytest.mark.parametrize("failure", [[16, -1], RuntimeError("range GET failed"), "aborted", "invalid"])
def test_range_get_failure_does_not_release_compute_or_kvpp(failure):
    receiver = make_receiver()
    receiver.abort_on_load_failure = True
    receiver.layer_load_finished_events = [threading.Event() for _ in range(3)]
    receiver.m_store.batch_copy_get.return_value = [16, 16]
    if isinstance(failure, Exception):
        receiver.m_store.batch_copy_get.side_effect = failure
    elif isinstance(failure, list):
        receiver.m_store.batch_copy_get.return_value = failure
    elif failure == "aborted":
        receiver._load_abort_event.set()
    else:
        receiver._invalid_block_ids.add(8)
    completion = Mock()
    task = make_range_load(receiver, completion=completion)
    receiver.add_request(task)

    with (
        patch.object(load_completion.os, "_exit", side_effect=SystemExit(1)) as terminate,
        pytest.raises(SystemExit),
    ):
        receiver._handle_request(receiver.request_queue.get())

    terminate.assert_called_once_with(1)
    completion.record.assert_not_called()
    assert not receiver.layer_load_finished_events[0].is_set()
    assert receiver._load_abort_event.is_set()
    assert receiver.load_disabled.is_set()
    assert receiver.save_disabled.is_set()
    assert receiver.request_queue.unfinished_tasks == 0
    if isinstance(failure, list):
        assert receiver._invalid_block_ids == {8}


def test_range_reuse_put_failure_prevents_get_and_completion():
    receiver = make_receiver()
    receiver.abort_on_load_failure = True
    saved = threading.Event()
    saved.set()
    receiver.layer_save_finished_events = [saved]
    receiver.sync_save_events = [Mock()]
    receiver.save_disabled.set()
    completion = Mock()
    task = make_range_load(receiver, layer_id=1, completion=completion)
    task.wait_for_save_layers = (0,)
    receiver.add_request(task)

    with patch.object(load_completion.os, "_exit", side_effect=SystemExit(1)), pytest.raises(SystemExit):
        receiver._handle_request(receiver.request_queue.get())

    receiver.m_store.batch_copy_get.assert_not_called()
    completion.record.assert_not_called()


def test_range_sessions_stay_open_until_all_prefetched_gets_finish():
    receiver = make_receiver()
    receiver.abort_on_load_failure = True
    get_entered, release_get, finished = (threading.Event() for _ in range(3))
    order, errors = [], []
    completions = {}
    for layer in range(2):
        gate = threading.Event()
        completion = Mock()
        completion.wait.side_effect = lambda *_args, gate=gate: gate.set()
        completions[layer] = completion
        receiver.add_request(make_range_load(receiver, layer, completion))

    def get(*_args):
        get_entered.set()
        assert release_get.wait(timeout=5)
        order.append("get")
        return [16, 16]

    receiver.m_store.batch_copy_get.side_effect = get
    worker = LayerwiseKVPoolWorker.__new__(LayerwiseKVPoolWorker)
    worker.__dict__.update(
        use_block_key_layerwise=True,
        _layer_load_completions=completions,
        kv_recv_thread=receiver,
        _check_hybrid_load_errors=Mock(),
        _data_plane=SimpleNamespace(finish_sessions=Mock(side_effect=lambda: order.append("close"))),
        _current_layerwise_last_chunk_req_ids={"request"},
    )

    def finish():
        try:
            worker._finish_npu_layer_loads()
        except BaseException as error:
            errors.append(error)
        finally:
            finished.set()

    receiver.start()
    fence = threading.Thread(target=finish, daemon=True)
    try:
        assert get_entered.wait(timeout=5)
        fence.start()
        worker._data_plane.finish_sessions.assert_not_called()
        release_get.set()
        assert finished.wait(timeout=5)
        assert not errors
        assert order == ["get", "get", "close"]
        assert receiver.get_and_clear_finished_requests() == {"request"}
        assert receiver.request_queue.unfinished_tasks == 0
    finally:
        release_get.set()
        for completion in completions.values():
            completion.wait()
        fence.join(timeout=5)
        receiver.stop()
        receiver.join(timeout=5)


def test_final_block_key_save_drains_gets_before_clearing_reuse_save_events():
    worker = LayerwiseKVPoolWorker.__new__(LayerwiseKVPoolWorker)
    order = []
    worker.__dict__.update(
        current_layer=1,
        num_layers=2,
        use_block_key_layerwise=True,
        layerwise_offload=True,
        block_key_hybrid=False,
        _submit_layer_save=Mock(side_effect=lambda layer: order.append(("save", layer))),
        _finish_npu_layer_loads=Mock(side_effect=lambda: order.append(("get_done", worker.current_layer))),
        _wait_for_final_layer_save=Mock(side_effect=lambda _count: order.append(("reset", worker.current_layer))),
    )

    worker.save_kv_layer(None)

    assert order == [("save", 1), ("get_done", 2), ("reset", 2)]


def test_empty_final_layer_defers_sessions_and_request_completion_until_step_fence():
    receiver = make_receiver()
    worker = LayerwiseKVPoolWorker.__new__(LayerwiseKVPoolWorker)
    worker.__dict__.update(
        num_layers=3,
        current_layer=2,
        use_block_key_layerwise=True,
        use_kvpp=True,
        layer_load_tasks=[[], [], []],
        prefetch_layer_map={},
        layer_load_finished_events=[threading.Event() for _ in range(3)],
        _layer_load_completions={**make_completions(3), 0: Mock()},
        kv_recv_thread=receiver,
        external_slot_release_waiter=None,
        _submit_ready_layer_loads=Mock(),
        _check_hybrid_load_errors=Mock(),
        _data_plane=Mock(),
        _current_layerwise_last_chunk_req_ids={"request"},
    )

    worker.wait_for_layer_load()

    worker._data_plane.finish_sessions.assert_not_called()
    assert not receiver.get_and_clear_finished_requests()

    worker._finish_npu_layer_loads()

    worker._data_plane.finish_sessions.assert_called_once()
    assert receiver.get_and_clear_finished_requests() == {"request"}


def test_ready_get_tracks_consumer_without_device_event(monkeypatch):
    done = Mock()
    monkeypatch.setattr(load_completion.torch.npu, "current_stream", lambda: "compute")
    completion = load_completion.LayerLoadCompletion(done, "load")
    completion.prepare()
    completion.record()
    assert completion.wait() == "compute"
    assert completion.wait() == "compute"
    assert not done.mock_calls
    assert completion.consumer_stream == "compute"


def test_record_during_wait_cannot_overtake_submission(monkeypatch):
    done = Mock()
    completion = load_completion.LayerLoadCompletion(done, "load")
    completion.prepare()
    monkeypatch.setattr(load_completion.torch.npu, "current_stream", lambda: "compute")
    started = threading.Event()
    calls = []

    def record():
        started.set()
        completion.record()

    producer = threading.Thread(target=record, daemon=True)

    def wait(_stream):
        producer.start()
        assert started.wait(timeout=5)
        calls.append("wait returned")

    done.wait.side_effect = wait
    done.record.side_effect = lambda _: calls.append("record")
    completion.wait()
    producer.join(timeout=5)
    assert not producer.is_alive()
    assert calls == ["wait returned", "record"]


def test_bridge_wait_orders_cross_step_reset(monkeypatch):
    compute, bridge, signal, reset = (Mock() for _ in range(4))
    done = Mock()
    monkeypatch.setattr(load_completion.torch.npu, "current_stream", lambda: compute)
    completion = load_completion.LayerLoadCompletion(done, signal, bridge)
    completion.prepare()
    completion.wait()
    done.wait.assert_called_once_with(bridge)
    compute.wait_stream.assert_called_once_with(bridge)
    completion.record()
    done.record.assert_called_once_with(signal)
    completion.reset_device_event(compute)
    completion.mark_consumed(reset)
    completion.reset()
    completion.prepare()
    completion.wait()
    bridge.wait_event.assert_called_once_with(reset)
    assert done.wait.call_count == compute.wait_stream.call_count == 2
    completion.record()


def test_wait_reports_receiver_failure_before_record():
    completion = load_completion.LayerLoadCompletion(Mock(), Mock())
    completion.prepare()
    failure_checker = Mock(side_effect=RuntimeError("receiver failed"))

    with pytest.raises(RuntimeError, match="receiver failed"):
        completion.wait(failure_checker)

    completion.done.wait.assert_not_called()


def test_failed_record_after_wait_is_reported(monkeypatch):
    monkeypatch.setattr(load_completion.torch.npu, "current_stream", lambda: "compute")
    done = Mock()
    done.record.side_effect = RuntimeError("record failed")
    completion = load_completion.LayerLoadCompletion(done, Mock())
    completion.prepare()
    completion.wait()
    with pytest.raises(RuntimeError, match="record failed"):
        completion.record()
    done.wait.assert_called_once_with("compute")


def test_receiver_proceeds_to_next_layer_without_consumer_acknowledgement():
    receiver = make_receiver()
    order = []
    tasks = []
    for layer in range(2):
        completion = Mock()
        completion.record.side_effect = lambda layer=layer: order.append(("record", layer))
        tasks.append(LayerLoadTask((), [], layer, completion=completion))
    receiver._copy_gva_layers = Mock(side_effect=lambda task: order.append(("get", task.layer_id)) or True)
    for task in tasks:
        receiver.request_queue.put(task)
    for _ in tasks:
        receiver._handle_request(receiver.request_queue.get())

    assert order == [("get", 0), ("record", 0), ("get", 1), ("record", 1)]
    assert receiver.request_queue.unfinished_tasks == 0


def test_consumer_event_failure_terminates_worker_without_retry(monkeypatch):
    done = Mock()
    done.wait.side_effect = RuntimeError("injected consumer Event failure")
    monkeypatch.setattr(load_completion.torch.npu, "current_stream", lambda: "compute")
    completion = load_completion.LayerLoadCompletion(done, "load")
    completion.prepare()

    with (
        patch.object(load_completion.os, "_exit", side_effect=SystemExit(1)) as terminate,
        pytest.raises(SystemExit) as error,
    ):
        completion.wait()

    assert error.value.code == 1
    terminate.assert_called_once_with(1)
    done.wait.assert_called_once_with("compute")
    done.record.assert_not_called()


def test_receiver_event_failure_terminates_instead_of_leaving_a_dead_consumer():
    receiver = make_receiver()
    receiver._copy_gva_layers = Mock(return_value=True)
    completions = []
    for layer in range(2):
        completion = Mock()
        completions.append(completion)
        receiver.add_request(LayerLoadTask((), [], layer, completion=completion))
        if layer == 0:
            completion.record.side_effect = RuntimeError("injected producer Event failure")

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
    for layer in range(2):
        gate = threading.Event()
        completion = Mock()
        completion.wait.side_effect = lambda *_args, gate=gate: gate.set()
        worker._layer_load_completions[layer] = completion
        receiver.add_request(LayerLoadTask((), [], layer, completion=completion))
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
        for completion in worker._layer_load_completions.values():
            completion.wait()
        original_stop()
        receiver.join(timeout=5)


@pytest.mark.parametrize("asynchronous", [False, True])
@pytest.mark.parametrize("gated", [False, True])
def test_legacy_and_completion_get_paths(asynchronous, gated):
    receiver = make_receiver()
    receiver.layer_load_finished_events = None if asynchronous else [threading.Event() for _ in range(3)]
    receiver.group_builders[0].build.return_value = LayerBatchReqMeta(req_ids=[], layer_id=0)
    order = []
    receiver._batch_copy = Mock(side_effect=lambda *_args, **_kwargs: order.append("get") or 0)
    completion = Mock() if asynchronous else None
    if completion is not None:
        completion.record.side_effect = lambda: order.append("record")
    transfer = SimpleNamespace(shared_block_data=None, group_id=0, block_ranges=[], use_key_major_ranges=False)
    task = LayerLoadTask((), [transfer], 0, completion=completion)
    if gated:
        task.compute_boundary = Mock()
        task.compute_boundary.synchronize.side_effect = lambda: order.append("boundary")
    receiver.request_queue.put(task)

    receiver._handle_request(receiver.request_queue.get())

    assert order == (["boundary"] if gated else []) + (["get", "record"] if asynchronous else ["get"])
    assert receiver.request_queue.unfinished_tasks == 0


@pytest.mark.parametrize("failure", [False, RuntimeError("GET failed")])
def test_failed_get_releases_consumer_and_preserves_error(failure):
    receiver = make_receiver()
    completion = Mock()
    request = SimpleNamespace(req_id="failed", can_save=True, block_ids_by_group=[[1, 2]])
    block_range = SimpleNamespace(request=request, start_block=0, end_block=2, partial_block_index=None)
    transfer = SimpleNamespace(group_id=0, block_ranges=[block_range], use_key_major_ranges=False)
    task = LayerLoadTask((), [transfer], 0, completion=completion)
    receiver._copy_gva_layers = Mock(return_value=False)
    if failure:
        receiver._copy_gva_layers.side_effect = failure
    receiver.request_queue.put(task)
    receiver._handle_request(receiver.request_queue.get())

    completion.record.assert_called_once()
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


@pytest.mark.parametrize("failure", ["slot", "metadata"])
def test_external_slot_failure_never_releases_dense_consumer(failure):
    receiver = make_receiver()
    assert not receiver.abort_on_load_failure
    # Install after construction to cover late MultiConnector registration.
    receiver.external_slot_release_waiter = Mock(side_effect=RuntimeError("slot unavailable"))
    builder = receiver.group_builders[0]
    if failure == "metadata":
        builder.build.side_effect = RuntimeError("metadata unavailable")
    else:
        builder.build.return_value = None
    completion = Mock()
    task = LayerLoadTask((), [LayerTransferTask(0, [])], 0, completion=completion)
    assert receiver.add_request(task)
    with patch.object(load_completion.os, "_exit", side_effect=SystemExit(1)), pytest.raises(SystemExit):
        receiver._handle_request(receiver.request_queue.get())

    if failure == "slot":
        receiver.external_slot_release_waiter.assert_called_once_with(0)
    else:
        receiver.external_slot_release_waiter.assert_not_called()
    completion.record.assert_not_called()
    assert receiver.request_queue.unfinished_tasks == 0


def test_shared_pool_skips_layerwise_worker_tail_save():
    connector = AscendStoreConnector.__new__(AscendStoreConnector)
    connector.use_layerwise = True
    connector.shared_pool_enabled = True
    connector.connector_worker = Mock()
    with patch.object(connector, "has_connector_metadata", return_value=True):
        connector.submit_early_tail_save()
    connector.connector_worker.submit_early_tail_save.assert_not_called()


@pytest.mark.parametrize("failure", ["stopping", "failed", "queue"])
def test_unaccepted_layer_load_aborts_before_device_wait(failure):
    receiver = make_receiver()
    if failure == "stopping":
        receiver.stop()
    elif failure == "failed":
        receiver._fatal_error = RuntimeError("receiver failed")
    else:
        receiver.request_queue.put = Mock(side_effect=RuntimeError("enqueue failed"))

    worker = LayerwiseKVPoolWorker.__new__(LayerwiseKVPoolWorker)
    worker.__dict__.update(
        current_layer=0,
        next_layer_to_submit=0,
        num_layers=1,
        num_prefetch_layers=0,
        layer_load_tasks=[[Mock()]],
        _uses_scheduler_lease=False,
        prefetch_layer_map={},
        has_shared_kv=False,
        _layer_load_completions=make_completions(1),
        kv_recv_thread=receiver,
    )
    with patch.object(load_completion.os, "_exit", side_effect=SystemExit(1)), pytest.raises(SystemExit):
        worker._submit_ready_layer_loads()

    worker._layer_load_completions[0].done.wait.assert_not_called()


def test_stop_after_enqueue_cannot_silently_discard_a_device_signal():
    receiver = make_receiver()
    completion = Mock()
    assert receiver.add_request(LayerLoadTask((), [], 0, completion=completion))
    receiver.stop()
    receiver.request_queue.put(None)
    with (
        patch.object(receiver, "_initialize_for_transfer", return_value=True),
        patch.object(load_completion.os, "_exit", side_effect=SystemExit(1)),
        pytest.raises(SystemExit),
    ):
        receiver.run()

    completion.record.assert_not_called()


def test_prefetched_layers_have_independent_signals_without_gates():
    worker = LayerwiseKVPoolWorker.__new__(LayerwiseKVPoolWorker)
    worker.current_layer = 0
    worker.next_layer_to_submit = 0
    worker._uses_scheduler_lease = True
    worker.num_layers = 3
    worker.num_prefetch_layers = 2
    worker.layer_load_tasks = [[Mock()] for _ in range(3)]
    worker.prefetch_layer_map = {}
    worker.has_shared_kv = False
    worker._layer_load_completions = make_completions(3)
    worker.kv_recv_thread = Mock()

    worker._submit_ready_layer_loads()

    submitted = [call.args[0] for call in worker.kv_recv_thread.add_request.call_args_list]
    assert [task.layer_id for task in submitted] == [0, 1, 2]
    assert all(task.completion is worker._layer_load_completions[task.layer_id] for task in submitted)
    assert all(task.uses_scheduler_lease for task in submitted)
    assert len({id(task.completion.done) for task in submitted}) == 3


@pytest.mark.parametrize("save_hook", [False, True])
def test_device_prefetch_window_follows_completed_attention(monkeypatch, save_hook):
    worker = LayerwiseKVPoolWorker.__new__(LayerwiseKVPoolWorker)
    worker.__dict__.update(
        next_layer_to_submit=0,
        num_layers=6,
        num_prefetch_layers=2,
        layer_load_tasks=[[Mock()] for _ in range(6)],
        _uses_scheduler_lease=False,
        prefetch_layer_map={},
        has_shared_kv=False,
        _device_prefetch_window=True,
        _attention_saved_layers=set(),
        sync_save_events=[Mock() for _ in range(6)],
        _layer_load_completions=make_completions(6),
        kv_recv_thread=Mock(),
    )
    monkeypatch.setattr(load_completion.torch.npu, "Event", Mock)
    for layer in range(6):
        worker.current_layer = layer
        worker._submit_ready_layer_loads()
        assert worker.next_layer_to_submit == min(layer + 3, 6)
        if save_hook:
            worker.sync_save_events[layer].record()
            worker._attention_saved_layers.add(layer)

    tasks = [call.args[0] for call in worker.kv_recv_thread.add_request.call_args_list]
    assert [task.compute_boundary for task in tasks[:3]] == [None] * 3
    for i, task in enumerate(tasks[3:]):
        if save_hook:
            assert task.compute_boundary is worker.sync_save_events[i]
        task.compute_boundary.record.assert_called_once()
        task.compute_boundary.synchronize.assert_not_called()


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
        _uses_scheduler_lease=False,
        prefetch_layer_map={},
        _layer_load_completions=make_completions(5),
        kv_recv_thread=Mock(),
        _data_plane=SimpleNamespace(_retain_running_prefix=False),
    )

    worker._submit_ready_layer_loads()
    worker.current_layer = 2
    worker._submit_ready_layer_loads()

    submitted = [call.args[0] for call in worker.kv_recv_thread.add_request.call_args_list]
    assert [task.layer_id for task in submitted] == [2, 4]
    assert all(task.completion is worker._layer_load_completions[task.layer_id] for task in submitted)


@pytest.mark.parametrize("reuse", [False, True])
@pytest.mark.parametrize("kvpp", [False, True])
def test_worker_layer_hook_only_submits_device_wait(reuse, kvpp):
    worker = LayerwiseKVPoolWorker.__new__(LayerwiseKVPoolWorker)
    worker.pp_size = 1
    worker.num_layers = 1
    worker.current_layer = 0
    worker.use_block_key_layerwise = False
    worker.use_kvpp = kvpp
    worker.layerwise_offload = reuse
    worker._check_hybrid_load_errors = Mock()
    worker.layer_load_tasks = [[Mock()]]
    worker.prefetch_layer_map = {}
    host_event = Mock()
    worker.layer_load_finished_events = [host_event] if kvpp else None
    completion = Mock()
    worker._layer_load_completions = {0: completion}
    worker.kv_recv_thread = Mock()
    worker.external_slot_release_waiter = None

    with patch.object(worker, "_submit_ready_layer_loads"):
        worker.wait_for_layer_load()

    completion.wait.assert_called_once_with(worker.kv_recv_thread.raise_if_failed)
    host_event.wait.assert_not_called()
    host_event.clear.assert_not_called()


@pytest.mark.parametrize("block_key", [False, True])
def test_layer_hooks_do_not_create_acknowledgement_events(monkeypatch, block_key):
    worker = LayerwiseKVPoolWorker.__new__(LayerwiseKVPoolWorker)
    worker.__dict__.update(
        _uses_scheduler_lease=False,
        pp_size=1,
        num_layers=3,
        current_layer=0,
        next_layer_to_submit=0,
        num_prefetch_layers=2,
        use_block_key_layerwise=block_key,
        use_kvpp=False,
        has_shared_kv=False,
        layer_load_tasks=[[Mock()] for _ in range(3)],
        prefetch_layer_map={},
        layer_load_finished_events=None,
        _layer_load_completions=make_completions(3),
        kv_recv_thread=Mock(),
        external_slot_release_waiter=None,
        _data_plane=Mock(),
        _check_hybrid_load_errors=Mock(),
    )
    make_event = Mock()
    monkeypatch.setattr(load_completion.torch.npu, "Event", make_event)
    monkeypatch.setattr(load_completion.torch.npu, "current_stream", lambda: "compute")
    worker.kv_recv_thread.add_request.side_effect = lambda task: task.completion.record()

    for layer in range(3):
        worker.current_layer = layer
        worker.wait_for_layer_load()
        assert worker._layer_load_completions[layer].consumer_stream == "compute"
        make_event.assert_not_called()

    assert all(not completion.done.mock_calls for completion in worker._layer_load_completions.values())
    worker._data_plane.finish_sessions.assert_not_called()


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
@pytest.mark.parametrize("recurrent", [False, True])
@pytest.mark.parametrize("draft", [False, True])
@pytest.mark.parametrize("kvpp", [False, True])
@pytest.mark.parametrize(
    "use_layerwise_transfer,block_key,async_get",
    [(True, False, False), (False, True, False), (False, False, False), (True, False, True)],
)
@pytest.mark.parametrize("num_groups", [1, 2])
@pytest.mark.parametrize("enforce_eager", [False, True])
def test_npu_wait_startup_keeps_host_events_only_for_kvpp(
    reuse,
    shared_source,
    recurrent,
    draft,
    kvpp,
    use_layerwise_transfer,
    block_key,
    num_groups,
    enforce_eager,
    async_get,
):
    worker = SimpleNamespace(
        _memcache_load_stream_enabled=async_get,
        _memcache_async_get=async_get,
        use_layerwise_transfer=use_layerwise_transfer,
        use_block_key_layerwise=block_key,
        num_kv_cache_groups=num_groups,
        layerwise_offload=reuse,
        has_shared_kv=shared_source,
        _recurrent_layers={0} if recurrent else set(),
        dflash_draft_layer_names={"draft"} if draft else set(),
        use_kvpp=kvpp,
        m_store=Mock(),
        layer_load_tasks=[[], []],
        layer_save_tasks=[[], []],
        num_layers=2,
        _transfer_threads_started=False,
        vllm_config=SimpleNamespace(model_config=SimpleNamespace(enforce_eager=enforce_eager)),
        _build_group_layer_builders=lambda: [Mock() for _ in range(num_groups)],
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

    worker.m_store.store.batch_copy = SimpleNamespace(__doc__="stream: int")

    def ready_receiver(*args, **kwargs):
        assert (args[7] is not None) is kvpp
        assert kwargs["abort_on_load_failure"] is (
            num_groups > 1 or block_key or reuse or shared_source or recurrent or draft or kvpp
        )
        assert kwargs["load_stream_handle"] == (1234 if async_get else 0)
        assert kwargs["async_get_flag"] == (2 if async_get else 0)
        args[6].set()
        return Mock()

    with (
        patch.dict("sys.modules", {"memcache_hybrid": SimpleNamespace(MMC_GET_ASYNC_ON_STREAM=2)}),
        patch(
            "vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.backend.memcache_backend._get_memcache_protocol",
            return_value="host_shm",
        ),
        patch(f"{module}.KVCacheStoreLayerRecvingThread", side_effect=ready_receiver),
        patch.object(layerwise_worker.torch.npu, "SyncLaunchStream") as make_signal_stream,
    ):
        make_signal_stream.return_value.npu_stream = 1234
        if async_get and (not enforce_eager or kvpp or shared_source):
            with pytest.raises(ValueError, match="Async GET requires"):
                LayerwiseKVPoolWorker._start_kv_transfer_threads(worker)
            return
        LayerwiseKVPoolWorker._start_kv_transfer_threads(worker)

    assert (worker.layer_load_finished_events is not None) is kvpp
    assert len(worker._layer_load_completions) == worker.num_layers
    assert not any(completion.submitted for completion in worker._layer_load_completions.values())
    streams = [completion.producer_stream for completion in worker._layer_load_completions.values()]
    make_signal_stream.assert_called_once_with()
    assert all(stream is make_signal_stream.return_value for stream in streams)
    assert not hasattr(worker, "_load_done_stream")


def test_kvpp_host_observer_is_signaled_after_device_completion_record():
    receiver = make_receiver()
    receiver.layer_load_finished_events = [threading.Event() for _ in range(3)]
    order = []
    receiver._copy_gva_layers = Mock(side_effect=lambda _task: order.append("get") or True)
    completion = Mock()
    completion.record.side_effect = lambda: order.append("record")
    receiver.layer_load_finished_events[0].set = Mock(side_effect=lambda: order.append("kvpp"))
    task = LayerLoadTask((), [], 0, completion=completion)
    receiver.request_queue.put(task)

    receiver._handle_request(receiver.request_queue.get())

    assert order == ["get", "record", "kvpp"]


def test_kvpp_host_observer_is_not_signaled_after_failed_get():
    receiver = make_receiver()
    receiver.layer_load_finished_events = [threading.Event() for _ in range(3)]
    receiver.abort_on_load_failure = True
    receiver._copy_gva_layers = Mock(return_value=False)
    task = LayerLoadTask((), [], 0, completion=Mock())
    receiver.request_queue.put(task)

    with (
        patch.object(layerwise_kv_transfer, "abort_npu_load_protocol", side_effect=SystemExit(1)),
        pytest.raises(SystemExit),
    ):
        receiver._handle_request(receiver.request_queue.get())

    assert not receiver.layer_load_finished_events[0].is_set()


@pytest.mark.parametrize("failure", [False, RuntimeError("GET failed")])
def test_reuse_get_failure_terminates_before_releasing_compute(failure):
    receiver = make_receiver()
    receiver.abort_on_load_failure = True
    receiver._copy_gva_layers = Mock(return_value=False)
    if failure:
        receiver._copy_gva_layers.side_effect = failure
    completion = Mock()
    task = LayerLoadTask((0,), [], 1, completion=completion)
    receiver.request_queue.put(task)

    with (
        patch.object(load_completion.os, "_exit", side_effect=SystemExit(1)) as terminate,
        pytest.raises(SystemExit),
    ):
        receiver._handle_request(receiver.request_queue.get())

    terminate.assert_called_once_with(1)
    completion.record.assert_not_called()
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
    completion = Mock()
    receiver.add_request(LayerLoadTask((0,), [], 1, completion=completion))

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
    receiver.add_request(LayerLoadTask((), [], 0, completion=completion))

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
    completion = Mock()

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
    receiver.add_request(LayerLoadTask((0,), [], 1, completion=completion))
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


@pytest.mark.parametrize("current_layer", [1, 2])
def test_dflash_reuse_forward_boundary_is_last_target_layer(current_layer):
    worker = LayerwiseKVPoolWorker.__new__(LayerwiseKVPoolWorker)
    worker.__dict__.update(
        layerwise_offload=True,
        num_layers=4,
        current_layer=current_layer,
        _dflash_draft_start_layer=2,
        _layer_load_completions={0: Mock()},
    )

    with patch.object(load_completion.os, "_exit", side_effect=SystemExit(1)) as terminate:
        if current_layer < 2:
            with pytest.raises(SystemExit):
                worker._check_npu_reuse_forward_complete()
            terminate.assert_called_once_with(1)
        else:
            worker._check_npu_reuse_forward_complete()
            terminate.assert_not_called()


@pytest.mark.parametrize("has_forward", [False, True])
def test_dflash_npu_loads_finish_before_draft_consumption(has_forward):
    worker = LayerwiseKVPoolWorker.__new__(LayerwiseKVPoolWorker)
    worker.__dict__.update(
        _dflash_draft_start_layer=2,
        current_layer=2 if has_forward else 0,
        next_layer_to_submit=2 if has_forward else 0,
        num_layers=4,
        can_put=True,
    )
    order = []
    worker.wait_for_layer_load = Mock(side_effect=lambda: order.append(("submit", worker.current_layer)))
    worker._finish_npu_layer_loads = Mock(side_effect=lambda: order.append(("drain", worker.current_layer)))

    worker.load_dflash_draft_kv()

    if has_forward:
        assert order == [("submit", 2), ("submit", 3), ("drain", 3)]
        assert worker.current_layer == 2
        assert worker._dflash_save_pending
    else:
        assert order == []
        worker._finish_npu_layer_loads.assert_not_called()


@pytest.mark.parametrize(
    "reuse,recurrent,draft,num_groups",
    [(True, False, False, 1), (False, True, False, 1), (False, False, True, 1), (False, False, False, 2)],
)
def test_npu_load_hook_failure_terminates_instead_of_teardown(reuse, recurrent, draft, num_groups):
    worker = LayerwiseKVPoolWorker.__new__(LayerwiseKVPoolWorker)
    worker.__dict__.update(
        use_block_key_layerwise=False,
        pp_size=1,
        num_layers=1,
        current_layer=0,
        layerwise_offload=reuse,
        num_kv_cache_groups=num_groups,
        _recurrent_layers={0} if recurrent else set(),
        dflash_draft_layer_names={"draft"} if draft else set(),
        layer_load_finished_events=None,
        _layer_load_completions=make_completions(1),
        kv_recv_thread=Mock(),
    )
    worker.kv_recv_thread.raise_if_failed.side_effect = RuntimeError("sender failed")

    with (
        patch.object(load_completion.os, "_exit", side_effect=SystemExit(1)) as terminate,
        pytest.raises(SystemExit),
    ):
        worker.wait_for_layer_load()

    terminate.assert_called_once_with(1)


@pytest.mark.parametrize("reuse,num_groups", [(True, 1), (False, 2)])
def test_save_hook_failure_terminates_before_leaving_pending_loads(reuse, num_groups):
    worker = LayerwiseKVPoolWorker.__new__(LayerwiseKVPoolWorker)
    worker.__dict__.update(
        use_block_key_layerwise=False,
        pp_size=1,
        num_layers=2,
        current_layer=0,
        layerwise_offload=reuse,
        num_kv_cache_groups=num_groups,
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


@pytest.mark.parametrize("groups", [1, 6])
@pytest.mark.parametrize("stream_enabled", [False, True])
def test_mooncake_reset_preserves_read_lease_and_orders_next_step(monkeypatch, groups, stream_enabled):
    worker = LayerwiseKVPoolWorker.__new__(LayerwiseKVPoolWorker)
    receiver = make_receiver()
    receiver.abort_on_load_failure = True
    worker.kv_recv_thread = receiver
    worker.use_block_key_layerwise = True
    worker._mooncake_load_stream = stream_enabled
    worker._device_prefetch_window = False
    worker.num_kv_cache_groups = groups
    worker.layerwise_offload = worker.use_kvpp = False
    worker.dflash_draft_layer_names = frozenset()
    worker._current_layerwise_last_chunk_req_ids = set()
    worker._check_hybrid_load_errors = Mock()
    worker._data_plane = Mock()
    order = []
    worker._data_plane.finish_sessions.side_effect = lambda: order.append("release")
    if stream_enabled:
        read = Mock()
        read.wait.side_effect = lambda: order.append("read") or True
        receiver._range_operations.append(read)
    stream, waiter = Mock(), Mock()
    monkeypatch.setattr(load_completion.torch.npu, "current_stream", lambda: stream)
    completion = load_completion.LayerLoadCompletion(Mock(), Mock(), waiter, async_get=stream_enabled)
    worker._layer_load_completions = {0: completion}
    completion.prepare()
    completion.wait()
    completion.record()
    worker._finish_npu_layer_loads()
    completion.done.reset.assert_called_once_with(stream)
    fence = stream.record_event.return_value
    if not stream_enabled:
        fence.synchronize.assert_called_once_with()
        stream.synchronize.assert_called_once_with()
        assert receiver._previous_load_reset is None
        return
    assert order == ["read", "release"]
    stream.synchronize.assert_not_called()
    fence.synchronize.assert_not_called()
    completion.reset()
    completion.prepare()
    completion.wait()
    waiter.wait_event.assert_called_once_with(fence)
    receiver.wait_for_load_reset()
    fence.synchronize.assert_called_once_with()
    assert receiver._previous_load_reset is None


@pytest.mark.parametrize("failed", [False, True])
def test_gva_reset_orders_next_get_and_consumer(monkeypatch, failed):
    worker = LayerwiseKVPoolWorker.__new__(LayerwiseKVPoolWorker)
    receiver = make_receiver()
    worker.kv_recv_thread = receiver
    worker._device_prefetch_window = True
    worker._layer_load_completions = make_completions(1)
    completion = worker._layer_load_completions[0]
    first, second, fence = Mock(), Mock(), Mock()
    monkeypatch.setattr(load_completion.torch.npu, "current_stream", Mock(side_effect=[first, second]))
    first.record_event.return_value = fence
    completion.prepare()
    completion.wait()
    completion.record()
    if failed:
        receiver.load_disabled.set()
    worker._finish_npu_layer_loads()
    completion.done.reset.assert_called_once_with(first)
    if failed:
        first.synchronize.assert_called()
        first.record_event.assert_not_called()
        return
    first.record_event.assert_called_once_with()
    first.synchronize.assert_not_called()
    fence.synchronize.assert_not_called()
    completion.reset()
    worker._finish_npu_layer_loads()  # A step with no GET must preserve the fence.
    completion.prepare()
    order = []
    fence.synchronize.side_effect = lambda: order.append("reset")
    receiver._copy_gva_layers = Mock(side_effect=lambda _: order.append("get") or True)
    receiver.add_request(LayerLoadTask((), [], 0, completion=completion))
    receiver._handle_request(receiver.request_queue.get())
    completion.wait()
    second.wait_event.assert_called_once_with(fence)
    receiver.wait_for_load_reset()
    assert order == ["reset", "get"]


@pytest.mark.parametrize(
    "override",
    [
        {},
        {"use_kvpp": True},
        {"dflash_draft_layer_names": {"draft"}},
        {"_device_prefetch_window": False},
        {"num_kv_cache_groups": 1},
    ],
)
def test_multi_group_deferred_reset_guards(monkeypatch, override):
    worker = LayerwiseKVPoolWorker.__new__(LayerwiseKVPoolWorker)
    receiver = make_receiver()
    receiver.abort_on_load_failure = True
    worker.kv_recv_thread = receiver
    worker.num_kv_cache_groups = 6
    worker.layerwise_offload = False
    worker.use_kvpp = False
    worker.dflash_draft_layer_names = frozenset()
    worker._device_prefetch_window = True
    worker.__dict__.update(override)
    worker._layer_load_completions = make_completions(1)
    completion = worker._layer_load_completions[0]
    stream = Mock()
    monkeypatch.setattr(load_completion.torch.npu, "current_stream", lambda: stream)
    completion.prepare()
    completion.wait()
    completion.record()
    worker._finish_npu_layer_loads()
    assert receiver.abort_on_load_failure
    completion.done.reset.assert_called_once_with(stream)
    if override:
        stream.record_event.return_value.synchronize.assert_called_once_with()
        stream.synchronize.assert_called_once_with()
        assert receiver._previous_load_reset is None
    else:
        stream.synchronize.assert_not_called()
        assert receiver._previous_load_reset is stream.record_event.return_value


@pytest.mark.parametrize("wait_first", [True, False])
def test_async_get_waits_for_current_layer_only(wait_first):
    producer, consumer, signal = Mock(), Mock(), Mock()
    completion = load_completion.LayerLoadCompletion(signal, producer, async_get=True)
    with patch.object(load_completion.torch.npu, "current_stream", return_value=consumer):
        completion.prepare()
        if wait_first:
            completion.wait()
        completion.record()
        completion.wait()
        if wait_first:
            signal.wait.assert_called_once_with(consumer)
            signal.record.assert_called_once_with(producer)
            producer.record_event.assert_not_called()
        else:
            producer.record_event.assert_called_once_with()
            consumer.wait_event.assert_called_once_with(producer.record_event.return_value)
            signal.record.assert_not_called()
        consumer.wait_stream.assert_not_called()
        completion.reset_device_event(consumer)
        completion.mark_consumed()
        completion.reset()
        assert completion._record_first is None


@pytest.mark.parametrize("last_layer,copy_result", [(True, 0), (False, 0), (True, -1)])
def test_non_reuse_async_get_drains_before_lease_release(last_layer, copy_result):
    receiver = make_receiver()
    receiver._async_get_flag = 2
    receiver._load_stream_handle = 1234
    receiver.final_layer_id = 0 if last_layer else 2
    receiver._batch_copy = Mock(return_value=copy_result)
    task = make_multi_group_load(receiver, False, (0,))
    producer = task.completion.producer_stream
    consumer = task.completion.wait.return_value

    def publish(req_id):
        assert req_id == "request"
        producer.synchronize.assert_called_once_with()

    receiver.set_finished_request = Mock(side_effect=publish)
    assert receiver._copy_gva_layers(task) is (copy_result == 0)
    if last_layer and copy_result == 0:
        receiver.set_finished_request.assert_called_once_with("request")
    else:
        receiver.set_finished_request.assert_not_called()
        producer.synchronize.assert_not_called()

    worker = LayerwiseKVPoolWorker.__new__(LayerwiseKVPoolWorker)
    worker._layer_load_completions = {0: task.completion}
    worker._device_prefetch_window = True
    worker.layerwise_offload = False
    worker._reset_layer_load_events(receiver)
    producer.synchronize.assert_called_once_with()
    consumer.synchronize.assert_not_called()
    assert receiver._pending_get_stream is None


def test_late_slot_waiter_forces_synchronous_get_before_record():
    receiver = make_receiver()
    receiver._async_get_flag = 2
    receiver._load_stream_handle = 1234
    task = make_multi_group_load(receiver, False, (0,))
    order = []
    receiver.external_slot_release_waiter = lambda layer: order.append(("release", layer))

    def copy(*args, **kwargs):
        order.append(("get", kwargs["stream"], kwargs["async_get_flag"]))
        return 0

    receiver._batch_copy = copy
    task.completion.record.side_effect = lambda: order.append(("record",))
    receiver.request_queue.put(task)
    with patch.object(load_completion.os, "_exit", side_effect=SystemExit(1)):
        receiver._handle_request(receiver.request_queue.get())
    assert order == [("release", 0), ("get", 0, 0), ("record",)]
    assert receiver._pending_get_stream is None


def test_async_get_sync_failure_does_not_publish_completion():
    receiver = make_receiver()
    receiver._async_get_flag = 2
    receiver._load_stream_handle = 1234
    receiver.final_layer_id = 0
    receiver._batch_copy = Mock(return_value=0)
    receiver.set_finished_request = Mock()
    task = make_multi_group_load(receiver, False, (0,))
    task.completion.producer_stream.synchronize.side_effect = RuntimeError("GET stream failed")

    with patch.object(load_completion.os, "_exit", side_effect=SystemExit(1)) as terminate, pytest.raises(SystemExit):
        receiver._copy_gva_layers(task)

    terminate.assert_called_once_with(1)
    receiver.set_finished_request.assert_not_called()
