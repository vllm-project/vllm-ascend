# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Exercise the production per-layer ExternalEvent load protocol on NPU."""

import multiprocessing
import threading
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import torch_npu  # noqa: F401

from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.layerwise.kv_transfer import (
    KVCacheStoreLayerRecvingThread,
    KVCacheStoreLayerSendingThread,
)
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.layerwise.load_completion import LayerLoadCompletion
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.layerwise.metadata import (
    LayerBatchReqMeta,
    LayerLoadTask,
    LayerRangeReqMeta,
    LayerTransferTask,
    SharedBlockData,
)
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.layerwise.pool_worker import LayerwiseKVPoolWorker


def _run_two_layer_event_pipeline(result_queue: multiprocessing.Queue) -> None:
    torch.npu.set_device(0)
    compute_stream = torch.npu.current_stream()
    load_stream = torch.npu.Stream()
    signal_stream = torch.npu.SyncLaunchStream()
    load_done = [torch.npu.ExternalEvent() for _ in range(2)]
    kv = torch.zeros(2, device="npu", dtype=torch.int32)
    observed = torch.empty_like(kv)
    torch.npu.synchronize()

    results = []
    for step in range(3):
        completions = [LayerLoadCompletion(load_done[layer], signal_stream) for layer in range(2)]
        for completion in completions:
            completion.prepare()

        def load(completions=completions, step=step):
            torch.npu.set_device(0)
            for layer, completion in enumerate(completions):
                with torch.npu.stream(load_stream):
                    kv[layer].fill_(step * 2 + layer + 1)
                load_stream.synchronize()  # Synchronous GET contract, including the ready path.
                completion.record()

        producer = threading.Thread(target=load)
        producer.start()
        for layer, completion in enumerate(completions):
            completion.wait()
            observed[layer].copy_(kv[layer])
        compute_stream.synchronize()
        producer.join()
        for completion in completions:
            completion.reset_device_event(compute_stream)
        compute_stream.synchronize()
        for completion in completions:
            completion.mark_consumed()
            completion.reset()
        results.append(observed.cpu().tolist())
    result_queue.put(results)


def test_two_pending_layer_load_events() -> None:
    if not torch.npu.is_available():
        pytest.skip("requires an NPU")

    context = multiprocessing.get_context("spawn")
    result_queue = context.Queue()
    process = context.Process(target=_run_two_layer_event_pipeline, args=(result_queue,))
    process.start()
    process.join(timeout=120)
    if process.is_alive():
        process.terminate()
        process.join()
        pytest.fail("two pending layer load events did not complete")

    assert process.exitcode == 0
    assert result_queue.get(timeout=5) == [[1, 2], [3, 4], [5, 6]]


def _build_group_load_metadata(kv, block_key, group_id, shared, layer):
    group_offset = layer * kv.shape[1] + group_id
    if block_key:
        return LayerRangeReqMeta(
            req_ids=["request"],
            layer_id=layer,
            block_ids=[group_id],
            keys=[str(group_offset)],
            all_buffers=[[kv[layer, group_id].data_ptr()]],
            all_sizes=[[kv.element_size()]],
            all_offsets=[[layer * kv.element_size()]],
        )
    return LayerBatchReqMeta(
        req_ids=["request"],
        layer_id=layer,
        is_last_chunks=[True],
        gvas_array=np.array([group_offset]),
        addr_array=np.array([kv[layer, group_id].data_ptr()]),
        size_array=np.array([kv.element_size()]),
    )


def _run_group_event_pipeline(
    result_queue: multiprocessing.Queue, kvpp: bool, num_groups: int, block_key: bool
) -> None:
    torch.npu.set_device(0)
    num_layers = 2
    compute_stream = torch.npu.current_stream()
    get_stream, signal_stream = torch.npu.Stream(), torch.npu.SyncLaunchStream()
    signals = [torch.npu.ExternalEvent() for _ in range(num_layers)]
    host_events = [threading.Event() for _ in range(num_layers)] if kvpp else None
    kv = torch.zeros((num_layers, num_groups), device="npu", dtype=torch.int32)
    observed = torch.empty_like(kv)
    torch.npu.synchronize()

    def copy(indices):
        with torch.npu.stream(get_stream):
            for group_offset in indices:
                layer, group_id = divmod(group_offset, num_groups)
                kv[layer, group_id].fill_(step * num_layers * num_groups + group_offset + 1)
        get_stream.synchronize()

    def get(keys, _buffers, sizes, _offsets):
        copy([int(key) for key in keys])
        return [sum(row) for row in sizes]

    def get_gva(gvas, _addrs, _sizes, direction):
        assert direction == 1
        copy(gvas)
        return 0

    store = SimpleNamespace(
        set_device=lambda: torch.npu.set_device(0), batch_copy_get=get, store=SimpleNamespace(batch_copy=get_gva)
    )
    receiver = KVCacheStoreLayerRecvingThread(
        store,
        SimpleNamespace(group_block_len=[[kv.element_size()] * num_layers for _ in range(num_groups)]),
        16,
        0,
        1,
        kv.element_size(),
        threading.Event(),
        host_events,
        [],
        [],
        num_layers,
        group_builders=[
            SimpleNamespace(build_addrs=partial(_build_group_load_metadata, kv, block_key, group_id))
            for group_id in range(num_groups)
        ],
        abort_on_load_failure=True,
    )
    results = []
    receiver.start()
    try:
        for step in range(3):
            completions = []
            if host_events is not None:
                for event in host_events:
                    event.clear()
            for layer in range(num_layers):
                completion = LayerLoadCompletion(signals[layer], signal_stream)
                completion.prepare()
                completions.append(completion)
                shared = SharedBlockData(np.array([layer]), None, ["request"], [True])
                transfers = [
                    LayerTransferTask(
                        layer,
                        [],
                        shared_block_data=shared,
                        group_id=group_id,
                        layer_idx_in_group=layer,
                        use_key_major_ranges=block_key,
                    )
                    for group_id in range(num_groups)
                ]
                receiver.add_request(LayerLoadTask((), transfers, layer, completion=completion))
                completion.wait()
                observed[layer].copy_(kv[layer])
            compute_stream.synchronize()
            receiver.request_queue.join()
            receiver.raise_if_failed()
            for completion in completions:
                completion.reset_device_event(compute_stream)
            compute_stream.synchronize()
            for completion in completions:
                completion.mark_consumed()
                completion.reset()
            if host_events is not None:
                assert all(event.is_set() for event in host_events)
            results.append(observed.flatten().cpu().tolist())
    finally:
        receiver.stop()
        receiver.join(timeout=5)
    result_queue.put(results)


@pytest.mark.parametrize("kvpp", [False, True])
@pytest.mark.parametrize("num_groups", [1, 2])
@pytest.mark.parametrize("block_key", [False, True])
def test_group_load_event_pipeline(kvpp: bool, num_groups: int, block_key: bool) -> None:
    if not torch.npu.is_available():
        pytest.skip("requires an NPU")
    context = multiprocessing.get_context("spawn")
    result_queue = context.Queue()
    process = context.Process(target=_run_group_event_pipeline, args=(result_queue, kvpp, num_groups, block_key))
    process.start()
    process.join(timeout=120)
    if process.is_alive():
        process.terminate()
        process.join()
        pytest.fail("group GET completion did not finish")
    assert process.exitcode == 0
    assert result_queue.get(timeout=5) == [
        list(range(step * 2 * num_groups + 1, (step + 1) * 2 * num_groups + 1)) for step in range(3)
    ]


def _run_reused_buffer_pipeline(result_queue: multiprocessing.Queue, buffers: int) -> None:
    """Use production hooks/threads with stream copies standing in for GET/PUT."""
    torch.npu.set_device(0)
    load_wait_stream = torch.npu.Stream()
    num_layers = 48
    compute_stream = torch.npu.current_stream()
    get_stream, put_stream = torch.npu.Stream(), torch.npu.Stream()
    signal_stream = torch.npu.SyncLaunchStream()
    slots = torch.zeros((buffers, 2), device="npu", dtype=torch.int32)
    slot_bytes = slots[0].numel() * slots.element_size()
    observed = torch.empty((num_layers, 2), device="npu", dtype=torch.int32)
    saved = torch.empty_like(observed)
    torch.npu.synchronize()
    save_finished = [threading.Event() for _ in range(num_layers)]
    compute_finished = [torch.npu.Event() for _ in range(num_layers)]
    release_save, save_started, later_get = (threading.Event() for _ in range(3))
    next_load_started, next_load_finished = (threading.Event() for _ in range(2))
    transfer_timeout_seconds = 10
    store = SimpleNamespace(set_device=lambda: torch.npu.set_device(0))
    token_database = SimpleNamespace(group_block_len=[[slot_bytes]])

    def build_addrs(shared, _layer):
        kv = slots[int(shared.block_ids_arr[0]) % buffers]
        return LayerBatchReqMeta(
            req_ids=[],
            layer_id=int(shared.block_ids_arr[0]),
            gvas_array=shared.block_ids_arr,
            addr_array=np.array([kv.data_ptr()], dtype=np.int64),
            size_array=np.array([slot_bytes], dtype=np.int64),
        )

    builder = SimpleNamespace(build_addrs=build_addrs)
    sender = KVCacheStoreLayerSendingThread(
        store,
        token_database,
        16,
        0,
        1,
        8,
        threading.Event(),
        num_layers,
        save_finished,
        compute_finished,
        group_builders=[builder],
    )
    receiver = KVCacheStoreLayerRecvingThread(
        store,
        token_database,
        16,
        0,
        1,
        8,
        threading.Event(),
        None,
        save_finished,
        compute_finished,
        num_layers,
        group_builders=[builder],
        save_failure_checker=sender.raise_if_failed,
        abort_on_load_failure=True,
    )
    worker = LayerwiseKVPoolWorker.__new__(LayerwiseKVPoolWorker)
    worker.__dict__.update(
        num_layers=num_layers,
        pp_size=1,
        tp_size=1,
        pcp_size=1,
        current_layer=0,
        _device_prefetch_window=True,
        use_layerwise=True,
        use_layerwise_transfer=True,
        use_block_key_layerwise=False,
        block_key_hybrid=False,
        layerwise_offload=True,
        use_kvpp=False,
        has_shared_kv=False,
        can_put=True,
        kv_role="kv_both",
        _attention_saved_layers=set(),
        _layer_load_completions={
            layer: LayerLoadCompletion(torch.npu.ExternalEvent(), signal_stream, load_wait_stream)
            for layer in range(num_layers)
        },
        layer_load_finished_events=None,
        layer_save_finished_events=save_finished,
        sync_save_events=compute_finished,
        num_prefetch_layers=2,
        prefetch_layer_map={layer: (layer - buffers,) for layer in range(buffers, num_layers)},
        kv_recv_thread=receiver,
        kv_send_thread=sender,
        external_slot_release_waiter=None,
        _invalid_block_ids=set(),
        _failed_requests=set(),
        _invalid_block_ids_lock=threading.Lock(),
        _save_disabled=sender.save_disabled,
        layerwise_backend=SimpleNamespace(fence_drains_recv=lambda: False, send_fence_backlog=lambda: 0),
    )
    receiver.save_disabled = worker._save_disabled

    def prepare(_requests, **_kwargs):
        worker.layer_load_tasks = []
        worker.layer_save_tasks = []
        for layer in range(num_layers):
            shared = SharedBlockData(np.array([layer], dtype=np.int64), None, [], [])
            worker.layer_load_tasks.append([LayerTransferTask(layer, [], shared_block_data=shared)])
            worker.layer_save_tasks.append([LayerTransferTask(layer, [], shared_block_data=shared)])

    worker.process_layer_data = prepare
    step = 0

    def get(gvas, _addrs, _sizes, direction, *, uses_scheduler_lease):
        assert not uses_scheduler_lease
        assert direction == 1
        layer = int(gvas[0])
        kv = slots[layer % buffers]
        if layer >= buffers:
            later_get.set()
        with torch.npu.stream(get_stream):
            kv[0].fill_(step * 1000 + layer + 1)
            kv[1].zero_()
        get_stream.synchronize()
        return 0

    def put(gvas, _addrs, _sizes, direction):
        assert direction == 0
        layer = int(gvas[0])
        if layer == 0:
            save_started.set()
            assert release_save.wait(timeout=transfer_timeout_seconds), "controller did not release PUT(0)"
        with torch.npu.stream(put_stream):
            saved[layer].copy_(slots[layer % buffers])
        put_stream.synchronize()
        return 0

    def release_first_save():
        try:
            assert save_started.wait(timeout=transfer_timeout_seconds), "PUT(0) did not start"
            assert next_load_started.wait(timeout=transfer_timeout_seconds), "host did not request the first slot reuse"
            assert next_load_finished.wait(timeout=transfer_timeout_seconds), "host blocked on slot reuse"
            assert not later_get.is_set(), "a GET overwrote the shared buffer before its PUT finished"
        finally:
            release_save.set()

    receiver._batch_copy = get
    sender._batch_copy = put
    receiver.start()
    sender.start()
    results = []
    try:
        for step in range(32):
            release_save.clear()
            save_started.clear()
            later_get.clear()
            next_load_started.clear()
            next_load_finished.clear()
            worker.prepare_layerwise_step(
                SimpleNamespace(requests=[], snapshot_batch_id=str(step), scheduler_gva_read_lease=None)
            )
            with ThreadPoolExecutor(max_workers=1) as controller:
                release_future = controller.submit(release_first_save)
                try:
                    for layer in range(num_layers):
                        if layer == buffers:
                            next_load_started.set()
                        worker.wait_for_layer_load()
                        if layer == buffers:
                            next_load_finished.set()
                        kv = slots[layer % buffers]
                        kv[1].fill_(100 + step * 1000 + layer)
                        observed[layer].copy_(kv)
                        worker.save_kv_layer(None)
                    release_future.result(timeout=transfer_timeout_seconds)
                finally:
                    release_save.set()
            worker.wait_for_previous_save()
            compute_stream.synchronize()
            assert torch.equal(saved, observed)
            assert observed.cpu().tolist() == [
                [step * 1000 + layer + 1, 100 + step * 1000 + layer] for layer in range(num_layers)
            ]
            results.append(step)
    finally:
        release_save.set()
        receiver.stop()
        sender.stop()
        receiver.join(timeout=5)
        sender.join(timeout=5)
    assert not receiver.is_alive() and not sender.is_alive()
    result_queue.put(results)


@pytest.mark.parametrize("buffers", [1, 4])
def test_reused_buffer_loads_wait_for_save_before_overwrite(buffers: int) -> None:
    if not torch.npu.is_available():
        pytest.skip("requires an NPU")
    context = multiprocessing.get_context("spawn")
    result_queue = context.Queue()
    process = context.Process(target=_run_reused_buffer_pipeline, args=(result_queue, buffers))
    process.start()
    process.join(timeout=120)
    if process.is_alive():
        process.terminate()
        process.join()
        pytest.fail("reused-buffer dispatch or transfer completion hung")
    assert process.exitcode == 0
    assert result_queue.get(timeout=5) == list(range(32))


def _run_reuse_get_failure(raises: bool, get_started, block_key: bool) -> None:
    torch.npu.set_device(0)
    signal_stream = torch.npu.SyncLaunchStream()
    output = torch.empty(1, device="npu")
    completion = LayerLoadCompletion(torch.npu.ExternalEvent(), signal_stream, torch.npu.Stream())
    completion.prepare()
    receiver = KVCacheStoreLayerRecvingThread(
        SimpleNamespace(set_device=lambda: torch.npu.set_device(0)),
        SimpleNamespace(group_block_len=[[8]]),
        16,
        0,
        1,
        8,
        threading.Event(),
        None,
        [],
        [],
        1,
        group_builders=[SimpleNamespace()],
        abort_on_load_failure=True,
    )

    def fail(*_args):
        get_started.set()
        if raises:
            raise RuntimeError("injected reused-buffer GET failure")
        return [-1] if block_key else False

    receiver._copy_gva_layers = fail
    transfers = []
    if block_key:
        receiver.group_builders[0].build_addrs = lambda _shared, _layer: LayerRangeReqMeta(
            req_ids=[],
            layer_id=0,
            block_ids=[7],
            keys=["key"],
            all_buffers=[[output.data_ptr()]],
            all_sizes=[[output.element_size()]],
            all_offsets=[[0]],
        )
        receiver.m_store.batch_copy_get = fail
        shared = SharedBlockData(np.array([7]), None, [], [])
        transfers = [LayerTransferTask(0, [], shared_block_data=shared, use_key_major_ranges=True)]
    receiver.add_request(LayerLoadTask((), transfers, 0, completion=completion))
    receiver.start()
    completion.wait()
    output.fill_(1)
    # A failed GET must terminate the worker before publishing its record.
    torch.npu.synchronize()
    receiver.stop()
    receiver.join(timeout=5)


@pytest.mark.parametrize("raises", [False, True])
@pytest.mark.parametrize("block_key", [False, True])
def test_reuse_get_failure_exits_without_releasing_device_wait(raises, block_key) -> None:
    if not torch.npu.is_available():
        pytest.skip("requires an NPU")
    context = multiprocessing.get_context("spawn")
    get_started = context.Event()
    process = context.Process(target=_run_reuse_get_failure, args=(raises, get_started, block_key))
    process.start()
    process.join(timeout=120)
    if process.is_alive():
        process.terminate()
        process.join()
        pytest.fail("failed reused-buffer GET left an unserviceable device wait")
    assert get_started.is_set(), "child failed before exercising GET failure handling"
    assert process.exitcode == 1


def _run_async_reset_pipeline(result_queue: multiprocessing.Queue, multi_group: bool) -> None:
    torch.npu.set_device(0)
    streams = [torch.npu.Stream(), torch.npu.Stream()]
    signal_stream, get_stream = torch.npu.SyncLaunchStream(), torch.npu.Stream()
    kv = torch.zeros(1, device="npu", dtype=torch.int32)
    observed = torch.empty(16, device="npu", dtype=torch.int32)
    torch.npu.synchronize()
    receiver = KVCacheStoreLayerRecvingThread(
        SimpleNamespace(set_device=lambda: torch.npu.set_device(0)),
        SimpleNamespace(group_block_len=[[4]]),
        16,
        0,
        1,
        4,
        threading.Event(),
        None,
        [],
        [],
        1,
        group_builders=[SimpleNamespace()],
    )
    worker = LayerwiseKVPoolWorker.__new__(LayerwiseKVPoolWorker)
    worker.kv_recv_thread = receiver
    worker._device_prefetch_window = True
    receiver.abort_on_load_failure = multi_group
    worker.num_kv_cache_groups = 6 if multi_group else 1
    worker.layerwise_offload = False
    worker.dflash_draft_layer_names = frozenset()
    worker.use_kvpp = False
    completion = LayerLoadCompletion(torch.npu.ExternalEvent(), signal_stream, torch.npu.Stream())
    worker._layer_load_completions = {0: completion}

    def get(_data):
        with torch.npu.stream(get_stream):
            kv.fill_(step + 1)
        get_stream.synchronize()
        return True

    receiver._copy_gva_layers = get
    receiver.start()
    try:
        for step in range(16):
            # Reuse the same buffer and event with no host sync between steps.
            with torch.npu.stream(streams[(step // 2) % 2]):
                completion.reset()
                completion.prepare()
                receiver.add_request(LayerLoadTask((), [], 0, completion=completion))
                completion.wait()
                observed[step : step + 1].copy_(kv)
                worker._finish_npu_layer_loads()
                assert receiver._previous_load_reset is not None
                if step % 3 == 0:
                    completion.reset()
                    worker._finish_npu_layer_loads()
                    assert receiver._previous_load_reset is not None
        receiver.wait_for_load_reset()
        result_queue.put(observed.cpu().tolist())
    finally:
        receiver.stop()
        receiver.join(timeout=5)


@pytest.mark.parametrize("multi_group", [False, True])
def test_async_reset_reuses_one_signal_across_streams(multi_group: bool) -> None:
    if not torch.npu.is_available():
        pytest.skip("requires an NPU")
    context = multiprocessing.get_context("spawn")
    results = context.Queue()
    process = context.Process(target=_run_async_reset_pipeline, args=(results, multi_group))
    process.start()
    process.join(timeout=120)
    if process.is_alive():
        process.kill()
        process.join()
        pytest.fail("asynchronous reset pipeline did not finish")
    assert process.exitcode == 0
    assert results.get(timeout=5) == list(range(1, 17))
