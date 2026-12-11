# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Exercise the production per-layer ExternalEvent load protocol on NPU.

The consumer queues both waits before the producer records either completion.
This is the ordering needed to remove the layerwise host completion wait.
"""

import multiprocessing
import threading
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import torch_npu  # noqa: F401

from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.attention_fence import AttentionLoadGate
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
    load_done = [torch.npu.ExternalEvent() for _ in range(2)]
    kv = torch.zeros(2, device="npu", dtype=torch.int32)
    observed = torch.empty_like(kv)
    torch.npu.synchronize()

    results = []
    for step in range(3):
        completions = [LayerLoadCompletion(load_done[layer], load_stream, AttentionLoadGate()) for layer in range(2)]
        # Queue the entire forward before starting the load thread. Neither
        # layer hook may block the host waiting for a GET or an event record.
        for layer, completion in enumerate(completions):
            completion.wait()
            observed[layer].copy_(kv[layer])

        def load(completions=completions, step=step):
            torch.npu.set_device(0)
            for layer, completion in enumerate(completions):
                with torch.npu.stream(load_stream):
                    kv[layer].fill_(step * 2 + layer + 1)
                completion.record()
                assert completion.load_gate.wait()

        producer = threading.Thread(target=load)
        producer.start()
        compute_stream.synchronize()
        producer.join()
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


def _run_range_event_pipeline(result_queue: multiprocessing.Queue, kvpp: bool) -> None:
    torch.npu.set_device(0)
    num_layers = 2
    compute_stream = torch.npu.current_stream()
    get_stream, signal_stream = torch.npu.Stream(), torch.npu.Stream()
    signals = [torch.npu.ExternalEvent() for _ in range(num_layers)]
    host_events = [threading.Event() for _ in range(num_layers)] if kvpp else None
    kv = torch.zeros(num_layers, device="npu", dtype=torch.int32)
    observed = torch.empty_like(kv)
    torch.npu.synchronize()

    def build_addrs(shared, layer):
        return LayerRangeReqMeta(
            req_ids=["request"],
            layer_id=layer,
            block_ids=[layer],
            keys=[str(layer)],
            all_buffers=[[kv[layer].data_ptr()]],
            all_sizes=[[kv.element_size()]],
            all_offsets=[[layer * kv.element_size()]],
        )

    def get(keys, _buffers, sizes, _offsets):
        layer = int(keys[0])
        with torch.npu.stream(get_stream):
            kv[layer].fill_(step * num_layers + layer + 1)
        get_stream.synchronize()
        return [sum(row) for row in sizes]

    store = SimpleNamespace(set_device=lambda: torch.npu.set_device(0), batch_copy_get=get)
    receiver = KVCacheStoreLayerRecvingThread(
        store,
        SimpleNamespace(group_block_len=[[kv.element_size()] * num_layers]),
        16,
        0,
        1,
        kv.element_size(),
        threading.Event(),
        host_events,
        [],
        [],
        num_layers,
        group_builders=[SimpleNamespace(build_addrs=build_addrs)],
        abort_on_load_failure=True,
    )
    results = []
    receiver.start()
    try:
        for step in range(3):
            if host_events is not None:
                for event in host_events:
                    event.clear()
            for layer in range(num_layers):
                gate = AttentionLoadGate()
                completion = LayerLoadCompletion(signals[layer], signal_stream, gate)
                completion.wait()
                observed[layer].copy_(kv[layer])
                shared = SharedBlockData(np.array([layer]), None, ["request"], [True])
                transfer = LayerTransferTask(layer, [], shared_block_data=shared, use_key_major_ranges=True)
                receiver.add_request(LayerLoadTask((), [transfer], layer, load_gate=gate, completion=completion))
            compute_stream.synchronize()
            receiver.request_queue.join()
            receiver.raise_if_failed()
            if host_events is not None:
                assert all(event.is_set() for event in host_events)
            results.append(observed.cpu().tolist())
    finally:
        receiver.stop()
        receiver.join(timeout=5)
    result_queue.put(results)


@pytest.mark.parametrize("kvpp", [False, True])
def test_range_load_event_pipeline(kvpp: bool) -> None:
    if not torch.npu.is_available():
        pytest.skip("requires an NPU")
    context = multiprocessing.get_context("spawn")
    result_queue = context.Queue()
    process = context.Process(target=_run_range_event_pipeline, args=(result_queue, kvpp))
    process.start()
    process.join(timeout=120)
    if process.is_alive():
        process.terminate()
        process.join()
        pytest.fail("range GET completion or acknowledgement did not complete")
    assert process.exitcode == 0
    assert result_queue.get(timeout=5) == [[1, 2], [3, 4], [5, 6]]


def _run_reused_buffer_pipeline(result_queue: multiprocessing.Queue) -> None:
    """Use production hooks/threads with stream copies standing in for GET/PUT."""
    torch.npu.set_device(0)
    num_layers = 3
    compute_stream = torch.npu.current_stream()
    get_stream, put_stream, signal_stream = (torch.npu.Stream() for _ in range(3))
    kv = torch.zeros(2, device="npu", dtype=torch.int32)
    observed = torch.empty((num_layers, 2), device="npu", dtype=torch.int32)
    saved = torch.empty_like(observed)
    torch.npu.synchronize()
    save_finished = [threading.Event() for _ in range(num_layers)]
    compute_finished = [torch.npu.Event() for _ in range(num_layers)]
    release_save, save_started, later_get = (threading.Event() for _ in range(3))
    store = SimpleNamespace(set_device=lambda: torch.npu.set_device(0))
    token_database = SimpleNamespace(group_block_len=[[kv.numel() * kv.element_size()]])

    def build_addrs(shared, _layer):
        return LayerBatchReqMeta(
            req_ids=[],
            layer_id=int(shared.block_ids_arr[0]),
            gvas_array=shared.block_ids_arr,
            addr_array=np.array([kv.data_ptr()], dtype=np.int64),
            size_array=np.array([kv.numel() * kv.element_size()], dtype=np.int64),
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
        _layer_load_completions={},
        _load_done_events=[torch.npu.ExternalEvent() for _ in range(num_layers)],
        _load_done_stream=signal_stream,
        layer_load_finished_events=None,
        layer_save_finished_events=save_finished,
        sync_save_events=compute_finished,
        num_prefetch_layers=num_layers - 1,
        prefetch_layer_map={layer: (layer - 1,) for layer in range(1, num_layers)},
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

    def get(gvas, _addrs, _sizes, direction):
        assert direction == 1
        layer = int(gvas[0])
        if layer:
            later_get.set()
        with torch.npu.stream(get_stream):
            kv[0].fill_(step * 10 + layer + 1)
            kv[1].zero_()
        get_stream.synchronize()
        return 0

    def put(gvas, _addrs, _sizes, direction):
        assert direction == 0
        layer = int(gvas[0])
        if layer == 0:
            save_started.set()
            assert release_save.wait(timeout=10), "host did not submit the full forward before PUT"
        with torch.npu.stream(put_stream):
            saved[layer].copy_(kv)
        put_stream.synchronize()
        return 0

    receiver._batch_copy = get
    sender._batch_copy = put
    receiver.start()
    sender.start()
    results = []
    try:
        for step in range(3):
            release_save.clear()
            save_started.clear()
            later_get.clear()
            worker.prepare_layerwise_step(SimpleNamespace(requests=[], snapshot_batch_id=str(step)))
            # All layer names refer to the same tensor. Dispatch every layer
            # while PUT(0) is held, so GET(1) cannot have completed on the host.
            for layer in range(num_layers):
                worker.wait_for_layer_load()
                kv[1].fill_(100 + step * 10 + layer)
                observed[layer].copy_(kv)
                worker.save_kv_layer(None)
            assert save_started.wait(timeout=10)
            assert not later_get.is_set(), "a GET overwrote the shared buffer before its PUT finished"
            release_save.set()
            worker.wait_for_previous_save()
            compute_stream.synchronize()
            assert torch.equal(saved, observed)
            results.append(observed.cpu().tolist())
    finally:
        release_save.set()
        receiver.stop()
        sender.stop()
        receiver.join(timeout=5)
        sender.join(timeout=5)
    assert not receiver.is_alive() and not sender.is_alive()
    result_queue.put(results)


def test_reused_buffer_loads_do_not_block_model_dispatch() -> None:
    if not torch.npu.is_available():
        pytest.skip("requires an NPU")
    context = multiprocessing.get_context("spawn")
    result_queue = context.Queue()
    process = context.Process(target=_run_reused_buffer_pipeline, args=(result_queue,))
    process.start()
    process.join(timeout=120)
    if process.is_alive():
        process.terminate()
        process.join()
        pytest.fail("reused-buffer dispatch or transfer completion hung")
    assert process.exitcode == 0
    assert result_queue.get(timeout=5) == [
        [[step * 10 + layer + 1, 100 + step * 10 + layer] for layer in range(3)] for step in range(3)
    ]


def _run_reuse_get_failure(raises: bool, get_started, block_key: bool) -> None:
    torch.npu.set_device(0)
    signal_stream = torch.npu.Stream()
    output = torch.empty(1, device="npu")
    gate = AttentionLoadGate()
    completion = LayerLoadCompletion(torch.npu.ExternalEvent(), signal_stream, gate)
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
    completion.wait()
    output.fill_(1)
    receiver.add_request(LayerLoadTask((), transfers, 0, load_gate=gate, completion=completion))
    receiver.start()
    # Failure must terminate the process while compute is still gated. If a
    # false success signal releases it, this function returns with exit code 0.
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
