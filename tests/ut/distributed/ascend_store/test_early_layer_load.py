# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.

import threading
from queue import Queue
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
import torch
from vllm.distributed.kv_transfer.kv_connector.v1.multi_connector import MultiKVConnectorMetadata

import tests.ut.distributed.ascend_store._mock_deps  # noqa: F401
from vllm_ascend.distributed.kv_transfer.ascend_multi_connector import AscendMultiConnector
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.ascend_store_connector import AscendStoreConnector
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.layerwise.kv_transfer import (
    KVCacheStoreLayerRecvingThread,
)
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.layerwise.metadata import (
    LayerBatchReqMeta,
    LayerBlockRange,
    LayerLoadTask,
    LayerTransferTask,
    SharedBlockData,
)
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.layerwise.planes.gva import GvaDataPlane
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.layerwise.pool_worker import LayerwiseKVPoolWorker


@pytest.fixture
def worker():
    worker = LayerwiseKVPoolWorker.__new__(LayerwiseKVPoolWorker)
    worker._allow_early_layer_load = True
    worker._first_load_layer = 1
    worker._early_layer_load = None
    worker._step_load_keys = {"leased"}
    worker._reused_layers_by_group = {0: {2}}
    worker.prefetch_layer_map = {}
    worker.use_kvpp = worker.layerwise_offload = worker.block_key_hybrid = False
    worker.use_layerwise_transfer = True
    worker.use_block_key_layerwise = False
    worker.pp_size = 1
    worker._enable_early_tail_save = False
    worker.num_layers = 3
    worker.current_layer = 1
    worker.next_layer_to_submit = 0
    worker.num_prefetch_layers = 0
    worker.layer_load_tasks = [[], [], []]
    worker.layer_load_finished_events = [threading.Event() for _ in range(3)]
    worker.kv_recv_thread = MagicMock(spec=KVCacheStoreLayerRecvingThread)
    worker.external_slot_release_waiter = None
    worker._groups_for_layerwise_transfer = lambda _: [(0, 1)]

    def build_load(requests, layer, group, group_layer):
        if requests:
            worker.layer_load_tasks[layer].append(
                LayerTransferTask(
                    layer, [LayerBlockRange(requests[0], 0, 1)], group_id=group, layer_idx_in_group=group_layer
                )
            )

    worker._process_load_for_layer_batch = MagicMock(side_effect=build_load)
    worker.kv_recv_thread.build_shared_data.return_value = SharedBlockData(
        np.array([5]), np.array([200]), ["request"], [False]
    )
    return worker


def test_prepare_enqueues_snapshot_before_save_and_attention_does_not_enqueue_again(worker):
    plane = GvaDataPlane(worker)
    request = SimpleNamespace(req_id="request")
    calls = []
    plane._prepare_load_gvas = MagicMock(side_effect=lambda _: calls.append("lease"))
    scratch = worker.kv_recv_thread.build_shared_data.return_value
    scratch_ids, scratch_gvas = scratch.block_ids_arr, scratch.block_gvas_arr

    def enqueue(task):
        calls.append("enqueue")
        worker.layer_load_finished_events[task.layer_id].set()

    def allocate(_):
        calls.append("save")
        # Simulate a different group selection overwriting the builder scratch.
        scratch_ids[:] = 65
        scratch_gvas[:] = 620

    worker.kv_recv_thread.add_request.side_effect = enqueue
    plane._alloc_gvas_for_save = MagicMock(side_effect=allocate)
    with patch.object(torch, "npu", SimpleNamespace(Event=MagicMock())) as npu:
        plane.prepare_sessions([request])
        task = worker.kv_recv_thread.add_request.call_args.args[0]
        assert task.compute_boundary is npu.Event.return_value
        npu.Event.return_value.record.assert_called_once()
    shared = task.transfer_tasks[0].shared_block_data
    assert calls == ["lease", "enqueue", "save"]
    assert task.layer_id == 1
    assert task.transfer_tasks[0].block_ranges == []
    assert shared.block_ids_arr.tolist() == [5] and shared.block_gvas_arr.tolist() == [200]
    worker.wait_for_layer_load()
    worker.kv_recv_thread.add_request.assert_called_once()
    assert worker.next_layer_to_submit == 2
    assert not worker.layer_load_finished_events[1].is_set()


@pytest.mark.parametrize("skip_case", ["reuse", "no-lease", "no-rows", "kvpp"])
def test_unsafe_or_empty_first_layer_uses_normal_attention_path(worker, skip_case):
    if skip_case == "reuse":
        worker.prefetch_layer_map[1] = (0,)
    elif skip_case == "no-lease":
        worker._step_load_keys.clear()
    elif skip_case == "kvpp":
        worker.use_kvpp = True
    requests = [] if skip_case == "no-rows" else [SimpleNamespace(req_id="request")]
    worker._submit_first_layer_load(requests)
    worker.kv_recv_thread.add_request.assert_not_called()
    assert worker.layer_load_tasks == [[], [], []]


def test_early_failure_is_reported_once_when_step_did_not_enter_attention(worker):
    request = SimpleNamespace(req_id="request", can_save=True)
    with patch.object(torch, "npu", SimpleNamespace(Event=MagicMock())):
        worker._submit_first_layer_load([request])
    task = worker.kv_recv_thread.add_request.call_args.args[0]

    # Exercise the real receive dispatch using the failed copy result.
    receiver = KVCacheStoreLayerRecvingThread.__new__(KVCacheStoreLayerRecvingThread)
    receiver._copy_gva_layers = MagicMock(return_value=False)
    receiver._mark_failed_requests = MagicMock()
    receiver.layer_load_finished_events = worker.layer_load_finished_events
    receiver.load_disabled = threading.Event()
    receiver.request_queue = Queue()
    receiver.request_queue.put(task)
    receiver._handle_request(receiver.request_queue.get())
    assert receiver.load_disabled.is_set() and task.early_load_failed.is_set()
    receiver._mark_failed_requests.assert_not_called()

    # The host reports failure via the original request after preparation.
    worker.finish_early_layer_load()
    worker.finish_early_layer_load()
    worker.kv_recv_thread._mark_failed_requests.assert_called_once_with([request])
    assert worker._early_layer_load is None and not worker.layer_load_finished_events[1].is_set()


def test_one_unbound_group_defers_every_first_layer_group(worker):
    build_shared = worker.kv_recv_thread.build_shared_data
    build_shared.side_effect = [build_shared.return_value, None]
    worker._groups_for_layerwise_transfer = lambda _: [(0, 1), (1, 0)]
    worker._submit_first_layer_load([SimpleNamespace(req_id="request")])
    assert build_shared.call_count == 2
    assert not worker.layer_load_tasks[1]
    assert worker._early_layer_load is None
    worker.kv_recv_thread.add_request.assert_not_called()


@pytest.mark.parametrize(
    ("sibling", "role", "safe_sibling"),
    [
        ("MooncakeConnectorV2", "kv_producer", True),
        ("MooncakePushConnector", "kv_producer", True),
        ("MooncakeConnectorV2", "kv_consumer", False),
        ("MooncakePushConnector", "kv_consumer", False),
        ("MooncakeConnectorV2", "kv_both", False),
        ("MooncakePushConnector", "kv_both", False),
        ("MooncakePullConnector", "kv_producer", False),
        ("HiSparseConnector", "kv_producer", False),
    ],
)
def test_store_prepares_after_all_composite_children_bind_only_with_safe_sibling(sibling, role, safe_sibling):
    calls = []
    store = AscendStoreConnector.__new__(AscendStoreConnector)
    store.use_layerwise = True
    store.layerwise_data_plane = "gva"
    store.connector_worker = SimpleNamespace(prepare_layerwise_step=lambda _: calls.append("store prepare"))
    other = SimpleNamespace(bind_connector_metadata=lambda _: calls.append("sibling bind"))
    multi = AscendMultiConnector.__new__(AscendMultiConnector)
    multi._deferred_layerwise_stores = []
    multi._connectors = [store, other]
    multi._configure_layerwise_early_load(
        [
            {"kv_connector": "AscendStoreConnector", "kv_role": "kv_producer"},
            {"kv_connector": sibling, "kv_role": role},
        ]
    )
    metadata = MultiKVConnectorMetadata((SimpleNamespace(), SimpleNamespace()))
    multi.bind_connector_metadata(metadata)
    expected = ["sibling bind", "store prepare"] if safe_sibling else ["store prepare", "sibling bind"]
    assert store.connector_worker._allow_early_layer_load == safe_sibling
    assert calls == expected


def test_build_shared_load_data_reuses_early_layer_snapshot(worker):
    request = SimpleNamespace(req_id="request")
    worker.num_kv_cache_groups = 1
    with patch.object(torch, "npu", SimpleNamespace(Event=MagicMock())):
        worker._submit_first_layer_load([request])
    worker._process_load_for_layer_batch([request], 2, 0, 2)

    worker._build_shared_load_data()

    worker.kv_recv_thread.build_shared_data.assert_called_once()
    early_shared = worker._early_layer_load.transfer_tasks[0].shared_block_data
    assert worker.layer_load_tasks[1][0].shared_block_data is early_shared
    assert worker.layer_load_tasks[2][0].shared_block_data is early_shared


def test_copy_gva_layers_synchronizes_compute_boundary_without_early_flag():
    calls = []
    boundary = MagicMock()
    boundary.synchronize.side_effect = lambda: calls.append("sync")

    receiver = KVCacheStoreLayerRecvingThread.__new__(KVCacheStoreLayerRecvingThread)
    receiver.load_disabled = threading.Event()
    receiver.external_slot_release_waiter = None
    receiver.layer_load_finished_events = [threading.Event()]
    receiver.final_layer_id = 1
    receiver.group_builders = None
    receiver.layer_batch_builder = MagicMock()
    receiver.layer_batch_builder.build_addrs.return_value = LayerBatchReqMeta(
        req_ids=["request"],
        layer_id=0,
        is_last_chunks=[False],
        addr_array=np.array([100]),
        size_array=np.array([64]),
        gvas_array=np.array([200]),
    )
    receiver._batch_copy = MagicMock(side_effect=lambda *_: calls.append("copy") or 0)

    shared = SharedBlockData(np.array([5]), np.array([200]), ["request"], [False])
    task = LayerLoadTask(
        wait_for_save_layers=(),
        transfer_tasks=[LayerTransferTask(0, [], shared_block_data=shared)],
        layer_id=0,
        compute_boundary=boundary,
        early_load_failed=None,
    )

    assert receiver._copy_gva_layers(task) is True
    assert calls == ["sync", "copy"]
