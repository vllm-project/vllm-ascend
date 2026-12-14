# SPDX-License-Identifier: Apache-2.0
"""CPU coverage of controller ownership across forward and legacy worker hooks."""

import copy
import queue
import threading
from collections import defaultdict
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake_v1.common.protocol import LayerMetadata
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake_v1.layerwise import step as step_module
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake_v1.layerwise import worker as worker_module
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake_v1.layerwise.protocol import (
    MooncakeLayerwiseConnectorMetadata,
)
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake_v1.layerwise.threads import KVCacheSendingLayerThread
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake_v1.layerwise.worker import (
    MooncakeLayerwiseConnectorWorker,
)


class _Event:
    def __init__(self):
        self.records = 0

    def record(self):
        self.records += 1


def _install_layer_storage(worker, first_layer, *, address, slot):
    thread = KVCacheSendingLayerThread.__new__(KVCacheSendingLayerThread)
    thread.send_queue = queue.Queue()
    worker.kv_send_layer_thread = thread
    worker.index_to_name = defaultdict(list, {0: [first_layer], 1: ["mtp.layer1"]})
    worker.layer_metadata = {name: LayerMetadata([0], [address], [128], [1]) for name in (first_layer, "mtp.layer1")}
    worker.layer_storage_slots = {0: (slot,), 1: (slot,)}
    worker.storage_send_done_events = [threading.Event() for _ in range(slot + 1)]
    worker._pending_reuse_layers = set()
    worker._storage_send_errors = {}


def _metadata(local_blocks=(2, 3), *, request_id="req"):
    metadata = MooncakeLayerwiseConnectorMetadata()
    metadata.add_new_req(
        request_id,
        [list(local_blocks)],
        {
            "remote_block_ids": [[7]],
            "remote_block_size": [256],
            "remote_tp_size": 1,
            "remote_pcp_size": 1,
            "remote_dcp_size": 1,
            "remote_host": "decoder",
            "remote_port": 30000,
            "remote_engine_id": "decoder-engine",
            "do_virtual": False,
        },
        prompt_len=256,
        local_computed_tokens=256,
    )
    return metadata


@pytest.fixture
def worker(monkeypatch):
    monkeypatch.setattr(step_module.torch.npu, "Event", _Event)
    worker = MooncakeLayerwiseConnectorWorker.__new__(MooncakeLayerwiseConnectorWorker)
    worker.vllm_config = SimpleNamespace(
        kv_transfer_config=SimpleNamespace(is_kv_producer=True, is_kv_consumer=False),
    )
    worker.num_kv_cache_groups = 1
    worker.kv_cache_specs = [SimpleNamespace(block_size=128)]
    worker.block_size = [128]
    worker.kernel_block_size_scale = [1]
    worker.tp_size = worker.pcp_size = worker.dcp_size = 1
    worker.tp_rank = worker.pcp_rank = worker.dcp_rank = 0
    worker.total_num_kv_heads = 1
    worker.use_mla = False
    worker.pd_head_ratio = 1
    worker.total_layers = 2
    worker.current_layer = 0
    worker.attn_resharding_group_idx = set()
    worker.sparse_sfa_c8_layers = set()
    worker.enable_c8_quant = worker.enable_kv_quant = False
    worker._cache_write_events = [None, None]
    worker._layerwise_step_plan = None
    worker._layerwise_step_controller = None
    _install_layer_storage(worker, "layer0", address=1000, slot=0)
    worker.storage_send_done_events[0].set()

    def update_decoder_info(_req_id, req_meta):
        req_meta.remote_te_rpc_port = 1234
        return req_meta

    monkeypatch.setattr(worker, "update_decoder_info", update_decoder_info)
    return worker


def _assert_live_storage(controller, worker):
    assert controller.layer_storage_slots is worker.layer_storage_slots
    assert controller.storage_send_done_events is worker.storage_send_done_events
    assert controller._pending_reuse_layers is worker._pending_reuse_layers
    assert controller._storage_send_errors is worker._storage_send_errors


def _save_written_layer(worker, metadata, layer_idx, layer_name):
    worker.on_kv_cache_written(layer_name)
    event = worker._cache_write_events[layer_idx]
    worker.save_kv_layer(layer_name, [], None, metadata)
    task = worker.kv_send_layer_thread.send_queue.get_nowait()
    assert task.wait_event is event
    assert event.records == 1
    assert task.layer_idx == layer_idx
    return task


def test_controller_is_reused_until_next_forward_including_mtp(worker, monkeypatch):
    make_controller = Mock(wraps=worker._new_layerwise_step_controller)
    monkeypatch.setattr(worker, "_new_layerwise_step_controller", make_controller)
    previous_controller = None
    previous_events = None
    for _ in range(2):
        metadata = _metadata()
        worker.prepare_layerwise_step(metadata)
        controller = worker._layerwise_step_controller
        assert controller is not previous_controller
        assert worker.current_layer == controller.current_layer == 0
        assert worker._cache_write_events is controller._cache_write_events
        assert worker._cache_write_events is not previous_events
        assert worker._cache_write_events == [None, None]
        for layer_idx, layer_name in enumerate(("layer0", "mtp.layer1")):
            _save_written_layer(worker, metadata, layer_idx, layer_name)
            assert worker.current_layer == controller.current_layer == layer_idx + 1
            assert worker._layerwise_step_controller is controller
            assert worker._cache_write_events[layer_idx] is None
            worker.start_load_kv(metadata)
            assert worker.current_layer == layer_idx + 1
            worker._complete_layer_reuse(layer_idx, None)
        assert metadata.requests["req"].remote_block_ids == [[7]]
        assert metadata.requests["req"].remote_te_rpc_port is None
        previous_controller = controller
        previous_events = worker._cache_write_events
    assert make_controller.call_count == 2


def test_next_forward_refreshes_replaced_worker_dependencies(worker):
    worker.prepare_layerwise_step(_metadata())
    previous_controller = worker._layerwise_step_controller
    previous_queue = worker.kv_send_layer_thread.send_queue
    _install_layer_storage(worker, "replacement.layer0", address=2000, slot=1)
    metadata = _metadata()
    worker.prepare_layerwise_step(metadata)
    controller = worker._layerwise_step_controller
    assert controller is not previous_controller
    assert controller.layer_metadata is worker.layer_metadata
    _assert_live_storage(controller, worker)
    task = _save_written_layer(worker, metadata, 0, "replacement.layer0")
    assert previous_queue.empty()
    assert task.layer_name == "replacement.layer0"
    assert worker._pending_reuse_layers == {0}


@pytest.mark.parametrize("producer,has_requests", [(True, False), (False, False), (False, True)])
def test_inactive_forward_discards_old_state_without_controller(worker, monkeypatch, producer, has_requests):
    worker.prepare_layerwise_step(_metadata())
    worker.current_layer = 2
    worker._cache_write_events[0] = _Event()
    worker.vllm_config.kv_transfer_config = SimpleNamespace(is_kv_producer=producer, is_kv_consumer=not producer)
    metadata = _metadata() if has_requests else MooncakeLayerwiseConnectorMetadata()
    make_controller = Mock(side_effect=AssertionError("inactive step constructed a controller"))
    monkeypatch.setattr(worker, "_new_layerwise_step_controller", make_controller)
    worker.prepare_layerwise_step(metadata)
    worker.on_kv_cache_written("not-a-layer")
    worker.save_kv_layer("not-a-layer", [], None, metadata)
    assert worker.current_layer == 0
    assert worker._cache_write_events == [None, None]
    assert worker._layerwise_step_controller is None
    assert worker.kv_send_layer_thread.send_queue.empty()
    make_controller.assert_not_called()
    if not producer:
        assert worker._layerwise_step_plan.requests is metadata.requests
        worker.virtual_request = set()
        worker.request_map = {}
        worker._recving_metadata = {}
        worker.kv_recv_layer_thread = SimpleNamespace()
        monkeypatch.setattr(worker_module, "get_external_request_id", lambda req_id: req_id)
        worker.start_load_kv(metadata)
        assert worker._recving_metadata == metadata.requests


def test_prepare_copies_request_once_and_preserves_apply_replay(worker, monkeypatch):
    metadata = _metadata()
    original = metadata.requests["req"]
    snapshot = copy.deepcopy(original)
    deepcopy = Mock(wraps=copy.deepcopy)
    monkeypatch.setattr(step_module.copy, "deepcopy", deepcopy)
    worker.prepare_layerwise_step(metadata)
    deepcopy.assert_called_once_with(original)
    plan = worker._layerwise_step_plan
    planned = plan.requests["req"]
    assert original == snapshot
    assert planned is not original
    assert planned.remote_block_ids == [[14, 15]]
    assert planned.chunk_finish is True
    assert original.chunk_finish is False
    assert plan.aligned_remote_block_ids == [(original, {0: [14, 15]}, [True])]
    planned.local_block_ids[0].append(99)
    assert original.local_block_ids == [[2, 3]]
    worker._layerwise_step_controller.apply(plan, metadata)
    assert original.remote_block_ids == [[14, 15]]
    assert original.chunk_finish is True
    assert original.remote_block_ids[0] is not planned.remote_block_ids[0]
    assert metadata.requests["req"] is planned


def test_controller_keeps_live_reuse_and_event_references(worker):
    metadata = _metadata()
    worker.prepare_layerwise_step(metadata)
    controller = worker._layerwise_step_controller
    _assert_live_storage(controller, worker)
    assert worker._cache_write_events is controller._cache_write_events
    _save_written_layer(worker, metadata, 0, "layer0")
    assert controller._pending_reuse_layers == {0}
    assert not controller.storage_send_done_events[0].is_set()
    worker._complete_layer_reuse(0, "transfer failed")
    assert controller._pending_reuse_layers == set()
    assert controller._storage_send_errors == {0: "transfer failed"}
    assert controller.storage_send_done_events[0].is_set()


def test_legacy_direct_hooks_keep_worker_state_and_accept_fresh_metadata(worker):
    for layer_idx, layer_name in enumerate(("layer0", "mtp.layer1")):
        metadata = _metadata(local_blocks=(layer_idx + 2,), request_id=f"req-{layer_idx}")
        task = _save_written_layer(worker, metadata, layer_idx, layer_name)
        assert list(task.send_request) == [f"req-{layer_idx}"]
        assert metadata.requests[f"req-{layer_idx}"].remote_te_rpc_port is None
        assert worker.current_layer == layer_idx + 1
        assert worker._layerwise_step_controller is None
        assert worker._layerwise_step_plan is None


def test_legacy_direct_save_without_early_hook_records_fallback_event(worker):
    worker.save_kv_layer("layer0", [], None, _metadata())
    task = worker.kv_send_layer_thread.send_queue.get_nowait()
    assert isinstance(task.wait_event, _Event)
    assert task.wait_event.records == 1
    assert worker.current_layer == 1


def test_direct_save_with_new_metadata_does_not_reuse_bound_plan(worker):
    metadata = _metadata(request_id="bound-request")
    worker.prepare_layerwise_step(metadata)
    replacement = _metadata(request_id="direct-request")
    task = _save_written_layer(worker, replacement, 0, "layer0")
    assert list(task.send_request) == ["direct-request"]
    assert task.send_request["direct-request"].remote_block_ids == [[7]]
    assert replacement.requests["direct-request"].remote_te_rpc_port is None
    assert metadata.requests["bound-request"].remote_block_ids == [[7]]
    assert worker._layerwise_step_plan is None
    assert worker._layerwise_step_controller is None
    assert worker._layerwise_step_metadata is None


@pytest.mark.parametrize("producer,has_requests", [(True, False), (False, True)])
def test_direct_inactive_save_avoids_compat_copy(worker, monkeypatch, producer, has_requests):
    worker.vllm_config.kv_transfer_config.is_kv_producer = producer
    metadata = _metadata() if has_requests else MooncakeLayerwiseConnectorMetadata()
    monkeypatch.setattr(worker, "_compat_layerwise_plan", Mock(side_effect=AssertionError("unexpected deepcopy")))
    monkeypatch.setattr(
        worker, "_new_layerwise_step_controller", Mock(side_effect=AssertionError("unexpected controller"))
    )
    worker.save_kv_layer("layer0", [], None, metadata)
    assert worker.current_layer == 0
    assert worker.kv_send_layer_thread.send_queue.empty()


@pytest.mark.parametrize("producer,has_requests", [(True, False), (False, True)])
def test_direct_controller_prepare_skips_inactive_resharding(worker, producer, has_requests):
    worker.vllm_config.kv_transfer_config.is_kv_producer = producer
    controller = worker._new_layerwise_step_controller()
    controller.attn_resharding_group_idx = {0}
    controller.k_buffer = None
    metadata = _metadata() if has_requests else MooncakeLayerwiseConnectorMetadata()
    plan = controller.prepare(metadata)
    assert plan.send_task_update is None
    assert plan.send_task is metadata.send_task
    assert controller.current_layer == 0
    assert controller._cache_write_events == [None, None]


def test_filtered_request_skips_resharding_and_layer_hooks(worker, monkeypatch):
    worker.attn_resharding_group_idx = {0}
    worker.k_buffer = None
    monkeypatch.setattr(worker, "_get_kv_split_metadata", lambda *_: {})
    metadata = _metadata()
    worker.prepare_layerwise_step(metadata)
    assert worker._layerwise_step_plan.requests == {}
    assert worker._layerwise_step_plan.send_task_update is None
    worker.on_kv_cache_written("not-a-layer")
    worker.save_kv_layer("not-a-layer", [], None, metadata)
    assert worker.current_layer == 0
    assert worker.kv_send_layer_thread.send_queue.empty()
