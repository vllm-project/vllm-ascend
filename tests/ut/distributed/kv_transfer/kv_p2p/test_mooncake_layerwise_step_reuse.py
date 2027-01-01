# SPDX-License-Identifier: Apache-2.0
"""Layerwise event ordering and storage reuse across forwards and direct worker hooks."""

import threading
from collections import defaultdict
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from tests.ut.distributed.kv_transfer.kv_p2p.mooncake_layerwise_helpers import make_producer, make_sender
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake_v1.common.protocol import LayerMetadata
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake_v1.layerwise import step as step_module
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake_v1.layerwise import worker as worker_module
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake_v1.layerwise.protocol import (
    MooncakeLayerwiseConnectorMetadata,
)


class _Event:
    def __init__(self):
        self.records = 0

    def record(self):
        self.records += 1


def _install_layer_storage(worker, first_layer, *, address, slot):
    worker.index_to_name = defaultdict(list, {0: [first_layer], 1: ["mtp.layer1"]})
    worker.layer_metadata = {name: LayerMetadata([0], [address], [128], [1]) for name in (first_layer, "mtp.layer1")}
    worker.kv_send_layer_thread = make_sender(worker.layer_metadata)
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
    worker = make_producer(0)
    worker.use_mla = False
    worker.total_layers = 2
    worker.current_layer = 0
    worker._cache_write_events = [None, None]
    _install_layer_storage(worker, "layer0", address=1000, slot=0)
    worker.storage_send_done_events[0].set()

    def update_decoder_info(_req_id, req_meta):
        req_meta.remote_te_rpc_port = 1234
        return req_meta

    monkeypatch.setattr(worker, "update_decoder_info", update_decoder_info)
    return worker


def _save_written_layer(worker, metadata, layer_idx, layer_name):
    worker.on_kv_cache_written(layer_name)
    event = worker._cache_write_events[layer_idx]
    worker.save_kv_layer(layer_name, [], None, metadata)
    task = worker.kv_send_layer_thread.send_queue.get_nowait()
    assert task.wait_event is event
    assert event.records == 1
    assert task.layer_idx == layer_idx
    assert worker.kv_send_layer_thread.send_queue.empty()
    assert worker._cache_write_events[layer_idx] is None
    return task


def test_next_forward_refreshes_replaced_worker_dependencies(worker):
    worker.prepare_layerwise_step(_metadata())
    previous_queue = worker.kv_send_layer_thread.send_queue
    _install_layer_storage(worker, "replacement.layer0", address=2000, slot=1)
    worker.storage_send_done_events[1].set()
    metadata = _metadata()
    worker.prepare_layerwise_step(metadata)
    task = _save_written_layer(worker, metadata, 0, "replacement.layer0")
    assert previous_queue.empty()
    assert not worker.storage_send_done_events[1].is_set()
    assert task.layer_name == "replacement.layer0"
    worker._complete_layer_reuse(0, "transfer failed")
    assert worker.storage_send_done_events[1].is_set()
    with pytest.raises(RuntimeError, match="transfer failed"):
        worker.wait_for_layer_reuse(1)


@pytest.mark.parametrize("producer,has_requests", [(True, False), (False, False), (False, True)])
def test_inactive_forward_discards_old_state(worker, monkeypatch, producer, has_requests):
    worker.prepare_layerwise_step(_metadata())
    worker.attn_resharding_group_idx = {0}
    worker.k_buffer = None
    worker.current_layer = 2
    worker._cache_write_events[0] = _Event()
    worker.vllm_config.kv_transfer_config = SimpleNamespace(is_kv_producer=producer, is_kv_consumer=not producer)
    metadata = _metadata() if has_requests else MooncakeLayerwiseConnectorMetadata()
    worker.prepare_layerwise_step(metadata)
    worker.on_kv_cache_written("not-a-layer")
    worker.save_kv_layer("not-a-layer", [], None, metadata)
    assert worker.current_layer == 0
    assert worker._cache_write_events == [None, None]
    assert worker.kv_send_layer_thread.send_queue.empty()
    if not producer:
        worker.virtual_request = set()
        worker.request_map = {}
        worker._recving_metadata = {}
        worker._request_by_generation = {}
        worker.kv_recv_layer_thread = SimpleNamespace()
        monkeypatch.setattr(worker_module, "get_external_request_id", lambda req_id: req_id)
        worker.start_load_kv(metadata)
        assert worker._recving_metadata == metadata.requests


def test_legacy_direct_hooks_keep_worker_state_and_accept_fresh_metadata(worker):
    for layer_idx, layer_name in enumerate(("layer0", "mtp.layer1")):
        metadata = _metadata(local_blocks=(layer_idx + 2,), request_id=f"req-{layer_idx}")
        task = _save_written_layer(worker, metadata, layer_idx, layer_name)
        assert list(task.send_request) == [f"req-{layer_idx}"]
        assert metadata.requests[f"req-{layer_idx}"].remote_te_rpc_port is None
        assert worker.current_layer == layer_idx + 1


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
    task.send_request["direct-request"].local_block_ids[0].append(99)
    assert replacement.requests["direct-request"].local_block_ids == [[2, 3]]
    assert list(task.send_request) == ["direct-request"]
    assert task.send_request["direct-request"].remote_block_ids == [[7]]
    assert replacement.requests["direct-request"].remote_te_rpc_port is None
    assert metadata.requests["bound-request"].remote_block_ids == [[7]]


@pytest.mark.parametrize("producer,has_requests", [(True, False), (False, True)])
def test_direct_inactive_save_avoids_compat_copy(worker, monkeypatch, producer, has_requests):
    worker.vllm_config.kv_transfer_config.is_kv_producer = producer
    metadata = _metadata() if has_requests else MooncakeLayerwiseConnectorMetadata()
    monkeypatch.setattr(worker, "_compat_layerwise_plan", Mock(side_effect=AssertionError("unexpected deepcopy")))
    monkeypatch.setattr(
        worker_module, "LayerwiseStepController", Mock(side_effect=AssertionError("unexpected controller"))
    )
    worker.save_kv_layer("layer0", [], None, metadata)
    assert worker.current_layer == 0
    assert worker.kv_send_layer_thread.send_queue.empty()


def test_filtered_request_skips_resharding_and_layer_hooks(worker, monkeypatch):
    worker.attn_resharding_group_idx = {0}
    worker.k_buffer = None
    monkeypatch.setattr(worker, "_get_kv_split_metadata", lambda *_: {})
    metadata = _metadata()
    worker.prepare_layerwise_step(metadata)
    worker.on_kv_cache_written("not-a-layer")
    worker.save_kv_layer("not-a-layer", [], None, metadata)
    assert worker.current_layer == 0
    assert worker.kv_send_layer_thread.send_queue.empty()
