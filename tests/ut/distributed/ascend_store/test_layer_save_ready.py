# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import threading
from types import SimpleNamespace
from unittest.mock import Mock

import tests.ut.distributed.ascend_store._mock_deps  # noqa: F401, E402

# isort: split
import pytest

from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.layerwise import pool_worker as worker_module
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.layerwise.kv_transfer import (
    KVCacheStoreLayerSendingThread,
)
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.layerwise.metadata import LayerBatchReqMeta
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.layerwise.pool_worker import LayerwiseKVPoolWorker


def make_worker(monkeypatch):
    worker = LayerwiseKVPoolWorker.__new__(LayerwiseKVPoolWorker)
    worker.__dict__.update(
        pp_size=1,
        num_layers=1,
        current_layer=0,
        hf_config=SimpleNamespace(num_hidden_layers=5),
        can_put=True,
        kv_role="kv_both",
        use_layerwise=True,
        use_block_key_layerwise=False,
        block_key_hybrid=False,
        use_kvpp=False,
        _layer_load_completions={},
        _load_done_event=Mock(),
        _attention_saved_layers=set(),
        _save_disabled=threading.Event(),
        layer_load_tasks=[[]],
        layer_save_tasks=[[SimpleNamespace(block_ranges=[])]],
        prefetch_layer_map={},
        sync_save_events=[Mock()],
        layer_load_finished_events=None,
        layer_save_finished_events=[threading.Event()],
        kv_recv_thread=Mock(),
        kv_send_thread=Mock(),
        external_slot_release_waiter=None,
    )
    worker._submit_ready_layer_loads = Mock()
    events = []

    def event():
        item = Mock()
        events.append(item)
        return item

    monkeypatch.setattr(worker_module.torch.npu, "Event", event)
    monkeypatch.setattr(worker_module.torch.npu, "current_stream", lambda: "compute")
    return worker, events


def test_sender_rechecks_load_failure_after_kv_ready_for_save():
    sender = KVCacheStoreLayerSendingThread.__new__(KVCacheStoreLayerSendingThread)
    sender.save_disabled = threading.Event()
    kv_ready_for_save = Mock()
    kv_ready_for_save.synchronize.side_effect = sender.save_disabled.set
    sender.sync_save_events = [kv_ready_for_save]
    sender.group_builders = [Mock()]
    sender.group_builders[0].build_addrs.return_value = LayerBatchReqMeta(req_ids=[], layer_id=0)
    sender._batch_copy = Mock()
    sender.m_store = Mock()
    task = SimpleNamespace(
        layer_id=0,
        group_id=0,
        layer_idx_in_group=0,
        write_finish_keys=["key"],
        shared_block_data=SimpleNamespace(save_keys=["key"]),
    )

    assert not sender._copy_gva_layers([task])

    kv_ready_for_save.synchronize.assert_called_once()
    sender._batch_copy.assert_not_called()
    sender.m_store.batch_write_finish.assert_not_called()


@pytest.mark.parametrize("reuse", [False, True])
def test_load_hook_never_submits_save_before_layer_end(monkeypatch, reuse):
    worker, events = make_worker(monkeypatch)
    worker.layerwise_offload = reuse
    worker._check_hybrid_load_errors = Mock()
    gate = SimpleNamespace(on_attention_enter=None)
    monkeypatch.setattr(worker_module, "reset_attention_load_gate", lambda *_args: gate)
    completion = Mock(load_gate=gate)
    worker.layer_load_tasks = [[Mock()]]
    worker._layer_load_completions[0] = completion
    order = []
    completion.wait.side_effect = lambda: order.append("load_wait")
    worker.sync_save_events[0].record.side_effect = lambda: order.append("layer_end")
    worker.kv_send_thread.add_request.side_effect = lambda _tasks: order.append("submit")

    worker.wait_for_layer_load()

    assert order == ["load_wait"]
    assert gate.on_attention_enter is None
    worker.sync_save_events[0].record.assert_not_called()
    worker.kv_send_thread.add_request.assert_not_called()
    assert worker.current_layer == 0

    worker.save_kv_layer(Mock())

    assert order == ["load_wait", "layer_end", "submit"]
    assert worker.current_layer == 1
    worker.sync_save_events[0].synchronize.assert_not_called()
    assert events == []


def test_empty_save_still_records_layer_end_before_releasing_reuse(monkeypatch):
    worker, _ = make_worker(monkeypatch)
    worker.layer_save_tasks[0] = []

    def record_layer_end():
        assert not worker.layer_save_finished_events[0].is_set()

    worker.sync_save_events[0].record.side_effect = record_layer_end

    worker.save_kv_layer(Mock())

    worker.sync_save_events[0].record.assert_called_once_with()
    assert worker.layer_save_finished_events[0].is_set()
    worker.kv_send_thread.add_request.assert_not_called()
    assert worker.current_layer == 1


def test_failed_save_submission_does_not_advance_layer(monkeypatch):
    worker, _ = make_worker(monkeypatch)
    worker.kv_send_thread.raise_if_failed.side_effect = RuntimeError("save failed")

    with pytest.raises(RuntimeError, match="save failed"):
        worker.save_kv_layer(Mock())

    assert worker.current_layer == 0
    worker.sync_save_events[0].record.assert_not_called()
    worker.kv_send_thread.add_request.assert_not_called()
