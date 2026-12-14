"""Tests for the layerwise step controller / transfer plan.

Expected request fields are hardcoded from the worker formulas; the controller is
never used to build its own expectations.
"""

import copy
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch

from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake_layerwise_connector import (
    MooncakeLayerwiseConnector,
    MooncakeLayerwiseConnectorMetadata,
    MooncakeLayerwiseConnectorWorker,
    SendTask,
)
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake_v1.layerwise.step import (
    LayerwiseStepController,
    LayerwiseTransferPlan,
)


def _metadata(*, local_block=3, remote_block=5):
    request = SimpleNamespace(
        local_block_ids=[[local_block]],
        remote_block_ids=[[remote_block]],
        remote_block_size=[16],
        remote_host="host",
        remote_port=30000,
        remote_engine_id="engine",
        remote_request_id="req",
        remote_tp_size=1,
        remote_pcp_size=1,
        remote_dcp_size=1,
        num_external_tokens=8,
        num_computed_tokens=0,
        num_prompt_blocks=1,
        local_full_block_ids=None,
        chunk_finish=False,
        do_virtual=False,
    )
    return SimpleNamespace(
        requests={"req": request},
        send_task=SendTask(),
        spec=SimpleNamespace(kv_cache_spec_type="FullAttentionSpec"),
        producer=True,
    )


def _split(*_):
    return {("host", 30000): {"local_block_ids": [3], "remote_block_ids": [5], "trans_count": 1}}


def _align(req_meta):
    req_meta.remote_block_ids = [[50]]


@pytest.fixture(autouse=True)
def mock_cache_event(monkeypatch):
    monkeypatch.setattr(torch.npu, "Event", MagicMock)


def _controller(*, align=None, split=_split, mark=None, complete=None, send_queue=None):
    return LayerwiseStepController(
        vllm_config=SimpleNamespace(
            kv_transfer_config=SimpleNamespace(is_kv_producer=True, is_kv_consumer=False),
            quant_config=None,
        ),
        kv_cache_specs=[SimpleNamespace(kv_cache_spec_type="FullAttentionSpec")],
        num_kv_cache_groups=1,
        block_size=[16],
        kernel_block_size_scale=[1],
        attn_resharding_group_idx=set(),
        total_layers=1,
        index_to_name={0: ["layer0"]},
        layer_metadata={"layer0": SimpleNamespace(tensor_group_idx=[0])},
        sparse_sfa_c8_layers=set(),
        pd_head_ratio=1,
        enable_c8_quant=False,
        enable_kv_quant=False,
        k_buffer=SimpleNamespace(device="cpu"),
        v_buffer=None,
        kv_send_layer_thread=SimpleNamespace(send_queue=send_queue or MagicMock()),
        resharding_stream=None,
        current_layer=0,
        cache_write_events=[MagicMock()],
        layer_storage_slots={0: (0,)},
        storage_send_done_events=[],
        pending_reuse_layers=set(),
        storage_send_errors={},
        align_remote_block_ids=align or (lambda req_meta: None),
        get_kv_split_metadata=split,
        get_kv_split_metadata_for_mamba=lambda *_a, **_k: {},
        get_kernel_block_ids=lambda block_ids: block_ids,
        update_decoder_info=lambda _req_id, req_meta: req_meta,
        get_nz_cache=lambda cache, _idx: cache,
        mark_layer_reuse_pending=mark or MagicMock(),
        complete_layer_reuse=complete or MagicMock(),
        send_task_factory=SendTask,
    )


def test_prepare_builds_plan_from_hand_computed_request_fields():
    metadata = _metadata()
    plan = _controller().prepare(metadata)

    assert isinstance(plan, LayerwiseTransferPlan)
    assert plan.producer is True
    assert list(plan.requests) == ["req"]
    prepared = plan.requests["req"]
    assert prepared.local_block_ids == [[3]]
    assert prepared.remote_block_ids == [[5]]
    assert prepared.remote_host == "host"
    assert prepared.remote_port == 30000
    assert prepared.trans_count == [1]
    assert plan.send_task is metadata.send_task
    assert plan.send_task_update is None


def test_prepare_aligns_plan_copy_and_apply_replays_original_write():
    metadata = _metadata(remote_block=4)
    original_req = metadata.requests["req"]
    controller = _controller(align=_align)
    plan = controller.prepare(metadata)

    assert original_req.remote_block_ids == [[4]]
    assert plan.requests["req"].remote_block_ids == [[5]]

    controller.apply(plan, metadata)

    assert original_req.remote_block_ids == [[50]]
    assert metadata.requests is not plan.requests


def test_prepare_zero_write_deep_snapshot_guard():
    metadata = _metadata(remote_block=4)
    requests_before = metadata.requests
    original_req = metadata.requests["req"]
    snapshot = copy.deepcopy(metadata)

    controller = _controller(align=_align)
    plan = controller.prepare(metadata)

    assert metadata.requests is requests_before
    assert metadata.requests["req"] is original_req
    assert metadata == snapshot

    controller.apply(plan, metadata)

    assert metadata.requests is not requests_before
    assert metadata != snapshot


def test_apply_replays_chunk_finish_on_original_req():
    def split(req_meta, *args):
        req_meta.chunk_finish = True
        return _split(req_meta, *args)

    metadata = _metadata()
    original_req = metadata.requests["req"]
    controller = _controller(split=split)
    plan = controller.prepare(metadata)

    assert original_req.chunk_finish is False
    controller.apply(plan, metadata)
    assert original_req.chunk_finish is True


def test_apply_replays_send_task_group_writes():
    metadata = _metadata()
    controller = _controller()
    controller.attn_resharding_group_idx = {0}
    plan = controller.prepare(metadata)
    assert plan.send_task_update is not None
    assert plan.send_task_update.group_rearrange_block_ids == [[3]]

    controller.apply(plan, metadata)

    assert metadata.send_task.group_rearrange_block_ids == [[3]]
    assert metadata.send_task.group_num_blocks == [1]
    assert metadata.send_task.group_num_tokens == [16]
    assert metadata.send_task.group_block_table[0].tolist() == [[3]]
    assert metadata.send_task.group_block_len_tensor[0].tolist() == [16]
    assert metadata.send_task.group_seq_start_tensor[0].tolist() == [0]


def test_save_layer_marks_reuse_pending_and_queues_once():
    send_queue = MagicMock()
    mark = MagicMock()
    metadata = _metadata(local_block=1)
    controller = _controller(mark=mark, send_queue=send_queue)
    plan = controller.prepare(metadata)

    controller.save_layer("layer0", [], MagicMock(), plan)

    mark.assert_called_once_with(0)
    send_queue.put.assert_called_once()
    assert controller.current_layer == 1


def test_facade_on_kv_cache_written_noops_without_plan():
    connector = MooncakeLayerwiseConnector.__new__(MooncakeLayerwiseConnector)
    connector._is_kv_producer = True
    connector._connector_metadata = MooncakeLayerwiseConnectorMetadata()
    connector._connector_metadata.requests["req"] = MagicMock()
    connector.connector_worker = MooncakeLayerwiseConnectorWorker.__new__(MooncakeLayerwiseConnectorWorker)
    connector.connector_worker.on_kv_cache_written = MagicMock()

    connector.on_kv_cache_written("layer0")

    connector.connector_worker.on_kv_cache_written.assert_not_called()


def test_save_layer_rejects_missing_plan_send_task():
    controller = _controller()
    plan = controller.prepare(_metadata())
    plan.send_task = None

    with pytest.raises(RuntimeError) as excinfo:
        controller.save_layer("layer0", [], MagicMock(), plan)

    assert str(excinfo.value) == "Layerwise plan is missing send_task"


@pytest.mark.parametrize("hook", ["on_written", "save_layer"])
@pytest.mark.parametrize(
    "layers, layer_name, error",
    [
        ([], "layer0", "Mooncake layerwise metadata is missing physical layer 0"),
        (["layer0"], "other", "Mooncake layer hook 'other' does not belong to physical layer 0: ['layer0']"),
    ],
)
def test_layer_hooks_reject_invalid_physical_layer(hook, layers, layer_name, error):
    controller = _controller()
    plan = controller.prepare(_metadata()) if hook == "save_layer" else None
    controller.index_to_name = {0: layers}

    with pytest.raises(RuntimeError) as excinfo:
        if hook == "save_layer":
            controller.save_layer(layer_name, [], MagicMock(), plan)
        else:
            controller.on_written(layer_name)

    assert str(excinfo.value) == error


def test_prepare_rejects_multiple_transfer_tasks():
    def split(_req_meta, _req_idx, _req_id, _group_idx):
        return {
            ("host-a", 30000): {"local_block_ids": [1], "remote_block_ids": [2], "trans_count": 1},
            ("host-b", 30001): {"local_block_ids": [3], "remote_block_ids": [4], "trans_count": 1},
        }

    metadata = _metadata()
    controller = _controller(split=split)

    with pytest.raises(AssertionError) as excinfo:
        controller.prepare(metadata)

    assert str(excinfo.value) == "Not support add mutil transfer task for req_id:req"


def test_save_layer_put_failure_rolls_back_reuse_gate():
    send_queue = MagicMock()
    send_queue.put.side_effect = RuntimeError("put boom")
    mark = MagicMock()
    complete = MagicMock()
    metadata = _metadata(local_block=1)
    controller = _controller(mark=mark, complete=complete, send_queue=send_queue)
    plan = controller.prepare(metadata)

    with pytest.raises(RuntimeError) as excinfo:
        controller.save_layer("layer0", [], MagicMock(), plan)

    assert str(excinfo.value) == "put boom"
    mark.assert_called_once_with(0)
    complete.assert_called_once_with(0, "put boom")
