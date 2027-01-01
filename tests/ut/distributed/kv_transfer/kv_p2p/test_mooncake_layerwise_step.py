# SPDX-License-Identifier: Apache-2.0
"""Layerwise transfer planning and publication failures."""

import copy
from unittest.mock import Mock

import pytest
import torch

from tests.ut.distributed.kv_transfer.kv_p2p.mooncake_layerwise_helpers import make_producer, make_sender
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake_v1.layerwise.protocol import MooncakeLayerwiseConnectorMetadata
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake_v1.layerwise.step import LayerwiseStepController


@pytest.fixture
def producer():
    worker = make_producer(0)
    worker.kv_send_layer_thread = make_sender(worker.layer_metadata)
    worker.k_buffer = torch.empty(1)
    return worker


@pytest.fixture
def metadata():
    metadata = MooncakeLayerwiseConnectorMetadata()
    metadata.add_new_req(
        "req",
        [[3]],
        dict(
            remote_block_ids=[[2]],
            remote_block_size=[256],
            remote_host="host",
            remote_port=30000,
            remote_tp_size=1,
            remote_pcp_size=1,
            remote_dcp_size=1,
        ),
        prompt_len=128,
        local_computed_tokens=128,
    )
    return metadata


def test_prepare_stages_aligned_blocks_without_changing_metadata(producer, metadata):
    before = copy.deepcopy(vars(metadata))
    producer.attn_resharding_group_idx = {0}
    producer.prepare_layerwise_step(metadata)
    producer.save_kv_layer("kv", [], None, metadata)

    sent = producer.kv_send_layer_thread.send_queue.get_nowait()
    planned = sent.send_request["req"]
    # Only the first half of D's 256-token page is needed for the 128-token prompt.
    assert (planned.local_block_ids, planned.remote_block_ids) == ([[3]], [[4]])
    assert (planned.remote_host, planned.remote_port, planned.trans_count) == ("host", 30000, [1])
    assert planned.chunk_finish
    assert sent.group_rearrange_block_ids == [[3]]
    task = producer._layerwise_step_plan.send_task
    assert task.group_num_blocks == [1]
    assert task.group_num_tokens == [128]
    assert task.group_block_table[0].tolist() == [[3]]
    assert task.group_block_len_tensor[0].tolist() == [128]
    assert task.group_seq_start_tensor[0].tolist() == [0]
    assert vars(metadata) == before


@pytest.mark.parametrize("hook", ["on_written", "save_layer"])
@pytest.mark.parametrize(
    "layers, error",
    [
        ([], "missing physical layer 0"),
        (["kv"], "does not belong to physical layer 0"),
    ],
)
def test_layer_hooks_reject_invalid_physical_layer(producer, metadata, hook, layers, error):
    controller = LayerwiseStepController(producer)
    plan = controller.prepare(metadata)
    controller.index_to_name = {0: layers}
    with pytest.raises(RuntimeError, match=error):
        if hook == "save_layer":
            controller.save_layer("other", [], None, plan)
        else:
            controller.on_written("other")
    assert producer.kv_send_layer_thread.send_queue.empty()


def test_prepare_rejects_multiple_destinations(producer, metadata):
    controller = LayerwiseStepController(producer)
    blocks = {"local_block_ids": [1], "remote_block_ids": [2], "trans_count": 1}
    controller.get_kv_split_metadata = lambda *_: {("host-a", 30000): blocks, ("host-b", 30001): blocks}
    with pytest.raises(AssertionError, match="req_id:req"):
        controller.prepare(metadata)


def test_save_layer_put_failure_releases_reuse_gate_with_error(producer, metadata, monkeypatch):
    sender = producer.kv_send_layer_thread
    monkeypatch.setattr(sender.send_queue, "put", Mock(side_effect=RuntimeError("put boom")))
    producer.prepare_layerwise_step(metadata)
    with pytest.raises(RuntimeError, match="put boom"):
        producer.save_kv_layer("kv", [], None, metadata)

    assert sender.send_queue.empty()
    assert producer.storage_send_done_events[0].is_set()
    with pytest.raises(RuntimeError, match="put boom"):
        producer.wait_for_layer_reuse(0)
