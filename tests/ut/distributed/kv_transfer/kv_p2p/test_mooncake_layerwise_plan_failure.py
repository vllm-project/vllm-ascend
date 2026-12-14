# SPDX-License-Identifier: Apache-2.0
"""Planning failures retain the layerwise request-level FAILED notification."""

import copy
import queue
from types import SimpleNamespace
from unittest.mock import MagicMock

import msgspec
import pytest
import torch
from vllm.v1.kv_cache_interface import MambaSpec

from vllm_ascend.core.kv_cache_compat import FullAttentionSpec
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake_v1.common.protocol import (
    DONE_SENDING_MSG,
    FAILED_SENDING_MSG,
    LayerMetadata,
)
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake_v1.layerwise import worker as worker_module
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake_v1.layerwise.connector import MooncakeLayerwiseConnector
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake_v1.layerwise.protocol import (
    MooncakeLayerwiseConnectorMetadata,
    SendTask,
)
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake_v1.layerwise.threads import KVCacheSendingLayerThread
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake_v1.layerwise.worker import MooncakeLayerwiseConnectorWorker


def _producer(specs, tp_size=1, tp_rank=0, drafts=None):
    worker = object.__new__(MooncakeLayerwiseConnectorWorker)
    worker.vllm_config = SimpleNamespace(
        kv_transfer_config=SimpleNamespace(is_kv_producer=True),
        cache_config=SimpleNamespace(mamba_cache_mode="align", enable_prefix_caching=True),
        speculative_config=SimpleNamespace(num_speculative_tokens=drafts) if drafts is not None else None,
    )
    worker.tp_size, worker.tp_rank = tp_size, tp_rank
    worker.kv_cache_specs = specs
    worker.total_layers = worker.num_kv_cache_groups = len(specs)
    worker.attn_resharding_group_idx = set()
    worker.block_size = [spec.block_size for spec in specs]
    worker.kernel_block_size_scale = [1] * len(specs)
    return worker


def _mock_sender(layer_metadata):
    thread = object.__new__(KVCacheSendingLayerThread)
    thread.total_layers = len(layer_metadata)
    thread.layer_metadata = layer_metadata
    thread.failed_reqs = set()
    thread.send_queue = queue.Queue()
    thread.callback_func = MagicMock()
    thread.reuse_completion_callback = None
    thread._transfer_kv_cache = MagicMock(return_value=None)
    return thread


@pytest.mark.parametrize(
    "local_blocks,remote_blocks,drafts,should_fail",
    [([10], [20], 2, True), ([], [20], 0, True), ([10], [], 0, True), ([10, 11], [20, 21], 1, False)],
)
def test_bind_plans_state_and_sender_reports_failure_without_escaping(
    monkeypatch, local_blocks, remote_blocks, drafts, should_fail
):
    spec = MambaSpec(block_size=16, shapes=((2, 3), (2, 2)), dtypes=(torch.float32, torch.float32))
    worker = _producer([spec], drafts=drafts)
    worker.side_channel_host = "producer"
    worker.handshake_port = 31000
    worker.timeout = 0.01
    connector = object.__new__(MooncakeLayerwiseConnector)
    connector.connector_worker = worker
    metadata = MooncakeLayerwiseConnectorMetadata()
    metadata.add_new_req(
        "request-12345678",
        [local_blocks],
        {
            "remote_block_ids": [remote_blocks],
            "remote_tp_size": 1,
            "remote_host": "decoder",
            "remote_port": 32000,
            "remote_te_rpc_port": 9000,
        },
        chunk_finish=True,
    )
    original = copy.deepcopy(metadata.requests)

    # Actual facade bind calls worker preparation and the Mamba group planner.
    connector.bind_connector_metadata(metadata)
    plan = worker._layerwise_step_plan
    assert plan is not None
    planned = plan.requests["request-12345678"]
    assert metadata.requests == original
    assert planned.remote_host == "decoder"
    assert planned.remote_port == 32000
    assert planned.trans_count == [1]
    assert bool(planned.planning_error) is should_fail
    if should_fail:
        assert planned.mamba_state_blocks == {}
        # The error must be raised before metadata/address access in execution.
        assert planned.remote_layer_metadata is None
    else:
        assert planned.mamba_state_blocks == {0: (10, 20)}
        planned.remote_layer_metadata = {"layer": LayerMetadata([0], [3000, 4000], [24, 16], [1, 1])}

    thread = object.__new__(KVCacheSendingLayerThread)
    thread.vllm_config = worker.vllm_config
    thread.kv_cache_specs = worker.kv_cache_specs
    thread.tp_size = 1
    thread.tp_rank = 0
    thread.pd_head_ratio = 1
    thread.total_layers = 1
    thread.layer_metadata = {"layer": LayerMetadata([0], [1000, 2000], [24, 16], [1, 1])}
    thread.failed_reqs = set()
    thread.engine = MagicMock()
    thread.engine.batch_transfer_sync_write.return_value = 0
    thread.callback_func = worker.send_done_send_signal
    thread.reuse_completion_callback = MagicMock()
    thread.send_queue = queue.Queue()
    event = MagicMock()
    if should_fail:
        with pytest.raises(RuntimeError, match="Mamba"):
            thread.get_transfer_meta(SendTask(), "request-12345678", planned, "layer", 0)
    controller = worker._layerwise_step_controller
    assert controller is not None
    controller.index_to_name = {0: ["layer"]}
    controller.layer_metadata = thread.layer_metadata
    controller.sparse_sfa_c8_layers = set()
    controller.pd_head_ratio = 1
    controller.kv_send_layer_thread = thread
    controller._cache_write_events = [event]
    controller.update_decoder_info = lambda req_id, req_meta: req_meta
    controller._mark_layer_reuse_pending = MagicMock()
    # Use the real step publisher: an empty block table must not hide an
    # explicit planning failure before the send handler can report it.
    controller.save_layer("layer", [], None, plan)
    socket_context = MagicMock()
    socket_context.return_value.__enter__.return_value.recv.return_value = b"ACK"
    monkeypatch.setattr(worker_module, "zmq_ctx", socket_context)
    send = MagicMock()
    monkeypatch.setattr(worker_module, "ensure_zmq_send", send)

    # Actual handler catches the planner error and its real callback encodes FAILED.
    thread._handle_request(thread.send_queue.get_nowait())
    assert thread.send_queue.unfinished_tasks == 0
    send.assert_called_once()
    message = msgspec.msgpack.decode(send.call_args.args[1])
    assert message[0] == (FAILED_SENDING_MSG if should_fail else DONE_SENDING_MSG)
    assert message[2] == 1
    assert send.call_args.args[2] == "decoder:32000"
    if should_fail:
        thread.engine.batch_transfer_sync_write.assert_not_called()
    else:
        thread.engine.batch_transfer_sync_write.assert_called_once_with(
            "decoder:9000", [1000 + 10 * 24, 2000 + 10 * 16], [3000 + 20 * 24, 4000 + 20 * 16], [24, 16]
        )
        event.synchronize.assert_called_once()
        thread.reuse_completion_callback.assert_called_once_with(0, None)


@pytest.mark.parametrize("bad_state", [False, True])
def test_mixed_tp_waits_for_state_writers_even_if_last_attention_skips_rank(bad_state):
    # P TP=2, D TP=1, one replicated KV head. Both ranks report a
    # terminal result but exactly one writes the uncached attention block.
    writers = [_run_mixed_rank(rank, bad_state) for rank in range(2)]
    assert sum(writers) == int(not bad_state)


def _run_mixed_rank(rank, bad_state):
    specs = [
        FullAttentionSpec(block_size=128, num_kv_heads=1, head_size=128, dtype=torch.float16),
        MambaSpec(block_size=128, shapes=((2, 3), (2, 2)), dtypes=(torch.float32, torch.float32)),
    ]
    worker = _producer(specs, tp_size=2, tp_rank=rank)
    worker.pcp_size = worker.dcp_size = worker.total_num_kv_heads = worker.pd_head_ratio = 1
    worker.pcp_rank = worker.dcp_rank = 0
    worker.use_mla = worker.enable_kv_quant = worker.enable_c8_quant = False
    worker.sparse_sfa_c8_layers = set()
    worker.index_to_name = {0: ["state"], 1: ["attention"]}
    worker.layer_metadata = {
        "state": LayerMetadata([1, 1], [1000, 2000], [24, 16], [1, 1]),
        "attention": LayerMetadata([0], [3000], [128], [1]),
    }
    metadata = MooncakeLayerwiseConnectorMetadata()
    metadata.add_new_req(
        "request-12345678",
        [[9, 1], [6, 2]],
        dict(
            remote_host="decoder",
            remote_port=30000,
            remote_tp_size=1,
            remote_pcp_size=1,
            remote_dcp_size=1,
            remote_block_ids=[[7, 3], [] if bad_state else [5, 4]],
            remote_block_size=[128, 128],
        ),
        chunk_finish=True,
        prompt_len=256,
        remote_cache_tokens=128,
        local_computed_tokens=256,
    )
    thread = _mock_sender(worker.layer_metadata)
    worker.kv_send_layer_thread = thread
    worker.prepare_layerwise_step(metadata)
    controller = worker._layerwise_step_controller
    controller._cache_write_events = [MagicMock(), MagicMock()]
    controller.update_decoder_info = lambda req_id, req_meta: req_meta
    controller._mark_layer_reuse_pending = MagicMock()
    for name in ("state", "attention"):
        controller.save_layer(name, [], None, worker._layerwise_step_plan)
    thread._handle_request(thread.send_queue.get_nowait())
    thread.callback_func.assert_not_called()
    last = thread.send_queue.get_nowait()
    thread._handle_request(last)
    thread.callback_func.assert_called_once()
    request_id, planned, group = thread.callback_func.call_args.args
    assert request_id == "request-12345678"
    assert planned.trans_count[group] == 2
    assert thread.callback_func.call_args.kwargs["trans_flag"] is (not bad_state)
    assert not thread.failed_reqs
    if not bad_state:
        assert planned.mamba_state_blocks == {1: (2, 4)}
        assert planned.local_block_ids[0] == ([1] if last.send_request else [])
        assert planned.remote_block_ids[0] == ([3] if last.send_request else [])
    return bool(last.send_request)


@pytest.mark.parametrize("legacy", [False, True])
def test_cancel_after_failed_chunk_retires_only_finished_sends(legacy):
    thread = _mock_sender({"layer": LayerMetadata([0], [1000], [128], [1])})
    partial = SimpleNamespace(chunk_finish=False)
    task = SendTask(layer_name="layer", failed_requests={"cancel": partial, "live": partial})
    thread.send_queue.put(task)
    thread._handle_request(thread.send_queue.get_nowait())
    thread.callback_func.assert_not_called()
    assert thread.failed_reqs == {"cancel", "live"}

    worker = object.__new__(MooncakeLayerwiseConnectorWorker)
    worker.kv_send_layer_thread = thread
    worker.vllm_config = SimpleNamespace(kv_transfer_config=SimpleNamespace(is_kv_consumer=False))
    worker.virtual_request = set()
    worker.num_kv_cache_groups = 1
    connector = object.__new__(MooncakeLayerwiseConnector)
    connector.connector_worker = worker
    # A new generation of "live" failed during this very forward. Its
    # previous generation also appears in this step's finished_req_ids.
    current = MooncakeLayerwiseConnectorMetadata()
    current.add_new_req("live", [[2]], {"remote_request_id": "new"})
    worker._layerwise_step_metadata = current
    if legacy:
        assert connector.get_finished({"cancel", "live"}) == (set(), set())
    else:
        assert not connector.get_transfer_results({"cancel", "live"}).finished_sending
    assert thread.failed_reqs == {"live"}

    # The other request still owes D a failure on its final chunk.
    final = SimpleNamespace(chunk_finish=True)
    thread.send_queue.put(SendTask(layer_name="layer", send_request={"live": final}))
    thread._handle_request(thread.send_queue.get_nowait())
    thread.callback_func.assert_called_once_with("live", final, 0, trans_flag=False)
    assert not thread.failed_reqs
