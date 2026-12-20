# SPDX-License-Identifier: Apache-2.0
"""Planning failures retain the receive queue's per-request cleanup boundary."""

import queue
import threading
from collections import defaultdict
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake_v1.common.tracker import KVCacheTaskTracker
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake_v1.pull.metadata import (
    GroupPull,
    MooncakeConnectorMetadata,
    TransferRequest,
)
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake_v1.pull.threads import KVCacheRecvingThread
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake_v1.pull.worker import MooncakeConnectorWorker


@pytest.mark.parametrize("mode,bad_blocks,good_blocks", [("none", [20], [20, 21, 22]), ("align", [20, 21], [20])])
def test_rejected_plan_drains_all_tasks_and_does_not_stop_other_requests(mode, bad_blocks, good_blocks):
    # Real queue, completion bookkeeping and worker result collection; mock
    # transfer and network operations so no hardware or peer is required.
    receiver = object.__new__(KVCacheRecvingThread)
    receiver.request_queue = queue.Queue()
    receiver.task_tracker = KVCacheTaskTracker()
    receiver.use_request_level_recv_errors = True
    receiver.failed_recv_requests = set()
    receiver.invalid_block_ids = set()
    receiver.failed_recv_requests_lock = threading.Lock()
    receiver.request_task_counts = defaultdict(int)
    receiver.request_task_counts_lock = threading.Lock()
    receiver.finished_request_markers = set()
    receiver.pending_reformat = defaultdict(dict)
    receiver.pending_reformat_lock = threading.Lock()
    receiver._transfer_kv_cache_all_groups = MagicMock()
    receiver._reformat_pending_kv_caches = MagicMock()
    receiver._send_done_recv_signal = MagicMock()
    receiver._send_done_signal_to_free_remote_port = MagicMock()

    worker = object.__new__(MooncakeConnectorWorker)
    worker.vllm_config = SimpleNamespace(
        cache_config=SimpleNamespace(mamba_cache_mode=mode, enable_prefix_caching=mode == "align"),
        speculative_config=SimpleNamespace(num_speculative_tokens=2),
    )
    worker.tp_rank = 0
    worker.kv_role = "kv_consumer"
    worker._prefill_tp_size = 2
    worker._is_hma_required = True
    worker.kv_send_thread = None
    worker.kv_recv_thread = receiver
    worker.kv_group2layeridx = {0: ({"kv_cache_spec_type": "MambaSpec"}, [0])}
    worker.block_size_scale = [[1]]
    worker._get_sfa_replicate_k_block_ids = lambda meta: ((), ())
    worker._get_kv_split_metadata = lambda _, meta: ([[30000, 30001]], [meta.local_block_ids], [meta.remote_block_ids])
    worker._get_group_pulls_metadata = lambda *args: [[[GroupPull(0, 0, 2)], [GroupPull(0, 1, 2, 0, True)]]]
    worker._get_hybrid_remote_port_send_num = lambda *args: {}
    worker._get_remote_host_info_by_port = lambda *args: ("host", "remote")

    metadata = MooncakeConnectorMetadata()
    for request_id, blocks in (("bad", bad_blocks), ("good", good_blocks)):
        metadata.reqs_in_batch.add(request_id)
        metadata.add_new_req(
            request_id,
            ([10, 11, 12],),
            16,
            {
                "remote_block_ids": (blocks,),
                "remote_request_id": request_id,
                "remote_host": "host",
                "remote_port": 30000,
                "remote_engine_id": "remote",
                "remote_ptp_size": 2,
            },
        )
    worker.start_load_kv(metadata)
    queued = [receiver.request_queue.get_nowait() for _ in range(4)]
    assert all(task.get("planning_error") for task in queued[:2])
    assert all("planning_error" not in task for task in queued[2:])
    assert TransferRequest.from_legacy_dict(queued[0]).planning_error == queued[0]["planning_error"]

    for task in queued:
        receiver._mark_request_task_submitted(task)
    for index, task in enumerate(queued):
        receiver._handle_request(task)
        results = worker.get_transfer_results()
        if index % 2 == 0:
            assert not results.finished_recving
            assert not results.failed_recving
        else:
            assert results.finished_recving == {task["request_id"]}
            assert results.failed_recving == ({"bad"} if task["request_id"] == "bad" else set())

    calls = receiver._transfer_kv_cache_all_groups.call_args_list
    assert [call.args[0]["request_id"] for call in calls] == ["good", "good"]
    receiver._reformat_pending_kv_caches.assert_called_once_with("good")
    assert receiver._send_done_recv_signal.call_count == 4
    assert receiver.request_queue.unfinished_tasks == 0
    assert receiver.request_task_counts == {}
    assert receiver.failed_recv_requests == set()
    assert worker.get_transfer_results().finished_recving == set()
