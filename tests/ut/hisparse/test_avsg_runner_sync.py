# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
from types import SimpleNamespace as NS
from unittest.mock import patch

import torch

from vllm_ascend.hisparse.worker import AVSGConnectorWorker


def test_host_copy_reports_target_and_draft_writes_after_completion():
    from vllm.distributed.kv_transfer.kv_connector.v1.hisparse import connector
    from vllm.distributed.kv_transfer.kv_connector.v1.hisparse import worker as core
    from vllm.v1.core.kv_cache_utils import KVCacheBlockCopy

    worker = object.__new__(AVSGConnectorWorker)
    worker.host_num_blocks = 4
    target, draft = torch.zeros(4, 4, dtype=torch.uint8), torch.zeros(4, 4, dtype=torch.uint8)
    worker.host_caches = (target, draft)
    worker._completed_host_copy_dst_ids = []
    worker.is_host_writer = True
    worker.shared_host_region = object()
    worker._pending_invalid_block_ids = []
    worker._enqueued_transfer_ids = []
    worker._pending_transfer_events = ()
    api = NS(connector_worker=worker)
    collect = connector.HiSparseConnector.build_connector_worker_meta
    trace = []

    def complete_writes():
        target[1].fill_(31)
        trace.append("target written")
        draft[1].fill_(47)
        trace.append("draft written")

    def copy_pages(*args):
        assert trace == ["target written", "draft written"]
        real_copy(*args)
        assert target[2].tolist() == [31] * 4 and draft[2].tolist() == [47] * 4
        trace.append("Host copied")

    def peer_barrier():
        assert trace[-1] == "Host copied"
        trace.append("peers synchronized")

    real_copy = core.copy_kv_cache_blocks_inplace
    previous_write = NS(synchronize=complete_writes)
    assert collect(api) is None
    with (
        patch("vllm.v1.worker.utils.async_tensor_h2d", side_effect=torch.as_tensor),
        patch.object(core, "copy_kv_cache_blocks_inplace", side_effect=copy_pages),
        patch.object(core, "get_tp_group", return_value=NS(barrier=peer_barrier)),
    ):
        worker._copy_host_blocks([KVCacheBlockCopy(1, 2)], previous_write)
        assert trace == ["target written", "draft written", "Host copied", "peers synchronized"]
        assert collect(api).completed_host_copy_dst_ids == (2,)
        assert collect(api) is None


def test_missing_admission_metadata_cannot_leave_a_stale_hit():
    from vllm_ascend.hisparse.connector import HiSparseConnector

    connector = object.__new__(HiSparseConnector)
    worker = object.__new__(AVSGConnectorWorker)
    connector.connector_worker = worker
    worker.status = torch.zeros((2, 4, 128), dtype=torch.int32)
    with patch("vllm_ascend.hisparse.connector.CoreHiSparseConnector.start_load_kv"):
        connector.start_load_kv(None)
        assert (worker.status == 0).all()
        connector.start_load_kv(None, request_state_indices=torch.tensor([2]))
    assert (worker.status == -1).all()
    worker.status.zero_()
    worker.reset_admissions(NS(scheduled_new_reqs=[NS(req_id="other")]), ["a"])
    assert (worker.status == -1).all()
