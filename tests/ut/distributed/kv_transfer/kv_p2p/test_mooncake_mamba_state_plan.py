# SPDX-License-Identifier: Apache-2.0
"""Mamba state selection belongs to worker planning, before transfer execution."""

import copy
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch
from vllm.v1.core.single_type_kv_cache_manager import MambaManager
from vllm.v1.kv_cache_interface import KVCacheGroup, MambaSpec

from tests.ut.distributed.kv_transfer.kv_p2p.mooncake_layerwise_helpers import make_producer
from vllm_ascend.core.kv_cache_compat import LegacyMambaSpec
from vllm_ascend.distributed.kv_transfer.kv_p2p import mooncake_d2rh_connector as d2rh
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake_v1.common.block_selection import select_mamba_state_blocks
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake_v1.common.protocol import LayerMetadata
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake_v1.layerwise.protocol import (
    MooncakeLayerwiseConnectorMetadata,
    SendTask,
)
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake_v1.layerwise.threads import KVCacheSendingLayerThread
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake_v1.layerwise.worker import MooncakeLayerwiseConnectorWorker
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake_v1.pull import threads as pull_threads
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake_v1.pull.metadata import (
    GroupPull,
    MooncakeConnectorMetadata,
)
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake_v1.pull.threads import KVCacheRecvingThread
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake_v1.pull.transfer_plan import plan_mamba_group_pulls
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake_v1.pull.worker import MooncakeConnectorWorker


@pytest.mark.parametrize("mode", ["align", "none", "all", None])
@pytest.mark.parametrize("drafts", [0, 1, 7])
@pytest.mark.parametrize("is_pull", [True, False])
def test_select_state_before_speculative_slots(mode, drafts, is_pull):
    local = [10, 11] + list(range(100, 100 + drafts))
    remote = [20, 21] + list(range(200, 200 + drafts))
    if is_pull and mode == "align":
        remote = [21]
    original = copy.deepcopy((local, remote))
    expected_local = 11 if mode == "align" and not is_pull else 10
    assert select_mamba_state_blocks(
        local, remote, mamba_cache_mode=mode, num_speculative_tokens=drafts, is_pull=is_pull
    ) == (expected_local, 21)
    assert (local, remote) == original


@pytest.mark.parametrize(
    "local,remote,mode,drafts,is_pull,error",
    [
        ([1], [2, 3], "align", 0, True, "exactly one normalized remote state block"),
        ([1], [2], "none", 2, True, "Invalid Mamba"),
        ([1], [2, 3], "align", 1, False, "Invalid Mamba"),
        ([], [2], "none", 0, True, "Invalid Mamba"),
    ],
)
def test_invalid_state_allocation_rejected_during_planning(local, remote, mode, drafts, is_pull, error):
    with pytest.raises(RuntimeError, match=error):
        select_mamba_state_blocks(local, remote, mamba_cache_mode=mode, num_speculative_tokens=drafts, is_pull=is_pull)


@pytest.mark.parametrize(
    "scales,local,remote",
    [
        ([[1], [1], [1]], ([1, 2], [10, 11, 12]), ([3, 4], [20, 21, 22])),
        ([[1], [2], [1]], ([1, 2], [5, 6, 7, 8], [10, 11, 12]), ([3, 4], [9, 10, 11, 12], [20, 21, 22])),
    ],
    ids=["shared_tables", "independent_tables"],
)
def test_pull_plan_preserves_tp_pp_and_full_block_tables(scales, local, remote):
    attention = {"kv_cache_spec_type": "FullAttentionSpec", "kv_cache_group_id": 0}
    groups = {
        0: (attention, [0]),
        1: (attention.copy(), [1]),
        2: ({"kv_cache_spec_type": "MambaSpec", "kv_cache_group_id": 1}, [2]),
    }
    original = copy.deepcopy((local, remote))
    pulls = [GroupPull(0, 1, 2, 1), GroupPull(2, 1, 2, 1, True)]
    planned = plan_mamba_group_pulls(
        pulls, groups, local, remote, block_size_scale=scales, mamba_cache_mode="none", num_speculative_tokens=1
    )
    assert planned[0] is pulls[0]
    assert planned[1] == GroupPull(2, 1, 2, 1, True, 10, 21)
    assert pulls[1].local_state_block_id is None
    assert (local, remote) == original


def test_empty_state_group_remains_notification_only():
    pulls = [GroupPull(0, 0, 1)]
    groups = {0: ({"kv_cache_spec_type": "MambaSpec"}, [0])}
    planned = plan_mamba_group_pulls(
        pulls, groups, ([],), ([3, 4],), block_size_scale=[[1]], mamba_cache_mode="align", num_speculative_tokens=7
    )
    assert planned == pulls


def _receiver_params(monkeypatch, mode, *, speculative):
    monkeypatch.setattr(pull_threads, "ThreadPoolExecutor", MagicMock())
    monkeypatch.setattr(pull_threads, "enable_sfa_dcp_replicated_indexer", lambda config: False)
    config = SimpleNamespace(
        model_config=SimpleNamespace(
            is_deepseek_mla=False,
            hf_text_config=SimpleNamespace(num_hidden_layers=1),
            get_total_num_hidden_layers=lambda: 1,
        ),
        kv_transfer_config=SimpleNamespace(kv_port=30000, get_from_extra_config=lambda key, default: default),
        cache_config=SimpleNamespace(mamba_cache_mode=mode, enable_prefix_caching=mode == "align", block_size=16),
        # D2RH still uses the legacy speculative count. Direct pull must use the plan alone.
        speculative_config=SimpleNamespace(num_speculative_tokens=2, method="mtp") if speculative else None,
    )
    spec = LegacyMambaSpec(block_size=16, shapes=((2, 3), (2, 2)), dtypes=(torch.float32, torch.float32))
    group = KVCacheGroup.from_layers({"state": MambaManager.layer_config(spec)})
    groups = {0: (MooncakeConnectorWorker._serialize_kv_group_spec(group), [0])}
    engine = MagicMock()
    engine.batch_transfer_sync_read.return_value = 0
    return dict(
        tp_rank=0,
        tp_size=1,
        _prefill_pp_size=1,
        engine=engine,
        local_engine_id="local",
        local_handshake_port=1234,
        side_channel_port=1234,
        local_kv_caches_base_addr=[[1000, 2000]],
        block_len_per_addr=[[100, 200]],
        block_stride_per_addr=[[128, 256]],
        vllm_config=config,
        kv_caches={"layer": [torch.empty(1)]},
        kv_group2layeridx=groups,
        block_size_scale=[[1, 1]],
    )


@pytest.mark.parametrize("mode,bad_blocks,good_blocks", [("none", [20], [20, 21, 22]), ("align", [20, 21], [20])])
def test_rejected_plan_drains_all_tasks_and_does_not_stop_other_requests(monkeypatch, mode, bad_blocks, good_blocks):
    # Drain the real queue and report results per request without contacting a peer.
    receiver = KVCacheRecvingThread(
        **_receiver_params(monkeypatch, mode, speculative=True), use_request_level_recv_errors=True
    )
    receiver._transfer_kv_cache_all_groups = MagicMock()
    receiver._reformat_pending_kv_caches = MagicMock()
    receiver._send_done_recv_signal = MagicMock()
    worker = object.__new__(MooncakeConnectorWorker)
    worker.vllm_config = receiver.vllm_config
    worker.tp_rank = 0
    worker.kv_role = "kv_consumer"
    worker._prefill_tp_size = 2
    worker._is_hma_required = True
    worker.kv_send_thread = None
    worker.kv_recv_thread = receiver
    worker.kv_group2layeridx = receiver.kv_group2layeridx
    worker.block_size_scale = receiver.block_size_scale
    worker._get_sfa_replicate_k_block_ids = lambda meta: ((), ())
    worker._get_kv_split_metadata = lambda _, meta: (
        [[30000, 30001]],
        [meta.local_block_ids],
        [meta.remote_block_ids],
        [[[GroupPull(0, 0, 2)], [GroupPull(0, 1, 2, 1, True)]]],
    )
    worker._get_hybrid_remote_port_send_num = lambda *args: {}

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
    # Both TP pulls keep their PP stages, the committed state and full tables.
    assert [task["group_pulls"] for task in queued[2:]] == [
        [GroupPull(0, 0, 2, 0, False, 10, 20)],
        [GroupPull(0, 1, 2, 1, True, 10, 20)],
    ]
    for task in queued[2:]:
        assert "planning_error" not in task
        assert task["local_block_ids"] == ([10, 11, 12],)
        assert task["remote_block_ids"] == (good_blocks,)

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


@pytest.mark.parametrize("mode,expected_local", [("align", 11), ("none", 10), ("all", 10)])
@pytest.mark.parametrize("tp_size,tp_rank,remote_tp_size,ratio,port", [(1, 0, 1, 1, 30000), (4, 3, 2, 2, 30001)])
def test_layerwise_worker_plan_survives_step_copy_and_drives_descriptors(
    mode, expected_local, tp_size, tp_rank, remote_tp_size, ratio, port
):
    spec = MambaSpec(block_size=16, shapes=((2, 3), (2, 2)), dtypes=(torch.float32, torch.float32))
    worker = make_producer(tp_rank, tp=tp_size, layers={"layer": spec}, drafts=1)
    worker.vllm_config.cache_config = SimpleNamespace(mamba_cache_mode=mode, enable_prefix_caching=mode == "align")
    worker.vllm_config.model_config = SimpleNamespace(
        hf_text_config=SimpleNamespace(
            linear_key_head_dim=1, linear_num_key_heads=4, linear_value_head_dim=1, linear_num_value_heads=4
        )
    )
    metadata = MooncakeLayerwiseConnectorMetadata()
    metadata.add_new_req(
        "req",
        [[10, 11, 12]],
        {
            "remote_block_ids": [[20, 21, 22]],
            "remote_tp_size": remote_tp_size,
            "remote_host": "host",
            "remote_port": 30000,
        },
        chunk_finish=True,
    )
    original = copy.deepcopy(metadata.requests["req"])
    worker.prepare_layerwise_step(metadata)
    plan = worker._layerwise_step_plan
    assert plan is not None
    planned = plan.requests["req"]
    assert planned.mamba_state_blocks == {0: (expected_local, 21)}
    assert planned.local_block_ids == original.local_block_ids
    assert planned.remote_block_ids == original.remote_block_ids
    assert planned.remote_port == port
    assert planned.trans_count == [ratio]
    assert metadata.requests["req"] == original

    thread = object.__new__(KVCacheSendingLayerThread)
    thread.vllm_config = worker.vllm_config
    thread.kv_cache_specs = worker.kv_cache_specs
    thread.tp_size, thread.tp_rank = tp_size, tp_rank
    thread.layer_metadata = {"layer": LayerMetadata([0], [1000, 2000], [24, 16], [1, 1])}
    planned.remote_layer_metadata = {"layer": LayerMetadata([0], [3000, 4000], [24 * ratio, 16 * ratio], [1, 1])}
    # Transfer execution has no speculative-slot count: only the plan controls addresses.
    src, dst, lengths = thread.get_transfer_meta(SendTask(), "req", planned, "layer", 0)
    if ratio == 1:
        assert src == [1000 + expected_local * 24, 2000 + expected_local * 16]
        assert dst == [3000 + 21 * 24, 4000 + 21 * 16]
        assert lengths == [24, 16]
    else:
        # TP rank 3 owns the second float in each interleaved pair on the decoder.
        assert src == [1000 + expected_local * 24 + offset for offset in range(0, 24, 4)] + [2000 + expected_local * 16]
        assert dst == [3000 + 21 * 48 + offset for offset in range(4, 48, 8)] + [4000 + 21 * 32 + 16]
        assert lengths == [4] * 6 + [16]


def test_layerwise_unfinished_chunk_does_not_select_state():
    worker = object.__new__(MooncakeLayerwiseConnectorWorker)
    worker.tp_size = worker.tp_rank = 1
    metadata = MooncakeLayerwiseConnectorMetadata()
    metadata.add_new_req("req", [], {"remote_tp_size": 1, "remote_host": "host", "remote_port": 30000})
    assert worker._get_kv_split_metadata_for_mamba(metadata.requests["req"], "req", 0) == {}


@pytest.mark.parametrize("mode", ["align", "none"])
@pytest.mark.parametrize(
    "staged,source_block,drafts", [(False, 3, 2), (False, 3, 7), (True, 7, 2)], ids=["pull-2", "pull-7", "d2rh"]
)
def test_pull_execution_uses_planned_state_or_mapped_host_slot(monkeypatch, staged, source_block, mode, drafts):
    params = _receiver_params(monkeypatch, mode, speculative=staged)
    if staged:
        thread = d2rh.KVCacheRecvingThread(
            **params,
            cpu_kv_caches_base_addr=[[3000, 4000]],
            cpu_block_len_per_addr=[[100, 200]],
            cpu_block_stride_per_addr=[[160, 512]],
            cpu_block_size_scale=[[1, 1]],
            cpu_te_rpc_port=9000,
            cpu_kvcache_manager=MagicMock(),
            remote_local_block_map={"remote-req": {(0, 3, 0): 7, (0, 30, 0): 8, (0, 31, 0): 9}},
        )
        assert thread.mamba_cache_mode == mode
        assert thread.num_speculative_tokens == 2
        host = thread.cpu_host
    else:
        thread = KVCacheRecvingThread(**params)
        host = "host"
        thread.kv_caches_base_addr["remote"][5678] = [[3000, 4000]]
        thread.remote_te_port["remote"][5678] = 9000
        thread.remote_block_stride_per_addr["remote"][5678] = [[160, 512]]

    local_blocks = [2, *range(20, 20 + drafts)]
    remote_blocks = [3] if mode == "align" else [3, *range(30, 30 + drafts)]
    local, remote = (local_blocks.copy(),), (remote_blocks.copy(),)
    pulls = plan_mamba_group_pulls(
        [GroupPull(0, 0, 1)],
        thread.kv_group2layeridx,
        local,
        remote,
        block_size_scale=thread.block_size_scale,
        mamba_cache_mode=mode,
        num_speculative_tokens=drafts,
    )
    thread.add_request("req", "remote-req", local, remote, pulls, "remote", "host", 5678)
    payload = thread.request_queue.get_nowait()
    thread._transfer_kv_cache_all_groups(payload)
    params["engine"].batch_transfer_sync_read.assert_called_once_with(
        f"{host}:9000",
        [1000 + 2 * 128, 2000 + 2 * 256],
        [3000 + source_block * 160, 4000 + source_block * 512],
        [100, 200],
    )
    assert payload["local_block_ids"] == (local_blocks,)
    assert payload["remote_block_ids"] == (remote_blocks,)
