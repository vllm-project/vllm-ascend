# SPDX-License-Identifier: Apache-2.0
"""Mamba state selection belongs to worker planning, before transfer execution."""

import copy
import queue
import threading
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch
from vllm.distributed.kv_transfer.kv_connector.utils import BlockIds
from vllm.v1.kv_cache_interface import MambaSpec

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
    TransferRequest,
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
        ([1], [2, 3], "align", 0, True, "exactly one normalized"),
        ([1], [2], "none", 2, True, "Invalid Mamba"),
        ([1], [2, 3], "align", 1, False, "Invalid Mamba"),
        ([], [2], "none", 0, True, "Invalid Mamba"),
    ],
)
def test_invalid_state_allocation_rejected_during_planning(local, remote, mode, drafts, is_pull, error):
    with pytest.raises(RuntimeError, match=error):
        select_mamba_state_blocks(local, remote, mamba_cache_mode=mode, num_speculative_tokens=drafts, is_pull=is_pull)


@pytest.mark.parametrize("independent", [False, True])
def test_pull_plan_preserves_tp_pp_and_full_block_tables(independent):
    groups = {
        0: ({"kv_cache_spec_type": "FullAttentionSpec", "kv_cache_group_id": 0}, [0]),
        1: ({"kv_cache_spec_type": "FullAttentionSpec", "kv_cache_group_id": 0}, [1]),
        2: ({"kv_cache_spec_type": "MambaSpec", "kv_cache_group_id": 1}, [2]),
    }
    scales = [[1], [2 if independent else 1], [1]]
    local: BlockIds = ([1, 2], [10, 11, 12])
    remote: BlockIds = ([3, 4], [20, 21, 22])
    if independent:
        local = ([1, 2], [5, 6, 7, 8], [10, 11, 12])
        remote = ([3, 4], [9, 10, 11, 12], [20, 21, 22])
    original = copy.deepcopy((local, remote))
    pulls = [GroupPull(0, 1, 2, 1), GroupPull(2, 1, 2, 1, True)]
    planned = plan_mamba_group_pulls(
        pulls, groups, local, remote, block_size_scale=scales, mamba_cache_mode="none", num_speculative_tokens=1
    )
    assert planned[0] is pulls[0]
    assert planned[1] == GroupPull(2, 1, 2, 1, True, 10, 21)
    assert pulls[1].local_state_block_id is None
    assert (local, remote) == original
    payload = TransferRequest("req", "remote-req", local, remote, planned, "remote", "host", 1234).as_legacy_dict()
    assert payload["local_block_ids"] is local
    assert payload["remote_block_ids"] is remote
    assert TransferRequest.from_legacy_dict(payload).group_pulls == planned


def test_empty_state_group_remains_notification_only():
    pulls = [GroupPull(0, 0, 1)]
    groups = {0: ({"kv_cache_spec_type": "MambaSpec"}, [0])}
    planned = plan_mamba_group_pulls(
        pulls, groups, ([],), ([3, 4],), block_size_scale=[[1]], mamba_cache_mode="align", num_speculative_tokens=7
    )
    assert planned == pulls


def test_pull_worker_enqueues_explicit_state_plan():
    worker = object.__new__(MooncakeConnectorWorker)
    worker.vllm_config = SimpleNamespace(
        cache_config=SimpleNamespace(mamba_cache_mode="none", enable_prefix_caching=False),
        speculative_config=SimpleNamespace(num_speculative_tokens=1),
    )
    worker._prefill_tp_size = 2
    spec = LegacyMambaSpec(block_size=16, shapes=((2, 3), (2, 2)), dtypes=(torch.float32, torch.float32))
    group = worker._serialize_kv_group_spec(SimpleNamespace(layer_names=["state"], kv_cache_spec=spec))
    assert group["kv_cache_spec_type"] == "MambaSpec"
    worker.kv_group2layeridx = {0: (group, [0])}
    worker.block_size_scale = [[1]]
    worker._is_hma_required = True
    worker.kv_send_thread = None
    worker.kv_recv_thread = object.__new__(KVCacheRecvingThread)
    worker.kv_recv_thread.request_queue = queue.Queue()
    worker._get_sfa_replicate_k_block_ids = lambda meta: ((), ())
    worker._get_kv_split_metadata = lambda _, meta: ([[30000, 30001]], [meta.local_block_ids], [meta.remote_block_ids])
    worker._get_group_pulls_metadata = lambda *args: [[[GroupPull(0, 0, 2)], [GroupPull(0, 1, 2, 1, True)]]]
    worker._get_hybrid_remote_port_send_num = lambda *args: {}
    worker._get_remote_host_info_by_port = lambda *args: ("host", "remote")
    metadata = MooncakeConnectorMetadata()
    metadata.add_new_req(
        "req",
        ([10, 11],),
        16,
        {
            "remote_block_ids": ([20, 21],),
            "remote_request_id": "remote-req",
            "remote_ptp_size": 2,
            "remote_port": 30000,
            "remote_host": "host",
            "remote_engine_id": "remote",
            "remote_block_size": 16,
            "num_prompt_blocks": 1,
        },
    )
    worker.start_load_kv(metadata)
    queued = [worker.kv_recv_thread.request_queue.get_nowait() for _ in range(2)]
    assert [task["group_pulls"][0] for task in queued] == [
        GroupPull(0, 0, 2, 0, False, 10, 20),
        GroupPull(0, 1, 2, 1, True, 10, 20),
    ]
    assert all(task["local_block_ids"] == ([10, 11],) for task in queued)
    assert all(task["remote_block_ids"] == ([20, 21],) for task in queued)


def _planned_state_payload(thread, mode):
    local, remote = ([2, 20, 21],), ([3] if mode == "align" else [3, 30, 31],)
    pulls = plan_mamba_group_pulls(
        [GroupPull(0, 0, 1)],
        thread.kv_group2layeridx,
        local,
        remote,
        block_size_scale=thread.block_size_scale,
        mamba_cache_mode=mode,
        num_speculative_tokens=2,
    )
    return TransferRequest("req", "remote-req", local, remote, pulls, "remote", "host", 5678).as_legacy_dict()


def test_pull_execution_uses_planned_state_with_full_tables():
    thread = object.__new__(KVCacheRecvingThread)
    thread.tp_rank = 0
    thread.tp_size = 1
    thread.local_engine_id = "local"
    thread.local_handshake_port = 1234
    thread.remote_metadata_lock = threading.Lock()
    thread.kv_caches_base_addr = {"local": {1234: [[1000, 2000]]}, "remote": {5678: [[3000, 4000]]}}
    thread.remote_te_port = {"remote": {5678: 9000}}
    thread.remote_block_stride_per_addr = {"remote": {5678: [[160, 512]]}}
    thread.kv_group2layeridx = {0: ({"kv_cache_spec_type": "MambaSpec"}, [0])}
    thread.remote_kv_group2layeridx = {}
    thread.block_size_scale = [[1, 1]]
    thread.block_len_per_addr = [[100, 200]]
    thread.block_stride_per_addr = [[128, 256]]
    thread.pp_layer_indices = {0: (0, 1)}
    thread.vllm_config = SimpleNamespace(speculative_config=None)
    thread.engine = MagicMock()
    thread.engine.batch_transfer_sync_read.return_value = 0
    payload = _planned_state_payload(thread, "none")
    thread._transfer_kv_cache_all_groups(payload)
    thread.engine.batch_transfer_sync_read.assert_called_once_with(
        "host:9000", [1000 + 2 * 128, 2000 + 2 * 256], [3000 + 3 * 160, 4000 + 3 * 512], [100, 200]
    )
    assert payload["local_block_ids"] == ([2, 20, 21],)
    assert payload["remote_block_ids"] == ([3, 30, 31],)


@pytest.mark.parametrize("mode,expected_local", [("align", 11), ("none", 10), ("all", 10)])
@pytest.mark.parametrize("tp_size,tp_rank,remote_tp_size", [(1, 0, 1), (4, 3, 2)])
def test_layerwise_worker_plan_survives_step_copy_and_drives_descriptors(
    mode, expected_local, tp_size, tp_rank, remote_tp_size
):
    worker = object.__new__(MooncakeLayerwiseConnectorWorker)
    worker.vllm_config = SimpleNamespace(
        kv_transfer_config=SimpleNamespace(is_kv_producer=True),
        cache_config=SimpleNamespace(mamba_cache_mode=mode, enable_prefix_caching=mode == "align"),
        speculative_config=SimpleNamespace(num_speculative_tokens=1),
        model_config=SimpleNamespace(
            hf_text_config=SimpleNamespace(
                linear_key_head_dim=1, linear_num_key_heads=4, linear_value_head_dim=1, linear_num_value_heads=4
            )
        ),
    )
    worker.tp_size, worker.tp_rank = tp_size, tp_rank
    worker.num_kv_cache_groups = 1
    worker.kv_cache_specs = [MambaSpec(block_size=16, shapes=((2, 3), (2, 2)), dtypes=(torch.float32, torch.float32))]
    worker.total_layers = 1
    worker.attn_resharding_group_idx = set()
    worker.block_size = [16]
    worker.kernel_block_size_scale = [1]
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
    ratio = tp_size // remote_tp_size
    assert planned.remote_port == 30000 + tp_rank // ratio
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
        assert src[0] == 1000 + expected_local * 24
        assert dst[0] == 3000 + 21 * 48 + 4
        assert src[-1] == 2000 + expected_local * 16
        assert dst[-1] == 4000 + 21 * 32 + 16
        assert lengths == [4] * 6 + [16]


def test_layerwise_unfinished_chunk_does_not_select_state():
    worker = object.__new__(MooncakeLayerwiseConnectorWorker)
    worker.tp_size = worker.tp_rank = 1
    metadata = MooncakeLayerwiseConnectorMetadata()
    metadata.add_new_req("req", [], {"remote_tp_size": 1, "remote_host": "host", "remote_port": 30000})
    assert worker._get_kv_split_metadata_for_mamba(metadata.requests["req"], 0, "req", 0) == {}


@pytest.mark.parametrize("mode", ["align", "none"])
def test_d2rh_keeps_legacy_attributes_and_maps_full_source_blocks_to_host_slots(monkeypatch, mode):
    monkeypatch.setattr(pull_threads, "ThreadPoolExecutor", MagicMock())
    monkeypatch.setattr(pull_threads, "enable_sfa_dcp_replicated_indexer", lambda config: False)
    config = SimpleNamespace(
        model_config=SimpleNamespace(
            is_deepseek_mla=False,
            hf_text_config=SimpleNamespace(num_hidden_layers=1),
            get_total_num_hidden_layers=lambda: 1,
        ),
        kv_transfer_config=SimpleNamespace(get_from_extra_config=lambda key, default: default),
        cache_config=SimpleNamespace(mamba_cache_mode=mode, enable_prefix_caching=mode == "align", block_size=16),
        speculative_config=SimpleNamespace(num_speculative_tokens=2, method="mtp"),
    )
    groups = {0: ({"kv_cache_spec_type": "MambaSpec"}, [0])}
    engine = MagicMock()
    engine.batch_transfer_sync_read.return_value = 0
    thread = d2rh.KVCacheRecvingThread(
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
    payload = _planned_state_payload(thread, mode)
    thread._transfer_kv_cache_all_groups(payload)
    engine.batch_transfer_sync_read.assert_called_once_with(
        f"{thread.cpu_host}:9000",
        [1000 + 2 * 128, 2000 + 2 * 256],
        [3000 + 7 * 160, 4000 + 7 * 512],
        [100, 200],
    )
    assert payload["remote_block_ids"] == ([3] if mode == "align" else [3, 30, 31],)
