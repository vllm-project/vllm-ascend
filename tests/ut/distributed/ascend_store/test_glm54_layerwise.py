# SPDX-License-Identifier: Apache-2.0

from threading import Event, Lock
from types import SimpleNamespace as NS
from unittest import TestCase
from unittest.mock import Mock

import numpy as np
import pytest
import torch

from tests.ut.distributed.ascend_store.test_pool_worker import make_worker
from vllm_ascend.core.kv_cache_compat import KVCacheGroupSpec
from vllm_ascend.core.kv_cache_interface import AscendMLAAttentionSpec
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.backend.memcache_backend import MemcacheBackend
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.layerwise.planes.gva import GvaDataPlane
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.layerwise.pool_scheduler import LayerwiseKVPoolScheduler
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.layerwise.pool_worker import LayerwiseKVPoolWorker
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.transfer_metadata import RequestTransferState
from vllm_ascend.models.glm54.cache_config import Glm54WindowCacheSpec


@pytest.mark.parametrize("dcp_size", [1, 8])
def test_dcp_scheduler_and_worker_use_each_groups_logical_block_size(monkeypatch, dcp_size):
    plan = NS(
        num_blocks=32,
        hash_block_size=128,
        cache_hit_alignment_tokens=128 * dcp_size,
        prefix_cache_retention_interval=1,
        kv_cache_groups=[
            KVCacheGroupSpec(
                ["model.layers.0.attn"],
                AscendMLAAttentionSpec(
                    block_size=128,
                    num_kv_heads=1,
                    head_size=2,
                    dtype=torch.bfloat16,
                    dcp_sharded=True,
                ),
            ),
            KVCacheGroupSpec(
                ["model.layers.1.window"],
                Glm54WindowCacheSpec(
                    block_size=128,
                    num_kv_heads=1,
                    head_size=2,
                    dtype=torch.bfloat16,
                    sliding_window=128,
                    dcp_sharded=False,
                ),
            ),
        ],
    )
    owner = TestCase()
    try:
        worker = make_worker(
            owner,
            use_layerwise=True,
            use_mla=True,
            tp_size=8,
            dcp_size=dcp_size,
            cache_block_size=128,
            kv_cache_config=plan,
            extra_config={"backend": "memcache"},
        )
        monkeypatch.setattr(MemcacheBackend, "create_scheduler_client", Mock())
        scheduler = LayerwiseKVPoolScheduler(worker.vllm_config, True, plan)
        assert scheduler.grouped_block_size == worker.grouped_block_size == [128 * dcp_size, 128]
        for group_id in range(2):
            assert scheduler.layerwise_keys.make_hit_check_keys(group_id, "hash", 1) == [
                worker._make_layerwise_full_key(group_id, "hash")
            ]
    finally:
        owner.doCleanups()


def setup_worker():
    worker = object.__new__(LayerwiseKVPoolWorker)
    worker.pp_size = 1
    worker.num_layers = 1
    worker.num_kv_cache_groups = 2
    worker.glm54_window_groups = frozenset({1})
    worker.current_layer = 0
    worker.layerwise_offload = False
    worker.use_block_key_layerwise = False
    return worker


@pytest.mark.parametrize("selected", [None, [True, False, True, True]])
def test_sparse_window_masks_freed_pages_before_pool_allocation(selected):
    worker = setup_worker()
    worker._masked_runs_cache = {}
    worker.use_block_key_layerwise = False
    worker._compute_reachable_store_masks = Mock(return_value=(None, selected))
    worker._groups_for_layerwise_transfer = Mock(return_value=[])
    worker._build_shared_save_data = Mock()
    worker._build_shared_load_data = Mock()
    worker._data_plane = Mock()
    request = NS(transfer=RequestTransferState(), can_save=True, block_ids_by_group=[[1, 2, 3, 4], [0, 8, 9, 10]])
    expected = [False, True, True, True] if selected is None else [False, False, True, True]

    def prepare(requests):
        assert requests == [request]
        assert request.transfer.store_masks == (None, expected)
        return {}

    worker._data_plane.prepare_sessions.side_effect = prepare
    worker.process_layer_data([request])
    worker._data_plane.prepare_sessions.assert_called_once_with([request])


@pytest.mark.parametrize("failure", ["request", "block", "receiver"])
def test_glm54_rejects_incomplete_resident_prefix(failure):
    worker = setup_worker()
    worker.layer_load_tasks = [[]]
    worker.layer_load_finished_events = [Event()]
    worker.prefetch_layer_map = {}
    worker.external_slot_release_waiter = None
    worker._submit_ready_layer_loads = Mock()
    worker.kv_recv_thread = Mock(load_disabled=Event())
    worker._invalid_block_ids_lock = Lock()
    worker._invalid_block_ids = {1} if failure == "block" else set()
    worker._failed_requests = {"r"} if failure == "request" else set()
    worker._layer_load_aborted = Event()
    if failure == "receiver":
        worker.kv_recv_thread.load_disabled.set()

    with pytest.raises(RuntimeError, match="partially restored KV prefix"):
        worker.wait_for_layer_load()
    assert worker._layer_load_aborted.is_set()


def test_cold_prefix_requires_live_window_destinations():
    worker = setup_worker()
    worker.pp_rank = worker.dcp_rank = 0
    worker.pcp_rank = 1
    worker.cacheable_group_ids = {0, 1}
    worker.grouped_block_size = [128, 128]
    worker.hash_block_size = 128
    worker.metadata = [NS(head_or_tp_rank=0), NS(head_or_tp_rank=0)]
    worker.layerwise_keys = MemcacheBackend.bind_layerwise_keys(
        vllm_config=NS(
            parallel_config=NS(tensor_parallel_size=1, pipeline_parallel_size=1, prefill_context_parallel_size=8)
        ),
        kv_cache_config=None,
        model_name="glm54",
        use_hybrid=True,
        grouped_block_size=worker.grouped_block_size,
    )
    worker._compute_reachable_load_masks = Mock(return_value=(None, [False, True]))
    transfer = RequestTransferState(block_ids_by_group_np=[np.array([1, 2]), np.array([0, 3])])
    request = NS(
        req_id="cold",
        load_spec=NS(kvpool_cached_tokens=256, pool_hit_tokens=256, vllm_cached_tokens=0),
        block_hashes=["a", "b"],
        transfer=transfer,
        get_block_ids_array=transfer.get_block_ids_array,
    )
    plane = GvaDataPlane(worker)
    groups, keys = plane._plan_load_gvas_for_request(request)
    assert [group.block_indices for group in groups] == [[0, 1], [1]]
    assert set(keys) == {"glm54@0@a@0", "glm54@0@b@0", "glm54@1@b@0"}
    transfer.block_ids_by_group_np[1][1] = 0
    assert plane._plan_load_gvas_for_request(request) is None
