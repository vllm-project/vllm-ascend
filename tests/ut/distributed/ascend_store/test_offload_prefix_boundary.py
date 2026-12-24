# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Initial prefix adoption must agree with shared-layer recovery."""

from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
import torch
from vllm.config import KVTransferConfig
from vllm.v1.core.kv_cache_manager import KVCacheManager
from vllm.v1.kv_cache_interface import KVCacheConfig

from tests.ut.distributed.ascend_store.cache_config_helpers import make_resolved_cache_config
from tests.ut.distributed.ascend_store.test_pool_scheduler import make_config
from tests.ut.distributed.kv_transfer.kv_connector_utils import create_request
from vllm_ascend.core.kv_cache_compat import FullAttentionSpec, KVCacheGroupSpec, SlidingWindowSpec
from vllm_ascend.core.layerwise_offload_scheduler import LayerwiseOffloadScheduler
from vllm_ascend.distributed.kv_transfer.ascend_multi_connector import AscendMultiConnector
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.ascend_store_connector import AscendStoreConnector
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.backend import get_backend_class
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.layerwise.layerwise_cache_layout import (
    LAYERWISE_REUSE_BACKING_BYTES,
)
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.layerwise.planes.gva import GvaDataPlane
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.layerwise.pool_scheduler import LayerwiseKVPoolScheduler
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.metadata import AscendConnectorMetadata, StoreLookupResult
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.pool_scheduler import BaseKVPoolScheduler
from vllm_ascend.platform import _setup_layerwise_offload_scheduler


def make_pool(*, offload=True, hybrid=False, scheduler_cls=None):
    config = make_config(extra_config={"backend": "memcache", "use_layerwise": True})
    if scheduler_cls is not None:
        config.scheduler_config.get_scheduler_cls.return_value = scheduler_cls
    groups = [
        KVCacheGroupSpec(["full"], FullAttentionSpec(block_size=16, num_kv_heads=1, head_size=1, dtype=torch.float32))
    ]
    if hybrid:
        groups.append(
            KVCacheGroupSpec(
                ["window"],
                SlidingWindowSpec(block_size=16, num_kv_heads=1, head_size=1, dtype=torch.float32, sliding_window=16),
            )
        )
    cache = KVCacheConfig(num_blocks=64, kv_cache_tensors=[], kv_cache_groups=groups)
    if offload:
        cache.kv_transfer_config = SimpleNamespace(kv_connector_extra_config={LAYERWISE_REUSE_BACKING_BYTES: 4096})
    with patch.object(get_backend_class("memcache"), "create_scheduler_client"):
        pool = LayerwiseKVPoolScheduler(config, True, make_resolved_cache_config(config, cache))
    return pool, cache


def make_core(pool, manager):
    connector = AscendStoreConnector.__new__(AscendStoreConnector)
    connector.connector_scheduler = pool
    core = LayerwiseOffloadScheduler.__new__(LayerwiseOffloadScheduler)
    core.connector = connector
    core.kv_cache_manager = manager
    return core


@pytest.mark.parametrize("local_hit,pool_hit", [(118784, 114688), (114688, 114688), (110592, 114688), (118784, 0)])
def test_initial_hit_uses_one_lookup_and_one_recovery_endpoint(local_hit, pool_hit):
    pool, _ = make_pool()
    request = create_request(1, num_tokens=131072)
    manager = MagicMock()
    manager.get_computed_blocks.side_effect = lambda req, bound: ("blocks", min(local_hit, bound), 0)
    core = make_core(pool, manager)
    with patch.object(pool, "_lookup_external_hit_tokens_bounded", return_value=StoreLookupResult(pool_hit)) as lookup:
        _, local, _, diverged = core._get_local_prefix_cache_hit(request)
        external, _ = core.connector.get_num_new_matched_tokens(request, local)

    assert local + external == pool_hit
    assert not diverged
    lookup.assert_called_once()
    if pool_hit:
        spec = pool.load_specs[request.request_id]
        assert spec.kvpool_cached_tokens == local + external
        assert spec.can_load  # Equal local/pool hits still restore shared layers.
    else:
        assert request.request_id not in pool.load_specs


def test_push_window_bounds_local_and_external_prefix_adoption():
    pool, _ = make_pool()
    request = create_request(1, num_tokens=96)
    request.kv_transfer_params = {"do_remote_decode": True, "retained_window_start": 48}
    manager = MagicMock()
    manager.get_computed_blocks.return_value = ("blocks", 48, 0)
    core = make_core(pool, manager)
    with patch.object(pool, "_lookup_external_hit_tokens_bounded", return_value=StoreLookupResult(48)) as lookup:
        _, local, _, _ = core._get_local_prefix_cache_hit(request)
        external, _ = core.connector.get_num_new_matched_tokens(request, local)

    lookup.assert_called_once_with(request, 0, 48)
    manager.get_computed_blocks.assert_called_once_with(request, 48)
    assert local + external == 48


@pytest.mark.parametrize("hybrid", [False, True])
@pytest.mark.parametrize("a_finished", [False, True])
def test_b_adopts_blocks_at_its_endpoint_without_changing_a(hybrid, a_finished):
    pool, cache = make_pool(hybrid=hybrid)
    manager = KVCacheManager(cache, max_model_len=128, scheduler_block_size=16, hash_block_size=16, enable_caching=True)
    a = create_request(1, num_tokens=96)
    assert manager.allocate_slots(a, 64) is not None
    a.num_computed_tokens = 64
    if a_finished:
        manager.free(a)
    b = create_request(1, num_tokens=96)
    b.request_id = "B"
    core = make_core(pool, manager)
    with patch.object(pool, "_lookup_external_hit_tokens_bounded", return_value=StoreLookupResult(48)):
        blocks, local, _, _ = core._get_local_prefix_cache_hit(b)
        external, _ = core.connector.get_num_new_matched_tokens(b, local)
    assert local + external == 48
    assert (
        manager.allocate_slots(
            b, 16, num_new_computed_tokens=local, new_computed_blocks=blocks, num_external_computed_tokens=external
        )
        is not None
    )
    if hybrid:
        # The page containing tokens 32..47 is required at B's endpoint 48.
        assert manager.get_block_ids(b.request_id)[1][2] != 0
    assert a.num_computed_tokens == 64
    running_spec = pool._running_load_spec(SimpleNamespace(req_id=a.request_id), 64)
    assert running_spec.kvpool_cached_tokens == 64
    assert running_spec.layerwise_previous_step


def test_retry_reprobes_pool_and_clears_stale_load():
    pool, _ = make_pool()
    request = create_request(1, num_tokens=96)
    with patch.object(
        pool, "_lookup_external_hit_tokens_bounded", side_effect=[StoreLookupResult(64), StoreLookupResult(0)]
    ) as lookup:
        assert pool.get_local_cache_hit_limit(request) == 64
        # Admission was deferred before consuming the prepared hit.
        assert pool.get_local_cache_hit_limit(request) == 0
        assert pool.get_num_new_matched_tokens(request, 0) == (0, False)
    assert lookup.call_count == 2
    assert not pool.load_specs
    assert not pool._prepared_prefix_loads


@pytest.mark.parametrize("block_key", [False, True])
def test_finished_and_preempted_plans_are_discarded_without_losing_snapshot_identity(block_key):
    pool, _ = make_pool()
    pool.use_block_key_layerwise = block_key
    pool._prepared_prefix_loads = dict.fromkeys(["finished", "preempted", "waiting"])
    output = SimpleNamespace(finished_req_ids={"finished"}, preempted_req_ids={"preempted"})
    metadata = AscendConnectorMetadata(set())
    metadata.add_request(SimpleNamespace(req_id="running"))
    with patch.object(BaseKVPoolScheduler, "build_connector_meta", return_value=metadata):
        assert pool.build_connector_meta(output) is metadata
    assert list(pool._prepared_prefix_loads) == ["waiting"]
    assert bool(metadata.snapshot_batch_id) is block_key


@pytest.mark.parametrize("lookup_enabled,local_only", [(False, False), (True, True)])
def test_disabled_external_reads_recompute_displaced_prefix(lookup_enabled, local_only):
    pool, _ = make_pool()
    pool.enable_lookup = lookup_enabled
    request = create_request(1, num_tokens=96)
    if local_only:
        request.prefix_cache_hit_limit = 64
    with patch.object(pool, "_lookup_external_hit_tokens_bounded") as lookup:
        assert pool.get_local_cache_hit_limit(request) == 0
        assert pool.get_num_new_matched_tokens(request, 0) == (0, False)
    lookup.assert_not_called()


def test_non_offload_and_running_requests_do_not_probe_initial_prefix():
    pool, _ = make_pool(offload=False)
    request = create_request(1, num_tokens=96)
    with patch.object(pool, "_lookup_external_hit_tokens_bounded") as lookup:
        assert pool.get_local_cache_hit_limit(request) is None
        pool.layerwise_offload = True
        request.num_computed_tokens = 64
        assert pool.get_local_cache_hit_limit(request) is None
    lookup.assert_not_called()


def test_existing_upper_bound_is_used_for_pool_lookup():
    pool, _ = make_pool()
    request = create_request(1, num_tokens=96)
    with patch.object(pool, "_lookup_external_hit_tokens_bounded", return_value=StoreLookupResult(32)) as lookup:
        assert pool.get_local_cache_hit_limit(request, 40) == 32
    lookup.assert_called_once_with(request, 0, 40)


@pytest.mark.parametrize("pool_first", [False, True])
def test_multi_preserves_provider_order_and_discards_unselected_offload_load(pool_first):
    pool, _ = make_pool()
    store = make_core(pool, None).connector

    class OtherConnector:
        def get_num_new_matched_tokens(self, request, num_computed_tokens):
            return 64 - num_computed_tokens, False

    other = OtherConnector()
    multi = AscendMultiConnector.__new__(AscendMultiConnector)
    multi._connectors = [store, other] if pool_first else [other, store]
    multi._range_load = False
    multi._requests_to_connector = {}
    request = create_request(1, num_tokens=96)
    with patch.object(pool, "_lookup_external_hit_tokens_bounded", return_value=StoreLookupResult(48)):
        assert multi.get_local_cache_hit_limit(request) == 48
        external, _ = multi.get_num_new_matched_tokens(request, 32)
    assert external == (16 if pool_first else 32)
    assert (request.request_id in pool.load_specs) == pool_first


def test_multi_pd_handoff_does_not_prepare_second_store_window():
    pool, _ = make_pool()
    store = make_core(pool, None).connector

    class PDConnector:
        def get_num_new_matched_tokens(self, request, num_computed_tokens):
            return 64 - num_computed_tokens, False

    multi = AscendMultiConnector.__new__(AscendMultiConnector)
    multi._connectors = [store, PDConnector()]
    multi._range_load = False
    multi._requests_to_connector = {}
    multi._glm54_pd_reader_index = 1
    request = create_request(1, num_tokens=96, do_remote_prefill=True)
    with patch.object(pool, "_lookup_external_hit_tokens_bounded") as lookup:
        assert multi.get_local_cache_hit_limit(request) is None
        assert multi.get_num_new_matched_tokens(request, 32) == (32, False)
    lookup.assert_not_called()
    assert not pool.load_specs


def test_offload_gva_mask_uses_effective_hit_not_save_skip_boundary():
    # No device copies are needed to check which endpoint drives the masks.
    worker = SimpleNamespace(
        layerwise_offload=True,
        use_eagle=False,
        num_kv_cache_groups=0,
        _compute_reachable_load_masks=MagicMock(return_value=None),
    )
    request = SimpleNamespace(
        req_id="B",
        transfer=SimpleNamespace(load_masks=None),
        load_spec=SimpleNamespace(kvpool_cached_tokens=48, pool_hit_tokens=64, layerwise_previous_step=False),
        block_hashes=[],
    )
    GvaDataPlane(worker)._plan_load_gvas_for_request(request)
    worker._compute_reachable_load_masks.assert_called_once_with(request, 48)


@pytest.mark.parametrize("async_scheduling", [False, True])
def test_platform_selects_matching_default_scheduler(async_scheduling):
    config = SimpleNamespace(
        kv_transfer_config=KVTransferConfig(
            kv_connector="AscendStoreConnector",
            kv_role="kv_producer",
            kv_connector_extra_config={"backend": "memcache", "use_layerwise": True, "layerwise_num_shared_buffers": 4},
        ),
        scheduler_config=SimpleNamespace(scheduler_cls=None, async_scheduling=async_scheduling),
    )
    ascend = SimpleNamespace(scheduler_config=SimpleNamespace(enable_balance_scheduling=False))
    _setup_layerwise_offload_scheduler(config, ascend)
    expected = "LayerwiseOffloadAsyncScheduler" if async_scheduling else "LayerwiseOffloadScheduler"
    assert config.scheduler_config.scheduler_cls.endswith("." + expected)


def test_platform_preserves_specialized_scheduler_and_non_offload_custom_class():
    from vllm_ascend.core.batch_job_aware_scheduler import BatchJobAwareAsyncScheduler

    config = SimpleNamespace(
        kv_transfer_config=KVTransferConfig(
            kv_connector="AscendStoreConnector",
            kv_role="kv_producer",
            kv_connector_extra_config={"backend": "memcache", "use_layerwise": True, "layerwise_num_shared_buffers": 4},
        ),
        scheduler_config=SimpleNamespace(scheduler_cls=BatchJobAwareAsyncScheduler, async_scheduling=True),
    )
    ascend = SimpleNamespace(scheduler_config=SimpleNamespace(enable_balance_scheduling=False))
    _setup_layerwise_offload_scheduler(config, ascend)
    assert config.scheduler_config.scheduler_cls is BatchJobAwareAsyncScheduler
    # The flag alone does not establish that this model's cache plan reuses
    # layers. Preserve its custom class until the resolved plan is available.
    config.scheduler_config.scheduler_cls = "custom.scheduler.Class"
    _setup_layerwise_offload_scheduler(config, ascend)
    assert config.scheduler_config.scheduler_cls == "custom.scheduler.Class"
    config.kv_transfer_config.kv_connector_extra_config.pop("layerwise_num_shared_buffers")
    config.scheduler_config.scheduler_cls = "custom.scheduler.Class"
    _setup_layerwise_offload_scheduler(config, ascend)
    assert config.scheduler_config.scheduler_cls == "custom.scheduler.Class"


def test_unsupported_scheduler_is_rejected_only_for_actual_layer_reuse():
    class CustomScheduler:
        pass

    make_pool(offload=False, scheduler_cls=CustomScheduler)
    with pytest.raises(ValueError, match="coordinates local prefix recovery"):
        make_pool(offload=True, scheduler_cls=CustomScheduler)
