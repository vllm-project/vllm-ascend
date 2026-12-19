# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from types import SimpleNamespace
from unittest.mock import Mock, patch

from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.layerwise.metadata import LAYERWISE_READ_LEASE_TTL_MS
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.layerwise.planes.gva import (
    MemCacheLayerwiseKVPoolScheduler,
)
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.layerwise.pool_scheduler import LayerwiseKVPoolScheduler


def _scheduler():
    scheduler = object.__new__(MemCacheLayerwiseKVPoolScheduler)
    scheduler._wait_for_ssd_prefetch = scheduler.enable_lookup = True
    scheduler.use_eagle = False
    scheduler.cacheable_group_ids = [0]
    scheduler._ssd_pending = {}
    scheduler.load_specs = {"r": SimpleNamespace(pool_hit_tokens=64)}
    scheduler._scheduler_request_read_keys = Mock(return_value={"a", "b"})
    scheduler.store_scheduler = Mock()
    info = Mock()
    info.size.return_value = 1
    info.type_list.return_value = [2]
    info.gva_list.return_value = [123]
    scheduler.store_scheduler.batch_get_resident_key_info.return_value = [info, info]
    scheduler.store_scheduler.batch_remove_lease.return_value = 0
    return scheduler


def test_retry_refetches_evicted_keys_only():
    scheduler = _scheduler()
    store = scheduler.store_scheduler
    store.batch_add_lease.side_effect = [[0, -3101], [-3101, -3101], [0, 0]]
    store.exists.return_value = [1]
    request = SimpleNamespace(request_id="r", block_hashes=[b"a"])
    with (
        patch("time.monotonic", return_value=0) as clock,
        patch.object(LayerwiseKVPoolScheduler, "get_num_new_matched_tokens", return_value=(64, False)) as lookup,
    ):
        assert scheduler.get_num_new_matched_tokens(request, 0) == (None, False)
        store.batch_remove_lease.assert_called_once_with(["a"])
        store.exists.assert_not_called()
        clock.return_value = 0.019
        assert scheduler.get_num_new_matched_tokens(request, 0) == (None, False)
        store.batch_add_lease.assert_called_once()
        clock.return_value = 0.02
        pending = Mock()
        pending.size.return_value = 1
        pending.type_list.return_value = [2, 1]
        store.batch_get_resident_key_info.return_value[1] = pending
        assert scheduler.get_num_new_matched_tokens(request, 0) == (None, False)
        store.exists.assert_called_once_with(["a"])
        clock.return_value = 0.04
        assert scheduler.get_num_new_matched_tokens(request, 0) == (64, False)
        store.batch_remove_lease.assert_called_with(["a", "b"])
        assert store.batch_remove_lease.call_count == 2
        assert store.exists.call_count == lookup.call_count == 1
        assert not scheduler._ssd_pending


def test_inflight_and_dram_keys_skip_refetch():
    scheduler = _scheduler()
    store = scheduler.store_scheduler
    dram, pending = Mock(), Mock()
    for info in (dram, pending):
        info.size.return_value = 1
    dram.type_list.return_value = [1]
    pending.type_list.return_value = [1, 2]
    store.batch_get_resident_key_info.return_value = [dram, pending]
    store.batch_add_lease.return_value = [-3101]
    assert scheduler._ssd_prefetch_pending(["a", "b"], retry=True)
    store.batch_add_lease.assert_called_once_with(["b"], LAYERWISE_READ_LEASE_TTL_MS)
    store.exists.assert_not_called()


def test_refetch_miss_or_invalid_result_falls_back():
    scheduler = _scheduler()
    store = scheduler.store_scheduler
    store.batch_add_lease.return_value = [0, -3101]
    for hits in (None, [], [0], [-1]):
        store.exists.return_value = hits
        assert not scheduler._ssd_prefetch_pending(["a", "b"], retry=True)
    assert store.batch_remove_lease.call_count == 4


def test_timeout_survives_prefix_change_and_allocation_retry():
    scheduler = _scheduler()
    probe = scheduler.store_scheduler
    probe.batch_add_lease.return_value = [0, -3101]
    request = SimpleNamespace(request_id="r", block_hashes=[b"a"])

    def lookup(req, local):
        scheduler.load_specs[req.request_id] = SimpleNamespace(pool_hit_tokens=64, local=local)
        return 64 - local, False

    with (
        patch("time.monotonic", return_value=0) as clock,
        patch.object(LayerwiseKVPoolScheduler, "get_num_new_matched_tokens", side_effect=lookup),
    ):
        assert scheduler.get_num_new_matched_tokens(request, 0) == (None, False)
        clock.return_value = 29.999
        assert scheduler.get_num_new_matched_tokens(request, 32) == (None, False)
        clock.return_value = 30
        assert scheduler.get_num_new_matched_tokens(request, 32) == (32, False)
        assert scheduler.get_num_new_matched_tokens(request, 32) == (32, False)
        assert scheduler.load_specs["r"].local == 32
        assert probe.batch_add_lease.call_count == probe.batch_remove_lease.call_count == 2


def test_deferred_lookup_rechecks_local_prefix():
    scheduler = object.__new__(MemCacheLayerwiseKVPoolScheduler)
    scheduler._wait_for_ssd_prefetch = scheduler.enable_lookup = True
    scheduler.use_eagle = False
    scheduler.cacheable_group_ids = [0]
    scheduler._ssd_pending = {}
    scheduler.load_specs = {}
    scheduler._scheduler_request_read_keys = Mock(return_value={"a"})
    scheduler._ssd_prefetch_pending = Mock(side_effect=[True, False])
    request = SimpleNamespace(request_id="r", block_hashes=[b"a", b"b"])

    def lookup(req, local):
        scheduler.load_specs[req.request_id] = SimpleNamespace(pool_hit_tokens=64)
        return 64 - local, False

    with patch.object(LayerwiseKVPoolScheduler, "get_num_new_matched_tokens", side_effect=lookup) as base:
        assert scheduler.get_num_new_matched_tokens(request, 0) == (None, False)
        assert "r" not in scheduler.load_specs
        assert scheduler.get_num_new_matched_tokens(request, 32) == (32, False)
        assert base.call_count == 2
        assert "r" not in scheduler._ssd_pending
        assert "r" in scheduler.load_specs


def test_cancel_drops_pending_lookup():
    scheduler = _scheduler()
    scheduler.store_scheduler.batch_add_lease.return_value = [-3101, -3101]
    request = SimpleNamespace(request_id="r", block_hashes=[b"a"])
    with patch.object(LayerwiseKVPoolScheduler, "get_num_new_matched_tokens", return_value=(64, False)):
        assert scheduler.get_num_new_matched_tokens(request, 0) == (None, False)
    with patch.object(LayerwiseKVPoolScheduler, "request_finished"):
        scheduler.request_finished(request, [])
    assert not scheduler._ssd_pending
    scheduler.store_scheduler.batch_remove_lease.assert_not_called()


def test_disabled_prefetch_uses_default_lookup():
    scheduler = _scheduler()
    scheduler._wait_for_ssd_prefetch = False
    scheduler._get_scheduler_key_info(["a"])
    scheduler.store_scheduler.batch_get_key_info.assert_called_once_with(["a"])
    scheduler.store_scheduler.batch_get_resident_key_info.assert_not_called()
