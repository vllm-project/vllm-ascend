# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from types import SimpleNamespace
from unittest.mock import Mock, patch

from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.layerwise.planes.gva import (
    MemCacheLayerwiseKVPoolScheduler,
)
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.layerwise.pool_scheduler import LayerwiseKVPoolScheduler


def test_probe_releases_only_acquired_leases():
    scheduler = Mock()
    info = Mock()
    info.size.return_value = 1
    info.type_list.return_value = [2]
    scheduler.store_scheduler.batch_get_resident_key_info.return_value = [info, info]
    probe = scheduler._ssd_probe_client
    probe.batch_add_lease.return_value = [0, -3101]
    assert MemCacheLayerwiseKVPoolScheduler._ssd_prefetch_pending(scheduler, ["a", "b"])
    probe.batch_remove_lease.assert_called_once_with(["a"])
    probe.batch_add_lease.return_value = [0, 0]
    assert not MemCacheLayerwiseKVPoolScheduler._ssd_prefetch_pending(scheduler, ["a", "b"])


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


def test_prefetch_lookup_and_cleanup():
    scheduler = object.__new__(MemCacheLayerwiseKVPoolScheduler)
    scheduler.store_scheduler = Mock()
    scheduler._ssd_pending = {"r": Mock()}
    probe = scheduler._ssd_probe_client = Mock()
    scheduler._wait_for_ssd_prefetch = False
    scheduler._get_scheduler_key_info(["a"])
    scheduler.store_scheduler.batch_get_key_info.assert_called_once_with(["a"])
    scheduler._wait_for_ssd_prefetch = True
    scheduler._get_scheduler_key_info(["b"])
    scheduler.store_scheduler.batch_get_resident_key_info.assert_called_once_with(["b"])
    scheduler.close_lookup_resources()
    scheduler.close_lookup_resources()
    probe.close.assert_called_once_with()
    assert not scheduler._ssd_pending


def test_probe_client_created_at_startup_only_when_enabled():
    config = SimpleNamespace(parallel_config=Mock())
    target = f"{MemCacheLayerwiseKVPoolScheduler.__module__}.memcache_meta_prefetch_configured"
    with patch.object(LayerwiseKVPoolScheduler, "__init__", return_value=None), patch(target) as prefetch:
        for lookup, scheduler_lookup, enabled in [
            (True, True, True),
            (False, True, True),
            (True, False, True),
            (True, True, False),
        ]:
            scheduler = object.__new__(MemCacheLayerwiseKVPoolScheduler)
            scheduler.enable_lookup = lookup
            scheduler.use_scheduler_lookup = scheduler_lookup
            scheduler.layerwise_backend = Mock()
            prefetch.return_value = enabled
            scheduler.__init__(config, True)
            create = scheduler.layerwise_backend.create_scheduler_client
            if lookup and scheduler_lookup and enabled:
                create.assert_called_once_with(config.parallel_config)
                assert scheduler._ssd_probe_client is create.return_value
            else:
                create.assert_not_called()
                assert scheduler._ssd_probe_client is None
