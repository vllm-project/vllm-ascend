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
    scheduler._ssd_probe_client = Mock()
    scheduler._ssd_probe_client.batch_remove_lease.return_value = 0
    scheduler._ssd_probe_client.batch_add_lease.return_value = [0, 0]
    return scheduler


def test_partial_release_then_full_handoff():
    scheduler = _scheduler()
    probe = scheduler._ssd_probe_client
    probe.batch_add_lease.side_effect = [[0, -3101], [0, 0]]
    request = SimpleNamespace(request_id="r", block_hashes=[b"a"])
    with (
        patch("time.monotonic", return_value=0) as clock,
        patch.object(LayerwiseKVPoolScheduler, "get_num_new_matched_tokens", return_value=(64, False)) as lookup,
    ):
        assert scheduler.get_num_new_matched_tokens(request, 0) == (None, False)
        probe.batch_remove_lease.assert_called_once_with(["a"])
        clock.return_value = 0.019
        assert scheduler.get_num_new_matched_tokens(request, 0) == (None, False)
        probe.batch_add_lease.assert_called_once()
        clock.return_value = 0.02
        assert scheduler.get_num_new_matched_tokens(request, 0) == (64, False)
        assert scheduler.get_num_new_matched_tokens(request, 0) == (64, False)
        lookup.assert_called_once()
        assert probe.batch_add_lease.call_count == 2
        assert probe.batch_add_lease.call_args.args[0] == ["a", "b"]
        scheduler._scheduler_read_keys = Mock(return_value=["a", "b"])
        scheduler._scheduler_read_leases = {}
        scheduler._read_lease_ids = iter([1])
        scheduler._read_lease_worker_count = 2

        def acquire(keys, ttl):
            probe.batch_remove_lease.assert_called_once_with(["a"])
            return [0, 0]

        scheduler.store_scheduler.batch_add_lease.side_effect = acquire
        lease = scheduler._prepare_scheduler_read_lease(SimpleNamespace(requests=[SimpleNamespace(req_id="r")]))
        assert lease.key_gva_map == {"a": 123, "b": 123}
        probe.batch_remove_lease.assert_called_with(["a", "b"])
        assert not scheduler._ssd_pending


def test_timeout_survives_prefix_change_and_allocation_retry():
    scheduler = _scheduler()
    probe = scheduler._ssd_probe_client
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


def test_cancel_and_failed_handoff_release_separate_references():
    scheduler = _scheduler()
    probe = scheduler._ssd_probe_client
    with patch.object(LayerwiseKVPoolScheduler, "get_num_new_matched_tokens", return_value=(64, False)):
        for rid in ("r", "cancelled"):
            scheduler.load_specs[rid] = SimpleNamespace(pool_hit_tokens=64)
            request = SimpleNamespace(request_id=rid, block_hashes=[b"a"])
            assert scheduler.get_num_new_matched_tokens(request, 0) == (64, False)
    with patch.object(LayerwiseKVPoolScheduler, "request_finished"):
        scheduler.request_finished(request, [])
    probe.batch_remove_lease.assert_called_once_with(["a", "b"])
    with patch.object(LayerwiseKVPoolScheduler, "_prepare_scheduler_read_lease", return_value=None):
        assert scheduler._prepare_scheduler_read_lease(SimpleNamespace(requests=[SimpleNamespace(req_id="r")])) is None
    assert probe.batch_remove_lease.call_count == 2
    assert not scheduler._ssd_pending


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
    scheduler = _scheduler()
    probe = scheduler._ssd_probe_client
    scheduler._wait_for_ssd_prefetch = False
    scheduler._get_scheduler_key_info(["a"])
    scheduler.store_scheduler.batch_get_key_info.assert_called_once_with(["a"])
    scheduler._wait_for_ssd_prefetch = True
    scheduler._get_scheduler_key_info(["b"])
    scheduler.store_scheduler.batch_get_resident_key_info.assert_called_once_with(["b"])
    with patch.object(LayerwiseKVPoolScheduler, "get_num_new_matched_tokens", return_value=(64, False)):
        scheduler.get_num_new_matched_tokens(SimpleNamespace(request_id="r", block_hashes=[]), 0)
    scheduler.close_lookup_resources()
    scheduler.close_lookup_resources()
    probe.batch_remove_lease.assert_called_once_with(["a", "b"])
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


def test_probe_expiry_uses_successful_attempt_start():
    ttl_seconds = LAYERWISE_READ_LEASE_TTL_MS / 1000
    for elapsed, releases in [(ttl_seconds - 1, 1), (ttl_seconds, 0), (ttl_seconds + 1, 0)]:
        scheduler = _scheduler()
        probe = scheduler._ssd_probe_client
        request = SimpleNamespace(request_id="r", block_hashes=[b"a"])
        with (
            patch("time.monotonic", return_value=0) as clock,
            patch.object(LayerwiseKVPoolScheduler, "get_num_new_matched_tokens", return_value=(64, False)),
        ):
            probe.batch_add_lease.return_value = [-3101, -3101]
            assert scheduler.get_num_new_matched_tokens(request, 0) == (None, False)
            clock.return_value = 29

            def acquire(keys, ttl):
                clock.return_value = 29.1
                return [0, 0]

            probe.batch_add_lease.side_effect = acquire
            assert scheduler.get_num_new_matched_tokens(request, 0) == (64, False)
            clock.return_value = 29 + elapsed
            scheduler._finish_probe("r")
            assert probe.batch_remove_lease.call_count == releases
            assert "r" not in scheduler._ssd_pending
