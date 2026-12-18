# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from types import SimpleNamespace
from unittest.mock import Mock, patch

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
    scheduler.load_specs = {}
    scheduler._scheduler_request_read_keys = Mock(return_value={"a", "b"})
    scheduler.store_scheduler = Mock()
    info = Mock()
    info.size.return_value = 1
    info.type_list.return_value = [2]
    scheduler.store_scheduler.batch_get_resident_key_info.side_effect = lambda keys: [info] * len(keys)
    scheduler._ssd_probe_client = Mock()
    scheduler._ssd_probe_client.batch_remove_lease.return_value = 0
    return scheduler


def test_partial_probe_handoff():
    scheduler = _scheduler()
    probe = scheduler._ssd_probe_client
    probe.batch_add_lease.side_effect = [[0, -3101], [0]]
    request = SimpleNamespace(request_id="r", block_hashes=[b"a"])
    scheduler.load_specs["r"] = SimpleNamespace(pool_hit_tokens=64)
    with (
        patch("time.monotonic", return_value=0) as clock,
        patch.object(LayerwiseKVPoolScheduler, "get_num_new_matched_tokens", return_value=(64, False)) as lookup,
    ):
        assert scheduler.get_num_new_matched_tokens(request, 0) == (None, False)
        clock.return_value = 0.019
        assert scheduler.get_num_new_matched_tokens(request, 0) == (None, False)
        probe.batch_add_lease.assert_called_once()
        clock.return_value = 0.02
        assert scheduler.get_num_new_matched_tokens(request, 0) == (64, False)
        lookup.assert_called_once()
        assert probe.batch_add_lease.call_args.args[0] == ["b"]
        probe.batch_remove_lease.assert_not_called()
        metadata = SimpleNamespace(requests=[SimpleNamespace(req_id="r")])
        with patch.object(LayerwiseKVPoolScheduler, "_prepare_scheduler_read_lease") as formal:
            formal.side_effect = lambda _: probe.batch_remove_lease.assert_not_called()
            scheduler._prepare_scheduler_read_lease(metadata)
            formal.assert_called_once_with(metadata)
        probe.batch_remove_lease.assert_called_once_with(["a", "b"])
        assert not scheduler._ssd_pending


def test_timeout_survives_prefix_change():
    scheduler = _scheduler()
    probe = scheduler._ssd_probe_client
    probe.batch_add_lease.side_effect = [[0, -3101], [-3101]]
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
        assert scheduler.load_specs["r"].local == 32
        probe.batch_remove_lease.assert_called_once_with(["a"])
        clock.return_value = 31
        assert scheduler.get_num_new_matched_tokens(request, 32) == (32, False)
        assert probe.batch_add_lease.call_count == 2
        assert not scheduler._ssd_pending["r"].held
        with patch.object(LayerwiseKVPoolScheduler, "_prepare_scheduler_read_lease"):
            scheduler._prepare_scheduler_read_lease(SimpleNamespace(requests=[SimpleNamespace(req_id="r")]))
        assert not scheduler._ssd_pending


def test_shared_probe_cancellation_and_shutdown():
    scheduler = _scheduler()
    probe = scheduler._ssd_probe_client
    probe.batch_add_lease.return_value = [0, -3101]
    with patch.object(LayerwiseKVPoolScheduler, "get_num_new_matched_tokens", return_value=(64, False)):
        for rid in ("first", "second"):
            scheduler.load_specs[rid] = SimpleNamespace(pool_hit_tokens=64)
            request = SimpleNamespace(request_id=rid, block_hashes=[b"a"])
            assert scheduler.get_num_new_matched_tokens(request, 0) == (None, False)
    with patch.object(LayerwiseKVPoolScheduler, "request_finished"):
        scheduler.request_finished(request, [])
    probe.batch_remove_lease.assert_called_once_with(["a"])
    assert scheduler._ssd_pending["first"].held == {"a"}
    scheduler.close_lookup_resources()
    assert probe.batch_remove_lease.call_count == 2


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
    scheduler._ssd_pending = {}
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


def test_failed_handoff_releases_probes():
    scheduler = _scheduler()
    probe = scheduler._ssd_probe_client
    probe.batch_add_lease.return_value = [0, 0]
    request = SimpleNamespace(request_id="r", block_hashes=[b"a"])
    scheduler.load_specs["r"] = SimpleNamespace(pool_hit_tokens=64)
    with patch.object(LayerwiseKVPoolScheduler, "get_num_new_matched_tokens", return_value=(64, False)):
        assert scheduler.get_num_new_matched_tokens(request, 0) == (64, False)
    with patch.object(LayerwiseKVPoolScheduler, "_prepare_scheduler_read_lease", side_effect=RuntimeError("failed")):
        try:
            scheduler._prepare_scheduler_read_lease(SimpleNamespace(requests=[SimpleNamespace(req_id="r")]))
        except RuntimeError as exc:
            assert str(exc) == "failed"
        else:
            raise AssertionError("handoff error was swallowed")
    probe.batch_remove_lease.assert_called_once_with(["a", "b"])
    assert not scheduler._ssd_pending
