# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from types import SimpleNamespace
from unittest.mock import Mock, call, patch

import pytest

from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.layerwise.metadata import LAYERWISE_READ_LEASE_TTL_MS
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.layerwise.planes.gva import (
    MemCacheLayerwiseKVPoolScheduler,
)
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.layerwise.pool_scheduler import LayerwiseKVPoolScheduler
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.metadata import LoadSpec


def _info(*media):
    return Mock(**{"size.return_value": len(media), "type_list.return_value": list(media)})


@pytest.fixture
def scheduler():
    scheduler = object.__new__(MemCacheLayerwiseKVPoolScheduler)
    scheduler._wait_for_ssd_prefetch = scheduler.enable_lookup = True
    scheduler._ssd_pending, scheduler.load_specs = {}, {}
    scheduler._scheduler_read_keys = Mock(return_value=["a", "b"])
    store = scheduler.store_scheduler = Mock()
    store.batch_get_key_info.return_value = [_info(2), _info(2)]
    store.batch_add_lease.return_value = [0, -3101]
    store.batch_remove_lease.return_value = 0
    return scheduler


@pytest.fixture
def probe(scheduler):
    req = SimpleNamespace(request_id="r", block_hashes=[b"a", b"b"])

    def lookup(req, local):
        if req.hit_tokens:
            scheduler.load_specs[req.request_id] = LoadSpec(local, req.hit_tokens, False)
        return max(0, req.hit_tokens - local), False

    def step(now, local=0, hit_tokens=64):
        clock.return_value = now
        req.hit_tokens = hit_tokens
        return scheduler.get_num_new_matched_tokens(req, local)

    with (
        patch("time.monotonic", return_value=0) as clock,
        patch.object(LayerwiseKVPoolScheduler, "get_num_new_matched_tokens", side_effect=lookup) as base,
    ):
        yield SimpleNamespace(step=step, req=req, lookup=base, clock=clock)


@pytest.mark.parametrize("local", [0, 32], ids=["block_hashes", "local_tokens"])
def test_prefix_change_rebuilds_keys_without_enabling_load(scheduler, probe, local):
    del scheduler._scheduler_read_keys  # Exercise the real planner before allocation.
    scheduler.use_eagle = scheduler.layerwise_offload = False
    scheduler.cacheable_group_ids = [0]
    scheduler.grouped_block_size, scheduler.hash_block_size = [32], 32
    scheduler.cache_coordinator = None
    scheduler._make_layerwise_hit_check_keys = lambda group, key: [bytes.fromhex(key).decode()]
    store = scheduler.store_scheduler
    assert probe.step(0) == (None, False)
    assert "r" not in scheduler.load_specs
    if not local:
        probe.req.block_hashes[0] = b"c"
    expected = ["b"] if local else ["b", "c"]
    store.batch_get_key_info.return_value = [_info(2)] * len(expected)
    store.batch_add_lease.return_value = [0] * len(expected)
    assert probe.step(0, local) == (64 - local, False)
    assert probe.lookup.call_count == 2
    store.batch_remove_lease.assert_called_with(expected)
    assert not scheduler.load_specs["r"].can_load
    assert not scheduler._ssd_pending


def test_timeout_survives_prefix_change_and_allocation_retry(scheduler, probe):
    assert probe.step(0) == (None, False)
    assert probe.step(29.999, local=32) == (None, False)
    for _ in range(2):
        assert probe.step(30, local=32) == (32, False)
    assert scheduler.load_specs["r"].vllm_cached_tokens == 32
    assert scheduler.store_scheduler.batch_add_lease.call_count == 2


def test_cancel_discards_pending_probe(scheduler, probe):
    assert probe.step(0) == (None, False)
    with patch.object(LayerwiseKVPoolScheduler, "request_finished"):
        scheduler.request_finished(probe.req, [])
    assert not scheduler._ssd_pending
    scheduler.store_scheduler.batch_remove_lease.assert_called_once_with(["a"])


@pytest.mark.parametrize("scheduler_lookup, enabled", [(True, True), (True, False), (False, True)])
def test_prefetch_gate_reuses_scheduler_client(scheduler, scheduler_lookup, enabled):
    scheduler.use_scheduler_lookup = scheduler_lookup
    scheduler.layerwise_backend = Mock()
    scheduler.store_scheduler.resident_only = False
    target = f"{MemCacheLayerwiseKVPoolScheduler.__module__}.memcache_meta_prefetch_configured"
    with patch.object(LayerwiseKVPoolScheduler, "__init__", return_value=None), patch(target, return_value=enabled):
        scheduler.__init__(Mock(), True)
    scheduler.layerwise_backend.create_scheduler_client.assert_not_called()
    assert scheduler.store_scheduler.resident_only == (scheduler_lookup and enabled)


def test_inflight_retry_reuses_keys_and_skips_dram(scheduler, probe):
    store = scheduler.store_scheduler
    store.batch_add_lease.side_effect = [[0, -3101], [-3101], [0]]
    assert probe.step(0) == (None, False)
    assert probe.step(0.019) == (None, False)
    store.batch_get_key_info.return_value = [_info(1), _info(2, 1)]
    assert probe.step(0.02) == (None, False)
    store.batch_add_lease.assert_called_with(["b"], LAYERWISE_READ_LEASE_TTL_MS)
    assert probe.step(0.04) == (64, False)
    probe.lookup.assert_called_once()
    scheduler._scheduler_read_keys.assert_called_once()
    assert store.batch_get_key_info.call_count == store.batch_add_lease.call_count == 3
    assert store.batch_remove_lease.call_args_list == [call(["a"]), call(["b"])]


@pytest.mark.parametrize("missing", [None, _info()])
def test_evicted_public_key_invalidates_deferred_hit(scheduler, probe, missing):
    store = scheduler.store_scheduler
    assert probe.step(0) == (None, False)
    store.batch_remove_lease.assert_called_once_with(["a"])
    store.batch_get_key_info.return_value = [missing, _info(2, 1)]
    store.batch_add_lease.return_value = [0]
    assert probe.step(0.02) == (None, False)
    assert "r" not in scheduler.load_specs
    assert probe.step(0.02, hit_tokens=0) == (0, False)
    assert not scheduler.load_specs and not scheduler._ssd_pending


@pytest.mark.parametrize("remaining, retry_at", [(32, 0.02), (0, 0.02), (0, 29.999)])
def test_ssd_only_retry_refreshes_prefix(scheduler, probe, remaining, retry_at):
    store = scheduler.store_scheduler
    assert probe.step(0) == (None, False)

    def finish_probe(keys, ttl):
        probe.clock.return_value = retry_at + 0.001  # Last case crosses the deadline during the probe.
        return [0, -3101]

    store.batch_add_lease.side_effect = finish_probe
    assert probe.step(retry_at) == (None, False)
    store.exists.assert_not_called()
    scheduler._scheduler_read_keys.return_value = ["a"]
    store.batch_get_key_info.return_value = [_info(2)]
    store.batch_add_lease.side_effect = [[-3101]]
    result = probe.step(retry_at + 0.001, hit_tokens=remaining)
    assert probe.lookup.call_count == 2
    assert "r" not in scheduler.load_specs
    assert result == (None if remaining else 0, False)
    if remaining:
        assert scheduler._ssd_pending["r"].probe_keys == ["a"]
        assert probe.step(30) == (32, False)
    else:
        assert not scheduler._ssd_pending


@pytest.mark.parametrize("remaining", [0, 32, 64])
def test_bounded_apc_refreshes_only_after_refill(scheduler, probe, remaining):
    store = scheduler.store_scheduler
    probe.req.get_max_cache_hit_length = lambda limit: limit
    scheduler._floor_to_cache_transfer_granularity = lambda limit: limit
    scheduler._lookup_external_hit_tokens = Mock(side_effect=[Mock(hit_length=64), Mock(hit_length=remaining)])
    bound = scheduler._prefetch_external_hit_bound

    probe.clock.return_value = 0
    assert bound(probe.req, 64) == 64
    assert probe.step(0) == (None, False)
    store.batch_get_key_info.return_value = [_info(1), _info(2, 1)]
    store.batch_add_lease.side_effect = [[-3101], [0], [0]]
    for now in (0.001, 0.02, 0.03):
        probe.clock.return_value = now
        assert bound(probe.req, 64) == 0
        assert probe.step(now) == (None, False)
    scheduler._lookup_external_hit_tokens.assert_called_once()
    assert store.batch_add_lease.call_count == 2
    probe.clock.return_value = 0.04
    assert bound(probe.req, 64) == remaining
    assert store.batch_add_lease.call_count == 3
    assert probe.step(0.041, hit_tokens=remaining) == (remaining, False)
    assert scheduler._lookup_external_hit_tokens.call_count == 2
