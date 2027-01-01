# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
"""Unit tests for the Mooncake D2RH connector.

Covers block-map translation, CPU staging, handshake metadata, content-based
host caching, offset-qualified block maps, and scheduler helpers.
"""

import sys
import threading
import time
import types
from importlib import import_module
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import msgspec
import pytest
import torch

# The connector eagerly imports ``mooncake.engine``, which is not a UT
# dependency. Sibling test files install the same stub at import time, but
# depending on their collection order made this module fail when run alone.
if "mooncake.engine" not in sys.modules:
    try:
        import_module("mooncake.engine")
    except ImportError:
        _fake_engine = types.ModuleType("mooncake.engine")
        _fake_engine.__dict__["TransferEngine"] = MagicMock()
        sys.modules["mooncake.engine"] = _fake_engine

from vllm.v1.core.single_type_kv_cache_manager import FullAttentionManager, SlidingWindowManager  # noqa: E402
from vllm.v1.kv_cache_interface import AttentionSpec, KVCacheGroup  # noqa: E402

from vllm_ascend.core.kv_cache_interface import AscendMLAAttentionSpec  # noqa: E402
from vllm_ascend.distributed.kv_transfer.kv_p2p import mooncake_d2rh_connector as d2rh  # noqa: E402


class TestD2RHPorts:
    @staticmethod
    def _config(extra_config: dict[str, int] | None = None):
        extra_config = extra_config or {}
        return SimpleNamespace(
            kv_transfer_config=SimpleNamespace(
                get_from_extra_config=lambda name, default: extra_config.get(name, default)
            ),
            parallel_config=SimpleNamespace(
                tensor_parallel_size=2,
                pipeline_parallel_size=2,
                prefill_context_parallel_size=1,
                data_parallel_rank=0,
                data_parallel_index=1,
            ),
        )

    def test_uses_default_port_bases(self):
        config = self._config()

        assert d2rh.get_d2rh_zmq_port(config, tp_rank=1, pp_rank=1) == 38107
        assert d2rh.get_scheduler_ready_zmq_port(config) == 38204

    def test_uses_configured_port_bases(self):
        config = self._config(
            {
                "d2rh_zmq_port": 39100,
                "d2rh_scheduler_ready_port": 39200,
            }
        )

        assert d2rh.get_d2rh_zmq_port(config, tp_rank=1, pp_rank=1) == 39107
        assert d2rh.get_scheduler_ready_zmq_port(config) == 39204


class TestMooncakeAgentMetadata:
    def test_metadata_carries_handshake_port(self):
        metadata = d2rh.MooncakeAgentMetadata(
            engine_id="engine",
            handshake_port=30007,
            te_rpc_port=1234,
            kv_group2layeridx={
                0: ({"kv_cache_spec_type": "AttentionSpec", "manager_cls": "FullAttentionManager"}, [0])
            },
            block_size=16,
            kv_caches_base_addr=[[1000, 2000]],
            block_size_scale=[[1, 1]],
            num_blocks=8,
            block_lens=[[128, 128]],
            block_strides=[[256, 256]],
            local_ip="127.0.0.1",
        )

        assert metadata.block_strides == [[256, 256]]
        assert metadata.kv_group2layeridx[0][1] == [0]
        # The handshake port must survive metadata registration so tuple-key
        # lookup can validate the remote worker endpoint.
        assert metadata.handshake_port == 30007


class TestBuildStartPullParams:
    def test_carries_group_pulls_per_port(self):
        scheduler = object.__new__(d2rh.MooncakeConnectorScheduler)
        scheduler._prefill_tp_size = 4
        scheduler._decode_tp_size = 2
        scheduler._prefill_pp_size = 1
        scheduler.num_key_value_heads = 4
        scheduler.is_deepseek_mla = False
        scheduler.use_sparse = False
        scheduler.tp_size = 2
        spec = AttentionSpec(block_size=16, num_kv_heads=4, head_size=16, dtype=torch.float16)
        scheduler.kv_cache_groups = [
            KVCacheGroup(
                kv_cache_specs={"layer.0": spec},
                manager_config=FullAttentionManager.config(),
                block_size=16,
                dcp_sharded=spec.dcp_sharded,
            )
        ]

        params = scheduler._build_start_pull_params(
            "req",
            {
                "remote_request_id": "remote-req",
                "remote_port": 30000,
                "remote_host": "p-host",
                "remote_engine_id": "p-engine",
                "remote_block_ids": ([1, 2],),
            },
            decode_tp_rank=0,
        )

        assert params["remote_handshake_ports"] == [30000, 30001]
        assert len(params["group_pulls_by_port"]) == 2
        assert params["group_pulls_by_port"][0][0].group_id == 0
        assert params["group_pulls_by_port"][1][0].is_group_transfer_end is True


class TestSchedulerSocketReuse:
    @pytest.mark.parametrize(
        "operation, args",
        [
            (d2rh.D2RHThread._get_remote_metadata, ("P", 30000)),
            (d2rh.D2RHThread._send_done_recv_signal, ("P", "P", 30000)),
            (d2rh.D2RHThread.send_pull_done, ("req1", "P")),
        ],
    )
    def test_worker_timeout_discards_req_socket(self, operation, args):
        worker = object.__new__(d2rh.D2RHThread)
        worker.encoder = msgspec.msgpack.Encoder()
        worker.host_ip, worker.scheduler_ready_port, worker.tp_rank = "D", 38200, 0
        worker._get_remote_socket = MagicMock()
        worker._return_remote_socket = MagicMock()
        worker._recv_from_socket = MagicMock(side_effect=RuntimeError("timeout"))
        with patch.object(d2rh, "ensure_zmq_send"), pytest.raises(RuntimeError, match="timeout"):
            operation(worker, *args)
        worker._return_remote_socket.assert_not_called()
        worker._get_remote_socket.return_value.close.assert_called_once_with(linger=0)

    @staticmethod
    def _scheduler():
        scheduler = object.__new__(d2rh.MooncakeConnectorScheduler)
        scheduler.local_host = "d-host"
        scheduler.timeout = 1.0
        scheduler.encoder = MagicMock()
        scheduler.encoder.encode.return_value = b"request"
        scheduler.remote_poller = MagicMock()
        scheduler._get_remote_socket = MagicMock(return_value=MagicMock())
        scheduler._return_remote_socket = MagicMock()
        scheduler._discard_remote_socket = MagicMock()
        return scheduler

    def test_matching_reply_returns_socket_to_pool(self):
        scheduler = self._scheduler()

        with (
            patch.object(d2rh, "ensure_zmq_send"),
            patch.object(d2rh, "ensure_zmq_recv", return_value=b"ACK"),
        ):
            assert scheduler._send_pull_command((d2rh.START_PULL, "req", {}), 38100) == b"ACK"

        socket = scheduler._get_remote_socket.return_value
        scheduler._return_remote_socket.assert_called_once_with(socket, "d-host", 38100)
        scheduler._discard_remote_socket.assert_not_called()

    def test_failed_reply_discards_req_socket(self):
        scheduler = self._scheduler()

        with (
            patch.object(d2rh, "ensure_zmq_send"),
            patch.object(d2rh, "ensure_zmq_recv", side_effect=RuntimeError("timeout")),
            pytest.raises(RuntimeError, match="timeout"),
        ):
            scheduler._send_pull_command((d2rh.START_PULL, "req", {}), 38100)

        socket = scheduler._get_remote_socket.return_value
        scheduler._discard_remote_socket.assert_called_once_with(socket)
        scheduler._return_remote_socket.assert_not_called()


class TestBlockMapHelpers:
    def test_roundtrip_keeps_manager_api_as_block_ids(self):
        block_map = d2rh._build_block_map(([10, 11], [20]), ([0, 1], [0]))
        assert block_map == {(0, 10): 0, (0, 11): 1, (1, 20): 0}
        assert d2rh._group_block_map_values(block_map) == ([0, 1], [0])

    def test_empty_groups_produce_empty_map(self):
        assert d2rh._build_block_map((), ()) == {}
        assert d2rh._group_block_map_values({}) == ()


class TestD2RHCPUCacheManager:
    def test_reuses_freed_blocks(self):
        manager = d2rh.D2RHCPUCacheManager(2)
        first = manager.alloc_block_map(([10, 11],))
        assert first == {(0, 10): 0, (0, 11): 1}
        assert manager.alloc_block_map(([12],)) is None
        manager.free_block_map({(0, 10): 0})
        assert manager.alloc_block_map(([12],)) == {(0, 12): 0}

    def test_allocates_blocks_per_group(self):
        manager = d2rh.D2RHCPUCacheManager(4)

        block_map = manager.alloc_block_map(([10, 11], [20, 21]))
        assert block_map == {(0, 10): 0, (0, 11): 1, (1, 20): 2, (1, 21): 3}
        assert manager.alloc_block_map(([], [22])) is None

        manager.free_block_map({(1, 20): 2})
        assert manager.alloc_block_map(([], [22])) == {(1, 22): 2}

    def test_group_allocation_is_atomic(self):
        manager = d2rh.D2RHCPUCacheManager(1)

        assert manager.alloc_block_map(([10], [20, 21])) is None
        assert manager.alloc_block_map(([10], [])) == {(0, 10): 0}

    def test_alloc_deduplicates_repeated_remote_ids(self):
        manager = d2rh.D2RHCPUCacheManager(2)
        # ([10, 10],) is one logical block after dedup, not two.
        assert manager.alloc_block_map(([10, 10],)) == {(0, 10): 0}
        assert manager.alloc_block_map(([11, 12],)) is None

    def test_free_with_unknown_keys_is_noop(self):
        manager = d2rh.D2RHCPUCacheManager(2)
        manager.alloc_block_map(([10],))
        manager.free_block_map({(0, 99): 7})
        assert manager.alloc_block_map(([11],)) == {(0, 11): 1}

    def test_double_free_keeps_block_sets_consistent(self):
        manager = d2rh.D2RHCPUCacheManager(2)
        block_map = manager.alloc_block_map(([10],))
        manager.free_block_map(block_map)
        free_after_first = list(manager.free_queue)
        manager.free_block_map(block_map)
        assert list(manager.free_queue) == free_after_first
        assert manager.used_set == set()


class TestHostContentCache:
    """Exercise host-cache allocation, commit, and release semantics."""

    @staticmethod
    def _manager(capacity: int = 4) -> d2rh.D2RHCPUCacheManager:
        return d2rh.D2RHCPUCacheManager(capacity)

    @staticmethod
    def _pulls(group_id: int = 0, remote_tp_offset: int = 0) -> list[list[dict]]:
        return [[{"group_id": group_id, "remote_tp_offset": remote_tp_offset}]]

    def _alloc_commit(self, manager, block_ids, hashes):
        block_map, _, misses = manager.alloc_sharded_block_map(block_ids, self._pulls(), hashes)
        manager.commit_block_map(block_map, misses)
        return block_map

    def test_miss_registers_pending_and_commit_promotes_to_hit(self):
        manager = self._manager()
        result = manager.alloc_sharded_block_map(([10, 11],), self._pulls(), ([b"\x01", b"\x02"],))
        assert result is not None
        block_map, cache_hits, cacheable_misses = result
        assert cache_hits == set()
        assert cacheable_misses == {
            (0, 10, 0): (0, 0, b"\x01"),
            (0, 11, 0): (0, 0, b"\x02"),
        }
        # Pending entries are not exposed as hits until committed.
        assert set(manager.pending_by_key) == {(0, 0, b"\x01"), (0, 0, b"\x02")}
        assert manager.cache_stats() == (0, 2, 2)

        manager.commit_block_map(block_map, cacheable_misses)
        assert manager.pending_by_key == {}
        assert manager.cache_stats() == (2, 0, 2)

        result = manager.alloc_sharded_block_map(([10, 11],), self._pulls(), ([b"\x01", b"\x02"],))
        block_map2, cache_hits2, misses2 = result
        assert cache_hits2 == {(0, 10, 0), (0, 11, 0)}
        assert misses2 == {}
        assert block_map2 == block_map

    def test_hit_pins_block_and_free_keeps_it_cached(self):
        manager = self._manager()
        block_map = self._alloc_commit(manager, ([10],), ([b"\x01"],))

        result = manager.alloc_sharded_block_map(([10],), self._pulls(), ([b"\x01"],))
        hit_block_map, cache_hits, _ = result
        assert cache_hits == {(0, 10, 0)}
        assert manager.pin_count[hit_block_map[(0, 10, 0)]] == 2

        manager.free_block_map(hit_block_map)
        manager.free_block_map(block_map)
        block_id = block_map[(0, 10, 0)]
        assert manager.pin_count[block_id] == 0
        # Cached blocks stay resident (evictable) instead of returning to the
        # free queue, so the next identical request still hits.
        assert manager.cache_by_key[(0, 0, b"\x01")] == block_id
        assert block_id not in manager.free_queue
        assert manager.cache_stats() == (1, 0, 3)

    def test_pending_entry_is_not_exposed_as_hit(self):
        manager = self._manager()
        first_block_map, first_hits, first_misses = manager.alloc_sharded_block_map(
            ([10],), self._pulls(), ([b"\x01"],)
        )
        # A concurrent loader for the same content must not see a hit while
        # the first load is still pending, and must not re-register pending.
        second_block_map, second_hits, second_misses = manager.alloc_sharded_block_map(
            ([10],), self._pulls(), ([b"\x01"],)
        )
        assert first_hits == set()
        assert second_hits == set()
        assert second_block_map[(0, 10, 0)] != first_block_map[(0, 10, 0)]
        assert second_misses == {}

        manager.commit_block_map(first_block_map, first_misses)
        assert manager.cache_by_key[(0, 0, b"\x01")] == first_block_map[(0, 10, 0)]

        manager.free_block_map(second_block_map)
        # The transient block returns to the free queue; the committed one stays cached.
        assert second_block_map[(0, 10, 0)] in manager.free_queue
        assert manager.cache_stats() == (1, 0, 3)

    def test_lru_eviction_reclaims_unpinned_cached_blocks(self):
        manager = self._manager(capacity=2)
        first_map = self._alloc_commit(manager, ([10],), ([b"\x01"],))
        second_map = self._alloc_commit(manager, ([11],), ([b"\x02"],))
        manager.free_block_map(first_map)
        manager.free_block_map(second_map)
        assert manager.cache_stats() == (2, 0, 0)
        assert list(manager.evictable_blocks) == [
            first_map[(0, 10, 0)],
            second_map[(0, 11, 0)],
        ]

        # Two new hashes must evict the two unpinned cached blocks (LRU order).
        result = manager.alloc_sharded_block_map(([20, 21],), self._pulls(), ([b"\x03", b"\x04"],))
        assert result is not None
        block_map, _, misses = result
        assert sorted(block_map.values()) == [0, 1]
        assert set(misses) == {(0, 20, 0), (0, 21, 0)}
        # The old entries were evicted; the new ones are pending until committed.
        assert manager.cache_by_key == {}
        manager.commit_block_map(block_map, misses)
        assert manager.cache_by_key == {(0, 0, b"\x03"): 0, (0, 0, b"\x04"): 1}
        assert manager.cache_stats() == (2, 0, 0)

    def test_pinned_cached_block_is_never_evicted_and_alloc_rolls_back(self):
        manager = self._manager(capacity=2)
        first_map = self._alloc_commit(manager, ([10],), ([b"\x01"],))
        second_map = self._alloc_commit(manager, ([11],), ([b"\x02"],))
        manager.free_block_map(first_map)
        manager.free_block_map(second_map)

        # Re-touch the first entry so it is pinned while still cached.
        result = manager.alloc_sharded_block_map(([10],), self._pulls(), ([b"\x01"],))
        hit_block_map, cache_hits, _ = result
        assert cache_hits == {(0, 10, 0)}
        assert manager.pin_count[hit_block_map[(0, 10, 0)]] == 1
        assert list(manager.evictable_blocks) == [second_map[(0, 11, 0)]]

        # Two new hashes cannot be served: only one evictable block remains.
        result = manager.alloc_sharded_block_map(([20, 21],), self._pulls(), ([b"\x03", b"\x04"],))
        assert result is None
        # The rollback released the transiently acquired block and its
        # pending entry; the pinned hit stays cached.
        cached, pending, free = manager.cache_stats()
        assert (cached, free) == (1, 1)
        assert manager.pending_by_key == {}
        assert manager.cache_by_key == {(0, 0, b"\x01"): hit_block_map[(0, 10, 0)]}

    def test_alloc_without_hashes_bypasses_cache_entirely(self):
        manager = self._manager()
        result = manager.alloc_sharded_block_map(([10],), self._pulls(), None)
        block_map, cache_hits, misses = result
        assert cache_hits == set()
        assert misses == {}
        manager.commit_block_map(block_map, misses)
        assert manager.cache_by_key == {}
        assert manager.cache_stats() == (0, 0, 3)

    def test_commit_replaces_stale_block_for_same_content(self):
        manager = self._manager()
        first_block_map, _, first_misses = manager.alloc_sharded_block_map(([10],), self._pulls(), ([b"\x01"],))
        manager.commit_block_map(first_block_map, first_misses)
        stale_block_id = first_block_map[(0, 10, 0)]
        manager.free_block_map(first_block_map)

        second_block_map, _, _ = manager.alloc_sharded_block_map(([11],), self._pulls(), ([b"\x02"],))
        fresh_block_id = second_block_map[(0, 11, 0)]
        # Simulate a re-load of the *same* content into the fresh block and
        # commit: the stale block must be replaced and released.
        manager.pending_by_key[(0, 0, b"\x01")] = fresh_block_id
        manager.pending_key_by_block[fresh_block_id] = (0, 0, b"\x01")
        manager.commit_block_map(second_block_map, {(0, 11, 0): (0, 0, b"\x01")})

        assert manager.cache_by_key[(0, 0, b"\x01")] == fresh_block_id
        assert stale_block_id in manager.free_queue


class TestKVCacheRecvingThreadHop2:
    @staticmethod
    def _thread(block_map=None):
        thread = object.__new__(d2rh.KVCacheRecvingThread)
        thread.kv_group2layeridx = {group: ({"kv_cache_spec_type": "AttentionSpec"}, [group]) for group in (0, 1)}
        thread.cpu_block_size_scale = [[1], [1]]
        thread.remote_local_block_map = {"remote-req": block_map, "req": block_map} if block_map else {}
        thread.cpu_host = "127.0.0.1"
        # Match the worker state used by the full-block-map diagnostic path.
        thread.log_full_block_map = False
        # _handle_request records the H2D request mapping before delegating.
        thread._h2d_remote_request_ids = {}
        return thread

    @staticmethod
    def _req_meta(remote_block_ids=([10, 11], [7]), group_pulls=None):
        meta = {
            "request_id": "req",
            "remote_request_id": "remote-req",
            "remote_block_ids": remote_block_ids,
            "remote_engine_id": "p-engine",
            "remote_host": "p-host",
            "remote_handshake_port": 30000,
        }
        if group_pulls is not None:
            meta["group_pulls"] = group_pulls
        return meta

    def test_translates_group_aware_block_map_for_hop2(self):
        thread = self._thread({(0, 10): 3, (0, 11): 4, (1, 7): 5})
        req_meta = self._req_meta()

        with patch.object(d2rh.KVCacheRecvingThread, "_transfer_staged_kv_cache_all_groups") as mock_transfer:
            d2rh.KVCacheRecvingThread._transfer_kv_cache_all_groups(thread, req_meta)

        mock_transfer.assert_called_once()
        transferred_meta = mock_transfer.call_args.args[0]
        assert transferred_meta["remote_block_ids"] == ([3, 4], [5])
        assert transferred_meta["remote_engine_id"] == d2rh.CPU_STAGING_ENGINE_ID
        assert transferred_meta["remote_handshake_port"] == d2rh.CPU_STAGING_HANDSHAKE_PORT
        assert transferred_meta["remote_host"] == "127.0.0.1"

    def test_prefers_offset_qualified_keys_over_legacy(self):
        thread = self._thread({(0, 10, 2): 7, (0, 10): 3})
        req_meta = self._req_meta(
            remote_block_ids=([10],),
            group_pulls=[SimpleNamespace(group_id=0, remote_tp_offset=2)],
        )

        with patch.object(d2rh.KVCacheRecvingThread, "_transfer_staged_kv_cache_all_groups") as mock_transfer:
            d2rh.KVCacheRecvingThread._transfer_kv_cache_all_groups(thread, req_meta)

        assert mock_transfer.call_args.args[0]["remote_block_ids"] == ([7],)

    @pytest.mark.parametrize("is_circular,expected", [(False, [6, 7]), (True, [8, 9])])
    def test_expanded_kernel_ids_use_logical_host_pages(self, is_circular, expected):
        thread = self._thread({(0, 5, 0): 3, (0, 10, 0): 8, (0, 11, 0): 9})
        # Circular managers keep logical IDs even when the physical layout uses smaller blocks.
        thread.kv_group2layeridx[0][0]["is_circular"] = is_circular
        thread.cpu_block_size_scale = [[2]]
        with patch.object(thread, "_transfer_staged_kv_cache_all_groups") as transfer:
            thread._transfer_kv_cache_all_groups(self._req_meta(remote_block_ids=([10, 11],)))
        assert transfer.call_args.args[0]["remote_block_ids"] == (expected,)

    def test_missing_block_map_key_raises(self):
        thread = self._thread({(0, 10): 3})
        req_meta = self._req_meta(remote_block_ids=([10, 11],))

        with pytest.raises(RuntimeError, match="missing key"):
            d2rh.KVCacheRecvingThread._transfer_kv_cache_all_groups(thread, req_meta)

    def test_missing_request_map_raises(self):
        thread = self._thread()
        req_meta = self._req_meta(remote_block_ids=([10],))

        with pytest.raises(RuntimeError, match="block map missing for request"):
            d2rh.KVCacheRecvingThread._transfer_kv_cache_all_groups(thread, req_meta)

    def test_handle_request_records_mapping_and_defers_cleanup(self):
        manager = d2rh.D2RHCPUCacheManager(4)
        block_map = manager.alloc_block_map(([10],))
        thread = self._thread(block_map)
        thread.cpu_kvcache_manager = manager
        req_meta = {"request_id": "req", "remote_request_id": "remote-req"}

        with patch.object(d2rh.BaseKVCacheRecvingThread, "_handle_request") as mock_handle:
            d2rh.KVCacheRecvingThread._handle_request(thread, req_meta)

        mock_handle.assert_called_once_with(req_meta)
        assert thread._h2d_remote_request_ids == {"req": "remote-req"}
        # Staging blocks are released only after the base completion counter
        # reports every H2D shard done, not when the request is submitted.
        assert thread.remote_local_block_map == {"remote-req": block_map, "req": block_map}
        assert list(manager.free_queue) == [1, 2, 3]

    def test_mark_request_task_done_frees_block_map_on_completion(self):
        manager = d2rh.D2RHCPUCacheManager(4)
        block_map = manager.alloc_block_map(([10],))
        thread = self._thread(block_map)
        thread.cpu_kvcache_manager = manager
        thread._h2d_remote_request_ids = {"req": "remote-req", "rejected": "remote-req"}

        with patch.object(d2rh.BaseKVCacheRecvingThread, "_mark_request_task_done", return_value=True):
            # A second decode request was cancelled before admission and sent
            # an empty receive for the same producer request.
            meta = dict(self._req_meta(([],)), request_id="rejected", awaiting_kvs=False)
            thread._transfer_kv_cache_all_groups(meta)
            assert thread._mark_request_task_done("rejected", True)
            assert manager.used_set == {0} and thread.remote_local_block_map["remote-req"] is block_map
            assert d2rh.KVCacheRecvingThread._mark_request_task_done(thread, "req", True) is True

        assert thread.remote_local_block_map == {}
        assert thread._h2d_remote_request_ids == {}
        assert list(manager.free_queue) == [1, 2, 3, 0]

    def test_mark_request_task_done_keeps_block_map_until_completed(self):
        manager = d2rh.D2RHCPUCacheManager(4)
        block_map = manager.alloc_block_map(([10],))
        thread = self._thread(block_map)
        thread.cpu_kvcache_manager = manager
        thread._h2d_remote_request_ids = {"req": "remote-req"}

        with patch.object(d2rh.BaseKVCacheRecvingThread, "_mark_request_task_done", return_value=False):
            assert d2rh.KVCacheRecvingThread._mark_request_task_done(thread, "req", False) is False

        assert thread.remote_local_block_map == {"remote-req": dict(block_map), "req": dict(block_map)}
        assert thread._h2d_remote_request_ids == {"req": "remote-req"}
        assert list(manager.free_queue) == [1, 2, 3]


class TestPrefixFingerprint:
    @staticmethod
    def _scheduler(hash_block_size: int | None = 2):
        scheduler = object.__new__(d2rh.MooncakeConnectorScheduler)
        cache_config = (
            SimpleNamespace() if hash_block_size is None else SimpleNamespace(hash_block_size=hash_block_size)
        )
        scheduler.vllm_config = SimpleNamespace(cache_config=cache_config)
        scheduler.block_size = 16
        return scheduler

    @staticmethod
    def _request(block_hashes, token_ids):
        return SimpleNamespace(block_hashes=block_hashes, prompt_token_ids=token_ids)

    def test_is_deterministic_and_token_sensitive(self):
        scheduler = self._scheduler()
        request = self._request([b"\xaa" * 32], [1, 2, 3])
        first = scheduler._d2rh_prefix_fingerprint(request, 3)
        assert first == scheduler._d2rh_prefix_fingerprint(request, 3)
        other_tokens = self._request([b"\xaa" * 32], [1, 2, 4])
        assert first != scheduler._d2rh_prefix_fingerprint(other_tokens, 3)

    def test_covers_partial_block_tail_and_block_boundary(self):
        scheduler = self._scheduler()
        request = self._request([b"\xaa" * 32], [1, 2, 3])
        # end_token=2 stops at the block boundary: chained hash only, no tail.
        boundary = scheduler._d2rh_prefix_fingerprint(request, 2)
        # end_token=3 additionally folds the tail token into the digest.
        with_tail = scheduler._d2rh_prefix_fingerprint(request, 3)
        assert boundary != with_tail
        # Tokens beyond end_token do not affect the fingerprint.
        assert boundary == scheduler._d2rh_prefix_fingerprint(self._request([b"\xaa" * 32], [1, 2]), 2)

    def test_falls_back_to_block_size_when_hash_block_size_missing(self):
        scheduler = self._scheduler(hash_block_size=None)
        request = self._request([b"\xaa" * 32], [1, 2, 3])
        digest = scheduler._d2rh_prefix_fingerprint(request, 3)
        assert digest == scheduler._d2rh_prefix_fingerprint(request, 3)
        # No complete block at block_size=16, so every token up to end_token
        # is folded in and token changes are visible.
        assert digest != scheduler._d2rh_prefix_fingerprint(self._request([b"\xaa" * 32], [1, 2, 4]), 3)


class TestGetNumNewMatchedTokens:
    @staticmethod
    def _scheduler(tp_size=1):
        scheduler = object.__new__(d2rh.MooncakeConnectorScheduler)
        scheduler.host_cache_hash_source = "prefill"
        scheduler.kv_role = "kv_consumer"
        scheduler.vllm_config = TestD2RHPorts._config()
        scheduler.vllm_config.cache_config = SimpleNamespace(block_size=32)
        scheduler._decode_tp_size = scheduler.tp_size = tp_size
        scheduler._prefill_tp_size = 2
        scheduler._prefill_pp_size = 1
        scheduler.num_key_value_heads = 4
        scheduler.is_deepseek_mla = scheduler.use_sparse = False
        scheduler.kv_cache_groups = []
        scheduler._reqs_need_recv = {}
        scheduler._reqs_in_batch = set()
        with patch.object(d2rh, "get_ip", return_value="127.0.0.1"):
            scheduler.listeningthread = d2rh.HostListeningThread(tp_size, 38200)
        scheduler._state_prefill_token_count = lambda num_prompt_tokens: num_prompt_tokens
        return scheduler

    @staticmethod
    def _request():
        return SimpleNamespace(
            request_id="req1",
            kv_transfer_params={
                "do_remote_prefill": True,
                "remote_request_id": "P",
                "remote_port": 10,
                "remote_host": "P-host",
                "remote_engine_id": "P-engine",
                "remote_block_ids": ([7],),
                "d2rh_block_hashes": [["ab"]],
            },
            block_hashes=[b"\x01"],
            prompt_token_ids=list(range(100)),
        )

    @pytest.mark.parametrize("ready_ranks, expected", [(set(), (None, False)), ({0}, (60, True))])
    def test_pending_pull_publishes_local_prefix_until_ready(self, ready_ranks, expected):
        scheduler = self._scheduler()
        scheduler.listeningthread.pulls["req1"] = d2rh._PendingPull("P", ready_ranks=ready_ranks)
        request = self._request()
        assert scheduler.get_num_new_matched_tokens(request, 40) == expected
        assert request.kv_transfer_params["num_computed_tokens"] == 40

    @staticmethod
    def _dispatch(listener, payload):
        """The ROUTER must ignore truncated frames and reply only to the valid request."""
        sock = MagicMock()
        sock.recv_multipart.side_effect = [(), (b"id", b""), (b"id", b"", payload), SystemExit]
        with pytest.raises(SystemExit):
            listener.run_busy_loop(sock)
        sock.send_multipart.assert_called_once()
        return sock.send_multipart.call_args.args[0][-1]

    def _worker(self, scheduler, rank=0, expired=False):
        sender = object.__new__(d2rh.KVCacheSendingThread)
        sender.recovery_lock = threading.Lock()
        sender.port_send_num = {}
        sender.task_tracker = d2rh.KVCacheTaskTracker()
        sender.task_tracker.add_req_to_process("P")
        if expired:
            started = time.time() - d2rh.envs.VLLM_MOONCAKE_ABORT_REQUEST_TIMEOUT - 1
            sender.task_tracker.add_delayed_request("P", started)

        def reply(sock, path):
            if path == "P-host:10":
                return sender._confirm_pull("P", {})
            return self._dispatch(scheduler.listeningthread, sock.payload)

        with patch.object(d2rh, "get_ip", return_value="D-host"):
            worker = d2rh.D2RHThread(
                [],
                [],
                [],
                [],
                {},
                None,
                d2rh.D2RHCPUCacheManager(1),
                {},
                scheduler.vllm_config,
                d2rh.get_d2rh_zmq_port(scheduler.vllm_config, rank),
                38200,
                rank,
            )
        worker._get_remote_socket = lambda *args: SimpleNamespace()
        worker._return_remote_socket = lambda *args: None
        worker._recv_from_socket = reply
        worker._transfer_kv_cache_all_groups = lambda meta: worker._send_done_recv_signal(
            meta["remote_request_id"], meta["remote_host"], meta["remote_port"]
        )
        return worker

    def test_expired_queued_pull_releases_staging_without_reading_p(self):
        worker = self._worker(self._scheduler())
        manager = worker.cpu_kvcache_manager
        worker.add_request(request_id="req1", remote_request_id="P", block_map=manager.alloc_block_map(([7],)))
        meta = worker.request_queue.get_nowait()
        meta["d2rh_enqueued_at"] -= d2rh.envs.VLLM_MOONCAKE_ABORT_REQUEST_TIMEOUT + 1
        with (
            patch.object(worker, "_transfer_kv_cache_all_groups") as read,
            patch.object(worker, "send_pull_done") as done,
        ):
            worker._handle_request_logged(meta)
        read.assert_not_called()
        done.assert_called_once_with("req1", "P", d2rh.PULL_FAILED)
        assert not manager.used_set

    @pytest.mark.parametrize("workers", [1, 2])
    def test_shutdown_drains_active_reads_and_drops_queued_work(self, workers):
        scheduler = self._scheduler()
        config = TestD2RHPorts._config({"d2rh_transfer_workers": workers})
        scheduler.vllm_config.kv_transfer_config = config.kv_transfer_config
        thread = self._worker(scheduler)
        manager = thread.cpu_kvcache_manager = d2rh.D2RHCPUCacheManager(workers + 1)
        running = threading.Barrier(workers + 1)
        resume = threading.Event()
        reads = []

        def transfer(meta):
            reads.append(meta["request_id"])
            running.wait(timeout=5)
            resume.wait(timeout=5)
            raise RuntimeError("transfer failed")

        def idle_poll(*args):
            thread._stop_requested.wait(0.1)
            return False

        thread._transfer_kv_cache_all_groups = transfer
        socket = MagicMock()
        thread.remote_sockets["peer"].append(socket)
        with patch.object(d2rh, "zmq_ctx") as transport:
            listener = transport.return_value.__enter__.return_value
            listener.poll.side_effect = idle_poll
            thread.start()
            try:
                for index in range(workers + 1):
                    thread.add_request(
                        request_id=str(index), remote_request_id=f"P{index}", block_map=manager.alloc_block_map(([7],))
                    )
                running.wait(timeout=5)
                with pytest.raises(RuntimeError, match="did not drain"):
                    thread.shutdown(timeout=0)
                with pytest.raises(RuntimeError, match="stopping"):
                    thread.add_request(request_id="late")
                assert len(manager.used_set) >= workers
                socket.close.assert_not_called()
            finally:
                resume.set()
                thread.shutdown(timeout=5)
            thread.shutdown(timeout=0)
        assert not thread.is_alive() and not manager.used_set
        assert len(reads) == workers
        socket.close.assert_called_once_with(linger=0)
        transport.return_value.__exit__.assert_called_once()

    def _release_socket(self, workers):
        def connect(ctx, path, *args, **kwargs):
            worker = workers[int(path.rsplit(":", 1)[1])]
            socket = MagicMock()

            def send(payload, flags):
                socket.recv.return_value = self._dispatch(worker, payload)

            socket.send.side_effect = send
            return socket

        return connect

    @pytest.mark.parametrize("expired_rank", [None, 0, 1])
    def test_hop1_confirmation_controls_admission(self, expired_rank, monkeypatch):
        scheduler = self._scheduler(tp_size=2)
        request = self._request()
        first, last = [self._worker(scheduler, rank, rank == expired_rank) for rank in range(2)]
        workers = {worker.d2rh_handshake_port: worker for worker in (first, last)}
        starts = []
        monkeypatch.setattr(d2rh, "ensure_zmq_send", lambda sock, data, path: setattr(sock, "payload", data))

        def send_command(message, port):
            if message[0] == d2rh.START_PULL:
                starts.append(port)
            return self._dispatch(workers[port], msgspec.msgpack.encode(message))

        scheduler._send_pull_command = send_command
        assert scheduler.get_num_new_matched_tokens(request, 40) == (None, False)
        first._handle_request_logged(first.request_queue.get_nowait())
        if expired_rank == 0:
            # Cancellation must leave the late rank's pending write pinned.
            assert scheduler.get_num_new_matched_tokens(request, 40) == (0, False)
            assert last.cpu_kvcache_manager.pin_count
        else:
            # Duplicate READY from rank 0 cannot stand in for rank 1.
            first.send_pull_done("req1", "P")
            assert scheduler.get_num_new_matched_tokens(request, 40) == (None, False)
        with patch.object(d2rh, "make_zmq_socket", side_effect=self._release_socket(workers)):
            last._handle_request_logged(last.request_queue.get_nowait())

        if expired_rank is None:
            assert scheduler.get_num_new_matched_tokens(request, 40) == (60, True)
            assert all(worker.cpu_kvcache_manager.pin_count for worker in workers.values())
            return
        assert scheduler.get_num_new_matched_tokens(request, 40) == (0, False)
        assert scheduler.get_num_new_matched_tokens(request, 40) == (0, False)
        assert len(starts) == 2
        assert request.prompt_token_ids == list(range(100))
        scheduler.update_state_after_alloc(request, [], 0)
        assert not scheduler._reqs_need_recv and not scheduler._reqs_in_batch
        assert not scheduler.listeningthread.pulls
        with patch.object(d2rh, "make_zmq_socket", side_effect=self._release_socket(workers)):
            scheduler.listeningthread._advance_releases(None)
        for worker in workers.values():
            manager = worker.cpu_kvcache_manager
            assert not worker.remote_local_block_map
            assert not manager.pin_count and not manager.pending_by_key
            if worker.tp_rank == expired_rank:
                assert not manager.cache_by_key
                assert len(manager.free_queue) == 1

    @pytest.mark.parametrize("cancel_at", ["hop1", "queued", "h2d"])
    def test_lost_ready_reply_respects_h2d_ownership(self, cancel_at):
        scheduler = self._scheduler()
        request = self._request()
        worker = self._worker(scheduler)
        manager = worker.cpu_kvcache_manager
        scheduler._send_pull_command = lambda message, port: self._dispatch(worker, msgspec.msgpack.encode(message))
        assert scheduler.get_num_new_matched_tokens(request, 0) == (None, False)
        replies = []

        def notify(local, remote, status=d2rh.READY_SCHEDULER):
            replies.append(scheduler.listeningthread._record_pull_result(status, local, remote, 0))
            if status == d2rh.READY_SCHEDULER:
                if cancel_at != "hop1":
                    scheduler.update_state_after_alloc(request, MagicMock(), 100)
                    if cancel_at == "h2d":
                        scheduler._reqs_need_send = {}
                        scheduler.build_connector_meta(MagicMock())
                    scheduler._cancel_pending_pull(request)
                raise TimeoutError("lost READY response")
            return replies[-1]

        def transfer(meta):
            if cancel_at == "hop1":
                scheduler._cancel_pending_pull(request)

        worker._transfer_kv_cache_all_groups = transfer
        worker.send_pull_done = notify
        worker._handle_request_logged(worker.request_queue.get_nowait())
        workers = {worker.d2rh_handshake_port: worker}
        with patch.object(d2rh, "make_zmq_socket", side_effect=self._release_socket(workers)):
            scheduler.listeningthread._advance_releases(None)
        if cancel_at != "h2d":
            assert replies[-1] == d2rh.RELEASE_PULL
            assert not scheduler._reqs_need_recv and not scheduler.listeningthread.pulls
            assert not worker.remote_local_block_map and not manager.pin_count
            assert manager.alloc_sharded_block_map(([9],), []) is not None
        else:
            assert replies == [b"ACK", b"ACK"]
            worker._release_staging("req1", "other")
            worker._release_staging("req1", "P", dict(worker.remote_local_block_map["P"]))
            assert manager.pin_count and manager.alloc_sharded_block_map(([9],), []) is None
            connector = object.__new__(d2rh.MooncakeConnector)
            connector.connector_scheduler = scheduler
            connector.update_connector_output(SimpleNamespace(finished_recving={"req1"}))
            assert not scheduler.listeningthread.pulls

    @pytest.mark.parametrize("lost", ["command", "ack", "nack"])
    def test_cancel_retries_release_off_scheduler_and_recovers_capacity(self, lost):
        scheduler = self._scheduler(tp_size=2)
        request = self._request()
        worker = self._worker(scheduler)
        listener = scheduler.listeningthread
        manager = worker.cpu_kvcache_manager
        commands = []

        def start(message, port):
            commands.append(message[0])
            if message[0] == d2rh.RELEASE_PULL:
                raise TimeoutError("scheduler must not wait for release")
            if port != worker.d2rh_handshake_port:
                return d2rh.STAGING_FULL
            assert self._dispatch(worker, msgspec.msgpack.encode(message)) == b"ACK"
            worker._transfer_kv_cache_all_groups = lambda meta: None
            worker.send_pull_done = lambda local, remote: listener._record_pull_result(
                d2rh.READY_SCHEDULER, local, remote, 0
            )
            worker._handle_request_logged(worker.request_queue.get_nowait())
            assert listener.pulls["req1"].ready_ranks == {0}
            return b"ACK"

        scheduler._send_pull_command = start
        assert scheduler.get_num_new_matched_tokens(request, 0) == (0, False)
        assert commands == [d2rh.START_PULL, d2rh.START_PULL]
        assert manager.pin_count and not listener.pulls

        attempts = []

        def send(payload, flags):
            attempts.append(msgspec.msgpack.decode(payload))
            if len(attempts) == 1 and lost == "command":
                raise TimeoutError("release not delivered")
            assert self._dispatch(worker, payload) == b"ACK"

        def recv(flags):
            if len(attempts) == 1:
                if lost == "ack":
                    raise TimeoutError("release delivered but ACK lost")
                return d2rh.PULL_FAILED
            return b"ACK"

        sockets = [MagicMock(send=send, recv=recv) for _ in range(2)]
        with (
            patch.object(d2rh, "make_zmq_socket", side_effect=sockets),
            patch.object(d2rh.time, "monotonic", side_effect=range(5)),
        ):
            for _ in range(5):
                listener._advance_releases(None)
        assert attempts == [[d2rh.RELEASE_PULL, "req1", "P"]] * 2
        assert all(sock.close.called for sock in sockets)
        assert not manager.pin_count and not worker.remote_local_block_map
        assert manager.alloc_sharded_block_map(([9],), []) is not None

    def test_unknown_start_outcome_reserves_release_until_worker_recovers(self):
        scheduler = self._scheduler(tp_size=2)
        listener = scheduler.listeningthread
        listener._MAX_RELEASES = 2
        scheduler._send_pull_command = MagicMock(side_effect=TimeoutError("lost START response"))
        assert scheduler.get_num_new_matched_tokens(self._request(), 0) == (0, False)
        assert [item.port for item in listener.releases] == [d2rh.get_d2rh_zmq_port(scheduler.vllm_config, 0)]
        silent = [MagicMock() for _ in range(3)]
        for sock in silent:
            sock.recv.side_effect = d2rh.zmq.Again
        healthy = MagicMock()
        healthy.recv.return_value = b"ACK"
        next_request = self._request()
        next_request.request_id = "other"
        next_request.kv_transfer_params["remote_request_id"] = "Q"
        assert scheduler.get_num_new_matched_tokens(next_request, 0) == (0, False)
        assert not next_request.kv_transfer_params["do_remote_prefill"]
        assert scheduler._send_pull_command.call_count == 1
        with (
            patch.object(d2rh, "make_zmq_socket", side_effect=[*silent, healthy]) as create,
            patch.object(d2rh.time, "monotonic", return_value=0) as clock,
        ):
            for step in range(6):
                clock.return_value = step * 2
                listener._advance_releases(None)
            clock.return_value += 0.1
            listener._advance_releases(None)
            assert create.call_count == 3 and all(sock.close.called for sock in silent)
            # The worker can recover even while no new requests arrive.
            clock.return_value += 1
            listener._advance_releases(None)
            assert healthy.close.called and listener.can_start_pull("other", "Q")
        listener.shutdown()

    @pytest.mark.parametrize("remote_id", ["D", "P"])
    def test_both_aliases_stay_reserved_until_last_rank_ack(self, remote_id):
        listener = self._scheduler(tp_size=2).listeningthread
        for port in (38100, 38101):
            listener.queue_release(d2rh._PendingRelease(port, "D", remote_id))
        first, last = MagicMock(), MagicMock()
        first.recv.return_value = b"ACK"
        last.recv.side_effect = [d2rh.zmq.Again(), b"ACK"]
        with patch.object(d2rh, "make_zmq_socket", side_effect=[first, last]):
            listener._advance_releases(None)
            assert not listener.can_start_pull("D", "other")
            assert not listener.can_start_pull(remote_id, "D")
            assert not listener.can_start_pull("other", remote_id)
            assert listener.can_start_pull("new", "other")
            listener._advance_releases(None)
            assert listener.can_start_pull(remote_id, "D")

    def test_scheduler_shutdown_drains_ack_and_closes_control_sockets(self):
        scheduler = self._scheduler()
        scheduler.remote_poller = MagicMock()
        socket = MagicMock()
        scheduler.remote_sockets = {"peer": [socket]}
        connector = object.__new__(d2rh.MooncakeConnector)
        connector.connector_scheduler = scheduler
        connector.connector_worker = None
        listener = scheduler.listeningthread
        item = d2rh._PendingRelease(38100, "req1", "P")
        listener.queue_release(item)
        with (
            d2rh.zmq.Context() as ctx,
            ctx.socket(d2rh.zmq.REP) as peer,
            patch.object(d2rh, "make_zmq_path", return_value="inproc://release"),
            patch.object(d2rh, "zmq_ctx") as transport,
        ):
            peer.bind("inproc://release")
            control = transport.return_value.__enter__.return_value
            control.context = ctx

            def pause_until_shutdown(*args):
                listener._stop_requested.wait(2)
                return False

            control.poll.side_effect = pause_until_shutdown
            listener.start()
            try:
                assert peer.poll(1000) and msgspec.msgpack.decode(peer.recv()) == [d2rh.RELEASE_PULL, "req1", "P"]
                peer.send(b"ACK")
            finally:
                connector.shutdown()
            connector.shutdown()
            assert item.socket is None and not listener.is_alive()
            socket.close.assert_called_once_with(linger=0)
            transport.return_value.__exit__.assert_called_once()

    def test_shutdown_reports_unconfirmed_cleanup_only_after_listener_stops(self):
        stalled = self._scheduler().listeningthread
        stalled.queue_release(d2rh._PendingRelease(38100, "req1", "P"))
        with patch.object(stalled, "is_alive", return_value=True), pytest.raises(RuntimeError, match="Timed out"):
            stalled.shutdown()
        assert stalled.releases
        with patch.object(d2rh.logger, "warning") as warning:
            stalled.shutdown()
        assert warning.call_args.args[1] == 1
        assert not stalled.releases and stalled.can_start_pull("req1", "P")

    @pytest.mark.parametrize("failure", ["lost_notification", "evicted_prefix"])
    def test_unusable_pull_falls_back_and_releases_staging(self, failure):
        scheduler = self._scheduler()
        scheduler._send_pull_command = MagicMock(return_value=b"ACK")
        request = self._request()
        listener = scheduler.listeningthread
        cached = 32 if failure == "evicted_prefix" else 0
        assert scheduler.get_num_new_matched_tokens(request, cached) == (None, False)
        if failure == "evicted_prefix":
            listener._record_pull_result(d2rh.READY_SCHEDULER, "req1", "P", 0)
        else:
            listener.pulls["req1"].started_at -= d2rh.envs.VLLM_MOONCAKE_ABORT_REQUEST_TIMEOUT + 1
        assert scheduler.get_num_new_matched_tokens(request, 0) == (0, False)
        assert not request.kv_transfer_params["do_remote_prefill"]
        assert not listener.pulls
        (item,) = listener.releases
        assert (item.request_id, item.remote_request_id) == ("req1", "P")

    def test_hbm_query_is_logged_once_per_request(self):
        scheduler = self._scheduler()
        scheduler._send_pull_command = lambda message, port: scheduler.listeningthread._record_pull_result(
            d2rh.READY_SCHEDULER, message[1], message[2]["remote_request_id"], 0
        )
        request = self._request()

        with patch.object(d2rh.logger, "info") as info_log:
            assert scheduler.get_num_new_matched_tokens(request, 0) == (100, True)
            assert scheduler.get_num_new_matched_tokens(request, 0) == (100, True)

        hbm_logs = [call for call in info_log.call_args_list if call.args[0].startswith("D2RH_HBM_QUERY")]
        assert len(hbm_logs) == 1

    @pytest.mark.parametrize("full_rank", [0, 1])
    def test_staging_full_falls_back_even_on_first_rank(self, full_rank):
        scheduler = self._scheduler(tp_size=2)
        request = self._request()
        full_port = d2rh.get_d2rh_zmq_port(scheduler.vllm_config, full_rank)
        scheduler._send_pull_command = lambda message, port: (
            d2rh.STAGING_FULL if message[0] == d2rh.START_PULL and port == full_port else b"ACK"
        )
        assert scheduler.get_num_new_matched_tokens(request, 0) == (0, False)
        assert not request.kv_transfer_params["do_remote_prefill"]
        assert request.kv_transfer_params["num_computed_tokens"] == 0
        assert "req1" not in scheduler.listeningthread.pulls
        assert [item.port for item in scheduler.listeningthread.releases] == [
            d2rh.get_d2rh_zmq_port(scheduler.vllm_config, rank) for rank in range(full_rank)
        ]


class TestRequestFinished:
    @staticmethod
    def _scheduler():
        scheduler = object.__new__(d2rh.MooncakeConnectorScheduler)
        scheduler.kv_role = "kv_producer"
        scheduler.host_cache_hash_source = "prefill"
        return scheduler

    def test_publishes_block_hashes(self):
        scheduler = self._scheduler()
        request = SimpleNamespace(request_id="req1", kv_transfer_params={}, prompt_token_ids=[1] * 64)
        base_params = {"remote_block_ids": ([1],)}
        sentinel_hashes = (["ab" * 32],)
        scheduler._d2rh_get_transfer_block_hashes = MagicMock(return_value=sentinel_hashes)

        with patch.object(
            d2rh.BaseMooncakeConnectorScheduler,
            "request_finished",
            return_value=(False, base_params),
        ) as mock_base:
            delay_free, params = scheduler.request_finished(request, ([1],))

        assert mock_base.called
        assert delay_free is False
        scheduler._d2rh_get_transfer_block_hashes.assert_called_once_with(request, ([1],), ([1],))
        # The content hashes ride the transfer params so D workers can hit
        # the host cache before the first pull completes.
        assert params["d2rh_block_hashes"] is sentinel_hashes

    def test_passes_through_when_base_returns_no_params(self):
        scheduler = self._scheduler()
        request = SimpleNamespace(request_id="req1", kv_transfer_params=None, prompt_token_ids=[])

        with patch.object(
            d2rh.BaseMooncakeConnectorScheduler,
            "request_finished",
            return_value=(False, None),
        ):
            delay_free, params = scheduler.request_finished(request, ([],))

        assert (delay_free, params) == (False, None)


class TestUpdateStateAfterAlloc:
    def test_consumer_discards_request_state(self):
        scheduler = object.__new__(d2rh.MooncakeConnectorScheduler)
        scheduler.kv_role = "kv_consumer"
        scheduler.listeningthread = SimpleNamespace(ready_lock=threading.Lock(), pulls={"req1": d2rh._PendingPull("P")})
        request = SimpleNamespace(request_id="req1")

        with patch.object(d2rh.BaseMooncakeConnectorScheduler, "update_state_after_alloc") as mock_base:
            scheduler.update_state_after_alloc(request, [], 0)

        mock_base.assert_called_once_with(request, [], 0)
        assert "req1" not in scheduler.listeningthread.pulls


class TestSchedulerBlockSize:
    """D2RH-local DeepSeek-V4 scheduler block-size compatibility.

    Hybrid KV cache initialization stores the smallest physical group block
    size in cache_config; the resolved DSV4 SWA spec retains the logical
    block size needed by Mooncake transfer metadata.
    """

    @staticmethod
    def _swa_group(block_size: int, model_version: str | None) -> KVCacheGroup:
        spec = AscendMLAAttentionSpec(
            block_size=block_size,
            num_kv_heads=1,
            head_size=16,
            dtype=torch.float16,
            model_version=model_version,
            dcp_sharded=False,
        )
        return KVCacheGroup(
            kv_cache_specs={"swa": spec},
            manager_config=SlidingWindowManager.config(sliding_window=128),
            block_size=block_size,
            dcp_sharded=False,
        )

    def test_dsv4_swa_spec_overrides_hybrid_cache_quantum(self):
        scheduler = object.__new__(d2rh.MooncakeConnectorScheduler)
        scheduler.vllm_config = SimpleNamespace(cache_config=SimpleNamespace(block_size=2))
        state_spec = AttentionSpec(block_size=4096, num_kv_heads=1, head_size=16, dtype=torch.float16)
        scheduler.kv_cache_config = SimpleNamespace(
            kv_cache_groups=[
                KVCacheGroup(
                    kv_cache_specs={"state": state_spec},
                    manager_config=FullAttentionManager.config(),
                    block_size=4096,
                ),
                self._swa_group(32, "deepseek_v4"),
            ]
        )
        assert scheduler._get_scheduler_block_size() == 32

    def test_non_dsv4_swa_spec_falls_back_to_cache_config(self):
        scheduler = object.__new__(d2rh.MooncakeConnectorScheduler)
        scheduler.vllm_config = SimpleNamespace(cache_config=SimpleNamespace(block_size=128))
        scheduler.kv_cache_config = SimpleNamespace(
            kv_cache_groups=[
                self._swa_group(32, None),
            ]
        )
        # SlidingWindowManager matches but model_version does not: the scheduler must
        # keep cache_config.block_size instead of the SWA spec size.
        assert scheduler._get_scheduler_block_size() == 128

    def test_refreshes_block_size_before_base_scheduler_snapshot(self):
        calls: list[tuple[str, int]] = []
        extras = {
            "prefill": {"tp_size": 1, "pp_size": 1},
            "decode": {"tp_size": 1},
        }
        config = SimpleNamespace(
            cache_config=SimpleNamespace(block_size=2),
            kv_transfer_config=SimpleNamespace(
                kv_role="kv_producer",
                get_from_extra_config=lambda name, default: extras.get(name, default),
            ),
            model_config=SimpleNamespace(
                hf_text_config=SimpleNamespace(num_key_value_heads=1),
                is_deepseek_mla=True,
            ),
        )
        cache_config = SimpleNamespace(kv_cache_groups=[])

        def refresh(vllm_config):
            calls.append(("refresh", vllm_config.cache_config.block_size))
            vllm_config.cache_config.block_size = 32

        def base_init(scheduler, vllm_config, engine_id, kv_cache_config):
            calls.append(("base", vllm_config.cache_config.block_size))
            scheduler.vllm_config = vllm_config
            scheduler.kv_cache_config = kv_cache_config

        with (
            patch.object(d2rh, "refresh_block_size", side_effect=refresh) as refresh_mock,
            patch.object(d2rh.BaseMooncakeConnectorScheduler, "__init__", new=base_init),
            patch.object(d2rh, "get_ip", return_value="127.0.0.1"),
        ):
            scheduler = d2rh.MooncakeConnectorScheduler(config, "engine", cache_config)

        refresh_mock.assert_called_once_with(config)
        assert calls == [("refresh", 2), ("base", 32)]
        assert scheduler.block_size == 32


class TestRegisterKvCaches:
    def test_propagates_handshake_port_to_agent_metadata(self):
        worker = object.__new__(d2rh.MooncakeConnectorWorker)
        worker.vllm_config = SimpleNamespace(
            model_config=SimpleNamespace(is_deepseek_mla=False, hf_text_config=SimpleNamespace()),
        )
        worker.kv_cache_config = SimpleNamespace(num_blocks=8)
        worker.kv_role = "kv_producer"
        worker._is_hma_required = False
        worker.handshake_port = 30007
        worker.te_rpc_port = 12345
        worker.block_size = 16
        worker.engine_id = "engine"
        worker.tp_rank = 0
        worker._prefill_tp_size = 2
        worker.side_channel_host = "127.0.0.1"
        worker.side_channel_port = 30000
        worker.pcp_rank = 0
        # Empty layer names keep the D2RH register-region bookkeeping happy
        # while leaving the metadata layer count at zero.
        worker._build_kv_group2layeridx = lambda: {0: ({"layer_names": []}, [])}
        worker._requires_group_aware_attention_transfer = lambda: False

        def _capture_thread(*args, **kwargs):
            # register_kv_caches blocks on the ready event; mark it set so the
            # wait loop exits immediately.
            for arg in args:
                if isinstance(arg, threading.Event):
                    arg.set()
            return MagicMock()

        # The lifecycle is D2RH-local, so all collaborators resolve here too.
        with (
            patch.object(d2rh, "enable_sfa_dcp_replicated_indexer", return_value=False),
            patch.object(d2rh, "validate_register_region_count"),
            patch.object(d2rh, "global_te"),
            patch.object(d2rh, "get_ip", return_value="127.0.0.1"),
            patch.object(d2rh, "MooncakeAgentMetadata") as mock_metadata,
            patch.object(d2rh, "KVCacheSendingThread", side_effect=_capture_thread),
        ):
            worker.register_kv_caches({})

        mock_metadata.assert_called_once()
        kwargs = mock_metadata.call_args.kwargs
        # The worker must forward its handshake port into registered metadata.
        assert kwargs["handshake_port"] == 30007
        assert kwargs["engine_id"] == "engine"
        assert worker.xfer_handshake_metadata is mock_metadata.return_value
