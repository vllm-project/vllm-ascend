# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import ctypes
import threading
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np
from numpy.typing import NDArray

import tests.ut.distributed.ascend_store._mock_deps  # noqa: F401
from tests.ut.distributed.ascend_store.cache_config_helpers import make_resolved_cache_config

# isort: split
from vllm.v1.kv_cache_interface import KVCacheConfig

from tests.ut.distributed.ascend_store import test_pool_scheduler as scheduler_tests
from tests.ut.distributed.ascend_store.test_pool_worker import make_worker
from vllm_ascend.core.kv_cache_compat import (
    FullAttentionSpec,
    KVCacheGroupSpec,
    LegacyMambaSpec,
    SlidingWindowSpec,
    UniformTypeKVCacheSpecs,
)
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.ascend_store_connector import create_kv_pool_scheduler
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.attention_fence import (
    attention_transfer_window,
    reset_attention_load_gate,
)
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.backend import mooncake_backend, mooncake_layerwise
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.backend.mooncake_layerwise import (
    hybrid_layout_id,
)
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.backend.session_tracker import (
    LayerwiseSessionTracker,
)
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.kv_transfer import KVTransferThread
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.layerwise.kv_transfer import _LayerRevokeTask
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.layerwise.pool_scheduler import LayerwiseKVPoolScheduler
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.metadata import AscendConnectorMetadata, LoadSpec, ReqMeta


class MemoryRangeStore:
    """Exercise real range offsets against CPU buffers, including visibility."""

    def __init__(self):
        self.objects = {}
        self.complete = set()
        self.open_reads = set()

    def set_device(self):
        pass

    def register_buffer(self, buffers):
        lengths = [buffer.size_bytes for buffer in buffers]
        assert all(length > 0 for length in lengths)

    def validate_layerwise_support(self):
        pass

    def batch_put_start(self, keys, sizes):
        for key, size in zip(keys, sizes, strict=True):
            assert key not in self.objects, f"Duplicate shard writer: {key}"
            self.objects[key] = bytearray(size)
        return [0] * len(keys)

    def batch_copy_put(self, keys, buffers, sizes, offsets):
        for key, addrs, lengths, starts in zip(keys, buffers, sizes, offsets, strict=True):
            for addr, length, start in zip(addrs, lengths, starts, strict=True):
                assert 0 <= start < start + length <= len(self.objects[key])
                self.objects[key][start : start + length] = ctypes.string_at(addr, length)
        return [sum(row) for row in sizes]

    def batch_commit(self, keys):
        self.complete.update(keys)
        return [0] * len(keys)

    def batch_revoke(self, keys):
        for key in keys:
            self.objects.pop(key, None)
            self.complete.discard(key)
        return [0] * len(keys)

    def batch_is_exist(self, keys):
        return [int(key in self.complete) for key in keys]

    def exists(self, keys):
        return self.batch_is_exist(keys)

    def batch_get_start(self, keys):
        self.open_reads.update(key for key in keys if key in self.complete)
        return [0 if key in self.complete else -1 for key in keys]

    def batch_copy_get(self, keys, buffers, sizes, offsets):
        for key, addrs, lengths, starts in zip(keys, buffers, sizes, offsets, strict=True):
            assert key in self.open_reads
            for addr, length, start in zip(addrs, lengths, starts, strict=True):
                assert 0 <= start < start + length <= len(self.objects[key])
                ctypes.memmove(addr, bytes(self.objects[key][start : start + length]), length)
        return [sum(row) for row in sizes]

    def batch_get_end(self, keys):
        self.open_reads.difference_update(keys)
        return 0


def cpu_cache(array):
    cache = MagicMock()
    cache.shape = array.shape
    cache.element_size.return_value = array.itemsize
    strides = tuple(stride // array.itemsize for stride in array.strides)
    cache.stride.side_effect = lambda dim=None: strides if dim is None else strides[dim]
    cache.numel.return_value = array.size
    cache.data_ptr.return_value = array.ctypes.data
    cache.untyped_storage.return_value.data_ptr.return_value = array.ctypes.data
    cache.__getitem__.return_value.numel.return_value = array[0].size
    return cache


class TestMooncakeHybrid(unittest.TestCase):
    def make_hybrid(
        self: unittest.TestCase,
        extra_entry=False,
        private_tail=False,
        tp_rank=0,
        tp_size=1,
        use_mla=False,
        pcp_size=1,
        pcp_rank=0,
        glm54_window=False,
    ):
        groups = [
            KVCacheGroupSpec(
                ["model.layers.0.kv", "model.layers.2.kv"],
                FullAttentionSpec(block_size=16, num_kv_heads=1, head_size=1, dtype="uint8"),
            ),
            KVCacheGroupSpec(
                ["model.layers.1.c4", "model.layers.2.c4", "model.layers.3.c4"],
                FullAttentionSpec(block_size=32, num_kv_heads=1, head_size=1, dtype="uint8"),
            ),
            KVCacheGroupSpec(
                ["model.layers.0.state", "model.layers.3.state"],
                SlidingWindowSpec(block_size=16, sliding_window=16, num_kv_heads=1, head_size=1, dtype="uint8"),
            ),
        ]
        if extra_entry:
            groups[1].layer_names.append("model.layers.2.c4_indexer")
        if private_tail:
            groups[2].kv_cache_spec = LegacyMambaSpec(
                block_size=16,
                shapes=((4,), (4,)),
                dtypes=("uint8", "uint8"),
                mamba_cache_mode="align",
                num_speculative_blocks=3,
            )

            # A private ring's capacity is unrelated to token/hash pages.
            # Wrap it like the per-layer specs supplied to real workers.
            class PrivateTailSpec(FullAttentionSpec):
                @property
                def prefix_cacheable(self):
                    return False

            name = "model.layers.2.indexer.tail_cache"
            tail = PrivateTailSpec(block_size=7, num_kv_heads=1, head_size=1, dtype="uint8")
            from vllm.v1.core.single_type_kv_cache_manager import SlidingWindowManager
            from vllm.v1.kv_cache_interface import KVCacheGroup

            layer = SlidingWindowManager.layer_config(tail, sliding_window=7, bounded_replay=True)
            groups.append(KVCacheGroup.from_layers({name: layer}, enable_kv_transfer=False))
        config = KVCacheConfig(num_blocks=8, kv_cache_tensors=[], kv_cache_groups=groups)
        with patch(
            "vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.pool_worker.BaseKVPoolWorker._build_cache_coordinator",
            return_value=None,
        ):
            worker = make_worker(
                self,
                num_layers=4,
                num_hidden_layers=4,
                use_layerwise=True,
                kv_cache_config=config,
                tp_rank=tp_rank,
                tp_size=tp_size,
                use_mla=use_mla,
                pcp_size=pcp_size,
                pcp_rank=pcp_rank,
            )
        store = MemoryRangeStore()
        worker.m_store = store
        arrays: dict[str, NDArray[np.uint8]] = {}
        for group, spec in enumerate(groups):
            for layer, name in enumerate(spec.layer_names):
                arrays[name] = np.full((8, 8 + group * 4), 1 + group * 16 + layer, dtype=np.uint8)
        with (
            patch.object(KVTransferThread, "start", lambda thread: thread.ready_event.set()),
            patch.object(worker, "_align_kv_ptrs"),
        ):
            worker.register_kv_caches({name: (cpu_cache(array),) for name, array in reversed(list(arrays.items()))})
        # Real worker queues/handlers in bounded Python threads; no NPU kernels.
        # Each dispatched job is tracked so a test assertion cannot leave it hung.
        jobs = []
        errors = []

        lane_locks = {thread: threading.Lock() for thread in (worker.kv_send_thread, worker.kv_recv_thread)}

        def dispatch(thread, task):
            KVTransferThread.add_request(thread, task)

            def run():
                try:
                    with lane_locks[thread]:
                        thread._handle_request(thread.request_queue.get())
                except Exception as exc:
                    errors.append(exc)
                    thread._fatal_error = exc

            job = threading.Thread(target=run, daemon=True)
            jobs.append(job)
            job.start()

        worker.kv_send_thread.add_request = lambda task: dispatch(worker.kv_send_thread, task)
        worker.kv_send_thread.add_revoke_request = lambda keys: dispatch(
            worker.kv_send_thread, _LayerRevokeTask(tuple(keys))
        )
        worker.kv_recv_thread.add_request = lambda task: dispatch(worker.kv_recv_thread, task)
        worker.cache_coordinator = object()
        masks: tuple[list[bool], ...] = ([True] * 4, [True] * 2, [False, False, False, True])
        if private_tail:
            masks += ([],)
        worker.token_database.store_mask = MagicMock(return_value=masks)
        worker.token_database.load_mask = MagicMock(return_value=masks)
        if glm54_window:
            worker.replicated_windows = frozenset({2})
            worker.kv_role = "kv_producer"
        return worker, store, arrays, jobs, errors

    def test_multigroup_roundtrip_sparse_masks_and_group_commit_boundaries(self):
        self._roundtrip()

    def test_private_tail_is_never_hashed_or_transferred(self):
        self._roundtrip(private_tail=True)

    def test_mamba_null_slot_does_not_open_a_put_session(self):
        worker, store, _, _, _ = self.make_hybrid(private_tail=True)
        # Both boundaries are reachable, but only the first has a recurrent state.
        worker.token_database.store_mask.return_value[2][2] = True
        request = ReqMeta(
            "save",
            token_len_chunk=64,
            save_start_token=32,
            block_ids_by_group=[[1, 2, 0, 4], [1, 2], [0, 0, 3, 0], [7]],
            block_hashes=[b"h0", b"h1", b"h2", b"h3"],
            can_save=True,
            is_last_chunk=True,
        )
        meta = AscendConnectorMetadata(set())
        meta.add_request(request)
        worker.prepare_layerwise_step(meta)

        self.assertIn(worker._make_layerwise_full_key(2, b"h2".hex()), store.objects)
        self.assertNotIn(worker._make_layerwise_full_key(2, b"h3".hex()), store.objects)
        self.assertNotIn(worker._make_layerwise_full_key(0, b"h2".hex()), store.objects)
        self.assertIn(worker._make_layerwise_full_key(0, b"h3".hex()), store.objects)

    def test_mla_dedup_preserves_every_tp_rank_kda_snapshot(self):
        store = MemoryRangeStore()
        workers = []
        for rank in range(8):
            worker, _, arrays, jobs, errors = self.make_hybrid(private_tail=True, tp_size=8, tp_rank=rank, use_mla=True)
            worker.m_store = worker.kv_send_thread.m_store = worker.kv_recv_thread.m_store = store
            for name, array in arrays.items():
                if "state" in name:
                    array.fill(80 + rank)
            request = self.save_prefix(worker)
            workers.append((worker, arrays, request, jobs, errors))
        # MLA/indexer objects are replicated; recurrent state has eight shards.
        self.assertEqual(len(store.complete), 4 + 2 + 8)
        for rank, (worker, arrays, request, jobs, errors) in enumerate(workers):
            for array in arrays.values():
                array.fill(0)
            request.load_spec = LoadSpec(0, 64, can_load=True)
            request.can_save = False
            worker.kv_role = "kv_consumer"
            meta = AscendConnectorMetadata(set())
            meta.add_request(request)
            worker.prepare_layerwise_step(meta)
            worker.start_load_kv(meta)
            for _ in range(4):
                worker.wait_for_layer_load()
                with attention_transfer_window():
                    pass
            for name, array in arrays.items():
                if "state" in name:
                    np.testing.assert_array_equal(array[4], 80 + rank)
                elif "tail_cache" in name:
                    self.assertFalse(array.any())
            for job in jobs:
                job.join(timeout=2)
                self.assertFalse(job.is_alive())
            self.assertFalse(errors)
        self.assertFalse(store.open_reads)

    def test_private_layout_lookup_and_recompute_boundary(self):
        worker, _, _, _, _ = self.make_hybrid(private_tail=True, tp_size=8, use_mla=True)
        config = scheduler_tests.make_config(kv_role="kv_both", extra_config={"backend": "mooncake"})
        config.parallel_config.tensor_parallel_size = 8
        config.model_config.use_mla = True
        config.scheduler_config.disable_hybrid_kv_cache_manager = False
        with patch.object(mooncake_backend.MooncakeBackend, "create_scheduler_client"):
            scheduler = create_kv_pool_scheduler(
                config, use_layerwise=True, kv_cache_config=make_resolved_cache_config(config, worker.kv_cache_config)
            )
        self.assertEqual(scheduler.cacheable_group_ids, [0, 1, 2])
        self.assertEqual(scheduler.hash_block_size, 16)
        self.assertEqual(scheduler.cache_transfer_granularity, 32)
        self.assertEqual(len(scheduler._make_layerwise_hit_check_keys(0, "hash")), 1)
        keys = scheduler._make_layerwise_hit_check_keys(2, "hash")
        self.assertEqual(len(keys), 8)
        self.assertEqual(keys[0], worker._make_layerwise_full_key(2, "hash"))
        scheduler.store_scheduler.exists.return_value = [1] * 7 + [0]
        self.assertEqual(scheduler._query_layerwise_block_hits([keys]), [False])

        scheduler.store_scheduler.exists.side_effect = lambda keys: [1] * len(keys)
        scheduler.use_eagle = False
        for lookahead_tokens in (0, 2):
            scheduler.vllm_config.num_hash_lookahead_tokens = lookahead_tokens
            scheduler.num_hash_lookahead_tokens = lookahead_tokens
            request = SimpleNamespace(
                request_id="full-hit", num_tokens=64, prompt_token_ids=list(range(64)), block_hashes=[b"h"] * 4
            )
            self.assertEqual(scheduler.get_num_new_matched_tokens(request, 0), (32, False))
            load = scheduler.load_specs[request.request_id]
            self.assertEqual(load.kvpool_cached_tokens, 32)
            self.assertEqual(load.kvpool_store_skip_tokens, 0)
        # Restore just the verified recurrent checkpoint.
        worker.use_eagle = False
        request = ReqMeta(
            "load",
            token_len_chunk=64,
            block_ids_by_group=[[1, 2, 3, 4], [1, 2], [1, 2, 3, 4], [7]],
            block_hashes=[b"h0", b"h1", b"h2", b"h3"],
            load_spec=load,
        )
        with patch.object(worker, "_open_layerwise_get_sessions") as open_get:
            views = worker._data_plane.prepare_sessions([request])
        worker.token_database.load_mask.assert_called_with(request.block_hashes, 32)
        self.assertFalse(views[3])
        self.assertTrue(all(slot < 2 for _, _, _, slot in open_get.call_args.args[0]))

    def test_ordinary_hybrid_get_uses_the_resolved_checkpoint(self):
        worker, _, _, _, _ = self.make_hybrid()
        worker.use_eagle = False
        request = ReqMeta(
            "resume",
            token_len_chunk=64,
            block_ids_by_group=[[1, 2, 3, 4], [1, 2], [1, 2, 3, 4]],
            block_hashes=[b"h0", b"h1", b"h2", b"h3"],
            load_spec=LoadSpec(0, 32, True, kvpool_store_skip_tokens=0),
        )
        with patch.object(worker, "_open_layerwise_get_sessions") as open_get:
            worker._data_plane.prepare_sessions([request])
        worker.token_database.load_mask.assert_called_with(request.block_hashes, 32)
        slots = open_get.call_args.args[0]
        self.assertTrue(slots)
        self.assertTrue(all(slot < 2 for _, _, _, slot in slots))

    def _roundtrip(self, private_tail=False):
        worker, store, arrays, jobs, errors = self.make_hybrid(private_tail=private_tail)
        saved = {name: array.copy() for name, array in arrays.items()}
        request = ReqMeta(
            "save",
            token_len_chunk=64,
            block_ids_by_group=[[1, 2, 3, 4], [1, 2], [1, 2, 3, 4]] + ([[7]] if private_tail else []),
            block_hashes=[b"h0", b"h1", b"h2", b"h3"],
            can_save=True,
            is_last_chunk=True,
        )
        meta = AscendConnectorMetadata(set())
        meta.add_request(request)
        worker.prepare_layerwise_step(meta)
        worker.start_load_kv(meta)
        self.assertEqual(len(store.objects), 7)
        self.assertEqual(sorted(len(value) for value in store.objects.values()), [16] * 4 + [32] + [36] * 2)
        for layer in range(4):
            worker.wait_for_layer_load()
            with attention_transfer_window():
                pass
            worker.save_kv_layer(meta)
            if layer < 2:
                self.assertFalse(store.complete)
            elif layer == 2:
                # The runtime intentionally allows a bounded send backlog.
                # Synchronize only this intermediate visibility assertion.
                assert worker.layer_save_finished_events is not None
                self.assertTrue(worker.layer_save_finished_events[layer].wait(timeout=2))
                self.assertEqual(len(store.complete), 4, "Group 0 completes before the last physical layer")
        worker.wait_for_previous_save()
        self.assertEqual(len(store.complete), 7)
        self.assertFalse(worker._put_started_keys)
        for array in arrays.values():
            array.fill(0)
        worker.kv_role = "kv_consumer"
        meta = AscendConnectorMetadata(set())
        # The producer stored h1, but this consumer has no destination for it.
        load_ids = [[1, 0, 3, 4], *request.block_ids_by_group[1:]]
        meta.add_request(
            ReqMeta(
                "load",
                token_len_chunk=64,
                block_ids_by_group=load_ids,
                block_hashes=request.block_hashes,
                load_spec=LoadSpec(0, 64, can_load=True),
                is_last_chunk=True,
            )
        )
        worker.prepare_layerwise_step(meta)
        worker.start_load_kv(meta)
        for _ in range(4):
            worker.wait_for_layer_load()
            with attention_transfer_window():
                pass
        for name, actual in arrays.items():
            if "tail_cache" in name:
                self.assertFalse(actual.any(), "Request-owned tail must never be loaded from another request")
                continue
            slots = [4] if "state" in name else [1, 2] if "c4" in name else [1, 3, 4]
            np.testing.assert_array_equal(actual[slots], saved[name][slots])
            self.assertFalse(actual[0].any(), "Null block must stay untouched")
            if "state" in name:
                self.assertFalse(actual[1:4].any(), "Unreachable state must not be loaded")
        for job in jobs:
            job.join(timeout=2)
            self.assertFalse(job.is_alive())
        self.assertFalse(errors)
        self.assertFalse(store.open_reads)

    def test_tracker_keeps_equal_block_indices_in_different_groups(self):
        tracker = LayerwiseSessionTracker()
        tracker.register_put_keys("request", [("swa", 0)], group_id=0)
        tracker.register_put_keys("request", [("compressed", 0)], group_id=1)
        tracker.commit_put_keys(["swa", "compressed"])
        self.assertEqual(tracker.prepare_load_entries("request", [], group_id=0), [("swa", 0)])
        self.assertEqual(tracker.prepare_load_entries("request", [], group_id=1), [("compressed", 0)])
        for key in ("swa", "compressed"):
            tracker.record_get_result(key, ["request"], succeeded=True)
        self.assertEqual(set(tracker.release_terminal({"request"})), {"swa", "compressed"})

    def test_layout_fingerprint_covers_group_membership_and_page_size(self):
        config = SimpleNamespace(
            kv_cache_groups=[
                KVCacheGroupSpec(
                    ["model.layers.0.kv"],
                    FullAttentionSpec(block_size=16, num_kv_heads=1, head_size=1, dtype="uint8"),
                ),
            ]
        )
        original = hybrid_layout_id(config)
        self.assertEqual(original, hybrid_layout_id(config))
        config.kv_cache_groups[0].layer_names.append("model.layers.1.kv")
        self.assertNotEqual(original, hybrid_layout_id(config))
        config.kv_cache_groups[0].layer_names.pop()
        config.kv_cache_groups[0].kv_cache_spec = FullAttentionSpec(
            block_size=16, num_kv_heads=1, head_size=1, dtype="float16"
        )
        self.assertEqual(original, hybrid_layout_id(config))
        config.kv_cache_groups[0].kv_cache_spec = FullAttentionSpec(
            block_size=32, num_kv_heads=1, head_size=1, dtype="float16"
        )
        self.assertNotEqual(original, hybrid_layout_id(config))

    def test_layout_fingerprint_normalizes_uniform_wrapper(self):
        spec = FullAttentionSpec(block_size=16, num_kv_heads=1, head_size=1, dtype="uint8")
        layer_names = ["model.layers.0.kv", "model.layers.1.kv"]
        scheduler_config = SimpleNamespace(kv_cache_groups=[KVCacheGroupSpec(layer_names, spec)])
        worker_config = SimpleNamespace(
            kv_cache_groups=[
                KVCacheGroupSpec(
                    layer_names,
                    UniformTypeKVCacheSpecs.from_specs({name: spec for name in layer_names}),
                )
            ]
        )
        self.assertEqual(hybrid_layout_id(scheduler_config), hybrid_layout_id(worker_config))

    def test_coordinator_queries_all_heads_using_mooncake_existence(self):
        scheduler = object.__new__(LayerwiseKVPoolScheduler)
        scheduler.sharded_mamba_group_ids = set()
        scheduler.dspark_prefix_keys = None
        scheduler.num_mamba_speculative_blocks_by_group = {}
        scheduler.block_key_hybrid = True
        scheduler.layerwise_backend = mooncake_backend.MooncakeBackend
        scheduler.model_name = "model"
        scheduler.tp_size = 2
        scheduler.pp_size = 1
        scheduler.put_step = 1
        scheduler.num_mamba_speculative_blocks_by_group = {}
        scheduler.grouped_block_size = [16, 32]
        kv_cache_config = KVCacheConfig(
            num_blocks=4,
            kv_cache_tensors=[],
            kv_cache_groups=[
                KVCacheGroupSpec(
                    ["model.layers.0.kv"],
                    FullAttentionSpec(block_size=16, num_kv_heads=1, head_size=1, dtype="uint8"),
                ),
                KVCacheGroupSpec(
                    ["model.layers.1.kv"],
                    FullAttentionSpec(block_size=32, num_kv_heads=1, head_size=1, dtype="uint8"),
                ),
            ],
        )
        with patch.object(mooncake_layerwise, "hybrid_layout_id", return_value="layout"):
            scheduler.layerwise_keys = scheduler.layerwise_backend.bind_layerwise_keys(
                vllm_config=SimpleNamespace(
                    parallel_config=SimpleNamespace(pipeline_parallel_size=1, tensor_parallel_size=2)
                ),
                kv_cache_config=kv_cache_config,
                model_name=scheduler.model_name,
                use_hybrid=True,
                grouped_block_size=scheduler.grouped_block_size,
            )
        scheduler.store_scheduler = MagicMock()
        scheduler.cache_coordinator = MagicMock()

        def lookup(hashes, length, query, **kwargs):
            self.assertEqual(query(0, hashes, [False, True]), [b"h1"])
            self.assertEqual(query(1, [b"h1"], None), [], "One missing head must make its group miss")
            return 0

        scheduler.cache_coordinator.find_reachable_hit_tokens.side_effect = lookup
        scheduler.store_scheduler.exists.side_effect = [[1, 1], [1, 0]]
        req = SimpleNamespace(request_id="r", block_hashes=[b"h0", b"h1"])
        self.assertEqual(scheduler._lookup_layerwise_with_coordinator(req, 32), 0)
        scheduler.store_scheduler.batch_is_exist.assert_not_called()
        scheduler.store_scheduler.batch_get_key_info.assert_not_called()
        keys = scheduler.store_scheduler.exists.call_args_list[0].args[0]
        self.assertEqual(keys[0], "model@mooncake_hybrid_v1:layout@group:0@block:16@6831@0")

    def save_prefix(self: unittest.TestCase, worker, last_chunk=True):
        request = ReqMeta(
            "request",
            token_len_chunk=64,
            block_ids_by_group=[[1, 2, 3, 4], [1, 2], [1, 2, 3, 4]],
            block_hashes=[b"h0", b"h1", b"h2", b"h3"],
            can_save=True,
            is_last_chunk=last_chunk,
        )
        meta = AscendConnectorMetadata(set())
        meta.add_request(request)
        worker.prepare_layerwise_step(meta)
        worker.start_load_kv(meta)
        for _ in range(4):
            worker.wait_for_layer_load()
            with attention_transfer_window():
                pass
            worker.save_kv_layer(meta)
        worker.wait_for_previous_save()
        return request

    def test_unequal_cache_entries_in_one_physical_layer(self):
        worker, store, arrays, jobs, errors = self.make_hybrid(extra_entry=True)
        request = self.save_prefix(worker)
        self.assertEqual(sorted(len(value) for value in store.objects.values()), [16] * 4 + [32] + [48] * 2)
        saved = {name: array.copy() for name, array in arrays.items()}
        for array in arrays.values():
            array.fill(0)
        worker.kv_role = "kv_consumer"
        request.load_spec = LoadSpec(0, 64, can_load=True)
        request.can_save = False
        meta = AscendConnectorMetadata(set())
        meta.add_request(request)
        worker.prepare_layerwise_step(meta)
        worker.start_load_kv(meta)
        for _ in range(4):
            worker.wait_for_layer_load()
            with attention_transfer_window():
                pass
        for name, array in arrays.items():
            slots = [4] if "state" in name else [1, 2] if "c4" in name else [1, 2, 3, 4]
            np.testing.assert_array_equal(array[slots], saved[name][slots])
        self.assertFalse(errors)
        self.assertFalse(store.open_reads)

    def test_continuation_restores_group_keys_into_new_local_blocks(self):
        worker, store, arrays, jobs, errors = self.make_hybrid()
        request = self.save_prefix(worker, last_chunk=False)
        saved = {name: array.copy() for name, array in arrays.items()}
        for array in arrays.values():
            array.fill(0)
        # A continuation has no new scheduler load_spec. The logical block
        # indices stay stable, but preemption/reallocation changes local IDs.
        request.save_start_token = request.save_end_token = 64
        request.block_ids_by_group = [[2, 3, 4, 5], [3, 4], [2, 3, 4, 5]]
        request.can_save = False
        request.is_last_chunk = True
        self.assertIsNone(request.load_spec)
        worker.kv_role = "kv_consumer"
        meta = AscendConnectorMetadata(set())
        meta.add_request(request)
        worker.prepare_layerwise_step(meta)
        worker.start_load_kv(meta)
        for _ in range(4):
            worker.wait_for_layer_load()
            with attention_transfer_window():
                pass
        for name, array in arrays.items():
            src, dst = (
                ([4], [5]) if "state" in name else ([1, 2], [3, 4]) if "c4" in name else ([1, 2, 3, 4], [2, 3, 4, 5])
            )
            np.testing.assert_array_equal(array[dst], saved[name][src])
        self.assertTrue(all(indices is None for indices in worker.kv_recv_thread._group_load_indices.values()))
        self.assertFalse(errors)
        self.assertFalse(store.open_reads)

    def test_window_replicas_share_one_writer_per_key(self):
        keys = [f"window-{i}" for i in range(32)]
        masks = []
        for rank in range(2):
            worker, *_ = self.make_hybrid(pcp_size=2, pcp_rank=rank, glm54_window=True)
            self.assertTrue(worker._is_layerwise_save_owner(2))
            mask = worker._layerwise_save_mask(keys, 2)
            self.assertIsNotNone(mask)
            self.assertTrue(any(mask))
            masks.append(mask)
        self.assertTrue(all(sum(owners) == 1 for owners in zip(*masks, strict=True)))

    def test_glm54_cold_hit_requires_live_window_pages_only(self):
        worker, store, _, _, _ = self.make_hybrid(glm54_window=True)
        request = self.save_prefix(worker)
        request.can_save = False
        request.load_spec = LoadSpec(0, 64, can_load=True)
        hashes = request.block_hashes
        for ids, count, missing in (
            ([0, 0, 0, 0], 4, "destination"),
            ([0, 0, 0, -1], 4, "destination"),
            ([0, 0, 0, worker.num_blocks], 4, "destination"),
            ([0, 0, 0], 4, "destination"),
            ([0, 0, 0, 4], 3, "hash"),
        ):
            with self.subTest(ids=ids, count=count):
                request.block_ids_by_group[2] = ids
                request.block_hashes = hashes[:count]
                with self.assertRaisesRegex(RuntimeError, f"Missing window {missing}"):
                    worker._data_plane.prepare_sessions([request])
                self.assertFalse(store.open_reads)

        request.block_ids_by_group[2] = [0, 0, 0, 4]
        request.block_hashes = hashes
        groups = worker._data_plane.prepare_sessions([request])
        window = groups[2][0].transfer.load_block_keys
        self.assertEqual(window[:3], [None] * 3)
        self.assertIn(window[3], store.open_reads)
        worker._data_plane.finish_sessions()
        self.assertFalse(store.open_reads)

    def test_glm54_running_chunk_keeps_resident_prefix_but_resume_checks_tracked_pages(self):
        worker, store, _, _, _ = self.make_hybrid(glm54_window=True)
        request = self.save_prefix(worker, last_chunk=False)
        request.save_start_token = request.computed_prefix_tokens = 64
        request.block_ids_by_group[2] = [0, 0, 0, 4]
        worker._data_plane.prepare_sessions([request])
        worker.token_database.load_mask.assert_not_called()
        self.assertFalse(store.open_reads)
        worker._data_plane.finish_sessions()

        # On reallocation the previous chunk's keys are still tracked, but
        # its old destinations cannot be used for the restored pages.
        request.computed_prefix_tokens = 0
        request.block_ids_by_group[2][-1] = 0
        with self.assertRaisesRegex(RuntimeError, "Missing window destination"):
            worker._data_plane.prepare_sessions([request])
        self.assertFalse(store.open_reads)

    def test_glm54_window_get_start_failure_rolls_back_other_requests_puts(self):
        worker, store, _, jobs, errors = self.make_hybrid(glm54_window=True)
        request = self.save_prefix(worker)
        request.can_save = False
        request.load_spec = LoadSpec(0, 64, can_load=True)
        # The SWA object disappears between the scheduler hit and GET start.
        store.batch_revoke([key for key in store.complete if "@group:2@" in key])
        original_keys = store.complete.copy()
        fresh = ReqMeta(
            "fresh",
            token_len_chunk=64,
            block_ids_by_group=[[1, 2, 3, 4], [1, 2], [0, 0, 0, 4]],
            block_hashes=[b"n0", b"n1", b"n2", b"n3"],
            can_save=True,
            is_last_chunk=True,
        )
        with patch.object(store, "batch_put_start", wraps=store.batch_put_start) as put_start:
            with self.assertRaisesRegex(RuntimeError, "refusing incomplete"):
                worker._data_plane.prepare_sessions([request, fresh])
            self.assertTrue(put_start.called)
        for job in jobs:
            job.join(timeout=2)
            self.assertFalse(job.is_alive())
        self.assertFalse(errors)
        self.assertEqual(worker.get_block_ids_with_load_errors(), {4})
        self.assertFalse(store.open_reads)
        self.assertFalse(worker._put_started_keys)
        self.assertEqual(set(store.objects), original_keys)


    def test_failed_put_range_revokes_only_affected_group_keys(self):
        worker, store, arrays, jobs, errors = self.make_hybrid()
        real_put = store.batch_copy_put

        def put(keys, buffers, sizes, offsets):
            if all("@group:1@" in key for key in keys):
                return [-1] * len(keys)
            return real_put(keys, buffers, sizes, offsets)

        store.batch_copy_put = put
        self.save_prefix(worker)
        self.assertEqual(len(store.complete), 5)
        self.assertTrue(all("@group:1@" not in key for key in store.objects))
        self.assertFalse(worker._put_started_keys)
        self.assertFalse(errors)

    def test_save_failure_does_not_release_in_flight_prefetch_session(self):
        worker, store, _, jobs, errors = self.make_hybrid()
        saved = self.save_prefix(worker)
        worker.kv_role = "kv_both"
        worker.num_prefetch_layers = 2
        meta = AscendConnectorMetadata(set())
        meta.add_request(
            ReqMeta(
                "load",
                token_len_chunk=64,
                block_ids_by_group=saved.block_ids_by_group,
                block_hashes=saved.block_hashes,
                load_spec=LoadSpec(0, 64, can_load=True),
                is_last_chunk=True,
            )
        )
        worker.prepare_layerwise_step(meta)
        self.assertTrue(worker.layer_load_tasks[2])
        self.assertTrue(store.open_reads)

        copying = threading.Event()
        allow_copy_to_finish = threading.Event()
        get_ended = threading.Event()
        range_context = threading.local()
        handle_range = worker.kv_recv_thread._handle_range_request
        copy_get = store.batch_copy_get
        get_end = store.batch_get_end

        def tag_layer(req_meta, shared):
            range_context.layer_id = req_meta.layer_id
            return handle_range(req_meta, shared)

        def delayed_get(*args):
            if range_context.layer_id == 2:
                copying.set()
                if not allow_copy_to_finish.wait(timeout=5):
                    raise TimeoutError("test range read was not released")
            return copy_get(*args)

        def end_get(keys):
            result = get_end(keys)
            get_ended.set()
            return result

        worker.kv_recv_thread._handle_range_request = tag_layer
        store.batch_copy_get = delayed_get
        store.batch_get_end = end_get
        failure = RuntimeError("sender stopped after the layer-end event")
        save_errors = []

        def save():
            try:
                worker.save_kv_layer(meta)
            except RuntimeError as exc:
                save_errors.append(exc)

        save_job = threading.Thread(target=save, daemon=True)
        with patch.object(worker.kv_send_thread, "raise_if_failed", side_effect=[None, failure]):
            try:
                worker.wait_for_layer_load()
                with attention_transfer_window():
                    pass
                self.assertTrue(copying.wait(timeout=2))
                save_job.start()
                self.assertTrue(worker._layer_load_aborted.wait(timeout=2))
                self.assertFalse(get_ended.wait(timeout=0.2))
            finally:
                allow_copy_to_finish.set()
                if save_job.ident is not None:
                    save_job.join(timeout=3)
                for job in jobs:
                    job.join(timeout=3)

        self.assertFalse(save_job.is_alive())
        self.assertTrue(all(not job.is_alive() for job in jobs))
        self.assertEqual(save_errors, [failure])
        self.assertFalse(errors)
        self.assertTrue(get_ended.is_set())
        self.assertFalse(store.open_reads)

    def test_failed_get_logs_and_reports_invalid_blocks(self):
        worker, store, arrays, jobs, errors = self.make_hybrid()
        request = self.save_prefix(worker)
        request.load_spec = LoadSpec(0, 64, can_load=True)
        request.can_save = False
        worker.kv_role = "kv_consumer"
        store.batch_copy_get = lambda keys, *args: [-1] * len(keys)
        meta = AscendConnectorMetadata(set())
        meta.add_request(request)
        worker.prepare_layerwise_step(meta)
        worker.start_load_kv(meta)
        with self.assertLogs("vllm", level="ERROR") as logs:
            for _ in range(worker.num_layers):
                worker.wait_for_layer_load()
                with attention_transfer_window():
                    pass
        self.assertIn("Incomplete KV/state at layer 0", " ".join(logs.output))
        self.assertTrue(worker._layer_load_aborted.is_set())
        for job in jobs:
            job.join(timeout=2)
            self.assertFalse(job.is_alive())
        self.assertFalse(errors)
        self.assertTrue(worker.get_block_ids_with_load_errors())
        self.assertFalse(store.open_reads)

    def test_put_start_failure_rolls_back_earlier_groups(self):
        worker, store, arrays, jobs, errors = self.make_hybrid()
        real_start = store.batch_put_start

        def start(keys, sizes):
            real_start(keys, sizes)
            if any("@group:1@" in key for key in keys):
                raise RuntimeError("allocator disconnected")
            return [0] * len(keys)

        store.batch_put_start = start
        with self.assertRaisesRegex(RuntimeError, "allocator disconnected"):
            self.save_prefix(worker)
        for job in jobs:
            job.join(timeout=2)
            self.assertFalse(job.is_alive())
        self.assertFalse(store.objects)
        self.assertFalse(worker._put_started_keys)
        self.assertFalse(errors)

    def test_fatal_recv_with_queued_work_does_not_hang_drain(self):
        worker, store, arrays, jobs, errors = self.make_hybrid()
        worker.kv_recv_thread.request_queue.put(object())
        worker.kv_recv_thread._fatal_error = RuntimeError("receiver died")
        with self.assertRaisesRegex(RuntimeError, "failed during asynchronous transfer"):
            worker._drain_attention_transfers(full=True)
        worker.kv_recv_thread.request_queue.get_nowait()
        worker.kv_recv_thread.request_queue.task_done()
        # Also cover failure before a new attention gate has been configured.
        with self.assertRaises(RuntimeError):
            worker.wait_for_layer_load()

    def test_shared_coordinator_requires_reachable_state_in_all_groups(self):
        group_config = SimpleNamespace(
            kv_cache_groups=[
                KVCacheGroupSpec(
                    ["model.layers.0.kv"],
                    FullAttentionSpec(block_size=16, num_kv_heads=1, head_size=1, dtype="uint8"),
                ),
                KVCacheGroupSpec(
                    ["model.layers.1.state"],
                    SlidingWindowSpec(
                        block_size=16,
                        sliding_window=16,
                        num_kv_heads=1,
                        head_size=1,
                        dtype="uint8",
                    ),
                ),
            ]
        )
        config = scheduler_tests.make_config(block_size=32)
        config.cache_config.prefix_match_unit = 16
        config.scheduler_config.disable_hybrid_kv_cache_manager = False
        with (
            patch("vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.pool_scheduler.LookupKeyClient"),
            patch.object(mooncake_backend.MooncakeBackend, "create_scheduler_client"),
        ):
            scheduler = create_kv_pool_scheduler(
                config, kv_cache_config=make_resolved_cache_config(config, group_config), use_layerwise=True
            )
            self.assertTrue(scheduler.block_key_hybrid)
            request = SimpleNamespace(request_id="r", block_hashes=[bytes([i]) * 32 for i in range(4)])
            for tail_blocks, expected in (({1, 3}, 64), ({1}, 32), (set(), 0)):

                def is_readable(keys, tail_blocks=tail_blocks):
                    return ["@group:0@" in key or int(key.split("@")[-2][:2], 16) in tail_blocks for key in keys]

                scheduler.store_scheduler.exists.side_effect = is_readable
                self.assertEqual(scheduler._get_layerwise_hit_tokens(request, 64, 0), expected)
            scheduler.store_scheduler.batch_is_exist.assert_not_called()
            scheduler.store_scheduler.batch_get_key_info.assert_not_called()

    def test_prefetch_waits_for_device_attention_boundary(self):
        device_ready = threading.Event()
        synchronizing = threading.Event()
        transfer_started = threading.Event()
        device_event = MagicMock()

        def synchronize():
            synchronizing.set()
            if not device_ready.wait(timeout=2):
                raise TimeoutError("test device fence")

        device_event.synchronize.side_effect = synchronize
        gate = reset_attention_load_gate()
        job = threading.Thread(target=lambda: transfer_started.set() if gate.wait(timeout=2) else None, daemon=True)
        with patch(
            "vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.attention_fence.torch.npu.Event",
            return_value=device_event,
        ):
            job.start()
            gate.record()
            self.assertTrue(synchronizing.wait(timeout=1))
            self.assertFalse(transfer_started.is_set())
            device_ready.set()
            job.join(timeout=2)
        self.assertTrue(transfer_started.is_set())
        self.assertFalse(job.is_alive())

    def test_mask_failure_does_not_fall_back_to_copying_all_state(self):
        worker, store, arrays, jobs, errors = self.make_hybrid()
        worker.token_database.store_mask.side_effect = AssertionError("unreachable state")
        with self.assertRaisesRegex(AssertionError, "unreachable state"):
            self.save_prefix(worker)
        self.assertFalse(store.objects)

    def test_can_retain_running_prefix_reads_native_manager_cls(self):
        import torch
        from vllm.v1.core.single_type_kv_cache_manager import FullAttentionManager, RSWAManager, SlidingWindowManager
        from vllm.v1.kv_cache_interface import AttentionSpec, KVCacheGroup

        from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.layerwise.planes.block_key import (
            BlockKeyDataPlane,
        )

        spec = AttentionSpec(block_size=16, num_kv_heads=1, head_size=1, dtype=torch.uint8)
        vllm_cfg = SimpleNamespace(model_config=SimpleNamespace(architectures=["DeepseekV41ForCausalLM"]))
        cases = (
            (FullAttentionManager.layer_config(spec), True),
            (RSWAManager.layer_config(spec, rswa_window=32), False),
            (SlidingWindowManager.layer_config(spec, sliding_window=32), False),
        )
        for lc, expected in cases:
            with self.subTest(manager=lc.manager_cls.__name__):
                groups = [KVCacheGroup.from_layers({"l0": lc})]
                worker = SimpleNamespace(
                    block_key_hybrid=True,
                    kv_role="kv_producer",
                    backend_name="mooncake",
                    cacheable_group_ids=(0,),
                    vllm_config=vllm_cfg,
                    kv_cache_config=SimpleNamespace(kv_cache_groups=groups),
                )
                self.assertIs(BlockKeyDataPlane._can_retain_running_prefix(worker), expected)
