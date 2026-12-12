#
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# This file is a part of the vllm-ascend project.
#

import ctypes
import json
import threading
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

# isort: off
import torch
import tests.ut.distributed.ascend_store._mock_deps  # noqa: F401, E402
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.backend import mooncake_backend
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.backend.session_tracker import (
    LayerwiseSessionTracker,
)
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.kv_transfer import KVTransferThread
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.layerwise import kv_transfer
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.layerwise.kv_transfer import (
    KVCacheStoreLayerRecvingThread,
    KVCacheStoreLayerSendingThread,
    LayerBatchBuilder,
    _build_range_debug_payload,
)
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.layerwise.metadata import (
    LayerBlockRange,
    LayerLoadTask,
    LayerRangeReqMeta,
    LayerTransferTask,
)
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.metadata import (
    ChunkedTokenDatabase,
    KeyMetadata,
    LoadSpec,
    ReqMeta,
)
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.layerwise.planes import make_data_plane
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.layerwise.pool_worker import LayerwiseKVPoolWorker

# isort: on


def make_token_database() -> ChunkedTokenDatabase:
    database = ChunkedTokenDatabase([KeyMetadata("model", 0, 0, 0)], [16], None)
    database.set_group_buffers(
        {0: [1000, 2000, 3000]},
        {0: [10, 20, 30]},
        {0: [100, 200, 300]},
        group_num_layers={0: 2},
        group_layer_cache_entry_offsets={0: [0, 2, 3]},
    )
    return database


class TestKVPoolRangeDebug(unittest.TestCase):
    def test_audit_events_follow_ascend_config(self):
        cases = (
            (kv_transfer, kv_transfer._emit_range_debug_event, ("save", 3, [[10]], [[0]], [10]), "range"),
            (kv_transfer, kv_transfer._emit_commit_debug_event, (3, 1, [0]), "commit"),
            (mooncake_backend, mooncake_backend._emit_whole_key_debug_event, ("get", 1), "whole_key"),
        )
        for module, emit, args, event in cases:
            for enabled in (False, True):
                with (
                    self.subTest(event=event, enabled=enabled),
                    patch.object(
                        module, "get_ascend_config", return_value=SimpleNamespace(kv_pool_range_debug=enabled)
                    ),
                    patch.object(module.logger, "info") as log,
                ):
                    emit(*args)
                    if enabled:
                        log.assert_called_once()
                        self.assertEqual(json.loads(log.call_args.args[2])["event"], event)
                        log.side_effect = RuntimeError("logging failed")
                        emit(*args)  # Audit failures must not abort transfers.
                    else:
                        log.assert_not_called()


class TestMooncakeLayerBatchBuilder(unittest.TestCase):
    def test_range_debug_payload_reports_per_key_bytes_and_offsets(self):
        payload = _build_range_debug_payload(
            "save",
            3,
            [[10, 20], [7]],
            [[30, 40], [50]],
            [30, -1],
        )

        self.assertEqual(payload["event"], "range")
        self.assertEqual(payload["layer_id"], 3)
        self.assertEqual(payload["requested_bytes"], [30, 7])
        self.assertEqual(payload["object_offsets"], [[30, 40], [50]])
        self.assertEqual(payload["results"], [30, -1])

    def test_key_major_ranges_use_full_object_offsets(self):
        request = ReqMeta("r1", block_ids=[2], block_hashes=[])
        request.transfer.save_block_keys = ["key"]
        task = LayerTransferTask(
            layer_id=1,
            layer_idx_in_group=1,
            block_ranges=[LayerBlockRange(request, 0, 1)],
            use_key_major_ranges=True,
        )
        builder = LayerBatchBuilder(make_token_database(), page_size_bytes=60, num_layers=2)

        result = builder.build(task)

        self.assertIsInstance(result, LayerRangeReqMeta)
        assert isinstance(result, LayerRangeReqMeta)
        self.assertEqual(result.keys, ["key"])
        self.assertEqual(result.block_ids, [2])
        self.assertEqual(result.all_buffers, [[3600]])
        self.assertEqual(result.all_sizes, [[30]])
        self.assertEqual(result.all_offsets, [[30]])

    def test_range_metadata_preserves_complete_segments(self):
        buffers, sizes, offsets = [[100], [200]], [[25], [5]], [[1000], [2000]]
        result = KVTransferThread._normalize_transfer_ranges(["k0", "k1"], buffers, sizes, offsets)
        for actual, original in zip(result, (buffers, sizes, offsets), strict=True):
            self.assertIs(actual, original)

    def test_range_metadata_omits_zero_segments_and_rejects_invalid_rows(self):
        self.assertEqual(
            KVTransferThread._normalize_transfer_ranges(["k0"], [[100, 200]], [[0, 25]], [[0, 10]]),
            ([[200]], [[25]], [[10]]),
        )
        for buffers, sizes, offsets in [([], [[1]], [[0]]), ([[100]], [[1, 2]], [[0]]), ([[100]], [[-1]], [[0]])]:
            with self.subTest(buffers=buffers, sizes=sizes, offsets=offsets), self.assertRaises(ValueError):
                KVTransferThread._normalize_transfer_ranges(["k0"], buffers, sizes, offsets)


class TestMooncakeLayerSaveSession(unittest.TestCase):
    def test_final_layer_commits_after_all_ranges(self):
        store = MagicMock()
        # Range APIs may return the positive number of bytes moved on success.
        store.batch_copy_put.return_value = [30, 30]
        store.batch_commit.return_value = [0, 0]
        tracker = LayerwiseSessionTracker()
        tracker.register_put_keys("r1", [("key", 0), ("key2", 1)])
        save_finished = [threading.Event(), threading.Event()]
        builder = LayerBatchBuilder(make_token_database(), page_size_bytes=60, num_layers=2)
        thread = KVCacheStoreLayerSendingThread(
            m_store=store,
            token_database=make_token_database(),
            block_size=16,
            tp_rank=0,
            dcp_size=1,
            page_size_bytes=60,
            ready_event=threading.Event(),
            num_layers=2,
            layer_save_finished_events=save_finished,
            sync_save_events=[MagicMock(), MagicMock()],
            group_builders=[builder],
            put_started_keys={"key", "key2"},
            session_tracker=tracker,
        )
        request = ReqMeta("r1", block_ids=[2, 3], block_hashes=[], is_last_chunk=True)
        request.transfer.save_block_keys = ["key", "key2"]

        for layer_id in range(2):
            task = LayerTransferTask(
                layer_id=layer_id,
                layer_idx_in_group=layer_id,
                block_ranges=[LayerBlockRange(request, 0, 2)],
                use_key_major_ranges=True,
            )
            task.shared_block_data = builder.build_shared(task)
            thread.add_stored_request("r1")
            thread.request_queue.put([task])
            thread._handle_request([task])
            if layer_id == 0:
                store.batch_commit.assert_not_called()
                store.batch_copy_put.assert_called_once_with(
                    ["key", "key2"], [[1200, 2400], [1300, 2600]], [[10, 20], [10, 20]], [[0, 10], [0, 10]]
                )
            else:
                store.batch_copy_put.assert_called_with(["key", "key2"], [[3600], [3900]], [[30], [30]], [[30], [30]])

        self.assertEqual(store.batch_copy_put.call_count, 2)
        store.batch_commit.assert_called_once_with(["key", "key2"])
        self.assertEqual(tracker.prepare_load_entries("r1", []), [("key", 0), ("key2", 1)])


class TestMooncakeWorkerSessionPreparation(unittest.TestCase):
    @staticmethod
    def _make_worker() -> LayerwiseKVPoolWorker:
        worker = LayerwiseKVPoolWorker.__new__(LayerwiseKVPoolWorker)
        worker.sharded_mamba_group_ids = set()
        worker.kv_role = "kv_producer"
        worker.save_decode_cache = False
        worker.dcp_size = 1
        worker.dcp_rank = 0
        worker.tp_rank = 0
        worker.pp_rank = 0
        worker.pcp_rank = 0
        worker.put_step = 1
        worker.dcp_size = 1
        worker.group_uses_align_state = [False]
        worker.block_size = 16
        worker.grouped_block_size = [16]
        worker.num_layers = 1
        worker.hash_block_size = 16
        worker.model_name = "model"
        worker.head_or_tp_rank = 0
        worker.metadata = [KeyMetadata("model", 0, 0, 0)]
        worker.backend_name = "mooncake"
        worker.layerwise_backend = mooncake_backend.MooncakeBackend
        worker.layerwise_keys = worker.layerwise_backend.bind_layerwise_keys(
            vllm_config=SimpleNamespace(parallel_config=SimpleNamespace(pipeline_parallel_size=1)),
            kv_cache_config=None,
            model_name=worker.model_name,
            use_hybrid=False,
            grouped_block_size=worker.grouped_block_size,
        )
        worker.use_block_key_layerwise = True
        worker.layerwise_data_plane = "block_key"
        worker.block_key_hybrid = False
        worker._data_plane = make_data_plane(worker)
        worker.layerwise_offload = False
        worker.independent_layers = []
        worker.page_size_bytes = 60
        worker.group_block_len = {0: [10, 20, 30]}
        worker.use_eagle = False
        worker._put_started_keys = set()
        worker._put_started_keys_lock = threading.Lock()
        worker._layerwise_session_tracker = LayerwiseSessionTracker()
        worker.m_store = MagicMock()
        return worker

    def test_sessions_submit_all_keys_and_skip_empty_batches(self):
        worker = self._make_worker()
        keys = ["k0", "k1"]
        worker.m_store.batch_put_start.return_value = [0, -1]
        worker.m_store.batch_get_start.return_value = [0, 0]
        worker.m_store.batch_get_end.return_value = 0

        self.assertEqual(worker._start_layerwise_put_keys(keys, 60), [0, -1])
        self.assertEqual(worker._start_layerwise_get_keys(keys), [0, 0])
        worker._end_layerwise_load_keys(keys + ["k0"])
        self.assertEqual(worker._start_layerwise_put_keys([], 60), [])
        self.assertEqual(worker._start_layerwise_get_keys([]), [])
        worker._end_layerwise_load_keys([])

        worker.m_store.batch_put_start.assert_called_once_with(keys, [60, 60])
        worker.m_store.batch_get_start.assert_called_once_with(keys)
        worker.m_store.batch_get_end.assert_called_once_with(keys)

    def test_put_start_uses_full_current_layout_size_and_skips_hits(self):
        worker = self._make_worker()
        worker.m_store.batch_put_start.return_value = [0]
        request = ReqMeta(
            "r1",
            token_len_chunk=32,
            save_start_token=0,
            save_end_token=32,
            block_ids=[1, 2],
            block_hashes=[b"h0", b"h1"],
            can_save=True,
            load_spec=LoadSpec(0, 16, can_load=True),
        )

        worker._data_plane._prepare_single_put_session(request)

        worker.m_store.batch_put_start.assert_called_once_with(["model@6831@0"], [60])
        self.assertEqual(request.transfer.save_key_block_offset, 1)
        self.assertEqual(request.transfer.save_block_keys, ["model@6831@0"])

    def test_decode_save_starts_only_missing_prefill_ancestors_and_decode_key(self):
        worker = self._make_worker()
        worker.kv_role = "kv_consumer"
        worker.save_decode_cache = True
        worker.m_store.batch_is_exist.side_effect = lambda keys: [int("@6830@" in key) for key in keys]
        worker.m_store.batch_put_start.return_value = [0, 0]
        request = ReqMeta(
            "r1",
            token_len_chunk=48,
            save_start_token=0,
            save_end_token=48,
            block_ids=[1, 2, 3],
            block_hashes=[b"h0", b"h1", b"h2"],
            can_save=True,
        )

        worker._data_plane._prepare_single_put_session(request)

        worker.m_store.batch_put_start.assert_called_once_with(["model@6831@0", "model@6832@0"], [60, 60])
        self.assertEqual(request.transfer.save_block_keys, [None, "model@6831@0", "model@6832@0"])

    def test_full_remote_hit_loads_last_block_even_when_vllm_keeps_one_token(self):
        worker = self._make_worker()
        request = ReqMeta(
            "r1",
            block_ids=[1, 2, 3, 4],
            block_hashes=[b"h0", b"h1", b"h2", b"h3"],
            load_spec=LoadSpec(0, 63, can_load=True, kvpool_store_skip_tokens=64),
        )

        slots = worker._data_plane._prepare_single_get_session(request)

        self.assertEqual(len(slots), 4)
        self.assertEqual(request.transfer.load_block_keys[-1], "model@6833@0")
        self.assertIsNone(request.transfer.load_last_block_key)

    def test_next_chunk_reloads_committed_prefix_without_new_load_spec(self):
        worker = self._make_worker()
        worker._layerwise_session_tracker.register_put_keys(
            "r1",
            [("model@6830@0", 0)],
        )
        worker._layerwise_session_tracker.commit_put_keys(["model@6830@0"])
        request = ReqMeta(
            "r1",
            token_len_chunk=32,
            block_ids=[10, 11],
            block_hashes=[b"h0", b"h1"],
            load_spec=None,
            is_last_chunk=False,
        )

        slots = worker._data_plane._prepare_single_get_session(request)
        worker.layer_load_tasks = [[]]
        worker._process_load_for_layer_batch([request], 0)

        self.assertEqual(slots, [("model@6830@0", 10, 0)])
        self.assertEqual(request.transfer.load_block_keys, ["model@6830@0"])
        self.assertEqual(len(worker.layer_load_tasks[0]), 1)
        block_range = worker.layer_load_tasks[0][0].block_ranges[0]
        self.assertEqual((block_range.start_block, block_range.end_block), (0, 1))

    def test_hashless_boundary_key_uses_the_matching_block_slot(self):
        worker = self._make_worker()
        request = ReqMeta(
            "r1",
            token_len_chunk=32,
            block_ids=[10, 11],
            block_hashes=[b"h0"],
            load_spec=LoadSpec(0, 32, can_load=True),
        )

        slots = worker._data_plane._prepare_single_get_session(request)

        self.assertEqual(
            request.transfer.load_block_keys,
            ["model@6830@0", "model@r1_lastblock@0"],
        )
        self.assertIsNone(request.transfer.load_last_block_key)
        self.assertEqual(slots[-1], ("model@r1_lastblock@0", 11, 1))


class TestLayerwiseSessionTracker(unittest.TestCase):
    def test_commit_promotes_shared_put_key_to_every_request_owner(self):
        tracker = LayerwiseSessionTracker()
        tracker.register_put_keys("r1", [("shared", 0)])
        tracker.register_put_keys("r2", [("shared", 1)])

        tracker.commit_put_keys(["shared"])

        self.assertEqual(tracker.prepare_load_entries("r1", []), [("shared", 0)])
        self.assertEqual(tracker.prepare_load_entries("r2", []), [("shared", 1)])

    def test_complete_key_replaces_partial_key_for_the_same_block(self):
        tracker = LayerwiseSessionTracker()
        tracker.register_put_keys("r1", [("partial", 1)])
        tracker.commit_put_keys(["partial"])
        tracker.register_put_keys("r1", [("complete", 1)])
        tracker.commit_put_keys(["complete"])

        self.assertEqual(tracker.prepare_load_entries("r1", []), [("complete", 1)])

    def test_shared_get_ends_only_after_the_last_owner_releases_it(self):
        tracker = LayerwiseSessionTracker()
        tracker.prepare_load_entries("r1", [("shared", 0)])
        tracker.prepare_load_entries("r2", [("shared", 0)])
        tracker.record_get_result("shared", {"r1", "r2"}, succeeded=True)

        self.assertEqual(tracker.release_terminal({"r1"}), [])
        self.assertEqual(tracker.release_terminal({"r2"}), ["shared"])
        self.assertEqual(tracker.release_terminal({"r2"}), [])

    def test_failed_renewal_retains_desired_keys_for_retry(self):
        tracker = LayerwiseSessionTracker()
        tracker.prepare_load_entries("r1", [("shared", 0)])
        tracker.register_put_keys("r1", [("pending", 1)])
        tracker.record_get_result("shared", {"r1"}, succeeded=True)

        tracker.record_get_result("shared", {"r1"}, succeeded=False)
        tracker.commit_put_keys(["pending"])

        self.assertEqual(tracker.release_for_retry({"r1"}), [])
        self.assertEqual(
            tracker.prepare_load_entries("r1", []),
            [("shared", 0), ("pending", 1)],
        )

    def test_failed_get_attempt_preserves_unrelated_shared_owner(self):
        tracker = LayerwiseSessionTracker()
        tracker.prepare_load_entries("old-owner", [("shared", 0)])
        tracker.prepare_load_entries(
            "new-owner",
            [("shared", 0), ("new-key", 1)],
        )
        tracker.record_get_result(
            "shared",
            {"old-owner", "new-owner"},
            succeeded=True,
        )

        keys_to_end = tracker.release_failed_get_attempts(
            {
                "shared": {"new-owner"},
                "new-key": {"new-owner"},
            }
        )

        self.assertEqual(keys_to_end, ["new-key"])
        self.assertEqual(tracker.release_terminal({"old-owner"}), ["shared"])
        self.assertEqual(
            tracker.prepare_load_entries("new-owner", []),
            [("shared", 0), ("new-key", 1)],
        )

    def test_terminal_request_loses_pending_put_ownership(self):
        tracker = LayerwiseSessionTracker()
        tracker.register_put_keys("r1", [("pending", 0)])

        tracker.release_terminal({"r1"})
        tracker.commit_put_keys(["pending"])

        self.assertEqual(tracker.prepare_load_entries("r1", []), [])

    def test_chunk_commit_retry_and_terminal_cleanup(self):
        tracker = LayerwiseSessionTracker()
        tracker.register_put_keys("r1", [("k0", 0)])
        tracker.commit_put_keys(["k0"])
        self.assertEqual(tracker.prepare_load_entries("r1", []), [("k0", 0)])

        tracker.record_get_result("k0", ["r1"], succeeded=True)
        self.assertEqual(tracker.release_for_retry({"r1"}), ["k0"])
        self.assertEqual(tracker.prepare_load_entries("r1", []), [("k0", 0)])

        tracker.record_get_result("k0", ["r1"], succeeded=True)
        self.assertEqual(tracker.release_terminal({"r1"}), ["k0"])
        self.assertEqual(tracker.prepare_load_entries("r1", []), [])


class TestMooncakeLayerLoadD2DDedup(unittest.TestCase):
    @staticmethod
    def _make_tensor_db_and_caches(num_blocks: int = 8):
        k_caches = [torch.zeros((num_blocks, 4), dtype=torch.float32) for _ in range(2)]
        v_caches = [torch.zeros((num_blocks, 4), dtype=torch.float32) for _ in range(2)]
        entry_bytes = 4 * 4
        database = ChunkedTokenDatabase([KeyMetadata("model", 0, 0, 0)], [16], None)
        database.set_group_buffers(
            {0: [k_caches[0].data_ptr(), v_caches[0].data_ptr(), k_caches[1].data_ptr(), v_caches[1].data_ptr()]},
            {0: [entry_bytes] * 4},
            {0: [entry_bytes] * 4},
            group_num_layers={0: 2},
            group_layer_cache_entry_offsets={0: [0, 2, 4]},
        )
        layer_cache_tensors = [[k_caches[0], v_caches[0]], [k_caches[1], v_caches[1]]]
        builder = LayerBatchBuilder(
            database,
            page_size_bytes=entry_bytes * 4,
            num_layers=2,
            layer_cache_tensors=layer_cache_tensors,
        )
        return database, builder, k_caches, v_caches

    @staticmethod
    def _make_recv_thread(store, database, builder):
        return KVCacheStoreLayerRecvingThread(
            m_store=store,
            token_database=database,
            block_size=16,
            tp_rank=0,
            dcp_size=1,
            page_size_bytes=builder.page_size_bytes,
            ready_event=threading.Event(),
            layer_load_finished_events=[threading.Event(), threading.Event()],
            layer_save_finished_events=[threading.Event(), threading.Event()],
            sync_save_events=[MagicMock(), MagicMock()],
            num_layers=2,
            group_builders=[builder],
        )

    def test_shared_prefix_load_deduplicates_dram_get_and_broadcasts_tensor_data(self):
        database, builder, k_caches, v_caches = self._make_tensor_db_and_caches()
        get_calls: list[list[str]] = []
        payloads = {
            "k0": torch.tensor([1.0, 2.0, 3.0, 4.0], dtype=torch.float32),
            "k1": torch.tensor([5.0, 6.0, 7.0, 8.0], dtype=torch.float32),
            "k2": torch.tensor([9.0, 10.0, 11.0, 12.0], dtype=torch.float32),
        }

        def fake_copy_get(keys, buffers, sizes, offsets):
            get_calls.append(list(keys))
            for key, buf_row, size_row, off_row in zip(keys, buffers, sizes, offsets, strict=True):
                layer_scale = 1.0 if off_row[0] == 0 else 10.0
                for seg_idx, (buf_ptr, seg_size) in enumerate(zip(buf_row, size_row, strict=True)):
                    src = payloads[key] * (layer_scale + seg_idx)
                    ctypes.memmove(buf_ptr, src.data_ptr(), seg_size)
            return [sum(s) for s in sizes]

        store = MagicMock()
        store.batch_copy_get.side_effect = fake_copy_get
        recv_thread = self._make_recv_thread(store, database, builder)

        req1 = ReqMeta("r1", block_ids=[0, 1], block_hashes=[])
        req1.load_block_keys = ["k0", "k1"]
        req2 = ReqMeta("r2", block_ids=[2, 3, 4], block_hashes=[])
        req2.load_block_keys = ["k0", "k1", "k2"]

        seed_task = LayerTransferTask(
            layer_id=0,
            layer_idx_in_group=0,
            block_ranges=[LayerBlockRange(req1, 0, 2), LayerBlockRange(req2, 0, 3)],
            use_key_major_ranges=True,
        )
        shared = builder.build_shared(seed_task, is_save=False)
        assert shared is not None
        self.assertEqual(shared.block_keys, ["k0", "k1", "k2"])
        self.assertEqual(shared.block_ids_arr.tolist(), [0, 1, 4])
        self.assertEqual(shared.dup_src_list, [0, 1])
        self.assertEqual(shared.dup_dst_list, [2, 3])
        self.assertEqual(shared.dup_dependents, {0: [2], 1: [3]})

        for layer_id in range(2):
            task = LayerTransferTask(
                layer_id=layer_id,
                layer_idx_in_group=layer_id,
                block_ranges=seed_task.block_ranges,
                shared_block_data=shared,
                use_key_major_ranges=True,
                final_group_layer=(layer_id == 1),
            )
            load_task = LayerLoadTask(wait_for_save_layers=(), transfer_tasks=[task], layer_id=layer_id)
            recv_thread.request_queue.put(load_task)
            recv_thread._handle_range_layer_task(load_task)

        self.assertEqual(get_calls, [["k0", "k1", "k2"], ["k0", "k1", "k2"]])
        for layer_id in range(2):
            self.assertTrue(torch.equal(k_caches[layer_id][2], k_caches[layer_id][0]))
            self.assertTrue(torch.equal(v_caches[layer_id][2], v_caches[layer_id][0]))
            self.assertTrue(torch.equal(k_caches[layer_id][3], k_caches[layer_id][1]))
            self.assertTrue(torch.equal(v_caches[layer_id][3], v_caches[layer_id][1]))
            self.assertFalse(torch.equal(k_caches[layer_id][4], torch.zeros(4)))
        self.assertEqual(recv_thread._invalid_block_ids, set())

    def test_shared_prefix_load_propagates_primary_failure_to_duplicate_dependents(self):
        database, builder, k_caches, v_caches = self._make_tensor_db_and_caches()
        get_calls: list[list[str]] = []

        def fake_copy_get(keys, buffers, sizes, offsets):
            get_calls.append(list(keys))
            results = []
            for key, buf_row, size_row in zip(keys, buffers, sizes, strict=True):
                if key == "k0":
                    results.append(-1)
                    continue
                for seg_idx, (buf_ptr, seg_size) in enumerate(zip(buf_row, size_row, strict=True)):
                    src = torch.full((4,), float(seg_idx + 7), dtype=torch.float32)
                    ctypes.memmove(buf_ptr, src.data_ptr(), seg_size)
                results.append(sum(size_row))
            return results

        store = MagicMock()
        store.batch_copy_get.side_effect = fake_copy_get
        recv_thread = self._make_recv_thread(store, database, builder)

        req1 = ReqMeta("r1", block_ids=[0, 1], block_hashes=[])
        req1.load_block_keys = ["k0", "k1"]
        req2 = ReqMeta("r2", block_ids=[2, 3], block_hashes=[])
        req2.load_block_keys = ["k0", "k1"]

        seed_task = LayerTransferTask(
            layer_id=0,
            layer_idx_in_group=0,
            block_ranges=[LayerBlockRange(req1, 0, 2), LayerBlockRange(req2, 0, 2)],
            use_key_major_ranges=True,
        )
        shared = builder.build_shared(seed_task, is_save=False)
        assert shared is not None

        for layer_id in range(2):
            task = LayerTransferTask(
                layer_id=layer_id,
                layer_idx_in_group=layer_id,
                block_ranges=seed_task.block_ranges,
                shared_block_data=shared,
                use_key_major_ranges=True,
                final_group_layer=(layer_id == 1),
            )
            load_task = LayerLoadTask(wait_for_save_layers=(), transfer_tasks=[task], layer_id=layer_id)
            recv_thread.request_queue.put(load_task)
            recv_thread._handle_range_layer_task(load_task)

        # Layer 0 probes k0 & k1; layer 1 skips failed k0 and probes k1 only.
        self.assertEqual(get_calls, [["k0", "k1"], ["k1"]])
        # Both primary block 0 and dependent duplicate block 2 are marked invalid.
        self.assertEqual(recv_thread._invalid_block_ids, {0, 2})
        # Succeeding primary key k1 is still broadcast to duplicate slot 3 across both layers.
        for layer_id in range(2):
            self.assertTrue(torch.equal(k_caches[layer_id][2], torch.zeros(4)))
            self.assertTrue(torch.equal(k_caches[layer_id][3], k_caches[layer_id][1]))
            self.assertTrue(torch.equal(v_caches[layer_id][3], v_caches[layer_id][1]))

    def test_d2d_dedup_disabled_when_cache_tensors_missing_or_non_contiguous(self):
        database, _, k_caches, v_caches = self._make_tensor_db_and_caches()
        req1 = ReqMeta("r1", block_ids=[0, 1], block_hashes=[])
        req1.load_block_keys = ["k0", "k1"]
        req2 = ReqMeta("r2", block_ids=[2, 3], block_hashes=[])
        req2.load_block_keys = ["k0", "k1"]
        task = LayerTransferTask(
            layer_id=0,
            layer_idx_in_group=0,
            block_ranges=[LayerBlockRange(req1, 0, 2), LayerBlockRange(req2, 0, 2)],
            use_key_major_ranges=True,
        )

        for tensors in (None, [[k_caches[0], v_caches[0]], None]):
            builder = LayerBatchBuilder(
                database,
                page_size_bytes=64,
                num_layers=2,
                layer_cache_tensors=tensors,
            )
            shared = builder.build_shared(task, is_save=False)
            assert shared is not None
            self.assertEqual(shared.block_keys, ["k0", "k1", "k0", "k1"])
            self.assertEqual(shared.block_ids_arr.tolist(), [0, 1, 2, 3])
            self.assertIsNone(shared.dup_src_list)
            self.assertIsNone(shared.dup_dst_list)
            self.assertIsNone(shared.dup_dependents)


if __name__ == "__main__":
    unittest.main()
