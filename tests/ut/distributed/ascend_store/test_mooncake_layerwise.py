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

import numpy as np

# isort: off
import torch
import tests.ut.distributed.ascend_store._mock_deps  # noqa: F401, E402
from tests.ut.distributed.ascend_store.cache_config_helpers import make_vllm_config
import torch
from vllm.v1.core.single_type_kv_cache_manager import FullAttentionManager, SlidingWindowManager
from vllm.v1.kv_cache_interface import AttentionSpec, KVCacheConfig, KVCacheGroup
from vllm_ascend.ascend_config import AscendConfig, SparseKVOffloadConfig
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.backend import mooncake_backend
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.backend.session_tracker import (
    LayerwiseSessionTracker,
)
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.kv_transfer import KVTransferThread
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.layerwise import kv_transfer, pool_worker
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
    SharedBlockData,
)
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.metadata import (
    AscendConnectorMetadata,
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
        request = ReqMeta("r1", block_ids=[2, 3], block_hashes=[])
        request.transfer.save_block_keys = ["a", "b"]
        task = LayerTransferTask(
            layer_id=1,
            layer_idx_in_group=1,
            block_ranges=[LayerBlockRange(request, 0, 2)],
            use_key_major_ranges=True,
        )
        builder = LayerBatchBuilder(make_token_database(), page_size_bytes=60, num_layers=2)

        result = builder.build(task)

        self.assertIsInstance(result, LayerRangeReqMeta)
        assert isinstance(result, LayerRangeReqMeta)
        self.assertEqual(result.keys, ["a", "b"])
        self.assertEqual(result.block_ids, [2, 3])
        self.assertEqual(result.all_buffers, [[3600], [3900]])
        self.assertEqual(result.all_sizes, [[30], [30]])
        self.assertEqual(result.all_offsets, [[30], [30]])
        self.assertIs(result.all_sizes[0], result.all_sizes[1])
        self.assertIs(result.all_offsets[0], result.all_offsets[1])

    def test_range_metadata_preserves_complete_segments(self):
        buffers, sizes, offsets = [[100], [200]], [[25], [5]], [[1000], [2000]]
        result = KVTransferThread._normalize_transfer_ranges(["k0", "k1"], buffers, sizes, offsets)
        for actual, original in zip(result, (buffers, sizes, offsets), strict=True):
            self.assertIs(actual, original)

    def test_range_metadata_omits_zero_segments_and_rejects_invalid_rows(self):
        self.assertEqual(
            KVTransferThread._normalize_transfer_ranges(["a", "b"], [[1, 2], [3, 4]], [[0, 7]] * 2, [[0, 9]] * 2),
            ([[2], [4]], [[7], [7]], [[9], [9]]),
        )
        for buffers, sizes, error in [
            ([], [[1]], "one buffer"),
            ([[100]], [[1, 2]], "must align"),
            ([[100]], [[-1]], "non-negative"),
            ([[1], []], [[7]] * 2, "must align"),
            ([[1]] * 3, [[7]] * 2 + [[-1]], "non-negative"),
        ]:
            keys = [f"k{i}" for i in range(len(sizes))]
            with self.subTest(buffers=buffers, sizes=sizes), self.assertRaisesRegex(ValueError, error):
                KVTransferThread._normalize_transfer_ranges(keys, buffers, sizes, [[0]] * len(keys))


class TestMooncakeMergedLayerGet(unittest.TestCase):
    def test_read_preserves_key_ranges_and_publishes_all_merged_layers(self):
        load_finished = [threading.Event() for _ in range(4)]
        database = ChunkedTokenDatabase([KeyMetadata("model", 0, 0, 0)], [16], None)
        database.set_group_buffers(
            {0: [1000, 2000, 3000, 4000]},
            {0: [10, 20, 30, 40]},
            {0: [100, 200, 300, 400]},
            group_num_layers={0: 3},
            group_layer_cache_entry_offsets={0: [0, 2, 3, 4]},
        )
        store = MagicMock()
        receiver = KVCacheStoreLayerRecvingThread(
            m_store=store,
            token_database=database,
            block_size=16,
            tp_rank=0,
            dcp_size=1,
            page_size_bytes=100,
            ready_event=threading.Event(),
            layer_load_finished_events=load_finished,
            layer_save_finished_events=[],
            sync_save_events=[],
            num_layers=4,
            group_builders=[LayerBatchBuilder(database, page_size_bytes=100, num_layers=3)],
        )
        request = ReqMeta("r1", block_ids=[1, 2], block_hashes=[])
        request.transfer.load_block_keys = ["k0", "k1"]
        first = LayerTransferTask(0, [LayerBlockRange(request, 0, 2)], use_key_major_ranges=True)
        first.shared_block_data = receiver.build_shared_data(first)
        merged_tasks = tuple(
            LayerTransferTask(
                layer_id,
                first.block_ranges,
                shared_block_data=first.shared_block_data,
                layer_idx_in_group=layer_id,
                use_key_major_ranges=True,
            )
            for layer_id in (1, 2)
        )
        load = LayerLoadTask((), [first], 0, merged_layer_tasks=merged_tasks)

        def read(*args):
            self.assertFalse(any(event.is_set() for event in load_finished))
            return [100, -1]

        store.batch_copy_get.side_effect = read
        receiver.request_queue.put(load)
        receiver._handle_request(load)

        store.batch_copy_get.assert_called_once_with(
            ["k0", "k1"],
            [[1100, 2200, 3300, 4400], [1200, 2400, 3600, 4800]],
            [[10, 20, 30, 40]] * 2,
            [[0, 10, 30, 60]] * 2,
        )
        self.assertEqual([event.is_set() for event in load_finished], [True, True, True, False])
        self.assertEqual(receiver._invalid_block_ids, {2})
        self.assertEqual(receiver._active_load_indices, {0})
        self.assertEqual(receiver.request_queue.unfinished_tasks, 0)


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
    def _make_worker(*, sliding=False) -> LayerwiseKVPoolWorker:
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
        spec = AttentionSpec(block_size=16, num_kv_heads=1, head_size=1, dtype=torch.uint8)
        layer_cfg = (
            SlidingWindowManager.layer_config(spec, sliding_window=16)
            if sliding
            else FullAttentionManager.layer_config(spec)
        )
        worker.kv_cache_config = KVCacheConfig(
            num_blocks=4,
            kv_cache_tensors=[],
            kv_cache_groups=[KVCacheGroup.from_layers({"model.layers.0.attn": layer_cfg})],
        )
        worker.backend_name = "mooncake"
        worker.layerwise_backend = mooncake_backend.MooncakeBackend
        vllm_config = make_vllm_config(pp_size=1, tp_size=1)
        worker.layerwise_keys = worker.layerwise_backend.bind_layerwise_keys(
            vllm_config=vllm_config,
            kv_cache_config=worker.kv_cache_config,
            model_name=worker.model_name,
            use_hybrid=False,
            grouped_block_size=worker.grouped_block_size,
        )
        worker.use_block_key_layerwise = True
        worker.layerwise_data_plane = "block_key"
        worker.block_key_hybrid = False
        worker.num_kv_cache_groups = 1
        worker.use_kvpp = False
        worker.has_shared_kv = False
        worker._dflash_draft_start_layer = None
        worker.vllm_config = vllm_config
        worker._layer_load_aborted = threading.Event()
        worker._load_session_lock = threading.Lock()
        worker._invalid_block_ids_lock = threading.Lock()
        worker._invalid_block_ids = set()
        worker._failed_requests = set()
        worker.kv_recv_thread = MagicMock(load_disabled=threading.Event())
        worker.cacheable_group_ids = [0]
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

    def _make_prefetch_worker(self, num_layers: int) -> LayerwiseKVPoolWorker:
        worker = self._make_worker()
        worker.use_layerwise = True
        worker.prefetch_layer_map = {}
        worker.external_slot_release_waiter = None
        worker._save_disabled = threading.Event()
        worker._masked_runs_cache = {}
        worker._stagger_gva_reads = False
        worker.num_layers = num_layers
        worker.num_prefetch_layers = 4
        worker.current_layer = 0
        worker.next_layer_to_submit = 0
        worker._uses_scheduler_lease = False
        worker.layer_load_finished_events = [threading.Event() for _ in range(num_layers)]
        worker.kv_recv_thread = MagicMock(spec=KVCacheStoreLayerRecvingThread)
        worker.kv_recv_thread.load_disabled = threading.Event()
        return worker

    def test_merge_submission_stays_inside_prefetch_window(self):
        pairs = [(0,), (1,), (2, 3), (4, 5), (6,), (7,)]
        cases = (
            (None, 4, 921, [(layer,) for layer in range(8)]),
            (2, 4, 921, pairs),
            (2, 4, 1842, pairs),
            (2, 4, 2049, pairs),
            (3, 4, 921, [(0,), (1,), (2, 3, 4), (5, 6), (7,)]),
            (4, 4, 921, [(0,), (1,), (2, 3, 4, 5), (6,), (7,)]),
            (4, 2, 921, pairs),
        )
        for merge_layers, prefetch_layers, num_keys, expected in cases:
            overrides = {} if merge_layers is None else {"kv_pool_get_merge_layers": merge_layers}
            config = AscendConfig(
                multistream_engram_overlap=False, sparse_kv_offload_config=SparseKVOffloadConfig(), **overrides
            )
            with (
                self.subTest(merge_layers=merge_layers, prefetch_layers=prefetch_layers, num_keys=num_keys),
                patch.object(pool_worker, "get_ascend_config", return_value=config),
            ):
                worker = self._make_prefetch_worker(8)
                worker.num_prefetch_layers = prefetch_layers
                shared = SharedBlockData(np.arange(num_keys), None, ["r1"], [True], ["key"] * num_keys)
                worker.layer_load_tasks = [
                    [
                        LayerTransferTask(
                            layer, [], shared_block_data=shared, layer_idx_in_group=layer, use_key_major_ranges=True
                        )
                    ]
                    for layer in range(worker.num_layers)
                ]
                add_request = worker.kv_recv_thread.add_request
                submitted = []
                for layer in range(worker.num_layers):
                    worker.current_layer = layer
                    add_request.reset_mock()
                    worker._submit_ready_layer_loads()
                    for call in add_request.call_args_list:
                        load = call.args[0]
                        batch = (load.layer_id, *(task.layer_id for task in load.merged_layer_tasks))
                        self.assertLessEqual(batch[-1], layer + prefetch_layers)
                        submitted.append(batch)

                self.assertEqual(submitted, expected)

    def _make_first_layer_prefetch_step(self) -> tuple[LayerwiseKVPoolWorker, AscendConnectorMetadata]:
        worker = self._make_prefetch_worker(2)
        worker.num_prefetch_layers = 2
        worker.vllm_config.model_config.enforce_eager = True
        worker.wait_for_previous_save = MagicMock()
        worker._compute_reachable_store_masks = MagicMock(return_value=None)
        worker._groups_for_layerwise_transfer = lambda layer: [(0, layer)]
        worker._process_save_for_layer_batch = MagicMock()
        worker._build_shared_save_data = MagicMock()
        builder = LayerBatchBuilder(make_token_database(), page_size_bytes=60, num_layers=2)
        worker.kv_recv_thread.build_shared_data.side_effect = lambda task: builder.build_shared(task, is_save=False)
        num_blocks = 512
        metadata = AscendConnectorMetadata(set())
        metadata.add_request(
            ReqMeta(
                "r1",
                block_ids=list(range(1, num_blocks + 1)),
                block_hashes=[i.to_bytes(4, "big") for i in range(num_blocks)],
                load_spec=LoadSpec(0, num_blocks * worker.block_size, can_load=True),
            )
        )
        return worker, metadata

    def test_first_get_is_queued_before_put_preparation_and_only_once(self):
        worker, metadata = self._make_first_layer_prefetch_step()
        order = []

        def start_get(keys, *args, **kwargs):
            order.append("get_start")
            return [0] * len(keys)

        worker.m_store.batch_get_start.side_effect = start_get
        worker.kv_recv_thread.add_request.side_effect = lambda task: order.append(task.layer_id)
        boundary = MagicMock()
        boundary.record.side_effect = lambda: order.append("record")
        config = AscendConfig(multistream_engram_overlap=False, sparse_kv_offload_config=SparseKVOffloadConfig())
        with (
            patch.object(pool_worker, "get_ascend_config", return_value=config),
            patch.object(pool_worker, "is_forward_context_available", return_value=True),
            patch.object(pool_worker, "get_forward_context", return_value=SimpleNamespace(attn_metadata={})),
            patch.object(pool_worker.torch.npu, "Event", return_value=boundary),
            patch.object(worker._data_plane, "_prepare_single_put_session", side_effect=lambda _: order.append("put")),
        ):
            worker.prepare_layerwise_step(metadata)
            worker._submit_ready_layer_loads()

        self.assertEqual(order, ["get_start", "record", 0, "put", 1])
        first_load = worker.kv_recv_thread.add_request.call_args_list[0].args[0]
        self.assertIs(first_load.compute_boundary, boundary)
        self.assertIs(worker.layer_load_tasks[0][0].shared_block_data, worker.layer_load_tasks[1][0].shared_block_data)
        worker.kv_recv_thread.build_shared_data.assert_called_once()

    def test_first_get_preparation_failure_allows_retry(self):
        for failure_point in ("record", "enqueue", "prepare_put"):
            with self.subTest(failure_point=failure_point):
                worker, metadata = self._make_first_layer_prefetch_step()
                first_layer_finished = worker.layer_load_finished_events[0]
                # The receiver signals completion while the aborted queue drains.
                worker._drain_attention_transfers = MagicMock(
                    side_effect=lambda *, full, done=first_layer_finished: done.set()
                )
                worker.m_store.batch_get_start.side_effect = lambda keys: [0] * len(keys)
                worker.m_store.batch_get_end.return_value = 0
                boundary = MagicMock()
                prepare_put = MagicMock()
                failing_call = {
                    "record": boundary.record,
                    "enqueue": worker.kv_recv_thread.add_request,
                    "prepare_put": prepare_put,
                }[failure_point]
                failing_call.side_effect = [RuntimeError("first GET setup failed"), None]

                with (
                    patch.object(pool_worker, "is_forward_context_available", return_value=True),
                    patch.object(pool_worker, "get_forward_context", return_value=SimpleNamespace(attn_metadata={})),
                    patch.object(pool_worker.torch.npu, "Event", return_value=boundary),
                    patch.object(worker._data_plane, "_prepare_single_put_session", prepare_put),
                ):
                    with self.assertRaisesRegex(RuntimeError, "first GET setup failed"):
                        worker.prepare_layerwise_step(metadata)

                    self.assertTrue(worker._layer_load_aborted.is_set())
                    if failure_point == "prepare_put":
                        worker._drain_attention_transfers.assert_called_once_with(full=True)
                        worker.kv_recv_thread.add_request.assert_called_once()
                    else:
                        worker._drain_attention_transfers.assert_not_called()
                    opened_keys = worker.m_store.batch_get_start.call_args.args[0]
                    worker.m_store.batch_get_end.assert_called_once_with(opened_keys)
                    self.assertFalse(first_layer_finished.is_set())

                    worker.kv_recv_thread.add_request.reset_mock()
                    worker.prepare_layerwise_step(metadata)
                    self.assertFalse(worker._layer_load_aborted.is_set())
                    self.assertFalse(first_layer_finished.is_set())
                    worker.kv_recv_thread.add_request.assert_called_once()
                    self.assertEqual(worker.kv_recv_thread.add_request.call_args.args[0].layer_id, 0)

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

    def _start_prefix(self, cached_tokens=32, *, sliding=False):
        worker = self._make_worker(sliding=sliding)
        worker.m_store.batch_get_start.side_effect = lambda keys: [0] * len(keys)
        worker.m_store.batch_get_end.return_value = 0
        request = ReqMeta(
            "r1",
            token_len_chunk=48,
            block_ids=[10, 11, 12],
            block_hashes=[b"h0", b"h1", b"h2"],
            load_spec=LoadSpec(0, cached_tokens, can_load=True),
            is_last_chunk=False,
        )
        worker._data_plane.prepare_sessions([request])
        return worker

    def test_running_prefill_skips_session_lookup_for_loaded_and_computed_blocks(self):
        worker = self._start_prefix()
        plane = worker._data_plane
        plane.finish_sessions()
        # The third block was computed and published by this worker.
        tracker = worker._layerwise_session_tracker
        tracker.register_put_keys("r1", [("model@6832@0", 2)])
        tracker.commit_put_keys(["model@6832@0"])
        continued = ReqMeta(
            "r1", block_ids=[10, 11, 12, 13], computed_prefix_tokens=48, token_len_chunk=64, is_last_chunk=True
        )
        with patch.object(tracker, "prepare_load_entries", wraps=tracker.prepare_load_entries) as prepare:
            plane.prepare_sessions([continued])
            prepare.assert_not_called()
        worker.layer_load_tasks = [[]]
        worker._process_load_for_layer_batch([continued], 0)
        self.assertEqual(worker.layer_load_tasks, [[]])
        worker.m_store.batch_get_start.assert_called_once_with(["model@6830@0", "model@6831@0"])
        plane.finish_sessions()

        self.assertCountEqual(worker.m_store.batch_get_end.call_args.args[0], ["model@6830@0", "model@6831@0"])
        self.assertEqual(worker._layerwise_session_tracker.prepare_load_entries("r1", []), [])

    def test_preempted_prefix_is_released_before_resuming(self):
        for same_step, hit in ((True, 16), (True, 0), (False, 16)):
            with self.subTest(same_step=same_step, hit=hit):
                worker = self._start_prefix()
                worker._data_plane.finish_sessions()
                worker.use_layerwise = True
                worker.kv_send_thread = None
                worker.wait_for_previous_save = MagicMock()
                worker._compute_reachable_store_masks = MagicMock(return_value=None)
                worker._save_disabled = threading.Event()
                worker._masked_runs_cache = {}
                meta = AscendConnectorMetadata({"r1"})
                if not same_step:
                    worker.prepare_layerwise_step(meta)
                    meta = AscendConnectorMetadata(set())
                resumed = ReqMeta(
                    "r1",
                    block_ids=[20, 21, 22],
                    block_hashes=[b"h0", b"h1", b"h2"],
                    load_spec=LoadSpec(0, hit, can_load=True) if hit else None,
                    is_last_chunk=True,
                )
                meta.add_request(resumed)
                worker.prepare_layerwise_step(meta)
                self.assertEqual(worker.m_store.batch_get_end.call_count, 1)
                self.assertCountEqual(worker.m_store.batch_get_end.call_args.args[0], ["model@6830@0", "model@6831@0"])
                self.assertEqual(resumed.transfer.load_block_keys, ["model@6830@0"] if hit else [])
                worker._data_plane.finish_sessions()
                self.assertEqual(worker.m_store.batch_get_end.call_count, 2 if hit else 1)

    def test_partial_hit_loads_once_before_running_prefill(self):
        worker = self._start_prefix(cached_tokens=25)
        worker.m_store.batch_get_start.assert_called_once_with(["model@6830@0", "model@r1_lastblock@0"])
        worker._data_plane.finish_sessions()
        continued = ReqMeta("r1", block_ids=[10, 11, 12, 13], computed_prefix_tokens=48, is_last_chunk=True)
        worker._data_plane.prepare_sessions([continued])
        self.assertEqual(continued.transfer.load_block_keys, [])

    def test_continuation_requires_successful_uninterrupted_load(self):
        for case in ("unfinished", "invalid", "abort", "rollback", "reload", "disabled", "kvpp", "sliding"):
            with self.subTest(case=case):
                worker = self._start_prefix(sliding=case == "sliding")
                if case == "disabled":
                    worker.kv_recv_thread.load_disabled.set()
                if case == "kvpp":
                    worker.use_kvpp = True
                if case == "invalid":
                    worker._invalid_block_ids.add(11)
                if case == "abort":
                    worker._layer_load_aborted.set()
                if case != "unfinished":
                    worker._data_plane.finish_sessions()
                continued = ReqMeta(
                    "r1",
                    block_ids=[10, 11, 12, 13],
                    block_hashes=[b"h0", b"h1", b"h2"],
                    computed_prefix_tokens=47 if case == "rollback" else 48,
                    load_spec=LoadSpec(0, 32, can_load=True) if case == "reload" else None,
                    is_last_chunk=True,
                )
                worker._data_plane.prepare_sessions([continued])
                self.assertEqual(continued.transfer.load_block_keys, ["model@6830@0", "model@6831@0"])

    def test_empty_step_breaks_read_continuity(self):
        for finished in (False, True):
            with self.subTest(finished=finished):
                worker = self._start_prefix()
                if finished:
                    worker._data_plane.finish_sessions()
                worker._masked_runs_cache = {}
                worker.process_layer_data([])
                worker._data_plane.finish_sessions()
                continued = ReqMeta("r1", block_ids=[10, 11, 12, 13], computed_prefix_tokens=48, is_last_chunk=True)
                worker._data_plane.prepare_sessions([continued])
                self.assertEqual(continued.transfer.load_block_keys, ["model@6830@0", "model@6831@0"])

    def test_committed_key_without_a_completed_step_still_loads(self):
        worker = self._make_worker()
        worker._layerwise_session_tracker.register_put_keys(
            "r1",
            [("model@6830@0", 0), ("model@6831@0", 1)],
        )
        worker._layerwise_session_tracker.commit_put_keys(["model@6830@0", "model@6831@0"])
        request = ReqMeta(
            "r1",
            token_len_chunk=32,
            block_ids=[10, 0],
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
