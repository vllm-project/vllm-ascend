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
import threading
import unittest
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock, patch
from uuid import uuid4

import numpy as np
import pytest

# isort: off
import tests.ut.distributed.ascend_store._mock_deps  # noqa: F401, E402
from vllm.distributed.kv_events import BlockStored
from vllm.v1.core.kv_cache_utils import maybe_convert_block_hash
from vllm_ascend.utils import vllm_version_is
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.layerwise.metadata import (
    LayerBatchReqMeta,
    LayerBlockRange,
    LayerLoadTask,
    LayerRangeReqMeta,
    LayerTransferTask,
    SharedBlockData,
)
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.metadata import (
    AscendConnectorMetadata,
    BoundaryPut,
    ChunkedTokenDatabase,
    KeyMetadata,
    LoadSpec,
    ReqMeta,
    RequestTracker,
)

# isort: on
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.ascend_store_connector import AscendStoreConnector
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.backend.memcache_backend import MemcacheBackend, MmcDirect
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.backend.yuanrong_backend import YuanrongBackend
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.buffer import MemoryLocation
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.kv_transfer import (
    KeyHeadMode,
    KVCacheStoreRecvingThread,
    KVCacheStoreSendingThread,
    KVTransferThread,
    dcp_write_layout,
    get_bulk_by_memory_location,
    group_lookup_key_coordinates,
    key_head_or_tp_rank,
)
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.layerwise.kv_transfer import (
    KVCacheStoreLayerRecvingThread,
    KVCacheStoreLayerSendingThread,
    LayerBatchBuilder,
)
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.layerwise.pool_worker import LayerwiseKVPoolWorker
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.pool_worker import KVPoolWorker


class FakeStore:
    def __init__(self, exists_result=None):
        self.requires_exists_before_put = True
        self.exists_result = exists_result or []
        self.put_calls = []
        self.put_session_ids = []
        self.get_calls = []

    def set_device(self):
        pass

    def exists(self, keys):
        return self.exists_result[: len(keys)]

    def put(self, keys, addrs, sizes, session_ids=None):
        self.put_calls.append((list(keys), list(addrs), list(sizes)))
        self.put_session_ids.append(list(session_ids) if session_ids is not None else None)

    def get(self, keys, addrs, sizes):
        self.get_calls.append((list(keys), list(addrs), list(sizes)))
        return [0] * len(keys)


@pytest.mark.parametrize(
    "states,expected",
    [([1, 0, 1, 1], [False, False, False])],
)
def test_review_transfer_lookup_normalizes_malformed_exists(states, expected):
    # This entry preserves reported short-prefix hits and pads missing states;
    # an overlong result raises internally and falls back to an all-miss list.
    transfer = KVTransferThread.__new__(KVTransferThread)
    transfer.m_store = SimpleNamespace(exists=lambda keys: states)

    assert transfer.lookup(["a", "b", "c"]) == expected


class FakeTokenDatabase(ChunkedTokenDatabase):
    def __init__(self, block_size=16):
        super().__init__([KeyMetadata("m", 0, 0, 0)], [block_size], None)
        self.set_group_buffers({0: [1000]}, {0: [block_size]}, {0: [1]}, group_num_layers={0: 1})


class MaskedFakeTokenDatabase(FakeTokenDatabase):
    def __init__(self, block_size=16, masks=([True],)):
        super().__init__(block_size)
        self.masks = masks

    def store_mask(self, token_len, num_prompt_tokens=None):
        return self.masks

    def load_mask(self, block_hashes, token_len):
        return self.masks

    def mask_allows_chunk(self, masks, kv_cache_group_id, start):
        if masks is None:
            return True
        block_idx = start // self.get_block_size(kv_cache_group_id)
        return block_idx < len(masks[kv_cache_group_id]) and masks[kv_cache_group_id][block_idx]


def make_projected_database():
    database = ChunkedTokenDatabase(
        [KeyMetadata("m", 0, 0, 0, 0), KeyMetadata("m", 0, 0, 0, 1)],
        [16, 16],
        None,
    )
    database.set_group_buffers(
        {0: [1000], 1: []},
        {0: [16], 1: []},
        {0: [16], 1: []},
    )
    return database


def make_projected_request(block_id, *, for_load=False):
    load_spec = LoadSpec(0, 16, can_load=True, token_len=16) if for_load else None
    return ReqMeta(
        req_id="projected-empty-group",
        token_len_chunk=16,
        block_ids_by_group=[[block_id], [block_id]],
        block_hashes=["h0"],
        kv_cache_group_ids=[0, 1],
        load_spec=load_spec,
    )


class TestLayerBatchBuilderOffsets(unittest.TestCase):
    def test_uses_real_offsets_for_variable_cache_entries_per_layer(self):
        database = FakeTokenDatabase()
        database.set_group_buffers(
            {0: [1000, 2000, 3000]},
            {0: [10, 20, 30]},
            {0: [100, 200, 300]},
            group_num_layers={0: 2},
            group_layer_cache_entry_offsets={0: [0, 2, 3]},
        )
        builder = LayerBatchBuilder(
            database,
            page_size_bytes=60,
            num_layers=2,
        )

        layer_0 = builder._build_transfer_arrays(
            np.asarray([2]),
            np.asarray([500]),
            layer_id=0,
        )
        layer_1 = builder._build_transfer_arrays(
            np.asarray([2]),
            np.asarray([500]),
            layer_id=1,
        )

        np.testing.assert_array_equal(layer_0[0], [1200, 2400])
        np.testing.assert_array_equal(layer_0[1], [10, 20])
        np.testing.assert_array_equal(layer_0[2], [500, 510])
        np.testing.assert_array_equal(layer_1[0], [3600])
        np.testing.assert_array_equal(layer_1[1], [30])
        np.testing.assert_array_equal(layer_1[2], [530])


class TestLookupKeyCoordinates(unittest.TestCase):
    """Pin the write-side key-coordinate mapping with hand-computed pairs.

    Expected lists below are derived by hand from the DCP grouping rule
    (idx = tp_rank * pcp_size + pcp_rank, dcp_rank = idx % dcp_size), never
    from the implementation under test, so a drift on either side fails.
    Pairs are (head_or_tp_rank, dcp_rank), sorted by (dcp, head).
    """

    def test_mla_pairs_cover_only_dcp_shards(self):
        # MLA (put_step == tp_size): the head field is always 0, so the set
        # is one pair per DCP shard -- identical to the legacy cross product.
        self.assertEqual(
            group_lookup_key_coordinates(KeyHeadMode.TP_STEP, 2, 2, 4, put_step=2),
            [(0, 0), (0, 1), (0, 2), (0, 3)],
        )

    def test_multi_head_pairs_deduplicate_put_step_replicas(self):
        # 2 KV heads over TP4: tp ranks {0,1} share head 0, {2,3} share head 1.
        self.assertEqual(
            group_lookup_key_coordinates(KeyHeadMode.TP_STEP, 4, 1, 1, put_step=2),
            [(0, 0), (1, 0)],
        )
        # head count >= TP: every rank owns a distinct head.
        self.assertEqual(
            group_lookup_key_coordinates(KeyHeadMode.TP_STEP, 2, 1, 1, put_step=1),
            [(0, 0), (1, 0)],
        )

    def test_multi_head_pairs_with_dcp(self):
        # put_step > 1 and dcp > 1 together (review scenario: 2 KV heads over
        # TP4 with DCP active).
        # TP4/PCP2/DCP2/put_step=2: idx = tp*2+pcp, dcp = idx%2; each tp pair
        # spans both dcp shards, so the result is the full 2x2 grid -- the same
        # set the legacy cross product produced.
        self.assertEqual(
            group_lookup_key_coordinates(KeyHeadMode.TP_STEP, 4, 2, 2, put_step=2),
            [(0, 0), (1, 0), (0, 1), (1, 1)],
        )
        # TP4/PCP2/DCP8/put_step=2 (dcp == pcp * tp / 2): idx = tp*2+pcp covers
        # dcp {0,1,2,3} for tp {0,1} (head 0) and {4,5,6,7} for tp {2,3}
        # (head 1). The legacy cross product demanded 16 pairs, 8 of them
        # phantom.
        self.assertEqual(
            group_lookup_key_coordinates(KeyHeadMode.TP_STEP, 4, 2, 8, put_step=2),
            [(0, 0), (0, 1), (0, 2), (0, 3), (1, 4), (1, 5), (1, 6), (1, 7)],
        )

    def test_sharded_mamba_pairs_follow_the_write_diagonal(self):
        # TP1/PCP2/DCP2 (minimal reproducer from PR 24102 review): the two
        # writers publish exactly (0, 0) and (1, 1); the legacy cross product
        # also demanded (0, 1) and (1, 0), which never exist.
        self.assertEqual(
            group_lookup_key_coordinates(KeyHeadMode.TP_PCP_IDX, 1, 2, 2),
            [(0, 0), (1, 1)],
        )
        # TP2/PCP2/DCP4 (dcp == pcp * tp): four writers, four diagonal pairs.
        self.assertEqual(
            group_lookup_key_coordinates(KeyHeadMode.TP_PCP_IDX, 2, 2, 4),
            [(0, 0), (1, 1), (2, 2), (3, 3)],
        )
        # TP2/PCP4/DCP4 (dcp == pcp): idx wraps around the dcp range.
        self.assertEqual(
            group_lookup_key_coordinates(KeyHeadMode.TP_PCP_IDX, 2, 4, 4),
            [(0, 0), (4, 0), (1, 1), (5, 1), (2, 2), (6, 2), (3, 3), (7, 3)],
        )
        # Without DCP the set degenerates to the plain head range.
        self.assertEqual(
            group_lookup_key_coordinates(KeyHeadMode.TP_PCP_IDX, 2, 2, 1),
            [(0, 0), (1, 0), (2, 0), (3, 0)],
        )

    def test_align_state_pairs_track_tp_rank(self):
        # dcp == pcp: every TP column covers every shard, i.e. the full
        # tp x dcp grid the legacy cross product produced.
        self.assertEqual(
            group_lookup_key_coordinates(KeyHeadMode.TP_RANK, 2, 4, 4),
            [(0, 0), (1, 0), (0, 1), (1, 1), (0, 2), (1, 2), (0, 3), (1, 3)],
        )
        # dcp == pcp * tp: only the per-column diagonal exists; the legacy
        # cross product asked for 8 pairs, 4 of them phantom.
        self.assertEqual(
            group_lookup_key_coordinates(KeyHeadMode.TP_RANK, 2, 2, 4),
            [(0, 0), (0, 1), (1, 2), (1, 3)],
        )

    def test_kvpp_pairs_use_pcp_major_index(self):
        # kvpp_rank = pcp_rank * tp_size + tp_rank (PCP-major, unlike idx).
        self.assertEqual(
            group_lookup_key_coordinates(KeyHeadMode.PCP_TP_IDX, 2, 2, 1),
            [(0, 0), (1, 0), (2, 0), (3, 0)],
        )
        self.assertEqual(key_head_or_tp_rank(KeyHeadMode.PCP_TP_IDX, 0, 1, 2, 2), 2)
        self.assertEqual(key_head_or_tp_rank(KeyHeadMode.TP_PCP_IDX, 0, 1, 2, 2), 1)


class TestKVTransferThread(unittest.TestCase):
    def _make_thread(self, exists_result=None):
        store = FakeStore(exists_result or [])
        db = FakeTokenDatabase()
        t = KVTransferThread(
            m_store=store,
            token_database=db,
            block_size=16,
            tp_rank=0,
            dcp_size=1,
            ready_event=threading.Event(),
            name="test",
        )
        return t, store

    def test_layerwise_copy_passes_numpy_arrays_with_the_requested_lease_mode(self):
        transfer, store = self._make_thread()
        store.store = MagicMock()
        batch_copy = store.store.batch_copy
        batch_copy.return_value = 0
        arrays = (np.array([101, 501]), np.array([201, 601]), np.array([32, 32]))

        self.assertEqual(transfer._batch_copy(*arrays, 1), 0)
        batch_copy.assert_called_once_with(*arrays, 1)

        batch_copy.reset_mock()
        self.assertEqual(transfer._batch_copy(*arrays, 1, uses_scheduler_lease=True), 0)
        batch_copy.assert_called_once_with(*arrays, 1, 1)

    def test_queue_lifecycle(self):
        t, _ = self._make_thread()
        req = MagicMock()
        t.add_request(req)
        self.assertFalse(t.request_queue.empty())

        t.set_finished_request("r1")
        t.set_finished_request("r2")
        self.assertEqual(t.get_and_clear_finished_requests(), {"r1", "r2"})
        self.assertEqual(t.get_and_clear_finished_requests(), set())

    def test_lookup(self):
        for exists_result, expected in (
            ([1, 1, 1], [True, True, True]),
            ([1, 0, 1], [True, False, True]),
        ):
            with self.subTest(exists_result=exists_result):
                t, _ = self._make_thread(exists_result)
                self.assertEqual(t.lookup(["k1", "k2", "k3"]), expected)

        t, store = self._make_thread()
        store.exists = MagicMock(side_effect=Exception("conn fail"))
        self.assertEqual(t.lookup(["k1"]), [False])

    def test_get_missing_indices_skips_lookup_when_not_required(self):
        t, store = self._make_thread([1, 1])
        store.requires_exists_before_put = False
        store.exists = MagicMock(side_effect=AssertionError("exists should not be called"))

        result = t._get_missing_indices(["k1", "k2"])

        self.assertEqual(result, [0, 1])
        store.exists.assert_not_called()

    def test_update_and_get_kv_events(self):
        t, _ = self._make_thread()
        event1 = BlockStored(
            block_hashes=["h1"],
            parent_block_hash=None,
            token_ids=[1, 2, 3],
            block_size=16,
            lora_id=None,
            medium="cpu",
            lora_name=None,
        )
        event2 = BlockStored(
            block_hashes=["h2"],
            parent_block_hash="h1",
            token_ids=[4, 5, 6],
            block_size=16,
            lora_id=None,
            medium="cpu",
            lora_name=None,
        )
        t.update_kv_event([event1, event2])
        events = t.get_kv_events()
        self.assertEqual(len(events), 2)
        # After get, events should be cleared
        self.assertEqual(len(t.get_kv_events()), 0)

    def test_fatal_error_stops_before_next_queued_task(self):
        t, _ = self._make_thread()
        handled = []

        def fail(request):
            handled.append(request)
            raise RuntimeError("transfer failed")

        t._handle_request = fail
        t.add_request("first")
        t.add_request("second")

        t.start()
        t.join(timeout=1)

        self.assertFalse(t.is_alive())
        self.assertEqual(handled, ["first"])
        self.assertEqual(t.request_queue.qsize(), 1)
        with self.assertRaisesRegex(RuntimeError, "asynchronous transfer"):
            t.raise_if_failed()


class TestLayerStoreEvents(unittest.TestCase):
    def _setup_save(self, use_ranges, *, enabled=True, proof=True):
        worker = object.__new__(LayerwiseKVPoolWorker)
        worker.num_layers = 2
        worker.num_kv_cache_groups = 1
        worker.grouped_block_size = [4]
        worker.hash_block_size = 2
        worker.num_hash_lookahead_tokens = 1
        worker.enable_kv_events = enabled
        worker._make_layerwise_full_key = lambda group, digest: digest
        store = MagicMock()
        builder = MagicMock()
        sender = KVCacheStoreLayerSendingThread(
            store,
            FakeTokenDatabase(),
            4,
            0,
            1,
            16,
            threading.Event(),
            2,
            [threading.Event(), threading.Event()],
            [MagicMock(), MagicMock()],
            group_builders=[builder],
            raise_on_transfer_failure=False,
        )
        worker.kv_send_thread = sender
        req = ReqMeta(
            "test",
            block_ids=[1, 2, 3],
            block_hashes=[bytes([i]) for i in range(6)],
            can_save=True,
            save_end_token=12,
            token_ids=list(range(13 if proof else 12)),
        )
        # The first block already exists. Only the second and third are new.
        keys = ["03", "05"]
        builder.build_shared.return_value = SharedBlockData(
            block_ids_arr=np.asarray([2, 3]),
            block_gvas_arr=None,
            req_ids=[],
            is_last_chunks=[],
            block_keys=keys if use_ranges else None,
            save_keys=[] if use_ranges else keys,
        )
        if use_ranges:
            builder.build_addrs.return_value = LayerRangeReqMeta(
                [], 0, [2, 3], keys, [[1], [2]], [[16], [16]], [[0], [0]]
            )
            store.batch_copy_put.return_value = [16, 16]
            store.batch_commit.return_value = [0, 0]
            store.batch_revoke.return_value = [0]
        else:
            builder.build_addrs.return_value = LayerBatchReqMeta(
                req_ids=[],
                layer_id=0,
                addr_array=np.asarray([1, 2]),
                size_array=np.asarray([16, 16]),
                gvas_array=np.asarray([10, 20]),
            )
            sender._batch_copy = MagicMock(return_value=0)
            store.batch_write_finish.return_value = [0, 0]
        worker.layer_save_tasks = [
            [
                LayerTransferTask(
                    i, [LayerBlockRange(req, 0, 3)], use_key_major_ranges=use_ranges, final_group_layer=i == 1
                )
            ]
            for i in range(2)
        ]
        worker._build_shared_save_data()
        for tasks in worker.layer_save_tasks:
            sender.request_queue.put(tasks)
        return sender, store, worker.layer_save_tasks

    def test_only_publish_new_blocks_after_last_layer(self):
        for ranges in (False, True):
            with self.subTest(ranges=ranges):
                sender, store, tasks = self._setup_save(ranges)
                sender._handle_request(tasks[0])
                self.assertEqual(sender.get_kv_events(), [])
                sender._handle_request(tasks[1])
                events = sender.get_kv_events()
                self.assertEqual(len(events), 2)
                self.assertEqual(sender.get_kv_events(), [])
                for event, start in zip(events, [4, 8], strict=True):
                    self.assertEqual(event.medium, "cpu")
                    self.assertEqual(event.group_idx, 0)
                    self.assertEqual(event.block_size, 4)
                    self.assertEqual(event.token_ids, list(range(start, start + 4)))
                    self.assertEqual(event.lookahead_token_ids, [[start + 4]])
                    self.assertEqual(event.block_hashes, [maybe_convert_block_hash(bytes([start // 2 + 1]))])
                    self.assertEqual(event.parent_block_hash, maybe_convert_block_hash(bytes([start // 2 - 1])))

    def test_filter_unpublished_or_incomplete_blocks(self):
        for ranges in (False, True):
            for case in ("disabled", "missing_proof", "reject", "copy_failure"):
                with self.subTest(ranges=ranges, case=case):
                    sender, store, tasks = self._setup_save(
                        ranges, enabled=case != "disabled", proof=case != "missing_proof"
                    )
                    if case == "reject":
                        (store.batch_commit if ranges else store.batch_write_finish).return_value = [0, -1]
                    if case == "copy_failure":
                        if ranges:
                            store.batch_copy_put.return_value = [-1, -1]
                            store.batch_revoke.return_value = [0, 0]
                        else:
                            sender._batch_copy.return_value = -1
                    for layer in tasks:
                        sender._handle_request(layer)
                    expected = [[4, 5, 6, 7]] if case in ("missing_proof", "reject") else []
                    self.assertEqual([event.token_ids for event in sender.get_kv_events()], expected)


class TestLayerStoreRequestTracking(unittest.TestCase):
    def test_multiple_pending_saves_finish_only_after_all_complete(self):
        thread = KVCacheStoreLayerSendingThread(
            FakeStore(),
            FakeTokenDatabase(),
            block_size=16,
            tp_rank=0,
            dcp_size=1,
            page_size_bytes=16,
            ready_event=threading.Event(),
            num_layers=1,
            layer_save_finished_events=[threading.Event()],
            sync_save_events=[MagicMock()],
        )
        thread.add_stored_request("r1")
        thread.add_stored_request("r1")
        thread.add_stored_request("r2")

        self.assertEqual(thread.dec_stored_request("r1"), 1)
        self.assertFalse(thread.try_finish_and_delete_stored_request("r1"))
        self.assertEqual(thread.dec_stored_request("r1"), 0)
        self.assertTrue(thread.try_finish_and_delete_stored_request("r1"))
        self.assertIsNone(thread.dec_stored_request("r1"))
        self.assertFalse(thread.try_finish_and_delete_stored_request("r1"))
        self.assertEqual(thread.stored_requests, {"r2": 1})


class TestGVALayerTransferFailures(unittest.TestCase):
    def _make_sending_thread(self, raise_on_transfer_failure=True):
        # Plain mock store: the layerwise threads are backend-agnostic.
        # `.store` is attached explicitly to pin batch_copy's return value.
        store = MagicMock()
        store.store = MagicMock(batch_copy=MagicMock(return_value=0))
        store.batch_write_finish.return_value = [0]
        builder = MagicMock()
        builder.build_addrs.return_value = LayerBatchReqMeta(
            req_ids=["r1"],
            layer_id=0,
            is_last_chunks=[True],
            addr_array=np.asarray([10]),
            size_array=np.asarray([16]),
            gvas_array=np.asarray([100]),
        )
        save_finished = threading.Event()
        thread = KVCacheStoreLayerSendingThread(
            m_store=store,
            token_database=FakeTokenDatabase(),
            block_size=16,
            tp_rank=0,
            dcp_size=1,
            page_size_bytes=16,
            ready_event=threading.Event(),
            num_layers=1,
            layer_save_finished_events=[save_finished],
            sync_save_events=[MagicMock()],
            group_builders=[builder],
            raise_on_transfer_failure=raise_on_transfer_failure,
        )
        task = LayerTransferTask(
            layer_id=0,
            block_ranges=[LayerBlockRange(ReqMeta("r1", block_ids=[7]), 0, 1)],
            shared_block_data=SharedBlockData(
                block_ids_arr=np.asarray([0]),
                block_gvas_arr=np.asarray([100]),
                req_ids=["r1"],
                is_last_chunks=[True],
                save_keys=["k0"],
            ),
            write_finish_keys=["k0"],
        )
        thread.add_stored_request("r1")
        thread.request_queue.put([task])
        return thread, store, save_finished, task

    def test_empty_save_skips_copy(self):
        thread, store, _, task = self._make_sending_thread()
        meta = thread.group_builders[0].build_addrs.return_value
        meta.gvas_array = meta.addr_array = meta.size_array = np.asarray([], dtype=np.int64)

        thread._handle_request([task])

        store.store.batch_copy.assert_not_called()

    def test_write_finish_failure_completes_layer_and_reports_request(self):
        for missing_copy in (False, True):
            with self.subTest(missing_copy=missing_copy):
                thread, store, save_finished, task = self._make_sending_thread()
                store.batch_write_finish.return_value = [1]
                if missing_copy:
                    task.write_finish_keys.append("shared-published-key")

                thread._handle_request([task])
                self.assertEqual(thread._invalid_block_ids, {7})
                self.assertEqual(thread.get_and_clear_finished_requests(), {"r1"})
                self.assertTrue(save_finished.is_set())
                self.assertEqual(thread.request_queue.unfinished_tasks, 0)
                thread.raise_if_failed()
                # A failed response can follow a successful remote publication;
                # compensating WRITE_FAIL would remove an already readable key.
                if missing_copy:
                    store.batch_write_finish.assert_not_called()
                else:
                    store.batch_write_finish.assert_called_once_with(["k0"], [0])

    def test_write_finish_uses_last_actual_save_task(self):
        thread, store, _, task = self._make_sending_thread()
        thread.final_layer_id = 1
        meta = thread.group_builders[0].build_addrs.return_value
        meta.gvas_array = np.asarray([100, 200])
        meta.addr_array = np.asarray([10, 20])
        meta.size_array = np.asarray([16, 32])

        thread._handle_request([task])

        store.store.batch_copy.assert_called_once_with(meta.gvas_array, meta.addr_array, meta.size_array, 0)
        store.batch_write_finish.assert_called_once_with(["k0"], [0])

    def test_gva_save_failure_policy(self):
        for strict in (False, True):
            for copy_result, finish_result in ((-1, 0), (0, 1)):
                with self.subTest(strict=strict, copy_result=copy_result, finish_result=finish_result):
                    thread, store, save_finished, task = self._make_sending_thread(strict)
                    store.store.batch_copy.return_value = copy_result
                    store.batch_write_finish.return_value = [finish_result]

                    thread._handle_request([task])
                    self.assertEqual(thread._invalid_block_ids, {7} if strict else set())
                    self.assertTrue(save_finished.is_set())
                    self.assertEqual(thread.request_queue.unfinished_tasks, 0)
                    self.assertEqual(thread.get_and_clear_finished_requests(), {"r1"})
                    thread.raise_if_failed()
                    if copy_result:
                        store.batch_write_finish.assert_not_called()
                    else:
                        store.batch_write_finish.assert_called_once_with(["k0"], [0])
                    if copy_result:
                        save_finished.clear()
                        thread.add_stored_request("r1")
                        thread.request_queue.put([task])
                        thread._handle_request([task])
                        store.store.batch_copy.assert_called_once()
                        store.batch_write_finish.assert_not_called()
                        self.assertFalse(thread.write_results)
                        self.assertFalse(task.write_finish_keys)
                        self.assertTrue(save_finished.is_set())


class TestGVALayerReceivingTaskOwnership(unittest.TestCase):
    def _make_thread(self, external_slot_release_waiter=None, save_failure_checker=None):
        # Plain mock store: the layerwise threads are backend-agnostic.
        # `.store` is attached explicitly to pin batch_copy's return value.
        store = MagicMock()
        store.store = MagicMock(batch_copy=MagicMock(return_value=0))
        load_finished = [threading.Event(), threading.Event()]
        save_finished = [threading.Event(), threading.Event()]
        sync_events = [MagicMock(), MagicMock()]
        builder = MagicMock()
        builder.build_addrs.return_value = LayerBatchReqMeta(
            req_ids=["r1"],
            layer_id=1,
            is_last_chunks=[False],
            addr_array=np.asarray([10]),
            size_array=np.asarray([16]),
            gvas_array=np.asarray([100]),
        )
        thread = KVCacheStoreLayerRecvingThread(
            m_store=store,
            token_database=FakeTokenDatabase(),
            block_size=16,
            tp_rank=0,
            dcp_size=1,
            page_size_bytes=16,
            ready_event=threading.Event(),
            layer_load_finished_events=load_finished,
            layer_save_finished_events=save_finished,
            sync_save_events=sync_events,
            num_layers=2,
            group_builders=[builder],
            external_slot_release_waiter=external_slot_release_waiter,
            save_failure_checker=save_failure_checker,
        )
        return thread, load_finished, save_finished, sync_events

    def test_gva_load_failure_policy(self):
        for hybrid in (False, True):
            with self.subTest(hybrid=hybrid):
                thread, load_finished, _, _ = self._make_thread()
                thread.m_store.store.batch_copy.return_value = -1
                request = ReqMeta("r1", block_ids_by_group=[[7], [7]] if hybrid else [[7, 8]], block_hashes=[])
                task = LayerTransferTask(
                    layer_id=1,
                    block_ranges=[LayerBlockRange(request, 0, 2)],
                    shared_block_data=SharedBlockData(
                        block_ids_arr=np.asarray([7, 8]),
                        block_gvas_arr=np.asarray([100, 200]),
                        req_ids=["r1"],
                        is_last_chunks=[False],
                    ),
                )
                load_task = LayerLoadTask(wait_for_save_layers=(), transfer_tasks=[task], layer_id=1)
                thread.request_queue.put(load_task)

                thread._handle_request(load_task)
                self.assertEqual(thread._invalid_block_ids, set() if hybrid else {7, 8})
                self.assertEqual(thread.get_and_clear_failed_requests(), {"r1"} if hybrid else set())
                self.assertTrue(load_finished[1].is_set())
                self.assertFalse(request.can_save)
                self.assertEqual(thread.request_queue.unfinished_tasks, 0)
                thread.raise_if_failed()

    def test_range_load_submits_complete_segments_and_tracks_failed_blocks(self):
        thread, _, _, _ = self._make_thread()
        thread.m_store.batch_copy_get.return_value = [25, -1]
        meta = LayerRangeReqMeta(
            req_ids=["r1"],
            layer_id=0,
            block_ids=[1, 2],
            keys=["k0", "k1"],
            all_buffers=[[100], [200]],
            all_sizes=[[25], [5]],
            all_offsets=[[1000], [2000]],
        )
        shared = SharedBlockData(
            block_ids_arr=np.asarray([1, 2]), block_gvas_arr=None, req_ids=["r1"], is_last_chunks=[False]
        )

        with self.assertLogs("vllm", level="ERROR") as logs:
            thread._handle_range_request(meta, shared)
        self.assertIn("('k1', -1)", logs.output[0])

        thread.m_store.batch_copy_get.assert_called_once_with(
            ["k0", "k1"], [[100], [200]], [[25], [5]], [[1000], [2000]]
        )
        self.assertEqual(thread._invalid_block_ids, {2})
        self.assertEqual(thread._active_load_indices, {0})

    def test_handle_request_does_not_clear_worker_owned_tasks(self):
        thread, _, _, _ = self._make_thread()
        meta = thread.group_builders[0].build_addrs.return_value
        meta.gvas_array = np.asarray([100, 200])
        meta.addr_array = np.asarray([10, 20])
        meta.size_array = np.asarray([16, 32])
        task = LayerTransferTask(
            layer_id=1,
            block_ranges=[],
            shared_block_data=SharedBlockData(
                block_ids_arr=np.asarray([0]),
                block_gvas_arr=np.asarray([100]),
                req_ids=["r1"],
                is_last_chunks=[False],
            ),
        )
        transfer_tasks = [task]
        load_task = LayerLoadTask(
            wait_for_save_layers=(),
            transfer_tasks=transfer_tasks,
            layer_id=1,
        )
        thread.request_queue.put(load_task)

        thread._handle_request(load_task)

        self.assertEqual(transfer_tasks, [task])
        thread.m_store.store.batch_copy.assert_called_once_with(meta.gvas_array, meta.addr_array, meta.size_array, 1)

    def test_empty_reuse_gate_waits_for_non_saving_rank_compute(self):
        thread, load_finished, save_finished, sync_events = self._make_thread()
        save_finished[0].set()
        load_task = LayerLoadTask(
            wait_for_save_layers=(0,),
            transfer_tasks=[],
            layer_id=1,
        )
        thread.request_queue.put(load_task)

        thread._handle_request(load_task)

        sync_events[0].synchronize.assert_called_once_with()
        self.assertTrue(save_finished[0].is_set())
        self.assertTrue(load_finished[1].is_set())

    def test_source_save_failure_stops_receiver_wait(self):
        save_failure_checker = MagicMock(side_effect=RuntimeError("save thread failed"))
        thread, _, save_finished, _ = self._make_thread(save_failure_checker=save_failure_checker)
        save_finished[0] = MagicMock()
        save_finished[0].wait.return_value = False
        load_task = LayerLoadTask(
            wait_for_save_layers=(0,),
            transfer_tasks=[],
            layer_id=1,
        )

        thread.request_queue.put(load_task)
        with self.assertRaisesRegex(RuntimeError, "save thread failed"):
            thread._handle_request(load_task)

        save_failure_checker.assert_called_once_with()

    def test_h2d_waits_for_source_save_then_target_layer_reuse(self):
        call_order: list[tuple[str, int]] = []
        thread, _, save_finished, sync_events = self._make_thread(
            external_slot_release_waiter=lambda layer_id: call_order.append(("reuse", layer_id))
        )
        save_finished[0].set()
        sync_events[0].synchronize.side_effect = lambda: call_order.append(("save", 0))

        def record_h2d(*_args) -> int:
            call_order.append(("h2d", 1))
            return 0

        thread.m_store.store.batch_copy.side_effect = record_h2d
        task = LayerTransferTask(
            layer_id=1,
            block_ranges=[],
            shared_block_data=SharedBlockData(
                block_ids_arr=np.asarray([0]),
                block_gvas_arr=np.asarray([100]),
                req_ids=["r1"],
                is_last_chunks=[False],
            ),
        )
        load_task = LayerLoadTask(wait_for_save_layers=(0,), transfer_tasks=[task], layer_id=1)
        thread.request_queue.put(load_task)

        thread._handle_request(load_task)

        self.assertEqual(call_order, [("save", 0), ("reuse", 0), ("reuse", 1), ("h2d", 1)])

    def test_empty_load_waits_for_target_layer_reuse_before_finish(self):
        load_finished_observed: list[bool] = []
        thread = None

        def wait_for_reuse(layer_id):
            assert thread is not None
            load_finished_observed.append(thread.layer_load_finished_events[layer_id].is_set())

        thread, load_finished, _, _ = self._make_thread(external_slot_release_waiter=wait_for_reuse)
        load_task = LayerLoadTask(wait_for_save_layers=(), transfer_tasks=[], layer_id=1)
        thread.request_queue.put(load_task)

        thread._handle_request(load_task)

        self.assertEqual(load_finished_observed, [False])
        self.assertTrue(load_finished[1].is_set())


class TestKVCacheStoreSendingThread(unittest.TestCase):
    def _make_thread(
        self,
        exists_result=None,
        kv_role="kv_producer",
        enable_kv_event=False,
        block_size=16,
        sharded_mamba_group_ids=None,
    ):
        store = FakeStore(exists_result or [0, 0, 0, 0])
        db = FakeTokenDatabase(block_size=block_size)
        t = KVCacheStoreSendingThread(
            m_store=store,
            token_database=db,
            block_size=block_size,
            tp_rank=0,
            dcp_size=1,
            put_step=1,
            kv_role=kv_role,
            ready_event=threading.Event(),
            group_uses_align_state=[False],
            enable_kv_event=enable_kv_event,
            sharded_mamba_group_ids=sharded_mamba_group_ids,
        )
        return t, store

    def test_c8_indexer_put_waits_for_a_complete_prefill_block(self):
        sender, store = self._make_thread(block_size=128, kv_role="kv_both")
        sender.token_database.set_group_buffers({0: [4096, 32768]}, {0: [16384, 512]})
        store.exists = MagicMock(
            side_effect=lambda keys: [int(any(key in put[0] for put in store.put_calls)) for key in keys]
        )
        tracker = RequestTracker(req_id="r1", token_len=1, allocated_block_ids_by_group=[[1, 2]], num_prompt_tokens=257)
        hashes = [b"first-page", b"second-page"]
        meta = ReqMeta.from_request_tracker(tracker, 128, block_hashes=hashes, discard_partial_chunks=True)
        self.assertIsNone(meta)
        self.assertEqual(store.put_calls, [])

        tracker.token_len = 129
        meta = ReqMeta.from_request_tracker(tracker, 128, block_hashes=hashes, discard_partial_chunks=True)
        assert meta is not None
        self.assertTrue(sender._handle_stored_request(meta))
        ((keys, _, sizes),) = store.put_calls
        self.assertEqual(len(keys), 1)
        self.assertEqual(sizes, [[16384, 512]])

    def test_put_uses_only_locally_projected_groups(self):
        thread, store = self._make_thread([0])
        thread.token_database = make_projected_database()
        thread.block_size = [16, 16]
        store.exists = MagicMock(return_value=[0])
        request = make_projected_request(1)
        thread.add_stored_request(request)
        thread.request_queue.put(request)

        thread._handle_request(request)

        store.exists.assert_called_once()
        keys, addrs, sizes = store.put_calls[0]
        self.assertEqual((len(keys), addrs, sizes), (1, [[1016]], [[16]]))

    def test_save_keeps_checks_for_align_state_slots(self):
        thread, store = self._make_thread()
        thread.group_uses_align_state = [True]
        store.exists = MagicMock(
            side_effect=lambda keys: [int(any(key in call[0] for call in store.put_calls)) for key in keys]
        )
        for token_len, saved_tokens, block_ids in ((32, 0, [0, 2]), (48, 32, [1, 2, 3])):
            request = ReqMeta(
                req_id="r1",
                token_len_chunk=token_len,
                save_start_token=saved_tokens,
                block_ids=block_ids,
                block_hashes=["h0", "h1", "h2"][: token_len // 16],
            )
            thread.add_stored_request(request)
            thread.request_queue.put(request)
            thread._handle_request(request)

            self.assertEqual(thread.get_saved_offset("r1"), token_len)

        self.assertEqual(
            [[key.rsplit("@", 1)[1] for key in call[0]] for call in store.put_calls],
            [["h1"], ["h0", "h2"]],
        )

    def test_pcp_head_shards_save_every_checkpoint(self):
        hashes = [f"h{i}" for i in range(4)]
        for pcp_rank in range(2):
            thread, store = self._make_thread(sharded_mamba_group_ids={0})
            thread.pcp_rank, thread.pcp_size = pcp_rank, 2
            thread.group_uses_align_state = [True]
            req = ReqMeta(req_id="r1", token_len_chunk=64, block_ids=[1, 2, 3, 4], block_hashes=hashes)
            thread.add_stored_request(req)
            thread.request_queue.put(req)
            thread._handle_request(req)
            keys = [key for call in store.put_calls for key in call[0]]
            self.assertEqual([key.rsplit("@", 1)[1] for key in keys], hashes)

    def test_write_shards_cover_filtered_blocks_once(self):
        hashes = [f"h{i}" for i in range(8)]
        for pcp_size in (1, 2, 4):
            for dcp_size, aligned, put_step in ((1, False, 1), (1, False, 2), (2, False, 2), (1, True, 2)):
                with self.subTest(pcp_size=pcp_size, dcp_size=dcp_size, aligned=aligned, put_step=put_step):
                    tp_replicas = put_step if dcp_size == 1 and not aligned else 1
                    # Under DCP with replicated KV (put_step == tp_size, MLA),
                    # ownership rotates across the tp*pcp/dcp replica groups;
                    # walk both TP ranks so the union covers every group.
                    tp_ranks = range(2) if dcp_size > 1 else range(tp_replicas)
                    saved = []
                    for pcp_rank in range(pcp_size):
                        for tp_rank in tp_ranks:
                            thread, store = self._make_thread([0] * 8)
                            thread.pcp_rank, thread.pcp_size = pcp_rank, pcp_size
                            thread.tp_rank, thread.put_step = tp_rank, put_step
                            thread.dcp_size = dcp_size
                            thread.group_uses_align_state = [aligned]
                            if dcp_size > 1:
                                thread.tp_size = 2
                                # Keys embed the rank's own dcp shard id; mirror
                                # production metadata (dcp_rank = idx % dcp).
                                thread.token_database.metadata[0].dcp_rank = (tp_rank * pcp_size + pcp_rank) % dcp_size
                            req = ReqMeta(
                                req_id="r1",
                                token_len_chunk=128,
                                block_ids=list(range(1, 9)),
                                block_hashes=hashes,
                                load_spec=LoadSpec(vllm_cached_tokens=0, kvpool_cached_tokens=32, can_load=True),
                            )
                            thread.add_stored_request(req)
                            thread.request_queue.put(req)
                            thread._handle_request(req)
                            keys = [key for call in store.put_calls for key in call[0]]
                            if dcp_size > 1:
                                groups = 2 * pcp_size // dcp_size
                                my_group = (tp_rank * pcp_size + pcp_rank) // dcp_size
                                # Ownership keys on the absolute block index;
                                # the filtered prefix (kvpool_cached_tokens=32)
                                # does not shift it.
                                expected = [hashes[i] for i in range(2, 8) if i % groups == my_group]
                                # Each duty-group member publishes only its own
                                # @dcp shard of the chunks its group owns.
                                self.assertTrue(
                                    all(f"@dcp:{(tp_rank * pcp_size + pcp_rank) % dcp_size}" in key for key in keys)
                                )
                            else:
                                expected = [
                                    hashes[i]
                                    for i in range(2, 8)
                                    if i % (pcp_size * tp_replicas) == pcp_rank * tp_replicas + tp_rank
                                ]
                            self.assertEqual([key.rsplit("@", 1)[1] for key in keys], expected)
                            self.assertIn("r1", thread.finished_requests)
                            saved.extend(keys)
                    if dcp_size > 1:
                        # Each chunk is owned by exactly one group; its members
                        # write disjoint shard keys that together cover every
                        # dcp shard of every chunk.
                        self.assertEqual(len(saved), 6 * dcp_size)
                        self.assertEqual(len(set(saved)), 6 * dcp_size)
                    else:
                        self.assertEqual(len(saved), 6)
                        self.assertEqual(len(set(saved)), 6)

    def test_write_shards_divergent_save_frontiers_cover_once(self):
        # Regression for the review finding on candidate_index: when one
        # rank's store step fails, its _saved_offsets frontier lags its
        # peers'. Ownership keyed on a post-filter candidate counter would
        # then shift by the frontier gap and could leave a new block's @dcp
        # shard unwritten. Ownership keyed on the absolute block index is
        # frontier-invariant, so the duty groups still cover every block.
        #
        # TP2/PCP2/DCP2, MLA (put_step == tp_size): G = 2 groups,
        # group = (tp_rank * pcp_size + pcp_rank) // dcp_size.
        # Group 0 (tp0/pcp0) lags one block behind group 1 (tp1/pcp0).
        hashes = [f"h{i}" for i in range(8)]
        frontiers = {(0, 0): 16, (1, 0): 32}  # (tp_rank, pcp_rank) -> saved offset
        saved: list[str] = []
        for (tp_rank, pcp_rank), frontier in frontiers.items():
            thread, store = self._make_thread([0] * 8)
            thread.tp_rank, thread.tp_size = tp_rank, 2
            thread.pcp_rank, thread.pcp_size = pcp_rank, 2
            thread.dcp_size = 2
            thread.put_step = 2  # MLA: all TP ranks hold identical KV
            thread.group_uses_align_state = [False]
            thread.token_database.metadata[0].dcp_rank = (tp_rank * 2 + pcp_rank) % 2
            thread._saved_offsets["r1"] = frontier
            req = ReqMeta(
                req_id="r1",
                token_len_chunk=128,
                block_ids=list(range(1, 9)),
                block_hashes=hashes,
            )
            thread.add_stored_request(req)
            thread.request_queue.put(req)
            thread._handle_request(req)
            keys = [key for call in store.put_calls for key in call[0]]
            group = (tp_rank * 2 + pcp_rank) // 2
            # Each rank writes exactly the blocks its group owns (block index
            # % 2 == group) above its own frontier, under its own @dcp shard.
            expected = [hashes[i] for i in range(frontier // 16, 8) if i % 2 == group]
            self.assertEqual([key.rsplit("@", 1)[1] for key in keys], expected)
            saved.extend(keys)
        # Under a post-filter candidate counter the one-block frontier gap
        # would shift ownership parity: blocks 2/4/6 would have no writer.
        self.assertEqual(
            sorted(key.rsplit("@", 1)[1] for key in saved),
            ["h2", "h3", "h4", "h5", "h6", "h7"],
        )

    def test_dcp_pcp_stacked_group_rotation_writes_each_shard_once(self):
        # TP2/PCP4/DCP4 (dcp == pcp, MLA): two replica groups (TP0 column /
        # TP1 column). Block ownership rotates across groups; the duty
        # group's members each write their own @dcp shard, so every shard key
        # has exactly one writer and together they cover all dcp shards.
        hashes = [f"h{i}" for i in range(4)]
        tp_size, pcp_size, dcp_size = 2, 4, 4
        groups = tp_size * pcp_size // dcp_size
        keys_per_rank: dict[tuple[int, int], list[str]] = {}
        for tp_rank in range(tp_size):
            for pcp_rank in range(pcp_size):
                thread, store = self._make_thread([0] * 4)
                thread.tp_rank, thread.tp_size = tp_rank, tp_size
                thread.pcp_rank, thread.pcp_size = pcp_rank, pcp_size
                thread.dcp_size = dcp_size
                thread.put_step = tp_size  # MLA: all TP ranks hold identical KV
                thread.token_database.metadata[0].dcp_rank = (tp_rank * pcp_size + pcp_rank) % dcp_size
                req = ReqMeta(
                    req_id="r1",
                    token_len_chunk=64,
                    block_ids=list(range(1, 5)),
                    block_hashes=hashes,
                )
                thread.add_stored_request(req)
                thread.request_queue.put(req)
                thread._handle_request(req)
                keys_per_rank[(tp_rank, pcp_rank)] = [key for call in store.put_calls for key in call[0]]
        for (tp_rank, pcp_rank), keys in keys_per_rank.items():
            my_group = (tp_rank * pcp_size + pcp_rank) // dcp_size
            dcp_rank = (tp_rank * pcp_size + pcp_rank) % dcp_size
            expected = {hash_val for idx, hash_val in enumerate(hashes) if idx % groups == my_group}
            self.assertEqual({key.rsplit("@", 1)[1] for key in keys}, expected)
            self.assertTrue(all(f"@dcp:{dcp_rank}" in key for key in keys))
        all_keys = [key for keys in keys_per_rank.values() for key in keys]
        # Exactly one writer per shard key (no duplicate writes, no race).
        self.assertEqual(len(all_keys), len(set(all_keys)))
        # The union covers every @dcp shard of every chunk (lookup needs all).
        for hash_val in hashes:
            for dcp_rank in range(dcp_size):
                self.assertTrue(any(key.endswith(f"@{hash_val}") and f"@dcp:{dcp_rank}" in key for key in all_keys))

    def test_dcp_write_layout_matrix(self):
        # (tp_size, pcp_size, dcp_size, put_step) -> expected group count.
        # G = tp*pcp/dcp for replicated KV; G = 1 collapses to full write.
        cases = [
            (2, 4, 4, 2, 2),  # DCP == PCP: TP columns rotate
            (2, 4, 8, 2, 1),  # DCP == PCP*TP: single group, unique shards
            (8, 1, 4, 8, 2),  # pure DCP, dcp < tp: two groups rotate
            (8, 1, 8, 8, 1),  # pure DCP, dcp == tp: no replicas
            (1, 4, 4, 1, 1),  # TP1: one rank per shard already
            (4, 2, 4, 2, 1),  # multi-head (put_step < tp): full write
        ]
        for tp_size, pcp_size, dcp_size, put_step, expected_groups in cases:
            with self.subTest(tp=tp_size, pcp=pcp_size, dcp=dcp_size, put_step=put_step):
                for tp_rank in range(tp_size):
                    for pcp_rank in range(pcp_size):
                        shard_rank, shard_size, factor = dcp_write_layout(
                            tp_rank, tp_size, pcp_rank, pcp_size, dcp_size, put_step
                        )
                        if put_step == tp_size:
                            self.assertEqual(shard_rank, (tp_rank * pcp_size + pcp_rank) // dcp_size)
                        else:
                            self.assertEqual(shard_rank, 0)
                        self.assertEqual(shard_size, expected_groups)
                        self.assertEqual(factor, expected_groups)
        # Align-state stays full-write until the model owner confirms rotation.
        self.assertEqual(dcp_write_layout(0, 2, 0, 4, 4, 2, align_state=True), (0, 1, 1))

    def test_handle_request_save_decisions(self):
        cases = [
            ([1, 0, 1, 0], "kv_producer", True, 1, 2),
            ([1, 1], "kv_producer", True, 0, 0),
            ([0], "kv_producer", False, 0, 0),
            ([0], "kv_consumer", True, 1, 1),
        ]
        for exists, role, tracked, put_count, key_count in cases:
            with self.subTest(exists=exists, role=role, tracked=tracked):
                t, store = self._make_thread(exists, kv_role=role)
                req = ReqMeta(
                    req_id="r1",
                    token_len_chunk=16 * len(exists),
                    block_ids=list(range(1, len(exists) + 1)),
                    block_hashes=[f"h{i}" for i in range(len(exists))],
                    current_event=None,
                )
                if tracked:
                    t.add_stored_request(req)
                t.request_queue.put(req)
                t._handle_request(req)
                self.assertEqual(len(store.put_calls), put_count)
                if put_count:
                    self.assertEqual(len(store.put_calls[0][0]), key_count)

    def test_handle_request_puts_all_keys_without_exists_check(self):
        t, store = self._make_thread([1, 1])
        store.requires_exists_before_put = False
        store.exists = MagicMock(side_effect=AssertionError("exists should not be called"))
        req = ReqMeta(
            req_id="r1",
            token_len_chunk=32,
            block_ids=[1, 2],
            block_hashes=[b"h0", b"h1"],  # type: ignore[arg-type]
            current_event=None,
        )
        t.add_stored_request(req)
        t.request_queue.put(req)

        t._handle_request(req)

        keys, _, _ = store.put_calls[0]
        self.assertEqual(len(keys), 2)
        self.assertEqual(store.put_session_ids[0], ["r1", "r1"])
        store.exists.assert_not_called()

    def test_handle_request_uses_session_id_for_affinity(self):
        t, store = self._make_thread([1, 1])
        store.requires_exists_before_put = False
        store.exists = MagicMock(side_effect=AssertionError("exists should not be called"))
        req = ReqMeta(
            req_id="turn-2",
            session_id="conversation-A",
            token_len_chunk=32,
            block_ids=[1, 2],
            block_hashes=[b"h0", b"h1"],  # type: ignore[arg-type]
            current_event=None,
        )
        t.add_stored_request(req)
        t.request_queue.put(req)

        t._handle_request(req)

        self.assertEqual(store.put_session_ids[0], ["conversation-A", "conversation-A"])

    def test_handle_request_keeps_exists_check_for_kv_events(self):
        t, store = self._make_thread([1, 0], enable_kv_event=True)
        store.requires_exists_before_put = False
        store.exists = MagicMock(return_value=[1, 0])
        req = ReqMeta(
            req_id="r1",
            token_len_chunk=32,
            block_ids=[1, 2],
            block_hashes=[b"h0", b"h1"],  # type: ignore[arg-type]
            current_event=None,
            token_ids=list(range(32)),
            original_block_size=16,
        )
        t.add_stored_request(req)
        t.request_queue.put(req)

        t._handle_request(req)

        keys, _, _ = store.put_calls[0]
        self.assertEqual(len(keys), 1)
        # Uncompressed groups report only the block this put stored.
        events = t.get_kv_events()
        self.assertEqual([event.block_hashes for event in events], [[maybe_convert_block_hash(b"h1")]])
        self.assertEqual([event.parent_block_hash for event in events], [maybe_convert_block_hash(b"h0")])
        self.assertEqual([event.token_ids for event in events], [list(range(16, 32))])
        self.assertEqual(events[0].block_size, 16)
        store.exists.assert_called_once()

    def test_missing_descriptors_publish_prepared_grains_after_batch_success(self):
        for put_result in (None, [True, False]):
            with self.subTest(put_result=put_result):
                thread, store = self._make_thread([0, 0, 0], enable_kv_event=True)
                request = ReqMeta(
                    req_id="descriptor-filter",
                    token_len_chunk=48,
                    block_ids=[1, 2, 3],
                    block_hashes=[b"h0", b"h1", b"h2"],
                    token_ids=list(range(48)),
                    original_block_size=16,
                )
                thread.add_stored_request(request)
                thread.request_queue.put(request)
                original_put = store.put

                def put(keys, addrs, sizes, session_ids=None, original_put=original_put, put_result=put_result):
                    original_put(keys, addrs, sizes)
                    return put_result

                store.put = put
                with patch.object(
                    thread, "_prepare_value", side_effect=[([], [], None), ([1], [16], None), ([2], [16], None)]
                ):
                    thread._handle_request(request)
                self.assertEqual(len(store.put_calls[0][0]), 2)
                expected = [b"h1", b"h2"] if put_result is None else [b"h1"]
                self.assertEqual(
                    [e.block_hashes for e in thread.get_kv_events()], [[maybe_convert_block_hash(h)] for h in expected]
                )

    def test_handle_request_with_kv_event(self):
        t, store = self._make_thread([0], enable_kv_event=True)
        req = ReqMeta(
            req_id="r1",
            token_len_chunk=16,
            block_ids=[1],
            block_hashes=[b"h0"],  # type: ignore[arg-type]
            current_event=None,
            token_ids=list(range(16)),
            original_block_size=16,
        )
        t.add_stored_request(req)
        t.request_queue.put(req)
        t._handle_request(req)
        events = t.get_kv_events()
        self.assertEqual(len(events), 1)

    def test_lookup_hits_do_not_publish_cpu_events(self):
        t, store = self._make_thread([1, 1], enable_kv_event=True)
        req = ReqMeta(
            req_id="r1",
            token_len_chunk=32,
            block_ids=[1, 2],
            block_hashes=[b"h0", b"h1"],  # type: ignore[arg-type]
            token_ids=list(range(32)),
            original_block_size=16,
        )
        t.add_stored_request(req)
        t.request_queue.put(req)
        t._handle_request(req)
        self.assertEqual(store.put_calls, [])
        self.assertEqual(t.get_kv_events(), [])

    def test_cpu_events_follow_tp_shard_and_keep_global_parent(self):
        t, store = self._make_thread([0, 0], enable_kv_event=True, block_size=128)
        t.put_step = 2
        t.tp_rank = 0
        req = ReqMeta(
            req_id="r1",
            token_len_chunk=512,
            block_ids=list(range(1, 5)),
            block_hashes=[b"h0", b"h1", b"h2", b"h3"],  # type: ignore[arg-type]
            token_ids=list(range(512)),
            original_block_size=128,
        )
        t.add_stored_request(req)
        t.request_queue.put(req)
        t._handle_request(req)
        events = t.get_kv_events()
        self.assertEqual(
            [event.block_hashes for event in events],
            [[maybe_convert_block_hash(b"h0")], [maybe_convert_block_hash(b"h2")]],
        )
        self.assertEqual([event.parent_block_hash for event in events], [None, maybe_convert_block_hash(b"h1")])
        self.assertEqual(
            [event.token_ids for event in events],
            [list(range(128)), list(range(256, 384))],
        )
        self.assertEqual(len(store.put_calls), 1)

    def test_cpu_events_cover_blocks_owned_by_each_tp_rank(self):
        for dcp_size, align_state in ((2, False), (1, True)):
            with self.subTest(dcp_size=dcp_size, align_state=align_state):
                t, store = self._make_thread([0, 0, 0, 0], enable_kv_event=True, block_size=128)
                t.put_step = 2
                t.dcp_size = dcp_size
                t.group_uses_align_state = [align_state]
                req = ReqMeta(
                    req_id="r1",
                    token_len_chunk=512,
                    block_ids=list(range(1, 5)),
                    block_hashes=[b"h0", b"h1", b"h2", b"h3"],  # type: ignore[arg-type]
                    token_ids=list(range(512)),
                    original_block_size=128,
                )
                t.add_stored_request(req)
                t.request_queue.put(req)
                t._handle_request(req)
                events = t.get_kv_events()
                self.assertEqual(
                    [event.block_hashes for event in events],
                    [[maybe_convert_block_hash(block_hash)] for block_hash in (b"h0", b"h1", b"h2", b"h3")],
                )
                self.assertEqual(len(store.put_calls), 1)

    def test_cpu_events_not_published_when_put_fails(self):
        t, store = self._make_thread([0], enable_kv_event=True)
        store.put = MagicMock(side_effect=RuntimeError("store unavailable"))
        req = ReqMeta(
            req_id="r1",
            token_len_chunk=16,
            block_ids=[1],
            block_hashes=[b"h0"],  # type: ignore[arg-type]
            token_ids=list(range(16)),
            original_block_size=16,
        )
        t.add_stored_request(req)
        t.request_queue.put(req)
        t._handle_request(req)
        events = t.get_kv_events()
        self.assertEqual(events, [])

    def test_partial_put_publishes_successful_blocks(self):
        t, store = self._make_thread([0, 0], enable_kv_event=True)
        store.put = MagicMock(return_value=[True, False])
        req = ReqMeta(
            req_id="r1",
            token_len_chunk=32,
            block_ids=[1, 2],
            block_hashes=[b"h0", b"h1"],  # type: ignore[arg-type]
            token_ids=list(range(32)),
            original_block_size=16,
        )
        t.add_stored_request(req)
        t.request_queue.put(req)
        with self.assertLogs("vllm", level="ERROR"):
            t._handle_request(req)
        events = t.get_kv_events()
        self.assertEqual([event.block_hashes for event in events], [[maybe_convert_block_hash(b"h0")]])
        self.assertEqual(events[0].token_ids, list(range(16)))
        self.assertIsNone(events[0].parent_block_hash)

    def test_partial_pp_put_publishes_only_complete_logical_blocks(self):
        for results, expected_indices in (
            ([True, True, True, False], [0]),
            ([False, True, True, True], [1]),
            ([True, False, False, True], []),
            ([False, False, False, False], []),
            ([True], []),
        ):
            with self.subTest(results=results):
                thread, store = self._make_thread([0, 0], enable_kv_event=True)
                thread.kv_role = "kv_consumer"
                thread._decode_adaptor_prefill_pp = MagicMock(
                    return_value=(["a/0", "a/1", "b/0", "b/1"], [[1]] * 4, [[16]] * 4)
                )
                store.put = MagicMock(return_value=results)
                request = ReqMeta(
                    req_id="partial-pp",
                    token_len_chunk=32,
                    block_ids=[1, 2],
                    block_hashes=[b"h0", b"h1"],
                    token_ids=list(range(32)),
                    original_block_size=16,
                )
                thread.add_stored_request(request)
                with self.assertLogs("vllm", level="ERROR"):
                    self.assertFalse(thread._handle_stored_request(request))
                events = thread.get_kv_events()
                self.assertEqual(
                    [event.block_hashes for event in events],
                    [[maybe_convert_block_hash(request.block_hashes[index])] for index in expected_indices],
                )
                self.assertEqual(
                    [event.token_ids for event in events],
                    [list(range(index * 16, (index + 1) * 16)) for index in expected_indices],
                )
                self.assertEqual(
                    [event.parent_block_hash for event in events],
                    [maybe_convert_block_hash(b"h0") if index else None for index in expected_indices],
                )

    def test_cpu_events_skip_empty_or_partial_grains(self):
        t, _ = self._make_thread(enable_kv_event=True, block_size=128)
        req = ReqMeta(
            req_id="r1",
            token_len_chunk=128,
            block_ids=[0],
            block_hashes=[b"h0"],  # type: ignore[arg-type]
            token_ids=list(range(128)),
            original_block_size=128,
        )
        t.add_stored_request(req)
        for stored_ranges in ([], [(1, 128)], [(0, 64)]):
            with self.subTest(stored_ranges=stored_ranges):
                self.assertEqual(t._build_cpu_stored_events(req, 0, 128, stored_ranges), [])

    def test_cpu_events_block_size_matches_token_span(self):
        for block_size in (32, 64, 128):
            with self.subTest(block_size=block_size):
                t, _ = self._make_thread(enable_kv_event=True, block_size=block_size)
                req = ReqMeta(
                    req_id="r1",
                    token_len_chunk=block_size,
                    block_ids=[0],
                    block_hashes=[b"h0"],  # type: ignore[arg-type]
                    token_ids=list(range(block_size)),
                    original_block_size=16,
                )
                t.add_stored_request(req)
                events = t._build_cpu_stored_events(req, 0, block_size, [(0, block_size)])
                self.assertEqual(len(events), 1)
                self.assertEqual(events[0].block_size, block_size)
                self.assertEqual(events[0].token_ids, list(range(block_size)))
                self.assertEqual(events[0].block_hashes, [maybe_convert_block_hash(b"h0")])
                self.assertEqual(events[0].group_idx, 0)
                other_group = t._build_cpu_stored_events(req, 1, block_size, [(0, block_size)])
                self.assertEqual(other_group[0].group_idx, 1)

    def test_store_job_lifecycle(self):
        t, _ = self._make_thread()
        first = ReqMeta("r1", store_job_id=1)
        second = ReqMeta("r1", store_job_id=2)
        t.add_stored_request(first)
        t.add_stored_request(second)
        self.assertEqual(t.stored_requests["r1"], {1, 2})
        self.assertEqual(t.finish_store_job(first), 1)
        self.assertEqual(t.stored_requests["r1"], {2})
        self.assertIsNone(t.finish_store_job(ReqMeta("missing", store_job_id=3)))
        t.delete_finished_stored_request("nonexistent")
        t.delete_finished_stored_request("r1")
        self.assertNotIn("r1", t.stored_requests)

    def test_failed_store_retries_suffix_and_events(self):
        t, store = self._make_thread([0, 0], enable_kv_event=True)
        t.num_hash_lookahead_tokens = 1
        store.put = MagicMock(return_value=False)
        first = ReqMeta(
            req_id="r1",
            token_len_chunk=16,
            save_start_token=0,
            block_ids=[1],
            block_hashes=[b"h0"],  # type: ignore[arg-type]
            token_ids=list(range(17)),
            original_block_size=16,
            store_job_id=1,
        )
        t.add_stored_request(first)
        t.request_queue.put(first)
        t._handle_request(first)

        self.assertEqual(t.get_saved_offset("r1"), 0)
        self.assertEqual(t.get_kv_events(), [])

        store.put = MagicMock(return_value=True)
        second = ReqMeta(
            req_id="r1",
            token_len_chunk=32,
            save_start_token=16,
            block_ids=[1, 2],
            block_hashes=[b"h0", b"h1"],  # type: ignore[arg-type]
            token_ids=list(range(16, 33)),
            original_block_size=16,
            store_job_id=2,
        )
        t.add_stored_request(second)
        t.request_queue.put(second)
        t._handle_request(second)

        self.assertEqual(t.get_saved_offset("r1"), 32)
        events = t.get_kv_events()
        self.assertEqual(
            [event.token_ids for event in events],
            [list(range(16)), list(range(16, 32))],
        )
        self.assertEqual([event.lookahead_token_ids for event in events], [[[16]], [[32]]])

    def test_stale_store_job_cannot_mutate_reused_request_id(self):
        t, store = self._make_thread([0])
        stale = ReqMeta(
            req_id="reused",
            token_len_chunk=16,
            block_ids=[1],
            block_hashes=[b"old"],  # type: ignore[arg-type]
            event_id=uuid4().int,
            store_job_id=1,
        )
        t.add_stored_request(stale)
        t.delete_finished_stored_request("reused")
        fresh = ReqMeta(
            req_id="reused",
            token_len_chunk=16,
            block_ids=[1],
            block_hashes=[b"new"],  # type: ignore[arg-type]
            event_id=uuid4().int,
            store_job_id=2,
        )
        t.add_stored_request(fresh)

        t.request_queue.put(stale)
        t._handle_request(stale)

        self.assertEqual(store.put_calls, [])
        self.assertEqual(t.stored_requests["reused"], {2})
        self.assertEqual(t.get_saved_offset("reused"), 0)
        self.assertEqual(t.get_completed_events(), {stale.event_id: 1})

    def test_consumer_prefill_pp_lookup_requires_every_partition(self):
        t, _ = self._make_thread([1, 0, 1, 1], kv_role="kv_consumer")
        t.token_database.partitions = [1, 1]

        self.assertEqual(
            t.lookup_store_keys(
                [
                    "model@pp_rank:0@block0",
                    "model@pp_rank:0@block1",
                ]
            ),
            [False, True],
        )

    def test_unexpected_dispatch_error_releases_pinned_job(self):
        t, _ = self._make_thread([0])
        first = ReqMeta("r1", event_id=uuid4().int, store_job_id=7)
        second = ReqMeta("r2", event_id=uuid4().int, store_job_id=8)
        save_batch = t.add_save_batch([first, second])

        t._handle_request = MagicMock(side_effect=RuntimeError("dispatch failed"))
        t.run()

        self.assertIsInstance(t._fatal_error, RuntimeError)
        self.assertEqual(t.request_queue.unfinished_tasks, 0)
        self.assertFalse(t.is_stored_request("r1"))
        self.assertFalse(t.is_stored_request("r2"))
        self.assertEqual(t.get_completed_events(), {first.event_id: 1, second.event_id: 1})
        self.assertTrue(save_batch.done.is_set())

    def test_dispatch_cleanup_does_not_acknowledge_request_twice(self):
        t, _ = self._make_thread([0])
        event_id = uuid4().int
        req = ReqMeta("r1", event_id=event_id, store_job_id=7)
        t.add_stored_request(req)
        t.request_queue.put(req)
        self.assertIs(t.request_queue.get_nowait(), req)
        self.assertEqual(t.finish_store_job(req), 0)
        t.completed_events[event_id] = 1
        t.request_queue.task_done()

        t._handle_request_exception(req)

        self.assertEqual(t.request_queue.unfinished_tasks, 0)
        self.assertFalse(t.is_stored_request("r1"))
        self.assertEqual(t.get_completed_events(), {event_id: 1})

    def test_dispatch_cleanup_keeps_queued_acknowledgements_after_current_was_done(self):
        t, _ = self._make_thread([0])
        current_event_id = uuid4().int
        queued_event_id = uuid4().int
        current = ReqMeta("r1", event_id=current_event_id, store_job_id=7)
        queued = ReqMeta("r2", event_id=queued_event_id, store_job_id=8)
        batch = t.add_save_batch([current, queued])
        self.assertIs(t.request_queue.get_nowait(), current)
        self.assertEqual(t.finish_store_job(current), 0)
        t.completed_events[current_event_id] = 1
        t.request_queue.task_done()
        acknowledge = t.request_queue.task_done

        def checked_acknowledge():
            self.assertGreater(t.request_queue.unfinished_tasks, t.request_queue.qsize())
            acknowledge()

        with (
            t._request_submit_lock,
            patch.object(t.request_queue, "task_done", side_effect=checked_acknowledge) as task_done,
        ):
            t._handle_request_exception(current)
        self.assertEqual(task_done.call_count, 2)
        self.assertEqual(t.request_queue.unfinished_tasks, 0)
        self.assertTrue(t.request_queue.empty())
        self.assertTrue(batch.done.is_set())
        self.assertFalse(t.is_stored_request("r2"))
        self.assertEqual(t.get_completed_events(), {current_event_id: 1, queued_event_id: 1})

    def test_add_save_batch_rejects_job_after_fatal_error(self):
        t, _ = self._make_thread([0])
        req = ReqMeta("r1", event_id=uuid4().int, store_job_id=7)
        t._fatal_error = RuntimeError("dispatch failed")

        with self.assertLogs("vllm", level="ERROR"):
            batch = t.add_save_batch([req])
        self.assertTrue(batch.done.is_set())
        self.assertEqual(t.get_completed_events(), {req.event_id: 1})
        self.assertEqual(t.get_saved_offset("r1"), 0)

        self.assertFalse(t.is_stored_request("r1"))
        self.assertTrue(t.request_queue.empty())
        self.assertEqual(t.request_queue.unfinished_tasks, 0)

    def test_add_request_logs_and_rejects_after_fatal_error(self):
        t, _ = self._make_thread()
        t._fatal_error = RuntimeError("dispatch failed")
        with self.assertLogs("vllm", level="ERROR"):
            t.add_request(ReqMeta("r1"))
        self.assertTrue(t.request_queue.empty())
        self.assertEqual(t.request_queue.unfinished_tasks, 0)

    def test_malformed_put_result_does_not_advance_or_publish(self):
        for result in ([], [True], [True, True, True]):
            with self.subTest(result=result):
                t, store = self._make_thread([0, 0], enable_kv_event=True)
                store.put = MagicMock(return_value=result)
                req = ReqMeta(
                    "r1",
                    token_len_chunk=32,
                    block_ids=[1, 2],
                    block_hashes=[b"h0", b"h1"],
                    token_ids=list(range(32)),
                    original_block_size=16,
                    event_id=uuid4().int,
                )
                t.add_stored_request(req)
                t.request_queue.put(req)
                with self.assertLogs("vllm", level="ERROR"):
                    t._handle_request(req)
                self.assertEqual(t.get_saved_offset("r1"), 0)
                self.assertEqual(t._retry_token_ids["r1"], (0, list(range(32))))
                self.assertFalse(t.is_stored_request("r1"))
                self.assertEqual(t.request_queue.unfinished_tasks, 0)
                self.assertEqual(t.get_completed_events(), {req.event_id: 1})
                self.assertEqual(t.kv_events, [])
                self.assertIsNone(t._fatal_error)

    def test_tp_mismatch_false_result_retains_retry_progress(self):
        t, _ = self._make_thread(enable_kv_event=True)
        t.worker = MagicMock(tp_mismatch=True)
        t.worker._store_kv_tp_mismatch.return_value = False
        req = ReqMeta("r1", token_len_chunk=16, token_ids=list(range(16)), event_id=uuid4().int)
        t.add_stored_request(req)
        t.request_queue.put(req)
        t._handle_request(req)
        self.assertEqual(t.get_saved_offset("r1"), 0)
        self.assertEqual(t._retry_token_ids["r1"], (0, list(range(16))))
        self.assertEqual(t.get_completed_events(), {req.event_id: 1})
        self.assertFalse(t.is_stored_request("r1"))
        self.assertEqual(t.request_queue.unfinished_tasks, 0)

    def _assert_save_skipped(self, backend, outcome, mode="regular"):
        backend.store = MagicMock()
        check = backend.store.batch_is_exist
        check.side_effect = [outcome]
        sender = KVCacheStoreSendingThread(backend, FakeTokenDatabase(), 16, tp_rank=0, enable_kv_event=True)
        if mode == "prefill_pp":
            sender.kv_role = "kv_consumer"
            sender.token_database.partitions = [1, 1]
        boundary = mode == "boundary"
        num_blocks = 1 if mode == "prefill_pp" else 2
        req = ReqMeta(
            "r-fail",
            token_len_chunk=0 if boundary else 16 * num_blocks,
            block_ids=[1, 2][:num_blocks],
            block_hashes=[b"h0", b"h1"][:num_blocks],  # type: ignore[arg-type]
            boundary_puts=[BoundaryPut(0, 1, 16), BoundaryPut(0, 2, 32)] if boundary else None,
            token_ids=None if boundary else list(range(16 * num_blocks)),
            original_block_size=16,
            current_event=MagicMock(),
            event_id=uuid4().int,
        )
        sender.add_stored_request(req)
        sender.request_queue.put(req)
        with self.assertLogs("vllm", level="WARNING"), patch.object(backend, "put") as put:
            sender._handle_request(sender.request_queue.get_nowait())

        check.assert_called_once()
        self.assertEqual(len(check.call_args.args[0]), 2)
        put.assert_not_called()
        req.current_event.synchronize.assert_not_called()
        self.assertNotIn(req.req_id, sender._saved_offsets)
        self.assertEqual(sender.get_completed_events(), {req.event_id: 1})
        self.assertEqual(sender.get_and_clear_finished_requests(), {req.req_id})
        self.assertEqual(sender.get_kv_events(), [])
        self.assertEqual(sender.request_queue.unfinished_tasks, 0)

    def test_failed_existence_check_skips_put_and_completes_save(self):
        for mode in ("regular", "boundary", "prefill_pp"):
            for outcome in ([0, -900], [0, 2], [0], [0, False], RuntimeError("rpc fail")):
                with self.subTest(mode=mode, outcome=outcome):
                    backend = MemcacheBackend.__new__(MemcacheBackend)
                    backend._lazy_init = False
                    self._assert_save_skipped(backend, outcome, mode)

    def test_yuanrong_exists_exception_skips_put_and_completes_save(self):
        self._assert_save_skipped(YuanrongBackend.__new__(YuanrongBackend), RuntimeError("rpc fail"))

    def test_invalid_pp_lookup_logs_without_claiming_a_hit(self):
        t, store = self._make_thread(kv_role="kv_consumer")
        t.token_database.partitions = [1, 1]
        keys = ["a", "b", "c", "d"]
        for expanded, exists in (([], []), (keys[:3], []), (keys, [1]), (keys, [1, 0, -900, 1])):
            with self.subTest(expanded=expanded, exists=exists):
                t._decode_adaptor_prefill_pp = MagicMock(return_value=(expanded, [], []))
                store.exists_result = exists
                with self.assertLogs("vllm", level="ERROR"):
                    self.assertIsNone(t.lookup_store_keys(["x", "y"]))

    def test_handle_request_sync_and_dcp(self):
        t, store = self._make_thread([0])
        event = MagicMock()
        req = ReqMeta(
            req_id="r1",
            token_len_chunk=16,
            block_ids=[1],
            block_hashes=[b"h0"],  # type: ignore[arg-type]
            current_event=event,
        )
        t.add_stored_request(req)
        t.request_queue.put(req)
        t._handle_request(req)
        event.synchronize.assert_called_once()

        store = FakeStore([0, 0])
        db = FakeTokenDatabase()
        t = KVCacheStoreSendingThread(
            m_store=store,
            token_database=db,
            block_size=16,
            tp_rank=0,
            # tp_size=2 keeps the layout legal under the DCP write-ownership
            # invariant (dcp_size must divide tp_size * pcp_size).
            tp_size=2,
            dcp_size=2,
            put_step=1,
            kv_role="kv_producer",
            ready_event=threading.Event(),
            group_uses_align_state=[False],
        )
        req = ReqMeta(
            req_id="r1",
            token_len_chunk=32,
            block_ids=[1, 2],
            block_hashes=[b"h0", b"h1"],  # type: ignore[arg-type]
            current_event=None,
        )
        t.add_stored_request(req)
        t.request_queue.put(req)
        t._handle_request(req)
        # dcp_size > 1 means no slicing
        self.assertEqual(len(store.put_calls), 1)

    def test_mixed_put_waits_once_before_the_first_missing_group(self):
        store = MagicMock(spec=MemcacheBackend)
        store.requires_exists_before_put = True
        db = ChunkedTokenDatabase([KeyMetadata("m", 0, 0, 0, i) for i in range(2)], [16, 16], None)
        db.set_group_buffers({0: [1000], 1: [2000]}, {0: [16], 1: [16]})
        sender = KVCacheStoreSendingThread(store, db, 16, tp_rank=0, host_memory_group_ids=frozenset({1}))
        order = []
        event = MagicMock()
        event.synchronize.side_effect = lambda: order.append("ready")

        def put(keys, addrs, sizes, session_ids=None, *, memory_location):
            order.append(memory_location.value)
            return [True]

        store.put.side_effect = put
        request = ReqMeta(
            req_id="mixed",
            token_len_chunk=16,
            block_ids_by_group=[[1], [2]],
            block_hashes=["h0"],
            kv_cache_group_ids=[0, 1],
            current_event=event,
        )
        for hits, expected in (([0, 0], ["ready", "device", "host"]), ([1, 0], ["ready", "host"]), ([1, 1], [])):
            order.clear()
            store.exists.side_effect = [[hit] for hit in hits]
            assert sender._handle_stored_request(request)
            assert order == expected

    def test_handle_request_applies_store_mask(self):
        class StoreMask(list):
            def __iter__(self):
                raise AssertionError("The complete historical mask must not be scanned")

        store = FakeStore([0, 0])
        db = MaskedFakeTokenDatabase(masks=(StoreMask([True, True, False, True, True]),))
        t = KVCacheStoreSendingThread(
            m_store=store,
            token_database=db,
            block_size=16,
            tp_rank=0,
            dcp_size=1,
            put_step=1,
            kv_role="kv_producer",
            ready_event=threading.Event(),
            group_uses_align_state=[False],
        )
        req = ReqMeta(
            req_id="r1",
            token_len_chunk=80,
            save_start_token=32,
            block_ids=[1, 2, 3, 0, 4],
            block_hashes=["h0", "h1", "h2", "h3", "h4"],
            current_event=None,
        )
        t.add_stored_request(req)
        t._saved_offsets["r1"] = 16
        t.request_queue.put(req)
        t._handle_request(req)
        keys, _, _ = store.put_calls[0]
        # The mask selects h3, but its block is null. Skip it without changing the mask or dropping h4.
        self.assertEqual([key.rsplit("@", 1)[1] for key in keys], ["h1", "h4"])
        self.assertEqual(db.masks[0], [True, True, False, True, True])

    def test_handle_request_skips_compressed_hit_in_raw_token_domain(self):
        t, store = self._make_thread([0, 0], block_size=64)
        t.token_database.group_cache_families["kv"][0] = "c4"
        req = ReqMeta(
            req_id="r1",
            token_len_chunk=128,
            block_ids=[1, 2],
            block_hashes=[f"h{i}" for i in range(8)],
            load_spec=LoadSpec(
                vllm_cached_tokens=0,
                kvpool_cached_tokens=63,
                kvpool_store_skip_tokens=64,
                can_load=True,
            ),
        )
        t.add_stored_request(req)
        t.request_queue.put(req)
        t._handle_request(req)
        keys, addrs, _ = store.put_calls[0]
        self.assertEqual(len(keys), 1)
        self.assertEqual(addrs, [[1002]])

    def test_save_exception_cleans_queue_lifecycle(self):
        t, store = self._make_thread([0])
        store.put = MagicMock(side_effect=RuntimeError("put failed"))
        req = ReqMeta(
            req_id="r1",
            token_len_chunk=16,
            block_ids=[1],
            block_hashes=[b"h0"],  # type: ignore[arg-type]
        )
        t.add_stored_request(req)
        t.request_queue.put(req)
        t._handle_request(req)
        self.assertEqual(t.request_queue.unfinished_tasks, 0)
        self.assertNotIn("r1", t.stored_requests)


# Verify the ordinary receiver preserves key/address/failure alignment for zero, shifted and wrapped ranks.
@pytest.mark.parametrize("rank", [0, 1, 4])
def test_receiver_rotation_for_tp_rank(rank):
    selected_rank = rank
    original = None
    for rank in dict.fromkeys((0, selected_rank)):
        store = FakeStore()
        invalid_block_ids: set[int] = set()
        thread = KVCacheStoreRecvingThread(
            m_store=store,
            token_database=FakeTokenDatabase(),
            block_size=16,
            tp_rank=rank,
            ready_event=threading.Event(),
            invalid_block_ids=invalid_block_ids,
            invalid_block_ids_lock=threading.Lock(),
        )
        request = ReqMeta(
            req_id="rotation",
            token_len_chunk=48,
            block_ids=[5, 7, 9],
            block_hashes=[b"a", b"b", b"c"],
            load_spec=LoadSpec(0, 48, True, token_len=48),
        )

        def get(keys, addresses, sizes, store=store):
            store.get_calls.append((list(keys), list(addresses), list(sizes)))
            return [int(key.endswith("@62")) for key in keys]

        with patch.object(store, "get", side_effect=get):
            thread.request_queue.put(request)
            thread._handle_request(request)
        actual = store.get_calls[0]
        if rank == 0:
            original = actual
        else:
            offset = rank % 3
            assert original is not None
            assert actual == tuple(values[offset:] + values[:offset] for values in original)
        assert invalid_block_ids == {7}
        assert thread.get_and_clear_finished_requests() == {"rotation"}
        assert thread.request_queue.unfinished_tasks == 0


# Execute both normal sentinel shutdown and backend-exception termination through run().
@pytest.mark.parametrize("fail", [False, True], ids=["none-sentinel", "backend-error"])
def test_receiving_thread_run_termination(fail):
    store = FakeStore()
    thread = KVCacheStoreRecvingThread(
        m_store=store, token_database=FakeTokenDatabase(), block_size=16, tp_rank=1, ready_event=threading.Event()
    )
    if fail:
        thread.request_queue.put(
            ReqMeta(
                req_id="failure",
                token_len_chunk=16,
                block_ids=[5],
                block_hashes=[b"a"],
                load_spec=LoadSpec(0, 16, True, token_len=16),
            )
        )
    else:
        thread.request_queue.put(None)
    with patch.object(store, "get", side_effect=RuntimeError("backend get failed")):
        thread.start()
        thread.join(timeout=5)
    assert not thread.is_alive()
    assert thread.ready_event.is_set()
    assert thread.request_queue.unfinished_tasks == 0
    if fail:
        with pytest.raises(RuntimeError, match="asynchronous transfer"):
            thread.raise_if_failed()
    else:
        thread.raise_if_failed()


# Verify absent and per-block error results mark the correct buffers without losing queue completion.
@pytest.mark.parametrize("result,expected", [(None, {5, 7}), ([0, 1], {7})])
def test_receiver_backend_failed_results_preserve_block_ids(result, expected):
    store = FakeStore()
    invalid_block_ids: set[int] = set()
    receiver = KVCacheStoreRecvingThread(
        m_store=store,
        token_database=FakeTokenDatabase(),
        block_size=16,
        tp_rank=0,
        ready_event=threading.Event(),
        invalid_block_ids=invalid_block_ids,
    )
    request = ReqMeta(
        "failed-result",
        token_len_chunk=32,
        block_ids=[5, 7],
        block_hashes=[b"a", b"b"],
        load_spec=LoadSpec(0, 32, True, token_len=32),
    )
    with patch.object(store, "get", return_value=result):
        receiver.request_queue.put(request)
        receiver._handle_request(request)
    assert invalid_block_ids == expected
    assert receiver.get_and_clear_finished_requests() == {"failed-result"}
    assert receiver.request_queue.unfinished_tasks == 0


@pytest.mark.parametrize("rank", [1, 3])
def test_layer_receiver_preserves_bytes_and_gaps_before_final_completion(rank):
    remote: np.ndarray = np.arange(64, dtype=np.uint8).reshape(2, 2, 16)
    caches: list[np.ndarray] = [np.full((6, 24), 253, dtype=np.uint8) for _ in range(2)]
    database = FakeTokenDatabase()
    database.set_group_buffers(
        {0: [cache.ctypes.data for cache in caches]},
        {0: [16, 16]},
        {0: [24, 24]},
        group_num_layers={0: 2},
    )

    def copy(gvas, addresses, sizes, direction):
        assert direction == 1
        for source, destination, size in zip(gvas, addresses, sizes, strict=True):
            source, destination, size = int(source), int(destination), int(size)
            assert remote.ctypes.data <= source < source + size <= remote.ctypes.data + remote.nbytes
            assert any(
                cache.ctypes.data <= destination < destination + size <= cache.ctypes.data + cache.nbytes
                for cache in caches
            )
            ctypes.memmove(destination, source, size)
        return 0

    batch_copy = MagicMock(side_effect=copy)
    receiver = KVCacheStoreLayerRecvingThread(
        m_store=SimpleNamespace(store=SimpleNamespace(batch_copy=batch_copy)),
        token_database=database,
        block_size=16,
        tp_rank=rank,
        dcp_size=1,
        page_size_bytes=32,
        ready_event=threading.Event(),
        layer_load_finished_events=[threading.Event(), threading.Event()],
        layer_save_finished_events=[threading.Event(), threading.Event()],
        sync_save_events=[MagicMock(), MagicMock()],
        num_layers=2,
    )
    request = ReqMeta(
        "layer-bytes",
        block_ids_by_group=[[2, 4]],
        block_ids_by_group_np=[np.asarray([2, 4])],
        load_block_gvas_by_group_np=[np.asarray([remote[block].ctypes.data for block in range(2)])],
        is_last_chunk=True,
    )
    for layer in range(2):
        task = LayerTransferTask(
            layer_id=layer,
            layer_idx_in_group=layer,
            block_ranges=[LayerBlockRange(request, 0, 2)],
        )
        load = LayerLoadTask(wait_for_save_layers=(), transfer_tasks=[task], layer_id=layer)
        receiver.request_queue.put(load)
        receiver._handle_request(load)
        assert batch_copy.call_count == layer + 1
        np.testing.assert_array_equal(batch_copy.call_args.args[0], [block[layer].ctypes.data for block in remote])
        for cache_layer, cache in enumerate(caches):
            expected = np.full_like(cache, 253)
            if cache_layer <= layer:
                expected[2, :16] = remote[0, cache_layer]
                expected[4, :16] = remote[1, cache_layer]
            np.testing.assert_array_equal(cache, expected)
        assert receiver.layer_load_finished_events[layer].is_set()
        assert receiver.get_and_clear_finished_requests() == ({"layer-bytes"} if layer == 1 else set())
        assert receiver.request_queue.unfinished_tasks == 0
        receiver.raise_if_failed()


@pytest.mark.parametrize("rank,fail", [(1, False), (3, True)], ids=["none-sentinel", "backend-error"])
def test_layer_receiving_thread_run_terminates_and_drains_current_task(rank, fail):
    def copy(*args):
        raise RuntimeError("layer copy failed")

    receiver = KVCacheStoreLayerRecvingThread(
        m_store=SimpleNamespace(set_device=lambda: None, store=SimpleNamespace(batch_copy=copy)),
        token_database=FakeTokenDatabase(),
        block_size=16,
        tp_rank=rank,
        dcp_size=1,
        page_size_bytes=16,
        ready_event=threading.Event(),
        layer_load_finished_events=[threading.Event()],
        layer_save_finished_events=[threading.Event()],
        sync_save_events=[MagicMock()],
        num_layers=1,
    )
    request = ReqMeta(
        "layer-failure",
        block_ids_by_group_np=[np.asarray([7])],
        load_block_gvas_by_group_np=[np.asarray([100])],
        is_last_chunk=True,
    )
    task = LayerTransferTask(layer_id=0, block_ranges=[LayerBlockRange(request, 0, 1)])
    receiver.add_request(LayerLoadTask(wait_for_save_layers=(), transfer_tasks=[task], layer_id=0) if fail else None)
    receiver.start()
    try:
        receiver.join(timeout=5)
        assert not receiver.is_alive()
        assert receiver.ready_event.is_set()
        assert receiver.request_queue.unfinished_tasks == 0
        assert receiver.get_and_clear_finished_requests() == set()
        assert receiver.layer_load_finished_events[0].is_set() is fail
        if fail:
            with pytest.raises(RuntimeError, match="asynchronous transfer") as error:
                receiver.raise_if_failed()
            assert str(error.value.__cause__) == "layer copy failed"
        else:
            receiver.raise_if_failed()
    finally:
        receiver.stop()
        receiver.join(timeout=5)


class TestKVCacheStoreRecvingThread(unittest.TestCase):
    def test_prepare_value_exception_drains_pending_receives_and_rejects_new_loads(self):
        db = ChunkedTokenDatabase([KeyMetadata("m", 0, 0, 0, group) for group in (0, 1)], [16, 16], None)
        db.set_group_buffers({0: [1000], 1: [2000]}, {0: [16], 1: [32]}, {0: [16], 1: [32]})
        store = MagicMock(spec=MemcacheBackend)
        thread = KVCacheStoreRecvingThread(store, db, 16, tp_rank=0, host_memory_group_ids=frozenset({0}))
        entered = threading.Event()
        release = threading.Event()

        def fail_address_preparation(*args, **kwargs):
            entered.set()
            assert release.wait(5)
            raise ValueError("invalid address metadata")

        def make_request(req_id):
            return ReqMeta(
                req_id=req_id,
                token_len_chunk=16,
                block_ids_by_group=[[1], [2]],
                kv_cache_group_ids=[0, 1],
                block_hashes=[b"h0"],
                load_spec=LoadSpec(0, 16, can_load=True, token_len=16),
            )

        request_ids = {"current", "queued-1", "queued-2"}
        with patch.object(thread, "_prepare_value", side_effect=fail_address_preparation):
            thread.start()
            try:
                thread.add_request(make_request("current"))
                assert entered.wait(5)
                thread.add_request(make_request("queued-1"))
                thread.add_request(make_request("queued-2"))
            finally:
                release.set()
                thread.join(timeout=5)
                if thread.is_alive():
                    thread.stop()
                    thread.join(timeout=5)

        assert not thread.is_alive()
        assert isinstance(thread._fatal_error, ValueError)
        assert thread.request_queue.empty()
        assert thread.request_queue.unfinished_tasks == 0
        store.get.assert_not_called()
        assert thread.get_and_clear_receive_results(request_ids, set()) == (request_ids, request_ids)
        assert thread.get_and_clear_receive_results(request_ids, set()) == (set(), set())
        thread.add_request(make_request("after-fatal"))
        assert thread.get_and_clear_receive_results({"after-fatal"}, set()) == ({"after-fatal"}, {"after-fatal"})
        assert thread.get_and_clear_receive_results({"after-fatal"}, set()) == (set(), set())
        assert thread.request_queue.unfinished_tasks == 0

    def test_device_and_first_host_batch_success_second_fails_then_retry(self):
        # Copy bytes through the real backend/receive path, controlling only SDK results.
        host = ctypes.create_string_buffer(48)
        device = ctypes.create_string_buffer(48)
        backend = MemcacheBackend.__new__(MemcacheBackend)
        backend.store = MagicMock()
        backend._store_initialized = True
        backend._lazy_init = False
        db = ChunkedTokenDatabase([KeyMetadata("m", 0, 0, 0, group) for group in (0, 1)], [16, 16], None)
        db.set_group_buffers(
            {0: [ctypes.addressof(host)], 1: [ctypes.addressof(device)]}, {0: [16], 1: [16]}, {0: [16], 1: [16]}
        )
        thread = KVCacheStoreRecvingThread(backend, db, 16, tp_rank=0, host_memory_group_ids=frozenset({0}))
        batches = []
        expected = {0: b"a" * 16 + b"b" * 16, 1: b"c" * 16 + b"d" * 16}

        def sdk_get(keys, addresses, sizes, direction):
            batches.append((direction, len(keys)))
            if len(batches) == 4:
                return [-3106]
            dst = host if direction == MmcDirect.COPY_G2H.value else device
            data = expected[0 if dst is host else 1]
            for (address,), (size,) in zip(addresses, sizes, strict=True):
                offset = address - ctypes.addressof(dst) - 16
                assert 0 <= offset <= 16
                ctypes.memmove(address, data[offset : offset + size], size)
            return [0] * len(keys)

        backend.store.batch_get_into_layers.side_effect = sdk_get
        with patch(
            "vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.backend.memcache_backend._HISPARSE_GET_MAX_BYTES",
            16,
        ):
            for req_id in ("failed", "retry"):
                request = ReqMeta(
                    req_id=req_id,
                    token_len_chunk=32,
                    block_ids_by_group=[[1, 2], [1, 2]],
                    kv_cache_group_ids=[0, 1],
                    block_hashes=[b"h0", b"h1"],
                    load_spec=LoadSpec(0, 32, can_load=True, token_len=32),
                )
                thread.add_request(request)
                thread._handle_request(thread.request_queue.get_nowait())
                failed = {req_id} if req_id == "failed" else set()
                assert thread.get_and_clear_receive_results({req_id}, set()) == ({req_id}, failed)
                assert thread.get_and_clear_receive_results({req_id}, set()) == (set(), set())
                assert device.raw[16:] == expected[1]
                if failed:
                    assert host.raw[16:] == expected[0][:16] + bytes(16)
                    ctypes.memset(ctypes.addressof(host), 255, len(host))
                    ctypes.memset(ctypes.addressof(device), 255, len(device))
                else:
                    assert host.raw[16:] == expected[0]

        expected_batches = [(MmcDirect.COPY_G2L.value, 1)] * 2 + [(MmcDirect.COPY_G2H.value, 1)] * 2
        assert batches == expected_batches * 2
        assert thread.request_queue.unfinished_tasks == 0

    def test_hybrid_receive_results_wait_for_all_ranks_and_report_once(self):
        for rank_failures, abort in (
            ((True, False), False),
            ((True, True), False),
            ((False, False), False),
            ((True, False), True),
            ((True, True), True),
        ):
            with self.subTest(rank_failures=rank_failures, abort=abort):
                self._assert_hybrid_receive_results(rank_failures, abort)

    def _assert_hybrid_receive_results(self, rank_failures: tuple[bool, bool], abort: bool):
        # The full HiSparse backend API includes the failure/abort quorum used below.
        pytest.importorskip("vllm.v1.hisparse.backend")
        utils = pytest.importorskip("vllm.distributed.kv_transfer.kv_connector.utils")
        outputs = pytest.importorskip("vllm.v1.outputs")
        from vllm.distributed.kv_transfer.kv_connector.v1.hisparse.connector import (
            HiSparseConnector,
            HiSparseConnectorScheduler,
        )
        from vllm.distributed.kv_transfer.kv_connector.v1.multi_connector import MultiConnector
        from vllm.sampling_params import SamplingParams
        from vllm.v1.core.sched.scheduler import Scheduler
        from vllm.v1.hisparse.coordinator import HiSparseCoordinator
        from vllm.v1.request import Request, RequestStatus

        from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.pool_scheduler import KVPoolScheduler

        aggregator = utils.KVOutputAggregator(expected_finished_count=2)
        metadata = AscendConnectorMetadata(set(), loading_req_ids={"r1"})
        coordinator = HiSparseCoordinator.__new__(HiSparseCoordinator)
        pending_imports = {"r1": 16}
        # This test checks completion notification. No real pages need to be restored.
        if vllm_version_is("0.35.0"):
            coordinator._pending_imports = pending_imports
            coordinator.resident_managers = ()
        else:
            coordinator._pending_import_tokens = pending_imports
            coordinator.device_managers = ()
        hisparse = HiSparseConnector.__new__(HiSparseConnector)
        hisparse.connector_scheduler = HiSparseConnectorScheduler.__new__(HiSparseConnectorScheduler)
        hisparse.connector_scheduler.coordinator = coordinator
        pool = KVPoolScheduler.__new__(KVPoolScheduler)
        pool._async_loading_req_ids = {"r1"}
        store_scheduler = AscendStoreConnector.__new__(AscendStoreConnector)
        store_scheduler.connector_scheduler = pool
        multi = MultiConnector.__new__(MultiConnector)
        multi._connectors = [hisparse, store_scheduler]

        request = Request("r1", [0] * 16, SamplingParams(), None)
        request.status = RequestStatus.WAITING_FOR_REMOTE_KVS
        pool.kv_cache_config = MagicMock(hisparse_host_num_blocks=16)
        pool._unfinished_requests = {"r1": (request, [[2], [3]])}
        pool._failed_external_load_req_ids = set()
        scheduler = Scheduler.__new__(Scheduler)
        scheduler.connector = multi
        scheduler.requests = {"r1": request}
        hisparse.connector_scheduler.requests = {"r1": request}
        scheduler._aborted_kv_loads = set()
        scheduler._kv_transfer_req_ids = set()
        scheduler.deferred_loads = {}
        scheduler.finished_recving_kv_req_ids = set()
        scheduler.failed_recving_kv_req_ids = set()
        scheduler._kv_fetch_stages = None
        scheduler._pending_encoder_input_ids = {}
        scheduler._inflight_prefills = set()
        scheduler._parked_reserved_blocks = 0
        scheduler._parked_reservations = {}
        scheduler.deferred_waiting = set()
        scheduler.finished_req_ids = set()
        scheduler.finished_req_ids_dict = None
        scheduler.aux_output_connector = None
        scheduler.ec_connector = None
        scheduler.defer_block_free = False
        scheduler.waiting = MagicMock()
        scheduler.kv_holding_waiting = MagicMock()
        scheduler.async_kv_waiting = MagicMock()
        scheduler.encoder_cache_manager = MagicMock()
        cache_manager = MagicMock()
        scheduler.kv_cache_manager = cache_manager

        def make_receiver(rank: int, result: list[int]):
            db = ChunkedTokenDatabase([KeyMetadata("m", rank, 0, 0, group) for group in (0, 1)], [16, 16], None)
            db.set_group_buffers({0: [1000], 1: [2000]}, {0: [16], 1: [32]}, {0: [16], 1: [32]})
            store = MagicMock(spec=MemcacheBackend)

            def get(keys, addrs, sizes, *, memory_location):
                return [result[0] if memory_location is MemoryLocation.HOST else result[1]] * len(keys)

            store.get.side_effect = get
            thread = KVCacheStoreRecvingThread(store, db, 16, rank, host_memory_group_ids=frozenset({0}))

            worker = KVPoolWorker.__new__(KVPoolWorker)
            worker.kv_recv_thread = thread
            worker.kv_send_thread = None
            worker.load_async = True
            worker.use_layerwise = False
            worker.tp_rank = rank
            worker._invalid_block_ids_lock = threading.Lock()
            worker._failed_requests = set()

            connector = AscendStoreConnector.__new__(AscendStoreConnector)
            connector.connector_worker = worker
            connector.use_layerwise = False
            connector._current_step_has_real_forward = False
            connector._connector_metadata = metadata
            request = ReqMeta(
                req_id="r1",
                token_len_chunk=16,
                block_ids_by_group=[[2], [3]],
                kv_cache_group_ids=[0, 1],
                block_hashes=[b"h0"],
                load_spec=LoadSpec(0, 16, can_load=True, token_len=16),
            )
            thread.request_queue.put(request)
            return connector, thread, request, store

        def poll(ranks):
            worker_outputs = []
            for connector in ranks:
                result = connector.get_transfer_results(set())
                worker_outputs.append(
                    SimpleNamespace(
                        kv_connector_output=outputs.KVConnectorOutput(
                            finished_recving=result.finished_recving, failed_recving=result.failed_recving
                        )
                    )
                )
            return aggregator.aggregate(worker_outputs).kv_connector_output

        first_result = [-3106, 0] if rank_failures[0] else [0, 0]
        second_result = [0, -3106] if rank_failures[1] else [0, 0]
        first, first_recv, first_request, first_store = make_receiver(0, first_result)
        second, delayed_recv, delayed_request, delayed_store = make_receiver(1, second_result)
        ranks = (first, second)
        original_poll = first.get_finished

        def finish_during_poll(finished_req_ids):
            result = original_poll(finished_req_ids)
            first_recv._handle_request(first_request)
            # Polling failures alone before the atomic drain must not take
            # ownership of the completed receive's failure notification.
            assert first.connector_worker.get_failed_requests() == set()
            return result

        with patch.object(first, "get_finished", side_effect=finish_during_poll):
            result = poll(ranks)
            assert result.finished_recving is None
            assert not result.failed_recving
        assert poll(ranks).finished_recving is None
        assert poll(ranks).finished_recving is None
        delayed_store.get.assert_not_called()
        assert pending_imports == {"r1": 16}
        if abort:
            with patch.object(scheduler, "_connector_finished", return_value=(False, None)):
                scheduler.finish_requests("r1", RequestStatus.FINISHED_ABORTED)
            hisparse.request_finished_all_groups(request, ([2], [3]))
            assert scheduler._aborted_kv_loads == {"r1"}
            cache_manager.free.assert_not_called()
            assert pool._async_loading_req_ids == {"r1"}

        delayed_recv._handle_request(delayed_request)
        result = poll(ranks)
        assert result.finished_recving == {"r1"}
        assert result.failed_recving == ({"r1"} if any(rank_failures) else set())
        with patch.object(coordinator, "finish_host_import", wraps=coordinator.finish_host_import) as publish:
            scheduler._update_from_kv_xfer_finished(result)
        publish.assert_called_once_with("r1", failed=any(rank_failures), restore=not abort)
        assert not pool._async_loading_req_ids
        assert pool._failed_external_load_req_ids == ({"r1"} if any(rank_failures) and not abort else set())
        assert not pending_imports
        if abort:
            assert not scheduler._aborted_kv_loads
            assert not scheduler.requests
            cache_manager.free.assert_called_once_with(request)
        result = poll(ranks)
        assert result.finished_recving is None
        assert not result.failed_recving
        for store in (first_store, delayed_store):
            assert [call.kwargs["memory_location"] for call in store.get.call_args_list] == [
                MemoryLocation.DEVICE,
                MemoryLocation.HOST,
            ]
        device_call, host_call = delayed_store.get.call_args_list
        assert "@group:1" in device_call.args[0][0]
        assert device_call.args[1:] == ([[2096]], [[32]])
        assert host_call.args[1:] == ([[1032]], [[16]])

    def test_receive_drain_discards_preempted_results_and_retains_unpolled_results(self):
        thread = KVCacheStoreRecvingThread(FakeStore(), FakeTokenDatabase(), 16, tp_rank=0)
        failed = [
            ReqMeta(req_id=req_id, block_ids_by_group=[[2], [3]]) for req_id in ("preempted", "failed", "waiting")
        ]
        thread._finish_failed_receives(failed)
        thread.set_finished_request("ready")

        assert thread.get_and_clear_receive_results({"preempted", "failed", "ready"}, {"preempted"}) == (
            {"failed", "ready"},
            {"failed"},
        )
        assert thread.get_and_clear_receive_results({"preempted", "failed", "ready"}, set()) == (set(), set())
        assert thread.get_and_clear_receive_results({"waiting"}, set()) == ({"waiting"}, {"waiting"})

    def test_hybrid_get_failure_is_independent_of_partial_hit_capability(self):
        for partial_hits in (False, True):
            for result in (None, [], [0, 0], [-1]):
                with (
                    self.subTest(partial_hits=partial_hits, result=result),
                    patch.object(FakeStore, "get", return_value=result),
                ):
                    store = FakeStore()
                    db = MaskedFakeTokenDatabase(masks=([True], [True]))
                    db.cache_coordinator = MagicMock(enable_partial_hash_hits=partial_hits)
                    db.process_token_key_strings_with_block_ids = MagicMock(
                        return_value=iter([(0, 16, "key", b"hash", 1)])
                    )
                    thread = KVCacheStoreRecvingThread(
                        m_store=store,
                        token_database=db,
                        block_size=16,
                        tp_rank=0,
                        dcp_size=1,
                        ready_event=threading.Event(),
                        invalid_block_ids=set(),
                        invalid_block_ids_lock=threading.Lock(),
                    )
                    request = ReqMeta(
                        "hybrid",
                        block_ids_by_group=[[1], [2]],
                        kv_cache_group_ids=[0],
                        block_hashes=[b"hash"],
                        can_save=True,
                        load_spec=LoadSpec(0, 16, can_load=True, token_len=16),
                    )
                    thread.request_queue.put(request)
                    thread._handle_request(request)
                    self.assertEqual(thread.get_and_clear_failed_requests(), {"hybrid"})
                    self.assertEqual(thread._invalid_block_ids, set())
                    self.assertFalse(request.can_save)
                    self.assertEqual(thread.get_and_clear_finished_requests(), {"hybrid"})
                    self.assertEqual(thread.request_queue.unfinished_tasks, 0)

    def test_handle_request(self):
        store = FakeStore()
        db = FakeTokenDatabase()
        t = KVCacheStoreRecvingThread(
            m_store=store,
            token_database=db,
            block_size=16,
            tp_rank=0,
            dcp_size=1,
            ready_event=threading.Event(),
            invalid_block_ids=set(),
            invalid_block_ids_lock=threading.Lock(),
        )
        load_spec = LoadSpec(vllm_cached_tokens=0, kvpool_cached_tokens=32, can_load=True, token_len=32)
        req = ReqMeta(
            req_id="r1",
            token_len_chunk=32,
            block_ids=[1, 2],
            block_hashes=[b"h0", b"h1"],  # type: ignore[arg-type]
            load_spec=load_spec,
        )
        t.request_queue.put(req)
        t._handle_request(req)
        self.assertEqual(len(store.get_calls), 1)
        finished = t.get_and_clear_finished_requests()
        self.assertIn("r1", finished)

        with patch.object(store, "get", return_value=[0]), self.assertLogs("vllm", level="ERROR") as logs:
            t.request_queue.put(req)
            t._handle_request(req)
        self.assertIn("KV GET count mismatch req=r1 expected=2 actual=1", " ".join(logs.output))
        self.assertEqual(t.get_and_clear_finished_requests(), {"r1"})
        self.assertEqual(t._invalid_block_ids, set())

    def test_malformed_bulk_get_fails_only_current_receive(self):
        store = MagicMock(spec=MemcacheBackend)
        store.get.side_effect = [[], [0]]
        thread = KVCacheStoreRecvingThread(
            store, make_projected_database(), [16, 16], tp_rank=0, host_memory_group_ids=frozenset({0})
        )
        for req_id in ("bad", "good"):
            request = make_projected_request(1, for_load=True)
            request.req_id = req_id
            thread.request_queue.put(request)
            thread._handle_request(request)

        self.assertEqual(thread.get_and_clear_receive_results({"bad", "good"}, set()), ({"bad", "good"}, {"bad"}))
        self.assertEqual(thread.request_queue.unfinished_tasks, 0)

    def test_async_get_uses_only_locally_projected_groups(self):
        store = FakeStore()
        thread = KVCacheStoreRecvingThread(
            m_store=store,
            token_database=make_projected_database(),
            block_size=[16, 16],
            tp_rank=0,
            dcp_size=1,
            ready_event=threading.Event(),
        )
        request = make_projected_request(1, for_load=True)
        thread.request_queue.put(request)

        thread._handle_request(request)

        keys, addrs, sizes = store.get_calls[0]
        self.assertEqual((len(keys), addrs, sizes), (1, [[1016]], [[16]]))

    def test_handle_request_applies_load_mask(self):
        store = FakeStore()
        db = MaskedFakeTokenDatabase(masks=([True, True, False],))
        t = KVCacheStoreRecvingThread(
            m_store=store,
            token_database=db,
            block_size=16,
            tp_rank=0,
            dcp_size=1,
            ready_event=threading.Event(),
            invalid_block_ids=set(),
            invalid_block_ids_lock=threading.Lock(),
        )
        load_spec = LoadSpec(vllm_cached_tokens=0, kvpool_cached_tokens=48, can_load=True, token_len=48)
        req = ReqMeta(
            req_id="r1",
            token_len_chunk=48,
            block_ids=[0, 1, 2],
            block_hashes=[b"h0", b"h1", b"h2"],  # type: ignore[arg-type]
            load_spec=load_spec,
        )
        t.request_queue.put(req)
        t._handle_request(req)
        keys, addrs, _ = store.get_calls[0]
        self.assertEqual([key.rsplit("@", 1)[1] for key in keys], [b"h1".hex()])
        self.assertEqual(addrs, [[1001]])
        self.assertEqual(t._invalid_block_ids, set())

    def test_rank_rotation_keeps_partial_get_failure_with_its_block(self):
        store = FakeStore()
        db = FakeTokenDatabase()
        thread = KVCacheStoreRecvingThread(store, db, 16, tp_rank=1)
        request = ReqMeta(
            req_id="rank1",
            token_len_chunk=48,
            block_ids=[4, 8, 12],
            block_hashes=[b"h0", b"h1", b"h2"],
            load_spec=LoadSpec(0, 48, can_load=True, token_len=48),
        )
        with patch.object(store, "get", return_value=[-1, 0, 0]) as get:
            thread.add_request(request)
            thread._handle_request(thread.request_queue.get_nowait())
        _, addrs, _ = get.call_args.args
        assert addrs == [[1008], [1012], [1004]]
        assert thread._invalid_block_ids == {8}


class TestLayerBatchBuilder(unittest.TestCase):
    def _make_builder(self):
        db = FakeTokenDatabase()
        db.set_group_buffers(
            {0: [1000, 2000, 3000, 4000]},
            {0: [10, 20, 10, 20]},
            {0: [10, 20, 10, 20]},
            group_num_layers={0: 2},
        )
        return LayerBatchBuilder(
            db,
            page_size_bytes=100,
            num_layers=2,
        )

    @staticmethod
    def _make_request(**overrides: Any) -> ReqMeta:
        values: dict[str, Any] = {
            "req_id": "r1",
            "block_ids_by_group": [[2, 3]],
            "block_ids_by_group_np": [np.asarray([2, 3])],
            "block_gvas_by_group_np": [np.asarray([10000, 20000])],
            "load_block_gvas_by_group_np": [np.asarray([30000, 40000])],
            "is_last_chunk": True,
        }
        values.update(overrides)
        return ReqMeta(**values)

    def test_builds_layer_addresses(self):
        request = self._make_request()
        task = LayerTransferTask(
            layer_id=1,
            layer_idx_in_group=1,
            block_ranges=[LayerBlockRange(request, 0, 2)],
        )

        result = self._make_builder().build(task)

        self.assertEqual(result.req_ids, ["r1"])
        np.testing.assert_array_equal(result.addr_array, [3020, 4040, 3030, 4060])
        np.testing.assert_array_equal(result.size_array, [10, 20, 10, 20])
        np.testing.assert_array_equal(result.gvas_array, [10030, 10040, 20030, 20040])

    def test_filters_and_deduplicates_blocks(self):
        request = self._make_request(
            block_ids_by_group=[[1, 1, 2]],
            block_ids_by_group_np=[np.asarray([1, 1, 2])],
            block_gvas_by_group_np=[np.asarray([100, 100, 0])],
        )
        task = LayerTransferTask(
            layer_id=0,
            block_ranges=[LayerBlockRange(request, 0, 3)],
        )

        result = self._make_builder().build_shared(task)

        np.testing.assert_array_equal(result.block_ids_arr, [1])
        np.testing.assert_array_equal(result.block_gvas_arr, [100])

    def test_load_offset_and_missing_metadata(self):
        builder = self._make_builder()
        request = self._make_request(
            load_block_gvas_by_group_np=[np.asarray([500])],
            load_gva_block_offset=1,
        )
        task = LayerTransferTask(
            layer_id=0,
            block_ranges=[LayerBlockRange(request, 1, 2)],
        )
        result = builder.build_shared(task, is_save=False)
        np.testing.assert_array_equal(result.block_ids_arr, [3])
        np.testing.assert_array_equal(result.block_gvas_arr, [500])

        request.transfer.load_block_gvas_by_group_np = None
        request.transfer.load_block_gvas_np = None
        with self.assertRaises(RuntimeError):
            builder.build_shared(task, is_save=False)


class TestKVTransferTpMismatchDispatch(unittest.TestCase):
    """TP-mismatch worker dispatch wiring for Sending/Recving threads."""

    def _make_sending(self, worker=None, exists_result=None):
        store = FakeStore(exists_result or [0, 0, 0, 0])
        db = FakeTokenDatabase()
        t = KVCacheStoreSendingThread(
            m_store=store,
            token_database=db,
            block_size=16,
            tp_rank=0,
            dcp_size=1,
            put_step=1,
            kv_role="kv_producer",
            ready_event=threading.Event(),
            group_uses_align_state=[False],
            enable_kv_event=False,
            worker=worker,
        )
        return t, store

    def _make_recving(self, worker=None):
        store = FakeStore([0, 0, 0, 0])
        db = FakeTokenDatabase()
        t = KVCacheStoreRecvingThread(
            m_store=store,
            token_database=db,
            block_size=16,
            tp_rank=0,
            dcp_size=1,
            ready_event=threading.Event(),
            invalid_block_ids=set(),
            invalid_block_ids_lock=threading.Lock(),
            worker=worker,
        )
        return t, store

    def test_sending_ownership_and_completion(self):
        for pcp_rank in (0, 1):
            for tp_mismatch in (False, True):
                for fail in (False, True):
                    with self.subTest(pcp_rank=pcp_rank, tp_mismatch=tp_mismatch, fail=fail):
                        worker = MagicMock(tp_mismatch=True) if tp_mismatch else None
                        thread, store = self._make_sending(worker=worker)
                        thread.pcp_rank = pcp_rank
                        thread.pcp_size = 2
                        store.put = MagicMock(side_effect=RuntimeError("put failed") if fail else None)
                        if worker is not None:

                            def save(req, store=store):
                                store.put([], [], [])
                                return True

                            worker._store_kv_tp_mismatch.side_effect = save
                        requests = [
                            ReqMeta(
                                req_id="r1",
                                token_len_chunk=16,
                                block_ids=[1],
                                block_hashes=[b"h0"],
                                event_id=uuid4().int,
                            )
                            for _ in range(2)
                        ]
                        for req in requests:
                            thread.add_stored_request(req)
                        for chunk, req in enumerate(requests):
                            thread.request_queue.put(req)
                            thread._handle_request(req)
                            self.assertEqual(thread.request_queue.unfinished_tasks, 0)
                            assert req.event_id is not None
                            self.assertEqual(thread.completed_events[req.event_id], 1)
                            self.assertEqual("r1" in thread.stored_requests, chunk == 0)
                            self.assertEqual("r1" in thread.finished_requests, chunk == 1)
                        # Identical successful saves reuse the durable offset;
                        # failures retry, while the mocked TP path always puts.
                        expected_puts = 2 if tp_mismatch or fail else 1
                        self.assertEqual(store.put.call_count, expected_puts if tp_mismatch or pcp_rank == 0 else 0)
                        if worker is not None:
                            self.assertEqual(
                                worker._store_kv_tp_mismatch.call_count, 2 if tp_mismatch or pcp_rank == 0 else 0
                            )

    def test_recving_dispatches_to_worker_when_tp_mismatch(self):
        worker = MagicMock()
        worker.tp_mismatch = True
        t, _ = self._make_recving(worker=worker)
        req = ReqMeta(
            req_id="r1", token_len_chunk=16, block_ids_by_group=[[0]], block_hashes=[b"h0"], current_event=None
        )
        req.load_spec = MagicMock()
        req.load_spec.token_len = 16
        req.load_spec.vllm_cached_tokens = 0
        t.request_queue.put(req)
        t._handle_request(req)
        worker._load_kv_tp_mismatch.assert_called_once()
        args = worker._load_kv_tp_mismatch.call_args.args
        # (block_hashes, block_ids, token_len, mask_num)
        self.assertEqual(args[2], 16)  # token_len
        self.assertEqual(args[3], 0)  # mask_num

    def test_recving_tp_mismatch_terminal_paths(self):
        worker = MagicMock()
        worker.tp_mismatch = True
        t, _ = self._make_recving(worker=worker)
        req = ReqMeta(
            req_id="r1", token_len_chunk=16, block_ids_by_group=[[0]], block_hashes=[b"h0"], current_event=None
        )
        t.request_queue.put(req)
        t._handle_request(req)
        worker._load_kv_tp_mismatch.assert_not_called()
        self.assertEqual(t.get_and_clear_finished_requests(), {"r1"})
        self.assertEqual(t.request_queue.unfinished_tasks, 0)

        worker = MagicMock()
        worker.tp_mismatch = True
        worker._load_kv_tp_mismatch.side_effect = RuntimeError("load failed")
        t, _ = self._make_recving(worker=worker)
        req = ReqMeta(
            req_id="r1", token_len_chunk=16, block_ids_by_group=[[0]], block_hashes=[b"h0"], current_event=None
        )
        req.load_spec = MagicMock()
        req.load_spec.token_len = 16
        req.load_spec.vllm_cached_tokens = 0
        t.request_queue.put(req)
        with self.assertRaises(RuntimeError):
            t._handle_request(req)
        self.assertEqual(t.request_queue.unfinished_tasks, 0)


if __name__ == "__main__":
    unittest.main()


def test_bulk_get_rotates_within_memory_kinds_and_restores_original_order():
    store = MagicMock(spec=MemcacheBackend)
    seen = []

    def get(keys, addrs, sizes, *, memory_location):
        seen.append((keys, memory_location))
        return [int(key[-1]) for key in keys]

    store.get.side_effect = get
    keys = ["host0", "device1", "host2", "device3", "host4"]
    assert get_bulk_by_memory_location(
        store,
        keys,
        [[i] for i in range(5)],
        [[8]] * 5,
        memory_locations=[
            MemoryLocation.HOST,
            MemoryLocation.DEVICE,
            MemoryLocation.HOST,
            MemoryLocation.DEVICE,
            MemoryLocation.HOST,
        ],
        tp_rank=1,
    ) == list(range(5))
    assert seen == [(["device3", "device1"], MemoryLocation.DEVICE), (["host2", "host4", "host0"], MemoryLocation.HOST)]


@pytest.mark.parametrize("result", [[], [0, 0], None])
def test_bulk_get_rejects_missing_or_misaligned_statuses(result):
    from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.backend.base import BatchResultShapeError

    store = MagicMock(spec=MemcacheBackend)
    store.get.return_value = result
    if result is None:
        assert (
            get_bulk_by_memory_location(store, ["key"], [[100]], [[8]], memory_locations=[MemoryLocation.HOST]) is None
        )
    else:
        with pytest.raises(BatchResultShapeError, match="results for 1"):
            get_bulk_by_memory_location(store, ["key"], [[100]], [[8]], memory_locations=[MemoryLocation.HOST])


def test_bulk_get_validates_every_location_before_issuing_reads():
    store = MagicMock(spec=MemcacheBackend)
    with pytest.raises(ValueError, match="bulk GET memory location"):
        get_bulk_by_memory_location(
            store, ["valid", "invalid"], [[100], [200]], [[8], [8]], memory_locations=[MemoryLocation.DEVICE, "host"]
        )
    store.get.assert_not_called()
