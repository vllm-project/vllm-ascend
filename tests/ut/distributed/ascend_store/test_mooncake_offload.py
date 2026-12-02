# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Byte-level scratch reuse, chunk snapshots, batching and failure fences."""

import threading
import unittest
from itertools import product
from types import SimpleNamespace
from unittest.mock import MagicMock, patch
from uuid import uuid4

import numpy as np
import pytest

import tests.ut.distributed.ascend_store._mock_deps  # noqa: F401

# isort: split
from tests.ut.distributed.ascend_store.test_mooncake_hybrid import MemoryRangeStore, cpu_cache
from tests.ut.distributed.ascend_store.test_pool_worker import make_worker, start_patch
from vllm_ascend.core.kv_cache_compat import FullAttentionSpec, KVCacheGroupSpec, LegacyMambaSpec
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.attention_fence import attention_transfer_window
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.kv_transfer import KVTransferThread
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.layerwise.kv_transfer import _LayerRevokeTask
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.layerwise.layerwise_cache_layout import (
    LayerwiseReuseLayout,
)
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.layerwise.planes import block_key_offload
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.layerwise.planes.block_key_offload import (
    BlockKeySnapshot,
    _load_entries,
    _private_full_key,
)
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.layerwise.pool_scheduler import LayerwiseKVPoolScheduler
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.metadata import (
    AscendConnectorMetadata,
    LoadSpec,
    ReqMeta,
    RequestTracker,
)


class TestMooncakeOffload(unittest.TestCase):
    def make_ring(
        self,
        buffers=1,
        hybrid=False,
        block_size=16,
        num_blocks=9,
        native_mtp=False,
        *,
        store=None,
        prefill=False,
        **worker_args,
    ):
        names = [f"model.layers.{layer}.kv" for layer in range(4)]
        spec = FullAttentionSpec(block_size=block_size, num_kv_heads=1, head_size=1, dtype="uint8")
        if native_mtp:
            names.append("model.layers.4.kv")
        config = SimpleNamespace(
            num_blocks=num_blocks,
            kv_cache_groups=[KVCacheGroupSpec(names, spec)],
            prefix_cache_retention_interval=None,
        )
        if hybrid:
            recurrent = LegacyMambaSpec(
                block_size=block_size, shapes=((block_size * 2,),), dtypes=("uint8",), mamba_cache_mode="align"
            )
            config.kv_cache_groups = [KVCacheGroupSpec(names[::2], spec), KVCacheGroupSpec(names[1::2], recurrent)]
        step = 2 if hybrid else buffers
        layout = LayerwiseReuseLayout(
            layers=(0, 1, 2, 3),
            cache_layer_indices={name: layer for layer, name in enumerate(names)},
            kv_cache_tensors=(),
            cache_view_sizes={},
            prefetch_layer_map={layer: (layer - step,) for layer in range(step, 4)},
            independent_layers=[],
            num_prefetch_layers=2,
            reused_cache_names=frozenset(names[:4]),
            draft_entry_names=frozenset(names[4:]),
        )
        config.kv_transfer_config = SimpleNamespace(kv_connector_extra_config={"_layerwise_reuse_layout": layout})
        worker = make_worker(
            self,
            num_layers=4,
            num_hidden_layers=4,
            kv_cache_config=config,
            use_layerwise=True,
            use_mla=prefill,
            model_type="glm_moe_dsa" if prefill else None,
            cache_block_size=block_size,
            extra_config={"backend": "mooncake", "use_layerwise": True, **worker_args.pop("extra_config", {})},
            **worker_args,
        )
        worker.vllm_config.speculative_config = None
        worker.m_store = MemoryRangeStore() if store is None else store
        arrays = [np.zeros((num_blocks, block_size * 2), dtype=np.uint8) for _ in range(buffers)]
        if native_mtp:
            arrays.append(np.zeros((num_blocks, block_size * 2), dtype=np.uint8))
            worker.vllm_config.speculative_config = SimpleNamespace(method="deepseek_mtp", num_speculative_tokens=3)
        if hybrid:
            worker.cache_coordinator = object()
            worker.token_database.store_mask = MagicMock(return_value=(None, None))
            worker.token_database.load_mask = MagicMock(return_value=(None, None))
        with (
            patch.object(KVTransferThread, "start", lambda lane: lane.ready_event.set()),
            patch.object(worker, "_align_kv_ptrs"),
        ):
            worker.register_kv_caches(
                {
                    name: (cpu_cache(arrays[-1] if native_mtp and layer == 4 else arrays[layer % buffers]),)
                    for layer, name in enumerate(names)
                }
            )
        jobs, errors = [], []

        def dispatch(lane, task):
            KVTransferThread.add_request(lane, task)

            def run():
                try:
                    with lane.test_lock:
                        lane._handle_request(lane.request_queue.get())
                except Exception as exc:
                    errors.append(exc)
                    lane._fatal_error = exc

            job = threading.Thread(target=run, daemon=True)
            jobs.append(job)
            job.start()

        for lane in (worker.kv_send_thread, worker.kv_recv_thread):
            lane.test_lock = threading.Lock()
            lane.add_request = lambda task, lane=lane: dispatch(lane, task)
        worker.kv_send_thread.add_revoke_request = lambda keys: dispatch(
            worker.kv_send_thread, _LayerRevokeTask(tuple(keys))
        )

        def finish():
            for job in jobs:
                job.join(timeout=3)
                self.assertFalse(job.is_alive(), "Scratch reuse deadlocked a transfer lane")
            worker._release_layerwise_requests_terminal(set(worker._current_layerwise_request_ids))

        self.addCleanup(finish)
        return worker, arrays, errors

    def make_replica_rings(self, pcp_size, tp_size=1, **options):
        store = MemoryRangeStore()
        for group in ("get_tp_group", "get_pcp_group"):
            start_patch(self, f"vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.layerwise.pool_worker.{group}")
        workers = [
            self.make_ring(store=store, pcp_size=pcp_size, pcp_rank=pcp, tp_size=tp_size, tp_rank=tp, **options)
            for pcp, tp in product(range(pcp_size), range(tp_size))
        ]
        return store, workers

    @staticmethod
    def make_metadata(snapshot_batch_id=None):
        metadata = AscendConnectorMetadata(set())
        metadata.snapshot_batch_id = snapshot_batch_id or uuid4().hex
        return metadata

    @staticmethod
    def request(end, *, previous=0, last=False, block_size=16, blocks=4):
        request = ReqMeta(
            "request",
            token_len_chunk=end // block_size * block_size,
            save_start_token=previous // block_size * block_size,
            save_end_token=end // block_size * block_size,
            target_token_len=end,
            block_ids=list(range(1, blocks + 1)),
            block_hashes=[f"hash-{index}".encode() for index in range(end // block_size)],
            can_save=True,
            is_last_chunk=last,
            load_spec=LoadSpec(
                previous,
                previous,
                can_load=True,
                layerwise_previous_step=True,
            )
            if previous
            else None,
        )
        return request

    def run_step(self, worker, arrays, request, previous=0, *, snapshot_batch_id=None):
        metadata = self.make_metadata(snapshot_batch_id)
        metadata.add_request(request)
        worker.prepare_layerwise_step(metadata)
        for layer in range(worker.num_layers):
            worker.wait_for_layer_load()
            rows = arrays[layer % len(arrays)][1:5].reshape(-1)
            if previous:
                np.testing.assert_array_equal(rows[: previous * 2], layer + 11)
            with attention_transfer_window():
                rows[previous * 2 : request.target_token_len * 2] = layer + 11
            worker.save_kv_layer(metadata)
        if request.is_last_chunk:
            self.assertFalse(worker.m_store.open_reads)

    def test_real_shared_buffer_roundtrip_across_partial_and_aligned_chunks(self):
        for buffers, pcp_size in ((1, 1), (2, 1), (1, 2)):
            with self.subTest(buffers=buffers, pcp_size=pcp_size):
                store, workers = self.make_replica_rings(pcp_size, buffers=buffers)
                for previous, end in ((0, 20), (20, 32), (32, 48)):
                    for worker, arrays, errors in workers:
                        request = self.request(end, previous=previous, last=end == 48)
                        self.run_step(worker, arrays, request, previous, snapshot_batch_id=str(end))
                        self.assertFalse(errors)
                    if previous == 0:
                        self.assertEqual(len(store.complete), 2)  # The next step restores the full block and tail.

    def test_prefill_renews_get_sessions_until_last_chunk(self):
        worker, arrays, errors = self.make_ring(prefill=True)
        store = worker.m_store
        self.run_step(worker, arrays, self.request(20))
        first_key = worker._make_layerwise_full_key(0, b"hash-0".hex())
        tail = worker._block_key_snapshots["request"][0][1].key
        with (
            patch.object(store, "batch_get_start", wraps=store.batch_get_start) as start,
            patch.object(store, "batch_get_end", wraps=store.batch_get_end) as end,
        ):
            self.run_step(worker, arrays, self.request(32, previous=20), 20)
            self.assertEqual(store.open_reads, {first_key, tail})
            end.assert_not_called()
            self.run_step(worker, arrays, self.request(48, previous=32, last=True), 32)
            self.assertEqual(start.call_count, 2)
            self.assertIn(first_key, start.call_args.args[0])
            self.assertNotIn(tail, start.call_args.args[0])
            end.assert_called_once()
            self.assertIn(tail, end.call_args.args[0])
        self.assertFalse(errors)

    def test_prefill_partial_snapshot_copies_only_valid_token_rows(self):
        worker, arrays, errors = self.make_ring(prefill=True)
        arrays[0].fill(255)
        self.run_step(worker, arrays, self.request(20))
        snapshot = worker._block_key_snapshots["request"][0][1]
        saved = np.frombuffer(worker.m_store.objects[snapshot.key], dtype=np.uint8).reshape(4, 32)
        np.testing.assert_array_equal(saved[:, :8], np.broadcast_to(np.arange(11, 15)[:, None], (4, 8)))
        np.testing.assert_array_equal(saved[:, 8:], 0)
        self.run_step(worker, arrays, self.request(32, previous=20), 20)
        self.assertIn(snapshot.key, worker.m_store.complete)
        self.run_step(worker, arrays, self.request(48, previous=32, last=True), 32)
        worker.prepare_layerwise_step(self.make_metadata())
        self.assertNotIn(snapshot.key, worker.m_store.objects)
        self.assertFalse(errors)

    def test_prefill_get_addresses_are_prepared_before_slot_wait(self):
        worker, arrays, errors = self.make_ring(
            prefill=True,
            extra_config={"layerwise_get_max_transfer_blocks": 1},
        )
        self.run_step(worker, arrays, self.request(32))
        recv = worker.kv_recv_thread
        steps = []
        build_addrs = recv.group_builders[0].build_addrs
        wait = recv._wait_for_reuse_saves
        copy_get = worker.m_store.batch_copy_get

        def prepare(*args, **kwargs):
            steps.append("prepare")
            return build_addrs(*args, **kwargs)

        def wait_for_slot(task):
            steps.append("wait")
            return wait(task)

        def load(keys, *args):
            self.assertEqual(len(keys), 1)
            steps.append("load")
            return copy_get(keys, *args)

        with (
            patch.object(recv.group_builders[0], "build_addrs", side_effect=prepare),
            patch.object(recv, "_wait_for_reuse_saves", side_effect=wait_for_slot),
            patch.object(worker.m_store, "batch_copy_get", side_effect=load),
        ):
            self.run_step(worker, arrays, self.request(48, previous=32), 32)
        self.assertEqual(steps, ["prepare", "wait", "load", "load"] * 4)
        self.assertFalse(errors)

    def test_sharded_prefill_writers_publish_disjoint_keys_and_restore_shared_history(self):
        workers = [
            self.make_ring(prefill=True, tp_rank=rank, tp_size=2, extra_config={"layerwise_prefill_put_writers": 2})
            for rank in range(2)
        ]
        store = workers[0][0].m_store
        # The receiver threads retain the store passed at registration.
        follower = workers[1][0]
        follower.m_store = follower.kv_recv_thread.m_store = follower.kv_send_thread.m_store = store
        with patch("vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.layerwise.pool_worker.get_tp_group"):
            for step, (end, previous) in enumerate(((48, 0), (64, 48))):
                for rank, (worker, arrays, errors) in enumerate(workers):
                    request = self.request(end, previous=previous)
                    with patch.object(store, "batch_put_start", wraps=store.batch_put_start) as start:
                        self.run_step(worker, arrays, request, previous)
                    if step == 0:
                        indices = range(rank, 3, 2)
                    else:
                        indices = (3,) if rank == 1 else ()
                    expected = [
                        worker._make_layerwise_full_key(0, request.block_hashes[index].hex()) for index in indices
                    ]
                    self.assertEqual([key for call in start.call_args_list for key in call.args[0]], expected)
                    self.assertFalse(errors)

    def test_unreadable_competing_public_put_preserves_running_prefix(self):
        worker, arrays, errors = self.make_ring(prefill=True)
        store = worker.m_store
        public = worker._make_layerwise_full_key(0, b"hash-0".hex())
        start_put = store.batch_put_start
        start_get = store.batch_get_start

        def put(keys, sizes):
            return [
                -705 if key == public else start_put([key], [size])[0] for key, size in zip(keys, sizes, strict=True)
            ]

        def get(keys):
            return [-703 if key == public else start_get([key])[0] for key in keys]

        with (
            patch.object(store, "batch_put_start", side_effect=put),
            patch.object(store, "batch_get_start", side_effect=get),
        ):
            self.run_step(worker, arrays, self.request(16))
            fallback = _private_full_key(public, worker._prefill_request_scopes["request"])
            self.assertIn(fallback, store.complete)
            self.assertNotIn(public, store.complete)
            self.run_step(worker, arrays, self.request(32, previous=16), 16)
        self.assertFalse(errors)

    def test_competing_public_put_uses_private_fallback_without_token_ranges(self):
        worker, arrays, errors = self.make_ring(prefill=True)
        worker._prefill_token_ranges = False
        store = worker.m_store
        public = worker._make_layerwise_full_key(0, b"hash-0".hex())
        start_put = store.batch_put_start
        start_get = store.batch_get_start

        def put(keys, sizes):
            return [
                -705 if key == public else start_put([key], [size])[0] for key, size in zip(keys, sizes, strict=True)
            ]

        def get(keys):
            return [-703 if key == public else start_get([key])[0] for key in keys]

        with (
            patch.object(store, "batch_put_start", side_effect=put),
            patch.object(store, "batch_get_start", side_effect=get),
        ):
            self.run_step(worker, arrays, self.request(16))
            fallback = _private_full_key(public, worker._prefill_request_scopes["request"])
            self.assertIn(fallback, store.complete)
            self.assertNotIn(public, store.complete)
            self.run_step(worker, arrays, self.request(32, previous=16), 16)
        self.assertFalse(errors)

    def test_mtp_prefix_requires_the_same_successor_and_preserves_private_tail(self):
        worker, arrays, errors = self.make_ring(prefill=True)
        worker._prefill_mtp_keys = True
        self.run_step(worker, arrays, self.request(32))
        public_key = worker._make_layerwise_full_key(0, "prefill_mtp1:0:686173682d31")
        snapshot = worker._block_key_snapshots["request"][0][1]
        self.assertEqual(worker.m_store.complete, {public_key, snapshot.key})

        scheduler = LayerwiseKVPoolScheduler.__new__(LayerwiseKVPoolScheduler)
        scheduler._prefill_mtp_keys = True
        scheduler.hash_block_size = 16
        scheduler._make_layerwise_hit_check_keys = lambda group, identity: [
            worker._make_layerwise_full_key(group, identity)
        ]
        scheduler._query_layerwise_block_hits = lambda rows: [key in worker.m_store.complete for (key,) in rows]
        request = SimpleNamespace(block_hashes=[b"hash-0", b"hash-1"])
        self.assertEqual(scheduler._query_contiguous_group_hits(request, 16, [16], 0), [(16, 1, 1)])
        request.block_hashes[1] = b"other-successor"
        self.assertEqual(scheduler._query_contiguous_group_hits(request, 16, [16], 0), [(0, 0, 1)])
        self.assertEqual(scheduler._query_contiguous_group_hits(request, 32, [16, 32], 0), [(0, 0, 1), (0, 0, 0)])

        decode_step = self.request(48, previous=32)
        decode_step.num_prompt_tokens = 32
        self.run_step(worker, arrays, decode_step, 32)
        self.assertNotIn(worker._make_layerwise_full_key(0, "prefill_mtp1:1:686173682d32"), worker.m_store.complete)
        self.assertFalse(errors)

    def test_shared_metadata_is_built_once_per_group(self):
        worker, arrays, _ = self.make_ring()
        self.run_step(worker, arrays, self.request(16))
        send = worker.kv_send_thread
        recv = worker.kv_recv_thread
        with (
            patch.object(send, "build_shared_data", wraps=send.build_shared_data) as save,
            patch.object(recv, "build_shared_data", wraps=recv.build_shared_data) as load,
        ):
            self.run_step(worker, arrays, self.request(32, previous=16), 16)
        self.assertEqual(save.call_count, 1)
        self.assertEqual(load.call_count, 1)

    def test_hybrid_reuses_attention_and_recurrent_groups(self):
        worker, arrays, errors = self.make_ring(hybrid=True)
        self.assertEqual(worker.prefetch_layer_map, {2: (0,), 3: (1,)})
        for end in (16, 32, 48):
            previous = end - 16
            request = self.request(end, previous=previous, last=end == 48)
            request.block_ids_by_group = [[1, 2, 3, 4], [5, 6, 7, 8]]
            request.transfer.block_ids_by_group_np = [np.asarray(ids) for ids in request.block_ids_by_group]
            request.num_prompt_tokens = 48
            meta = self.make_metadata()
            meta.add_request(request)
            worker.prepare_layerwise_step(meta)
            for layer in range(4):
                worker.wait_for_layer_load()
                group = layer % 2
                ids = request.block_ids_by_group[group]
                if previous:
                    check_ids = ids[: previous // 16] if group == 0 else [ids[previous // 16 - 1]]
                    np.testing.assert_array_equal(arrays[0][check_ids], layer + 11)
                with attention_transfer_window():
                    arrays[0][ids[end // 16 - 1]] = layer + 11
                worker.save_kv_layer(meta)
            self.assertEqual(bool(worker.m_store.open_reads), end == 32)
        self.assertFalse(errors)

    def test_batch_put_start_is_not_per_layer_or_request(self):
        for pcp_size in (1, 2):
            with self.subTest(pcp_size=pcp_size):
                store, workers = self.make_replica_rings(pcp_size, tp_size=2, hybrid=True)
                expected: set[str] = set()
                for worker, _, _ in workers:
                    metadata = self.make_metadata("batch")
                    first, second = self.request(36), self.request(36)
                    second.req_id, second.save_start_token = "second", 16
                    for req in (first, second):
                        req.block_ids_by_group = [[1, 2, 3, 4], [5, 6, 7, 8]]
                        metadata.add_request(req)
                    with patch.object(store, "batch_put_start", wraps=store.batch_put_start) as start:
                        worker.prepare_layerwise_step(metadata)
                    self.assertLessEqual(start.call_count, 1)
                    for group in (0, 1):
                        expected.update(worker._make_layerwise_full_key(group, h.hex()) for h in first.block_hashes)
                        expected.update(worker._block_key_snapshots[r.req_id][group][2].key for r in (first, second))
                self.assertEqual(len(expected), 4 + 4 * len(workers))
                self.assertEqual(set(store.objects), expected)
                self.assertFalse(store.complete)

    def test_missing_required_prefix_aborts_before_computation(self):
        worker, _, _ = self.make_ring()
        metadata = self.make_metadata()
        metadata.add_request(self.request(32, previous=16))
        with self.assertRaisesRegex(RuntimeError, "refusing incomplete"):
            worker.prepare_layerwise_step(metadata)
        self.assertFalse(worker.m_store.open_reads)

    def test_failed_load_plan_releases_get_sessions_held_from_prior_chunk(self):
        worker, arrays, errors = self.make_ring(prefill=True)
        self.run_step(worker, arrays, self.request(16))
        self.run_step(worker, arrays, self.request(32, previous=16), 16)
        self.assertTrue(worker.m_store.open_reads)
        metadata = self.make_metadata()
        request = self.request(48, previous=32)
        request.block_ids_by_group = [[1]]
        metadata.add_request(request)
        with self.assertRaisesRegex(ValueError, "exceeds the allocated block table"):
            worker.prepare_layerwise_step(metadata)
        self.assertFalse(worker.m_store.open_reads)
        self.assertFalse(errors)

    def test_shutdown_ends_retained_public_reads_without_private_snapshots(self):
        worker, arrays, _ = self.make_ring(prefill=True)
        self.run_step(worker, arrays, self.request(16))
        self.run_step(worker, arrays, self.request(32, previous=16), 16)
        self.assertTrue(worker.m_store.open_reads)
        worker.m_store.close = MagicMock()

        worker.shutdown()

        self.assertFalse(worker.m_store.open_reads)
        worker.m_store.close.assert_called_once_with()

    def test_failed_put_start_does_not_enable_reuse(self):
        worker, _, _ = self.make_ring()
        worker.m_store.batch_put_start = lambda keys, sizes: [-1] * len(keys)
        metadata = self.make_metadata()
        metadata.add_request(self.request(16))
        with self.assertRaisesRegex(RuntimeError, "required PUT session"):
            worker.prepare_layerwise_step(metadata)

    def test_failed_range_put_stops_before_next_owner(self):
        worker, arrays, errors = self.make_ring()
        worker.m_store.batch_copy_put = lambda keys, *args: [-1] * len(keys)
        with self.assertRaisesRegex(RuntimeError, "asynchronous transfer"):
            self.run_step(worker, arrays, self.request(16))
        self.assertTrue(errors)
        self.assertFalse(worker.m_store.complete)

    def test_failed_put_releases_get_sessions_retained_by_the_running_request(self):
        worker, arrays, errors = self.make_ring(prefill=True)
        self.run_step(worker, arrays, self.request(16))
        self.run_step(worker, arrays, self.request(32, previous=16), 16)
        self.assertTrue(worker.m_store.open_reads)
        worker.m_store.batch_copy_put = lambda keys, *args: [-1] * len(keys)
        with self.assertRaisesRegex(RuntimeError, "asynchronous transfer"):
            self.run_step(worker, arrays, self.request(48, previous=32), 32)
        self.assertFalse(worker.m_store.open_reads)
        self.assertTrue(errors)

    def test_readmission_with_same_request_id_opens_a_fresh_snapshot(self):
        worker, arrays, _ = self.make_ring()
        request = self.request(20)
        self.run_step(worker, arrays, request)
        first_key = worker._block_key_snapshots[request.req_id][0][1].key
        self.assertIn(first_key, worker.m_store.complete)

        self.run_step(worker, arrays, self.request(20))
        new_key = worker._block_key_snapshots[request.req_id][0][1].key
        self.assertNotEqual(first_key, new_key)
        self.assertIn(new_key, worker.m_store.complete)

    def test_resident_recurrent_state_is_not_restored_from_previous_step(self):
        worker = SimpleNamespace(group_uses_align_state=[True], _reused_layers_by_group={})
        self.assertEqual(_load_entries(worker, self.request(32, previous=16), 0, [], None), [])

    def test_empty_step_has_no_sessions_or_tasks(self):
        worker, _, _ = self.make_ring()
        worker.prepare_layerwise_step(AscendConnectorMetadata(set()))
        self.assertFalse(worker.m_store.objects)
        self.assertTrue(all(not tasks for tasks in worker.layer_save_tasks + worker.layer_load_tasks))

    def test_failed_commit_is_reported_at_step_boundary(self):
        worker, arrays, errors = self.make_ring()
        worker.m_store.batch_commit = lambda keys: [-1] * len(keys)
        with self.assertRaisesRegex(RuntimeError, "asynchronous transfer"):
            self.run_step(worker, arrays, self.request(16))
        self.assertTrue(errors)
        self.assertFalse(worker.m_store.complete)

    def test_resident_final_layer_ends_load_state_at_last_actual_transfer(self):
        worker, arrays, _ = self.make_ring()
        self.run_step(worker, arrays, self.request(16))
        worker._reused_layers_by_group[0].remove(3)
        metadata = self.make_metadata()
        metadata.add_request(self.request(32, previous=16))
        worker.prepare_layerwise_step(metadata)
        self.assertFalse(worker.layer_load_tasks[3])
        self.assertTrue(worker.layer_load_tasks[2][0].final_group_layer)

    def test_resident_and_shared_layers_restore_different_request_sets(self):
        worker, arrays, errors = self.make_ring()
        self.run_step(worker, arrays, self.request(16))
        worker._reused_layers_by_group[0].remove(0)
        running = self.request(32, previous=16)
        external = self.request(32, previous=16)
        external.req_id = "external"
        external.can_save = False
        external.load_spec.layerwise_previous_step = False
        external.block_ids_by_group = [[5, 6, 7, 8]]
        external.transfer.block_ids_by_group_np = [np.asarray(external.block_ids_by_group[0])]
        metadata = self.make_metadata()
        metadata.add_request(running)
        metadata.add_request(external)
        worker.prepare_layerwise_step(metadata)

        restored = []
        for layer in range(4):
            worker.wait_for_layer_load()
            restored.append(int(arrays[0][5, 0]))
            with attention_transfer_window():
                arrays[0][2] = layer + 11
            worker.save_kv_layer(metadata)
        self.assertEqual(restored, [11, 12, 13, 14])
        self.assertFalse(errors)

    def test_kda_exact_partial_endpoint_roundtrip_at_reported_token_lengths(self):
        size = 1152
        count = 16
        worker, arrays, errors = self.make_ring(hybrid=True, block_size=size, num_blocks=2 * count + 1)
        previous = 0
        # Reproduce the reported aligned hit followed by the unaligned prompt
        # endpoint, then restore that endpoint before a subsequent step.
        endpoints = (13824, 16395, *range(16396, 16443), 17280, 17281)
        for end in endpoints:
            request = self.request(
                end,
                previous=previous,
                block_size=size,
                blocks=count,
                last=end >= 16395,
            )
            request.num_prompt_tokens = 16395
            request.block_ids_by_group = [list(range(1, count + 1)), list(range(count + 1, 2 * count + 1))]
            request.transfer.block_ids_by_group_np = [np.asarray(ids) for ids in request.block_ids_by_group]
            metadata = self.make_metadata()
            metadata.add_request(request)
            worker.prepare_layerwise_step(metadata)
            for layer in range(4):
                worker.wait_for_layer_load()
                group = layer % 2
                ids = request.block_ids_by_group[group]
                if previous:
                    selected = ids[: (previous + size - 1) // size] if group == 0 else [ids[(previous - 1) // size]]
                    np.testing.assert_array_equal(arrays[0][selected], layer + previous % 100 if group else layer + 11)
                with attention_transfer_window():
                    selected = ids[: (end + size - 1) // size] if group == 0 else [ids[(end - 1) // size]]
                    arrays[0][selected] = layer + end % 100 if group else layer + 11
                worker.save_kv_layer(metadata)
            self.assertFalse(worker.m_store.open_reads)
            previous = end
        self.assertFalse(errors)

    def test_mtp_reuses_aligned_kda_execution_snapshots(self):
        worker, arrays, errors = self.make_ring(hybrid=True, block_size=16, num_blocks=9)
        worker.vllm_config.speculative_config = SimpleNamespace(method="deepseek_mtp", num_speculative_tokens=3)
        # Both successors observe source 1's save in this step; the first
        # waiter must not consume its event before the second waiter sees it.
        worker.prefetch_layer_map[2] = (0, 1)
        previous = 0
        attention_values: dict[tuple[int, int], int] = {}
        for end in (16, 32, 45):
            request = self.request(end, previous=previous)
            request.num_prompt_tokens = 64
            request.block_ids_by_group = [[1, 2, 3, 4], [5, 6, 7, 8]]
            request.transfer.block_ids_by_group_np = [np.asarray(ids) for ids in request.block_ids_by_group]
            metadata = self.make_metadata()
            metadata.add_request(request)
            worker.prepare_layerwise_step(metadata)
            for layer in range(4):
                worker.wait_for_layer_load()
                group = layer % 2
                ids = request.block_ids_by_group[group]
                if previous:
                    if group:
                        np.testing.assert_array_equal(arrays[0][ids[(previous - 1) // 16]], layer + previous)
                    else:
                        for index in range((previous + 15) // 16):
                            np.testing.assert_array_equal(arrays[0][ids[index]], attention_values[layer, index])
                with attention_transfer_window():
                    selected = ids[previous // 16 : (end + 15) // 16] if not group else [ids[(end - 1) // 16]]
                    arrays[0][selected] = layer + end
                    if not group:
                        for index in range(previous // 16, (end + 15) // 16):
                            attention_values[layer, index] = layer + end
                worker.save_kv_layer(metadata)
            previous = end
        self.assertFalse(errors)

    def test_hbm_hash_hit_still_restores_shared_payload(self):
        worker, arrays, errors = self.make_ring()
        self.run_step(worker, arrays, self.request(32))
        request = self.request(48, previous=32)
        request.load_spec.vllm_cached_tokens = 32
        request.load_spec.layerwise_previous_step = False
        arrays[0].fill(255)
        self.run_step(worker, arrays, request, 32)
        self.assertFalse(errors)

    def test_hbm_hit_still_prepares_a_store_load_without_new_blocks(self):
        scheduler = LayerwiseKVPoolScheduler.__new__(LayerwiseKVPoolScheduler)
        scheduler.vllm_config = SimpleNamespace(num_hash_lookahead_tokens=0)
        scheduler.layerwise_offload = True
        scheduler.enable_lookup = True
        scheduler.load_async = False
        scheduler.load_specs = {}
        scheduler.cache_transfer_granularity = 16
        scheduler._floor_to_cache_transfer_granularity = lambda value: value // 16 * 16
        scheduler.use_block_key_layerwise = True
        scheduler.use_layerwise = True
        scheduler.use_eagle = False
        scheduler.cacheable_group_ids = [0]
        scheduler.original_block_size = [16]
        scheduler._get_block_key_layerwise_hit_tokens = MagicMock(return_value=32)
        request = SimpleNamespace(request_id="same-prefix", prompt_token_ids=list(range(49)), num_tokens=49)

        self.assertEqual(scheduler.get_num_new_matched_tokens(request, 32), (0, False))
        load_spec = scheduler.load_specs[request.request_id]
        self.assertTrue(load_spec.can_load)
        self.assertEqual(load_spec.kvpool_cached_tokens, 32)
        scheduler._get_block_key_layerwise_hit_tokens.assert_called_once_with(request, 48, 32)

        request.skip_reading_external_kv = True
        self.assertEqual(scheduler.get_num_new_matched_tokens(request, 0), (0, False))
        self.assertNotIn(request.request_id, scheduler.load_specs)
        scheduler._get_block_key_layerwise_hit_tokens.assert_called_once()

    def test_full_prompt_queries_the_aligned_restart_boundary(self):
        scheduler = LayerwiseKVPoolScheduler.__new__(LayerwiseKVPoolScheduler)
        scheduler.vllm_config = SimpleNamespace(num_hash_lookahead_tokens=0)
        scheduler.layerwise_offload = True
        scheduler.cache_transfer_granularity = 16
        scheduler._floor_to_cache_transfer_granularity = lambda value: value // 16 * 16
        scheduler.use_block_key_layerwise = True
        scheduler._get_block_key_layerwise_hit_tokens = MagicMock(return_value=16)
        request = SimpleNamespace(request_id="aligned-prefix", prompt_token_ids=list(range(32)), num_tokens=32)
        self.assertEqual(scheduler._lookup_external_hit_tokens(request, 0).hit_length, 16)
        scheduler._get_block_key_layerwise_hit_tokens.assert_called_once_with(request, 16, 0)
        scheduler._get_block_key_layerwise_hit_tokens.return_value = 0
        self.assertEqual(scheduler._lookup_external_hit_tokens(request, 0).hit_length, 0)

    def test_shared_kda_rejects_post_acceptance_decode_commits(self):
        worker, _, _ = self.make_ring(hybrid=True)
        worker.vllm_config.speculative_config = SimpleNamespace(method="deepseek_mtp", num_speculative_tokens=3)
        request = self.request(33)
        request.num_prompt_tokens = 32
        request.block_ids_by_group = [[1, 2, 3, 4], [5, 6, 7, 8]]
        metadata = self.make_metadata()
        metadata.add_request(request)
        with self.assertRaisesRegex(NotImplementedError, "speculative prefill"):
            worker.prepare_layerwise_step(metadata)

    def test_unaligned_recurrent_restore_never_uses_a_later_speculative_endpoint(self):
        worker, _, _ = self.make_ring(hybrid=True)
        request = self.request(32, previous=20)
        request.block_ids_by_group = [[1, 2, 3, 4], [5, 6, 7, 8]]
        worker._block_key_snapshots[request.req_id] = {1: {1: BlockKeySnapshot("private-1", 24)}}
        with self.assertRaisesRegex(ValueError, "exact saved snapshot endpoint"):
            _load_entries(worker, request, 1, [b"hash-0"], None)

    def test_native_mtp_prefix_is_transferred_and_committed_after_its_hook(self):
        worker, arrays, errors = self.make_ring(native_mtp=True)
        self.assertEqual(worker.num_layers, 5)
        self.assertNotIn(4, worker._reused_layers_by_group[0])
        self.assertFalse(worker._dspark_draft_layer_names)
        for end, previous, external in ((16, 0, False), (20, 16, True), (32, 20, False)):
            request = self.request(end, previous=previous)
            if external:
                request.load_spec.layerwise_previous_step = False
                request.load_spec.vllm_cached_tokens = 0
                arrays[-1].fill(0)
            metadata = self.make_metadata()
            metadata.add_request(request)
            worker.prepare_layerwise_step(metadata)
            if previous and not external:
                self.assertFalse(worker.layer_load_tasks[4])
            for layer in range(5):
                worker.wait_for_layer_load()
                rows = arrays[-1 if layer == 4 else 0][1:5].reshape(-1)
                if previous:
                    np.testing.assert_array_equal(rows[: previous * 2], layer + 11)
                with attention_transfer_window():
                    rows[previous * 2 : end * 2] = layer + 11
                worker.save_kv_layer(metadata)
                if not previous and layer == 3:
                    worker.kv_send_thread.request_queue.join()
                    self.assertFalse(worker.m_store.complete, "A target-only object omitted its native MTP payload")
            self.assertTrue(worker.m_store.complete)
        self.assertFalse(errors)

    def test_recurrent_snapshot_identity_survives_later_hash_publication(self):
        worker, _, _ = self.make_ring(hybrid=True)
        request = self.request(32, previous=16)
        request.block_ids_by_group = [[1, 2, 3, 4], [5, 6, 7, 8]]
        # The preceding aligned page had no content hash at save time.
        worker._block_key_snapshots[request.req_id] = {1: {0: BlockKeySnapshot("private-0", 16)}}
        entries = _load_entries(worker, request, 1, [b"newly-published-hash"], None)
        self.assertEqual(entries, [("private-0", 0)])

    def test_scheduler_retains_exact_snapshot_identity_for_single_token_decode(self):
        from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.layerwise.pool_scheduler import (
            LayerwiseKVPoolScheduler,
        )

        tracker = RequestTracker(
            "request",
            token_len=16395,
            num_saved_tokens=13824,
            allocated_block_ids=list(range(1, 17)),
            num_prompt_tokens=16395,
        )
        hashes = [f"hash-{i}".encode() for i in range(14)]
        ReqMeta.from_request_tracker(tracker, 1152, block_hashes=hashes, save_partial_block=True)
        scheduler = LayerwiseKVPoolScheduler.__new__(LayerwiseKVPoolScheduler)
        scheduler.layerwise_offload = True
        load = scheduler._running_load_spec(tracker, 16395)
        tracker.token_len = 16396
        next_step = ReqMeta.from_request_tracker(
            tracker, 1152, block_hashes=hashes, load_spec=load, save_partial_block=True
        )
        self.assertTrue(next_step.load_spec.layerwise_previous_step)
        self.assertEqual(next_step.target_token_len, 16396)
        self.assertEqual(next_step.load_spec.kvpool_cached_tokens, 16395)

    def test_scheduler_keeps_get_sessions_for_the_unaligned_final_chunk(self):
        scheduler = LayerwiseKVPoolScheduler.__new__(LayerwiseKVPoolScheduler)
        scheduler.layerwise_offload = scheduler.use_block_key_layerwise = True
        scheduler._unfinished_requests = {}
        scheduler.cache_transfer_granularity = scheduler.hash_block_size = 16
        scheduler.original_block_size = [16]
        scheduler.kv_cache_group_families = ["default"]
        scheduler.enable_partial_hash_hits = False
        scheduler.num_hash_lookahead_tokens = 0
        scheduler._discard_partial_chunks = True
        tracker = RequestTracker(
            "request",
            token_len=32,
            num_saved_tokens=16,
            allocated_block_ids=[1, 2, 3],
            num_prompt_tokens=32,
            prefill_end_tokens=35,
        )
        request = SimpleNamespace(block_hashes=[b"one", b"two"])
        load = scheduler._running_load_spec(tracker, 16)
        self.assertFalse(scheduler._build_req_meta(tracker, request, load, list(range(32)), False).is_last_chunk)
        tracker.token_len = 35
        load = scheduler._running_load_spec(tracker, 32)
        self.assertTrue(scheduler._build_req_meta(tracker, request, load, list(range(32)), False).is_last_chunk)


def test_missing_required_compressed_page_fails_closed():
    worker = SimpleNamespace(
        group_uses_align_state=[False],
        grouped_block_size=[128],
        use_eagle=False,
        _group_reuses_buffer=lambda group: True,
        _reused_layers_by_group={0: {0}},
        _block_key_snapshots={},
        _layerwise_load_snapshot_start=lambda *args: None,
    )
    request = SimpleNamespace(
        load_spec=SimpleNamespace(
            can_load=True, layerwise_previous_step=True, kvpool_cached_tokens=128, kvpool_store_skip_tokens=None
        ),
        req_id="request",
        layerwise_request_id="incarnation",
        block_ids_by_group=[[0]],
    )
    with pytest.raises(ValueError, match="null block"):
        _load_entries(worker, request, 0, [b"hash"], None)


def test_offload_save_tasks_follow_opened_keys_instead_of_public_mask():
    from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.layerwise import pool_worker

    worker = object.__new__(pool_worker.LayerwiseKVPoolWorker)
    worker._is_layerwise_save_owner = lambda group: True
    worker.grouped_block_size = [128]
    worker.num_layers = 1
    worker.layer_save_tasks = [[]]
    worker.use_block_key_layerwise = worker.layerwise_offload = True
    request = SimpleNamespace(
        can_save=True,
        partial_block_index=5,
        transfer=SimpleNamespace(
            save_key_block_offset=3,
            save_block_keys=["offload_v1:incarnation:768:3", None],
            save_last_block_key="offload_v1:incarnation:768:5",
            store_masks=[[False] * 6],
        ),
    )
    worker._process_save_for_layer_batch([request], 0)
    [task] = worker.layer_save_tasks[0]
    [block_range] = task.block_ranges
    assert (block_range.start_block, block_range.end_block, block_range.partial_block_index) == (3, 5, 5)


@pytest.mark.parametrize(
    ("offload", "target", "is_last_chunk"),
    [(True, 1024, False), (True, 1030, True), (False, 1024, True)],
)
def test_layerwise_prefill_keeps_checkpoint_for_partial_tail(monkeypatch, offload, target, is_last_chunk):
    from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store import pool_scheduler

    monkeypatch.setattr(
        pool_scheduler,
        "ReqMeta",
        SimpleNamespace(from_request_tracker=lambda *args, **kwargs: SimpleNamespace(**kwargs)),
    )
    scheduler = SimpleNamespace(
        layerwise_offload=offload,
        shared_pool_enabled=False,
        _get_last_chunk_tokens_num=lambda tokens: len(tokens) // 128 * 128,
        cache_transfer_granularity=128,
        _discard_partial_chunks=True,
        enable_partial_hash_hits=False,
        original_block_size=128,
        kv_cache_group_families=(),
        hash_block_size=128,
        num_hash_lookahead_tokens=0,
    )
    tracker = SimpleNamespace(prefill_end_tokens=1030, token_len=target)
    request = SimpleNamespace(block_hashes=[], all_token_ids=[0] * 1030)
    meta = pool_scheduler.BaseKVPoolScheduler._build_req_meta(scheduler, tracker, request, None, [0] * 1030, False)
    assert meta.is_last_chunk is is_last_chunk


@pytest.mark.parametrize(
    ("endpoint", "size", "hash_lag"),
    [
        (4096, 128, 0),
        (4097, 4096, 0),
        (8193, 128, 2),
        (122798, 128, 0),
    ],
)
def test_transfer_suffix_snapshots_match_next_step_keys(endpoint, size, hash_lag):
    total = (endpoint + size - 1) // size
    hashes = [str(i).encode() for i in range(max(0, endpoint // size - hash_lag))]
    worker = SimpleNamespace(
        grouped_block_size=[size],
        group_uses_align_state=[False],
        cache_transfer_granularity=4096,
        _reused_layers_by_group={0: {0}},
        _is_layerwise_save_owner=lambda group: True,
        _layerwise_save_mask=lambda *_: None,
        _make_layerwise_full_key=lambda group, key: key,
        _prefill_mtp_keys=False,
        _prefill_put_writers=1,
    )
    request = SimpleNamespace(
        target_token_len=endpoint,
        save_start_token=0,
        can_save=True,
        block_ids_by_group=[list(range(1, total + 1))],
        transfer=SimpleNamespace(store_masks=None),
        req_id="request",
        layerwise_request_id="incarnation",
        load_spec=SimpleNamespace(
            can_load=True,
            layerwise_previous_step=True,
            kvpool_cached_tokens=endpoint,
            kvpool_store_skip_tokens=None,
            layerwise_snapshot_end_token=endpoint,
        ),
    )
    snapshots: dict[int, block_key_offload.BlockKeySnapshot] = {}
    saved = block_key_offload._save_entries(
        worker, request, SimpleNamespace(transfer=SimpleNamespace()), 0, hashes, snapshots, "incarnation"
    )
    worker._block_key_snapshots = {request.req_id: {0: snapshots}}
    expected = [(key, total - 1 if slot is None else slot) for key, slot in saved]
    # Hashes arriving on the next scheduler step must not change which
    # namespace the preceding save used.
    for restore_hashes in (hashes, hashes + [b"new"] * 8):
        loaded = _load_entries(worker, request, 0, restore_hashes, None)
        assert loaded == expected
    if endpoint == 122798 and size == 128 and not hash_lag:
        assert sum("offload_v1:" in key and slot is not None for key, slot in saved) == 31
        assert sum("offload_v1:" in key for key, _ in saved) == 32
