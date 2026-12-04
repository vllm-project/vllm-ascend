# SPDX-License-Identifier: Apache-2.0
from collections.abc import Mapping
from types import SimpleNamespace
from typing import Any
from unittest import TestCase
from unittest.mock import Mock, call, patch

from tests.ut.kvpp_utils import ManualExecutor
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.v1_rewrite import worker
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.v1_rewrite.backend.mooncake import MooncakeBackend
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.v1_rewrite.metadata import RequestPlan, StepPlan
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.v1_rewrite.transfer import executor
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.v1_rewrite.transfer.layout import WorkerLayout


class TestKVPoolWorker(TestCase):
    def make_worker(self, *, layerwise=False, asynchronous=False, layers=1, groups=2, stages=1):
        entry = dict(
            key_parts=("kv/", ""),
            segments=tuple((1024 + 256 * i, 16, 16, 16 * i) for i in range(layers)),
            layers={i: slice(i, i + 1) for i in range(layers)},
            size_bytes=16 * layers,
        )
        entries: dict[int, tuple[Mapping[str, Any], ...]] = {0: (dict(entry, can_store=True),)}
        if stages > 1:
            entries[0] = tuple(
                dict(
                    entry, key_parts=(f"stage{stage}/", ""), segments=((1024 + 256 * stage, 16, 16, 0),), can_store=True
                )
                for stage in range(stages)
            )
        if groups > 1:
            entries[1] = ()
        layout = WorkerLayout(entries, [], int, (layers,) if layerwise else ())
        cache = SimpleNamespace(kv_cache_groups=[SimpleNamespace(host_resident=False)] * groups)
        config = dict(
            use_layerwise=layerwise,
            load_async=asynchronous,
            prefetch_layers=0,
            layerwise_max_transfer_blocks=0,
            layerwise_max_transfer_bytes=0,
        )
        backend = Mock(spec=MooncakeBackend)
        backend.lookup.side_effect = lambda keys: [False] * len(keys)
        pool = worker.KVPoolWorker(backend, cache, layout, config, backend.set_device)
        self.addCleanup(pool.close)
        return pool, backend

    def test_empty_rank_receive_waits_for_preceding_load_and_keeps_its_error_separate(self):
        pool, backend = self.make_worker(asynchronous=True)
        queue = ManualExecutor()

        def drain():
            while queue.pending:
                queue.run_next()

        self.addCleanup(drain)
        backend.load.return_value = (False,)
        with (
            patch.object(pool._executor._loads, "submit", side_effect=queue.submit),
            patch.object(worker, "record_device_fence") as fence,
        ):
            for request_id, group in (("local", 0), ("other-rank", 1)):
                pool.bind_step(StepPlan((RequestPlan(request_id, {group: ((b"a", 2),)}, {}),)))
                pool.start_load()
                pool.wait_for_save()
            self.assertEqual(pool.get_transfer_results(set()).finished_recving, set())
            self.assertEqual(len(queue.pending), 1)
            fence.assert_called_once()
            queue.run_next()
        result = pool.get_transfer_results(set())
        self.assertEqual(result.finished_recving, {"local", "other-rank"})
        self.assertEqual(result.failed_recving, {"local"})
        self.assertFalse(pool.get_transfer_results(set()).finished_recving)
        backend.load.assert_called_once_with((("kv/61", 16, ((1056, 16, 0),)),))
        backend.store.assert_not_called()

    def test_ready_store_and_rank_without_a_shard_acknowledge_their_events(self):
        pool, backend = self.make_worker()
        backend.store.return_value = (True,)
        pool.bind_step(
            StepPlan(
                (
                    RequestPlan("finished", {}, {0: ((b"b", 1),)}, 7, store_source_ready=True),
                    RequestPlan("remote", {}, {1: ((b"c", 0),)}, 8),
                )
            )
        )
        self.assertEqual(pool.build_connector_worker_meta().completed_store_events, {7: 1})
        pool.wait_for_save()
        self.assertEqual(pool.build_connector_worker_meta().completed_store_events, {8: 1})
        self.assertIsNone(pool.build_connector_worker_meta())
        backend.store.assert_called_once_with((("kv/62", 16, ((1040, 16, 0),)),))

    def test_layerwise_rank_without_objects_still_waits_and_copies_mamba_state(self):
        pool, backend = self.make_worker(layerwise=True)
        hooks = Mock()
        pool.set_external_slot_release_waiter(hooks.wait)
        pool.prepare_mamba_state_copy(hooks)
        pool.bind_step(StepPlan(()))
        pool.wait_for_layer_load("0")
        pool.finish_forward()
        pool.wait_for_save()
        pool.wait_for_layer_load_ready("0")
        self.assertEqual(hooks.mock_calls, [call.wait(0), call.do_mamba_copy_for_layer("0"), call.wait(1)])
        backend.open_load.assert_not_called()
        backend.open_store.assert_not_called()

    def test_layerwise_store_waits_for_the_next_attention_or_end_of_forward(self):
        pool, backend = self.make_worker(layerwise=True, layers=2)
        copy, publish = Mock(return_value=(True,)), Mock(side_effect=tuple)
        backend.open_store.return_value = (copy, publish)
        pool.bind_step(StepPlan((RequestPlan("r", {}, {0: ((b"a", 2),)}, 3),)))
        with patch.object(executor, "record_device_fence", wraps=executor.record_device_fence) as fence:
            pool.wait_for_layer_load("0")
            pool.save_layer("0")
            pool.save_layer("0")
            fence.assert_not_called()
            pool.wait_for_layer_load("1")
            fence.assert_called_once_with()
            pool.save_layer("1")
            pool.finish_forward()
            pool.wait_for_save()
        pool.handle_preemptions()
        self.assertEqual(copy.call_args_list, [call({0: ((1056, 16, 0),)}), call({0: ((1312, 16, 16),)})])
        publish.assert_called_once_with((True,))
        self.assertEqual(pool.build_connector_worker_meta().completed_store_events, {3: 1})

    def test_synchronous_dense_load_reports_only_failed_blocks_and_other_requests_can_store(self):
        pool, backend = self.make_worker(groups=1)
        backend.load.return_value = (True, False)
        backend.store.return_value = (True,)
        load = RequestPlan("reader", {0: ((b"a", 6), (b"b", 7))}, {})
        store = RequestPlan("writer", {}, {0: ((b"c", 2),)}, 4)
        pool.bind_step(StepPlan((load, store)))
        pool.start_load()
        self.assertEqual(pool.get_block_ids_with_load_errors(), {7})
        self.assertFalse(pool.get_transfer_results(set()).failed_recving)
        pool.wait_for_save()
        pool.handle_preemptions()
        self.assertEqual(pool.build_connector_worker_meta().completed_store_events, {4: 1})
        backend.store.assert_called_once()

    def test_synchronous_whole_request_failure_reports_blocks_or_request_id(self):
        for groups, invalid in ((1, (2, 6, 7)), (2, ())):
            with self.subTest(groups=groups):
                pool, backend = self.make_worker(groups=groups)
                backend.load.return_value = (True, False)
                load = RequestPlan("reader", {0: ((b"a", 6), (b"b", 7))}, {}, invalidate_on_load=invalid)
                pool.bind_step(StepPlan((load,)))
                pool.start_load()
                self.assertEqual(pool.get_block_ids_with_load_errors(), set(invalid))
                self.assertEqual(pool.get_transfer_results(set()).failed_recving, {"reader"} if groups > 1 else set())
                pool.wait_for_save()
                self.assertIsNone(pool.build_connector_worker_meta())
                backend.store.assert_not_called()

    def test_whole_store_backfills_only_missing_pp_shards_and_retries_failed_event(self):
        pool, backend = self.make_worker(groups=1, stages=2)
        backend.lookup.side_effect = [(True, False, False, False), (True, False, False, False)]
        backend.store.side_effect = [(False, True, True), (True, True, True)]
        first = RequestPlan("first", {}, {0: ((b"a", 1),)}, 3)
        other = RequestPlan("other", {}, {0: ((b"b", 2),)}, 4)
        retry = RequestPlan("first", {}, {0: ((b"a", 5), (b"c", 3))}, 5)
        pool.bind_step(StepPlan((first, other)))
        pool.wait_for_save()
        pool.handle_preemptions()
        report = pool.build_connector_worker_meta()
        self.assertEqual(report.completed_store_events, {3: 1, 4: 1})
        self.assertEqual(report.failed_store_events, {3})
        pool.bind_step(StepPlan((retry,)))
        pool.wait_for_save()
        pool.handle_preemptions()
        self.assertFalse(pool.build_connector_worker_meta().failed_store_events)
        retry_rows = backend.store.call_args.args[0]
        self.assertEqual([row[0] for row in retry_rows], ["stage1/61", "stage0/63", "stage1/63"])
        self.assertEqual(retry_rows[0][2], ((1360, 16, 0),))
