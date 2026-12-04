# SPDX-License-Identifier: Apache-2.0
from threading import Event
from unittest import TestCase
from unittest.mock import Mock, patch

from tests.ut.kvpp_utils import ManualExecutor
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.v1_rewrite.config import resolve_config
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.v1_rewrite.transfer import executor

from ..fixtures import engine_config, make_cache


class TestTransferExecutor(TestCase):
    def setUp(self):
        self.executor = executor.TransferExecutor(lambda: None, prefetch_layers=1)
        self.addCleanup(self.executor.close)
        fence = patch.object(executor, "record_device_fence", return_value=lambda: None)
        fence.start()
        self.addCleanup(fence.stop)
        entry = {
            "segments": ((100, 16, 4, 0), (200, 16, 4, 4)),
            "layers": {0: slice(0, 1), 1: slice(1, 2)},
            "size_bytes": 8,
        }
        self.targets = [("a", entry, 1), ("b", entry, 3)]

    def test_prefetch_waits_for_attention_and_chunks_each_layers_rows(self):
        opened = Event()
        waiting = Event()

        def wait_for_attention(timeout):
            waiting.set()
            if not opened.wait(5):
                raise TimeoutError("Attention did not release the prefetched layer")
            return True

        gate = Mock(record=opened.set, wait=wait_for_attention)
        reset = patch.object(executor, "reset_attention_load_gate", return_value=gate)
        reset.start()
        self.addCleanup(reset.stop)
        self.addCleanup(opened.set)
        batches = []

        def read(rows):
            batches.append(dict(rows))
            return (True,) * len(rows)

        close = Mock(side_effect=tuple)
        start = Mock(return_value=(read, close))
        self.executor.set_layer_batch_limits(0, 4)
        self.executor.begin_step(load=(self.targets, start))
        self.assertEqual(self.executor.wait_for_layer_load(0), {0: True, 1: True})
        self.assertTrue(waiting.wait(5))
        self.assertEqual(batches, [{0: ((116, 4, 0),)}, {1: ((148, 4, 0),)}])
        self.assertEqual(self.executor.wait_for_layer_load(1), {0: True, 1: True})
        self.assertEqual(batches[2:], [{0: ((216, 4, 4),)}, {1: ((248, 4, 4),)}])
        loaded, _ = self.executor.finish_step()
        self.assertTrue(opened.is_set())
        self.assertEqual(loaded.result(), (True, True))
        start.assert_called_once_with((("a", 8), ("b", 8)))
        close.assert_called_once_with((True, True))

    def test_aborted_forward_does_not_publish_partially_written_objects(self):
        write = Mock(return_value=(True, True))
        publish = Mock(side_effect=tuple)
        self.executor.begin_step(store=(self.targets, lambda _: (write, publish)))
        self.executor.save_layer(0)
        self.assertEqual(self.executor.wait_for_layer_store(0), {0: True, 1: True})
        self.assertEqual(self.executor.abort_step(), ((), (False, False)))
        publish.assert_called_once_with((False, False))

    def test_slow_mooncake_store_blocks_after_eight_hybrid_layers(self):
        def backlog(backend, hybrid):
            config = engine_config(use_layerwise=True, backend=backend, layerwise_prefetch_layers=1)
            return resolve_config(config, make_cache(hybrid=hybrid))["layerwise_store_backlog"]

        self.assertIsNone(backlog("memcache", True))
        self.assertIsNone(backlog("mooncake", False))
        self.executor.set_layer_batch_limits(0, 0, backlog("mooncake", True))
        queue = ManualExecutor()
        entry = dict(segments=((100, 4, 4, 0),), layers=dict.fromkeys(range(9), slice(0, 1)), size_bytes=4)
        write = Mock(return_value=(True,))
        with patch.object(self.executor._stores, "submit", side_effect=queue.submit):
            self.executor.begin_step(store=([("k", entry, 0)], lambda _: (write, tuple)))
            queue.run_next()
            for layer in range(8):
                self.executor.save_layer(layer)
            first = queue.pending[0][0]
            original_result = first.result

            def complete_oldest():
                queue.run_next()
                return original_result()

            with patch.object(first, "result", side_effect=complete_oldest) as wait_for_oldest:
                self.executor.save_layer(8)
            wait_for_oldest.assert_called_once_with()
            self.assertEqual(len(queue.pending), 8)
            self.executor.save_layer(9)

            def submit_finish(fn):
                task = queue.submit(fn)
                result = task.result

                def drain():
                    while queue.pending:
                        queue.run_next()
                    return result()

                task.result = drain
                return task

            with patch.object(self.executor._stores, "submit", side_effect=submit_finish):
                _, stored = self.executor.finish_step()
            self.assertTrue(stored.done())
            self.assertEqual(write.call_count, 9)

    def test_deferred_publication_error_surfaces_at_next_step_only_once(self):
        with patch.dict("os.environ", VLLM_ASCEND_LW_DEFER_LAST_SAVE="1"):
            pool = executor.TransferExecutor(lambda: None)
        self.addCleanup(pool.close)
        pool.set_layer_batch_limits(0, 0, 8)
        publish = Mock(side_effect=RuntimeError("commit failed"))
        pool.begin_step(store=(self.targets, lambda _: (lambda rows: (True,) * len(rows), publish)))
        for layer in (0, 1):
            pool.save_layer(layer)
        pool.finish_step()
        with self.assertRaisesRegex(RuntimeError, "commit failed"):
            pool.begin_step()
        publish.assert_called_once_with((True, True))
        pool.begin_step()
        self.assertEqual(pool.abort_step(), ((), ()))
