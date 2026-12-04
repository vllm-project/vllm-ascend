# SPDX-License-Identifier: Apache-2.0
from unittest import TestCase
from unittest.mock import Mock

from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.v1_rewrite.backend.mooncake import (
    MooncakeBackend,
    SharedMooncakeBuffers,
)


class TestMooncake(TestCase):
    def test_partial_layer_store_revokes_unfinished_keys_and_retries_failed_cleanup(self):
        sdk = Mock()
        backend = MooncakeBackend(sdk)
        sdk.batch_is_exist.return_value = [1, 0, 0]
        sdk.batch_put_session_start.return_value = [0, 0]
        sdk.batch_put_from_multi_buffer_ranges.return_value = [4, -1]
        sdk.batch_put_session_end.return_value = [0]
        sdk.batch_put_session_revoke.side_effect = [[-1], [0]]
        transfer, finish = backend.open_store((("existing", 8), ("complete", 8), ("incomplete", 8)))
        results = transfer({i: ((100 * i, 4, 4),) for i in range(3)})
        self.assertEqual(results, (True, True, False))
        sdk.batch_put_from_multi_buffer_ranges.assert_called_once_with(
            ["complete", "incomplete"], [[100], [200]], [[4], [4]], [[4], [4]]
        )
        with self.assertRaisesRegex(RuntimeError, "revoke"):
            finish(results)
        sdk.batch_put_session_end.assert_called_once_with(["complete"])
        backend.release_resources()
        self.assertEqual(sdk.batch_put_session_revoke.call_count, 2)
        sdk.batch_put_session_revoke.assert_called_with(["incomplete"])

    def test_duplicate_reads_open_one_session_but_fill_each_destination(self):
        sdk = Mock()
        sdk.batch_get_session_start.return_value = [0, -1]
        sdk.batch_get_into_multi_buffer_ranges.return_value = [4, 4]
        sdk.batch_get_session_end.return_value = 0
        backend = MooncakeBackend(sdk)
        transfer, finish = backend.open_load((("hit", 8), ("miss", 8), ("hit", 8)))
        sdk.batch_get_session_start.assert_called_once_with(["hit", "miss"])
        results = transfer({0: ((32, 4, 4),), 1: ((48, 4, 4),), 2: ((64, 4, 4),)})
        self.assertEqual(results, (True, False, True))
        sdk.batch_get_into_multi_buffer_ranges.assert_called_once_with(
            ["hit", "hit"], [[32], [64]], [[4], [4]], [[4], [4]]
        )
        self.assertEqual(finish(results), results)
        sdk.batch_get_session_end.assert_called_once_with(["hit"])

    def test_shared_engine_unregisters_after_last_borrower_and_can_retry(self):
        engine = Mock()
        engine.register_memory.return_value = 0
        engine.unregister_memory.side_effect = [-1, 0]
        buffers = SharedMooncakeBuffers(engine)
        first, second = (MooncakeBackend(Mock(), shared_buffers=buffers) for _ in range(2))
        for backend in (first, second):
            backend.register_buffer(32, 64, host=False)
        engine.register_memory.assert_called_once_with(32, 64)
        first.unregister_buffer(32, 64)
        engine.unregister_memory.assert_not_called()
        with self.assertRaisesRegex(RuntimeError, "unregister"):
            second.unregister_buffer(32, 64)
        second.unregister_buffer(32, 64)
        self.assertEqual(engine.unregister_memory.call_count, 2)
