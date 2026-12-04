# SPDX-License-Identifier: Apache-2.0
from unittest import TestCase
from unittest.mock import Mock, call

import torch

from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.v1_rewrite.transfer.resources import TransferResources


class TestResources(TestCase):
    def test_registration_failure_rolls_back_shared_views_and_allows_retry(self):
        shared = torch.empty(20, dtype=torch.int16)
        auxiliary = torch.empty(8, dtype=torch.uint8)
        backend = Mock()
        first, second = (shared[1:].data_ptr(), 30), (auxiliary.data_ptr(), 8)
        resources = TransferResources(backend, [(shared[1:16:2], shared[10:16])], auxiliary_caches={"draft": auxiliary})
        self.addCleanup(resources.close)
        backend.register_buffer.side_effect = [None, RuntimeError("registration failed")]
        with self.assertRaisesRegex(RuntimeError, "registration failed"):
            resources.start(lambda: None)
        backend.unregister_buffer.assert_called_once_with(*first)

        backend.reset_mock(side_effect=True)
        resources.start(lambda: None)
        resources.close()
        self.assertEqual(
            backend.mock_calls,
            [
                call.register_buffer(*first, host=True),
                call.register_buffer(*second, host=True),
                call.release_resources(),
                call.unregister_buffer(*second),
                call.unregister_buffer(*first),
                call.close_client(),
            ],
        )
