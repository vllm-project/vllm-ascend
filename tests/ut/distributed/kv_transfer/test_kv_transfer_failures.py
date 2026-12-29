# Copyright (c) 2025 Huawei Technologies Co., Ltd. All Rights Reserved.
# Copyright 2023 The vLLM team.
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
"""Unit tests for KV transfer failure handling in ascend_store.

This module tests the record_failed_blocks function which handles KV transfer
failures by recording which blocks failed to load during the transfer process.
"""

import types
import unittest
from unittest.mock import MagicMock, patch

import torch

if not hasattr(torch, "npu"):
    torch.npu = types.SimpleNamespace(Event=type("Event", (), {}))  # type: ignore[attr-defined]

from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.ascend_store_connector import AscendStoreConnector
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.kv_transfer import record_failed_blocks


class TestRecordFailedBlocks(unittest.TestCase):
    """Table-driven cases for record_failed_blocks.

    The function maps each block ID with a non-zero return code to the failed
    set and logs one error when at least one block failed.
    """

    @patch("vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.kv_transfer.logger")
    def test_failed_block_selection_table(self, mock_logger: MagicMock):
        cases = [
            # (block_ids, ret_codes, expected_failed_set, error_logged)
            ([1, 2, 3, 4, 5], [0, 0, 0, 0, 0], set(), False),
            ([], [], set(), False),
            ([42], [0], set(), False),
            ([42], [1], {42}, True),
            ([1, 2, 3, 4, 5], [1, 2, 3, 4, 5], {1, 2, 3, 4, 5}, True),
            ([1, 2, 3, 4, 5], [0, 1, 0, 2, 0], {2, 4}, True),
            ([1, 2, 3], [0, -1, -2], {2, 3}, True),
            ([1000000, 2000000, 3000000], [0, 1, 0], {2000000}, True),
            ([10, 20, 30, 40, 50], [0, -1, 100, 0, 999], {20, 30, 50}, True),
            ([1, 1, 2, 2], [1, 1, 2, 2], {1, 2}, True),
            ([0, 1, 2], [1, 0, 0], {0}, True),
            ([100, 101, 102, 103, 104], [1, 1, 1, 0, 0], {100, 101, 102}, True),
        ]
        for block_ids, ret_codes, expected, logged in cases:
            with self.subTest(block_ids=block_ids, ret_codes=ret_codes):
                result = record_failed_blocks(block_ids, ret_codes)
                self.assertEqual(result, expected)
                if logged:
                    mock_logger.error.assert_called_once()
                    call_args = mock_logger.error.call_args[0]
                    self.assertIn("Failed to load blocks", call_args[0])
                    self.assertEqual(call_args[-1], expected)
                else:
                    mock_logger.error.assert_not_called()
                mock_logger.error.reset_mock()

    @patch("vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.kv_transfer.logger")
    def test_non_hybrid_single_block_semantics(self, mock_logger: MagicMock):
        """Non-hybrid callers still map one return code to one block."""
        result = record_failed_blocks([10, 11, 12], [0, 1, 0])
        self.assertEqual(result, {11})
        mock_logger.error.assert_called_once()


class TestAscendStoreConnector(unittest.TestCase):
    """Regression tests for connector-level load failure reporting."""

    def test_get_block_ids_with_load_errors_forwards_to_worker(self):
        connector = AscendStoreConnector.__new__(AscendStoreConnector)
        connector.connector_worker = MagicMock()
        connector.connector_worker.get_block_ids_with_load_errors.return_value = {3, 7}

        for layerwise, groups in ((False, 2), (True, 1)):
            connector.use_layerwise = layerwise
            connector.connector_worker.num_kv_cache_groups = groups
            self.assertEqual(connector.get_block_ids_with_load_errors(), {3, 7})


if __name__ == "__main__":
    unittest.main()
