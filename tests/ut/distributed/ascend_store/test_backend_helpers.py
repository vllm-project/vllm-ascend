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

import unittest

import numpy as np

import tests.ut.distributed.ascend_store._mock_deps  # noqa: F401, E402

from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.backend.base import (
    BatchResultShapeError,
    query_block_hits,
    require_aligned_batch_results,
)


class _FakeBackend:
    def __init__(self, responses):
        self.responses = list(responses)
        self.calls = []

    def batch_is_readable(self, keys):
        self.calls.append(list(keys))
        response = self.responses.pop(0)
        if isinstance(response, BaseException):
            raise response
        return response


class TestQueryBlockHits(unittest.TestCase):
    def test_empty_input_returns_one_result_per_block_without_backend_call(self):
        backend = _FakeBackend([])
        self.assertEqual(query_block_hits(backend, []), [])
        self.assertEqual(query_block_hits(backend, [[], []]), [True, True])
        self.assertEqual(backend.calls, [])

    def test_empty_block_alongside_non_empty_block_counts_as_hit(self):
        backend = _FakeBackend([[True]])
        self.assertEqual(query_block_hits(backend, [[], ["a"]]), [True, True])
        self.assertEqual(backend.calls, [["a"]])

    def test_all_shards_must_be_readable(self):
        backend = _FakeBackend([[True, True, False]])
        self.assertEqual(query_block_hits(backend, [["a", "b"], ["c"]]), [True, False])
        self.assertEqual(backend.calls, [["a", "b", "c"]])

    def test_batches_by_max_transfer_blocks(self):
        backend = _FakeBackend([[True, True], [False, True]])
        hits = query_block_hits(backend, [["a", "b"], ["c", "d"]], max_transfer_blocks=1)
        self.assertEqual(hits, [True, False])
        self.assertEqual(backend.calls, [["a", "b"], ["c", "d"]])

    def test_invalid_backend_results_are_treated_as_all_misses(self):
        keys_by_block = [["a", "b"], ["c"]]
        invalid_responses = [
            None,
            [True],
            [True, True, True, True],
            [True, 1, True],
            [True, np.bool_(True), True],
        ]
        for response in invalid_responses:
            with self.subTest(response=response):
                backend = _FakeBackend([response])
                self.assertEqual(query_block_hits(backend, keys_by_block), [False, False])


class TestRequireAlignedBatchResults(unittest.TestCase):
    def test_accepts_plain_integers_and_generators(self):
        self.assertEqual(require_aligned_batch_results("put", ["a", "b"], [3, 0]), [3, 0])
        self.assertEqual(require_aligned_batch_results("put", ["a", "b"], (value for value in (1, 2))), [1, 2])

    def test_accepts_non_plain_integral_values_and_converts_to_int(self):
        values = require_aligned_batch_results("put", ["a"], [np.int64(7)])
        self.assertEqual(values, [7])
        self.assertIs(type(values[0]), int)

    def test_rejects_missing_and_non_integer_results(self):
        cases = [
            ("none", None, ["a"], "returned 0 results for 1 keys"),
            ("bool", [True], ["a"], "non-integer batch results"),
            ("float", [1.5], ["a"], "non-integer batch results"),
            ("str", ["1"], ["a"], "non-integer batch results"),
            ("short", [1], ["a", "b"], "returned 1 results for 2 keys"),
            ("long", [1, 2], ["a"], "returned 2 results for 1 keys"),
        ]
        for name, results, keys, message in cases:
            with self.subTest(case=name):
                with self.assertRaisesRegex(BatchResultShapeError, message):
                    require_aligned_batch_results("put", keys, results)

    def test_rejects_non_iterable_results(self):
        with self.assertRaisesRegex(BatchResultShapeError, "non-integer batch results"):
            require_aligned_batch_results("put", ["a"], 5)

    def test_empty_keys_and_none_results_is_valid(self):
        self.assertEqual(require_aligned_batch_results("put", [], None), [])


if __name__ == "__main__":
    unittest.main()
