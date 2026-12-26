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
from types import SimpleNamespace

import numpy as np

import tests.ut.distributed.ascend_store._mock_deps  # noqa: F401, E402

from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.transfer_metadata import (
    RequestTransferState,
)


class TestRequestTransferState(unittest.TestCase):
    def test_from_legacy_fields_normalizes_and_copies_sequences(self):
        save_block_keys = ["k1"]
        load_block_keys = ("k2",)
        partial_load = [4]
        state = RequestTransferState.from_legacy_fields(
            save_block_keys=save_block_keys,
            load_block_keys=load_block_keys,
            load_keys=None,
            partial_save_gva_per_group=None,
            partial_load_gva_per_group=partial_load,
        )
        self.assertEqual(state.save_block_keys, ["k1"])
        self.assertIsNot(state.save_block_keys, save_block_keys)
        self.assertEqual(state.load_block_keys, ["k2"])
        self.assertIsInstance(state.load_block_keys, list)
        self.assertEqual(state.load_keys, [])
        self.assertEqual(state.partial_save_gva_per_group, [])
        self.assertEqual(state.partial_load_gva_per_group, [4])

    def test_from_tracker_defers_id_materialization(self):
        tracker = SimpleNamespace(
            block_gvas=[1, 2],
            block_gvas_by_group=[[3], [4]],
            gva_block_offset=5,
            allocated_block_ids_by_group=[[7, 8], [9]],
        )
        state = RequestTransferState.from_tracker(tracker)
        self.assertEqual(state.block_gvas_np.dtype, np.int64)
        self.assertEqual(state.block_gvas_np.tolist(), [1, 2])
        self.assertEqual([array.tolist() for array in state.block_gvas_by_group_np], [[3], [4]])
        self.assertEqual(state.gva_block_offset, 5)
        self.assertIs(state.ids_source, tracker.allocated_block_ids_by_group)
        self.assertIsNone(state.block_ids_by_group_np)
        self.assertIsNone(state.block_ids_np)

    def test_from_tracker_with_empty_arrays(self):
        tracker = SimpleNamespace(
            block_gvas=[],
            block_gvas_by_group=[],
            gva_block_offset=0,
            allocated_block_ids_by_group=[],
        )
        state = RequestTransferState.from_tracker(tracker)
        self.assertEqual(state.block_gvas_np.tolist(), [])
        self.assertIsNone(state.block_gvas_by_group_np)
        self.assertEqual(state.ids_source, [])

    def test_materialize_ids_for_grouped_empty_and_none_sources(self):
        state = RequestTransferState(ids_source=[[1, 2], [3]])
        state._materialize_ids()
        self.assertIsNone(state.ids_source)
        self.assertEqual([array.tolist() for array in state.block_ids_by_group_np], [[1, 2], [3]])
        self.assertEqual(state.block_ids_np.tolist(), [1, 2])

        empty = RequestTransferState(ids_source=[])
        empty._materialize_ids()
        self.assertIsNone(empty.ids_source)
        self.assertIsNone(empty.block_ids_by_group_np)
        self.assertEqual(empty.block_ids_np.tolist(), [])

        no_source = RequestTransferState()
        no_source._materialize_ids()
        self.assertIsNone(no_source.block_ids_by_group_np)
        self.assertIsNone(no_source.block_ids_np)

    def test_get_block_ids_array_materializes_and_falls_back(self):
        state = RequestTransferState(ids_source=[[1], [2]])
        self.assertEqual(state.get_block_ids_array(1).tolist(), [2])
        self.assertIsNone(state.ids_source)
        self.assertEqual(state.get_block_ids_array(0).tolist(), [1])
        self.assertEqual(state.get_block_ids_array(5).tolist(), [1])

        fallback = RequestTransferState(block_ids_np=np.array([9], dtype=np.int64))
        self.assertEqual(fallback.get_block_ids_array(3).tolist(), [9])
        self.assertIsNone(RequestTransferState().get_block_ids_array(0))

    def test_get_transfer_arrays_grouped_and_fallback_paths(self):
        state = RequestTransferState(
            ids_source=[[1], [2]],
            block_gvas_np=np.array([50], dtype=np.int64),
            block_gvas_by_group_np=[np.array([10]), np.array([20])],
            load_block_gvas_np=np.array([60], dtype=np.int64),
            load_block_gvas_by_group_np=[np.array([30]), np.array([40])],
        )
        ids, gvas = state.get_transfer_arrays(1, is_save=True)
        self.assertEqual(ids.tolist(), [2])
        self.assertEqual(gvas.tolist(), [20])
        ids, gvas = state.get_transfer_arrays(1, is_save=False)
        self.assertEqual(ids.tolist(), [2])
        self.assertEqual(gvas.tolist(), [40])

        ids, gvas = state.get_transfer_arrays(5, is_save=True)
        self.assertEqual(ids.tolist(), [1])
        self.assertEqual(gvas.tolist(), [50])
        ids, gvas = state.get_transfer_arrays(5, is_save=False)
        self.assertEqual(ids.tolist(), [1])
        self.assertEqual(gvas.tolist(), [60])

        no_group_gvas = RequestTransferState(
            ids_source=[[1], [2]],
            block_gvas_np=np.array([50], dtype=np.int64),
            load_block_gvas_np=np.array([60], dtype=np.int64),
        )
        ids, gvas = no_group_gvas.get_transfer_arrays(1, is_save=True)
        self.assertEqual(ids.tolist(), [1])
        self.assertEqual(gvas.tolist(), [50])
        ids, gvas = no_group_gvas.get_transfer_arrays(1, is_save=False)
        self.assertEqual(ids.tolist(), [1])
        self.assertEqual(gvas.tolist(), [60])


if __name__ == "__main__":
    unittest.main()
