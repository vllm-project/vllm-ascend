# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""PCP x KVPP: owner-scoped layerwise keys, completeness and byte-exact restores."""

import unittest
from itertools import product

import numpy as np

import tests.ut.distributed.ascend_store._mock_deps  # noqa: F401

# isort: split
from tests.ut.distributed.ascend_store import test_mooncake_hybrid as hybrid_tests
from tests.ut.distributed.ascend_store import test_mooncake_pipeline as pipeline_tests
from tests.ut.distributed.kv_transfer.kv_connector_utils import create_request
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.metadata import LoadSpec, ReqMeta


class TestMooncakePCPKVPP(unittest.TestCase):
    def test_prefix_requires_every_stage_and_owner(self):
        # One persistent layer per owner. Non-owner layers use scratch storage.
        for tp, pcp, stages, enabled in ((2, 2, 1, True), (2, 4, 2, True), (2, 1, 2, False)):
            with self.subTest(tp=tp, pcp=pcp, stages=stages, enabled=enabled):
                self.check_roundtrip(tp, pcp, stages, enabled)
                self.doCleanups()

    def check_roundtrip(self, tp, pcp, stages, enabled):
        store = hybrid_tests.MemoryRangeStore()
        owners = tp * pcp if enabled else 1
        workers = []
        for stage, replica, head in product(range(stages), range(pcp), range(tp)):
            first = stage * owners
            worker, arrays = pipeline_tests.TestMooncakePipeline.make_stage(
                self,
                stage,
                store,
                hybrid=False,
                mla=True,
                use_kvpp=enabled,
                tp_size=tp,
                tp_rank=head,
                pcp_size=pcp,
                pcp_rank=replica,
                layers=range(first, first + owners),
                num_layers=owners,
                pp_partition=(owners,) * stages,
            )
            owner = replica * tp + head if enabled else 0
            owned = f"model.layers.{first + owner}.kv"
            # TP replicas share the same MLA data when KVPP is disabled.
            arrays[owned][:] = np.arange(arrays[owned].size, dtype=np.uint8).reshape(arrays[owned].shape) ^ (
                first + owner
            )
            workers.append((worker, arrays, owned, arrays[owned][[1, 2]].copy()))

        scheduler = pipeline_tests.TestMooncakePipeline.make_scheduler(self, workers[0][0], store)
        self.assertEqual(scheduler.kvpp_size, owners)
        lookup = create_request(1, num_tokens=33, block_size=16)
        hashes = lookup.block_hashes
        for i, (worker, _, _, _) in enumerate(workers):
            save = ReqMeta(
                "save", token_len_chunk=32, block_ids=[1, 2], block_hashes=hashes, can_save=True, is_last_chunk=True
            )
            pipeline_tests.TestMooncakePipeline.run_step(worker, save)
            if enabled:
                expected = 32 if i == len(workers) - 1 else 0
                self.assertEqual(scheduler.get_num_new_matched_tokens(lookup, 0)[0], expected)

        self.assertEqual(len(store.complete), 2 * stages * owners)
        self.assertEqual(scheduler.get_num_new_matched_tokens(lookup, 0)[0], 32)
        # Evict one shard after a hit. The next lookup must drop stale load plans
        # for a first-block miss, or retain just the complete first block.
        for key in sorted(store.complete):
            self.assertNotIn("@pcp_size", key)
            store.complete.remove(key)
            expected = 0 if hashes[0].hex() in key else 16
            self.assertEqual(scheduler.get_num_new_matched_tokens(lookup, 0)[0], expected)
            self.assertEqual(lookup.request_id in scheduler.load_specs, bool(expected))
            store.complete.add(key)

        for worker, arrays, owned, saved in workers:
            for array in arrays.values():
                array.fill(0)
            worker.kv_role = "kv_consumer"
            load = ReqMeta(
                "load",
                token_len_chunk=32,
                block_ids=[5, 6],
                block_hashes=hashes,
                load_spec=LoadSpec(0, 32, can_load=True),
                is_last_chunk=True,
            )
            pipeline_tests.TestMooncakePipeline.run_step(worker, load)
            for name, array in arrays.items():
                expected_bytes = np.zeros_like(array)
                if name == owned:
                    expected_bytes[[5, 6]] = saved
                np.testing.assert_array_equal(array, expected_bytes, err_msg=name)
        self.assertFalse(store.open_reads)
