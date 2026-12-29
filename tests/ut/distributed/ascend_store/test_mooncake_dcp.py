# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""DCP session ownership, publication and byte-exact shard restores."""

import unittest
from itertools import product
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

import tests.ut.distributed.ascend_store._mock_deps  # noqa: F401

# isort: split
import torch

from tests.ut.distributed.ascend_store import test_mooncake_hybrid as hybrid_tests
from tests.ut.distributed.ascend_store import test_mooncake_pipeline as pipeline_tests
from tests.ut.distributed.ascend_store.test_pool_worker import make_worker
from vllm_ascend.core.kv_cache_compat import CircularBufferSpec, KVCacheGroupSpec
from vllm_ascend.core.kv_cache_interface import AscendMLAAttentionSpec, AscendSlidingWindowMLASpec
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.metadata import LoadSpec, ReqMeta


class TestMooncakeDCP(unittest.TestCase):
    @patch.dict("os.environ", {"VLLM_PP_LAYER_PARTITION": "3,4"})
    def test_roundtrip_requires_every_head_and_dcp_shard(self):
        for tp, pcp, dcp, mla in (
            (2, 1, 2, True),
            (4, 2, 8, True),
            (2, 8, 16, True),
            (2, 4, 4, True),
            (4, 1, 2, False),
        ):
            with self.subTest(tp=tp, pcp=pcp, dcp=dcp, mla=mla):
                self.check_roundtrip(tp, pcp, dcp, mla)
                self.doCleanups()

    def check_roundtrip(self, tp, pcp, dcp, mla):
        store = hybrid_tests.MemoryRangeStore()
        workers = []
        for stage, pcp_rank, tp_rank in product(range(2), range(pcp), range(tp)):
            dcp_rank = pcp_rank if dcp == pcp else (pcp_rank * tp + tp_rank) % dcp
            worker, arrays = pipeline_tests.TestMooncakePipeline.make_stage(
                self,
                stage,
                store,
                hybrid=False,
                mla=mla,
                tp_size=tp,
                tp_rank=tp_rank,
                pcp_size=pcp,
                pcp_rank=pcp_rank,
                dcp_size=dcp,
                dcp_rank=dcp_rank,
            )
            for layer, array in enumerate(arrays.values()):
                array[:] = np.arange(array.size, dtype=np.uint8).reshape(array.shape) ^ np.uint8(
                    (stage * 67 + (dcp_rank if mla else tp_rank) * 41 + layer) % 256
                )
            workers.append((worker, arrays, {name: array.copy() for name, array in arrays.items()}))

        first = workers[0][0]
        scheduler = pipeline_tests.TestMooncakePipeline.make_scheduler(self, first, store)
        keys = scheduler._make_layerwise_hit_check_keys(0, b"h0".hex())
        writer_keys = [
            worker._make_layerwise_full_key(0, b"h0".hex())
            for worker, _, _ in workers
            if worker._is_layerwise_save_owner()
        ]
        self.assertEqual(len(set(keys)), 2 * dcp * (1 if mla else 2))
        self.assertCountEqual(writer_keys, keys)
        tokens = 2 * first.block_size
        written = set()
        for worker, _, _ in workers:
            save_request = ReqMeta(
                "save",
                token_len_chunk=tokens,
                block_ids=[1, 2],
                block_hashes=[b"h0", b"h1"],
                can_save=True,
                is_last_chunk=True,
            )
            pipeline_tests.TestMooncakePipeline.run_step(worker, save_request)
            if worker._is_layerwise_save_owner():
                written.add(worker._make_layerwise_full_key(0, b"h0".hex()))
            self.assertEqual(scheduler._query_layerwise_block_hits([keys]), [len(written) == len(keys)])
        for key in keys:
            store.complete.remove(key)
            self.assertEqual(scheduler._query_layerwise_block_hits([keys]), [False])
            store.complete.add(key)

        for worker, arrays, saved in workers:
            for array in arrays.values():
                array.fill(0)
            worker.kv_role = "kv_consumer"
            load_request = ReqMeta(
                "load",
                token_len_chunk=tokens,
                block_ids=[3, 4],
                block_hashes=[b"h0", b"h1"],
                load_spec=LoadSpec(0, tokens, can_load=True),
                is_last_chunk=True,
            )
            pipeline_tests.TestMooncakePipeline.run_step(worker, load_request)
            for name, array in arrays.items():
                np.testing.assert_array_equal(array[[3, 4]], saved[name][[1, 2]])
        self.assertFalse(store.open_reads)

    def test_stacked_dcp_v41_swa_has_one_writer_per_key(self):
        def make_rank(dcp, pcp_rank, tp_rank, version="deepseek_v41"):
            fields = dict(block_size=16, num_kv_heads=1, head_size=8, dtype=torch.float16)
            kv = AscendMLAAttentionSpec(**fields, model_version=version)
            swa = AscendSlidingWindowMLASpec(**fields, model_version=version, sliding_window=16, dcp_sharded=False)
            groups = [
                KVCacheGroupSpec(["model.layers.0.long_kv_cache", "model.layers.0.indexer.k_cache"], kv),
                KVCacheGroupSpec(["model.layers.0.state_cache"], CircularBufferSpec(**fields)),
                KVCacheGroupSpec(["model.layers.0.swa_cache"], swa),
            ]
            return make_worker(
                self,
                kv_cache_config=SimpleNamespace(num_blocks=8, kv_cache_groups=groups),
                use_layerwise=True,
                use_mla=True,
                num_layers=1,
                pp_partition=(1,),
                tp_size=2,
                tp_rank=tp_rank,
                pcp_size=2,
                pcp_rank=pcp_rank,
                dcp_size=dcp,
                dcp_rank=pcp_rank if dcp == 2 else pcp_rank * 2 + tp_rank,
            )

        with self.assertRaisesRegex(ValueError, "DCP-sharded"):
            make_rank(2, 0, 0, version="deepseek_v4")

        for dcp in (2, 4):
            with self.subTest(dcp=dcp):
                workers = [make_rank(dcp, pcp, tp) for pcp, tp in product(range(2), repeat=2)]
                scheduler = pipeline_tests.TestMooncakePipeline.make_scheduler(
                    self, workers[0], hybrid_tests.MemoryRangeStore()
                )
                self.assertEqual(workers[0].cacheable_group_ids, [0, 2])
                kv_keys = scheduler._make_layerwise_hit_check_keys(0, "ab")
                self.assertEqual(len(set(kv_keys)), dcp)
                self.assertCountEqual(
                    [w._make_layerwise_full_key(0, "ab") for w in workers if w._is_layerwise_save_owner(0)],
                    kv_keys,
                )

                hashes = ("00", "01", "02", "03")
                swa_keys = [key for h in hashes for key in scheduler._make_layerwise_hit_check_keys(2, h)]
                self.assertEqual(len(set(swa_keys)), len(hashes))
                writer_keys = []
                for worker in workers:
                    keys = [worker._make_layerwise_full_key(2, h) for h in hashes]
                    self.assertEqual(keys, swa_keys)
                    self.assertTrue(worker._is_layerwise_save_owner(2))
                    mask = worker._layerwise_save_mask(keys, 2)
                    self.assertIsNotNone(mask)
                    writer_keys.extend(key for key, owned in zip(keys, mask, strict=True) if owned)
                self.assertCountEqual(writer_keys, swa_keys)
                self.doCleanups()

    def test_inconsistent_dcp_rank_is_rejected(self):
        store = hybrid_tests.MemoryRangeStore()
        with self.assertRaisesRegex(ValueError, "DCP rank mapping mismatch"):
            pipeline_tests.TestMooncakePipeline.make_stage(
                self,
                0,
                store,
                hybrid=False,
                draft=False,
                mla=True,
                tp_rank=0,
                dcp_size=2,
                dcp_rank=1,
            )


if __name__ == "__main__":
    raise SystemExit(__import__("pytest").main([__file__, "-v"]))
