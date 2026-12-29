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
from vllm.v1.core.single_type_kv_cache_manager import SlidingWindowManager

from tests.ut.distributed.ascend_store import test_mooncake_hybrid as hybrid_tests
from tests.ut.distributed.ascend_store import test_mooncake_pipeline as pipeline_tests
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.backend.mooncake_layerwise import replicated_window_groups
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.layerwise.pool_scheduler import LayerwiseKVPoolScheduler
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.metadata import LoadSpec, ReqMeta


class TestMooncakeDCP(unittest.TestCase):
    def test_replicated_window_layout(self):
        parallel = SimpleNamespace(
            tensor_parallel_size=1,
            pipeline_parallel_size=1,
            prefill_context_parallel_size=8,
            decode_context_parallel_size=8,
        )
        transfer = SimpleNamespace(kv_role="kv_producer", kv_connector_extra_config={})
        config = SimpleNamespace(parallel_config=parallel, kv_transfer_config=transfer)
        main = SimpleNamespace(
            ascend_layout_policy=SimpleNamespace(replicated_window_pooling=True), block_size=128, dcp_sharded=True
        )
        window = SimpleNamespace(manager_cls=SlidingWindowManager, dcp_sharded=False)
        plan = SimpleNamespace(kv_cache_groups=[main, window])
        for pcp, dcp in ((1, 1), (8, 1), (8, 8)):
            parallel.prefill_context_parallel_size = pcp
            parallel.decode_context_parallel_size = dcp
            self.assertEqual(replicated_window_groups(config, plan, [128 * dcp, 128]), {1})
        self.assertFalse(replicated_window_groups(config, plan, [1024, 1024]))
        parallel.decode_context_parallel_size = 4
        self.assertFalse(replicated_window_groups(config, plan, [512, 128]))
        parallel.decode_context_parallel_size = 8
        transfer.kv_connector_extra_config["layerwise_num_shared_buffers"] = 2
        self.assertFalse(replicated_window_groups(config, plan, [1024, 128]))
        transfer.kv_connector_extra_config.clear()
        transfer.kv_role = "kv_consumer"
        self.assertFalse(replicated_window_groups(config, plan, [1024, 128]))

    def test_resident_main_prefix_extends_remote_hit(self):
        scheduler = SimpleNamespace(
            block_key_hybrid=True,
            layerwise_keys=SimpleNamespace(replicated_windows={1}),
            layerwise_offload=False,
            _lookup_layerwise_with_coordinator=lambda request, length, local=0: length if local == 1024 else 0,
        )
        lookup = LayerwiseKVPoolScheduler._get_block_key_layerwise_hit_tokens
        self.assertEqual(lookup(scheduler, object(), 2048, 1024), 2048)
        scheduler.layerwise_offload = True
        self.assertEqual(lookup(scheduler, object(), 2048, 1024), 0)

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
