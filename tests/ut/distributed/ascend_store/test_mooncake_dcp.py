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
from tests.ut.distributed.ascend_store import test_mooncake_hybrid as hybrid_tests
from tests.ut.distributed.ascend_store import test_mooncake_pipeline as pipeline_tests
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.metadata import LoadSpec, ReqMeta


class TestMooncakeLayerwiseKvppDcp(unittest.TestCase):
    """The matrix records Mooncake layerwise DCP as incompatible with KVPP."""

    @staticmethod
    def _bind(dcp_size: int, enable_kvpp: bool):
        from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.backend.mooncake_backend import (
            MooncakeBackend,
        )

        vllm_config = SimpleNamespace(
            parallel_config=SimpleNamespace(
                prefill_context_parallel_size=1,
                decode_context_parallel_size=dcp_size,
                tensor_parallel_size=2,
            ),
            additional_config={"enable_kvpp": enable_kvpp},
            cache_config=None,
            model_config=SimpleNamespace(use_mla=True),
        )
        return MooncakeBackend.bind_layerwise_keys(
            vllm_config=vllm_config,
            kv_cache_config=None,
            model_name="model",
            use_hybrid=False,
            grouped_block_size=[128],
        )

    MESSAGE = "Mooncake layerwise DCP does not support enable_kvpp layer-sharded caches"

    def test_dcp_with_kvpp_is_rejected(self):
        with self.assertRaisesRegex(ValueError, self.MESSAGE):
            self._bind(dcp_size=2, enable_kvpp=True)

    def test_the_rejection_needs_both_dcp_and_kvpp(self):
        # Either one alone must not produce this error. Both combinations stop
        # later for unrelated reasons here, so only the message is asserted.
        for dcp_size, enable_kvpp in ((2, False), (1, True)):
            with self.subTest(dcp_size=dcp_size, enable_kvpp=enable_kvpp):
                try:
                    self._bind(dcp_size=dcp_size, enable_kvpp=enable_kvpp)
                except Exception as error:  # noqa: BLE001 - any other failure is fine
                    self.assertNotIn(self.MESSAGE, str(error))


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
