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
from tests.ut.distributed.ascend_store.test_glm54_layerwise import _glm54_indexer_plan
from tests.ut.distributed.ascend_store.test_pool_worker import make_worker
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.backend.mooncake_backend import MooncakeBackend
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.layerwise.pool_scheduler import LayerwiseKVPoolScheduler
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.metadata import LoadSpec, ReqMeta


class TestMooncakeDCP(unittest.TestCase):
    def test_glm54_producer_restores_main_shards_and_replicated_window(self):
        for pcp_size, dcp_size in ((1, 1), (8, 1), (8, 8)):
            with self.subTest(pcp_size=pcp_size, dcp_size=dcp_size):
                self._glm54_roundtrip(pcp_size, dcp_size)

    def _glm54_roundtrip(self, pcp_size, dcp_size):
        class ThreadedRangeStore(hybrid_tests.MemoryRangeStore):
            def close(self):
                pass

        store = ThreadedRangeStore()
        plan = _glm54_indexer_plan(dcp_size)
        hashes = [f"h{i}".encode() for i in range(2 * dcp_size)]
        tokens = len(hashes) * 128
        # Two logical Main blocks, but only the last SWA page is still live.
        freed = [0] * (len(hashes) - 1)
        workers = {}
        for rank in reversed(range(pcp_size)):
            worker = make_worker(
                self,
                kv_role="kv_producer",
                use_layerwise=True,
                use_mla=True,
                cache_block_size=128,
                kv_cache_config=plan,
                pcp_size=pcp_size,
                pcp_rank=rank,
                dcp_size=dcp_size,
                dcp_rank=rank % dcp_size,
            )
            self.assertFalse(worker.layerwise_offload)
            worker.max_model_len = worker.vllm_config.model_config.max_model_len = tokens + 1
            worker.m_store = store
            self.addCleanup(worker.shutdown)
            # Distinct rank, block and layer bytes, with padding between pages.
            rng = np.random.default_rng(rank)
            pages = {}
            for group in plan.kv_cache_groups:
                for name, spec in group.kv_cache_specs.items():
                    width = spec.page_size_bytes
                    pages[name] = rng.integers(0, 256, (plan.num_blocks, width + 7), dtype=np.uint8)[:, :width]
            with patch.object(worker, "_align_kv_ptrs"):
                worker.register_kv_caches({name: (hybrid_tests.cpu_cache(page),) for name, page in pages.items()})
            save = ReqMeta(
                "save",
                token_len_chunk=tokens,
                block_ids_by_group=[[1, 2], [*freed, 3]],
                block_hashes=hashes,
                can_save=True,
                is_last_chunk=True,
            )
            pipeline_tests.TestMooncakePipeline.run_step(worker, save)
            worker.wait_for_previous_save()
            workers[rank] = (worker, pages)

        for group in (0, 1):
            reports = 0
            for worker, _ in workers.values():
                if worker._is_layerwise_save_owner(group):
                    mask = worker._layerwise_save_mask(["shared-block"], group)
                    reports += int(mask is None or mask[0])
            factor = workers[0][0].group_tp_replication_factors[group]
            self.assertEqual(reports * factor, pcp_size)

        self.assertEqual(len(store.complete), 2 * dcp_size + 1)
        with patch.object(MooncakeBackend, "create_scheduler_client", return_value=store):
            scheduler = LayerwiseKVPoolScheduler(workers[0][0].vllm_config, True, plan)
        request = SimpleNamespace(request_id="hit", block_hashes=hashes)
        hit_tokens = scheduler._get_block_key_layerwise_hit_tokens(request, tokens, 0)
        self.assertEqual(hit_tokens, tokens)
        # PCP replicas share rank zero's pages unless DCP shards Main.
        saved_main = [
            {name: workers[rank][1][name][[1, 2]] for name in plan.kv_cache_groups[0].layer_names}
            for rank in range(dcp_size)
        ]
        saved_window = workers[0][1]["model.layers.1.loop_kv"][3].copy()
        last = plan.num_blocks - 1
        for worker, pages in workers.values():
            expected = {name: np.zeros_like(page) for name, page in pages.items()}
            for name, data in saved_main[worker.dcp_rank].items():
                expected[name][[last, 4]] = data
            expected["model.layers.1.loop_kv"][last - 1] = saved_window
            for page in pages.values():
                page.fill(0)
            hit = ReqMeta(
                "hit",
                token_len_chunk=tokens,
                block_ids_by_group=[[last, 4], [*freed, last - 1]],
                block_hashes=hashes,
                load_spec=LoadSpec(0, hit_tokens, can_load=True),
                can_save=True,
                is_last_chunk=True,
            )
            pipeline_tests.TestMooncakePipeline.run_step(worker, hit)
            worker.wait_for_previous_save()
            for name, page in pages.items():
                np.testing.assert_array_equal(page, expected[name])
        self.assertFalse(store.open_reads)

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
