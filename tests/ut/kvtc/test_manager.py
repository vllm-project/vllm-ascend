# SPDX-License-Identifier: Apache-2.0
import unittest
from types import SimpleNamespace

import torch
from vllm.distributed.kv_transfer.kv_connector.factory import KVConnectorFactory
from vllm.distributed.kv_transfer.kv_connector.v1.base import KVConnectorRole
from vllm.v1.core.block_pool import BlockPool
from vllm.v1.core.kv_cache_manager import KVCacheManager
from vllm.v1.core.kv_cache_utils import make_block_hash_with_group_id
from vllm.v1.core.single_type_kv_cache_manager import FullAttentionManager
from vllm.v1.kv_cache_interface import AttentionSpec, KVCacheConfig, KVCacheGroup, KVCacheStage
from vllm.v1.simple_kv_offload.metadata import SimpleCPUOffloadWorkerMetadata


class TestKVTCManager(unittest.TestCase):
    def setUp(self):
        spec = AttentionSpec(block_size=16, num_kv_heads=1, head_size=64, dtype=torch.bfloat16)
        group = KVCacheGroup.from_layers({"layer": FullAttentionManager.layer_config(spec)})
        config = SimpleNamespace(
            kv_transfer_config=SimpleNamespace(
                kv_connector="AscendKVTCOffloadConnector",
                kv_connector_module_path="vllm_ascend.kvtc.kvtc_offload_connector",
                engine_id="test",
                kv_connector_extra_config=dict(
                    cpu_bytes_to_use=16 * spec.page_size_bytes,
                    kcr=2,
                    vcr=2,
                    svd_path="worker.pt",
                    sink_blocks=1,
                    window_blocks=1,
                    uncompressed_ratio=0.5,
                ),
            ),
            model_config=SimpleNamespace(dtype=torch.bfloat16, max_model_len=256),
            parallel_config=SimpleNamespace(
                world_size=2, decode_context_parallel_size=1, prefill_context_parallel_size=1, max_dcp_size=1
            ),
            cache_config=SimpleNamespace(
                prefix_cache_retention_interval=None, block_size=16, prefix_match_unit=None, enable_prefix_caching=True
            ),
            scheduler_config=SimpleNamespace(disable_hybrid_kv_cache_manager=False),
            max_in_flight_tokens=256,
            num_hash_lookahead_tokens=0,
            kv_events_config=None,
        )
        cache = KVCacheConfig(
            16, [], [group], pipeline_stages=(KVCacheStage(spec.page_size_bytes, frozenset({"layer"})),)
        )
        self.config = config
        self.cache = cache
        connector = KVConnectorFactory.create_connector(config, KVConnectorRole.SCHEDULER, cache)
        self.scheduler = connector.scheduler_manager
        self.pool = self.scheduler.cpu_block_pool
        self.request = SimpleNamespace(
            request_id="r",
            num_tokens=49,
            num_computed_tokens=48,
            num_output_placeholders=0,
            skip_reading_external_kv=False,
            kv_transfer_params=None,
            block_hashes=[b"a", b"b", b"c"],
        )
        self.gpu = BlockPool(16, True, 16)
        self.sources = self.gpu.get_new_blocks(3)
        for block, key in zip(self.sources, self.request.block_hashes):
            self.gpu._insert_block_hash(make_block_hash_with_group_id(key, 0), block, num_tokens=16)
        if hasattr(connector, "bind_kv_cache_manager"):
            manager = KVCacheManager.__new__(KVCacheManager)
            manager.block_pool = self.gpu
            connector.bind_kv_cache_manager(manager)
        else:
            connector.bind_gpu_block_pool(self.gpu)
        self.step = SimpleNamespace(
            scheduled_new_reqs=[],
            scheduled_cached_reqs=SimpleNamespace(req_ids=[], new_block_ids=[]),
            preempted_req_ids=set(),
        )

    def store(self):
        blocks = ([1, 2, 3],)
        self.scheduler.update_state_after_alloc(self.request, SimpleNamespace(get_block_ids=lambda: blocks), 0)
        self.step.scheduled_new_reqs = [SimpleNamespace(req_id="r", block_ids=blocks)]
        meta = self.scheduler.build_connector_meta(self.step)
        self.step.scheduled_new_reqs = []
        return meta

    def complete(self, event):
        self.scheduler.update_connector_output(
            SimpleNamespace(finished_recving=None, kv_connector_worker_meta=SimpleCPUOffloadWorkerMetadata({event: 1}))
        )

    def test_group_dcp_override_is_rejected(self):
        self.config.parallel_config.max_dcp_size = 2
        with self.assertRaisesRegex(ValueError, "PP=DCP=PCP=1"):
            type(self.scheduler)(self.config, self.cache, 1 << 20, scheduler_block_size=16, hash_block_size=16)

    def test_tp_publication_and_suffix_load(self):
        meta = self.store()
        raw = {
            pos
            for pos, bid in zip(meta.store_block_token_starts, meta.store_cpu_blocks)
            if bid >= self.scheduler.shift_threshold
        }
        self.assertEqual(raw, {0, 32})
        self.complete(meta.store_event)
        self.assertEqual(self.scheduler.get_num_new_matched_tokens(self.request, 0), (0, False))
        self.complete(meta.store_event)
        self.assertEqual(self.scheduler.get_num_new_matched_tokens(self.request, 16), (32, True))
        self.scheduler.update_state_after_alloc(self.request, SimpleNamespace(get_block_ids=lambda: ([1, 5, 6],)), 32)
        load = self.scheduler.build_connector_meta(self.step)
        self.assertEqual(load.load_gpu_blocks, [5, 6])
        self.assertEqual(load.load_block_token_starts, [16, 32])
        self.scheduler.request_finished(self.request, [])
        self.assertEqual(self.pool.get_num_free_blocks(), len(self.pool.blocks) - 3)
        self.scheduler.update_connector_output(SimpleNamespace(finished_recving={"r"}, kv_connector_worker_meta=None))
        self.assertEqual(self.pool.get_num_free_blocks(), len(self.pool.blocks) - 1)

    def test_reset_during_store_keeps_pins_until_last_rank(self):
        meta = self.store()
        self.complete(meta.store_event)
        self.assertFalse(self.scheduler.reset())
        self.assertEqual([b.ref_cnt for b in self.sources], [2, 2, 2])
        self.complete(meta.store_event)
        self.assertEqual([b.ref_cnt for b in self.sources], [1, 1, 1])
        self.assertEqual(self.scheduler.get_num_new_matched_tokens(self.request, 0), (0, False))
        self.assertTrue(self.scheduler.reset())

    def test_retry_releases_pins_and_recomputes_protected_suffix(self):
        meta = self.store()
        self.complete(meta.store_event)
        self.complete(meta.store_event)
        self.request.num_tokens = 33
        for _ in range(2):
            self.assertEqual(self.scheduler.get_num_new_matched_tokens(self.request, 0), (16, True))
        self.request.num_tokens = 16
        self.assertEqual(self.scheduler.get_num_new_matched_tokens(self.request, 0), (0, False))
        self.assertEqual(self.pool.get_num_free_blocks(), len(self.pool.blocks) - 1)

    def test_final_store_pins_until_both_workers_complete(self):
        blocks = ([1, 2, 3],)
        self.scheduler.update_state_after_alloc(self.request, SimpleNamespace(get_block_ids=lambda: blocks), 0)
        self.scheduler.request_finished_all_groups(self.request, blocks)
        self.gpu.free_blocks(self.sources)
        self.assertTrue(self.scheduler.has_pending_stores())
        self.assertFalse(self.gpu.reset_prefix_cache())
        meta = self.scheduler.build_connector_meta(self.step)
        self.complete(meta.store_event)
        self.assertTrue(self.scheduler.has_pending_stores())
        self.assertFalse(self.gpu.reset_prefix_cache())
        self.complete(meta.store_event)
        self.assertFalse(self.scheduler.has_pending_stores())
        self.assertTrue(self.gpu.reset_prefix_cache())
        self.assertEqual(self.scheduler.get_num_new_matched_tokens(self.request, 0), (48, True))
