# SPDX-License-Identifier: Apache-2.0
from dataclasses import replace
from unittest import TestCase

from vllm.v1.core.single_type_kv_cache_manager import FullAttentionManager, SlidingWindowManager
from vllm.v1.kv_cache_interface import KVCacheConfig, KVCacheGroup

from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.v1_rewrite.coordinator import Coordinator

from .fixtures import make_cache


class TestCoordinator(TestCase):
    def test_full_attention_tail_uses_the_cached_key_beyond_the_mamba_restart(self):
        coordinator = Coordinator(make_cache(hybrid=True), hash_block_size=4, scheduler_block_size=8)
        hashes = [bytes([end]) for end in range(4, 25, 4)]
        hits = {(0, hashes[3]), (0, hashes[5]), (1, hashes[4])}
        result = coordinator.lookup(hashes, local_tokens=8, end=24, num_request_tokens=25, external_hits=hits)

        self.assertEqual(result, (20, {0: 24}))
        self.assertEqual(coordinator.load_positions(hashes, 8, result, 25), {0: ((1, 16), (2, 24)), 1: ((2, 20),)})

    def test_sliding_window_keeps_reachable_pages_at_shared_and_retained_boundaries(self):
        spec = make_cache().kv_cache_groups[0].distinct_specs[0]
        full = FullAttentionManager.layer_config(replace(spec, block_size=16))
        window = SlidingWindowManager.layer_config(replace(spec, block_size=4), sliding_window=5)
        groups = [KVCacheGroup.from_layers({"full": full}), KVCacheGroup.from_layers({"window": window})]
        cache = KVCacheConfig(16, [], groups, prefix_cache_retention_interval=32, cache_hit_alignment_tokens=16)
        coordinator = Coordinator(cache, hash_block_size=4, scheduler_block_size=16)
        hashes = [bytes([end]) for end in range(4, 65, 4)]
        hits = {(0, block_hash) for block_hash in hashes[3::4]} | {(1, bytes([32]))}

        self.assertEqual(coordinator.lookup_positions(0, 64)[1], ((3, 16), (7, 32), (11, 48), (15, 64)))
        result = coordinator.lookup(hashes, 0, 64, 65, hits)
        self.assertEqual(result, (32, {}))
        self.assertEqual(coordinator.load_positions(hashes, 0, result, 65), {0: ((0, 16), (1, 32)), 1: ((7, 32),)})
        stores = coordinator.store_positions(0, 64, 65, shared_prefix_boundary=48, checkpoints={})
        self.assertEqual(stores[1], ((7, 32), (11, 48), (15, 64)))
