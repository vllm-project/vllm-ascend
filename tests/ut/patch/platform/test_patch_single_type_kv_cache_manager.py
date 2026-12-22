# SPDX-License-Identifier: Apache-2.0

from dataclasses import replace
from types import SimpleNamespace
from unittest import TestCase

import torch
from vllm.v1.core.kv_cache_utils import resolve_kv_cache_block_sizes
from vllm.v1.core.single_type_kv_cache_manager import DFlashSlidingWindowManager, FullAttentionManager, MambaManager
from vllm.v1.kv_cache_interface import AttentionSpec, KVCacheConfig, KVCacheGroup, MambaSpec

from vllm_ascend.patch.platform.patch_kv_cache_coordinator import AscendHybridKVCacheCoordinator

TARGET = 0
DRAFT = 1
GDN = 2


def _plan_dflash_cache(unit=64, draft_block=4608):
    config = SimpleNamespace(
        cache_config=SimpleNamespace(enable_prefix_caching=True, prefix_match_unit=unit),
        parallel_config=SimpleNamespace(decode_context_parallel_size=1),
        kv_transfer_config=None,
    )
    spec = AttentionSpec(block_size=4608, num_kv_heads=1, head_size=128, dtype=torch.bfloat16)
    draft = DFlashSlidingWindowManager.layer_config(replace(spec, block_size=draft_block), sliding_window=4096)
    state = MambaSpec(block_size=4608, shapes=((1,),), dtypes=(torch.uint8,))
    groups = [
        KVCacheGroup.from_layers({"target": FullAttentionManager.layer_config(spec)}),
        KVCacheGroup.from_layers({"draft": replace(draft, is_draft=True)}),
        KVCacheGroup.from_layers({"gdn": MambaManager.layer_config(state, enable_prefix_caching=True)}),
    ]
    return config, KVCacheConfig(num_blocks=64, kv_cache_tensors=[], kv_cache_groups=groups)


class TestDFlashPrefixCache(TestCase):
    def _init_cache(self, unit=64, draft_block=4608, length=6000, lookahead=0):
        config, cache = _plan_dflash_cache(unit, draft_block)
        scheduler, granularity = resolve_kv_cache_block_sizes(cache, config)
        self.coordinator = AscendHybridKVCacheCoordinator(
            kv_cache_config=cache,
            max_model_len=16384,
            max_in_flight_tokens=8192,
            enable_caching=True,
            enable_kv_cache_events=False,
            dcp_world_size=1,
            scheduler_block_size=scheduler,
            hash_block_size=granularity,
            num_hash_lookahead_tokens=lookahead,
        )
        self.pool = self.coordinator.block_pool
        self.draft = self.coordinator.single_type_managers[DRAFT]
        self.request = SimpleNamespace(
            request_id="prompt",
            num_prompt_tokens=length,
            block_hashes=[i.to_bytes(8, "big") for i in range(1, length // granularity + 1)],
            shared_prefix_boundary=0,
        )

    def _lookup(self, limit, length):
        if hasattr(self.pool, "new_step_starts"):
            self.pool.new_step_starts()
        return self.coordinator.find_longest_cache_hit_per_group(self.request.block_hashes, limit, length)

    def _draft_hit(self, limit=5999, length=6000):
        blocks, hits = self._lookup(limit, length)
        return blocks[DRAFT], hits[DRAFT]

    def test_prefix_granularity(self):
        for unit, block, length, lookahead, expected in [
            (None, 4608, 6000, 0, 4608),
            (None, 1024, 6000, 0, 5632),
            (384, 4608, 6000, 0, 5760),
            (64, 128, 129, 2, 64),
        ]:
            with self.subTest(unit=unit, block=block):
                self._init_cache(unit, block, length, lookahead)
                self.draft.allocate_new_blocks("prompt", length, length)
                self.draft.cache_blocks(self.request, length - lookahead, replay_boundaries=())
                _, hit = self._draft_hit(length - 1, length)
                self.assertEqual(hit, expected)

    def test_chunked_prompt_and_private_tail(self):
        self._init_cache()
        draft = self.draft
        source = draft.allocate_new_blocks("prompt", 6000, 6000)
        draft.cache_blocks(self.request, 4608, retention_interval=0, replay_boundaries=())
        self.assertEqual(self._draft_hit()[1], 4608)
        draft.cache_blocks(self.request, 6000, retention_interval=0, replay_boundaries=())
        blocks, hit = self._draft_hit()
        self.assertEqual(hit, 5952)
        self.assertEqual(self._draft_hit(limit=5800)[1], 5760)
        draft.add_local_computed_blocks("next", blocks, hit, 0)
        draft.allocate_new_blocks("next", 6200, 6200)
        self.assertIs(draft.req_to_blocks["next"][0], source[0])
        self.assertIsNot(draft.req_to_blocks["next"][1], source[1])

    def test_window_hole_and_unread_null_tail(self):
        self._init_cache()
        tail = self.pool.get_new_blocks(1)[0]
        self.pool.cache_partial_block(self.request, tail, 5952, DRAFT, 4608)
        self.assertEqual(self._draft_hit()[1], 0)
        blocks, hit = self._draft_hit(5952, 9000)
        self.assertEqual(blocks, [self.pool.null_block, tail])
        self.assertEqual(hit, 5952)
        blocks, hit = self._draft_hit(5952, 16000)
        self.assertEqual(blocks, [self.pool.null_block] * 2)
        self.draft.add_local_computed_blocks("long", blocks, hit, 0)
        self.assertEqual(self.draft.allocate_new_blocks("long", 16000, 16000), self.draft.req_to_blocks["long"][2:])
        self.assertTrue(self.draft.req_to_blocks["long"][1].is_null)

    def test_connector_reloads_short_draft_page(self):
        self._init_cache(length=9600)
        for gid in (TARGET, GDN):
            self.pool.cache_full_blocks(self.request, self.pool.get_new_blocks(2), 0, 2, 4608, gid)
        tail = self.pool.get_new_blocks(1)[0]
        self.pool.cache_partial_block(self.request, tail, 5504, DRAFT, 4608)
        blocks, hits = self._lookup(9599, 9600)
        self.assertEqual(hits, (4608, 4608, 4608))
        local = hits[TARGET]
        self.draft.add_local_computed_blocks("decode", blocks[DRAFT], local, 9600 - local)
        self.draft.allocate_external_computed_blocks("decode", local, 9600 - local, num_tokens_main_model=9600)
        page = self.draft.req_to_blocks["decode"][1]
        self.assertIsNot(page, tail)
        self.assertFalse(page.is_null)
