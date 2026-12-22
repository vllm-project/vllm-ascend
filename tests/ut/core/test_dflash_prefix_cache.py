# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
"""CPU regressions for vllm-project/vllm#67547 on the Ascend DFlash path."""

from dataclasses import replace
from types import SimpleNamespace
from unittest import TestCase

import torch
from vllm.v1.core.kv_cache_utils import resolve_cache_hit_alignment_tokens, resolve_kv_cache_block_sizes
from vllm.v1.core.single_type_kv_cache_manager import DFlashSlidingWindowManager, FullAttentionManager, MambaManager
from vllm.v1.kv_cache_interface import AttentionSpec, KVCacheConfig, MambaSpec
from vllm.v1.kv_cache_layout import KVCacheLayout

from vllm_ascend.core.kv_cache_config_builder import AscendKVCacheConfigBuilder
from vllm_ascend.patch.platform.patch_kv_cache_coordinator import AscendHybridKVCacheCoordinator

BLOCK = 4608
UNIT = 64


def _plan(unit=UNIT, method="dflash", draft_block=BLOCK):
    config = SimpleNamespace(
        speculative_config=SimpleNamespace(method=method),
        cache_config=SimpleNamespace(
            enable_prefix_caching=True,
            prefix_match_unit=unit,
            block_size=BLOCK,
            get_resolved_kv_cache_layout=lambda: KVCacheLayout.LBHNC,
        ),
        model_config=SimpleNamespace(
            supports_kv_cache_grouping=False, hf_config=SimpleNamespace(model_type="qwen3_5_text")
        ),
        scheduler_config=SimpleNamespace(disable_hybrid_kv_cache_manager=False),
        parallel_config=SimpleNamespace(decode_context_parallel_size=1),
        kv_transfer_config=None,
    )
    spec = AttentionSpec(block_size=BLOCK, num_kv_heads=1, head_size=128, dtype=torch.bfloat16)
    window = replace(spec, block_size=draft_block, page_size_padded=spec.page_size_bytes)
    state = MambaSpec(block_size=BLOCK, shapes=((spec.page_size_bytes,),), dtypes=(torch.uint8,))
    layers = {
        "target": FullAttentionManager.layer_config(spec),
        "draft": replace(DFlashSlidingWindowManager.layer_config(window, sliding_window=4096), is_draft=True),
        "gdn": MambaManager.layer_config(state, enable_prefix_caching=True),
    }
    groups = AscendKVCacheConfigBuilder().get_kv_cache_groups(config, layers, resolve_dcp_interleave=False)
    return config, KVCacheConfig(num_blocks=16, kv_cache_tensors=[], kv_cache_groups=groups)


class TestDFlashPrefixCache(TestCase):
    def _init_cache(self, draft_block=BLOCK, lookahead=0):
        config, cache = _plan(draft_block=draft_block)
        sizes = resolve_kv_cache_block_sizes(cache, config)
        self.assertEqual(sizes, (BLOCK, UNIT))
        self.assertEqual(resolve_cache_hit_alignment_tokens(cache, config, *sizes), UNIT)
        self.coordinator = AscendHybridKVCacheCoordinator(
            kv_cache_config=cache,
            max_model_len=32768,
            max_in_flight_tokens=8192,
            enable_caching=True,
            enable_kv_cache_events=False,
            dcp_world_size=1,
            scheduler_block_size=BLOCK,
            hash_block_size=UNIT,
            num_hash_lookahead_tokens=lookahead,
        )
        self.pool = self.coordinator.block_pool
        self.draft = next(m for m in self.coordinator.single_type_managers if isinstance(m, DFlashSlidingWindowManager))
        self.hashes = [i.to_bytes(8, "big") for i in range(1, 101)]
        self.request = SimpleNamespace(
            request_id="prompt", num_prompt_tokens=6000, block_hashes=self.hashes[:93], shared_prefix_boundary=0
        )

    def _lookup(self, limit=6199, length=6200):
        (blocks,), hit = self.draft.find_longest_cache_hit(
            self.hashes,
            limit,
            [self.draft.kv_cache_group_id],
            self.pool,
            BLOCK,
            self.draft.manager_config,
            UNIT,
            num_request_tokens=length,
        )
        return blocks, hit

    def test_small_draft_pages_and_hash_lookahead(self):
        # A draft may have 128-token physical blocks while the target uses 4608.
        self._init_cache(draft_block=128, lookahead=2)
        self.request.num_prompt_tokens = 129
        self.request.block_hashes = self.hashes[:2]
        draft = self.draft
        self.assertEqual(draft.block_size, 128)
        draft.allocate_new_blocks("prompt", 129, 129)
        draft.cache_blocks(self.request, 127, replay_boundaries=())
        (blocks,), hit = draft.find_longest_cache_hit(
            self.hashes[:2],
            128,
            [draft.kv_cache_group_id],
            self.pool,
            128,
            draft.manager_config,
            UNIT,
            num_request_tokens=130,
        )
        self.assertEqual(hit, 64)
        self.assertEqual(blocks, draft.req_to_blocks["prompt"][:1])

    def test_opt_in_only(self):
        for unit, method in [(None, "dflash"), (128, "dflash"), (64, "eagle3")]:
            with self.subTest(unit=unit, method=method):
                _, cache = _plan(unit, method)
                draft = next(g for g in cache.kv_cache_groups if "draft" in g.layer_names)
                self.assertIs(draft.manager_cls, DFlashSlidingWindowManager)
                self.assertEqual(draft.block_size, BLOCK)

    def test_chunked_prompt_and_private_tail(self):
        self._init_cache()
        draft = self.draft
        source = draft.allocate_new_blocks("prompt", 6000, 6000)
        draft.cache_blocks(self.request, BLOCK, retention_interval=0, replay_boundaries=())
        self.assertEqual(self._lookup()[1], BLOCK)
        draft.cache_blocks(self.request, 6000, retention_interval=0, replay_boundaries=())
        # Newer pools mark newly published blocks unmaterialized until the next step.
        if hasattr(self.pool, "new_step_starts"):
            self.pool.new_step_starts()
        blocks, hit = self._lookup()
        self.assertEqual(hit, 5952)
        self.assertEqual(blocks, source)
        self.assertEqual(self._lookup(limit=5800)[1], 5760)
        draft.add_local_computed_blocks("next", blocks, hit, 0)
        draft.allocate_new_blocks("next", 6200, 6200)
        self.assertIs(draft.req_to_blocks["next"][0], source[0])
        self.assertIsNot(draft.req_to_blocks["next"][1], source[1])
        self.assertIs(self._lookup()[0][-1], source[1])

    def test_window_hole_and_unread_null_tail(self):
        self._init_cache()
        # A tail alone cannot prove the first block still needed by the draft.
        self.pool.cache_partial_block(
            self.request, self.pool.get_new_blocks(1)[0], 5952, self.draft.kv_cache_group_id, BLOCK
        )
        self.assertEqual(self._lookup(), ([], 0))
        blocks, hit = self._lookup(limit=5952, length=16000)
        self.assertEqual(hit, 5952)
        self.assertEqual(blocks, [self.pool.null_block] * 2)
        self.draft.add_local_computed_blocks("long", blocks, hit, 0)
        self.assertEqual(self.draft.allocate_new_blocks("long", 16000, 16000), self.draft.req_to_blocks["long"][2:])
        self.assertTrue(self.draft.req_to_blocks["long"][1].is_null)

    def test_connector_reconciles_shorter_draft_tail(self):
        self._init_cache()
        for manager in self.coordinator.single_type_managers:
            gid = manager.kv_cache_group_id
            block, tail = self.pool.get_new_blocks(2)
            self.pool.cache_full_blocks(self.request, [block], 0, 1, BLOCK, gid)
            end = 5504 if manager is self.draft else 5952
            self.pool.cache_partial_block(self.request, tail, end, gid, BLOCK)
        if hasattr(self.pool, "new_step_starts"):
            self.pool.new_step_starts()
        blocks, hits = self.coordinator.find_longest_cache_hit_per_group(self.hashes, 6199, 6200)
        # GDN has no checkpoint at 5504. All groups can resume at 4608.
        self.assertEqual(hits, (BLOCK, BLOCK, BLOCK))
        self.assertTrue(all(len(group) == 1 for group in blocks))
