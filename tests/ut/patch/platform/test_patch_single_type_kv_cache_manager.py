# SPDX-License-Identifier: Apache-2.0
"""Exercise DFlash prefix reuse with native hybrid cache groups."""

from dataclasses import replace
from types import SimpleNamespace
from unittest import TestCase

import torch
from vllm.v1.core.kv_cache_utils import resolve_cache_hit_alignment_tokens, resolve_kv_cache_block_sizes
from vllm.v1.core.single_type_kv_cache_manager import (
    DFlashSlidingWindowManager,
    FullAttentionManager,
    MambaManager,
    SlidingWindowManager,
)
from vllm.v1.kv_cache_interface import AttentionSpec, KVCacheConfig, MambaSpec
from vllm.v1.kv_cache_layout import KVCacheLayout

from vllm_ascend.core.kv_cache_config_builder import AscendKVCacheConfigBuilder
from vllm_ascend.patch.platform.patch_kv_cache_coordinator import AscendHybridKVCacheCoordinator

DFLASH_BLOCK_SIZE = 4608
DFLASH_MATCH_UNIT = 64


def _plan_dflash_cache(unit=DFLASH_MATCH_UNIT, draft_block=DFLASH_BLOCK_SIZE):
    config = SimpleNamespace(
        speculative_config=SimpleNamespace(method="dflash"),
        cache_config=SimpleNamespace(
            enable_prefix_caching=True,
            prefix_match_unit=unit,
            block_size=DFLASH_BLOCK_SIZE,
            get_resolved_kv_cache_layout=lambda: KVCacheLayout.LBHNC,
        ),
        model_config=SimpleNamespace(
            supports_kv_cache_grouping=False, hf_config=SimpleNamespace(model_type="qwen3_5_text")
        ),
        scheduler_config=SimpleNamespace(disable_hybrid_kv_cache_manager=False),
        parallel_config=SimpleNamespace(decode_context_parallel_size=1),
        kv_transfer_config=None,
    )
    spec = AttentionSpec(block_size=DFLASH_BLOCK_SIZE, num_kv_heads=1, head_size=128, dtype=torch.bfloat16)
    window = replace(spec, block_size=draft_block, page_size_padded=spec.page_size_bytes)
    state = MambaSpec(block_size=DFLASH_BLOCK_SIZE, shapes=((spec.page_size_bytes,),), dtypes=(torch.uint8,))
    layers = {
        "target": FullAttentionManager.layer_config(spec),
        "draft": replace(DFlashSlidingWindowManager.layer_config(window, sliding_window=4096), is_draft=True),
        "gdn": MambaManager.layer_config(state, enable_prefix_caching=True),
    }
    groups = AscendKVCacheConfigBuilder().get_kv_cache_groups(config, layers, resolve_dcp_interleave=False)
    return config, KVCacheConfig(num_blocks=64, kv_cache_tensors=[], kv_cache_groups=groups)


class TestDFlashPrefixCache(TestCase):
    def _init_cache(self, draft_block=DFLASH_BLOCK_SIZE, lookahead=0, unit=DFLASH_MATCH_UNIT):
        config, cache = _plan_dflash_cache(unit, draft_block)
        sizes = resolve_kv_cache_block_sizes(cache, config)
        scheduler_block_size, hash_block_size = sizes
        alignment = resolve_cache_hit_alignment_tokens(cache, config, *sizes)
        if unit is not None:
            self.assertEqual(alignment, unit)
        self.coordinator = AscendHybridKVCacheCoordinator(
            kv_cache_config=cache,
            max_model_len=32768,
            max_in_flight_tokens=8192,
            enable_caching=True,
            enable_kv_cache_events=False,
            dcp_world_size=1,
            scheduler_block_size=scheduler_block_size,
            hash_block_size=hash_block_size,
            num_hash_lookahead_tokens=lookahead,
        )
        self.pool = self.coordinator.block_pool
        self.draft = next(m for m in self.coordinator.single_type_managers if isinstance(m, DFlashSlidingWindowManager))
        self.assertIs(type(self.draft), DFlashSlidingWindowManager)
        self.assertEqual(self.draft.cache_hit_alignment_tokens, alignment)
        self.hashes = [i.to_bytes(8, "big") for i in range(1, 9600 // hash_block_size + 1)]
        self.request = SimpleNamespace(
            request_id="prompt",
            num_prompt_tokens=6000,
            block_hashes=self.hashes[: 6000 // hash_block_size],
            shared_prefix_boundary=0,
        )

    def _lookup(self, limit=6199, length=6200):
        (blocks,), hit = self.draft.find_longest_cache_hit(
            self.hashes[: length // self.pool.hash_block_size],
            limit,
            [self.draft.kv_cache_group_id],
            self.pool,
            self.draft.block_size,
            self.draft.manager_config,
            self.draft.cache_hit_alignment_tokens,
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
        blocks, hit = self._lookup(limit=128, length=130)
        self.assertEqual(hit, 64)
        self.assertEqual(blocks, draft.req_to_blocks["prompt"][:1])

    def test_prefix_granularity(self):
        # Include non-powers of two and the native whole-block lookup.
        for unit in range(1, DFLASH_BLOCK_SIZE + 1):
            if DFLASH_BLOCK_SIZE % unit:
                continue
            with self.subTest(unit=unit):
                self._init_cache(unit=unit)
                draft = self.draft
                blocks = draft.allocate_new_blocks("prompt", 6000, 6000)
                draft.cache_blocks(self.request, 6000, replay_boundaries=())
                hit_blocks, hit = self._lookup()
                self.assertEqual(hit, 5999 // unit * unit)
                self.assertEqual(hit_blocks, blocks[:1] if hit == DFLASH_BLOCK_SIZE else blocks)

    def test_default_granularity(self):
        # Mixed pages can match at the GCD while scheduling still uses the LCM.
        for block, scheduler, alignment, hit in [
            (4608, 4608, 4608, 4608),
            (128, 4608, 128, 5888),
            (1024, 9216, 512, 5632),
        ]:
            with self.subTest(block=block):
                self._init_cache(draft_block=block, unit=None)
                self.assertEqual(self.coordinator.scheduler_block_size, scheduler)
                self.assertEqual(self.draft.cache_hit_alignment_tokens, alignment)
                self.draft.allocate_new_blocks("prompt", 6000, 6000)
                self.draft.cache_blocks(self.request, 6000, replay_boundaries=())
                self.assertEqual(self._lookup()[1], hit)

    def test_invalid_unit_and_regular_sliding_window(self):
        config, cache = _plan_dflash_cache(unit=100)
        with self.assertRaisesRegex(ValueError, "divisible"):
            resolve_kv_cache_block_sizes(cache, config)

        config.cache_config.prefix_match_unit = 64
        draft = next(g for g in cache.kv_cache_groups if "draft" in g.layer_names)
        draft.manager_config = SlidingWindowManager.config(sliding_window=4096)
        with self.assertRaisesRegex(ValueError, "SlidingWindowManager"):
            resolve_kv_cache_block_sizes(cache, config)

    def test_chunked_prompt_and_private_tail(self):
        self._init_cache()
        draft = self.draft
        source = draft.allocate_new_blocks("prompt", 6000, 6000)
        draft.cache_blocks(self.request, DFLASH_BLOCK_SIZE, retention_interval=0, replay_boundaries=())
        self.assertEqual(self._lookup()[1], DFLASH_BLOCK_SIZE)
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
            self.request, self.pool.get_new_blocks(1)[0], 5952, self.draft.kv_cache_group_id, DFLASH_BLOCK_SIZE
        )
        self.assertEqual(self._lookup(), ([], 0))
        # A longer request moves the window past the missing block.
        blocks, hit = self._lookup(limit=5952, length=9000)
        self.assertEqual(hit, 5952)
        self.assertEqual([block.is_null for block in blocks], [True, False])
        blocks, hit = self._lookup(limit=5952, length=16000)
        self.assertEqual(hit, 5952)
        self.assertEqual(blocks, [self.pool.null_block] * 2)
        self.draft.add_local_computed_blocks("long", blocks, hit, 0)
        self.assertEqual(self.draft.allocate_new_blocks("long", 16000, 16000), self.draft.req_to_blocks["long"][2:])
        self.assertTrue(self.draft.req_to_blocks["long"][1].is_null)

    def test_long_prefill_releases_old_draft_pages(self):
        self._init_cache()
        draft = self.draft
        for end in range(8192, 32769, 8192):
            draft.remove_skipped_blocks("long", end - 8192)
            draft.allocate_new_blocks("long", end, end)
        draft.remove_skipped_blocks("long", 32768)
        blocks = draft.req_to_blocks["long"]
        self.assertEqual([i for i, block in enumerate(blocks) if not block.is_null], [6, 7])

    def test_connector_reloads_short_draft_page(self):
        self._init_cache()
        self.request.num_prompt_tokens = 9600
        self.request.block_hashes = self.hashes
        draft_id = self.draft.kv_cache_group_id
        for manager in self.coordinator.single_type_managers:
            if manager is not self.draft:
                self.pool.cache_full_blocks(
                    self.request, self.pool.get_new_blocks(2), 0, 2, DFLASH_BLOCK_SIZE, manager.kv_cache_group_id
                )
        tail = self.pool.get_new_blocks(1)[0]
        self.pool.cache_partial_block(self.request, tail, 5504, draft_id, DFLASH_BLOCK_SIZE)
        if hasattr(self.pool, "new_step_starts"):
            self.pool.new_step_starts()

        # The target hit at 9216 is already scheduler-aligned. Rounding it
        # down cannot recover the missing draft tokens in the second page.
        blocks, hits = self.coordinator.find_longest_cache_hit_per_group(self.request.block_hashes, 9599, 9600)
        local = hits[self.coordinator.full_attention_group_id]
        external = 9600 - local
        self.draft.add_local_computed_blocks("decode", blocks[draft_id], local, external)
        self.draft.allocate_external_computed_blocks("decode", local, external, num_tokens_main_model=9600)
        self.assertIsNot(self.draft.req_to_blocks["decode"][1], tail)
        self.assertFalse(self.draft.req_to_blocks["decode"][1].is_null)
        self.assertEqual(hits, (DFLASH_BLOCK_SIZE,) * 3)

    def test_connector_partial_hits(self):
        # A lagging GDN state alone can be transferred independently. When
        # the draft lags, GDN has no checkpoint at the draft's 5504 boundary.
        for lagging in (MambaManager, DFlashSlidingWindowManager):
            with self.subTest(lagging=lagging):
                self._init_cache()
                expected = []
                for manager in self.coordinator.single_type_managers:
                    gid = manager.kv_cache_group_id
                    block, tail = self.pool.get_new_blocks(2)
                    self.pool.cache_full_blocks(self.request, [block], 0, 1, DFLASH_BLOCK_SIZE, gid)
                    end = 5504 if isinstance(manager, lagging) else 5952
                    self.pool.cache_partial_block(self.request, tail, end, gid, DFLASH_BLOCK_SIZE)
                    expected.append(end if lagging is MambaManager else DFLASH_BLOCK_SIZE)
                if hasattr(self.pool, "new_step_starts"):
                    self.pool.new_step_starts()
                blocks, hits = self.coordinator.find_longest_cache_hit_per_group(self.hashes, 6199, 6200)
                self.assertEqual(hits, tuple(expected))
                self.assertTrue(all(len(group) == (2 if lagging is MambaManager else 1) for group in blocks))
