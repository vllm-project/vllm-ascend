# SPDX-License-Identifier: Apache-2.0

from dataclasses import replace
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

import torch
from vllm.v1.core.kv_cache_manager import KVCacheManager
from vllm.v1.core.kv_cache_utils import resolve_kv_cache_block_sizes
from vllm.v1.core.single_type_kv_cache_manager import DFlashSlidingWindowManager, FullAttentionManager, MambaManager
from vllm.v1.kv_cache_interface import AttentionSpec, KVCacheConfig, KVCacheGroup, MambaSpec

import vllm_ascend.patch.platform.patch_single_type_kv_cache_manager  # noqa: F401
from tests.ut.distributed.kv_transfer.kv_connector_utils import create_request
from vllm_ascend.core.kv_cache_config_builder import AscendKVCacheConfigBuilder

DRAFT = 1


class TestDFlashPrefixCache(TestCase):
    def _init_cache(self, length, *, unit=64, draft_block=4608, shared_checkpoint=False):
        config = SimpleNamespace(
            cache_config=SimpleNamespace(enable_prefix_caching=True, prefix_match_unit=unit),
            parallel_config=SimpleNamespace(decode_context_parallel_size=1, max_dcp_size=1),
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
        builder = AscendKVCacheConfigBuilder()
        with patch.object(builder, "_get_native_groups", return_value=groups):
            groups = builder.get_kv_cache_groups(config, {}, resolve_dcp_interleave=False)
        cache = KVCacheConfig(
            num_blocks=64, kv_cache_tensors=[], kv_cache_groups=groups, prefix_cache_retention_interval=0
        )
        scheduler, granularity = resolve_kv_cache_block_sizes(cache, config)
        self.manager = KVCacheManager(
            kv_cache_config=cache,
            max_model_len=16384,
            scheduler_block_size=scheduler,
            hash_block_size=granularity,
            enable_mamba_shared_prefix_checkpoint=shared_checkpoint,
        )
        self.coordinator = self.manager.coordinator
        self.request = create_request(request_id=1, num_tokens=length, block_size=granularity)

    def test_default_mixed_blocks_keep_scheduler_alignment(self):
        self._init_cache(9600, unit=None, draft_block=1024)
        self.assertEqual(self.coordinator.hash_block_size, 512)
        self.assertEqual(self.coordinator.single_type_managers[DRAFT].cache_hit_alignment_tokens, 9216)

    def test_cold_mixed_blocks(self):
        self._init_cache(9600, unit=512, draft_block=1024)
        # The five skipped draft pages are not cached target tokens.
        _, hits = self.coordinator.find_longest_cache_hit_per_group(self.request.block_hashes, 9599, 9600)
        self.assertEqual(hits, (0, 5120, 0))
        self.assertEqual(self.manager.get_computed_blocks_for_connector(self.request)[1], 0)
        self.assertEqual(self.coordinator.scheduler_block_size, 9216)
        self.assertEqual(self.coordinator.single_type_managers[DRAFT].cache_hit_alignment_tokens, 512)

    def test_shared_checkpoint_with_lagging_gdn_then_draft(self):
        self._init_cache(6000, shared_checkpoint=True)
        junction = 5952
        # The first chunk saves GDN at 4608. Only attention caches the 5952 tail.
        self.assertIsNotNone(self.manager.allocate_slots(self.request, 4608))
        self.request.num_computed_tokens = 4608
        self.assertIsNotNone(self.manager.allocate_slots(self.request, 6000 - 4608))
        self.manager.free(self.request)
        self.coordinator.new_step_starts()
        request = create_request(request_id=1, num_tokens=7000, block_size=64)
        self.assertEqual(self.manager.get_computed_blocks_for_connector(request)[1:], (junction, 0, True))

        # Without an external load, rebuild the missing GDN checkpoint at the junction.
        blocks, hit, request.shared_prefix_boundary = self.manager.get_computed_blocks(request)
        self.assertEqual((hit, request.shared_prefix_boundary), (4608, junction))
        self.assertIsNotNone(self.manager.allocate_slots(request, junction - hit, hit, blocks))
        self.coordinator.new_step_starts()
        blocks, hit, _ = self.manager.get_computed_blocks(request)
        self.assertEqual(hit, junction)
        pool = self.manager.block_pool
        pool.evict_blocks({blocks.blocks[DRAFT][-1].block_id})

        # A shorter draft hit in the same page must preserve the shared boundary.
        tail = pool.get_new_blocks(1)[0]
        pool.cache_partial_block(request, tail, 5504, DRAFT, 4608)
        blocks, local, boundary, diverged = self.manager.get_computed_blocks_for_connector(request)
        self.assertEqual((local, boundary, diverged), (4608, junction, False))
        self.assertNotIn(tail, blocks.blocks[DRAFT])

    def test_find_longest_cache_hit_respects_max_length_within_partial_block(self):
        self._init_cache(9600, unit=64, draft_block=4608)
        pool = self.manager.block_pool

        # Cache a partial draft tail at 5504 (beyond max_length=4800) inside block 1.
        beyond_limit_tail = pool.get_new_blocks(1)[0]
        pool.cache_partial_block(self.request, beyond_limit_tail, 5504, DRAFT, 4608)

        blocks, hits = self.coordinator.find_longest_cache_hit_per_group(self.request.block_hashes, 4800, 9600)
        self.assertEqual(hits[DRAFT], 4608)
        self.assertNotIn(beyond_limit_tail, blocks[DRAFT])

        # A partial draft tail at the exact max_length=4800 boundary must still hit.
        at_limit_tail = pool.get_new_blocks(1)[0]
        pool.cache_partial_block(self.request, at_limit_tail, 4800, DRAFT, 4608)

        blocks, hits = self.coordinator.find_longest_cache_hit_per_group(self.request.block_hashes, 4800, 9600)
        self.assertEqual(hits[DRAFT], 4800)
        self.assertIn(at_limit_tail, blocks[DRAFT])
