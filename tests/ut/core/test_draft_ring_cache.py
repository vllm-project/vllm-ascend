# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

import torch
from vllm.v1.core.block_pool import BlockPool
from vllm.v1.core.single_type_kv_cache_manager import CircularBufferManager

from tests.ut.core.test_paired_sfa_cache import make_config, make_specs
from tests.ut.kvpp_utils import make_layer_cache_configs
from vllm_ascend.ascend_config import resolve_draft_ring_cache
from vllm_ascend.core.kv_cache_compat import FullAttentionSpec, KVCacheGroupSpec
from vllm_ascend.core.kv_cache_config_builder import AscendKVCacheConfigBuilder
from vllm_ascend.core.kv_cache_interface import AscendDraftRingSpec, is_circular_kv_cache_spec
from vllm_ascend.models.kimi_k3.paired_sfa_cache import paired_sfa_cache_config, paired_sfa_cache_groups
from vllm_ascend.utils import vllm_version_is


class TestDraftRingCache(TestCase):
    def test_configuration_rejects_unsupported_modes(self):
        config = SimpleNamespace(
            additional_config={"enable_draft_ring_cache": True},
            speculative_config=SimpleNamespace(method="dspark"),
            model_config=SimpleNamespace(hf_config=SimpleNamespace(model_type="kimi_k31")),
            cache_config=SimpleNamespace(enable_prefix_caching=False),
            kv_transfer_config=None,
            parallel_config=SimpleNamespace(
                pipeline_parallel_size=1,
                prefill_context_parallel_size=1,
                decode_context_parallel_size=1,
            ),
        )
        self.assertTrue(resolve_draft_ring_cache(config))
        for obj, key, value in (
            (config, "model_config", None),
            (config.speculative_config, "method", "dflash"),
            (config.cache_config, "enable_prefix_caching", True),
            (config, "kv_transfer_config", object()),
            (config.parallel_config, "pipeline_parallel_size", 2),
            (config.parallel_config, "prefill_context_parallel_size", 2),
            (config.parallel_config, "decode_context_parallel_size", 2),
        ):
            with self.subTest(key=key), patch.object(obj, key, value), self.assertRaises(ValueError):
                resolve_draft_ring_cache(config)

    def test_paired_layout_and_scheduler_ownership(self):
        config, specs = make_config(), make_specs()
        config.speculative_config = SimpleNamespace(num_speculative_tokens=5)
        draft = FullAttentionSpec(
            block_size=1536,
            num_kv_heads=8,
            head_size=256,
            dtype=torch.bfloat16,
            is_draft=True,
            sliding_window=2048,
        )
        specs.update({f"draft.layers.{i}.attn": draft for i in range(5)})
        with patch(
            "vllm_ascend.models.kimi_k3.paired_sfa_cache.resolve_draft_ring_cache",
            return_value=True,
        ):
            groups = paired_sfa_cache_groups(config, specs)
            if not vllm_version_is("0.34.0"):
                native = AscendKVCacheConfigBuilder()._get_native_groups(config, make_layer_cache_configs(specs))
                self.assertIs(native[-1].manager_cls, CircularBufferManager)
        ring = groups[-1].kv_cache_spec
        self.assertIsInstance(ring, AscendDraftRingSpec)
        self.assertEqual(len(groups[-1].layer_names), 5)
        self.assertEqual(ring.block_size, 2304)
        self.assertEqual(ring.page_size_bytes, 2 * 2304 * 8 * 256 * 2)
        self.assertEqual(ring.max_num_blocks_per_req(config, 131072), 1)
        self.assertTrue(is_circular_kv_cache_spec(ring))
        self.assertFalse(ring.prefix_cacheable)
        self.assertEqual(ring.copy_with_new_block_size(128).ring_capacity, 2304)
        plan = paired_sfa_cache_config(config, groups, 32)
        draft_tensors = plan.kv_cache_tensors[-5:]
        self.assertEqual([t.block_stride for t in draft_tensors], [ring.page_size_bytes] * 5)
        self.assertEqual(len({t.offset for t in draft_tensors}), 5)

        pool = BlockPool(num_gpu_blocks=5, enable_caching=False, hash_block_size=128)
        layout = ring if vllm_version_is("0.34.0") else KVCacheGroupSpec(["draft"], ring)
        manager = CircularBufferManager(
            layout,
            pool,
            enable_caching=False,
            kv_cache_group_id=0,
            scheduler_block_size=128,
            needs_kv_cache_zeroing=False,
        )
        free = pool.get_num_free_blocks()
        owned = manager.allocate_new_blocks("request", 1, 1)
        self.assertEqual(len(owned), 1)
        for end in (2048, 2305, 65536, 131072):
            with self.subTest(end=end):
                self.assertEqual(manager.allocate_new_blocks("request", end, end), [])
                manager.remove_skipped_blocks("request", end)
                self.assertEqual(manager.req_to_blocks["request"], owned)
        manager.free("request")
        self.assertEqual(pool.get_num_free_blocks(), free)

    def test_full_history_draft_cannot_use_a_ring(self):
        config, specs = make_config(), make_specs()
        specs["draft.layers.0.attn"] = FullAttentionSpec(
            block_size=1536,
            num_kv_heads=8,
            head_size=128,
            dtype=torch.bfloat16,
            is_draft=True,
        )
        with (
            patch(
                "vllm_ascend.models.kimi_k3.paired_sfa_cache.resolve_draft_ring_cache",
                return_value=True,
            ),
            self.assertRaisesRegex(ValueError, "windowed GQA"),
        ):
            paired_sfa_cache_groups(config, specs)
