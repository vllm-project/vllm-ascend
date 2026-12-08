# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Owner-map lookup checks that are independent of a model's layer types."""

import unittest
from types import SimpleNamespace

import tests.ut.distributed.ascend_store._mock_deps  # noqa: F401

# isort: split
from vllm_ascend.core.kv_cache_compat import FullAttentionSpec, KVCacheGroupSpec
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.backend import mooncake_layerwise
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.backend.mooncake_backend import MooncakeBackend


class TestLayerwiseOwnerMapBinding(unittest.TestCase):
    def test_global_unique_group_uses_its_real_pp_stage(self):
        config = self.make_config(4)
        cache = SimpleNamespace(
            kv_cache_groups=[
                KVCacheGroupSpec(
                    ["model.layers.0.kv"],
                    FullAttentionSpec(block_size=16, num_kv_heads=1, head_size=1, dtype="uint8"),
                ),
                KVCacheGroupSpec([], FullAttentionSpec(block_size=16, num_kv_heads=1, head_size=1, dtype="uint8")),
            ],
            pp_group_owner_stages={0: (0, 1, 2, 3), 1: (2,)},
        )
        builder = MooncakeBackend.bind_layerwise_keys(
            vllm_config=config,
            kv_cache_config=cache,
            model_name="model",
            use_hybrid=True,
            grouped_block_size=[16, 16],
        )
        keys = builder.make_hit_check_keys(1, "hash", 2)
        self.assertEqual(keys, [builder.make_full_key(1, "hash", head, 2) for head in range(2)])
        self.assertIn("@pp_rank:2@", keys[0])
        self.assertEqual(len(builder.make_hit_check_keys(0, "hash", 2)), 8)

    def test_empty_group_without_owner_fails_closed(self):
        config = self.make_config(2)
        group = KVCacheGroupSpec([], FullAttentionSpec(block_size=16, num_kv_heads=1, head_size=1, dtype="uint8"))
        with self.assertRaisesRegex(ValueError, "known PP owner"):
            mooncake_layerwise.validate_pp_groups(
                SimpleNamespace(kv_cache_groups=[group]),
                config.parallel_config,
                {},
            )

    @staticmethod
    def make_config(pp_size):
        return SimpleNamespace(
            parallel_config=SimpleNamespace(
                pipeline_parallel_size=pp_size,
                tensor_parallel_size=2,
                prefill_context_parallel_size=1,
                rank=0,
            ),
            model_config=SimpleNamespace(
                get_layers_start_end_indices=lambda p: ((0, 2), (2, 4), (4, 6), (6, 7))[
                    p.rank // p.tensor_parallel_size
                ],
                get_total_num_hidden_layers=lambda: 7,
                get_total_num_kv_heads=lambda: 1,
                compute_hash=lambda: "model-config",
                compile_factors=lambda: {"identity": "model-config"},
            ),
            cache_config=SimpleNamespace(
                block_size=16,
                cache_dtype="auto",
                compute_hash=lambda: "cache-config",
                compile_factors=lambda: {"identity": "cache-config"},
            ),
            speculative_config=None,
        )
