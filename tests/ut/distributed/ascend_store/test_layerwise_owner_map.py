# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Owner-map lookup checks that are independent of a model's layer types."""

import unittest
from dataclasses import replace
from types import SimpleNamespace

import tests.ut.distributed.ascend_store._mock_deps  # noqa: F401

# isort: split
from vllm.v1.kv_cache_interface import KVCacheConfig, KVCacheGroup, KVCacheStage

from vllm_ascend.core.kv_cache_compat import FullAttentionSpec, KVCacheGroupSpec
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.backend.memcache_backend import MemcacheBackend
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.backend.mooncake_backend import MooncakeBackend
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.cache_config import infer_group_block_sizes
from vllm_ascend.utils import vllm_version_is


class TestLayerwiseOwnerMapBinding(unittest.TestCase):
    def test_global_unique_group_uses_its_real_pp_stage(self):
        config = self.make_config(4)
        spec = FullAttentionSpec(block_size=16, num_kv_heads=1, head_size=1, dtype="uint8")
        owners = {0: (0, 1, 2, 3), 1: (2,)}
        if vllm_version_is("0.35.0"):
            caches = [
                SimpleNamespace(
                    kv_cache_groups=[KVCacheGroupSpec(["model.layers.0.kv"], spec), KVCacheGroupSpec([], spec)],
                    pp_group_owner_stages=owners,
                )
            ]
        else:
            from vllm.v1.core.single_type_kv_cache_manager import FullAttentionManager

            names = [f"model.layers.{i}.kv" for i in (0, 2, 4, 6)]
            groups = [
                KVCacheGroup(
                    dict.fromkeys(names, spec), FullAttentionManager.config(), 16, dcp_sharded=spec.dcp_sharded
                ),
                KVCacheGroup({"draft": spec}, FullAttentionManager.config(), 16, dcp_sharded=spec.dcp_sharded),
            ]
            stages = tuple(
                KVCacheStage(bytes_per_block=128, layers=frozenset([name, "draft"] if i == 2 else [name]))
                for i, name in enumerate(names)
            )
            scheduler = KVCacheConfig(
                num_blocks=1,
                kv_cache_tensors=[],
                kv_cache_groups=groups,
                global_kv_cache_groups=tuple(groups),
                pipeline_stages=stages,
            )
            caches = [
                scheduler,
                *(replace(scheduler, kv_cache_groups=scheduler.stage_groups(s.layers)) for s in stages),
            ]

        for backend in (MooncakeBackend, MemcacheBackend):
            lookups = []
            for cache in caches:
                sizes = infer_group_block_sizes(8, cache.kv_cache_groups)
                self.assertEqual(sizes, [16, 16])
                builder = backend.bind_layerwise_keys(
                    vllm_config=config,
                    kv_cache_config=cache,
                    model_name="model",
                    use_hybrid=True,
                    grouped_block_size=sizes,
                )
                self.assertEqual(builder.owner_stages, owners)
                keys = builder.make_hit_check_keys(1, "hash", 2)
                self.assertEqual(keys, [builder.make_full_key(1, "hash", head, 2) for head in range(2)])
                self.assertIn("@pp_rank:2@" if backend is MooncakeBackend else "@pp2@", keys[0])
                self.assertEqual(len(builder.make_hit_check_keys(0, "hash", 2)), 8)
                lookups.append(keys)
            for keys in lookups[1:]:
                self.assertEqual(keys, lookups[0])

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
