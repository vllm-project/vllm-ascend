# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Lock wire formats across the bound scheduler/worker key interface."""

import unittest
from copy import deepcopy
from itertools import product
from types import SimpleNamespace
from unittest.mock import patch

import tests.ut.distributed.ascend_store._mock_deps  # noqa: F401

# isort: split
import torch
from vllm.config.model import ModelConfig
from vllm.v1.core.single_type_kv_cache_manager import FullAttentionManager, MambaManager, SlidingWindowManager
from vllm.v1.kv_cache_interface import AttentionSpec, KVCacheConfig, KVCacheGroup, KVCacheStage, MambaSpec

from vllm_ascend.core.kv_cache_interface import (
    AscendIndexerKPoolSpec,
    AscendMLAAttentionSpec,
    AscendSFAIndexerCacheSpec,
)
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.backend import mooncake_layerwise
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.backend.memcache_backend import MemcacheBackend
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.backend.mooncake_backend import MooncakeBackend


class TestBoundLayerwiseKeys(unittest.TestCase):
    def test_attention_keys_share_pcp_replicas(self):
        for pp_size in (1, 2):
            for num_groups, backend_class in product((1, 2), (MooncakeBackend, MemcacheBackend)):
                with self.subTest(pp_size=pp_size, num_groups=num_groups, backend=backend_class.__name__):
                    config = self.make_config(pp_size)
                    cache = self.make_cache_config(num_groups)
                    builders = []
                    for pcp_size in (1, 2, 4):
                        config.parallel_config.prefill_context_parallel_size = pcp_size
                        builders.append(
                            backend_class.bind_layerwise_keys(
                                vllm_config=config,
                                kv_cache_config=cache,
                                model_name="model",
                                use_hybrid=num_groups > 1,
                                grouped_block_size=[16 * (g + 1) for g in range(num_groups)],
                            )
                        )
                    for group in range(num_groups):
                        for heads in (1, 2):
                            sets = []
                            for builder in builders:
                                keys = builder.make_hit_check_keys(group, "hash", heads)
                                writers = [
                                    builder.make_full_key(group, "hash", head, stage, pcp_rank)
                                    for stage in range(pp_size)
                                    for pcp_rank in range(builder.pcp_size)
                                    for head in range(heads)
                                ]
                                self.assertEqual(set(keys), set(writers))
                                self.assertEqual(len(keys), pp_size * heads)
                                self.assertEqual(len(set(keys)), len(keys))
                                sets.append(set(keys))
                            self.assertEqual(sets[0], sets[1])
                            self.assertEqual(sets[1], sets[2])

    def test_sharded_mamba_keys_isolate_pcp_topologies_without_scratch_blocks(self):
        config = self.make_config()
        config.parallel_config.tensor_parallel_size = 1
        cache = self.make_cache_config(2)
        mamba = MambaSpec(block_size=32, shapes=((4,),), dtypes=(torch.float32,))
        cache.kv_cache_groups[1] = self.make_group(
            ["model.layers.1.kv"], mamba, MambaManager, enable_prefix_caching=True
        )
        for backend_class in (MooncakeBackend, MemcacheBackend):
            with self.subTest(backend=backend_class.__name__):
                key_sets = []
                for pcp_size in (1, 2, 4):
                    config.parallel_config.prefill_context_parallel_size = pcp_size
                    builder = backend_class.bind_layerwise_keys(
                        vllm_config=config,
                        kv_cache_config=cache,
                        model_name="model",
                        use_hybrid=True,
                        grouped_block_size=[16, 32],
                    )
                    keys = builder.make_hit_check_keys(1, "hash", 1)
                    self.assertEqual(keys, [builder.make_full_key(1, "hash", 0, 0, rank) for rank in range(pcp_size)])
                    self.assertEqual(len(set(keys)), pcp_size)
                    key_sets.append(set(keys))
                self.assertFalse(key_sets[0] & key_sets[1] or key_sets[0] & key_sets[2] or key_sets[1] & key_sets[2])

    def test_dcp_keys_cover_all_workers_and_isolate_topologies(self):
        for pp_size in (1, 2):
            for num_groups in (1, 2):
                with self.subTest(pp_size=pp_size, num_groups=num_groups):
                    config = self.make_config(pp_size)
                    cache = self.make_cache_config(num_groups)
                    builders = []
                    for dcp_size in (1, 2, 4):
                        config.parallel_config.tensor_parallel_size = max(2, dcp_size)
                        config.parallel_config.decode_context_parallel_size = dcp_size
                        builders.append(
                            MooncakeBackend.bind_layerwise_keys(
                                vllm_config=config,
                                kv_cache_config=cache,
                                model_name="model",
                                use_hybrid=num_groups > 1,
                                grouped_block_size=[16 * (g + 1) for g in range(num_groups)],
                            )
                        )
                    for group in range(num_groups):
                        for heads in (1, 2):
                            sets = []
                            for builder in builders:
                                keys = builder.make_hit_check_keys(group, "hash", heads)
                                writers = [
                                    builder.make_full_key(group, "hash", head, stage, 0, dcp_rank)
                                    for stage in range(pp_size)
                                    for dcp_rank in range(builder.dcp_size)
                                    for head in range(heads)
                                ]
                                self.assertEqual(keys, writers)
                                self.assertEqual(len(set(keys)), pp_size * builder.dcp_size * heads)
                                sets.append(set(keys))
                            self.assertFalse(sets[0] & sets[1] or sets[0] & sets[2] or sets[1] & sets[2])

    def test_stacked_dcp_rejects_invalid_group_size(self):
        config = self.make_config()
        config.parallel_config.prefill_context_parallel_size = 4
        config.parallel_config.decode_context_parallel_size = 2
        with self.assertRaisesRegex(ValueError, "DCP must span"):
            MooncakeBackend.bind_layerwise_keys(
                vllm_config=config,
                kv_cache_config=self.make_cache_config(1),
                model_name="model",
                use_hybrid=False,
                grouped_block_size=[16],
            )

    def test_stacked_dcp_keys_isolate_topology_and_interleave(self):
        config = self.make_config()
        config.model_config.use_mla = True
        cache = self.make_cache_config(1)
        key_sets: list[set[str]] = []
        # TP2/PCP4 and TP4/PCP4 isolate TP with DCP and interleave fixed.
        for tp, pcp, interleave in ((4, 1, 16), (2, 2, 16), (2, 4, 16), (4, 4, 16), (2, 4, 8)):
            parallel = config.parallel_config
            parallel.tensor_parallel_size = tp
            parallel.prefill_context_parallel_size = pcp
            parallel.decode_context_parallel_size = 4
            parallel.cp_kv_cache_interleave_size = interleave
            builder = MooncakeBackend.bind_layerwise_keys(
                vllm_config=config,
                kv_cache_config=cache,
                model_name="model",
                use_hybrid=False,
                grouped_block_size=[64],
            )
            keys = set(builder.make_hit_check_keys(0, "hash", 1))
            self.assertEqual(len(keys), 4)
            if pcp > 1:
                self.assertTrue(all(key.startswith("model@mooncake-cp-v1:") for key in keys))
            self.assertTrue(all(keys.isdisjoint(other) for other in key_sets))
            key_sets.append(keys)

    def test_stacked_dcp_pp_writers_share_scheduler_namespace(self):
        config = self.make_config(pp_size=2)
        config.model_config.use_mla = True
        parallel = config.parallel_config
        parallel.prefill_context_parallel_size = 2
        parallel.decode_context_parallel_size = 4
        parallel.cp_kv_cache_interleave_size = 16
        tp_size = parallel.tensor_parallel_size
        dcp_size = parallel.decode_context_parallel_size

        num_layers = config.model_config.get_total_num_hidden_layers()
        layer_names = [f"model.layers.{layer}.kv" for layer in range(num_layers)]
        spec = AttentionSpec(block_size=16, num_kv_heads=1, head_size=1, dtype=torch.uint8)
        global_cache = SimpleNamespace(pipeline_stages=(), kv_cache_groups=[self.make_group(layer_names, spec)])
        block_sizes = [spec.block_size * dcp_size]

        def bind(vllm_config, kv_cache_config):
            return MooncakeBackend.bind_layerwise_keys(
                vllm_config=vllm_config,
                kv_cache_config=kv_cache_config,
                model_name="model",
                use_hybrid=False,
                grouped_block_size=block_sizes,
            )

        namespaces = []
        for split in (3, 4):
            partition = f"{split},{num_layers - split}"
            with patch.dict("os.environ", {"VLLM_PP_LAYER_PARTITION": partition}):
                scheduler_keys = bind(config, global_cache).make_hit_check_keys(0, "hash", 1)
                writer_keys: list[str] = []
                for stage, (start, stop) in enumerate(((0, split), (split, num_layers))):
                    worker_config = deepcopy(config)
                    worker_config.parallel_config.rank = stage * tp_size * parallel.prefill_context_parallel_size
                    worker_cache = SimpleNamespace(
                        pipeline_stages=(), kv_cache_groups=[self.make_group(layer_names[start:stop], spec)]
                    )
                    worker = bind(worker_config, worker_cache)
                    writer_keys.extend(
                        worker.make_full_key(0, "hash", 0, stage, pcp_rank=dcp_rank // tp_size, dcp_rank=dcp_rank)
                        for dcp_rank in range(dcp_size)
                    )

                self.assertCountEqual(writer_keys, scheduler_keys, msg=f"PP partition {partition}")
                namespace = scheduler_keys[0].split("@", 2)[1]
                self.assertTrue(namespace.startswith("mooncake-cp-v1:"))
                namespaces.append(namespace)

        self.assertNotEqual(namespaces[0], namespaces[1])

    def test_dcp_rejects_layer_sharded_kvpp(self):
        config = self.make_config()
        config.parallel_config.decode_context_parallel_size = 2
        config.additional_config = {"enable_kvpp": True}
        with self.assertRaisesRegex(ValueError, "layer-sharded caches"):
            MooncakeBackend.bind_layerwise_keys(
                vllm_config=config,
                kv_cache_config=self.make_cache_config(1),
                model_name="model",
                use_hybrid=False,
                grouped_block_size=[16],
            )

    def test_dcp_rejects_recurrent_align_state_groups(self):
        config = self.make_config()
        config.parallel_config.decode_context_parallel_size = 2
        mamba = MambaSpec(block_size=16, shapes=((4,),), dtypes=(torch.uint8,))
        cache = SimpleNamespace(
            kv_cache_groups=[
                self.make_group(
                    ["model.layers.0.state"], mamba, MambaManager, enable_prefix_caching=True, num_speculative_blocks=1
                )
            ]
        )
        with self.assertRaisesRegex(ValueError, "align-state"):
            MooncakeBackend.bind_layerwise_keys(
                vllm_config=config,
                kv_cache_config=cache,
                model_name="model",
                use_hybrid=True,
                grouped_block_size=[16],
            )

    def test_dcp_rejects_sliding_window_groups(self):
        config = self.make_config()
        config.parallel_config.decode_context_parallel_size = 2
        swa = AttentionSpec(block_size=16, num_kv_heads=1, head_size=1, dtype=torch.uint8)
        cache = SimpleNamespace(
            kv_cache_groups=[self.make_group(["model.layers.0.swa"], swa, SlidingWindowManager, sliding_window=16)]
        )
        with self.assertRaisesRegex(ValueError, "sliding-window"):
            MooncakeBackend.bind_layerwise_keys(
                vllm_config=config,
                kv_cache_config=cache,
                model_name="model",
                use_hybrid=True,
                grouped_block_size=[16],
            )

    def test_dcp_rejects_prefix_match_unit(self):
        config = self.make_config()
        config.parallel_config.decode_context_parallel_size = 2
        config.cache_config.prefix_match_unit = 16
        with self.assertRaisesRegex(ValueError, "prefix_match_unit"):
            MooncakeBackend.bind_layerwise_keys(
                vllm_config=config,
                kv_cache_config=self.make_cache_config(1),
                model_name="model",
                use_hybrid=False,
                grouped_block_size=[32],
            )

    def test_dcp_rejects_non_dcp_sharded_groups(self):
        config = self.make_config()
        config.parallel_config.decode_context_parallel_size = 2
        mamba = MambaSpec(block_size=16, shapes=((4,),), dtypes=(torch.uint8,))
        cache = SimpleNamespace(kv_cache_groups=[self.make_group(["model.layers.0.state"], mamba, MambaManager)])
        with self.assertRaisesRegex(ValueError, "DCP-sharded"):
            MooncakeBackend.bind_layerwise_keys(
                vllm_config=config,
                kv_cache_config=cache,
                model_name="model",
                use_hybrid=True,
                grouped_block_size=[32],
            )

    def test_dcp_rejects_put_step_smaller_than_dcp(self):
        config = self.make_config()
        config.parallel_config.tensor_parallel_size = 8
        config.parallel_config.decode_context_parallel_size = 2
        config.model_config.get_total_num_kv_heads = lambda: 8
        with self.assertRaisesRegex(ValueError, "put_step >= decode_context_parallel_size"):
            MooncakeBackend.bind_layerwise_keys(
                vllm_config=config,
                kv_cache_config=self.make_cache_config(1),
                model_name="model",
                use_hybrid=False,
                grouped_block_size=[32],
            )

    def test_dcp_accepts_gqa_put_step_covering_dcp(self):
        config = self.make_config()
        config.parallel_config.tensor_parallel_size = 4
        config.parallel_config.decode_context_parallel_size = 2
        config.model_config.get_total_num_kv_heads = lambda: 2
        builder = MooncakeBackend.bind_layerwise_keys(
            vllm_config=config,
            kv_cache_config=self.make_cache_config(1),
            model_name="model",
            use_hybrid=False,
            grouped_block_size=[32],
        )
        keys = builder.make_hit_check_keys(0, "hash", 2)
        self.assertEqual(len(keys), 4)
        self.assertEqual(len(set(keys)), 4)

    def test_dcp_rejects_mixed_block_size_granularity(self):
        config = self.make_config()
        config.parallel_config.decode_context_parallel_size = 2
        cache = SimpleNamespace(
            kv_cache_groups=[
                self.make_group(
                    [f"model.layers.{i}.kv"],
                    AttentionSpec(block_size=bs, num_kv_heads=1, head_size=1, dtype=torch.uint8),
                )
                for i, bs in enumerate((16, 24))
            ]
        )
        with self.assertRaisesRegex(ValueError, "multiple of the smallest block size"):
            MooncakeBackend.bind_layerwise_keys(
                vllm_config=config,
                kv_cache_config=cache,
                model_name="model",
                use_hybrid=True,
                grouped_block_size=[32, 48],
            )

    def test_kvpp_pcp_keys_share_attention_layout(self):
        config = self.make_config()
        config.parallel_config.prefill_context_parallel_size = 4
        config.additional_config = {"enable_kvpp": True}
        builder = MooncakeBackend.bind_layerwise_keys(
            vllm_config=config,
            kv_cache_config=self.make_cache_config(1),
            model_name="model",
            use_hybrid=False,
            grouped_block_size=[16],
        )
        keys = builder.make_hit_check_keys(0, "hash", 8)
        self.assertEqual(len(keys), 8)
        self.assertEqual(len(set(keys)), 8)
        self.assertNotIn("@pcp_size", keys[0])

    def test_kvpp_lookup_covers_every_owner_and_uses_separate_layout_keys(self):
        for pp_size in (1, 2):
            for num_groups in (1, 2):
                with self.subTest(pp_size=pp_size, num_groups=num_groups):
                    config = self.make_config(pp_size)
                    config.additional_config = {"enable_kvpp": True}
                    config.parallel_config.prefill_context_parallel_size = 1
                    cache = self.make_cache_config(num_groups)
                    args = dict(
                        vllm_config=config,
                        kv_cache_config=cache,
                        model_name="model",
                        use_hybrid=num_groups > 1,
                        grouped_block_size=[16 * (group + 1) for group in range(num_groups)],
                    )
                    kvpp_keys = MooncakeBackend.bind_layerwise_keys(**args)
                    config.additional_config = {"enable_kvpp": False}
                    replicated_keys = MooncakeBackend.bind_layerwise_keys(**args)
                    for group in range(num_groups):
                        owners = [
                            kvpp_keys.make_full_key(group, "hash", owner, stage)
                            for stage in range(pp_size)
                            for owner in range(2)
                        ]
                        self.assertEqual(kvpp_keys.make_hit_check_keys(group, "hash", 2), owners)
                        ordinary = replicated_keys.make_hit_check_keys(group, "hash", 1)
                        self.assertTrue(set(owners).isdisjoint(ordinary))

    @staticmethod
    def make_config(pp_size=1):
        return SimpleNamespace(
            parallel_config=SimpleNamespace(
                pipeline_parallel_size=pp_size,
                tensor_parallel_size=2,
                prefill_context_parallel_size=1,
                rank=0,
            ),
            model_config=SimpleNamespace(
                model="org/model",
                get_layers_start_end_indices=lambda p: ((0, 3), (3, 7))[
                    p.rank // (p.tensor_parallel_size * p.prefill_context_parallel_size)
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

    @staticmethod
    def make_group(names, spec, manager_cls=FullAttentionManager, **params):
        return KVCacheGroup.from_layers({name: manager_cls.layer_config(spec, **params) for name in names})

    @classmethod
    def make_cache_config(cls, num_groups):
        return SimpleNamespace(
            pipeline_stages=(),
            kv_cache_groups=[
                cls.make_group(
                    [f"model.layers.{group}.kv"],
                    AttentionSpec(block_size=16 * (group + 1), num_kv_heads=1, head_size=1, dtype=torch.uint8),
                )
                for group in range(num_groups)
            ],
        )

    def test_pp_pcp_namespace_uses_upstream_stage_ranks(self):
        reference = mooncake_layerwise.layerwise_topology_namespace(self.make_config(pp_size=2))
        with patch.dict("os.environ", {"VLLM_PP_LAYER_PARTITION": "3,4"}):
            for pcp_size, rank in product((2, 4), (0, 5, 17)):
                with self.subTest(pcp_size=pcp_size, rank=rank):
                    config = self.make_config(pp_size=2)
                    config.parallel_config.prefill_context_parallel_size = pcp_size
                    config.parallel_config.rank = rank
                    model = config.model_config
                    model.get_layers_start_end_indices = ModelConfig.get_layers_start_end_indices.__get__(model)
                    self.assertEqual(mooncake_layerwise.layerwise_topology_namespace(config), reference)
                    self.assertEqual(config.parallel_config.rank, rank)

    def test_wire_compatibility_and_all_stage_writer_keys(self):
        for backend_class in (MooncakeBackend, MemcacheBackend):
            for pp_size in (1, 2):
                for num_groups in (1, 2):
                    with self.subTest(backend=backend_class.__name__, pp_size=pp_size, num_groups=num_groups):
                        config = self.make_config(pp_size)
                        cache = self.make_cache_config(num_groups)
                        sizes = [16 * (group + 1) for group in range(num_groups)]
                        builder = backend_class.bind_layerwise_keys(
                            vllm_config=config,
                            kv_cache_config=cache,
                            model_name="model",
                            use_hybrid=num_groups > 1,
                            grouped_block_size=sizes,
                        )
                        namespace = mooncake_layerwise.layerwise_topology_namespace(config, cache)
                        layout = mooncake_layerwise.hybrid_layout_id(cache, 2, namespace=namespace)
                        for group in range(num_groups):
                            expected = []
                            for stage in range(pp_size):
                                for head in range(2):
                                    if backend_class is MemcacheBackend:
                                        group_tag = f"@{group}" if num_groups > 1 else ""
                                        stage_tag = f"@pp{stage}" if pp_size > 1 else ""
                                        key = f"model{group_tag}{stage_tag}@hash@{head}"
                                    elif num_groups > 1:
                                        stage_tag = f"@pp_rank:{stage}" if pp_size > 1 else ""
                                        key = (
                                            f"model@mooncake_hybrid_v1:{layout}{stage_tag}"
                                            f"@group:{group}@block:{sizes[group]}@hash@{head}"
                                        )
                                    else:
                                        stage_tag = f"@{namespace}@pp_rank:{stage}" if pp_size > 1 else ""
                                        key = f"model{stage_tag}@hash@{head}"
                                    expected.append(key)
                                    self.assertEqual(builder.make_full_key(group, "hash", head, stage), key)
                            self.assertEqual(builder.make_hit_check_keys(group, "hash", 2), expected)
                            # MLA replicas require only the saving head on each stage.
                            self.assertEqual(builder.make_hit_check_keys(group, "hash", 1), expected[::2])
                            self.assertEqual(builder.make_hit_check_keys(group, "hash", 0), [])

    def test_binding_snapshots_identity_and_does_not_rehash_on_lookup(self):
        for backend_class in (MooncakeBackend, MemcacheBackend):
            with self.subTest(backend=backend_class.__name__):
                config = self.make_config(2)
                cache = self.make_cache_config(2)
                sizes = [16, 32]
                builder = backend_class.bind_layerwise_keys(
                    vllm_config=config,
                    kv_cache_config=cache,
                    model_name="model",
                    use_hybrid=True,
                    grouped_block_size=sizes,
                )
                expected = builder.make_hit_check_keys(1, "hash", 2)
                # Neither caller-owned lists nor config objects remain live inputs.
                config.parallel_config.pipeline_parallel_size = 4
                sizes[1] = 64
                cache.kv_cache_groups[1].kv_cache_specs["model.layers.9.kv"] = next(
                    iter(cache.kv_cache_groups[1].kv_cache_specs.values())
                )
                with (
                    patch.object(mooncake_layerwise, "hybrid_layout_id", side_effect=AssertionError("rehash")),
                    patch.object(
                        mooncake_layerwise, "layerwise_topology_namespace", side_effect=AssertionError("rehash")
                    ),
                ):
                    self.assertEqual(builder.make_hit_check_keys(1, "hash", 2), expected)

    def test_mooncake_rejects_empty_pp_groups_at_binding(self):
        cache = self.make_cache_config(2)
        cache.kv_cache_groups[1].kv_cache_specs.clear()
        cache.pp_group_owner_stages = {}
        with self.assertRaisesRegex(ValueError, "known PP owner"):
            MooncakeBackend.bind_layerwise_keys(
                vllm_config=self.make_config(2),
                kv_cache_config=cache,
                model_name="model",
                use_hybrid=True,
                grouped_block_size=[16, 32],
            )

    def test_mooncake_distinguishes_layouts_and_groups(self):
        config = self.make_config()
        cache = self.make_cache_config(2)
        changed_cache = deepcopy(cache)
        changed_cache.kv_cache_groups[1].kv_cache_specs["model.layers.2.kv"] = next(
            iter(changed_cache.kv_cache_groups[1].kv_cache_specs.values())
        )
        builders = [
            MooncakeBackend.bind_layerwise_keys(
                vllm_config=config,
                kv_cache_config=c,
                model_name="model",
                use_hybrid=True,
                grouped_block_size=[16, 32],
            )
            for c in (cache, changed_cache)
        ]
        self.assertNotEqual(builders[0].make_full_key(0, "hash", 0, 0), builders[0].make_full_key(1, "hash", 0, 0))
        self.assertNotEqual(builders[0].make_full_key(1, "hash", 0, 0), builders[1].make_full_key(1, "hash", 0, 0))

    def test_stacked_cp_isolates_resolved_indexer_formats_and_matches_auto(self):
        mla_spec = AscendMLAAttentionSpec(block_size=16, num_kv_heads=1, head_size=576, dtype=torch.bfloat16)

        def make_cp_config(indexer_kv_dtype):
            cfg = self.make_config(pp_size=1)
            cfg.model_config.use_mla = True
            cfg.parallel_config.prefill_context_parallel_size = 2
            cfg.parallel_config.decode_context_parallel_size = 4
            cfg.parallel_config.cp_kv_cache_interleave_size = 16
            cfg.attention_config = SimpleNamespace(indexer_kv_dtype=indexer_kv_dtype)
            return cfg

        # DeepSeek V4: A5 resolves "auto" -> fp8+fp32 scale; A3 resolves "auto" -> int8+fp16 scale.
        dsv4_fp8 = AscendMLAAttentionSpec(
            block_size=16,
            num_kv_heads=1,
            head_size=128,
            dtype=torch.float8_e4m3fn,
            scale_dim=1,
            scale_dtype=torch.float32,
            tokens_per_state=4,
            model_version="deepseek_v4",
        )
        dsv4_int8 = AscendMLAAttentionSpec(
            block_size=16,
            num_kv_heads=1,
            head_size=128,
            dtype=torch.int8,
            scale_dim=1,
            scale_dtype=torch.float16,
            tokens_per_state=4,
            model_version="deepseek_v4",
        )
        cache_a5 = SimpleNamespace(
            pipeline_stages=(),
            kv_cache_groups=[
                self.make_group(["model.layers.0.mla"], mla_spec),
                self.make_group(["model.layers.0.indexer"], dsv4_fp8),
            ],
        )
        cache_a3 = SimpleNamespace(
            pipeline_stages=(),
            kv_cache_groups=[
                self.make_group(["model.layers.0.mla"], mla_spec),
                self.make_group(["model.layers.0.indexer"], dsv4_int8),
            ],
        )
        ns_a5_auto = mooncake_layerwise.stacked_cp_layout_namespace(make_cp_config("auto"), cache_a5, [64, 64])
        ns_a5_fp8 = mooncake_layerwise.stacked_cp_layout_namespace(make_cp_config("fp8"), cache_a5, [64, 64])
        ns_a3_auto = mooncake_layerwise.stacked_cp_layout_namespace(make_cp_config("auto"), cache_a3, [64, 64])
        ns_a3_int8 = mooncake_layerwise.stacked_cp_layout_namespace(make_cp_config("int8"), cache_a3, [64, 64])
        self.assertEqual(ns_a5_auto, ns_a5_fp8)
        self.assertEqual(ns_a3_auto, ns_a3_int8)
        self.assertNotEqual(ns_a5_auto, ns_a3_auto)

        # SFA models share one KV cache group between MLA and AscendSFAIndexerCacheSpec.
        sfa_specs = [
            AscendSFAIndexerCacheSpec(
                block_size=16,
                num_kv_heads=1,
                head_size=128,
                dtype=torch.float8_e4m3fn,
                scale_dim=1,
                scale_dtype=torch.float32,
                cache_sparse_li_c8=True,
            ),
            AscendSFAIndexerCacheSpec(
                block_size=16,
                num_kv_heads=1,
                head_size=128,
                dtype=torch.int8,
                scale_dim=1,
                scale_dtype=torch.float16,
                cache_sparse_li_c8=True,
            ),
            AscendSFAIndexerCacheSpec(
                block_size=16,
                num_kv_heads=1,
                head_size=128,
                dtype=torch.bfloat16,
                scale_dim=0,
                scale_dtype=torch.int8,
            ),
            AscendSFAIndexerCacheSpec(
                block_size=16,
                num_kv_heads=1,
                head_size=64,
                dtype=torch.uint8,
                scale_dim=4,
                scale_dtype=torch.float8_e8m0fnu,
                cache_sparse_li_c4=True,
            ),
        ]
        sfa_key_sets = []
        for idx_spec in sfa_specs:
            group = KVCacheGroup.from_layers(
                {
                    "model.layers.0.mla": FullAttentionManager.layer_config(mla_spec),
                    "model.layers.0.indexer": FullAttentionManager.layer_config(idx_spec),
                }
            )
            cache = SimpleNamespace(pipeline_stages=(), kv_cache_groups=[group], global_kv_cache_groups=(group,))
            builder = MooncakeBackend.bind_layerwise_keys(
                vllm_config=make_cp_config("auto"),
                kv_cache_config=cache,
                model_name="model",
                use_hybrid=False,
                grouped_block_size=[64],
            )
            keys = set(builder.make_hit_check_keys(0, "hash", 1))
            self.assertTrue(all(keys.isdisjoint(other) for other in sfa_key_sets))
            sfa_key_sets.append(keys)

        # Fallback when kv_cache_config is None still isolates explicit indexer_kv_dtype.
        fallback_ns = {
            mooncake_layerwise.stacked_cp_layout_namespace(make_cp_config(mode), None, [64])
            for mode in ("auto", "fp8", "int8", "bf16")
        }
        self.assertEqual(len(fallback_ns), 4)

    def test_pp_topology_namespace_isolates_indexer_formats_across_projected_stages(self):
        mla_spec = AscendMLAAttentionSpec(block_size=16, num_kv_heads=1, head_size=576, dtype=torch.bfloat16)

        def make_pp_config(indexer_kv_dtype):
            cfg = self.make_config(pp_size=2)
            cfg.attention_config = SimpleNamespace(indexer_kv_dtype=indexer_kv_dtype)
            return cfg

        def make_pp_caches(idx_spec):
            groups = [
                self.make_group(["model.layers.0.mla", "model.layers.3.mla"], mla_spec),
                self.make_group(["model.layers.3.indexer"], idx_spec),
            ]
            stages = (
                KVCacheStage(bytes_per_block=128, layers=frozenset(["model.layers.0.mla"])),
                KVCacheStage(bytes_per_block=128, layers=frozenset(["model.layers.3.mla", "model.layers.3.indexer"])),
            )
            scheduler = KVCacheConfig(
                num_blocks=1,
                kv_cache_tensors=[],
                kv_cache_groups=groups,
                global_kv_cache_groups=tuple(groups),
                pipeline_stages=stages,
            )
            stage0 = KVCacheConfig(
                num_blocks=1,
                kv_cache_tensors=[],
                kv_cache_groups=scheduler.stage_groups(stages[0].layers),
                global_kv_cache_groups=tuple(groups),
                pipeline_stages=stages,
            )
            stage1 = KVCacheConfig(
                num_blocks=1,
                kv_cache_tensors=[],
                kv_cache_groups=scheduler.stage_groups(stages[1].layers),
                global_kv_cache_groups=tuple(groups),
                pipeline_stages=stages,
            )
            return scheduler, stage0, stage1

        fp8_spec = AscendIndexerKPoolSpec(
            block_size=16,
            num_kv_heads=1,
            head_size=128,
            dtype=torch.float8_e4m3fn,
            scale_dim=1,
            scale_dtype=torch.float32,
            tokens_per_state=4,
        )
        int8_spec = AscendIndexerKPoolSpec(
            block_size=16,
            num_kv_heads=1,
            head_size=128,
            dtype=torch.int8,
            scale_dim=1,
            scale_dtype=torch.float16,
            tokens_per_state=4,
        )
        bf16_spec = AscendIndexerKPoolSpec(
            block_size=16,
            num_kv_heads=1,
            head_size=128,
            dtype=torch.bfloat16,
            scale_dim=0,
            scale_dtype=torch.int8,
            tokens_per_state=4,
        )

        sched_fp8, s0_fp8, s1_fp8 = make_pp_caches(fp8_spec)
        ns_fp8_auto = mooncake_layerwise.layerwise_topology_namespace(make_pp_config("auto"), sched_fp8)
        ns_fp8_explicit = mooncake_layerwise.layerwise_topology_namespace(make_pp_config("fp8"), sched_fp8)
        # Stage 0 has an empty projected indexer group; global_kv_cache_groups keeps parity.
        self.assertEqual(ns_fp8_auto, ns_fp8_explicit)
        self.assertEqual(ns_fp8_auto, mooncake_layerwise.layerwise_topology_namespace(make_pp_config("auto"), s0_fp8))
        self.assertEqual(ns_fp8_auto, mooncake_layerwise.layerwise_topology_namespace(make_pp_config("auto"), s1_fp8))

        sched_int8, _, _ = make_pp_caches(int8_spec)
        sched_bf16, _, _ = make_pp_caches(bf16_spec)
        ns_int8 = mooncake_layerwise.layerwise_topology_namespace(make_pp_config("auto"), sched_int8)
        ns_bf16 = mooncake_layerwise.layerwise_topology_namespace(make_pp_config("auto"), sched_bf16)
        self.assertEqual(len({ns_fp8_auto, ns_int8, ns_bf16}), 3)

        # Fallback without kv_cache_config still isolates explicit indexer_kv_dtype.
        fallback = {
            mooncake_layerwise.layerwise_topology_namespace(make_pp_config(mode))
            for mode in ("auto", "fp8", "int8", "bf16")
        }
        self.assertEqual(len(fallback), 4)

    def test_mooncake_hybrid_pp1_isolates_indexer_kv_formats(self):
        mla_spec = AscendMLAAttentionSpec(block_size=16, num_kv_heads=1, head_size=576, dtype=torch.bfloat16)

        def bind_for(indexer_kv_dtype, idx_spec):
            cfg = self.make_config(pp_size=1)
            cfg.attention_config = SimpleNamespace(indexer_kv_dtype=indexer_kv_dtype)
            cache = SimpleNamespace(
                pipeline_stages=(),
                kv_cache_groups=[
                    self.make_group(["model.layers.0.mla"], mla_spec),
                    self.make_group(["model.layers.0.indexer"], idx_spec),
                ],
            )
            return MooncakeBackend.bind_layerwise_keys(
                vllm_config=cfg,
                kv_cache_config=cache,
                model_name="model",
                use_hybrid=True,
                grouped_block_size=[16, 16],
            )

        fp8_spec = AscendIndexerKPoolSpec(
            block_size=16,
            num_kv_heads=1,
            head_size=128,
            dtype=torch.float8_e4m3fn,
            scale_dim=1,
            scale_dtype=torch.float32,
            tokens_per_state=4,
        )
        int8_spec = AscendIndexerKPoolSpec(
            block_size=16,
            num_kv_heads=1,
            head_size=128,
            dtype=torch.int8,
            scale_dim=1,
            scale_dtype=torch.float16,
            tokens_per_state=4,
        )
        bf16_spec = AscendIndexerKPoolSpec(
            block_size=16,
            num_kv_heads=1,
            head_size=128,
            dtype=torch.bfloat16,
            scale_dim=0,
            scale_dtype=torch.int8,
            tokens_per_state=4,
        )

        b_fp8_auto = bind_for("auto", fp8_spec)
        b_fp8_explicit = bind_for("fp8", fp8_spec)
        b_int8 = bind_for("int8", int8_spec)
        b_bf16 = bind_for("bf16", bf16_spec)

        self.assertEqual(b_fp8_auto.make_hit_check_keys(1, "hash", 1), b_fp8_explicit.make_hit_check_keys(1, "hash", 1))
        keys_fp8 = set(b_fp8_auto.make_hit_check_keys(1, "hash", 1))
        keys_int8 = set(b_int8.make_hit_check_keys(1, "hash", 1))
        keys_bf16 = set(b_bf16.make_hit_check_keys(1, "hash", 1))
        self.assertTrue(keys_fp8.isdisjoint(keys_int8))
        self.assertTrue(keys_fp8.isdisjoint(keys_bf16))
        self.assertTrue(keys_int8.isdisjoint(keys_bf16))
