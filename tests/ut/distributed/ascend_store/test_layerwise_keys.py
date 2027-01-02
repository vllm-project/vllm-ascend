# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Lock wire formats across the bound scheduler/worker key interface."""

import unittest
from copy import deepcopy
from dataclasses import replace
from itertools import product
from unittest.mock import patch

import tests.ut.distributed.ascend_store._mock_deps  # noqa: F401
from tests.ut.distributed.ascend_store.cache_config_helpers import make_vllm_config

# isort: split
import torch
from vllm.config import AttentionConfig
from vllm.v1.core.single_type_kv_cache_manager import FullAttentionManager, MambaManager, SlidingWindowManager
from vllm.v1.kv_cache_interface import AttentionSpec, KVCacheConfig, KVCacheGroup, KVCacheStage, MambaSpec

from vllm_ascend.core.kv_cache_interface import AscendMLAAttentionSpec, AscendSFAIndexerCacheSpec
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.backend import mooncake_layerwise
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.backend.layerwise_keys import (
    layerwise_cp_layout_digest,
    resolved_kv_cache_dtype_signatures,
)
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.backend.memcache_backend import MemcacheBackend
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.backend.mooncake_backend import MooncakeBackend
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.cache_config import infer_kv_head_put_step


class TestBoundLayerwiseKeys(unittest.TestCase):
    def test_attention_keys_share_pcp_replicas(self):
        for pp_size in (1, 2):
            for num_groups, backend_class in product((1, 2), (MooncakeBackend, MemcacheBackend)):
                with self.subTest(pp_size=pp_size, num_groups=num_groups, backend=backend_class.__name__):
                    config = make_vllm_config(pp_size=pp_size)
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
        cache = self.make_hybrid_mamba_cache(tp_replicated=False)
        for backend_class in (MooncakeBackend, MemcacheBackend):
            with self.subTest(backend=backend_class.__name__):
                key_sets = []
                for pcp_size in (1, 2, 4):
                    builder = self.bind_keys(backend_class, tp=1, pcp=pcp_size, cache=cache)
                    keys = builder.make_hit_check_keys(1, "hash", 1)
                    self.assertEqual(keys, [builder.make_full_key(1, "hash", 0, 0, rank) for rank in range(pcp_size)])
                    self.assertEqual(len(set(keys)), pcp_size)
                    key_sets.append(set(keys))
                self.assertFalse(key_sets[0] & key_sets[1] or key_sets[0] & key_sets[2] or key_sets[1] & key_sets[2])

    def test_dcp_keys_cover_all_workers_and_isolate_topologies(self):
        for pp_size in (1, 2):
            for num_groups in (1, 2):
                with self.subTest(pp_size=pp_size, num_groups=num_groups):
                    config = make_vllm_config(pp_size=pp_size)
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

    def test_stacked_dcp_rejects_invalid_topology(self):
        cache = self.make_cache_config(1)
        for name, backend_class, pattern in (
            ("mooncake_dcp_lt_pcp", MooncakeBackend, "DCP must span"),
            ("memcache_dcp_lt_pcp", MemcacheBackend, "Stacked DCP must span"),
        ):
            config = make_vllm_config(tp_size=2, pcp_size=4, dcp_size=1, interleave=16, use_mla=True)
            # Bypass ParallelConfig validation to exercise backend defense-in-depth checks.
            config.parallel_config.decode_context_parallel_size = 2
            with self.subTest(case=name), self.assertRaisesRegex(ValueError, pattern):
                backend_class.bind_layerwise_keys(
                    vllm_config=config,
                    kv_cache_config=cache,
                    model_name="model",
                    use_hybrid=False,
                    grouped_block_size=[32],
                )
        cases = (
            ("mooncake_non_mla", MooncakeBackend, dict(tp=2, pcp=2, dcp=2, use_mla=False), "use_mla=True"),
            (
                "memcache_multi_kv_head_gqa",
                MemcacheBackend,
                dict(tp=2, pcp=2, dcp=4, use_mla=False, num_kv_heads=8),
                "single TP-replicated KV head",
            ),
        )
        for name, backend_class, kwargs, pattern in cases:
            with self.subTest(case=name), self.assertRaisesRegex(ValueError, pattern):
                self.bind_keys(backend_class, interleave=16, **kwargs)

    def test_stacked_dcp_keys_isolate_topology_and_interleave(self):
        cache = self.make_cache_config(1)
        # TP2/PCP4 and TP4/PCP4 isolate TP with DCP and interleave fixed.
        # Standalone PCP=1 DCP retains the legacy MemCache shared-region wire key;
        # stacked PCP>1 DCP isolates every shard and topology under the CP namespace.
        topologies = ((4, 1, 16), (2, 2, 16), (2, 4, 16), (4, 4, 16), (2, 4, 8))
        for backend_class, expected_ns in ((MooncakeBackend, "mooncake-cp-v1:"), (MemcacheBackend, "memcache-cp-v3:")):
            with self.subTest(backend=backend_class.__name__):
                key_sets: list[set[str]] = []
                for tp, pcp, interleave in topologies:
                    builder = self.bind_keys(
                        backend_class, tp=tp, pcp=pcp, dcp=4, interleave=interleave, use_mla=True, cache=cache
                    )
                    keys = set(builder.make_hit_check_keys(0, "hash", 1))
                    if backend_class is MemcacheBackend and pcp == 1:
                        self.assertEqual(keys, {"model@hash@0"})
                    else:
                        self.assertEqual(len(keys), 4)
                        if pcp > 1:
                            self.assertTrue(all(expected_ns in key for key in keys))
                            self.assertEqual(
                                {builder.make_full_key(0, "hash", 0, 0, r % pcp, r) for r in range(4)},
                                keys,
                            )
                            # Multi-head PCP-axis DCP (DCP == PCP) yields distinct keys per (head, dcp_rank).
                            if backend_class is MemcacheBackend and pcp == 4:
                                multi_head_keys = builder.make_hit_check_keys(0, "hash", 2)
                                self.assertEqual(len(multi_head_keys), 8)
                                self.assertEqual(len(set(multi_head_keys)), 8)
                    self.assertTrue(all(keys.isdisjoint(other) for other in key_sets))
                    key_sets.append(keys)

    def test_memcache_stacked_dcp_mamba_group_keys(self):
        # Replicated Mamba (e.g. PLE) is excluded from DCP sharding and omits @dcp_rank:.
        builder = self.bind_keys(
            MemcacheBackend,
            tp=2,
            pcp=2,
            dcp=4,
            interleave=16,
            use_mla=True,
            cache=self.make_hybrid_mamba_cache(tp_replicated=True),
        )
        self.assertEqual(builder.dcp_sharded_group_ids, {0})
        self.assertEqual(len(builder.make_hit_check_keys(0, "hash", 1)), 4)
        state_keys = builder.make_hit_check_keys(1, "hash", 2)
        self.assertEqual(len(state_keys), 2)
        self.assertTrue(all("@dcp_rank:" not in key for key in state_keys))

        # Head-sharded Mamba under TP=2, PCP=2, DCP=2 uses memcache-cp-v3 so
        # zero-offset readers never reuse old v2 multi-shard offset objects.
        v3_builder = self.bind_keys(
            MemcacheBackend,
            tp=2,
            pcp=2,
            dcp=2,
            interleave=16,
            use_mla=True,
            cache=self.make_hybrid_mamba_cache(tp_replicated=False),
        )
        v3_state_keys = v3_builder.make_hit_check_keys(1, "hash", 2)
        self.assertEqual(len(v3_state_keys), 4)
        self.assertTrue(all("@layout:memcache-cp-v3:" in key for key in v3_state_keys))
        self.assertTrue(all("@pcp_size:2@pcp_rank:" in key and "@dcp_rank:" not in key for key in v3_state_keys))

    def test_stacked_dcp_pp_writers_share_scheduler_namespace(self):
        config = make_vllm_config(pp_size=2, tp_size=2, pcp_size=2, dcp_size=4, interleave=16, use_mla=True)
        parallel = config.parallel_config
        tp_size = parallel.tensor_parallel_size
        dcp_size = parallel.decode_context_parallel_size

        num_layers = config.model_config.get_total_num_hidden_layers()
        layer_names = [f"model.layers.{layer}.kv" for layer in range(num_layers)]
        spec = AttentionSpec(block_size=16, num_kv_heads=1, head_size=1, dtype=torch.uint8)
        global_cache = self.make_kv_cache(self.make_group(layer_names, spec))
        block_sizes = [spec.block_size * dcp_size]

        for backend_class, expected_prefix in (
            (MooncakeBackend, "mooncake-cp-v1:"),
            (MemcacheBackend, "memcache-cp-v3:"),
        ):

            def bind(vllm_config, kv_cache_config, *, backend=backend_class):
                return backend.bind_layerwise_keys(
                    vllm_config=vllm_config,
                    kv_cache_config=kv_cache_config,
                    model_name="model",
                    use_hybrid=False,
                    grouped_block_size=block_sizes,
                )

            with self.subTest(backend=backend_class.__name__):
                namespaces = []
                for split in (3, 4):
                    partition = f"{split},{num_layers - split}"
                    with patch.dict("os.environ", {"VLLM_PP_LAYER_PARTITION": partition}):
                        scheduler_builder = bind(config, global_cache)
                        scheduler_keys = scheduler_builder.make_hit_check_keys(0, "hash", 1)
                        writer_keys: list[str] = []
                        for stage, (start, stop) in enumerate(((0, split), (split, num_layers))):
                            worker_config = deepcopy(config)
                            worker_config.parallel_config.rank = (
                                stage * tp_size * parallel.prefill_context_parallel_size
                            )
                            worker_cache = self.make_kv_cache(self.make_group(layer_names[start:stop], spec))
                            worker = bind(worker_config, worker_cache)
                            writer_keys.extend(
                                worker.make_full_key(
                                    0, "hash", 0, stage, pcp_rank=dcp_rank // tp_size, dcp_rank=dcp_rank
                                )
                                for dcp_rank in range(dcp_size)
                            )

                        self.assertCountEqual(writer_keys, scheduler_keys, msg=f"PP partition {partition}")
                        namespace = (
                            scheduler_builder.namespace
                            if backend_class is MemcacheBackend
                            else scheduler_keys[0].split("@", 2)[1]
                        )
                        self.assertTrue(namespace.startswith(expected_prefix))
                        self.assertTrue(all(namespace in key for key in scheduler_keys))
                        namespaces.append(namespace)

                self.assertNotEqual(namespaces[0], namespaces[1])

    def test_dcp_rejects_layer_sharded_kvpp(self):
        with self.assertRaisesRegex(ValueError, "layer-sharded caches"):
            self.bind_keys(MooncakeBackend, dcp=2, additional_config={"enable_kvpp": True})

    def test_dcp_rejects_recurrent_align_state_groups(self):
        mamba = MambaSpec(block_size=16, shapes=((4,),), dtypes=(torch.uint8,))
        cache = self.make_kv_cache(
            self.make_group(
                ["model.layers.0.state"], mamba, MambaManager, enable_prefix_caching=True, num_speculative_blocks=1
            )
        )
        with self.assertRaisesRegex(ValueError, "align-state"):
            self.bind_keys(MooncakeBackend, dcp=2, cache=cache, use_hybrid=True)

    def test_dcp_rejects_sliding_window_groups(self):
        swa = AttentionSpec(block_size=16, num_kv_heads=1, head_size=1, dtype=torch.uint8)
        cache = self.make_kv_cache(
            self.make_group(["model.layers.0.swa"], swa, SlidingWindowManager, sliding_window=16)
        )
        with self.assertRaisesRegex(ValueError, "sliding-window"):
            self.bind_keys(MooncakeBackend, dcp=2, cache=cache, use_hybrid=True)

    def test_dcp_rejects_prefix_match_unit(self):
        with self.assertRaisesRegex(ValueError, "prefix_match_unit"):
            self.bind_keys(MooncakeBackend, dcp=2, prefix_match_unit=16)

    def test_dcp_rejects_non_dcp_sharded_groups(self):
        mamba = MambaSpec(block_size=16, shapes=((4,),), dtypes=(torch.uint8,))
        cache = self.make_kv_cache(self.make_group(["model.layers.0.state"], mamba, MambaManager))
        with self.assertRaisesRegex(ValueError, "DCP-sharded"):
            self.bind_keys(MooncakeBackend, dcp=2, cache=cache, use_hybrid=True)

    def test_dcp_rejects_put_step_smaller_than_dcp(self):
        self.assertEqual(infer_kv_head_put_step(make_vllm_config(num_kv_heads=0).model_config, 8), (0, 1))
        for num_kv_heads in (8, 0):
            with (
                self.subTest(num_kv_heads=num_kv_heads),
                self.assertRaisesRegex(ValueError, "put_step >= decode_context_parallel_size"),
            ):
                self.bind_keys(MooncakeBackend, tp=8, dcp=2, num_kv_heads=num_kv_heads)

    def test_dcp_accepts_gqa_put_step_covering_dcp(self):
        builder = self.bind_keys(MooncakeBackend, tp=4, dcp=2, num_kv_heads=2)
        keys = builder.make_hit_check_keys(0, "hash", 2)
        self.assertEqual(len(keys), 4)
        self.assertEqual(len(set(keys)), 4)

    def test_dcp_rejects_mixed_block_size_granularity(self):
        cache = self.make_kv_cache(
            *(
                self.make_group(
                    [f"model.layers.{i}.kv"],
                    AttentionSpec(block_size=bs, num_kv_heads=1, head_size=1, dtype=torch.uint8),
                )
                for i, bs in enumerate((16, 24))
            )
        )
        with self.assertRaisesRegex(ValueError, "multiple of the smallest block size"):
            self.bind_keys(MooncakeBackend, dcp=2, cache=cache)

    def test_kvpp_pcp_keys_share_attention_layout(self):
        builder = self.bind_keys(MooncakeBackend, pcp=4, additional_config={"enable_kvpp": True})
        keys = builder.make_hit_check_keys(0, "hash", 8)
        self.assertEqual(len(keys), 8)
        self.assertEqual(len(set(keys)), 8)
        self.assertNotIn("@pcp_size", keys[0])

    def test_kvpp_lookup_covers_every_owner_and_uses_separate_layout_keys(self):
        for pp_size in (1, 2):
            for num_groups in (1, 2):
                with self.subTest(pp_size=pp_size, num_groups=num_groups):
                    cache = self.make_cache_config(num_groups)
                    sizes = [16 * (group + 1) for group in range(num_groups)]
                    kvpp_keys, replicated_keys = [
                        MooncakeBackend.bind_layerwise_keys(
                            vllm_config=make_vllm_config(pp_size=pp_size, additional_config={"enable_kvpp": enabled}),
                            kv_cache_config=cache,
                            model_name="model",
                            use_hybrid=num_groups > 1,
                            grouped_block_size=sizes,
                        )
                        for enabled in (True, False)
                    ]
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
    def make_group(names, spec, manager_cls=FullAttentionManager, **params):
        return KVCacheGroup.from_layers({name: manager_cls.layer_config(spec, **params) for name in names})

    @staticmethod
    def make_kv_cache(*groups: KVCacheGroup) -> KVCacheConfig:
        return KVCacheConfig(num_blocks=1, kv_cache_tensors=[], kv_cache_groups=list(groups))

    @classmethod
    def make_cache_config(cls, num_groups) -> KVCacheConfig:
        return cls.make_kv_cache(
            *(
                cls.make_group(
                    [f"model.layers.{group}.kv"],
                    AttentionSpec(block_size=16 * (group + 1), num_kv_heads=1, head_size=1, dtype=torch.uint8),
                )
                for group in range(num_groups)
            )
        )

    @classmethod
    def make_hybrid_mamba_cache(cls, *, tp_replicated=False) -> KVCacheConfig:
        cache = cls.make_cache_config(2)
        cache.kv_cache_groups[1] = cls.make_group(
            ["model.layers.1.kv"],
            MambaSpec(block_size=32, shapes=((4,),), dtypes=(torch.float32,), tp_replicated=tp_replicated),
            MambaManager,
            enable_prefix_caching=True,
        )
        return cache

    def bind_keys(
        self,
        backend_class=MooncakeBackend,
        *,
        tp=2,
        pcp=1,
        dcp=1,
        interleave=1,
        use_mla=False,
        num_kv_heads=1,
        cache=None,
        use_hybrid=None,
        additional_config=None,
        prefix_match_unit=None,
    ):
        config = make_vllm_config(
            tp_size=tp,
            pcp_size=pcp,
            dcp_size=dcp,
            interleave=interleave,
            use_mla=use_mla,
            num_kv_heads=num_kv_heads,
            additional_config=additional_config,
            prefix_match_unit=prefix_match_unit,
        )
        if cache is None:
            cache = self.make_cache_config(1)
        if use_hybrid is None:
            use_hybrid = len(cache.kv_cache_groups) > 1
        grouped_block_size = [group.block_size * (dcp if group.dcp_sharded else 1) for group in cache.kv_cache_groups]
        return backend_class.bind_layerwise_keys(
            vllm_config=config,
            kv_cache_config=cache,
            model_name="model",
            use_hybrid=use_hybrid,
            grouped_block_size=grouped_block_size,
        )

    def test_pp_pcp_namespace_uses_upstream_stage_ranks(self):
        cache = self.make_cache_config(1)
        default_namespace = mooncake_layerwise.layerwise_topology_namespace(make_vllm_config(pp_size=2), cache)
        with patch.dict("os.environ", {"VLLM_PP_LAYER_PARTITION": "3,4"}):
            reference = mooncake_layerwise.layerwise_topology_namespace(make_vllm_config(pp_size=2), cache)
            self.assertNotEqual(reference, default_namespace)
            for pcp_size, rank in product((2, 4), (0, 5, 17)):
                with self.subTest(pcp_size=pcp_size, rank=rank):
                    config = make_vllm_config(pp_size=2, pcp_size=pcp_size, rank=rank)
                    self.assertEqual(mooncake_layerwise.layerwise_topology_namespace(config, cache), reference)
                    self.assertEqual(config.parallel_config.rank, rank)

    def test_wire_compatibility_and_all_stage_writer_keys(self):
        for backend_class in (MooncakeBackend, MemcacheBackend):
            for pp_size in (1, 2):
                for num_groups in (1, 2):
                    with self.subTest(backend=backend_class.__name__, pp_size=pp_size, num_groups=num_groups):
                        config = make_vllm_config(pp_size=pp_size)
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
                config = make_vllm_config(pp_size=2)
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
        with self.assertRaisesRegex(ValueError, "known PP owner"):
            MooncakeBackend.bind_layerwise_keys(
                vllm_config=make_vllm_config(pp_size=2),
                kv_cache_config=cache,
                model_name="model",
                use_hybrid=True,
                grouped_block_size=[16, 32],
            )

    def test_mooncake_distinguishes_layouts_and_groups(self):
        config = make_vllm_config()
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

    def test_layerwise_keys_isolate_resolved_indexer_kv_dtypes(self):
        attn_spec = AscendMLAAttentionSpec(block_size=16, num_kv_heads=1, head_size=656, dtype=torch.bfloat16)
        fp8_indexer = AscendSFAIndexerCacheSpec(
            block_size=16,
            num_kv_heads=1,
            head_size=128,
            dtype=torch.float8_e4m3fn,
            scale_dim=1,
            scale_dtype=torch.float32,
        )
        int8_indexer = AscendSFAIndexerCacheSpec(
            block_size=16,
            num_kv_heads=1,
            head_size=128,
            dtype=torch.int8,
            scale_dim=1,
            scale_dtype=torch.float16,
        )
        bf16_indexer = AscendSFAIndexerCacheSpec(
            block_size=16,
            num_kv_heads=1,
            head_size=128,
            dtype=torch.bfloat16,
            scale_dim=0,
        )
        c8_fp8_indexer = AscendSFAIndexerCacheSpec(
            block_size=16,
            num_kv_heads=1,
            head_size=128,
            dtype=torch.float8_e4m3fn,
            scale_dim=1,
            scale_dtype=torch.float32,
            cache_sparse_li_c8=True,
        )

        def make_cache(indexer_spec):
            groups = [
                self.make_group(["model.layers.0.kv"], attn_spec),
                self.make_group(["model.layers.0.indexer"], indexer_spec),
            ]
            return KVCacheConfig(
                num_blocks=8,
                kv_cache_tensors=[],
                kv_cache_groups=groups,
                global_kv_cache_groups=tuple(groups),
                pipeline_stages=(),
            )

        fp8_cache = make_cache(fp8_indexer)
        int8_cache = make_cache(int8_indexer)
        bf16_cache = make_cache(bf16_indexer)
        c8_fp8_cache = make_cache(c8_fp8_indexer)

        for backend_class, pp_size, stacked_cp in (
            (MooncakeBackend, 1, False),
            (MooncakeBackend, 2, False),
            (MooncakeBackend, 1, True),
            (MemcacheBackend, 1, True),
        ):
            with self.subTest(backend=backend_class.__name__, pp_size=pp_size, stacked_cp=stacked_cp):
                cfg_auto = (
                    make_vllm_config(pp_size=pp_size, pcp_size=2, dcp_size=2, interleave=16, use_mla=True)
                    if stacked_cp
                    else make_vllm_config(pp_size=pp_size)
                )
                cfg_auto.attention_config = AttentionConfig(indexer_kv_dtype="auto")
                cfg_fp8 = deepcopy(cfg_auto)
                cfg_fp8.attention_config = AttentionConfig(indexer_kv_dtype="fp8")
                sizes = [32, 32] if stacked_cp else [16, 16]
                b_auto_fp8 = backend_class.bind_layerwise_keys(
                    vllm_config=cfg_auto,
                    kv_cache_config=fp8_cache,
                    model_name="model",
                    use_hybrid=True,
                    grouped_block_size=sizes,
                )
                b_explicit_fp8 = backend_class.bind_layerwise_keys(
                    vllm_config=cfg_fp8,
                    kv_cache_config=fp8_cache,
                    model_name="model",
                    use_hybrid=True,
                    grouped_block_size=sizes,
                )
                self.assertEqual(
                    b_auto_fp8.make_hit_check_keys(1, "hash", 1),
                    b_explicit_fp8.make_hit_check_keys(1, "hash", 1),
                )
                key_sets = [
                    set(
                        backend_class.bind_layerwise_keys(
                            vllm_config=cfg_auto,
                            kv_cache_config=cache,
                            model_name="model",
                            use_hybrid=True,
                            grouped_block_size=sizes,
                        ).make_hit_check_keys(1, "hash", 1)
                    )
                    for cache in (fp8_cache, int8_cache, bf16_cache, c8_fp8_cache)
                ]
                for idx, left in enumerate(key_sets):
                    for right in key_sets[idx + 1 :]:
                        self.assertTrue(left.isdisjoint(right))

    def test_layout_digests_handle_real_pp_stages_mamba_and_empty_cache_fallback(self):
        attn_spec = AscendMLAAttentionSpec(block_size=16, num_kv_heads=1, head_size=656, dtype=torch.bfloat16)
        fp8_indexer = AscendSFAIndexerCacheSpec(
            block_size=16,
            num_kv_heads=1,
            head_size=128,
            dtype=torch.float8_e4m3fn,
            scale_dim=1,
            scale_dtype=torch.float32,
        )
        int8_indexer = AscendSFAIndexerCacheSpec(
            block_size=16,
            num_kv_heads=1,
            head_size=128,
            dtype=torch.int8,
            scale_dim=1,
            scale_dtype=torch.float16,
        )

        def make_pp_config(indexer_kv_dtype: str = "auto"):
            cfg = make_vllm_config(pp_size=2, tp_size=2, pcp_size=2, dcp_size=4, interleave=16)
            cfg.attention_config = AttentionConfig(indexer_kv_dtype=indexer_kv_dtype)
            return cfg

        cfg_auto = make_pp_config("auto")
        cfg_fp8 = make_pp_config("fp8")
        cfg_int8 = make_pp_config("int8")

        stages = (
            KVCacheStage(bytes_per_block=128, layers=frozenset(["model.layers.0.kv"])),
            KVCacheStage(bytes_per_block=128, layers=frozenset(["model.layers.0.kv", "model.layers.0.indexer"])),
        )
        fp8_groups = [
            self.make_group(["model.layers.0.kv"], attn_spec),
            self.make_group(["model.layers.0.indexer"], fp8_indexer),
        ]
        int8_groups = [
            self.make_group(["model.layers.0.kv"], attn_spec),
            self.make_group(["model.layers.0.indexer"], int8_indexer),
        ]
        kv_fp8 = KVCacheConfig(
            num_blocks=8,
            kv_cache_tensors=[],
            kv_cache_groups=fp8_groups,
            global_kv_cache_groups=tuple(fp8_groups),
            pipeline_stages=stages,
        )
        kv_int8 = KVCacheConfig(
            num_blocks=8,
            kv_cache_tensors=[],
            kv_cache_groups=int8_groups,
            global_kv_cache_groups=tuple(int8_groups),
            pipeline_stages=stages,
        )

        # Empty PP-projected stage agrees with scheduler when global_kv_cache_groups is present.
        kv_fp8_empty_stage = replace(kv_fp8, kv_cache_groups=kv_fp8.stage_groups(stages[0].layers))
        self.assertEqual(kv_fp8_empty_stage.kv_cache_groups[1].kv_cache_specs, {})
        self.assertEqual(
            layerwise_cp_layout_digest(cfg_auto, kv_fp8_empty_stage, [128, 128]),
            layerwise_cp_layout_digest(cfg_auto, kv_fp8, [128, 128]),
        )
        pp_ns = mooncake_layerwise.layerwise_topology_namespace(cfg_auto, kv_fp8)
        self.assertEqual(mooncake_layerwise.layerwise_topology_namespace(cfg_auto, kv_fp8_empty_stage), pp_ns)
        self.assertEqual(
            mooncake_layerwise.hybrid_layout_id(kv_fp8_empty_stage, tp_size=2, namespace=pp_ns),
            mooncake_layerwise.hybrid_layout_id(kv_fp8, tp_size=2, namespace=pp_ns),
        )
        self.assertNotEqual(
            layerwise_cp_layout_digest(cfg_auto, kv_fp8, [128, 128]),
            layerwise_cp_layout_digest(cfg_auto, kv_int8, [128, 128]),
        )
        self.assertEqual(
            layerwise_cp_layout_digest(cfg_auto, kv_int8, [128, 128]),
            layerwise_cp_layout_digest(cfg_int8, kv_int8, [128, 128]),
        )

        # Legacy PP owner maps without global_kv_cache_groups stay stage-consistent,
        # including disjoint single-stage ownership ({0: (0,), 1: (1,)}).
        owners = {0: (0, 1), 1: (1,)}
        kv_legacy_stage0 = replace(kv_fp8_empty_stage, global_kv_cache_groups=(), pipeline_stages=())
        kv_legacy_stage1 = replace(
            kv_fp8, kv_cache_groups=kv_fp8.stage_groups(stages[1].layers), global_kv_cache_groups=(), pipeline_stages=()
        )
        kv_legacy_stage0.pp_group_owner_stages = owners
        kv_legacy_stage1.pp_group_owner_stages = owners
        self.assertEqual(
            layerwise_cp_layout_digest(cfg_auto, kv_legacy_stage0, [128, 128]),
            layerwise_cp_layout_digest(cfg_auto, kv_legacy_stage1, [128, 128]),
        )
        self.assertEqual(
            mooncake_layerwise.layerwise_topology_namespace(cfg_auto, kv_legacy_stage0),
            mooncake_layerwise.layerwise_topology_namespace(cfg_auto, kv_legacy_stage1),
        )
        self.assertEqual(
            mooncake_layerwise.hybrid_layout_id(kv_legacy_stage0, tp_size=2, namespace="pp"),
            mooncake_layerwise.hybrid_layout_id(kv_legacy_stage1, tp_size=2, namespace="pp"),
        )

        disjoint_owners = {0: (0,), 1: (1,)}
        disjoint_stages = (
            KVCacheStage(bytes_per_block=128, layers=frozenset(["model.layers.0.kv"])),
            KVCacheStage(bytes_per_block=128, layers=frozenset(["model.layers.0.indexer"])),
        )
        disjoint_base = KVCacheConfig(
            num_blocks=8,
            kv_cache_tensors=[],
            kv_cache_groups=fp8_groups,
            global_kv_cache_groups=(),
            pipeline_stages=(),
        )
        disjoint_stage0 = replace(disjoint_base, kv_cache_groups=disjoint_base.stage_groups(disjoint_stages[0].layers))
        disjoint_stage1 = replace(disjoint_base, kv_cache_groups=disjoint_base.stage_groups(disjoint_stages[1].layers))
        disjoint_stage0.pp_group_owner_stages = disjoint_owners
        disjoint_stage1.pp_group_owner_stages = disjoint_owners
        self.assertEqual(
            mooncake_layerwise.hybrid_layout_id(disjoint_stage0, tp_size=2, namespace="pp"),
            mooncake_layerwise.hybrid_layout_id(disjoint_stage1, tp_size=2, namespace="pp"),
        )

        # Fallback to explicit AttentionConfig.indexer_kv_dtype when no cache groups are resolved.
        empty_kv = KVCacheConfig(num_blocks=1, kv_cache_tensors=[], kv_cache_groups=[])
        self.assertNotEqual(
            layerwise_cp_layout_digest(cfg_fp8, empty_kv, [128]),
            layerwise_cp_layout_digest(cfg_int8, empty_kv, [128]),
        )
        self.assertNotEqual(
            layerwise_cp_layout_digest(cfg_fp8, empty_kv, [128]),
            layerwise_cp_layout_digest(cfg_auto, empty_kv, [128]),
        )
        self.assertNotEqual(
            mooncake_layerwise.layerwise_topology_namespace(cfg_fp8, empty_kv),
            mooncake_layerwise.layerwise_topology_namespace(cfg_int8, empty_kv),
        )
        self.assertNotEqual(
            mooncake_layerwise.layerwise_topology_namespace(cfg_fp8, empty_kv),
            mooncake_layerwise.layerwise_topology_namespace(cfg_auto, empty_kv),
        )
        self.assertEqual(resolved_kv_cache_dtype_signatures(cfg_fp8, None), ("indexer_kv_dtype", "fp8"))
        self.assertIsNone(resolved_kv_cache_dtype_signatures(cfg_auto, None))

        # Real multi-dtype MambaSpec tuples are distinguished canonically.
        mamba_fp32 = MambaSpec(block_size=32, shapes=((4,), (4,)), dtypes=(torch.float32, torch.bfloat16))
        mamba_fp16 = MambaSpec(block_size=32, shapes=((4,), (4,)), dtypes=(torch.float16, torch.bfloat16))
        kv_mamba_fp32 = KVCacheConfig(
            num_blocks=8,
            kv_cache_tensors=[],
            kv_cache_groups=[
                self.make_group(["model.layers.0.kv"], attn_spec),
                self.make_group(["model.layers.1.state"], mamba_fp32, MambaManager, enable_prefix_caching=True),
            ],
        )
        kv_mamba_fp16 = KVCacheConfig(
            num_blocks=8,
            kv_cache_tensors=[],
            kv_cache_groups=[
                self.make_group(["model.layers.0.kv"], attn_spec),
                self.make_group(["model.layers.1.state"], mamba_fp16, MambaManager, enable_prefix_caching=True),
            ],
        )
        self.assertNotEqual(
            layerwise_cp_layout_digest(cfg_auto, kv_mamba_fp32, [128, 32]),
            layerwise_cp_layout_digest(cfg_auto, kv_mamba_fp16, [128, 32]),
        )
