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
from vllm.v1.core.single_type_kv_cache_manager import (
    CircularBufferManager,
    FullAttentionManager,
    MambaManager,
    SlidingWindowManager,
)
from vllm.v1.kv_cache_interface import AttentionSpec, KVCacheGroup, MambaSpec

from vllm_ascend.core.kv_cache_compat import CircularBufferSpec
from vllm_ascend.core.kv_cache_interface import AscendMLAAttentionSpec, AscendSlidingWindowMLASpec
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.backend import mooncake_layerwise
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.backend.memcache_backend import MemcacheBackend
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.backend.mooncake_backend import MooncakeBackend
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.cache_config import infer_cacheable_group_ids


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

    def test_stacked_dcp_rejects_invalid_topology(self):
        cases = (
            ("mooncake_dcp_lt_pcp", MooncakeBackend, dict(tp=2, pcp=4, dcp=2, use_mla=True), "DCP must span"),
            ("mooncake_non_mla", MooncakeBackend, dict(tp=2, pcp=2, dcp=2, use_mla=False), "use_mla=True"),
            ("memcache_dcp_lt_pcp", MemcacheBackend, dict(tp=2, pcp=4, dcp=2, use_mla=True), "Stacked DCP must span"),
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

    def test_mooncake_stacked_dcp_v41_group_keys(self):
        def make_cache(version):
            fields = dict(block_size=16, num_kv_heads=1, head_size=8, dtype=torch.float16)
            kv = AscendMLAAttentionSpec(**fields, model_version=version)
            state = CircularBufferSpec(**fields)
            swa = AscendSlidingWindowMLASpec(**fields, model_version=version, sliding_window=16, dcp_sharded=False)
            groups = [
                self.make_group(["model.layers.0.long_kv_cache", "model.layers.0.indexer.k_cache"], kv),
                self.make_group(["model.layers.0.state_cache"], state, CircularBufferManager),
                self.make_group(["model.layers.0.swa_cache"], swa, SlidingWindowManager, sliding_window=16),
            ]
            return SimpleNamespace(kv_cache_groups=groups)

        with self.assertRaisesRegex(ValueError, "DCP-sharded"):
            self.bind_keys(MooncakeBackend, pcp=2, dcp=2, interleave=16, use_mla=True, cache=make_cache("deepseek_v4"))

        cache = make_cache("deepseek_v41")
        self.assertEqual(infer_cacheable_group_ids(cache.kv_cache_groups), [0, 2])
        for dcp in (2, 4):
            with self.subTest(dcp=dcp):
                keys = self.bind_keys(MooncakeBackend, pcp=2, dcp=dcp, interleave=16, use_mla=True, cache=cache)
                self.assertEqual(keys.dcp_sharded_group_ids, {0})
                self.assertEqual(len(set(keys.make_hit_check_keys(0, "hash", 1))), dcp)
                self.assertEqual(
                    keys.make_hit_check_keys(2, "hash", 1),
                    [keys.make_full_key(2, "hash", 0, 0, pcp_rank=1, dcp_rank=dcp - 1)],
                )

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
                            worker_cache = SimpleNamespace(
                                pipeline_stages=(), kv_cache_groups=[self.make_group(layer_names[start:stop], spec)]
                            )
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
        cache = SimpleNamespace(
            kv_cache_groups=[
                self.make_group(
                    ["model.layers.0.state"], mamba, MambaManager, enable_prefix_caching=True, num_speculative_blocks=1
                )
            ]
        )
        with self.assertRaisesRegex(ValueError, "align-state"):
            self.bind_keys(MooncakeBackend, dcp=2, cache=cache, use_hybrid=True)

    def test_dcp_rejects_sliding_window_groups(self):
        swa = AttentionSpec(block_size=16, num_kv_heads=1, head_size=1, dtype=torch.uint8)
        cache = SimpleNamespace(
            kv_cache_groups=[self.make_group(["model.layers.0.swa"], swa, SlidingWindowManager, sliding_window=16)]
        )
        with self.assertRaisesRegex(ValueError, "sliding-window"):
            self.bind_keys(MooncakeBackend, dcp=2, cache=cache, use_hybrid=True)

    def test_dcp_rejects_prefix_match_unit(self):
        with self.assertRaisesRegex(ValueError, "prefix_match_unit"):
            self.bind_keys(MooncakeBackend, dcp=2, prefix_match_unit=16)

    def test_dcp_rejects_non_dcp_sharded_groups(self):
        mamba = MambaSpec(block_size=16, shapes=((4,),), dtypes=(torch.uint8,))
        cache = SimpleNamespace(kv_cache_groups=[self.make_group(["model.layers.0.state"], mamba, MambaManager)])
        with self.assertRaisesRegex(ValueError, "DCP-sharded"):
            self.bind_keys(MooncakeBackend, dcp=2, cache=cache, use_hybrid=True)

    def test_dcp_rejects_put_step_smaller_than_dcp(self):
        with self.assertRaisesRegex(ValueError, "put_step >= decode_context_parallel_size"):
            self.bind_keys(MooncakeBackend, tp=8, dcp=2, num_kv_heads=8)

    def test_dcp_accepts_gqa_put_step_covering_dcp(self):
        builder = self.bind_keys(MooncakeBackend, tp=4, dcp=2, num_kv_heads=2)
        keys = builder.make_hit_check_keys(0, "hash", 2)
        self.assertEqual(len(keys), 4)
        self.assertEqual(len(set(keys)), 4)

    def test_dcp_rejects_mixed_block_size_granularity(self):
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
                use_mla=False,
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

    @classmethod
    def make_hybrid_mamba_cache(cls, *, tp_replicated=False):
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
        pp_size=1,
        tp=2,
        pcp=1,
        dcp=1,
        interleave=None,
        use_mla=False,
        num_kv_heads=1,
        cache=None,
        use_hybrid=None,
        grouped_block_size=None,
        additional_config=None,
        prefix_match_unit=None,
    ):
        config = self.make_config(pp_size)
        config.model_config.use_mla = use_mla
        config.model_config.get_total_num_kv_heads = lambda: num_kv_heads
        parallel = config.parallel_config
        parallel.tensor_parallel_size = tp
        parallel.prefill_context_parallel_size = pcp
        parallel.decode_context_parallel_size = dcp
        if interleave is not None:
            parallel.cp_kv_cache_interleave_size = interleave
        if additional_config is not None:
            config.additional_config = additional_config
        if prefix_match_unit is not None:
            config.cache_config.prefix_match_unit = prefix_match_unit
        if cache is None:
            cache = self.make_cache_config(1)
        if use_hybrid is None:
            use_hybrid = len(cache.kv_cache_groups) > 1
        if grouped_block_size is None:
            grouped_block_size = [
                group.block_size * (dcp if group.dcp_sharded else 1) for group in cache.kv_cache_groups
            ]
        return backend_class.bind_layerwise_keys(
            vllm_config=config,
            kv_cache_config=cache,
            model_name="model",
            use_hybrid=use_hybrid,
            grouped_block_size=grouped_block_size,
        )

    def test_pp_pcp_namespace_uses_upstream_stage_ranks(self):
        cache = self.make_cache_config(1)
        reference = mooncake_layerwise.layerwise_topology_namespace(self.make_config(pp_size=2), cache)
        with patch.dict("os.environ", {"VLLM_PP_LAYER_PARTITION": "3,4"}):
            for pcp_size, rank in product((2, 4), (0, 5, 17)):
                with self.subTest(pcp_size=pcp_size, rank=rank):
                    config = self.make_config(pp_size=2)
                    config.parallel_config.prefill_context_parallel_size = pcp_size
                    config.parallel_config.rank = rank
                    model = config.model_config
                    model.get_layers_start_end_indices = ModelConfig.get_layers_start_end_indices.__get__(model)
                    self.assertEqual(mooncake_layerwise.layerwise_topology_namespace(config, cache), reference)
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
