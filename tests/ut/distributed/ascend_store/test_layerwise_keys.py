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
from vllm.v1.kv_cache_interface import FullAttentionSpec, KVCacheConfig, KVCacheGroupSpec, MambaSpec, SlidingWindowSpec

from vllm_ascend.core.kv_cache_config_builder import _attach_transfer_and_speculation_metadata
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.backend import mooncake_layerwise
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.backend.layerwise_keys import projected_pp_owners
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.backend.memcache_backend import MemcacheBackend
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.backend.mooncake_backend import MooncakeBackend


class TestBoundLayerwiseKeys(unittest.TestCase):
    # PCP > 1 resolves PP partitions with get_pp_indices; match make_config.
    @patch.dict("os.environ", {"VLLM_PP_LAYER_PARTITION": "3,4"})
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
        cache.kv_cache_groups[1].kv_cache_spec = MambaSpec(
            block_size=32,
            shapes=((4,),),
            dtypes=(torch.float32,),
            mamba_cache_mode="align",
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
        global_cache = self.make_cache_config(1)
        global_group = global_cache.kv_cache_groups[0]
        global_group.layer_names = layer_names
        block_sizes = [global_group.kv_cache_spec.block_size * dcp_size]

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
                    worker_cache = deepcopy(global_cache)
                    worker_cache.kv_cache_groups[0].layer_names = layer_names[start:stop]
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
        cache = SimpleNamespace(
            kv_cache_groups=[
                KVCacheGroupSpec(
                    ["model.layers.0.state"],
                    MambaSpec(
                        block_size=16,
                        shapes=((4,),),
                        dtypes=("uint8",),
                        mamba_cache_mode="align",
                        num_speculative_blocks=1,
                    ),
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
        cache = SimpleNamespace(
            kv_cache_groups=[
                KVCacheGroupSpec(
                    ["model.layers.0.swa"],
                    SlidingWindowSpec(
                        block_size=16,
                        sliding_window=16,
                        num_kv_heads=1,
                        head_size=1,
                        dtype="uint8",
                    ),
                )
            ]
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
        cache = SimpleNamespace(
            kv_cache_groups=[
                KVCacheGroupSpec(
                    ["model.layers.0.state"],
                    MambaSpec(
                        block_size=16,
                        shapes=((4,),),
                        dtypes=("uint8",),
                    ),
                )
            ]
        )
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
                KVCacheGroupSpec(
                    ["model.layers.0.kv"],
                    FullAttentionSpec(block_size=16, num_kv_heads=1, head_size=1, dtype="uint8"),
                ),
                KVCacheGroupSpec(
                    ["model.layers.1.kv"],
                    FullAttentionSpec(block_size=24, num_kv_heads=1, head_size=1, dtype="uint8"),
                ),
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
    def make_cache_config(num_groups):
        return SimpleNamespace(
            kv_cache_groups=[
                KVCacheGroupSpec(
                    [f"model.layers.{group}.kv"],
                    FullAttentionSpec(block_size=16 * (group + 1), num_kv_heads=1, head_size=1, dtype="uint8"),
                )
                for group in range(num_groups)
            ]
        )

    def test_pp_pcp_namespace_does_not_depend_on_vllm_pp_rank_formula(self):
        # vLLM 0.33.0 derives the PP stage as rank // TP; vLLM main (#65539)
        # uses rank // (TP x PCP). Both must yield the same stage partitions.
        def blind(p):
            return ((0, 3), (3, 7))[(p.rank // p.tensor_parallel_size) % p.pipeline_parallel_size]

        def aware(p):
            stride = p.tensor_parallel_size * p.prefill_context_parallel_size
            return ((0, 3), (3, 7))[(p.rank // stride) % p.pipeline_parallel_size]

        reference = mooncake_layerwise.layerwise_topology_namespace(self.make_config(pp_size=2))
        with patch.dict("os.environ", {"VLLM_PP_LAYER_PARTITION": "3,4"}):
            for pcp_size, formula in product((2, 4), (blind, aware)):
                with self.subTest(pcp_size=pcp_size, formula=formula.__name__):
                    config = self.make_config(pp_size=2)
                    config.parallel_config.prefill_context_parallel_size = pcp_size
                    config.model_config.get_layers_start_end_indices = formula
                    self.assertEqual(mooncake_layerwise.layerwise_topology_namespace(config), reference)

    def test_paired_pp_keys_follow_worker_projections_and_use_the_planned_identity(self):
        self._check_paired_pp_keys(sharded_mamba=False)

    def test_paired_pp_sharded_mamba_only_on_last_stage(self):
        self._check_paired_pp_keys(sharded_mamba=True)

    def test_paired_pp_keys_use_multiconnector_store_child_role(self):
        self._check_paired_pp_keys(sharded_mamba=True, multi=True)

    def _check_paired_pp_keys(self, sharded_mamba, multi=False):
        from vllm_ascend.patch.platform import patch_engine_core

        config = self.make_config(pp_size=4)
        parallel = config.parallel_config
        parallel.tensor_parallel_size = 1
        parallel.prefill_context_parallel_size = parallel.decode_context_parallel_size = 16
        parallel.cp_kv_cache_interleave_size = 16
        config.kv_transfer_config = SimpleNamespace(
            kv_role="kv_producer",
            kv_connector="AscendStoreConnector",
            kv_connector_extra_config={"backend": "memcache", "use_layerwise": True},
        )
        if multi:
            config.kv_transfer_config = SimpleNamespace(
                kv_role="kv_both",
                kv_connector="MultiConnector",
                kv_connector_extra_config={
                    "connectors": [
                        {"kv_connector": "OtherConnector", "kv_role": "kv_consumer"},
                        vars(config.kv_transfer_config),
                    ]
                },
            )
        workers = []
        for pp in range(4):
            groups = self.make_cache_config(2).kv_cache_groups
            if sharded_mamba:
                groups[1].kv_cache_spec = MambaSpec(
                    block_size=512, shapes=((4,),), dtypes=(torch.float32,), mamba_cache_mode="align"
                )
            if pp != 3:
                groups[1].layer_names.clear()
            cache = KVCacheConfig(num_blocks=32, kv_cache_tensors=[], kv_cache_groups=groups)
            _attach_transfer_and_speculation_metadata(config, cache)
            workers.extend([cache] * 16)

        scheduler = patch_engine_core._engine_core_mod.generate_scheduler_kv_cache_config(workers)

        def bind(cache):
            return MemcacheBackend.bind_layerwise_keys(
                vllm_config=config,
                kv_cache_config=cache,
                model_name="model",
                use_hybrid=True,
                grouped_block_size=[256, 512],
            )

        reader = bind(scheduler)
        config.cache_config.compile_factors = lambda: {"identity": "worker-runtime"}
        for group, count in enumerate((64, 16)):
            expected = reader.make_hit_check_keys(group, "hash", 1)
            writers = {
                bind(cache).make_full_key(group, "hash", 0, rank // 16, rank % 16, rank % 16)
                for rank, cache in enumerate(workers)
                if cache.kv_cache_groups[group].layer_names
            }
            self.assertEqual(len(expected), count)
            self.assertEqual(set(expected), writers)
            if sharded_mamba and group == 1:
                self.assertEqual(reader.group_pp_ranks[group], (3,))
                self.assertTrue(all("@pcp_size:16@" in key and "@dcp_size:" not in key for key in expected))
        workers[-1] = deepcopy(workers[-1])
        workers[-1].layerwise_cp_identity = ((256, 512), "other")
        with self.assertRaisesRegex(ValueError, "disagree"):
            patch_engine_core._engine_core_mod.generate_scheduler_kv_cache_config(workers)

    def test_paired_pp_invalid_ownership_fails_closed(self):
        for rows in (((True,),), ((True,), (False,)), ((False,), (False,))):
            with self.subTest(rows=rows), self.assertRaises(ValueError):
                projected_pp_owners(rows, 1, 2, 1)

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
                cache.kv_cache_groups[1].layer_names.append("model.layers.9.kv")
                with (
                    patch.object(mooncake_layerwise, "hybrid_layout_id", side_effect=AssertionError("rehash")),
                    patch.object(
                        mooncake_layerwise, "layerwise_topology_namespace", side_effect=AssertionError("rehash")
                    ),
                ):
                    self.assertEqual(builder.make_hit_check_keys(1, "hash", 2), expected)

    def test_mooncake_rejects_empty_pp_groups_at_binding(self):
        cache = self.make_cache_config(2)
        cache.kv_cache_groups[1].layer_names.clear()
        with self.assertRaisesRegex(ValueError, "empty groups"):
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
        changed_cache.kv_cache_groups[1].layer_names.append("model.layers.2.kv")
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
