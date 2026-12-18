# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import unittest
from copy import deepcopy
from types import SimpleNamespace
from unittest.mock import patch

from vllm.v1 import kv_cache_interface as kvi
from vllm.v1.core import kv_cache_planning
from vllm.v1.engine import core as engine_core

from vllm_ascend.core.kv_cache_compat import FullAttentionSpec
from vllm_ascend.patch.platform import patch_kv_cache_owner_map
from vllm_ascend.patch.platform.patch_kv_cache_owner_map import attach_group_owner_stages, collect_group_owner_stages
from vllm_ascend.utils import vllm_version_is


class TestPatchKVCacheOwnerMap(unittest.TestCase):
    def test_engine_propagates_version_specific_cache_metadata(self):
        configs = [
            SimpleNamespace(kv_cache_groups=[SimpleNamespace(layer_names=[])]),
            SimpleNamespace(kv_cache_groups=[SimpleNamespace(layer_names=["layer.0"])]),
        ]
        vllm_config = SimpleNamespace(
            parallel_config=SimpleNamespace(
                pipeline_parallel_size=2,
                tensor_parallel_size=1,
                prefill_context_parallel_size=1,
            )
        )
        if vllm_version_is("0.35.0"):
            self.assertIs(engine_core.get_kv_cache_configs, kv_cache_planning.get_kv_cache_configs)
            for spec_kwarg in ("kv_cache_specs", "layer_configs"):
                with self.subTest(spec_kwarg=spec_kwarg):
                    with patch.object(
                        patch_kv_cache_owner_map, "_OriginalGetKVCacheConfigs", return_value=configs
                    ) as original:
                        result = engine_core.get_kv_cache_configs(
                            vllm_config=vllm_config,
                            **{spec_kwarg: []},
                            available_memory=[],
                            global_kv_cache_groups=[],
                        )
                    original.assert_called_once()
                    self.assertIs(result, configs)
                    self.assertEqual(result[0].pp_group_owner_stages, {0: (1,)})
                    self.assertEqual(result[1].pp_group_owner_stages, {0: (1,)})

        else:
            self.assertIsNot(engine_core.plan_kv_cache, kv_cache_planning.plan_kv_cache)
            scheduler = SimpleNamespace()
            configs[0].scheduler_metadata_fields = ("kv_transfer_config",)
            configs[0].kv_transfer_config = object()
            configs[0].worker_only = object()
            with patch.object(kv_cache_planning, "plan_kv_cache", return_value=(scheduler, configs)) as original:
                planned, workers = engine_core.plan_kv_cache(vllm_config, [{}, {}], [0, 0], [])
            original.assert_called_once_with(vllm_config, [{}, {}], [0, 0], [])
            self.assertIs(planned, scheduler)
            self.assertIs(workers, configs)
            self.assertIs(planned.kv_transfer_config, configs[0].kv_transfer_config)
            self.assertFalse(hasattr(planned, "worker_only"))
            for config in (planned, *workers):
                self.assertFalse(hasattr(config, "pp_group_owner_stages"))

    def test_owner_map_survives_real_config_copy(self):
        def make_config(layer_names):
            spec = FullAttentionSpec(
                block_size=16,
                num_kv_heads=1,
                head_size=1,
                dtype="uint8",
            )
            if hasattr(kvi, "KVCacheGroup"):
                from vllm.v1.core.single_type_kv_cache_manager import FullAttentionManager

                group = kvi.KVCacheGroup(
                    {name: spec for name in layer_names},
                    FullAttentionManager.config(),
                    spec.block_size,
                )
            else:
                group = kvi.KVCacheGroupSpec(layer_names, spec)
            return kvi.KVCacheConfig(num_blocks=1, kv_cache_tensors=[], kv_cache_groups=[group])

        configs = [make_config([]), make_config(["layer.0"])]
        vllm_config = SimpleNamespace(
            parallel_config=SimpleNamespace(
                pipeline_parallel_size=2,
                tensor_parallel_size=1,
                prefill_context_parallel_size=1,
            )
        )
        attach_group_owner_stages(configs, vllm_config.parallel_config)
        self.assertEqual(configs[0].pp_group_owner_stages, {0: (1,)})
        self.assertEqual(deepcopy(configs[0]).pp_group_owner_stages, {0: (1,)})


def _config(groups: list[list[str]]) -> SimpleNamespace:
    return SimpleNamespace(
        kv_cache_groups=[SimpleNamespace(layer_names=names) for names in groups],
    )


class TestKVCacheOwnerMap(unittest.TestCase):
    def test_collects_actual_stage_owners(self):
        configs = [
            # PP0: two TP ranks. KVPP splits group 2 across the two ranks.
            _config([["a"], [], ["c"]]),
            _config([["a"], [], ["d"]]),
            # PP1: the global-only group 1 lives here.
            _config([["a"], ["b"], []]),
            _config([["a"], ["b"], []]),
        ]
        parallel = SimpleNamespace(pipeline_parallel_size=2, tensor_parallel_size=2, prefill_context_parallel_size=1)
        self.assertEqual(
            collect_group_owner_stages(configs, parallel),
            {0: (0, 1), 2: (0,), 1: (1,)},
        )
        attach_group_owner_stages(configs, parallel)
        self.assertTrue(all(config.pp_group_owner_stages == {0: (0, 1), 2: (0,), 1: (1,)} for config in configs))

    def test_uses_pp_stage_stride_with_pcp(self):
        configs = []
        for stage in range(2):
            for _ in range(4):
                configs.append(_config([["a"], ["b"] if stage else []]))
        parallel = SimpleNamespace(pipeline_parallel_size=2, tensor_parallel_size=2, prefill_context_parallel_size=2)
        self.assertEqual(collect_group_owner_stages(configs, parallel), {0: (0, 1), 1: (1,)})

    def test_repeats_stage_layout_across_data_parallel_groups(self):
        configs = [
            _config([["a"], []]),
            _config([["a"], ["b"]]),
            _config([["a"], []]),
            _config([["a"], ["b"]]),
        ]
        parallel = SimpleNamespace(pipeline_parallel_size=2, tensor_parallel_size=1, prefill_context_parallel_size=1)
        self.assertEqual(collect_group_owner_stages(configs, parallel), {0: (0, 1), 1: (1,)})

    def test_dcp_does_not_expand_pp_stage_stride(self):
        # DCP reuses TP/PCP ranks; it does not add a process dimension.
        configs = []
        for stage in range(2):
            for _ in range(4):
                configs.append(_config([["a"], ["b"] if stage else []]))
        parallel = SimpleNamespace(
            pipeline_parallel_size=2,
            tensor_parallel_size=2,
            prefill_context_parallel_size=2,
            decode_context_parallel_size=2,
        )
        self.assertEqual(collect_group_owner_stages(configs, parallel), {0: (0, 1), 1: (1,)})

    def test_rejects_partial_stage_cycle(self):
        configs = [_config([["a"]]) for _ in range(6)]
        parallel = SimpleNamespace(pipeline_parallel_size=2, tensor_parallel_size=2, prefill_context_parallel_size=1)
        self.assertEqual(collect_group_owner_stages(configs, parallel), {})

    def test_rejects_incomplete_worker_list(self):
        configs = [_config([["a"]]) for _ in range(2)]
        parallel = SimpleNamespace(pipeline_parallel_size=2, tensor_parallel_size=2, prefill_context_parallel_size=1)
        self.assertEqual(collect_group_owner_stages(configs, parallel), {})
        attach_group_owner_stages(configs, parallel)
        self.assertTrue(all(config.pp_group_owner_stages == {} for config in configs))


def _hisparse_validation_example(self):
    if self.enabled:
        if self.parallel_config.pipeline_parallel_size > 1:
            raise ValueError("HiSparse does not support pipeline parallelism.")
        if self.parallel_config.decode_context_parallel_size > 1:
            raise ValueError("HiSparse does not support decode context parallelism.")
    self.finalized = True


class TestHiSparsePipeline(unittest.TestCase):
    def test_hisparse_pipeline_validation_keeps_other_checks(self):
        from vllm_ascend.hisparse.pipeline import adapt_pipeline_validation, wrap_pipeline_validation

        adapted = wrap_pipeline_validation(_hisparse_validation_example, lambda config: config.ascend)
        config = SimpleNamespace(
            enabled=True,
            ascend=True,
            parallel_config=SimpleNamespace(pipeline_parallel_size=2, decode_context_parallel_size=1),
        )
        adapted(config)
        assert config.finalized
        config.ascend = False
        with self.assertRaisesRegex(ValueError, "pipeline parallelism"):
            adapted(config)
        config.ascend = True
        config.parallel_config.decode_context_parallel_size = 2
        with self.assertRaisesRegex(ValueError, "decode context parallelism"):
            adapted(config)
        with self.assertRaisesRegex(RuntimeError, "Unsupported Core"):
            adapt_pipeline_validation(self.test_hisparse_pipeline_validation_keeps_other_checks, lambda config: True)

        # Unknown Core versions must not break ordinary or single-stage configs.
        ordinary = wrap_pipeline_validation(lambda config: 42, lambda config: config.ascend)
        config.ascend = False
        self.assertEqual(ordinary(config), 42)
        config.ascend = True
        config.parallel_config.pipeline_parallel_size = 1
        self.assertEqual(ordinary(config), 42)

    def test_hisparse_pipeline_intersects_host_ids_without_rebinding_physical_views(self):
        from vllm_ascend.hisparse.pipeline import plan_pipeline_host_pool

        config = SimpleNamespace(
            attention_config=SimpleNamespace(hisparse_config=object()),
            parallel_config=SimpleNamespace(pipeline_parallel_size=2),
        )
        workers = [
            SimpleNamespace(
                hisparse_host_num_blocks=n, hisparse_shared_host_pool=False, hisparse_host_block_stride=stride
            )
            for n, stride in ((29, 128), (29, 128), (17, 256), (17, 256))
        ]
        snapshot = deepcopy(workers)
        scheduler = SimpleNamespace(hisparse_host_num_blocks=29)
        plan_pipeline_host_pool(config, scheduler, workers)
        assert scheduler.hisparse_host_num_blocks == 17
        assert workers == snapshot
        workers[-1].hisparse_host_num_blocks = None
        with self.assertRaisesRegex(ValueError, "nonempty Host pool"):
            plan_pipeline_host_pool(config, scheduler, workers)
