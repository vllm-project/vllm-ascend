# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import unittest
from copy import deepcopy
from types import SimpleNamespace
from unittest.mock import patch

from vllm.v1 import kv_cache_interface as kvi
from vllm.v1.core import kv_cache_planning
from vllm.v1.engine import core as engine_core
from vllm.v1.kv_cache_interface import AttentionSpec

from vllm_ascend.patch.platform.patch_kv_cache_owner_map import attach_group_owner_stages, collect_group_owner_stages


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

    def test_pp_reuse_protocol_is_global_but_budgets_stay_local(self):
        from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.layerwise.layerwise_cache_layout import (
            LAYERWISE_REUSE_BACKING_BYTES,
            get_layerwise_reuse_backing_bytes,
            layerwise_reuse_enabled,
        )

        parallel = SimpleNamespace(pipeline_parallel_size=2, tensor_parallel_size=1, prefill_context_parallel_size=1)
        runtime = SimpleNamespace(parallel_config=parallel)
        for budgets in [(None, 4096), (2048, None), (None, None), (2048, 4096)]:
            with self.subTest(budgets=budgets):
                workers = [
                    SimpleNamespace(
                        kv_cache_groups=[],
                        scheduler_metadata_fields=("kv_transfer_config",),
                        kv_transfer_config=SimpleNamespace(
                            kv_connector_extra_config={} if size is None else {LAYERWISE_REUSE_BACKING_BYTES: size}
                        ),
                    )
                    for size in budgets
                ]
                with patch.object(kv_cache_planning, "plan_kv_cache", return_value=(SimpleNamespace(), workers)):
                    scheduler, planned = engine_core.plan_kv_cache(runtime, [{}, {}], [0, 0], [])
                self.assertEqual(layerwise_reuse_enabled(scheduler), any(budgets))
                self.assertEqual([layerwise_reuse_enabled(w) for w in planned], [any(budgets)] * 2)
                self.assertEqual(tuple(map(get_layerwise_reuse_backing_bytes, planned)), budgets)

    def test_owner_map_survives_real_config_copy(self):
        def make_config(layer_names):
            spec = AttentionSpec(
                block_size=16,
                num_kv_heads=1,
                head_size=1,
                dtype="uint8",
            )
            from vllm.v1.core.single_type_kv_cache_manager import FullAttentionManager

            group = kvi.KVCacheGroup(
                {name: spec for name in layer_names},
                FullAttentionManager.config(),
                spec.block_size,
            )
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
