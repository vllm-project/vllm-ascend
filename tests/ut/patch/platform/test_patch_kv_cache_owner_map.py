# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import unittest
from copy import deepcopy
from types import SimpleNamespace
from unittest.mock import patch

from vllm.v1 import kv_cache_interface as kvi

from vllm_ascend.core.kv_cache_compat import FullAttentionSpec
from vllm_ascend.patch.platform import patch_kv_cache_owner_map
from vllm_ascend.patch.platform.patch_kv_cache_owner_map import attach_group_owner_stages, collect_group_owner_stages
from vllm_ascend.utils import vllm_version_is


class TestPatchKVCacheOwnerMap(unittest.TestCase):
    def _planner_wrapper(self):
        # The planner API split at v0.36.0rc0: plan_kv_cache returns a
        # (scheduler_config, worker_configs) tuple, while the older
        # get_kv_cache_configs returns the worker config list directly.
        if vllm_version_is("0.36.0rc0"):
            return patch_kv_cache_owner_map._plan_kv_cache, "_OriginalPlanKVCache", True
        return patch_kv_cache_owner_map._get_kv_cache_configs, "_OriginalGetKVCacheConfigs", False

    def test_planner_attaches_owner_map(self):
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
        wrapper, original_name, returns_tuple = self._planner_wrapper()
        original_return = (SimpleNamespace(), configs) if returns_tuple else configs
        for spec_kwarg in ("kv_cache_specs", "layer_configs"):
            with self.subTest(spec_kwarg=spec_kwarg):
                with patch.object(patch_kv_cache_owner_map, original_name, return_value=original_return) as original:
                    result = wrapper(
                        vllm_config=vllm_config,
                        **{spec_kwarg: []},
                        available_memory=[],
                        global_kv_cache_groups=[],
                    )
                original.assert_called_once()
                if returns_tuple:
                    result = result[1]
                self.assertIs(result, configs)
                self.assertEqual(result[0].pp_group_owner_stages, {0: (1,)})
                self.assertEqual(result[1].pp_group_owner_stages, {0: (1,)})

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
        wrapper, original_name, returns_tuple = self._planner_wrapper()
        original_return = (SimpleNamespace(), configs) if returns_tuple else configs
        with patch.object(patch_kv_cache_owner_map, original_name, return_value=original_return):
            result = wrapper(
                vllm_config=vllm_config,
                layer_configs=[],
                available_memory=[],
                global_kv_cache_groups=[],
            )
        if returns_tuple:
            result = result[1]
        self.assertEqual(result[0].pp_group_owner_stages, {0: (1,)})
        self.assertEqual(deepcopy(result[0]).pp_group_owner_stages, {0: (1,)})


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
