# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import unittest
from types import SimpleNamespace
from unittest.mock import patch

from vllm.v1 import kv_cache_interface as kvi
from vllm.v1.core import kv_cache_planning
from vllm.v1.engine import core as engine_core
from vllm.v1.kv_cache_interface import AttentionSpec

from vllm_ascend.patch.platform import patch_kv_cache_owner_map


class TestPatchKVCacheOwnerMap(unittest.TestCase):
    def _planner_wrapper(self):
        # v0.36.0 and vLLM main both plan via plan_kv_cache, which returns a
        # (scheduler_config, worker_configs) tuple.
        return patch_kv_cache_owner_map._plan_kv_cache, "_OriginalPlanKVCache"

    def test_planner_returns_worker_configs_untouched(self):
        configs = [SimpleNamespace(kv_cache_groups=[])]
        vllm_config = SimpleNamespace(parallel_config=SimpleNamespace(pipeline_parallel_size=2))
        wrapper, original_name = self._planner_wrapper()
        original_return = (SimpleNamespace(), configs)
        with patch.object(patch_kv_cache_owner_map, original_name, return_value=original_return) as original:
            scheduler_config, result = wrapper(
                vllm_config=vllm_config,
                layer_configs=[],
                available_memory=[],
                global_kv_cache_groups=[],
            )
        original.assert_called_once()
        self.assertIs(result, configs)
        # The patch only carries annotations; it must not invent PP ownership.
        self.assertFalse(hasattr(result[0], "pp_group_owner_stages"))


class TestSchedulerAnnotationForwarding(unittest.TestCase):
    def test_copies_ascend_annotations(self):
        transfer = SimpleNamespace(kv_role="kv_both")
        worker = SimpleNamespace(
            kv_transfer_config=transfer,
            dspark_context_group_ids=(0, 2),
            dspark_draft_only_group_ids=(4,),
        )
        scheduler = SimpleNamespace()

        patch_kv_cache_owner_map._carry_scheduler_annotations(scheduler, [worker])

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

        patch_kv_cache_owner_map._carry_scheduler_annotations(scheduler, [worker])

        self.assertIsNone(scheduler.kv_transfer_config)
        self.assertFalse(hasattr(scheduler, "dspark_context_group_ids"))
        self.assertFalse(hasattr(scheduler, "dspark_draft_only_group_ids"))

    def test_honors_builder_declared_fields(self):
        transfer = SimpleNamespace(kv_role="kv_both")
        worker = SimpleNamespace(kv_transfer_config=transfer, scheduler_metadata_fields=())
        scheduler = SimpleNamespace()

        patch_kv_cache_owner_map._carry_scheduler_annotations(scheduler, [worker])

        # The QSA HiSparse path declares no forwarded fields.
        self.assertFalse(hasattr(scheduler, "kv_transfer_config"))

    def test_wrapper_carries_annotations_from_first_worker(self):
        transfer = SimpleNamespace(kv_role="kv_both")
        worker = SimpleNamespace(
            kv_transfer_config=transfer,
            dspark_context_group_ids=(1,),
        )
        scheduler = SimpleNamespace()
        vllm_config = SimpleNamespace(parallel_config=SimpleNamespace(pipeline_parallel_size=1))

        with patch.object(
            patch_kv_cache_owner_map,
            "_OriginalPlanKVCache",
            return_value=(scheduler, [worker]),
        ) as original:
            result = patch_kv_cache_owner_map._plan_kv_cache(vllm_config)

        original.assert_called_once()
        self.assertIs(result[0], scheduler)
        self.assertIs(scheduler.kv_transfer_config, transfer)
        self.assertEqual(scheduler.dspark_context_group_ids, (1,))
